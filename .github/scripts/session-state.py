#!/usr/bin/env python3
"""Fetch, decrypt and import the newest session archive for a lane/thread.

Used before a stateful run: the previous run's family archive is downloaded
from the repository's Actions artifacts, opened with SESSION_STATE_KEY,
imported into the fresh opencode database, and the root session id is
written to --out. Any failure is a non-event: the caller starts a fresh
session, exactly as a stateless run would.

The archive is the same object the operator decrypts with the RSA key; this
tool opens the workflow envelope, never the operator one.

Usage:
  session-state.py fetch --repo OWNER/REPO --lane compliance --thread pr-12 \
      --out /tmp/state-root.txt
  session-state.py fetch --from-file state-....enc --out /tmp/state-root.txt

Env: SESSION_STATE_KEY (repo secret), GITHUB_TOKEN or GH_TOKEN (artifact API).
`--from-file` skips the API (tests, local reruns).
"""

from __future__ import annotations

import argparse
import base64
import copy
import io
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

_HERE = Path(__file__).resolve()
for _base in _HERE.parents:  # workflow copies live in /tmp: fewer parents there
    if (_base / "mrb3.py").is_file():
        sys.path.insert(0, str(_base))
        break
sys.path.insert(0, str(_HERE.parent))
import mrb3  # noqa: E402 - sibling module, shipped next to this script

API = "https://api.github.com"
UA = "mirrobot-session-state/1.0"


def _slug(value: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "-", (value or "").strip()).strip("-._")
    return s[:64]


class _NoAuthRedirect(urllib.request.HTTPRedirectHandler):
    """Drop Authorization when a redirect leaves the API host (blob storage)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None:
            old_host = urllib.parse.urlparse(req.full_url).hostname
            new_host = urllib.parse.urlparse(newurl).hostname
            if new_host != old_host:
                new.remove_header("Authorization")
        return new


def _opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(_NoAuthRedirect)


def _api_get(url: str, token: str, accept: str = "application/vnd.github+json") -> bytes:
    headers = {"User-Agent": UA, "Accept": accept}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with _opener().open(req, timeout=90) as resp:
        return resp.read()


def _artifacts(repo: str, prefix: str, token: str) -> list[dict]:
    """Matching artifacts, newest first, including expired ones.

    Expired entries are returned so the caller can tell "this thread never
    had state" apart from "its state aged out", which decides whether the
    run warns about a full turn.
    """
    out: list[dict] = []
    for page in range(1, 11):
        url = f"{API}/repos/{repo}/actions/artifacts?per_page=100&page={page}"
        data = json.loads(_api_get(url, token))
        batch = data.get("artifacts") or []
        for art in batch:
            name = str(art.get("name") or "")
            if name.startswith(prefix):
                out.append(art)
        if len(batch) < 100:
            break
    out.sort(key=lambda a: str(a.get("created_at") or ""), reverse=True)
    return out


def _download(repo: str, artifact: dict, token: str) -> bytes:
    url = f"{API}/repos/{repo}/actions/artifacts/{artifact['id']}/zip"
    raw = _api_get(url, token, accept="application/vnd.github+json")
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        for name in zf.namelist():
            if name.endswith(".enc"):
                return zf.read(name)
    raise RuntimeError("archive zip holds no .enc file")


def _restore_mc(archive: dict, mc_dir: str) -> str:
    """Restore the Magic Context store before import; return a status line."""
    mc = archive.get("mc") or {}
    files = mc.get("files") or {}
    if not files:
        return "none"
    if not mc_dir:
        return "skipped (no MAGIC_CONTEXT_STORAGE_DIR)"
    tmp = None
    try:
        tmp = Path(tempfile.mkdtemp(prefix="mirrobot-mc-restore-"))
        for name, b64 in files.items():
            if name in ("context.db", "context.db-wal", "context.db-shm"):
                (tmp / name).write_bytes(base64.b64decode(b64))
        db = tmp / "context.db"
        if not db.is_file():
            raise RuntimeError("archive has no context.db")
        conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            if (conn.execute("PRAGMA quick_check").fetchone() or [""])[0] != "ok":
                raise RuntimeError("integrity check failed")
            schema = int(conn.execute("PRAGMA user_version").fetchone()[0] or 0)
            try:
                row = conn.execute("SELECT max(version) FROM schema_migrations").fetchone()
                if row and row[0] is not None:
                    schema = max(schema, int(row[0]))
            except sqlite3.Error:
                pass
        finally:
            conn.close()
        target = Path(mc_dir)
        target.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(target, 0o700)
        except OSError:
            pass
        for name in ("context.db", "context.db-wal", "context.db-shm"):
            src = tmp / name
            dst = target / name
            if src.is_file():
                shutil.copyfile(src, dst)
                try:
                    os.chmod(dst, 0o600)
                except OSError:
                    pass
            elif name != "context.db":
                dst.unlink(missing_ok=True)
        return f"restored (schema {schema}, {mc.get('size', '?')} bytes)"
    except Exception as exc:  # noqa: BLE001 - fall back, never fail the run
        return f"skipped ({type(exc).__name__}: {exc})"
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)


def _restore_keep(archive: dict, keep_dir: str) -> str:
    """Restore the agent's between-turn folder; return a status line."""
    files = (archive.get("keep") or {}).get("files") or {}
    if not files:
        return "none"
    if not keep_dir:
        return "skipped (no keep dir)"
    root = Path(keep_dir)
    root.mkdir(parents=True, exist_ok=True)
    restored = 0
    for name, b64 in files.items():
        rel = Path(str(name))
        if rel.is_absolute() or ".." in rel.parts:
            continue
        target = root / rel
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            data = base64.b64decode(b64)
            if len(data) > 256 * 1024:
                continue
            target.write_bytes(data)
            try:
                os.chmod(target, 0o600)
            except OSError:
                pass
            restored += 1
        except Exception:  # noqa: BLE001 - one bad file never fails the restore
            continue
    return f"restored {restored} file(s)"


def _strip_mc_sessions(archive: dict) -> tuple[dict, int]:
    """Drop Magic Context marker rows for a native run (never mutate the archive)."""
    out = copy.deepcopy(archive)
    removed = 0
    for export in (out.get("sessions") or {}).values():
        kept = []
        for message in export.get("messages") or []:
            info = message.get("info") or {}
            provider = str(info.get("providerID") or "").lower()
            model = str(info.get("modelID") or "").lower()
            if provider == "magic-context" or model == "magic-context":
                removed += 1
                continue
            parts = message.get("parts") or []
            kept_parts = []
            for part in parts:
                if str(part.get("type") or "").lower() == "compaction":
                    removed += 1
                    continue
                kept_parts.append(part)
            message["parts"] = kept_parts
            kept.append(message)
        export["messages"] = kept
    return out, removed


def _root_session(archive: dict) -> str:
    """The explicit root id, or the only parentless non-hidden session."""
    meta = archive.get("meta") or {}
    sessions = archive.get("sessions") or {}
    sid = str(meta.get("session_id") or "")
    if sid in sessions:
        return sid
    for key, export in sessions.items():
        info = (export or {}).get("info") or {}
        title = str(info.get("title") or "")
        if not info.get("parentID") and not title.startswith("magic-context-"):
            return key
    raise RuntimeError("archive has no root session")


def safe_id(value: object) -> str:
    """A session or run id from an archive, validated before it becomes a path."""
    text = str(value or "")
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", text) or text in (".", ".."):
        raise RuntimeError(f"archive carries an unsafe id: {text[:40]!r}")
    return text


def _import(archive: dict, opencode: str, workdir: Path) -> str:
    """Import every session in the archive; return the verified root id."""
    sessions = archive.get("sessions") or {}
    if not sessions:
        raise RuntimeError("archive holds no sessions")
    root = safe_id(_root_session(archive))
    # Root first, then the rest; import has no parent foreign key.
    order = [root] + [safe_id(sid) for sid in sessions if sid != root]
    for sid in order:
        path = workdir / f"{sid}.json"
        path.write_text(json.dumps(sessions[sid], ensure_ascii=False), encoding="utf-8")
        proc = subprocess.run(
            [opencode, "import", "--pure", str(path)],
            capture_output=True, text=True, timeout=300,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip().splitlines()
            raise RuntimeError(f"opencode import failed for {sid}: "
                               f"{err[-1][:200] if err else proc.returncode}")
    # Verify the root landed with its messages (a cheap export, no model call).
    # The export goes to a FILE, never a pipe: opencode exits before a large
    # stdout pipe drains on the runner (cut at ~128 KiB, live-caught), which
    # reads as an unterminated JSON string and would reject a good archive.
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "verify.json"
        with out.open("wb") as fh:
            proc = subprocess.run(
                [opencode, "export", "--pure", root],
                stdout=fh, stderr=subprocess.PIPE, timeout=180,
            )
        if proc.returncode != 0:
            raise RuntimeError("imported session did not export back")
        raw = out.read_text(encoding="utf-8", errors="replace")
    i = raw.find("{")
    if i < 0:
        raise RuntimeError("imported session did not export back")
    try:
        check = json.loads(raw[i:])
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"exported session unreadable: {exc}") from exc
    if not (check.get("messages") or []):
        raise RuntimeError("imported session has no messages")
    return root


def _write_status(path: str, found: bool, restored: bool, cursor: bool,
                  reason: str = "", expired: bool = False, unknown: bool = False) -> None:
    """Record what the fetch found, so the lane can warn only when state was lost."""
    if not path:
        return
    Path(path).write_text(json.dumps({
        "found": found,
        "expired": expired,
        "restored": restored,
        "cursor": cursor,
        "unknown": unknown,
        "reason": reason,
    }) + "\n", encoding="utf-8")


def cmd_fetch(args: argparse.Namespace) -> int:
    status_out = args.status_out
    cursor_out = Path(args.cursor_out) if args.cursor_out else None
    totals_out = Path(args.totals_out) if args.totals_out else None
    state_key = (args.state_key or os.environ.get("SESSION_STATE_KEY", "")).strip()
    out = Path(args.out) if args.out else None
    token = (args.token or os.environ.get("GITHUB_TOKEN")
             or os.environ.get("GH_TOKEN") or "").strip()

    # Existence is checked even without the key: an operator who forgot the
    # secret should hear that state was there and could not be opened.
    artifacts: list[dict] = []
    unknown = False
    if not args.from_file:
        if token and args.repo and args.lane and args.thread:
            prefix = f"state-{_slug(args.lane)}-{_slug(args.thread)}-"
            try:
                artifacts = _artifacts(args.repo, prefix, token)
            except Exception as exc:  # noqa: BLE001 - never fail the run
                unknown = True
                print(f"state: unknown (artifact list failed: {exc})")
    if not state_key:
        found = bool(args.from_file) or bool(artifacts)
        _write_status(status_out, found, False, False,
                      "SESSION_STATE_KEY is not set", unknown=unknown)
        print("state: none (SESSION_STATE_KEY not set)")
        return 0
    opencode = args.opencode or shutil.which("opencode") or ""
    if not opencode:
        _write_status(status_out, bool(args.from_file) or bool(artifacts), False, False,
                      "opencode not found", unknown=unknown)
        print("state: none (opencode not found)")
        return 0

    candidates: list[tuple[str, bytes]] = []
    if args.from_file:
        candidates.append((Path(args.from_file).name, Path(args.from_file).read_bytes()))
    else:
        if not token:
            _write_status(status_out, False, False, False, "no artifact token", unknown=True)
            print("state: none (no artifact token)")
            return 0
        for art in [a for a in artifacts if not a.get("expired")][:3]:
            try:
                candidates.append((str(art.get("name")), _download(args.repo, art, token)))
            except Exception as exc:  # noqa: BLE001
                print(f"state: skip {art.get('name')} (download failed: {exc})")
    expired_only = bool(artifacts) and not candidates and not args.from_file

    workdir = Path(tempfile.mkdtemp(prefix="mirrobot-state-"))
    try:
        os.chmod(workdir, 0o700)
        failure = ""
        for name, blob in candidates:
            try:
                archive = json.loads(mrb3.open_state(blob, state_key).decode("utf-8"))
            except Exception as exc:  # noqa: BLE001
                failure = failure or f"{name}: decrypt failed ({exc})"
                print(f"state: skip {name} (decrypt failed: {exc})")
                continue
            if archive.get("format") != "mirrobot-archive":
                failure = failure or f"{name}: not a session archive"
                print(f"state: skip {name} (not a session archive)")
                continue
            meta = archive.get("meta") or {}
            if meta.get("lane") and _slug(str(meta.get("lane"))) != _slug(args.lane):
                failure = failure or f"{name}: lane mismatch"
                print(f"state: skip {name} (lane mismatch)")
                continue
            if meta.get("thread") and _slug(str(meta.get("thread"))) != _slug(args.thread):
                failure = failure or f"{name}: thread mismatch"
                print(f"state: skip {name} (thread mismatch)")
                continue
            mc_note = _restore_mc(archive, args.mc_dir)
            print(f"mc: {mc_note}")
            if (archive.get("mc") or {}).get("files") and not mc_note.startswith("restored"):
                archive, stripped = _strip_mc_sessions(archive)
                print(f"mc: stripped {stripped} marker row(s); native compaction for this turn")
            try:
                root = _import(archive, opencode, workdir)
            except Exception as exc:  # noqa: BLE001
                failure = failure or f"{name}: {exc}"
                print(f"state: skip {name} ({exc})")
                continue
            print(f"keep: {_restore_keep(archive, args.keep_dir)}")
            cursor = archive.get("state")
            has_cursor = isinstance(cursor, dict) and isinstance(cursor.get("v"), int)
            if has_cursor and cursor_out:
                cursor_out.write_text(json.dumps(cursor) + "\n", encoding="utf-8")
            totals = archive.get("totals")
            if totals_out and isinstance(totals, dict):
                totals_out.write_text(json.dumps(totals) + "\n", encoding="utf-8")
            if out:
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(safe_id(root) + "\n", encoding="utf-8")
            _write_status(status_out, True, True, has_cursor, "")
            print(f"state: restored {root} from {name}")
            print(f"cursor: {'present' if has_cursor else 'absent'}")
            return 0
        if expired_only:
            _write_status(status_out, False, False, False,
                          "state archives for this thread have expired", expired=True)
            print("state: none (state archives for this thread have expired)")
        else:
            _write_status(status_out, bool(candidates) or bool(artifacts), False, False,
                          failure or "no usable archive", unknown=unknown)
            print("state: none (no usable archive)")
        return 0
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    fetch = sub.add_parser("fetch", help="download, decrypt and import the newest archive")
    fetch.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    fetch.add_argument("--lane", default="")
    fetch.add_argument("--thread", default="")
    fetch.add_argument("--out", default="")
    fetch.add_argument("--opencode", default="")
    fetch.add_argument("--state-key", default="")
    fetch.add_argument("--mc-dir", default=os.environ.get("MAGIC_CONTEXT_STORAGE_DIR", ""),
                       help="Magic Context storage dir to restore into")
    fetch.add_argument("--keep-dir", default=os.environ.get("MIRROBOT_KEEP_DIR", "/tmp/mirrobot-keep"),
                       help="folder for files the agent keeps between turns")
    fetch.add_argument("--token", default="")
    fetch.add_argument("--from-file", default="", help="local archive instead of the API (tests)")
    fetch.add_argument("--cursor-out", default="",
                       help="write the archive's delta cursor JSON here when it carries one")
    fetch.add_argument("--totals-out", default="",
                       help="write the archive's cumulative token totals here (for this-turn deltas)")
    fetch.add_argument("--status-out", default="",
                       help="write the fetch outcome (found/restored/cursor/reason) here")
    args = ap.parse_args(argv[1:])
    if args.cmd == "fetch":
        if not args.from_file and (not args.repo or not args.lane or not args.thread):
            print("state: none (repo/lane/thread required without --from-file)")
            return 0
        return cmd_fetch(args)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
