#!/usr/bin/env python3
"""Passive session export: the family archive, plus an offline snapshot
only when no live share exists. Never fails the run - a visible warning
is the failure signal.

Objects per run:
  - the family archive (state-<lane>-<thread>-<runid>-<attempt>.enc):
    `opencode export` of the root session and every real subagent, xz
    compressed and MRB3 sealed for the operator and the workflow;
  - a snapshot artifact (snapshot-...enc), built and sealed only when
    policy `auto` finds no live share (the offline replacement), or when
    policy is `always`; retention is short and set by the workflow;
  - a sealed meta blob in the run summary (artifact names, live share,
    versions), never a plaintext URL.

The archive is the operator record and, once sessions are resumed, the
workflow state. Env: SESSION_ARTIFACT_PUBKEY, SESSION_STATE_KEY (repo
secrets), OPENSHARE_URL_FILE, OPENSHARE_BUNDLE_URL, OPENSHARE_CONFIG,
OPENSHARE_SNAPSHOT (auto|always|never), MIRROBOT_LANE, MIRROBOT_THREAD.

Requires: python3 (stdlib only) + openssl + opencode; node for snapshots.
Decrypt with decrypt_share_link.py (MRB3; MRB2/MRB1 legacy still read).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import re
import sqlite3
import subprocess
import sys
import shutil
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

_HERE = Path(__file__).resolve()
for _base in _HERE.parents:  # shallow /tmp copies: the runner's path has fewer parents
    if (_base / "mrb3.py").is_file():
        sys.path.insert(0, str(_base))
        break
sys.path.insert(0, str(_HERE.parent))
import mrb3  # noqa: E402 - sibling module, shipped next to this script

OPENSHARE_REPO = "Mirrowel/OpenShare"
DEFAULT_BUNDLE_URL = f"https://raw.githubusercontent.com/{OPENSHARE_REPO}/master/share-plugin/ci/openshare.js"
TOOLS_ONLINE = ["tools/osh-snapshot.mjs", "tools/snapshot-builder.mjs"]
TOOLS_OFFLINE = ["tools/osh-snapshot-local.mjs", "tools/snapshot-builder.mjs", "tools/osh-session.mjs"]
UA = {"user-agent": "mirrobot-agent-passive/1.0"}


# ----------------------------------------------------------------------------
# session discovery + export
# ----------------------------------------------------------------------------

def find_db(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.exists():
            sys.exit(f"error: db not found: {p}")
        return p
    base = os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")
    p = Path(base) / "opencode" / "opencode.db"
    if not p.exists():
        sys.exit(f"error: opencode db not found at {p} (pass --db)")
    return p


def newest_session_id(db: Path) -> str:
    """Newest ROOT session (parentless). On the single-run runner db the
    newest session overall may be a subagent child that finished last —
    the family walk from a child never reaches the main session."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        try:
            row = con.execute(
                "SELECT id FROM session WHERE parent_id IS NULL "
                "ORDER BY time_updated DESC LIMIT 1"
            ).fetchone()
        except sqlite3.DatabaseError as exc:
            # The file exists but holds no session table: opencode exited
            # before it initialized its store (a provider refusing the model).
            sys.exit(f"error: the opencode db has no session store to export ({exc}); "
                     "opencode exited before it created a session")
    finally:
        con.close()
    if not row or not row[0]:
        sys.exit("error: no root sessions found in the opencode db")
    return str(row[0])


def opencode_export(session_id: str, exe: str) -> dict:
    cmd = [exe] if exe else ["opencode"]
    cmd += ["export", session_id]
    # stdout goes to a FILE, never a pipe: opencode exits before a large
    # stdout pipe drains on the runner (cut at ~128 KiB, live-caught), and
    # export JSON is routinely larger. Bytes + explicit UTF-8 for Windows.
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "export.json"
        with out.open("wb") as fh:
            p = subprocess.run(cmd, stdout=fh, stderr=subprocess.PIPE, timeout=300)
        if p.returncode != 0:
            sys.exit(f"error: opencode export failed: "
                     f"{p.stderr.decode('utf-8', errors='replace').strip()[:400]}")
        raw = out.read_text(encoding="utf-8", errors="replace")
    i = raw.find("{")
    if i < 0:
        sys.exit("error: export produced no JSON")
    try:
        return json.loads(raw[i:])
    except json.JSONDecodeError as exc:
        sys.exit(f"error: export JSON parse failed: {exc}")


def session_family(db: Path, main_id: str) -> list[str]:
    """The main session plus every session in the db whose root ancestor is
    the main session (subagent children, recursively). Magic Context's
    hidden children (title prefix `magic-context-`) are excluded: their
    state lives in context.db, and they must never reach the viewer."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        rows = con.execute("SELECT id, parent_id, title FROM session").fetchall()
    except sqlite3.OperationalError:
        return [main_id]
    finally:
        con.close()
    parent = {sid: (pid or None) for sid, pid, _ in rows}
    titles = {sid: (title or "") for sid, _, title in rows}

    def root_of(sid: str) -> str:
        seen = set()
        while parent.get(sid) and sid not in seen:
            seen.add(sid)
            sid = parent[sid]
        return sid

    return [sid for sid in parent
            if (sid == main_id or root_of(sid) == main_id)
            and not titles.get(sid, "").startswith("magic-context-")]


# ----------------------------------------------------------------------------
# urlFile (JSON lines preferred; bare URL lines accepted)
# ----------------------------------------------------------------------------

def parse_url_file(path: str | None) -> list[dict]:
    """One entry per share: {id, url, status, gated} when JSON format,
    {url} for legacy bare lines. Malformed lines are skipped loudly."""
    if not path or not Path(path).exists():
        return []
    out: list[dict] = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        if line.startswith("{"):
            try:
                obj = json.loads(line)
                if isinstance(obj.get("url"), str) and obj["url"].startswith("http"):
                    out.append({
                        "id": str(obj.get("id") or ""),
                        "url": obj["url"],
                        "status": str(obj.get("status") or ""),
                        "gated": bool(obj.get("gated", False)),
                    })
                    continue
            except json.JSONDecodeError:
                pass
            print(f"note: urlFile line {n} is malformed JSON - skipped")
        elif line.startswith("http"):
            out.append({"id": "", "url": line, "status": "", "gated": False})
    return out


# ----------------------------------------------------------------------------
# OpenShare tool + dist fetching (from the repo at the bundle ref)
# ----------------------------------------------------------------------------

def bundle_ref() -> str:
    """The ref the bundle URL points at (OPENSHARE_BUNDLE_URL variable;
    absent = master, the released line)."""
    url = os.environ.get("OPENSHARE_BUNDLE_URL", "").strip() or DEFAULT_BUNDLE_URL
    m = re.search(rf"/{OPENSHARE_REPO}/([^/]+)/share-plugin/", url)
    return m.group(1) if m else "master"


def fetch_raw(ref: str, repo_path: str, dest: Path) -> None:
    url = f"https://raw.githubusercontent.com/{OPENSHARE_REPO}/{ref}/{repo_path}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        dest.write_bytes(r.read())
    if not dest.stat().st_size:
        raise RuntimeError(f"empty fetch: {repo_path}")


def fetch_tools(ref: str, names: list[str], workdir: Path) -> None:
    for repo_path in names:
        dest = workdir / Path(repo_path).name
        fetch_raw(ref, repo_path, dest)
    # the CLIs resolve their sibling imports relative to their own file
    (workdir / "node_modules").mkdir(exist_ok=True)


def resolve_dist_zip_url(ref: str) -> str | None:
    """viewer-dist release asset for the ref's channel: exact tag -> that
    release; dev/other branch -> newest prerelease carrying the asset;
    master -> newest stable. Refs with no release (docs-only) -> None."""
    api = f"https://api.github.com/repos/{OPENSHARE_REPO}/releases?per_page=40"
    with urllib.request.urlopen(urllib.request.Request(api, headers=UA), timeout=30) as r:
        releases = json.load(r)

    def asset(rel: dict) -> str | None:
        for a in rel.get("assets", []):
            if str(a.get("name", "")).startswith("viewer-dist-"):
                return a.get("browser_download_url")
        return None

    if ref.startswith("v"):
        for rel in releases:
            if rel.get("tag_name") == ref:
                return asset(rel)
        return None
    want_pre = ref not in ("master", "main")
    for rel in releases:
        if bool(rel.get("prerelease")) == want_pre and asset(rel):
            return asset(rel)
    for rel in releases:  # channel fallback: any release with the asset
        if asset(rel):
            return asset(rel)
    return None


def unsafe_zip_name(name: str, strip: int = 0) -> bool:
    """True for a zip entry that could escape the extraction directory."""
    if name.startswith(("/", "\\")) or "\\" in name:
        return True
    parts = name.split("/")[strip:]
    return any(p in ("..", "") or ":" in p or p.startswith("/") for p in parts)


def fetch_dist(ref: str, workdir: Path) -> Path | None:
    url = resolve_dist_zip_url(ref)
    if not url:
        print(f"note: no viewer-dist release asset for ref '{ref}' - offline snapshot unavailable")
        return None
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
            data = r.read()
        dist = workdir / "viewer-dist"
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            names = z.namelist()
            # flat layout (root index.html) extracts as-is; a single
            # wrapper directory is stripped
            if any(n == "index.html" for n in names):
                strip = 0
            else:
                top = {n.split("/")[0] for n in names if "/" in n}
                strip = 1 if len(top) == 1 else 0
            for n in names:
                if n.endswith("/"):
                    continue
                if unsafe_zip_name(n, strip):
                    raise RuntimeError(f"dist zip has an unsafe entry: {n[:80]}")
                parts = n.split("/")[strip:]
                if not parts:
                    continue
                dest = dist.joinpath(*parts)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(z.read(n))
        if not (dist / "index.html").exists():
            raise RuntimeError("dist zip missing index.html")
        return dist
    except Exception as exc:  # noqa: BLE001 - degrade, never fail the run
        print(f"note: viewer-dist fetch/extract failed ({exc}) - offline snapshot unavailable")
        return None


def auth_pair() -> tuple[str, str]:
    """Read-auth pair from the config secret (in-memory only, never printed)."""
    raw = os.environ.get("OPENSHARE_CONFIG", "").strip()
    if not raw:
        return "", ""
    try:
        cfg = json.loads(raw)
        return str(cfg.get("authLogin") or ""), str(cfg.get("authPassword") or "")
    except json.JSONDecodeError:
        return "", ""


def run_node(args: list[str], workdir: Path) -> subprocess.CompletedProcess:
    node = shutil.which("node")
    if not node:
        raise RuntimeError("node not found on PATH")
    return subprocess.run([node, *args], cwd=workdir, capture_output=True, timeout=420)


def build_snapshot_online(share_url: str, login: str, password: str,
                          workdir: Path) -> tuple[Path, str] | None:
    """Snapshot pulled from the worker by osh-snapshot.mjs (the worker is
    the asset source; no dist needed)."""
    try:
        fetch_tools(bundle_ref(), TOOLS_ONLINE, workdir)
        cmd = [str(workdir / "osh-snapshot.mjs"), share_url, "-o", str(workdir / "snapshot.html"), "--json"]
        if login and password:
            # creds ride argv; the config leaves are add-masked at boot so
            # they cannot appear in logs, and the tool never echoes them
            cmd += ["--login", f"{login}:{password}"]
        p = run_node(cmd, workdir)
        if p.returncode != 0:
            raise RuntimeError(f"exit {p.returncode}: {p.stderr.decode('utf-8', 'replace').strip()[:200]}")
        out = workdir / "snapshot.html"
        if not out.exists():
            raise RuntimeError("tool wrote no snapshot")
        detail = p.stdout.decode("utf-8", "replace").strip().splitlines()[-1] if p.stdout.strip() else ""
        return out, detail
    except Exception as exc:  # noqa: BLE001 - fall back to offline build
        print(f"note: online snapshot failed ({exc}) - trying offline build")
        return None


def build_snapshot_offline(exports: dict[str, dict], workdir: Path) -> Path | None:
    """Snapshot built locally from the raw exports: no worker, no share -
    tools + viewer dist fetched from the OpenShare repo/release."""
    try:
        ref = bundle_ref()
        dist = fetch_dist(ref, workdir)
        if not dist:
            return None
        fetch_tools(ref, TOOLS_OFFLINE, workdir)
        files = []
        for sid, export in exports.items():
            f = workdir / f"export-{sid}.json"
            f.write_text(json.dumps(export, ensure_ascii=False), encoding="utf-8")
            files.append(str(f))
        cmd = [str(workdir / "osh-snapshot-local.mjs"), *files,
               "--viewer", str(dist), "-o", str(workdir / "snapshot.html")]
        p = run_node(cmd, workdir)
        if p.returncode != 0:
            raise RuntimeError(f"exit {p.returncode}: {p.stderr.decode('utf-8', 'replace').strip()[:200]}")
        out = workdir / "snapshot.html"
        if not out.exists():
            raise RuntimeError("tool wrote no snapshot")
        return out
    except Exception as exc:  # noqa: BLE001 - degrade, never fail the run
        print(f"note: offline snapshot failed ({exc}) - artifact carries raw exports only")
        return None


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------

def _short(ident: str) -> str:
    """Log-safe short form: the share id IS the share URL slug - the raw
    value never appears in plaintext output, only inside the encrypted
    blob (and as a 6-char hint for eyeballing)."""
    return ident[:6] + "…" if len(ident) > 6 else ident


def _slug(value: str, fallback: str) -> str:
    """Filesystem/artifact-safe token for a lane or thread name."""
    s = re.sub(r"[^A-Za-z0-9._-]+", "-", (value or "").strip()).strip("-._")
    return s[:64] or fallback


def _opencode_version(path: str | None) -> str:
    """The opencode binary's version, recorded in meta for diagnostics."""
    exe = path or shutil.which("opencode")
    if not exe:
        return "unknown"
    try:
        p = subprocess.run([exe, "--version"], capture_output=True, timeout=30)
        line = (p.stdout or p.stderr).decode("utf-8", "replace").strip().splitlines()
        return line[0][:80] if line else "unknown"
    except Exception:  # noqa: BLE001 - diagnostics only
        return "unknown"


# Import rewrites some of these from the exporting environment; they are
# not part of a portable record (and stale permissions are a hazard).
_STRIP_SESSION_FIELDS = {
    "permission", "workspaceID", "workspace_id", "revert", "share",
    "share_url", "cost", "tokens", "tokens_input", "tokens_output",
    "tokens_reasoning", "tokens_cache_read", "tokens_cache_write",
}


def _prepare_exports(exports: dict[str, dict]) -> dict[str, dict]:
    """Strip per-environment session fields before sealing."""
    for export in exports.values():
        info = export.get("info")
        if isinstance(info, dict):
            for key in list(info):
                if key in _STRIP_SESSION_FIELDS:
                    info.pop(key, None)
    return exports


TOKEN_FIELDS = ("input", "output", "reasoning", "cache_read", "cache_write")


def _installed_skills() -> int:
    """Count the skill directories present for this run (names never leave).

    SKILLS_DIR is the mirrobot prompt-skill home; ~/.agents/skills is the
    content-pack home. Both may hold private skills, so only the count is
    reported.
    """
    roots = [Path.home() / ".agents" / "skills"]
    skills_dir = os.environ.get("SKILLS_DIR")
    if skills_dir:
        roots.append(Path(skills_dir))
    names = set()
    for root in roots:
        try:
            for child in root.iterdir():
                if child.is_dir() and (child / "SKILL.md").is_file():
                    names.add(child.name)
        except OSError:
            continue
    return len(names)


def _token_totals(exports: dict[str, dict]) -> dict:
    """Cumulative token/cost totals across the whole session family."""
    acc = {k: 0 for k in TOKEN_FIELDS}
    cost = 0.0
    for export in exports.values():
        for msg in export.get("messages") or []:
            info = (msg.get("info") or {}) if isinstance(msg, dict) else {}
            if info.get("role") != "assistant":
                continue
            tokens = info.get("tokens") or {}
            if isinstance(tokens, dict):
                for key in ("input", "output", "reasoning"):
                    value = tokens.get(key)
                    if isinstance(value, (int, float)):
                        acc[key] += int(value)
                cache = tokens.get("cache") or {}
                if isinstance(cache, dict):
                    for key in ("read", "write"):
                        value = cache.get(key)
                        if isinstance(value, (int, float)):
                            acc[f"cache_{key}"] += int(value)
            value = info.get("cost")
            if isinstance(value, (int, float)):
                cost += float(value)
    acc["cost"] = round(cost, 6)
    return acc


def _turn_totals(current: dict, prev_path: str | None) -> dict | None:
    """This turn's delta against the previous archive's totals.

    A resumed session carries the whole history, so the difference is the
    turn. Missing/unreadable previous totals (fresh session, first archive,
    compaction reset) fall back to None so the summary shows cumulative only
    instead of a bogus number.
    """
    if not prev_path:
        return None
    try:
        prev = json.loads(Path(prev_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(prev, dict):
        return None
    delta: dict = {}
    for key in (*TOKEN_FIELDS, "cost"):
        old = prev.get(key)
        if not isinstance(old, (int, float)):
            return None
        delta[key] = round(max(0.0, float(current.get(key, 0)) - float(old)), 6)
    return delta


KEEP_FILE_LIMIT = int(os.environ.get("MIRROBOT_KEEP_FILE_BYTES", str(256 * 1024)))
KEEP_TOTAL_LIMIT = int(os.environ.get("MIRROBOT_KEEP_TOTAL_BYTES", str(1024 * 1024)))


def _keep_capture(keep_dir: str | None) -> dict:
    """Carry the agent's between-turn folder inside the archive.

    Only regular files, relative paths, per-file and total caps. Anything
    over a cap is dropped with a warning; credentials are forbidden by the
    standing orders (this is a convenience store, not a secret store).
    """
    out: dict = {"files": {}, "bytes": 0, "dropped": []}
    if not keep_dir:
        return out
    root = Path(keep_dir)
    if not root.is_dir():
        return out
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        rel = path.relative_to(root).as_posix()
        if rel.startswith("../") or rel.startswith("/") or ".." in Path(rel).parts:
            out["dropped"].append(rel)
            continue
        size = path.stat().st_size
        if size > KEEP_FILE_LIMIT or out["bytes"] + size > KEEP_TOTAL_LIMIT:
            out["dropped"].append(rel)
            continue
        out["files"][rel] = base64.b64encode(path.read_bytes()).decode("ascii")
        out["bytes"] += size
    return out


MC_ARCHIVE_LIMIT = int(os.environ.get("MAGIC_CONTEXT_ARCHIVE_LIMIT_BYTES", str(50 * 1024 * 1024)))


def _mc_capture(mc_dir: str | None, sid: str) -> dict | None:
    """A consistent copy of the Magic Context store for the session archive.

    Returns None when MC never ran. A present-but-unusable store returns a
    dict with `present: false` and a reason, so the operator meta records why
    the next run falls back to native; it never carries a partial database.
    """
    raw = (mc_dir or os.environ.get("MAGIC_CONTEXT_STORAGE_DIR") or "").strip()
    if not raw:
        return None
    source = Path(raw) / "context.db"
    if not source.is_file():
        return None
    meta: dict = {"present": False}
    try:
        meta["source_size"] = source.stat().st_size
        if meta["source_size"] > MC_ARCHIVE_LIMIT:
            meta["reason"] = f"oversize ({meta['source_size']} bytes > {MC_ARCHIVE_LIMIT})"
            return meta
        tmp = Path(tempfile.mkdtemp(prefix="mirrobot-mc-"))
        copy = tmp / "context.db"
        files: dict[str, str] = {}
        used_vacuum = True
        try:
            conn = sqlite3.connect(str(source))
            try:
                conn.execute("PRAGMA busy_timeout=5000")
                conn.execute("VACUUM INTO ?", (str(copy),))
            finally:
                conn.close()
        except sqlite3.Error:
            used_vacuum = False
            for name in ("context.db", "context.db-wal", "context.db-shm"):
                p = Path(raw) / name
                if p.is_file():
                    files[name] = base64.b64encode(p.read_bytes()).decode("ascii")
        if used_vacuum and not copy.is_file():
            meta["reason"] = "copy failed"
            return meta
        check = copy if used_vacuum else None
        if check is not None:
            c = sqlite3.connect(f"file:{check}?mode=ro", uri=True)
            try:
                if (c.execute("PRAGMA quick_check").fetchone() or [""])[0] != "ok":
                    meta["reason"] = "integrity check failed"
                    return meta
                schema = int(c.execute("PRAGMA user_version").fetchone()[0] or 0)
                try:
                    row = c.execute("SELECT max(version) FROM schema_migrations").fetchone()
                    if row and row[0] is not None:
                        schema = max(schema, int(row[0]))
                except sqlite3.Error:
                    pass
                store_uuid = ""
                try:
                    row = c.execute(
                        "SELECT value FROM context_store_meta WHERE key='store_uuid'"
                    ).fetchone()
                    if row:
                        store_uuid = str(row[0] or "")
                except sqlite3.Error:
                    pass
                settle: dict = {}
                try:
                    row = c.execute(
                        "SELECT compartment_in_progress, wrapup_in_progress_state, "
                        "pending_compaction_marker_state FROM session_meta WHERE session_id=?",
                        (sid,),
                    ).fetchone()
                    if row:
                        settle = {
                            "compartment_in_progress": bool(row[0]),
                            "wrapup_in_progress": row[1] or None,
                            "pending_marker": bool(row[2]),
                        }
                except sqlite3.Error:
                    pass
            finally:
                c.close()
            data = check.read_bytes()
            files["context.db"] = base64.b64encode(data).decode("ascii")
        else:
            if "context.db" not in files:
                meta["reason"] = "copy failed"
                return meta
            data = base64.b64decode(files["context.db"])
            schema = 0
            settle = {}
        meta.update({
            "present": True,
            "schema": schema,
            "store_uuid": store_uuid if used_vacuum else "",
            "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "copy": "vacuum" if used_vacuum else "wal-set",
            "settle": settle,
        })
        return {"files": files, **meta}
    except Exception as exc:  # noqa: BLE001 - the export must not fail the run
        meta["reason"] = f"{type(exc).__name__}: {exc}"
        return meta
    finally:
        if 'tmp' in locals():
            shutil.rmtree(tmp, ignore_errors=True)


def main(argv: list[str]) -> int:
    # A previous attempt in the same job must not leave a stale failure note.
    try:
        _error_path().unlink(missing_ok=True)
    except OSError:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/tmp")
    ap.add_argument("--run-id", default=os.environ.get("GITHUB_RUN_ID", "local"))
    ap.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", "unknown/repo"))
    ap.add_argument("--db", default=None)
    ap.add_argument("--url-file", default=os.environ.get("OPENSHARE_URL_FILE"),
                    help="OpenShare urlFile (JSON lines preferred); first share feeds the summary + online snapshot")
    ap.add_argument("--opencode", default=None)
    ap.add_argument("--session-id", default=None,
                    help="export this session (default: newest ROOT in the db — correct for the "
                         "single-run runner db; use explicitly on dev machines)")
    ap.add_argument("--mc-dir", default=None,
                    help="Magic Context storage dir (default: MAGIC_CONTEXT_STORAGE_DIR)")
    ap.add_argument("--plain", action="store_true",
                    help="debug: also write the unencrypted payload JSON")
    ap.add_argument("--lane", default=os.environ.get("MIRROBOT_LANE", ""),
                    help="lane name for the artifact/state key (review, compliance, issue, reply, guest)")
    ap.add_argument("--thread", default=os.environ.get("MIRROBOT_THREAD", ""),
                    help="thread name for the artifact/state key (pr-12, issue-8, discussion-9, ...)")
    ap.add_argument("--attempt", default=os.environ.get("GITHUB_RUN_ATTEMPT", "1"))
    ap.add_argument("--head", default=os.environ.get("PR_HEAD_SHA", ""),
                    help="thread head SHA at run time (diagnostics; empty for issues)")
    ap.add_argument("--snapshot", default=os.environ.get("OPENSHARE_SNAPSHOT", "auto"),
                    choices=["auto", "always", "never"],
                    help="auto: offline snapshot only when no live share; always: also with a live share; never: no snapshot")
    ap.add_argument("--state-file", default="",
                    help="JSON delta cursor written by the context fetch; carried in the archive's state key")
    ap.add_argument("--prev-totals", default="",
                    help="JSON totals from the previous archive (session-state.py --totals-out); enables this-turn deltas")
    ap.add_argument("--keep-dir", default=os.environ.get("MIRROBOT_KEEP_DIR", "/tmp/mirrobot-keep"),
                    help="folder the agent keeps between turns; carried in the archive")
    args = ap.parse_args(argv[1:])

    pub = os.environ.get("SESSION_ARTIFACT_PUBKEY", "").strip()
    if not pub:
        sys.exit("error: SESSION_ARTIFACT_PUBKEY not set (repo secret)")
    state_key = os.environ.get("SESSION_STATE_KEY", "").strip()

    warnings: list[str] = []
    if not state_key:
        msg = ("SESSION_STATE_KEY is not set: the archive has no workflow envelope, "
               "so stateful resume is unavailable for this run")
        warnings.append(msg)
        print(f"::warning::{msg}")
    shares = parse_url_file(args.url_file)
    live = shares[0] if shares else None
    login, password = auth_pair()
    if live is not None:
        # the share id/url are capability locators: mask them job-wide and
        # keep plaintext prints to the 6-char hint (step summaries are NOT
        # covered by add-mask - live-caught)
        for secretish in (live["id"], live["url"]):
            if secretish and len(secretish) >= 8:
                print(f"::add-mask::{secretish}")
        if live["gated"]:
            print(f"share gate: login-gated (id {_short(live['id']) or 'n/a'}, status {live['status'] or 'n/a'})")
        elif login:
            msg = ("OpenShare share is NOT login-gated although read auth is configured "
                   "- check the worker's auth handling (gated=false)")
            warnings.append(msg)
            print(f"::warning::{msg}")
        else:
            print("note: share is ungated (no read auth configured in the config secret)")

    db = find_db(args.db)
    sid = args.session_id or newest_session_id(db)
    family = session_family(db, sid)
    if not family:
        sys.exit(f"error: session family resolved empty for {sid} - refusing to ship an empty artifact")
    print(f"session: {sid} (newest ROOT in {db}); family: {len(family)} session(s)")

    lane = _slug(args.lane, "local")
    thread = _slug(args.thread, f"session-{sid[:8]}")
    attempt = _slug(str(args.attempt), "1")
    stem = f"{lane}-{thread}-{args.run_id}-{attempt}"
    family_name = f"state-{stem}.enc"
    snapshot_name = f"snapshot-{stem}.enc"
    opencode_version = _opencode_version(args.opencode)
    print(f"lane: {lane}; thread: {thread}; attempt: {attempt}; opencode: {opencode_version}")

    exports: dict[str, dict] = {}
    for fsid in family:
        exports[fsid] = opencode_export(fsid, args.opencode)
    exports = _prepare_exports(exports)
    n_msgs = sum(1 for e in exports.values() for m in (e.get("messages") or []) if isinstance(m, dict))
    print(f"exported: {n_msgs} messages across {len(family)} session(s)")
    totals = _token_totals(exports)
    turn_totals = _turn_totals(totals, args.prev_totals)

    # Skill load report: the assembler writes the skills a run declared
    # required; the session log says which were actually loaded. A required
    # skill that never loaded is a silent quality drop, so it warns.
    required_path = Path(os.environ.get("RUNNER_TEMP", "/tmp")) / "mirrobot-skills-required.txt"
    required = []
    if required_path.is_file():
        required = sorted({
            line.strip()
            for line in required_path.read_text(encoding="utf-8", errors="replace").splitlines()
            if line.strip()
        })
    loaded = sorted({
        name
        for e in exports.values()
        for m in (e.get("messages") or [])
        if isinstance(m, dict)
        for p in (m.get("parts") or [])
        if isinstance(p, dict) and p.get("type") == "tool" and p.get("tool") == "skill"
        for name in [((p.get("state") or {}).get("input") or {}).get("name")]
        if isinstance(name, str) and name.startswith("mirrobot-")
    })
    print(f"skills loaded: {', '.join(loaded) if loaded else 'none'}")
    never_loaded = [s for s in required if s not in loaded]
    if never_loaded:
        msg = "required skill(s) never loaded: " + ", ".join(never_loaded)
        warnings.append(msg)
        print(f"::warning::{msg}")

    workdir = Path(tempfile.mkdtemp(prefix="osh-passive-"))
    snapshot_path: Path | None = None
    snapshot_src = None
    snapshot_note = None
    policy = args.snapshot
    if policy == "never":
        snapshot_note = "snapshot disabled (OPENSHARE_SNAPSHOT=never)"
    elif live is not None and policy == "auto":
        # A live share replaces the stored page: the decryptor can rebuild
        # or read it later, and the artifact quota stays free.
        snapshot_note = "snapshot not stored: live share exists (policy auto)"
    elif live is not None:
        snap = build_snapshot_online(live["url"], login, password, workdir)
        if snap:
            snapshot_path, snapshot_src = snap[0], "online"
        else:
            snapshot_path = build_snapshot_offline(exports, workdir)
            snapshot_src = "offline" if snapshot_path else None
    else:
        snapshot_path = build_snapshot_offline(exports, workdir)
        snapshot_src = "offline" if snapshot_path else None
    if snapshot_path:
        print(f"snapshot: {snapshot_src} ({snapshot_path.stat().st_size} bytes)")
    elif not snapshot_note:
        snapshot_note = "snapshot unavailable (see notes above); raw exports intact"

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    try:
        openssl_path = mrb3.find_openssl()
    except RuntimeError as exc:
        sys.exit(f"error: {exc}")

    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    snapshot_art_name = snapshot_name if snapshot_path else None
    if snapshot_path:
        snapshot_blob = mrb3.seal(snapshot_path.read_bytes(), pub, None, openssl_path)
        snapshot_art = out / snapshot_name
        snapshot_art.write_bytes(snapshot_blob)
        print(f"snapshot artifact: {snapshot_art} ({snapshot_art.stat().st_size} bytes)")

    mc = _mc_capture(args.mc_dir, sid)
    if mc is not None:
        if mc.get("present"):
            print(f"magic context: archived schema={mc.get('schema')} size={mc.get('size')} "
                  f"copy={mc.get('copy')}")
        else:
            warnings.append(f"magic context not archived: {mc.get('reason')}")
            print(f"::warning::magic context not archived: {mc.get('reason')}")
    mc_summary = None
    if mc is not None:
        mc_summary = {k: v for k, v in mc.items() if k != "files"}

    # Delta cursor: the next run diffs the thread against this snapshot. A
    # malformed cursor is dropped, never fatal; the next turn is simply full.
    state = None
    if args.state_file and Path(args.state_file).is_file():
        try:
            state = json.loads(Path(args.state_file).read_text(encoding="utf-8"))
            if not isinstance(state, dict) or not isinstance(state.get("v"), int):
                raise ValueError("not a cursor object")
        except Exception as exc:  # noqa: BLE001 - cursor is best-effort
            state = None
            warnings.append(f"delta cursor not archived: {exc}")
            print(f"::warning::delta cursor not archived ({exc}); the next turn runs full context")

    keep = _keep_capture(args.keep_dir)
    if keep["files"]:
        print(f"keep: archived {len(keep['files'])} file(s), {keep['bytes']} bytes")
    if keep["dropped"]:
        msg = "keep folder: dropped over-cap file(s): " + ", ".join(keep["dropped"][:10])
        warnings.append(msg)
        print(f"::warning::{msg}")

    archive = {
        "format": "mirrobot-archive",
        "v": 3,
        "meta": {
            "repo": args.repo,
            "run_id": str(args.run_id),
            "attempt": attempt,
            "lane": lane,
            "thread": thread,
            "session_id": sid,
            "head": args.head,
            "ts": ts,
            "opencode_version": opencode_version,
            "artifact": family_name,
            "snapshot": snapshot_src,
            "snapshot_artifact": snapshot_art_name,
            "snapshot_note": snapshot_note,
            "live": live,
            "mc": mc_summary,
            "keep": {"files": len(keep["files"]), "bytes": keep["bytes"]},
            "state": bool(state),
        },
        "skills": {"loaded": loaded, "required": required, "installed": _installed_skills()},
        "sessions": exports,
        "mc": mc,
        "keep": keep,
        "state": state,
        "totals": totals,
        "turn_totals": turn_totals,
    }
    payload = json.dumps(archive, ensure_ascii=False).encode("utf-8")
    blob = mrb3.seal(payload, pub, state_key or None, openssl_path)
    art = out / family_name
    art.write_bytes(blob)
    print(f"archive: {art} ({art.stat().st_size} bytes, xz+MRB3)")

    meta_payload = json.dumps({
        "v": 3,
        "kind": "meta",
        "repo": args.repo,
        "run_id": str(args.run_id),
        "attempt": attempt,
        "lane": lane,
        "thread": thread,
        "session_id": sid,
        "head": args.head,
        "ts": ts,
        "artifact": family_name,
        "snapshot": snapshot_src,
        "snapshot_artifact": snapshot_art_name,
        "snapshot_note": snapshot_note,
        "opencode_version": opencode_version,
        "key_id": mrb3.state_key_id(state_key) if state_key else "",
        "live": live,
        "mc": mc_summary,
    }, ensure_ascii=False).encode("utf-8")
    meta_blob = mrb3.wire(mrb3.seal(meta_payload, pub, None, openssl_path))

    (out / "share-link.enc").write_text(meta_blob + "\n", encoding="utf-8")
    live_desc = (f"live={_short(live['id']) or live['url']} status={live['status'] or '?'} "
                 f"gated={'yes' if live['gated'] else 'no'}") if live else "live=none"
    (out / "share-link.ctx").write_text(
        f"{args.repo} run {args.run_id} ({lane}/{thread}): {live_desc}, "
        f"snapshot={snapshot_src or 'none'}",
        encoding="utf-8",
    )
    (out / "artifact-names.txt").write_text(
        f"FAMILY={family_name}\n"
        f"SNAPSHOT={snapshot_art_name or ''}\n"
        f"LANE={lane}\n"
        f"THREAD={thread}\n"
        f"STATE_ENVELOPE={'true' if state_key else 'false'}\n",
        encoding="utf-8",
    )

    # Facts for the run-summary renderer. No live URL or share id: those are
    # capability locators and never belong in plaintext summary data.
    summary = {
        "v": 1,
        "lane": lane,
        "thread": thread,
        "repo": args.repo,
        "run_id": str(args.run_id),
        "attempt": attempt,
        "session_id": sid,
        "head": args.head,
        "ts": ts,
        "opencode_version": opencode_version,
        "sessions": len(exports),
        "messages": n_msgs,
        "family_artifact": family_name,
        "family_bytes": art.stat().st_size,
        "snapshot_artifact": snapshot_art_name or "",
        "snapshot_bytes": snapshot_art.stat().st_size if snapshot_path else 0,
        "snapshot": snapshot_src or "",
        "snapshot_note": snapshot_note or "",
        "live": ({"status": live.get("status") or "", "gated": bool(live.get("gated"))}
                 if live else None),
        "tokens": totals,
        "turn_tokens": turn_totals,
        "skills": {"loaded": loaded, "required": required, "installed": _installed_skills()},
        "mc": mc_summary,
        "keep": {"files": len(keep["files"]), "bytes": keep["bytes"]},
        "warnings": warnings,
    }
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"summary: {out / 'summary.json'}")
    meta = out / "session-meta.txt"
    meta_lines = [
        "session archive (MRB3, decrypt with decrypt_share_link.py):",
        f"MRB3 encrypted: {meta_blob}",
        f"artifact: {family_name}",
        f"snapshot artifact: {snapshot_art_name or 'none'}",
        f"session: {sid} lane={lane} thread={thread} attempt={attempt}",
        f"opencode: {opencode_version}",
        f"context: {live_desc}, snapshot={snapshot_src or 'none'}",
        f"skills loaded: {', '.join(loaded) if loaded else 'none'}",
    ]
    if mc_summary is not None:
        if mc_summary.get("present"):
            meta_lines.append(
                f"magic context: schema {mc_summary.get('schema')} "
                f"size {mc_summary.get('size')} copy {mc_summary.get('copy')}"
            )
        else:
            meta_lines.append(f"magic context: not archived ({mc_summary.get('reason')})")
    if snapshot_note:
        meta_lines.append(f"note: {snapshot_note}")
    meta_lines += [f"WARNING: {w}" for w in warnings]
    meta.write_text("\n".join(meta_lines) + "\n", encoding="utf-8")
    print(f"meta: {meta}")

    if args.plain:
        plain = out / f"state-{stem}.payload.json"
        plain.write_text(json.dumps(archive, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"debug plain: {plain}")

    shutil.rmtree(workdir, ignore_errors=True)
    return 0


ERROR_MARKER = "session-export-error.txt"


def _error_path() -> Path:
    return Path(os.environ.get("RUNNER_TEMP") or tempfile.gettempdir()) / ERROR_MARKER


def _record_failure(reason: str) -> None:
    """Leave the reason where the run summary step can surface it: a failed
    export must never degrade the summary to silence."""
    try:
        _error_path().write_text((reason or "session export failed").strip() + "\n",
                                 encoding="utf-8")
    except OSError:
        pass


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv))
    except SystemExit as e:
        if e.code not in (0, None):
            _record_failure(e.code if isinstance(e.code, str)
                            else f"session export exited with code {e.code}")
        raise
    except Exception as e:  # noqa: BLE001 - the summary must carry the reason
        _record_failure(f"unexpected error: {type(e).__name__}: {e}")
        raise
