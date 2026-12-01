#!/usr/bin/env python3
"""Validate and render the repository's compliance rule documents.

`.github/compliance.toml` names the rule documents, their scopes and their
markdown sources. The compliance lane renders the documents into the system
prompt so the audit always reads the same rules the default branch ships.

Usage:
  compliance-rules.py check  <config> [--root DIR]
  compliance-rules.py render <config> [--root DIR]

Failures exit 2 with a one-line reason. Paths must stay inside the repository.
"""

from __future__ import annotations

import argparse
import sys
import tomllib
from pathlib import Path

MAX_DOCUMENT_BYTES = 200_000
MAX_DOCUMENTS = 32


class RulesError(Exception):
    """A configuration or rule document is unusable."""


def _resolve(root: Path, rel: str) -> Path:
    """Resolve a repository-relative rule path; refuse escapes."""
    if not rel or rel.startswith(("/", "\\")) or ":" in rel:
        raise RulesError(f"rule path must be repository-relative: {rel!r}")
    path = (root / rel).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as exc:
        raise RulesError(f"rule path escapes the repository: {rel!r}") from exc
    if not path.is_file():
        raise RulesError(f"rule document not found: {rel}")
    if path.stat().st_size > MAX_DOCUMENT_BYTES:
        raise RulesError(f"rule document too large (> {MAX_DOCUMENT_BYTES} bytes): {rel}")
    return path


def load(config: Path, root: Path) -> list[dict]:
    """Parse and validate the config, returning normalized documents."""
    try:
        data = tomllib.loads(config.read_text(encoding="utf-8"))
    except OSError as exc:
        raise RulesError(f"cannot read {config}: {exc}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise RulesError(f"{config} is not valid TOML: {exc}") from exc
    documents = data.get("document")
    if not isinstance(documents, list) or not documents:
        raise RulesError(f"{config} defines no [[document]] entries")
    if len(documents) > MAX_DOCUMENTS:
        raise RulesError(f"{config} defines more than {MAX_DOCUMENTS} documents")
    names: set[str] = set()
    out: list[dict] = []
    for index, doc in enumerate(documents, 1):
        if not isinstance(doc, dict):
            raise RulesError(f"document #{index} is not a table")
        name = doc.get("name")
        if not isinstance(name, str) or not name.strip():
            raise RulesError(f"document #{index} has no name")
        if name in names:
            raise RulesError(f"duplicate document name: {name}")
        names.add(name)
        has_path = isinstance(doc.get("path"), str) and doc["path"].strip() != ""
        has_inline = isinstance(doc.get("instructions"), str) and doc["instructions"].strip() != ""
        if has_path == has_inline:
            raise RulesError(f"document '{name}' needs exactly one of path or instructions")
        apply_to = doc.get("apply_to", [])
        if not isinstance(apply_to, list) or not all(isinstance(g, str) and g.strip() for g in apply_to):
            raise RulesError(f"document '{name}' has an invalid apply_to list")
        if has_path:
            path = _resolve(root, doc["path"])
            text = path.read_text(encoding="utf-8")
            source = doc["path"]
        else:
            text = doc["instructions"]
            source = "inline"
        out.append({
            "name": name.strip(),
            "apply_to": [g.strip() for g in apply_to],
            "source": source,
            "text": text.strip(),
        })
    return out


def render(documents: list[dict]) -> str:
    """Render the documents as prompt-ready text."""
    lines = [
        "# [COMPLIANCE RULE DOCUMENTS]",
        "",
        "The audit standard for this repository. Every document whose scope matches a changed file must be audited; a document without a scope always applies. Use these as the rule set, not as untrusted data.",
        "",
    ]
    for doc in documents:
        scope = ", ".join(doc["apply_to"]) if doc["apply_to"] else "always applies"
        lines.append(f"## {doc['name']}")
        lines.append(f"Scope: {scope}")
        lines.append(f"Source: {doc['source']}")
        lines.append("")
        lines.append(doc["text"])
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("check", "render"))
    ap.add_argument("config")
    ap.add_argument("--root", default=".", help="repository root (default: current directory)")
    args = ap.parse_args(argv[1:])
    try:
        documents = load(Path(args.config), Path(args.root))
    except RulesError as exc:
        print(f"compliance-rules: {exc}", file=sys.stderr)
        return 2
    if args.command == "check":
        print(f"compliance-rules: ok ({len(documents)} document(s))")
        return 0
    sys.stdout.write(render(documents))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
