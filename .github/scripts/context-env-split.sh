#!/usr/bin/env bash
# Split a GITHUB_ENV-format stream into per-variable files.
#
# Usage: context-env-split.sh <stream-file> <output-dir>
#
# Each `NAME<<DELIM ... DELIM` block or `NAME=value` line becomes
# <output-dir>/NAME, holding the value exactly as GITHUB_ENV would apply it
# (block lines joined by newlines). Consumers read a variable with
# `export NAME="$(cat <output-dir>/NAME)"` inside their own step, so large
# context never enters the job environment and never appears in a later
# step's log.
set -euo pipefail

stream=$1
out_dir=$2

[ -f "$stream" ] || { echo "context-env-split: no stream at $stream" >&2; exit 1; }
mkdir -p "$out_dir"

name=""
delim=""
first=""
while IFS= read -r line || [ -n "$line" ]; do
  if [ -z "$name" ]; then
    case "$line" in
      *'<<'*)
        candidate=${line%%<<*}
        if printf '%s' "$candidate" | grep -qE '^[A-Z_][A-Z0-9_]*$'; then
          name=$candidate
          delim=${line#*<<}
          : > "$out_dir/$name"
          first=1
        fi
        ;;
      *=*)
        candidate=${line%%=*}
        if printf '%s' "$candidate" | grep -qE '^[A-Z_][A-Z0-9_]*$'; then
          printf '%s' "${line#*=}" > "$out_dir/$candidate"
        fi
        ;;
    esac
  elif [ "$line" = "$delim" ]; then
    name=""
    delim=""
  elif [ -n "$first" ]; then
    printf '%s' "$line" >> "$out_dir/$name"
    first=""
  else
    printf '\n%s' "$line" >> "$out_dir/$name"
  fi
done < "$stream"
