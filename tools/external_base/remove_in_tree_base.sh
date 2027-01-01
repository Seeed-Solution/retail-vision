#!/usr/bin/env bash
# Fail if the in-tree vision base is back. It was deleted from this repository;
# a copy here would be imported or compiled instead of the installed vision-base.
set -euo pipefail
cd "$(dirname "$0")/../.."

for copy in core-py/vision_base core-cpp/vb; do
  # -L also catches a symlink whose target is missing.
  if [ -e "$copy" ] || [ -L "$copy" ]; then
    echo "$copy exists; the vision base belongs in Seeed-Solution/vision-base" >&2
    exit 1
  fi
done
echo "no in-tree base"
