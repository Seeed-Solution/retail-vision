#!/usr/bin/env bash
# Delete the in-tree vision base, so that only an installed vision-base can be
# imported. For CI and other throwaway checkouts: the deletions are staged.
#
# Only files whose path, mode and content match the freeze list are deleted.
# Files added later stay, also when they reuse a path from the list.
set -euo pipefail
cd "$(dirname "$0")/../.."
list=tools/base_freeze/rv4_delete_manifest_v1.tsv

# The list goes away after the base itself. Without it there must be no copy left.
if [ ! -f "$list" ]; then
  for copy in core-py/vision_base core-cpp/vb; do
    if [ -e "$copy" ]; then
      echo "$list is missing but $copy is still there" >&2
      exit 1
    fi
  done
  echo "no in-tree base"
  exit 0
fi

# Both sides as "mode<TAB>blob<TAB>path"; print the paths of the common lines.
frozen=$(git ls-files --stage | awk -F '\t' '
  NR == FNR { want[$0]; next }
  { split($1, entry, " "); line = entry[1] FS entry[2] FS $2 }
  entry[3] == 0 && line in want { print $2 }' "$list" -)

if [ -n "$frozen" ]; then
  printf '%s\n' "$frozen" | git --literal-pathspecs rm -q --pathspec-from-file=-
fi

if [ -e core-py/vision_base ]; then
  echo "core-py/vision_base is still there" >&2
  exit 1
fi
