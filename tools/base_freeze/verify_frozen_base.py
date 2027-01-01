#!/usr/bin/env python3
"""Freeze check for the in-tree vision base in retail-vision (RV-1 to RV-4).

  verify_frozen_base.py --write  REPO SRC MANIFEST     build the list from SRC (019f7b54)
  verify_frozen_base.py --check  REPO BASE HEAD [--authorize rv4|reverse]
  verify_frozen_base.py --delete REPO BASE HEAD        same as --check, and BASE..HEAD must be RV-4

The tree must be in exactly one of three states, in BASE and in HEAD:

  state  395 listed files   nlohmann (3 files)
    1    unchanged          old directory only
    2    unchanged          new directory only     (after RV-3)
    3    all absent         new directory only     (after RV-4)

Allowed: no change of state; 1->2; 2->3 with "--authorize rv4" (decision D3);
2->1 and 3->2 with "--authorize reverse".  2->3 and 3->2 must delete or add
exactly the 395 files and change nothing else.

The rules and the list are read from BASE (FREEZE_DIR), never from HEAD, and HEAD
may not change them.  CI must also run the copy of this script taken from BASE:
  git show "$BASE:tools/base_freeze/verify_frozen_base.py" > "$RUNNER_TEMP/freeze.py"

This supports the review of the full diff; it does not replace it.
"""
import fnmatch
from pathlib import Path
import subprocess
import sys

FREEZE_DIR = "tools/base_freeze/"
RULES, MANIFEST = FREEZE_DIR + "filter_repo_paths_v1.txt", FREEZE_DIR + "rv4_delete_manifest_v1.tsv"
OLD, NEW = "core-cpp/vb/third_party/nlohmann", "core-cpp/third_party/nlohmann"
NLOHMANN = {
    "LICENSE.MIT": ("100644", "1c1f7a690d815db3a79ea3d4c9138a497e2e7702"),
    "THIRD_PARTY.md": ("100644", "0ed5fff81dc4a8fd2d995d767d04897fd35be795"),
    "json.hpp": ("100644", "8b72ea6539f40e4e3f7762d17e30c67f2a8308ed"),
}
# Extracted files that stay in retail-vision and may be edited there.
SHARED = {"LICENSE", ".gitignore", "CHANGELOG.md",
          "core-py/retail_core/tests/fixtures/tracker_sequence.json",
          "contracts/fixtures/vb/letterbox_cases.json"} | {
    f"contracts/fixtures/vb/analyzers/line_cross_{name}.json" for name in (
        "b4_coasting", "backward", "basic", "endpoint_bypass", "low_fps",
        "min_frames", "min_travel", "on_line_jitter", "reborn", "reverse")}
AUTHORIZATION = {(1, 2): None, (2, 3): "rv4", (2, 1): "reverse", (3, 2): "reverse"}


def git(repo, *args):
    return subprocess.run(["git", "-C", repo, *args], check=True, capture_output=True).stdout


def tree(repo, rev):
    out = {}
    for rec in filter(None, git(repo, "ls-tree", "-r", "-z", "--full-tree", rev).split(b"\0")):
        meta, path = rec.split(b"\t", 1)
        mode, _, blob = meta.decode().split()
        out[path.decode()] = (mode, blob)
    return out


def under(path, directory):
    return path == directory or path.startswith(directory + "/")


def split_tree(files, rules_text):
    """(files to be deleted by RV-4, nlohmann in the old place, nlohmann in the new place)"""
    rules = [r for r in rules_text.split("\n") if r and "==>" not in r]

    def selected(path):
        return any(fnmatch.fnmatchcase(path, r[5:]) if r.startswith("glob:")
                   else path == r or r.endswith("/") and path.startswith(r) for r in rules)

    old = {p: v for p, v in files.items() if under(p, OLD)}
    new = {p: v for p, v in files.items() if under(p, NEW)}
    base = {p: v for p, v in files.items() if selected(p) and p not in SHARED and p not in old}
    return base, old, new


def state(files, rules_text, want):
    """Return (state, errors); state is None when the tree fits none of the three."""
    base, old, new = split_tree(files, rules_text)
    errors = [f"missing shared file: {p}" for p in sorted(SHARED - set(files))]
    if base:
        errors += [f"frozen file differs: {p}: {base.get(p)} != {want.get(p)}"
                   for p in sorted(set(want) | set(base)) if base.get(p) != want.get(p)]
    in_old = old == {f"{OLD}/{n}": v for n, v in NLOHMANN.items()} and not new
    in_new = new == {f"{NEW}/{n}": v for n, v in NLOHMANN.items()} and not old
    if not in_old and not in_new:
        errors.append(f"nlohmann must be exactly the 3 files in one directory, got {sorted(old) + sorted(new)}")
    elif in_old and not base:
        errors.append("base files are gone but nlohmann is still in the old directory (RV-3 was skipped)")
    return (None if errors else 1 if in_old else 2 if base else 3), errors


def exact_change(repo, base, head, want, status):
    raw = git(repo, "diff", "--no-renames", "--name-status", "-z", base, head).split(b"\0")[:-1]
    seen = {p.decode(): s.decode() for s, p in zip(raw[::2], raw[1::2], strict=True)}
    return ([f"expected only {status}: {s} {p}" for p, s in sorted(seen.items()) if s != status]
            + [f"unexpected path: {p}" for p in sorted(set(seen) - set(want))]
            + [f"path not changed: {p}" for p in sorted(set(want) - set(seen))])


def check(repo, base, head, authorize=None, only=None):
    try:
        rules = git(repo, "show", f"{base}:{RULES}").decode()
        rows = [line.split("\t") for line in git(repo, "show", f"{base}:{MANIFEST}").decode().splitlines()]
    except subprocess.CalledProcessError:
        print(f"{base} has no {FREEZE_DIR}: the trusted rules are missing")
        return True
    want = {path: (mode, blob) for mode, blob, path in rows}
    trees = tree(repo, base), tree(repo, head)
    frozen = [{p: v for p, v in t.items() if p.startswith(FREEZE_DIR)} for t in trees]
    errors = [] if frozen[0] == frozen[1] else [f"HEAD changes {FREEZE_DIR}"]
    (before, e1), (after, e2) = (state(t, rules, want) for t in trees)
    errors += [f"BASE: {e}" for e in e1] + [f"HEAD: {e}" for e in e2]
    step = (before, after)
    if not errors:
        if only and step != only:
            errors.append(f"state {before} -> {after}, expected {only[0]} -> {only[1]}")
        elif before != after:
            if step not in AUTHORIZATION:
                errors.append(f"state {before} -> {after} is not an allowed step")
            elif AUTHORIZATION[step] not in (None, authorize):
                errors.append(f"state {before} -> {after} needs --authorize {AUTHORIZATION[step]}")
            if 3 in step:
                errors += exact_change(repo, base, head, want, "D" if after == 3 else "A")
    print("\n".join(errors[:20]) or f"OK: state {before} -> {after}, {len(want)} listed files")
    return bool(errors)


def write(repo, src, manifest):
    rules = Path(__file__).with_name("filter_repo_paths_v1.txt").read_text()
    rows = sorted(split_tree(tree(repo, src), rules)[0].items())
    Path(manifest).write_text("".join(f"{m}\t{b}\t{p}\n" for p, (m, b) in rows))
    print(f"{len(rows)} paths")


def main(argv):
    if len(argv) == 4 and argv[0] == "--write":
        return write(*argv[1:])
    if len(argv) == 4 and argv[0] == "--delete":
        return check(*argv[1:], authorize="rv4", only=(2, 3))
    if len(argv) == 4 and argv[0] == "--check":
        return check(*argv[1:])
    if len(argv) == 6 and argv[0] == "--check" and argv[4] == "--authorize" and argv[5] in ("rv4", "reverse"):
        return check(*argv[1:4], authorize=argv[5])
    return __doc__


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
