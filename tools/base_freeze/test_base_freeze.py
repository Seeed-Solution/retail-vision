"""Tests for verify_frozen_base.py on trees derived from the real baseline.

Needs the baseline commit 019f7b54 in the object store (CI fetches it) and fails
without it.  Trees are built in a throwaway repository that borrows the objects,
so nothing in this checkout is touched.

This file lives here, not in tests/: tests/ is part of the frozen set.
"""
import os
from pathlib import Path
import subprocess
import sys

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import verify_frozen_base as vfb  # noqa: E402

BASELINE = "019f7b545776f609080cb688432221ef340f2a7a"
LISTED = [line.split("\t") for line in (HERE / "rv4_delete_manifest_v1.tsv").read_text().splitlines()]
ADD_395 = {path: (mode, blob) for mode, blob, path in LISTED}
DROP_395 = dict.fromkeys(ADD_395)
NEW_DIR = {f"{vfb.NEW}/{name}": entry for name, entry in vfb.NLOHMANN.items()}
OLD_DIR = {f"{vfb.OLD}/{name}": entry for name, entry in vfb.NLOHMANN.items()}
TEXT = ("100644", b"changed\n")


class Trees:
    """Builds tree objects; an edit maps a path to (mode, blob id or bytes), or None to remove it."""

    def __init__(self, path):
        objects = subprocess.run(["git", "-C", HERE, "rev-parse", "--path-format=absolute", "--git-path", "objects"],
                                 check=True, capture_output=True, text=True).stdout.strip()
        self.path = str(path)
        subprocess.run(["git", "init", "-q", self.path], check=True)
        (path / ".git/objects/info/alternates").write_text(objects + "\n")
        freeze = {vfb.FREEZE_DIR + p.name: ("100644", p.read_bytes()) for p in HERE.glob("*.*") if p.is_file()}
        self.s1 = self.edit(BASELINE, freeze)
        self.s2 = self.edit(self.s1, {**dict.fromkeys(OLD_DIR), **NEW_DIR})
        self.s3 = self.edit(self.s2, DROP_395)
        self.state = {1: self.s1, 2: self.s2, 3: self.s3}

    def git(self, *args, stdin=b""):
        return subprocess.run(["git", "-C", self.path, *args], input=stdin, check=True,
                              capture_output=True).stdout.decode().strip()

    def edit(self, tree, changes):
        self.git("read-tree", tree)
        lines = []
        for path, entry in changes.items():
            mode, blob = entry or ("0", "0" * 40)
            if isinstance(blob, bytes):
                blob = self.git("hash-object", "-w", "--stdin", stdin=blob)
            lines.append(f"{mode} {blob}\t{path}\0")
        self.git("update-index", "-z", "--index-info", stdin="".join(lines).encode())
        return self.git("write-tree")


@pytest.fixture(scope="module")
def trees(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        for name in [n for n in os.environ if n.startswith("GIT_")]:
            patch.delenv(name)
        yield Trees(tmp_path_factory.mktemp("freeze"))


@pytest.fixture
def run(trees, capsys):
    def call(base, head, *extra, command="--check"):
        failed = vfb.main([command, trees.path, base, head, *extra])
        return bool(failed), capsys.readouterr().out
    return call


def test_list_is_what_the_rules_select_from_the_baseline(trees, tmp_path):
    assert len(ADD_395) == len(LISTED) == 395
    assert not vfb.main(["--write", trees.path, BASELINE, str(tmp_path / "list.tsv")])
    assert (tmp_path / "list.tsv").read_bytes() == (HERE / "rv4_delete_manifest_v1.tsv").read_bytes()


@pytest.mark.parametrize("before, after, extra", [
    (1, 1, ()), (2, 2, ()), (3, 3, ()), (1, 2, ()),
    (2, 3, ("--authorize", "rv4")), (3, 2, ("--authorize", "reverse")), (2, 1, ("--authorize", "reverse"))])
def test_allowed_steps(trees, run, before, after, extra):
    assert run(trees.state[before], trees.state[after], *extra) == (
        False, f"OK: state {before} -> {after}, 395 listed files\n")


@pytest.mark.parametrize("before, after, extra, message", [
    (2, 3, (), "needs --authorize rv4"),
    (2, 3, ("--authorize", "reverse"), "needs --authorize rv4"),
    (3, 2, (), "needs --authorize reverse"),
    (3, 2, ("--authorize", "rv4"), "needs --authorize reverse"),
    (2, 1, (), "needs --authorize reverse"),
    (1, 3, ("--authorize", "rv4"), "not an allowed step"),
    (3, 1, ("--authorize", "reverse"), "not an allowed step")])
def test_refused_steps(trees, run, before, after, extra, message):
    failed, out = run(trees.state[before], trees.state[after], *extra)
    assert failed and message in out


def test_delete_command_accepts_only_the_rv4_step(trees, run):
    assert run(trees.s2, trees.s3, command="--delete")[0] is False
    for base, head in ((trees.s1, trees.s3), (trees.s2, trees.s2), (trees.s3, trees.s2)):
        assert run(base, head, command="--delete")[0] is True


@pytest.mark.parametrize("command, extra", [("--check", ("--authorize", "rv4")), ("--delete", ())])
def test_deleting_the_list_without_rv3_is_refused(trees, run, command, extra):
    failed, out = run(trees.s1, trees.edit(trees.s1, DROP_395), *extra, command=command)
    assert failed and "RV-3 was skipped" in out


LICENSE = "LICENSE.MIT"
BAD_TREES = {
    "only LICENSE.MIT moved": (1, {f"{vfb.OLD}/{LICENSE}": None, f"{vfb.NEW}/{LICENSE}": vfb.NLOHMANN[LICENSE]},
                               "exactly the 3 files in one directory"),
    "extra.hpp in the old directory": (1, {f"{vfb.OLD}/extra.hpp": TEXT}, "exactly the 3 files in one directory"),
    "extra.hpp in the new directory": (2, {f"{vfb.NEW}/extra.hpp": TEXT}, "exactly the 3 files in one directory"),
    "both directories": (1, NEW_DIR, "exactly the 3 files in one directory"),
    "json.hpp edited": (2, {f"{vfb.NEW}/json.hpp": TEXT}, "exactly the 3 files in one directory"),
    "frozen file edited": (1, {"core-cpp/vb/src/runtime.cpp": TEXT}, "frozen file differs"),
    "frozen file removed": (1, {"tools/vb_parity.py": None}, "frozen file differs"),
    "frozen file mode": (1, {"tools/vb_parity.py": ("100755", ADD_395["tools/vb_parity.py"][1])},
                         "frozen file differs"),
    "file added to a frozen directory": (1, {"tests/test_new.py": TEXT}, "frozen file differs"),
    "new line_cross fixture": (1, {"contracts/fixtures/vb/analyzers/line_cross_new.json": TEXT},
                               "frozen file differs"),
    "base file back after RV-4": (3, {"core-cpp/vb/new.cpp": TEXT}, "frozen file differs"),
    "shared fixture removed": (1, {"contracts/fixtures/vb/letterbox_cases.json": None}, "missing shared file"),
    "rules edited": (1, {vfb.RULES: TEXT}, "HEAD changes"),
    "list edited": (1, {vfb.MANIFEST: TEXT}, "HEAD changes"),
    "checker edited": (1, {vfb.FREEZE_DIR + "verify_frozen_base.py": TEXT}, "HEAD changes"),
    "checker directory extended": (1, {vfb.FREEZE_DIR + "fnmatch.py": TEXT}, "HEAD changes"),
}


@pytest.mark.parametrize("name", BAD_TREES)
def test_bad_trees_are_refused(trees, run, name):
    state, changes, message = BAD_TREES[name]
    base = trees.state[state]
    failed, out = run(base, trees.edit(base, changes))
    assert failed and message in out


def test_head_cannot_excuse_a_change_by_editing_its_own_list(trees, run):
    shorter = "".join(f"{m}\t{b}\t{p}\n" for m, b, p in LISTED if p != "tools/vb_parity.py").encode()
    head = trees.edit(trees.s1, {"tools/vb_parity.py": None, vfb.MANIFEST: ("100644", shorter)})
    failed, out = run(trees.s1, head)
    assert failed and "HEAD changes" in out and "frozen file differs: tools/vb_parity.py" in out


@pytest.mark.parametrize("before, after, authorize", [(2, 3, "rv4"), (3, 2, "reverse")])
def test_deletion_and_its_revert_carry_nothing_else(trees, run, before, after, authorize):
    failed, out = run(trees.state[before], trees.edit(trees.state[after], {"README.md": TEXT}), "--authorize", authorize)
    assert failed and "README.md" in out


def test_partial_deletion_is_refused(trees, run):
    head = trees.edit(trees.s2, dict(list(DROP_395.items())[:-1]))
    assert run(trees.s2, head, "--authorize", "rv4")[0] is True


def test_retail_files_stay_editable(trees, run):
    edits = dict.fromkeys(["README.md", "CHANGELOG.md", "contracts/fixtures/vb/letterbox_cases.json",
                           "core-py/retail_core/app.py", ".github/workflows/ci.yml"], TEXT)
    assert run(trees.s1, trees.edit(trees.s1, edits))[0] is False


def test_base_without_rules_is_refused(trees, run):
    failed, out = run(BASELINE, trees.s1)
    assert failed and "trusted rules are missing" in out


@pytest.mark.parametrize("argv", [[], ["--check", ".", "HEAD"], ["--check", ".", "a", "b", "--authorize", "yes"]])
def test_bad_arguments_fail(argv):
    result = subprocess.run([sys.executable, HERE / "verify_frozen_base.py", *argv], capture_output=True, text=True)
    assert result.returncode == 1 and "verify_frozen_base.py --check" in result.stderr
