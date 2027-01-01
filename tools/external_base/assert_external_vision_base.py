"""pytest plugin for the retail-vision `external-base` job (prototype).

Runs inside the test process, after collection, so it sees the modules the
tests really imported.  Clear the environment first, then set only these:

  VB_EXPECT_MODE     run | collect   (collect: for the pip-by-tag job, --collect-only)
  VB_EXPECT_VERSION  0.2.1
  VB_EXPECT_COMMIT   <40 hex>
  VB_EXPECT_TESTS    <file with one node id per line>
  PYTHONPATH         <directory of this file, and nothing else>

  pytest -p assert_external_vision_base core-py/retail_core/tests

In run mode every listed test must pass exactly once; the counts come from the
test reports themselves, not from the terminal reporter.
"""
from collections import Counter
from importlib import metadata
import json
import os
from pathlib import Path
import sys
import sysconfig

import pytest

EXPECT = {k: os.environ[f"VB_EXPECT_{k}"] for k in ("MODE", "VERSION", "COMMIT", "TESTS")}
TESTS = [line for line in Path(EXPECT["TESTS"]).read_text().split("\n") if line]
passed = Counter()
problems = []


def compare(actual: Counter, what: str) -> list[str]:
    """The listed ids and the actual ids must match one to one."""
    out = [f"{what} {sum(actual.values())} tests, {len(actual)} distinct, expected {len(TESTS)}"
           ] if not sum(actual.values()) == len(actual) == len(TESTS) else []
    out += [f"{what} {n} times: {t}" for t, n in sorted(actual.items()) if n != 1]
    out += [f"not {what}: {t}" for t in sorted(set(TESTS) - set(actual))]
    return out + [f"not in the list: {t}" for t in sorted(set(actual) - set(TESTS))]


def pytest_collection_finish(session):
    errors = [] if len(TESTS) == len(set(TESTS)) else ["the expected list has duplicates"]
    if EXPECT["MODE"] not in ("run", "collect") or session.config.option.collectonly != (EXPECT["MODE"] == "collect"):
        errors.append(f"VB_EXPECT_MODE={EXPECT['MODE']} does not match --collect-only")
    site = Path(sysconfig.get_paths()["purelib"]).resolve() / "vision_base"
    loaded = {n: m for n, m in sys.modules.items() if n.split(".")[0] == "vision_base"}
    errors += [] if "vision_base" in loaded else ["no collected test imported vision_base"]
    errors += [f"{n} loaded from {m.__file__}" for n, m in sorted(loaded.items())
               if getattr(m, "__file__", None) and site not in Path(m.__file__).resolve().parents]
    dist = metadata.distribution("vision-base")
    origin = json.loads(dist.read_text("direct_url.json") or "{}")
    versions = {dist.version, getattr(loaded.get("vision_base"), "__version__", None)}
    if versions != {EXPECT["VERSION"]}:
        errors.append(f"version {versions}")
    commit = origin.get("vcs_info", {}).get("commit_id")
    if commit != EXPECT["COMMIT"]:
        errors.append(f"installed from commit {commit}, origin {origin}")
    errors += compare(Counter(item.nodeid for item in session.items), "collected")
    if errors:
        raise pytest.UsageError("external vision-base check failed:\n  " + "\n  ".join(errors))
    print(f"\nexternal vision-base OK: {len(loaded)} modules, {versions}, {commit}, {len(session.items)} tests")


def pytest_deselected(items):
    problems.extend(f"deselected: {item.nodeid}" for item in items)


def pytest_runtest_logreport(report):
    if hasattr(report, "wasxfail"):
        problems.append(f"xfail/xpass: {report.nodeid}")
    elif report.outcome != "passed":
        problems.append(f"{report.outcome} in {report.when}: {report.nodeid}")
    elif report.when == "call":
        passed[report.nodeid] += 1


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session):
    if EXPECT["MODE"] == "run":
        problems.extend(compare(passed, "passed"))
    if problems:
        print("\nexternal vision-base check failed:\n  " + "\n  ".join(problems[:20]), file=sys.stderr)
        session.exitstatus = session.exitstatus or 1
    elif EXPECT["MODE"] == "run":
        print(f"\nexternal vision-base OK: {len(passed)} tests passed exactly once")
