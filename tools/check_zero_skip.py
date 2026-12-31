#!/usr/bin/env python3
"""Shared zero-skip gate for CTest and Pytest (used by both CI and local audits).

Enforces:
1. CTest registered test list vs JUnit XML executed tests (minus explicit
   --exclude-test items), zero skipped / failed / notrun / exit-code-77 tests.
2. Verbose CTest stdout scanned with a case-insensitive whole-word regex for
   ``skip`` / ``skipped`` (does NOT false-positive on ``rate_skipped``) plus
   ``***Skipped``, ``Not Run``, ``return 77`` / ``exit code 77``. Only explicit
   ``--allow-subcheck`` exact lines (after stripping optional CTest prefix
   ``<N>: ``) are exempted (e.g. host JPEG=OFF build handing off
   ``test_sources`` JPEG encode check to full JPEG=ON build).
3. Required positive markers (``--require-marker``) must appear in the CTest
   verbose log (e.g. ``snapshot: crop bounds enforced`` in the JPEG=ON build).
4. Pytest JUnit XMLs must have zero skipped, zero failures, and zero errors.
"""
from __future__ import annotations

import argparse
import pathlib
import re
import sys
import xml.etree.ElementTree as ET

SKIP_WORD_RE = re.compile(
    r"(?<![A-Za-z0-9_])(skip|skipped)(?![A-Za-z0-9_])"
    r"|\*\*\*Skipped|Not Run|\breturn\s+77\b|\bexit\s+code\s+77\b",
    re.IGNORECASE,
)


def parse_ctest_list(text: str) -> list[str]:
    names: list[str] = []
    for line in text.splitlines():
        m = re.match(r"^\s*Test\s+#\d+:\s+(\S+)", line)
        if m:
            names.append(m.group(1))
    return names


def check_ctest(
    *,
    list_text: str,
    log_text: str,
    xml_text: str,
    exclude_tests: set[str] | None = None,
    allow_subchecks: list[str] | None = None,
    require_markers: list[str] | None = None,
) -> list[str]:
    errors: list[str] = []
    exclude = exclude_tests or set()
    allowed = allow_subchecks or []
    required = require_markers or []

    registered = parse_ctest_list(list_text)
    if not registered:
        errors.append("ctest registered list is empty")
        return errors

    unknown_excl = sorted(exclude - set(registered))
    if unknown_excl:
        errors.append(f"excluded test(s) not in registered list: {unknown_excl}")

    root = ET.fromstring(xml_text)
    cases = list(root.iter("testcase"))
    if not cases:
        errors.append("ctest JUnit XML contains 0 testcases")

    ran_names: set[str] = set()
    for c in cases:
        name = c.attrib.get("name", "")
        ran_names.add(name)
        status = c.attrib.get("status", "").lower()
        if status in ("notrun", "skipped", "disabled"):
            errors.append(f"ctest XML testcase {name!r} has status={status!r}")
        if c.find("skipped") is not None:
            errors.append(f"ctest XML testcase {name!r} reported <skipped>")
        if c.find("failure") is not None or c.find("error") is not None:
            errors.append(f"ctest XML testcase {name!r} failed/errored")

    expected = set(registered) - exclude
    missing = sorted(expected - ran_names)
    if missing:
        errors.append(f"ctest XML missing expected test(s): {missing}")

    # Scan verbose stdout line-by-line. Strip optional CTest test-number prefix
    # ("12: ") and only allow exact-line exemptions so a second SKIP on the
    # same line can never slip through.
    allowed_exact = {tok.strip() for tok in allowed}
    for lineno, line in enumerate(log_text.splitlines(), 1):
        if not SKIP_WORD_RE.search(line):
            continue
        body = re.sub(r"^\s*\d+:\s*", "", line).strip()
        if body in allowed_exact:
            continue
        errors.append(f"ctest log line {lineno} matched skip/77 pattern: {line.strip()}")

    for marker in required:
        if marker not in log_text:
            errors.append(f"ctest log missing required marker: {marker!r}")

    return errors


def check_pytest_xml(xml_text: str, label: str = "pytest.xml") -> tuple[int, list[str]]:
    errors: list[str] = []
    root = ET.fromstring(xml_text)
    cases = list(root.iter("testcase"))
    if not cases:
        errors.append(f"{label}: contains 0 testcases")
    for c in cases:
        name = c.attrib.get("name", "")
        if c.find("skipped") is not None:
            errors.append(f"{label}: skipped testcase {name!r}")
        if c.find("failure") is not None or c.find("error") is not None:
            errors.append(f"{label}: failed/errored testcase {name!r}")
    return len(cases), errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ctest-list", type=pathlib.Path)
    ap.add_argument("--ctest-log", type=pathlib.Path)
    ap.add_argument("--ctest-xml", type=pathlib.Path)
    ap.add_argument("--exclude-test", action="append", default=[])
    ap.add_argument("--allow-subcheck", action="append", default=[])
    ap.add_argument("--require-marker", action="append", default=[])
    ap.add_argument("--pytest-xml", action="append", type=pathlib.Path, default=[])
    args = ap.parse_args(argv)

    all_errors: list[str] = []
    if args.ctest_list or args.ctest_log or args.ctest_xml:
        if not (args.ctest_list and args.ctest_log and args.ctest_xml):
            ap.error("--ctest-list, --ctest-log, and --ctest-xml must be supplied together")
        all_errors.extend(
            check_ctest(
                list_text=args.ctest_list.read_text(encoding="utf-8"),
                log_text=args.ctest_log.read_text(encoding="utf-8", errors="replace"),
                xml_text=args.ctest_xml.read_text(encoding="utf-8"),
                exclude_tests=set(args.exclude_test),
                allow_subchecks=args.allow_subcheck,
                require_markers=args.require_marker,
            )
        )

    for px in args.pytest_xml:
        _, errs = check_pytest_xml(px.read_text(encoding="utf-8"), label=str(px))
        all_errors.extend(errs)

    if all_errors:
        for e in all_errors:
            print(f"ZERO-SKIP GATE FAIL: {e}", file=sys.stderr)
        return 1
    print("ZERO-SKIP GATE PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
