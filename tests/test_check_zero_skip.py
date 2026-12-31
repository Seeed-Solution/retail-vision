"""Unit tests for tools/check_zero_skip.py (M3 negative and positive controls)."""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import check_zero_skip as czs

CTEST_LIST = """\
Test project /tmp/build
  Test #1: sources
  Test #2: runtime
  Test #3: stage2_runtime

Total Tests: 3
"""

CTEST_XML_OK = """\
<testsuite tests="3" failures="0" skipped="0">
  <testcase name="sources" status="run" />
  <testcase name="runtime" status="run" />
  <testcase name="stage2_runtime" status="run" />
</testsuite>
"""


def test_rejects_lowercase_skipped_subcheck():
    log = (
        "1: snapshot: JPEG encoder not built, encode-level check skipped\n"
        "2: test_runtime: all OK\n"
        "3: stage2_runtime: OK\n"
    )
    errs = czs.check_ctest(list_text=CTEST_LIST, log_text=log, xml_text=CTEST_XML_OK)
    assert any("encode-level check skipped" in e for e in errs), errs


def test_rejects_ctest_exit_77_and_junit_skipped():
    xml_77 = """\
<testsuite tests="3" failures="0" skipped="1">
  <testcase name="sources" status="run" />
  <testcase name="runtime" status="run" />
  <testcase name="stage2_runtime" status="notrun"><skipped message="return 77" /></testcase>
</testsuite>
"""
    log_77 = "3/3 Test #3: stage2_runtime ...***Skipped   0.01 sec\n"
    errs = czs.check_ctest(list_text=CTEST_LIST, log_text=log_77, xml_text=xml_77)
    assert any("status='notrun'" in e or "<skipped>" in e for e in errs), errs
    assert any("***Skipped" in e for e in errs), errs


def test_rejects_uppercase_internal_skip_print():
    log = (
        "1: snapshot: crop bounds enforced\n"
        "2: plugin end-to-end: SKIP (no working cc)\n"
        "3: C3: SKIP (gst-launch-1.0 unavailable)\n"
    )
    errs = czs.check_ctest(list_text=CTEST_LIST, log_text=log, xml_text=CTEST_XML_OK)
    assert any("plugin end-to-end: SKIP" in e for e in errs), errs
    assert any("C3: SKIP" in e for e in errs), errs


def test_accepts_rate_skipped_and_enforces_required_marker():
    log_ok = (
        "1: snapshot: crop bounds enforced (snapshot crop box does not intersect the frame)\n"
        "2: runtime 10s synthetic 15fps max_fps=1: processed=10 rate_skipped=140 dropped=0\n"
        "3: stage2_runtime: OK\n"
    )
    errs = czs.check_ctest(
        list_text=CTEST_LIST,
        log_text=log_ok,
        xml_text=CTEST_XML_OK,
        require_markers=["snapshot: crop bounds enforced"],
    )
    assert errs == [], errs

    # Missing required marker must fail.
    errs_missing = czs.check_ctest(
        list_text=CTEST_LIST,
        log_text="1: sources ok\n",
        xml_text=CTEST_XML_OK,
        require_markers=["snapshot: crop bounds enforced"],
    )
    assert any("missing required marker" in e for e in errs_missing), errs_missing

    # Explicit handoff allows the exact JPEG=OFF line only (after stripping CTest prefix).
    log_handoff = "12: snapshot: JPEG encoder not built, encode-level check skipped\n"
    xml_handoff = """\
<testsuite tests="2" failures="0" skipped="0">
  <testcase name="sources" status="run" />
  <testcase name="runtime" status="run" />
</testsuite>
"""
    errs_handoff = czs.check_ctest(
        list_text=CTEST_LIST,
        log_text=log_handoff,
        xml_text=xml_handoff,
        exclude_tests={"stage2_runtime"},
        allow_subchecks=["snapshot: JPEG encoder not built, encode-level check skipped"],
    )
    assert errs_handoff == [], errs_handoff

    # R2-m1 negative control: appending another SKIP on the same line must FAIL
    # even when the JPEG handoff line is explicitly allowed.
    log_smuggled = (
        "192: snapshot: JPEG encoder not built, encode-level check skipped; SKIP another check\n"
        "193: JPEG encoder not built, encode-level check skipped; SKIP another check\n"
    )
    errs_smuggled = czs.check_ctest(
        list_text=CTEST_LIST,
        log_text=log_smuggled,
        xml_text=xml_handoff,
        exclude_tests={"stage2_runtime"},
        allow_subchecks=["snapshot: JPEG encoder not built, encode-level check skipped"],
    )
    assert len(errs_smuggled) == 2, errs_smuggled
