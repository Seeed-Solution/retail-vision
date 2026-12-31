"""Python ctypes parity test for libvb_algo_c.so against Golden Fixtures.

Runs all Golden Fixtures present on main for:
  - temporal_debounce (portable reference vectors + optional live smoother.py check)
  - slot_coverage (all Golden Fixtures + un-tracked C ABI smoke test)
  - line_cross
  - zone
  - count_threshold
  - dwell, speed, direction, pose_angle
Also checks exact buffer-length semantics, empty last_result error, exported
ELF symbol allowlist (Linux), and confirms stage2 is absent on main.
"""
from __future__ import annotations

import ctypes
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
FIXTURE_DIR = REPO / "contracts" / "fixtures" / "vb" / "analyzers"

VB_C_OK = 0
VB_C_ERR = -1
VB_C_ERR_BUFFER_TOO_SMALL = -2

EXPECTED_EXPORTS = frozenset({
    "vb_pipe_api_version",
    "vb_pipe_create",
    "vb_pipe_destroy",
    "vb_pipe_last_result",
    "vb_pipe_reconfigure",
    "vb_pipe_step",
    "vb_pipe_track_removed",
})


class VbCDet(ctypes.Structure):
    _fields_ = [
        ("track_id", ctypes.c_uint32),
        ("cx", ctypes.c_float),
        ("cy", ctypes.c_float),
        ("w", ctypes.c_float),
        ("h", ctypes.c_float),
        ("score", ctypes.c_float),
        ("class_id", ctypes.c_int32),
        ("vx", ctypes.c_float),
        ("vy", ctypes.c_float),
        ("hits", ctypes.c_uint32),
        ("misses", ctypes.c_uint32),
        ("last_seen_s", ctypes.c_double),
        ("kpts", ctypes.POINTER(ctypes.c_float)),
        ("kpt_count", ctypes.c_uint32),
    ]


class VbCFrameMeta(ctypes.Structure):
    _fields_ = [
        ("seq", ctypes.c_uint64),
        ("wall_ms", ctypes.c_double),
        ("t_mono_s", ctypes.c_double),
        ("src_w", ctypes.c_int32),
        ("src_h", ctypes.c_int32),
        ("model_w", ctypes.c_int32),
        ("model_h", ctypes.c_int32),
        ("align", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8 * 7),
    ]


def _resolve_lib_path() -> Path:
    env_path = os.environ.get("VB_ALGO_C_LIB")
    if env_path:
        path = Path(env_path)
        if not path.exists():
            pytest.fail(f"VB_ALGO_C_LIB is set but missing: {path}")
        return path
    for path in (
        REPO / "core-cpp" / "vb" / "build" / "libvb_algo_c.so",
        REPO / "build-vb" / "libvb_algo_c.so",
    ):
        if path.exists():
            return path
    pytest.skip("libvb_algo_c.so not built; set VB_ALGO_C_LIB to require C ABI parity tests")


def _load_lib(path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path))
    lib.vb_pipe_api_version.restype = ctypes.c_int
    lib.vb_pipe_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.vb_pipe_create.restype = ctypes.c_void_p
    lib.vb_pipe_destroy.argtypes = [ctypes.c_void_p]
    lib.vb_pipe_destroy.restype = None
    lib.vb_pipe_reconfigure.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t,
    ]
    lib.vb_pipe_reconfigure.restype = ctypes.c_int
    lib.vb_pipe_step.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(VbCFrameMeta), ctypes.POINTER(VbCDet),
        ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t), ctypes.c_char_p, ctypes.c_size_t,
    ]
    lib.vb_pipe_step.restype = ctypes.c_int
    lib.vb_pipe_track_removed.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_double,
        ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_char_p, ctypes.c_size_t,
    ]
    lib.vb_pipe_track_removed.restype = ctypes.c_int
    lib.vb_pipe_last_result.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.vb_pipe_last_result.restype = ctypes.c_int
    return lib


@pytest.fixture(scope="module")
def lib_path() -> Path:
    return _resolve_lib_path()


@pytest.fixture(scope="module")
def lib(lib_path: Path) -> ctypes.CDLL:
    return _load_lib(lib_path)


def _create(lib: ctypes.CDLL, cfg: dict) -> tuple[int | None, str]:
    err = ctypes.create_string_buffer(512)
    h = lib.vb_pipe_create(json.dumps(cfg).encode("utf-8"), err, len(err))
    return h, err.value.decode("utf-8", errors="replace")


def _step(lib: ctypes.CDLL, pipe: int, meta: VbCFrameMeta, dets: list[VbCDet]) -> dict:
    arr = (VbCDet * len(dets))(*dets) if dets else None
    out = ctypes.create_string_buffer(65536)
    err = ctypes.create_string_buffer(512)
    out_len = ctypes.c_size_t(0)
    rc = lib.vb_pipe_step(
        pipe, ctypes.byref(meta), arr, len(dets), out, len(out),
        ctypes.byref(out_len), err, len(err),
    )
    if rc == VB_C_ERR_BUFFER_TOO_SMALL:
        out = ctypes.create_string_buffer(out_len.value)
        rc = lib.vb_pipe_last_result(pipe, out, len(out), ctypes.byref(out_len))
    assert rc == VB_C_OK, err.value.decode("utf-8", errors="replace")
    return json.loads(out.raw[:out_len.value].decode("utf-8"))


def _removed(lib: ctypes.CDLL, pipe: int, track_id: int, t_mono_s: float) -> dict:
    out = ctypes.create_string_buffer(16384)
    err = ctypes.create_string_buffer(512)
    out_len = ctypes.c_size_t(0)
    rc = lib.vb_pipe_track_removed(
        pipe, track_id, t_mono_s, out, len(out), ctypes.byref(out_len), err, len(err),
    )
    assert rc == VB_C_OK, err.value.decode("utf-8", errors="replace")
    return json.loads(out.raw[:out_len.value].decode("utf-8"))


def _assert_events_equal(got: list[dict], expect: list[dict]) -> None:
    assert len(got) == len(expect), f"got={got} expect={expect}"
    for g, e in zip(got, expect):
        assert g["seq"] == e["seq"]
        assert g["type"] == e["type"]
        assert g["track_id"] == e.get("track_id", 0)
        gf, ef = g["fields"], e["fields"]
        assert set(gf.keys()) == set(ef.keys()), f"got={gf} expect={ef}"
        for k, ev in ef.items():
            gv = gf[k]
            if isinstance(ev, list):
                assert len(gv) == len(ev)
                for a, b in zip(gv, ev):
                    assert math.isclose(a, b, rel_tol=0.0, abs_tol=1e-6)
            elif isinstance(ev, (int, float)) and not isinstance(ev, bool):
                assert math.isclose(gv, ev, rel_tol=0.0, abs_tol=1e-6)
            else:
                assert gv == ev


def _run_fixture(lib: ctypes.CDLL, path: Path) -> None:
    doc = json.loads(path.read_text(encoding="utf-8"))
    analyzer = doc["analyzer"]
    cfg = {
        "pretracked": True,
        "tracker": {"enabled": False},
        "analyzers": [{"name": analyzer, "config": doc.get("config", {})}],
    }
    pipe, err = _create(lib, cfg)
    if doc.get("expect_configure_error") is not None:
        assert pipe is None
        assert doc["expect_configure_error"] in err
        return
    assert pipe is not None, f"{path.name}: create failed: {err}"
    try:
        geom = doc.get("geom", {})
        reconf_by_seq: dict[int, list[dict]] = {}
        for rc_item in doc.get("reconfigure", []):
            reconf_by_seq.setdefault(rc_item["before_seq"], []).append(rc_item)
        events: list[dict] = []
        keepalive_buffers = []
        for f in doc["frames"]:
            seq = f["seq"]
            t = float(f.get("t", 0.0))
            for rc_item in reconf_by_seq.get(seq, []):
                ebuf = ctypes.create_string_buffer(512)
                rc = lib.vb_pipe_reconfigure(
                    pipe, analyzer.encode("utf-8"),
                    json.dumps(rc_item["config"]).encode("utf-8"),
                    ebuf, len(ebuf),
                )
                want_err = rc_item.get("expect_error")
                if want_err:
                    assert rc == VB_C_ERR
                    assert want_err in ebuf.value.decode("utf-8", errors="replace")
                else:
                    assert rc == VB_C_OK, ebuf.value.decode("utf-8", errors="replace")
            meta = VbCFrameMeta(
                seq=seq,
                wall_ms=t * 1000.0,
                t_mono_s=t,
                src_w=geom.get("src_w", 1000),
                src_h=geom.get("src_h", 1000),
                model_w=geom.get("model_w", 1000),
                model_h=geom.get("model_h", 1000),
                align=0 if geom.get("align", "center") == "center" else 1,
            )
            dets: list[VbCDet] = []
            for tj in f.get("tracks", []):
                kpts_ptr = ctypes.POINTER(ctypes.c_float)()
                kpts_n = 0
                if tj.get("kpts"):
                    assert all(len(kp) == 3 for kp in tj["kpts"]), (
                        f"{path.name}: keypoint entries must have length 3"
                    )
                    flat = [float(v) for kp in tj["kpts"] for v in kp]
                    buf = (ctypes.c_float * len(flat))(*flat)
                    keepalive_buffers.append(buf)
                    kpts_ptr = buf
                    kpts_n = len(tj["kpts"])
                dets.append(VbCDet(
                    track_id=tj["track_id"],
                    cx=tj["cx"],
                    cy=tj["cy"],
                    w=tj.get("w", 0.0),
                    h=tj.get("h", 0.0),
                    score=tj.get("score", 0.0),
                    class_id=tj.get("class_id", 0),
                    vx=tj.get("vx", 0.0),
                    vy=tj.get("vy", 0.0),
                    hits=tj.get("hits", 1),
                    misses=tj.get("misses", 0),
                    last_seen_s=float(tj.get("last_seen", t)),
                    kpts=kpts_ptr,
                    kpt_count=kpts_n,
                ))
            res = _step(lib, pipe, meta, dets)
            events.extend(res["events"])
            for rid in f.get("removed", []):
                rres = _removed(lib, pipe, rid, t)
                events.extend(rres["events"])
        _assert_events_equal(events, doc.get("expect_events", []))
    finally:
        lib.vb_pipe_destroy(pipe)


def _builtin_fixture_paths() -> list[Path]:
    # text_vote_basic.json requires FrameMeta.reads (C++-internal stage2 output
    # not exposed on vb_c_api.h) and is covered by C++ test_analyzers.cpp.
    # text_vote_no_stage2.json remains included here to verify C ABI rejection.
    return sorted(
        p for p in FIXTURE_DIR.glob("*.json")
        if p.name not in ("plugin_count.json", "text_vote_basic.json")
    )


@pytest.mark.parametrize("fixture_path", _builtin_fixture_paths(), ids=lambda p: p.name)
def test_golden_fixture_ctypes_parity(lib: ctypes.CDLL, fixture_path: Path) -> None:
    _run_fixture(lib, fixture_path)


def test_api_version_and_stage2_absent(lib: ctypes.CDLL) -> None:
    assert lib.vb_pipe_api_version() == 1
    pipe, err = _create(lib, {"analyzers": [{"name": "stage2", "config": {}}]})
    assert pipe is None
    assert "unknown analyzer" in err


def test_c_api_rejects_text_vote_requiring_stage2(lib: ctypes.CDLL) -> None:
    pipe, err = _create(
        lib,
        {"analyzers": [{"name": "text_vote", "config": {"source": "stage2"}}]},
    )
    assert pipe is None
    assert "text_vote needs stage2" in err


def test_slot_coverage_without_tracker(lib: ctypes.CDLL) -> None:
    pipe, err = _create(lib, {
        "tracker": {"enabled": False},
        "analyzers": [{
            "name": "slot_coverage",
            "config": {
                "occupied_ratio": 0.4,
                "free_ratio": 0.2,
                "hold_s": 0.0,
                "slots": [{"id": "A1", "polygon": [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]}],
            },
        }],
    })
    assert pipe is not None, err
    try:
        meta = VbCFrameMeta(seq=1, wall_ms=0.0, t_mono_s=0.0,
                            src_w=1000, src_h=1000, model_w=1000, model_h=1000, align=0)
        det = VbCDet(track_id=99, cx=0.5, cy=0.2, w=0.4, h=1.2, score=0.9, class_id=0)
        res = _step(lib, pipe, meta, [det])
        assert res["events"] == [{
            "seq": 1,
            "analyzer": "slot_coverage",
            "type": "slot_change",
            "track_id": 0,
            "fields": {
                "slot_id": "A1",
                "prev_state": "unknown",
                "state": "occupied",
                "coverage": pytest.approx(0.4444444477558136, abs=1e-6),
            },
        }]
        assert "slot_coverage" not in res["states"]
    finally:
        lib.vb_pipe_destroy(pipe)


def test_exported_symbols_allowlist(lib_path: Path) -> None:
    nm = shutil.which("nm")
    if not sys.platform.startswith("linux") or nm is None:
        pytest.skip("ELF nm audit requires Linux + nm")
    out = subprocess.check_output(
        [nm, "-D", "--defined-only", str(lib_path)], text=True
    )
    syms = {line.split()[-1] for line in out.splitlines() if line.strip()}
    assert syms == EXPECTED_EXPORTS


def test_buffer_length_contract_and_empty_last_result(lib: ctypes.CDLL) -> None:
    cfg = {
        "tracker": {"enabled": False},
        "analyzers": [{
            "name": "temporal_debounce",
            "config": {"window_size": 2, "min_hits": 2, "cooldown_s": 5.0},
        }],
    }
    pipe, err = _create(lib, cfg)
    assert pipe is not None, err
    try:
        out_len = ctypes.c_size_t(99)
        ebuf = ctypes.create_string_buffer(256)
        assert lib.vb_pipe_last_result(pipe, None, 0, ctypes.byref(out_len)) == VB_C_ERR
        assert out_len.value == 0

        meta = VbCFrameMeta(seq=1, wall_ms=0.0, t_mono_s=0.0,
                            src_w=640, src_h=640, model_w=640, model_h=640, align=0)
        det = VbCDet(track_id=0, cx=0.5, cy=0.5, w=0.1, h=0.1, score=0.9, class_id=0)
        arr = (VbCDet * 1)(det)
        # Zero-capacity query must step once and report exact required size (len + 1).
        rc = lib.vb_pipe_step(pipe, ctypes.byref(meta), arr, 1, None, 0,
                              ctypes.byref(out_len), ebuf, len(ebuf))
        assert rc == VB_C_ERR_BUFFER_TOO_SMALL
        required = out_len.value
        assert required > 1

        short_buf = ctypes.create_string_buffer(required - 1)
        assert lib.vb_pipe_last_result(
            pipe, short_buf, len(short_buf), ctypes.byref(out_len)
        ) == VB_C_ERR_BUFFER_TOO_SMALL
        assert out_len.value == required

        full = ctypes.create_string_buffer(b"x" * required, required)
        rc2 = lib.vb_pipe_last_result(pipe, full, len(full), ctypes.byref(out_len))
        assert rc2 == VB_C_OK
        assert out_len.value == required - 1
        assert full.raw[out_len.value] == 0
        res = json.loads(full.raw[:out_len.value].decode("utf-8"))
        # If vb_pipe_step had double-stepped, consecutive_hits would be 2 and active=True.
        assert res["states"]["temporal_debounce"] == {
            "active": False, "consecutive_hits": 1, "hits_in_window": 1,
        }

        # Exact buffer sizing and recovered payload on vb_pipe_track_removed() for a live track.
        zpipe, zerr = _create(lib, {
            "pretracked": True,
            "tracker": {"enabled": False},
            "analyzers": [{
                "name": "zone",
                "config": {"zones": [{"id": "z", "polygon": [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]}]},
            }],
        })
        assert zpipe is not None, zerr
        try:
            zmeta = VbCFrameMeta(seq=7, wall_ms=1000.0, t_mono_s=1.0,
                                 src_w=1000, src_h=1000, model_w=1000, model_h=1000, align=0)
            zdet = VbCDet(track_id=42, cx=0.5, cy=0.5, w=0.1, h=0.1, score=0.9, class_id=0, hits=1)
            zres = _step(lib, zpipe, zmeta, [zdet])
            assert len(zres["events"]) == 1 and zres["events"][0]["type"] == "zone_enter"
            rc3 = lib.vb_pipe_track_removed(zpipe, 42, 2.5, None, 0,
                                            ctypes.byref(out_len), ebuf, len(ebuf))
            assert rc3 == VB_C_ERR_BUFFER_TOO_SMALL
            rem_req = out_len.value
            rem_buf = ctypes.create_string_buffer(rem_req)
            assert lib.vb_pipe_last_result(zpipe, rem_buf, len(rem_buf),
                                           ctypes.byref(out_len)) == VB_C_OK
            assert out_len.value == rem_req - 1
            assert rem_buf.raw[out_len.value] == 0
            rem = json.loads(rem_buf.raw[:out_len.value].decode("utf-8"))
            assert rem["seq"] == 7 and rem["track_id"] == 42
            assert len(rem["events"]) == 1 and rem["events"][0]["type"] == "zone_exit"
            assert math.isclose(rem["events"][0]["fields"]["dwell_s"], 1.5, abs_tol=1e-6)
        finally:
            lib.vb_pipe_destroy(zpipe)
    finally:
        lib.vb_pipe_destroy(pipe)


# Portable vector derived from fire_smoke_core/smoother.py semantics:
# (timestamp_s, [(class_id, score), ...], expect_active, expect_consec, expect_hits_in_window)
_SMOOTHER_VECTOR = [
    (0.0, [(1, 0.35)], False, 1, 1),    # exact default threshold 0.35 counts as hit
    (0.5, [(0, 0.3499)], False, 0, 1),  # strictly below threshold
    (1.0, [(2, 0.99)], False, 0, 1),    # filtered class ignored
    (1.5, [(0, 0.35)], False, 1, 2),
    (2.0, [(1, 0.6)], False, 2, 3),
    (2.5, [(1, 0.7)], False, 3, 4),
    (3.0, [(0, 0.4)], True, 4, 5),      # 5th hit in window -> active, last_active=3.0
    (3.5, [], True, 0, 5),              # window still holds 5 hits -> last_active=3.5
    (4.0, [], True, 0, 4),              # drops below 5 -> cooldown from 3.5
    (4.5, [], True, 0, 4),              # cooldown held
    (8.5, [], True, 0, 4),              # exact inclusive boundary: 8.5 - 3.5 == 5.0
    (8.501, [], False, 0, 3),           # cooldown expired -> clear
    (10.0, [(1, 0.8)], False, 1, 3),    # re-accumulate towards 5 hits
    (10.5, [(1, 0.8)], False, 2, 3),
    (11.0, [(1, 0.8)], False, 3, 3),
    (11.5, [(1, 0.8)], False, 4, 4),
    (12.0, [(1, 0.8)], True, 5, 5),     # retriggered!
]


def test_temporal_debounce_portable_smoother_vector(lib: ctypes.CDLL) -> None:
    pipe, err = _create(lib, {
        "tracker": {"enabled": False},
        "analyzers": [{
            "name": "temporal_debounce",
            "config": {
                "window_size": 8, "min_hits": 5, "min_confidence": 0.35,
                "cooldown_s": 5.0, "classes": [0, 1],
            },
        }],
    })
    assert pipe is not None, err
    try:
        for idx, (ts, items, exp_active, exp_consec, exp_hits) in enumerate(_SMOOTHER_VECTOR, start=1):
            c_dets = [
                VbCDet(track_id=0, cx=0.5, cy=0.5, w=0.2, h=0.2, score=score, class_id=cid)
                for cid, score in items
            ]
            meta = VbCFrameMeta(seq=idx, wall_ms=ts * 1000.0, t_mono_s=ts,
                                src_w=640, src_h=640, model_w=640, model_h=640, align=0)
            st = _step(lib, pipe, meta, c_dets)["states"]["temporal_debounce"]
            assert st == {
                "active": exp_active,
                "consecutive_hits": exp_consec,
                "hits_in_window": exp_hits,
            }, f"frame {idx} (t={ts}): got {st}"
    finally:
        lib.vb_pipe_destroy(pipe)


def test_temporal_debounce_matches_live_fire_smoke_smoother(lib: ctypes.CDLL) -> None:
    fs_root = Path("/home/harvest/project/fire-smoke-vision")
    if not (fs_root / "fire_smoke_core" / "smoother.py").exists():
        pytest.skip("fire-smoke-vision not present locally")
    sys.path.insert(0, str(fs_root))
    try:
        from fire_smoke_core.smoother import TemporalDebouncer
        from fire_smoke_core.types import DetectionBox
    finally:
        sys.path.remove(str(fs_root))

    deb = TemporalDebouncer(window_size=8, min_hits=5, min_confidence=0.35, cooldown_s=5.0)
    pipe, err = _create(lib, {
        "tracker": {"enabled": False},
        "analyzers": [{
            "name": "temporal_debounce",
            "config": {
                "window_size": 8, "min_hits": 5, "min_confidence": 0.35,
                "cooldown_s": 5.0, "classes": [0, 1],
            },
        }],
    })
    assert pipe is not None, err
    try:
        label_map = {0: "smoke", 1: "fire", 2: "person"}
        for idx, (ts, items, _ea, _ec, _eh) in enumerate(_SMOOTHER_VECTOR, start=1):
            py_dets = [
                DetectionBox(
                    class_id=cid, label=label_map[cid], confidence=score,
                    x1=0.4, y1=0.4, x2=0.6, y2=0.6,
                )
                for cid, score in items
            ]
            py_state = deb.update(py_dets, ts)
            c_dets = [
                VbCDet(track_id=0, cx=0.5, cy=0.5, w=0.2, h=0.2, score=score, class_id=cid)
                for cid, score in items
            ]
            meta = VbCFrameMeta(seq=idx, wall_ms=ts * 1000.0, t_mono_s=ts,
                                src_w=640, src_h=640, model_w=640, model_h=640, align=0)
            st = _step(lib, pipe, meta, c_dets)["states"]["temporal_debounce"]
            assert st["active"] == py_state.active, f"frame {idx}: {st} vs {py_state}"
            assert st["consecutive_hits"] == py_state.consecutive_hits, f"frame {idx}: {st} vs {py_state}"
    finally:
        lib.vb_pipe_destroy(pipe)
