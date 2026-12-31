"""Unit tests for tools/vb_parity.py including importer round-trip (M0-PR1b)."""
from __future__ import annotations

import json, os, pathlib, subprocess, sys
from typing import Any
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "tools"))
import vb_parity as par

IMP_SCRIPT, PAR_SCRIPT = str(ROOT / "tools" / "vb_import_external.py"), str(ROOT / "tools" / "vb_parity.py")


def _write_jsonl(path: pathlib.Path, rows: list[dict[str, Any]]) -> pathlib.Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"); return path


def _det(box: list[float], score: float = 0.9, class_id: int = 0) -> dict[str, Any]:
    return {"class_id": class_id, "score": score, "box": box}


def _make_offline(
    path: pathlib.Path, frames: list[dict[str, Any]], *, stream_id: str = "stream0", stream_epoch: int = 0,
    src_w: int = 1000, src_h: int = 1000, completeness: str = "manifest_verified", pts_source: str = "media_pts",
    eof_reason: str = "eof", eof_total: int | None = None, include_eof: bool = True, after_eof: list[dict[str, Any]] | None = None,
) -> pathlib.Path:
    rows = [{"schema": "vb.offline-frame/1", "stream_id": fr.get("stream_id", stream_id), "stream_epoch": fr.get("stream_epoch", stream_epoch),
             "presentation_index": fr["presentation_index"], "media_pts_ns": fr.get("media_pts_ns"), "src_w": fr.get("src_w", src_w), "src_h": fr.get("src_h", src_h),
             "coord_space": "source_norm_xyxy", "preprocess": {"pts_source": fr.get("pts_source", pts_source)}, "detections": fr.get("detections", [])} for fr in frames]
    if include_eof:
        rows.append({"schema": "vb.offline-eof/1", "stream_id": stream_id, "stream_epoch": stream_epoch, "eof_reason": eof_reason,
                     "total_frames": len(frames) if eof_total is None else eof_total, "frame_completeness": completeness, "preprocess": {"pts_source": pts_source}})
    if after_eof: rows.extend(after_eof)
    return _write_jsonl(path, rows)


def _run(script: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, script, *args], text=True, capture_output=True)


def _make_stub_pil():
    class _Img:
        size = (32, 32)
        def __init__(self, d: bytes): assert d.startswith(b"\x89PNG\r\n\x1a\n"); self._d = d
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def convert(self, _): return self
        def save(self, buf, format="PNG"): buf.write(self._d)
    return type("_P", (), {"open": staticmethod(lambda b: _Img(b.read())), "Draw": staticmethod(lambda _: type("_D", (), {"rectangle": lambda *a, **k: None})())})


def test_end_to_end_import_to_strict_parity_and_completeness_lock(tmp_path: pathlib.Path):
    manifest = _write_jsonl(tmp_path / "m.jsonl", [{"presentation_index": 0, "media_pts_ns": 1_000_000_000, "src_w": 1000, "src_h": 500}, {"presentation_index": 1, "media_pts_ns": 1_040_000_000, "src_w": 1000, "src_h": 500}])
    ext_in = _write_jsonl(tmp_path / "ext.jsonl", [{"schema": "vb.external-det/1", "presentation_index": 0, "pts_s": 1.0, "detections": [{"class_id": 0, "score": 0.9, "bbox": [100, 50, 300, 250]}]}, {"schema": "vb.external-det/1", "presentation_index": 1, "pts_ms": 1040.0, "detections": []}])
    ds_in = _write_jsonl(tmp_path / "ds.jsonl", [{"frame_num": 0, "buf_pts": 1_000_000_000, "objects": [{"class_id": 0, "confidence": 0.9, "rect_params": {"left": 100, "top": 50, "width": 200, "height": 200}}]}, {"frame_num": 1, "buf_pts": 1_040_000_000, "objects": []}])
    ref_out, got_out, rep_j = tmp_path / "ref.jsonl", tmp_path / "got.jsonl", tmp_path / "rep.json"
    assert _run(IMP_SCRIPT, "--format", "external", "--in", str(ext_in), "--out", str(ref_out), "--frame-manifest", str(manifest)).returncode == 0
    assert _run(IMP_SCRIPT, "--format", "deepstream", "--in", str(ds_in), "--out", str(got_out), "--frame-manifest", str(manifest)).returncode == 0
    rp = _run(PAR_SCRIPT, "--ref", str(ref_out), "--got", str(got_out), "--gate-iou-p10", "0.99", "--gate-max-count-diff", "0", "--gate-class-agree", "1.0", "--gate-score-mae", "0.001", "--json-out", str(rep_j))
    assert rp.returncode == 0, rp.stdout + rp.stderr
    rep = json.loads(rep_j.read_text(encoding="utf-8"))
    assert rep["strict_verified"] is True and rep["alignment_pass"] is True and rep["gt_metrics"] is None

    # Bug 1: source_declared_complete MUST NOT pass strict verification; decoded_complete DOES pass
    sdc = _make_offline(tmp_path / "sdc.jsonl", [{"presentation_index": 0, "media_pts_ns": 0}], completeness="source_declared_complete")
    dec = _make_offline(tmp_path / "dec.jsonl", [{"presentation_index": 0, "media_pts_ns": 0}], completeness="decoded_complete")
    assert _run(PAR_SCRIPT, "--ref", str(sdc), "--got", str(sdc)).returncode == 1 and _run(PAR_SCRIPT, "--ref", str(dec), "--got", str(dec)).returncode == 0


def test_head_trim_diagnostic_switches_and_quality_gate_priority(tmp_path: pathlib.Path):
    ref_p = _make_offline(tmp_path / "ref.jsonl", [{"presentation_index": 0, "media_pts_ns": 0, "detections": [_det([0.1, 0.1, 0.5, 0.5])]}, {"presentation_index": 1, "media_pts_ns": 40_000_000, "detections": [_det([0.1, 0.1, 0.5, 0.5])]}])
    got_p = _make_offline(tmp_path / "got.jsonl", [{"presentation_index": 0, "media_pts_ns": 40_000_000, "detections": [_det([0.1, 0.1, 0.5, 0.5])]}, {"presentation_index": 1, "media_pts_ns": 80_000_000, "detections": [_det([0.2, 0.1, 0.6, 0.5])]}])
    r_abs = _run(PAR_SCRIPT, "--ref", str(ref_p), "--got", str(got_p), "--json-out", str(tmp_path / "abs.json"))
    assert r_abs.returncode == 1 and json.loads((tmp_path / "abs.json").read_text(encoding="utf-8"))["alignment"]["frame_pair_rate"] == pytest.approx(0.5)
    assert _run(PAR_SCRIPT, "--ref", str(ref_p), "--got", str(got_p), "--pts-origin", "first", "--diagnostic-exit-zero", "--json-out", str(tmp_path / "dok.json")).returncode == 0
    dok = json.loads((tmp_path / "dok.json").read_text(encoding="utf-8"))
    assert dok["strict_verified"] is False and dok["alignment_pass"] is False
    assert _run(PAR_SCRIPT, "--ref", str(ref_p), "--got", str(got_p), "--pts-origin", "first", "--diagnostic-exit-zero", "--gate-iou-p10", "0.95").returncode == 1


def test_optimal_dp_tiebreak_duplicates_and_size_boundary():
    assert par.pair_pts_sequences([0, 5], [4, 6], tol_ns=4)[0] == [(0, 0), (1, 1)] and par.pair_pts_sequences([0, 10], [9, 11], tol_ns=2)[0] == [(1, 0)]
    with pytest.raises(par.ParityValidationError, match="duplicate PTS"): par.pair_pts_sequences([0, 100, 100], [0, 100, 100], tol_ns=1, duplicate_pts_mode="rank")
    assert par.pair_pts_sequences([0, 100, 100, 200], [0, 100, 200], tol_ns=0, duplicate_pts_mode="rank") == ([(0, 0), (1, 1), (3, 2)], True, False)
    assert par.pair_pts_sequences([0, 100, 100], [0, 100, 100], tol_ns=0, duplicate_pts_mode="fail")[2] is True
    seq1000 = list(range(0, 10_000, 10)); assert len(par.pair_pts_sequences(seq1000, seq1000, tol_ns=10)[0]) == 1000
    with pytest.raises(par.ParityValidationError, match="exceeds limit"): par.pair_pts_sequences(list(range(0, 10_010, 10)), seq1000, tol_ns=10)


def test_cross_class_zero_null_gate_count_percentiles_topk_and_ffmpeg_cmd(tmp_path: pathlib.Path, monkeypatch):
    r0 = _make_offline(tmp_path / "r0.jsonl", [{"presentation_index": 0, "media_pts_ns": 0, "detections": [_det([0.1, 0.1, 0.5, 0.5], 0.9, 0)]}])
    g0 = _make_offline(tmp_path / "g0.jsonl", [{"presentation_index": 0, "media_pts_ns": 0, "detections": [_det([0.1, 0.1, 0.5, 0.5], 0.9, 1)]}])
    assert _run(PAR_SCRIPT, "--ref", str(r0), "--got", str(g0), "--gate-iou-p10", "0.5", "--json-out", str(tmp_path / "cc.json")).returncode == 1
    cc = json.loads((tmp_path / "cc.json").read_text(encoding="utf-8"))
    assert cc["metrics"]["class_agreement_rate"] == pytest.approx(0.0) and cc["metrics"]["iou"]["p10"] is None and _run(PAR_SCRIPT, "--ref", str(r0), "--got", str(g0), "--gate-iou-p10", "0.5", "--allow-empty-gate").returncode == 0
    rf = _make_offline(tmp_path / "rf.jsonl", [{"presentation_index": 0, "media_pts_ns": 0, "detections": [_det([0.1, 0.1, 0.5, 0.5])]}, {"presentation_index": 1, "media_pts_ns": 10, "detections": [_det([0.0, 0.0, 0.4, 0.4])]}, {"presentation_index": 2, "media_pts_ns": 20, "detections": [_det([0.1, 0.1, 0.3, 0.3])]}, {"presentation_index": 3, "media_pts_ns": 30}, {"presentation_index": 4, "media_pts_ns": 40}])
    gf = _make_offline(tmp_path / "gf.jsonl", [{"presentation_index": 0, "media_pts_ns": 0, "detections": [_det([0.1, 0.1, 0.5, 0.5])]}, {"presentation_index": 1, "media_pts_ns": 10, "detections": [_det([0.1, 0.0, 0.5, 0.4])]}, {"presentation_index": 2, "media_pts_ns": 20}, {"presentation_index": 3, "media_pts_ns": 30}, {"presentation_index": 4, "media_pts_ns": 40, "detections": [_det([0.1, 0.1, 0.2, 0.2]), _det([0.3, 0.3, 0.4, 0.4]), _det([0.5, 0.5, 0.6, 0.6]), _det([0.7, 0.7, 0.8, 0.8])]}])
    out_j, out_md = tmp_path / "m.json", tmp_path / "m.md"
    assert _run(PAR_SCRIPT, "--ref", str(rf), "--got", str(gf), "--top-k", "5", "--render-diff-dir", str(tmp_path / "diffs"), "--json-out", str(out_j), "--md-out", str(out_md)).returncode == 0
    rep = json.loads(out_j.read_text(encoding="utf-8"))
    assert rep["metrics"]["abs_count_diff"]["p95"] == pytest.approx(3.4) and rep["metrics"]["signed_count_diff"]["min"] == -1 and rep["metrics"]["signed_count_diff"]["max"] == 4
    assert [row["ref_presentation_index"] for row in rep["top_k_frames"][:3]] == [4, 2, 1] and rep["diff_render"]["status"] == "skipped" and "# VB Offline Parity Report" in out_md.read_text(encoding="utf-8")
    vid = tmp_path / "v.mp4"; vid.write_bytes(b"fake"); rd_dir = tmp_path / "rd"; rd_dir.mkdir()
    stale = rd_dir / "diff_ref0_got0.png"; stale.write_bytes(b"stale"); captured: list[tuple[list[str], int | None]] = []
    monkeypatch.setattr(par.shutil, "which", lambda _: "/usr/bin/ffmpeg"); monkeypatch.setattr(par.importlib, "import_module", lambda _: object())
    monkeypatch.setattr(par.subprocess, "run", lambda cmd, **kw: (captured.append((cmd, kw.get("timeout"))), subprocess.CompletedProcess(cmd, 1, b"", b""))[1])
    st = par.load_offline_stream(r0, "ref")
    par._render_diff_images(video_path=vid, render_dir=rd_dir, top_k_frames=[{"ref_presentation_index": 0, "got_presentation_index": 0}], ref=st, got=st, pair_by="pts", pts_origin="absolute")
    assert captured and captured[0][1] == 30 and stale.read_bytes() == b"stale"
    cmd0 = captured[0][0]; assert "-nostdin" in cmd0 and cmd0.index("-copyts") < cmd0.index("-i") < cmd0.index("-ss") and cmd0[-5:] == ["-f", "image2pipe", "-vcodec", "png", "pipe:1"] and str(stale) not in cmd0


def test_structural_validation_multistream_epoch_nan_nullpts_and_pair_by_index(tmp_path: pathlib.Path):
    def _pair_stream(sid: str, ep: int) -> list[dict[str, Any]]:
        return [
            {"schema": "vb.offline-frame/1", "stream_id": sid, "stream_epoch": ep, "presentation_index": 0, "media_pts_ns": 0, "src_w": 100, "src_h": 100, "preprocess": {"pts_source": "media_pts"}, "detections": []},
            {"schema": "vb.offline-eof/1", "stream_id": sid, "stream_epoch": ep, "eof_reason": "eof", "total_frames": 1, "frame_completeness": "manifest_verified", "preprocess": {"pts_source": "media_pts"}},
        ]
    ms = _write_jsonl(tmp_path / "ms.jsonl", _pair_stream("s0", 0) + _pair_stream("s1", 0))
    me = _write_jsonl(tmp_path / "me.jsonl", _pair_stream("s0", 0) + _pair_stream("s0", 1))
    assert _run(PAR_SCRIPT, "--ref", str(ms), "--got", str(ms)).returncode == 2 and _run(PAR_SCRIPT, "--ref", str(ms), "--got", str(ms), "--stream-id", "s1").returncode == 0
    assert _run(PAR_SCRIPT, "--ref", str(me), "--got", str(me)).returncode == 2 and _run(PAR_SCRIPT, "--ref", str(me), "--got", str(me), "--stream-epoch", "1").returncode == 0
    good = _make_offline(tmp_path / "good.jsonl", [{"presentation_index": 0, "media_pts_ns": 0, "detections": [_det([0.1, 0.1, 0.4, 0.4])]}])
    assert _run(PAR_SCRIPT, "--ref", str(good), "--got", str(good), "--pair-by", "index").returncode == 1
    synth = _make_offline(tmp_path / "syn.jsonl", [{"presentation_index": 0, "media_pts_ns": 0}], pts_source="synthetic_generated")
    assert _run(PAR_SCRIPT, "--ref", str(synth), "--got", str(synth)).returncode == 1
    npts = _make_offline(tmp_path / "npts.jsonl", [{"presentation_index": 0, "media_pts_ns": None}], pts_source="none")
    assert _run(PAR_SCRIPT, "--ref", str(npts), "--got", str(npts)).returncode == 2 and _run(PAR_SCRIPT, "--ref", str(npts), "--got", str(npts), "--pair-by", "index").returncode == 1
    neg = _make_offline(tmp_path / "neg.jsonl", [{"presentation_index": 0, "media_pts_ns": -1}])
    assert _run(PAR_SCRIPT, "--ref", str(neg), "--got", str(neg), "--pair-by", "index").returncode == 2
    for bad_det in ('{"class_id":0,"score":NaN,"box":[0.1,0.1,0.5,0.5]}', '{"class_id":0,"score":0.9,"box":[0.1,0.1,Infinity,0.5]}', '{"class_id":0,"score":0.9,"box":[0.1,0.1,0.5,0.5],"keypoints":[[0.2,0.2,NaN]]}'):
        bp = tmp_path / "nan.jsonl"
        bp.write_text('{"schema":"vb.offline-frame/1","stream_id":"s","stream_epoch":0,"presentation_index":0,"media_pts_ns":0,"src_w":100,"src_h":100,"preprocess":{"pts_source":"media_pts"},"detections":[' + bad_det + ']}\n'
                      '{"schema":"vb.offline-eof/1","stream_id":"s","stream_epoch":0,"eof_reason":"eof","total_frames":1,"frame_completeness":"manifest_verified","preprocess":{"pts_source":"media_pts"}}\n', encoding="utf-8")
        assert _run(PAR_SCRIPT, "--ref", str(bp), "--got", str(good)).returncode == 2
    for bad in (
        _make_offline(tmp_path / "no_eof.jsonl", [{"presentation_index": 0, "media_pts_ns": 0}], include_eof=False),
        _make_offline(tmp_path / "bad_r.jsonl", [{"presentation_index": 0, "media_pts_ns": 0}], eof_reason="error"),
        _make_offline(tmp_path / "bad_c.jsonl", [{"presentation_index": 0, "media_pts_ns": 0}], eof_total=2),
        _make_offline(tmp_path / "trail.jsonl", [{"presentation_index": 0, "media_pts_ns": 0}], after_eof=[{"schema": "vb.offline-frame/1", "stream_id": "stream0", "stream_epoch": 0, "presentation_index": 1, "media_pts_ns": 10, "src_w": 1000, "src_h": 1000, "preprocess": {"pts_source": "media_pts"}, "detections": []}]),
    ):
        assert _run(PAR_SCRIPT, "--ref", str(bad), "--got", str(good)).returncode == 2


def test_gt_coco_map_core_invariants_and_codex_r4_edge_cases():
    def _st(frames: tuple[par.OfflineFrame, ...]) -> par.OfflineStream:
        return par.OfflineStream("s", 0, 100, 100, "manifest_verified", "media_pts", frames, {})

    # 1. Analytical AP (2 GT, 1 TP + 1 FP -> 51/101) & cross-image equal-score deterministic tie-break
    s_tie = _st((par.OfflineFrame(0, 0, 100, 100, (par.OfflineDet(0, 0.8, (0.1, 0.1, 0.5, 0.5)),)),
                 par.OfflineFrame(1, 40, 100, 100, (par.OfflineDet(0, 0.8, (0.1, 0.1, 0.5, 0.5)),))))
    assert par.evaluate_coco_map(s_tie, par.GtDataset("index", {0: [par.GtBox(0, (0.1, 0.1, 0.5, 0.5))], 1: []}))["map50"] == pytest.approx(1.0)
    assert par.evaluate_coco_map(s_tie, par.GtDataset("index", {0: [], 1: [par.GtBox(0, (0.1, 0.1, 0.5, 0.5))]}))["map50"] == pytest.approx(0.5)
    # 2. Codex R4 non-crowd ignore max-IoU order invariance ([A, B] vs [B, A]) + 1-to-1 single ignore vs 2 preds
    a, b, p2, tp = (0.0, 0.0, 0.4, 0.4), (0.1, 0.0, 0.5, 0.4), (0.2, 0.0, 0.6, 0.4), (0.7, 0.7, 0.9, 0.9)
    s_ign = _st((par.OfflineFrame(0, 0, 100, 100, (par.OfflineDet(0, 0.9, a), par.OfflineDet(0, 0.8, p2), par.OfflineDet(0, 0.5, tp))),))
    assert par.evaluate_coco_map(s_ign, par.GtDataset("index", {0: [par.GtBox(0, a, ignore=True), par.GtBox(0, b, ignore=True), par.GtBox(0, tp)]}))["map50"] == pytest.approx(1.0)
    assert par.evaluate_coco_map(s_ign, par.GtDataset("index", {0: [par.GtBox(0, b, ignore=True), par.GtBox(0, a, ignore=True), par.GtBox(0, tp)]}))["map50"] == pytest.approx(1.0)
    s_2p = _st((par.OfflineFrame(0, 0, 100, 100, (par.OfflineDet(0, 0.95, a), par.OfflineDet(0, 0.90, a), par.OfflineDet(0, 0.50, tp))),))
    assert par.evaluate_coco_map(s_2p, par.GtDataset("index", {0: [par.GtBox(0, a, ignore=True), par.GtBox(0, tp)]}))["map50"] == pytest.approx(0.5)
    # 3. 2 candidate normal GTs (pick max IoU) + crowd+normal overlap (TP protected, crowd repeatable IoF)
    s_2gt = _st((par.OfflineFrame(0, 0, 100, 100, (par.OfflineDet(0, 0.9, a), par.OfflineDet(0, 0.8, p2))),))
    assert par.evaluate_coco_map(s_2gt, par.GtDataset("index", {0: [par.GtBox(0, b), par.GtBox(0, a)]}))["map50"] == pytest.approx(1.0)
    s_cr = _st((par.OfflineFrame(0, 0, 100, 100, (par.OfflineDet(0, 0.95, (0.1, 0.1, 0.3, 0.3)), par.OfflineDet(0, 0.85, (0.05, 0.05, 0.2, 0.2)), par.OfflineDet(0, 0.80, (0.3, 0.3, 0.45, 0.45)))),))
    assert par.evaluate_coco_map(s_cr, par.GtDataset("index", {0: [par.GtBox(0, (0.0, 0.0, 0.5, 0.5), iscrowd=True), par.GtBox(0, (0.1, 0.1, 0.3, 0.3)), par.GtBox(5, (0.6, 0.6, 0.8, 0.8), ignore=True)]}))["map50"] == pytest.approx(1.0)
    # 4. 101 preds truncated at maxDets=100 (101st TP dropped -> AP=0.0) + missing frame = full FN (51/101)
    fps = [par.OfflineDet(0, 0.99 - i * 0.005, (0.0, 0.0, 0.05, 0.05)) for i in range(100)]
    r101 = par.evaluate_coco_map(_st((par.OfflineFrame(0, 0, 100, 100, tuple(fps + [par.OfflineDet(0, 0.01, tp)])),)), par.GtDataset("index", {0: [par.GtBox(0, tp)]}))
    assert r101["per_class"]["0"]["num_preds"] == 100 and r101["map50"] == pytest.approx(0.0)
    assert par.evaluate_coco_map(_st((par.OfflineFrame(0, 0, 100, 100, (par.OfflineDet(0, 0.9, tp),)),)), par.GtDataset("index", {0: [par.GtBox(0, tp)], 1: [par.GtBox(0, tp)]}))["map50"] == pytest.approx(51.0 / 101.0)


def test_gt_coco_pts_keyed_identity_category_and_class_map_conflicts(tmp_path: pathlib.Path):
    coco_p = tmp_path / "coco_pts.json"
    coco_p.write_text(json.dumps({"images": [{"id": 10, "width": 1000, "height": 500}, {"id": 11, "width": 1000, "height": 500}], "categories": [{"id": 7, "name": "person"}],
                                  "annotations": [{"id": 1, "image_id": 10, "category_id": 7, "bbox": [100, 50, 200, 200], "iscrowd": 0}, {"id": 2, "image_id": 11, "category_id": 7, "bbox": [500, 50, 200, 200], "iscrowd": 0}]}), encoding="utf-8")
    fmap_pts = tmp_path / "fmap_pts.json"
    fmap_pts.write_text(json.dumps({"frames": {"10": {"media_pts_ns": 1_000_000_000, "duplicate_rank": 0}, "11": {"media_pts_ns": 1_000_000_000, "duplicate_rank": 1}}}), encoding="utf-8")
    ref_p = _make_offline(tmp_path / "ref_dup.jsonl", [{"presentation_index": 0, "media_pts_ns": 1_000_000_000, "detections": [_det([0.1, 0.1, 0.3, 0.5], 0.95, class_id=7)]}, {"presentation_index": 1, "media_pts_ns": 1_000_000_000, "detections": [_det([0.5, 0.1, 0.7, 0.5], 0.95, class_id=7)]}], src_w=1000, src_h=500)
    rep_j = tmp_path / "pts_gt_rep.json"
    r_ok = _run(PAR_SCRIPT, "--ref", str(ref_p), "--got", str(ref_p), "--duplicate-pts", "rank", "--gt", str(coco_p), "--gt-frame-map", str(fmap_pts), "--json-out", str(rep_j))
    assert r_ok.returncode == 0, r_ok.stderr
    rep = json.loads(rep_j.read_text(encoding="utf-8"))
    assert rep["gt_metrics"]["key_mode"] == "pts" and rep["gt_metrics"]["ref"]["map50"] == pytest.approx(1.0) and rep["gt_metrics"]["delta_map50_95"] == pytest.approx(0.0)
    cmap_p = tmp_path / "cmap.json"; cmap_p.write_text(json.dumps({"7": 0}), encoding="utf-8")
    ref_c0 = _make_offline(tmp_path / "ref_c0.jsonl", [{"presentation_index": 0, "media_pts_ns": 1_000_000_000, "detections": [_det([0.1, 0.1, 0.3, 0.5], 0.95, class_id=0)]}, {"presentation_index": 1, "media_pts_ns": 1_000_000_000, "detections": [_det([0.5, 0.1, 0.7, 0.5], 0.95, class_id=0)]}], src_w=1000, src_h=500)
    assert _run(PAR_SCRIPT, "--ref", str(ref_c0), "--got", str(ref_c0), "--duplicate-pts", "rank", "--gt", str(coco_p), "--gt-frame-map", str(fmap_pts), "--gt-class-map", str(cmap_p)).returncode == 0
    fmap_conflict = tmp_path / "fmap_conf.json"; fmap_conflict.write_text(json.dumps({"frames": {"10": 0, "11": 1}, "category_map": {"7": 2}}), encoding="utf-8")
    assert _run(PAR_SCRIPT, "--ref", str(ref_c0), "--got", str(ref_c0), "--duplicate-pts", "rank", "--gt", str(coco_p), "--gt-frame-map", str(fmap_conflict), "--gt-class-map", str(cmap_p)).returncode == 2
    mixed_gt = _write_jsonl(tmp_path / "mixed_gt.jsonl", [{"presentation_index": 0, "annotations": []}, {"media_pts_ns": 1_000_000_000, "annotations": []}])
    assert _run(PAR_SCRIPT, "--ref", str(ref_c0), "--got", str(ref_c0), "--duplicate-pts", "rank", "--gt", str(mixed_gt)).returncode == 2


def test_codex_pr1b_m1_m2_m3_m4_m5_n1_n2_regressions(tmp_path: pathlib.Path):
    gapped = _make_offline(tmp_path / "gap.jsonl", [{"presentation_index": 0, "media_pts_ns": 0, "detections": [_det([0.1, 0.1, 0.5, 0.5])]}, {"presentation_index": 2, "media_pts_ns": 20, "detections": [_det([0.1, 0.1, 0.5, 0.5])]}], completeness="unverified_sparse")
    contig_sp = _make_offline(tmp_path / "csp.jsonl", [{"presentation_index": 0, "media_pts_ns": 0, "detections": [_det([0.1, 0.1, 0.5, 0.5])]}, {"presentation_index": 1, "media_pts_ns": 20, "detections": [_det([0.1, 0.1, 0.5, 0.5])]}], completeness="unverified_sparse")
    bad_man = _make_offline(tmp_path / "bman.jsonl", [{"presentation_index": 0, "media_pts_ns": 0}, {"presentation_index": 2, "media_pts_ns": 20}], completeness="manifest_verified")
    good = _make_offline(tmp_path / "g.jsonl", [{"presentation_index": 0, "media_pts_ns": 0, "detections": [_det([0.1, 0.1, 0.5, 0.5])]}])
    assert _run(PAR_SCRIPT, "--ref", str(gapped), "--got", str(gapped)).returncode == 2 and _run(PAR_SCRIPT, "--ref", str(gapped), "--got", str(gapped), "--diagnostic-exit-zero").returncode == 2
    assert _run(PAR_SCRIPT, "--ref", str(gapped), "--got", str(good), "--diagnostic-exit-zero").returncode == 2 and _run(PAR_SCRIPT, "--ref", str(good), "--got", str(gapped), "--diagnostic-exit-zero").returncode == 2
    assert _run(PAR_SCRIPT, "--ref", str(gapped), "--got", str(gapped), "--allow-sparse").returncode == 1 and _run(PAR_SCRIPT, "--ref", str(gapped), "--got", str(gapped), "--allow-sparse", "--diagnostic-exit-zero").returncode == 0
    assert _run(PAR_SCRIPT, "--ref", str(gapped), "--got", str(good), "--allow-sparse", "--diagnostic-exit-zero", "--gate-max-count-diff", "0").returncode == 0
    assert _run(PAR_SCRIPT, "--ref", str(contig_sp), "--got", str(contig_sp)).returncode == 1 and _run(PAR_SCRIPT, "--ref", str(contig_sp), "--got", str(contig_sp), "--diagnostic-exit-zero").returncode == 0
    assert _run(PAR_SCRIPT, "--ref", str(bad_man), "--got", str(bad_man), "--allow-sparse").returncode == 2
    # M2: --pair-by index with duplicate PTS: tol>0 -> exit 2; tol==0 -> reports has_duplicate_pts=True
    dup_pts = _make_offline(tmp_path / "dup.jsonl", [{"presentation_index": 0, "media_pts_ns": 5}, {"presentation_index": 1, "media_pts_ns": 5}])
    assert _run(PAR_SCRIPT, "--ref", str(dup_pts), "--got", str(dup_pts), "--pair-by", "index", "--pts-tol-ns", "1", "--diagnostic-exit-zero").returncode == 2
    assert _run(PAR_SCRIPT, "--ref", str(dup_pts), "--got", str(dup_pts), "--pair-by", "index", "--diagnostic-exit-zero", "--json-out", str(tmp_path / "m2.json")).returncode == 0
    m2_rep = json.loads((tmp_path / "m2.json").read_text(encoding="utf-8"))
    assert m2_rep["alignment"]["has_duplicate_pts"] is True and m2_rep["alignment"]["unauthorized_duplicate_pts"] is True
    # M3: raw duplicate JSON keys in GT frame map and class map -> exit 2
    coco = tmp_path / "c.json"; coco.write_text('{"images":[{"id":10,"width":1000,"height":1000}],"annotations":[{"image_id":10,"category_id":7,"bbox":[0,0,1000,1000]}]}', encoding="utf-8")
    fm_dup = tmp_path / "fm_dup.json"; fm_dup.write_text('{"frames":{"10":1,"10":0}}', encoding="utf-8")
    cm_ok = tmp_path / "cm_ok.json"; cm_ok.write_text('{"7":0}', encoding="utf-8")
    fm_ok = tmp_path / "fm_ok.json"; fm_ok.write_text('{"frames":{"10":0}}', encoding="utf-8")
    cm_dup = tmp_path / "cm_dup.json"; cm_dup.write_text('{"7":1,"7":0}', encoding="utf-8")
    assert _run(PAR_SCRIPT, "--ref", str(good), "--got", str(good), "--gt", str(coco), "--gt-frame-map", str(fm_dup), "--gt-class-map", str(cm_ok)).returncode == 2
    assert _run(PAR_SCRIPT, "--ref", str(good), "--got", str(good), "--gt", str(coco), "--gt-frame-map", str(fm_ok), "--gt-class-map", str(cm_dup)).returncode == 2
    # M4: GT JSONL conflicting coord_space rejected (exit 2); explicit source_norm_xyxy accepted
    gt_bad_cs = _write_jsonl(tmp_path / "gt_bad_cs.jsonl", [{"presentation_index": 0, "coord_space": "pixel_xywh", "annotations": [{"class_id": 0, "box": [0, 0, 1, 1]}]}])
    gt_ok_cs = _write_jsonl(tmp_path / "gt_ok_cs.jsonl", [{"presentation_index": 0, "coord_space": "source_norm_xyxy", "annotations": [{"class_id": 0, "box": [0.1, 0.1, 0.5, 0.5]}]}])
    assert _run(PAR_SCRIPT, "--ref", str(good), "--got", str(good), "--gt", str(gt_bad_cs)).returncode == 2 and _run(PAR_SCRIPT, "--ref", str(good), "--got", str(good), "--gt", str(gt_ok_cs)).returncode == 0
    # M5: alignment pass + quality gate fail -> exit=1, strict_verified=False, alignment_pass=True, quality_gates_pass=False
    empty_got = _make_offline(tmp_path / "eg.jsonl", [{"presentation_index": 0, "media_pts_ns": 0, "detections": []}])
    m5_j, m5_md = tmp_path / "m5.json", tmp_path / "m5.md"
    assert _run(PAR_SCRIPT, "--ref", str(good), "--got", str(empty_got), "--gate-max-count-diff", "0", "--diagnostic-exit-zero", "--json-out", str(m5_j), "--md-out", str(m5_md)).returncode == 1
    m5, md_txt = json.loads(m5_j.read_text(encoding="utf-8")), m5_md.read_text(encoding="utf-8")
    assert m5["strict_verified"] is False and m5["alignment_pass"] is True and m5["quality_gates_pass"] is False and "**Strict**: `False`" in md_txt and "**Alignment**: `True`" in md_txt and "**Quality**: `False`" in md_txt
    # N1: 400-digit and 5000-digit huge ints -> exit 2 with no Traceback
    for digits in (400, 5000):
        hp = tmp_path / f"huge_{digits}.jsonl"
        hp.write_text('{"schema":"vb.offline-frame/1","stream_id":"s","stream_epoch":0,"presentation_index":0,"media_pts_ns":0,"src_w":1000,"src_h":1000,"preprocess":{"pts_source":"media_pts"},"detections":[{"class_id":0,"score":' + ("9" * digits) + ',"box":[0.1,0.1,0.5,0.5]}]}\n'
                      '{"schema":"vb.offline-eof/1","stream_id":"s","stream_epoch":0,"eof_reason":"eof","total_frames":1,"frame_completeness":"manifest_verified","preprocess":{"pts_source":"media_pts"}}\n', encoding="utf-8")
        rh = _run(PAR_SCRIPT, "--ref", str(hp), "--got", str(good)); assert rh.returncode == 2 and "Traceback" not in rh.stderr
    # N2: orphan --gt-class-map / --gt-frame-map without --gt -> exit 2
    assert _run(PAR_SCRIPT, "--ref", str(good), "--got", str(good), "--gt-class-map", str(cm_ok)).returncode == 2 and _run(PAR_SCRIPT, "--ref", str(good), "--got", str(good), "--gt-frame-map", str(fm_ok)).returncode == 2


def test_r2_alias_key_conflicts_and_output_collision_guards(tmp_path: pathlib.Path):
    s_p = _make_offline(tmp_path / "s.jsonl", [{"presentation_index": 0, "media_pts_ns": 0, "detections": [_det([0.0, 0.0, 1.0, 1.0])]}])
    coco = tmp_path / "c.json"
    coco.write_text('{"images":[{"id":10,"width":1000,"height":1000}],"annotations":[{"image_id":10,"category_id":7,"bbox":[0,0,1000,1000]}]}', encoding="utf-8")
    cm = tmp_path / "cm.json"; cm.write_text('{"7":0}', encoding="utf-8")

    # R2-M1: conflicting alias keys in --gt-frame-map (even with --diagnostic-exit-zero) -> exit 2 & no report
    for bad_fm in ('{"frames":{"10":0},"images":{"10":1}}', '{"frames":{"10":0},"category_map":{"7":0},"categories":{"7":1}}', '{"frames":{"10":0},"category_map":null}'):
        fmp = tmp_path / "bad_fm.json"; fmp.write_text(bad_fm, encoding="utf-8"); rep_out = tmp_path / "no_rep.json"
        assert _run(PAR_SCRIPT, "--ref", str(s_p), "--got", str(s_p), "--gt", str(coco), "--gt-frame-map", str(fmp), "--gt-class-map", str(cm), "--diagnostic-exit-zero", "--json-out", str(rep_out)).returncode == 2 and not rep_out.exists()
    fm_single = tmp_path / "fm_img.json"; fm_single.write_text('{"images":{"10":0},"categories":{"7":0}}', encoding="utf-8")
    assert _run(PAR_SCRIPT, "--ref", str(s_p), "--got", str(s_p), "--gt", str(coco), "--gt-frame-map", str(fm_single)).returncode == 0
    gt_both = _write_jsonl(tmp_path / "gt_both.jsonl", [{"presentation_index": 0, "annotations": [{"class_id": 0, "box": [0, 0, 1, 1], "bbox": [0, 0, 1, 1]}]}])
    assert _run(PAR_SCRIPT, "--ref", str(s_p), "--got", str(s_p), "--gt", str(gt_both)).returncode == 2

    # R2-M2: output vs input (same path, symlink, hardlink) and json-out == md-out -> exit 2, input preserved
    t_p = tmp_path / "t.jsonl"; orig_bytes = s_p.read_bytes(); t_p.write_bytes(orig_bytes)
    sym_p = tmp_path / "t_sym.jsonl"; sym_p.symlink_to(t_p)
    hard_p = tmp_path / "t_hard.jsonl"; os.link(t_p, hard_p)
    for out_cand in (t_p, sym_p, hard_p):
        assert _run(PAR_SCRIPT, "--ref", str(t_p), "--got", str(s_p), "--json-out", str(out_cand)).returncode == 2 and t_p.read_bytes() == orig_bytes
    both_out = tmp_path / "same_rep.out"
    assert _run(PAR_SCRIPT, "--ref", str(s_p), "--got", str(s_p), "--json-out", str(both_out), "--md-out", str(both_out)).returncode == 2 and not both_out.exists()


def test_r3_r4_render_diff_batch_preflight_and_pairwise_collisions(tmp_path: pathlib.Path, monkeypatch):
    ref_p = _make_offline(tmp_path / "r.jsonl", [
        {"presentation_index": 0, "media_pts_ns": 0, "detections": [_det([0.1, 0.1, 0.2, 0.2]), _det([0.3, 0.3, 0.4, 0.4])]},
        {"presentation_index": 1, "media_pts_ns": 40_000_000, "detections": [_det([0.1, 0.1, 0.2, 0.2])]},
    ])
    got_p = _make_offline(tmp_path / "g.jsonl", [{"presentation_index": 0, "media_pts_ns": 0}, {"presentation_index": 1, "media_pts_ns": 40_000_000}])
    orig_ref = ref_p.read_bytes(); vid = tmp_path / "v.mp4"; vid.write_bytes(b"vid")
    rd = tmp_path / "rd"; rd.mkdir(); png0, png1 = rd / "diff_ref0_got0.png", rd / "diff_ref1_got1.png"
    png1.symlink_to(ref_p); rep_j, rep_m = tmp_path / "rep.json", tmp_path / "rep.md"
    calls: list[list[str]] = []
    monkeypatch.setattr(par.shutil, "which", lambda _: "/usr/bin/ffmpeg")
    monkeypatch.setattr(par.importlib, "import_module", lambda _: object())
    monkeypatch.setattr(par.subprocess, "run", lambda cmd, **kw: (calls.append(cmd), subprocess.CompletedProcess(cmd, 1, "", ""))[1])
    base_args = ["--ref", str(ref_p), "--got", str(got_p), "--video", str(vid), "--render-diff-dir", str(rd), "--json-out", str(rep_j), "--md-out", str(rep_m)]
    # R3-M1: 2nd PNG collides with input (1st absent / 1st pre-existing / new_rd vs json-out / missing PIL)
    assert par.main(base_args) == 2 and not png0.exists() and not rep_j.exists() and not rep_m.exists() and not calls and ref_p.read_bytes() == orig_ref
    png0.write_bytes(b"old")
    assert par.main(base_args) == 2 and png0.read_bytes() == b"old" and not rep_j.exists() and not calls
    new_rd = tmp_path / "new_rd"
    assert par.main(["--ref", str(ref_p), "--got", str(got_p), "--video", str(vid), "--render-diff-dir", str(new_rd), "--json-out", str(new_rd / "diff_ref1_got1.png")]) == 2 and not new_rd.exists()
    monkeypatch.setattr(par.importlib, "import_module", lambda _: (_ for _ in ()).throw(ImportError("no PIL")))
    assert par.main(base_args) == 2 and not rep_j.exists()
    png1.unlink(); png0.unlink()
    assert par.main(base_args) == 0 and json.loads(rep_j.read_text(encoding="utf-8"))["diff_render"]["status"] == "skipped" and not calls
    rep_j.unlink(); rep_m.unlink()
    # R4-M1: pairwise planned PNG collisions (forward/reverse dangling symlink, mutual loop, hardlink pair) in both render & missing-PIL modes
    for mode_pil in (lambda _: object(), lambda _: (_ for _ in ()).throw(ImportError("no PIL"))):
        monkeypatch.setattr(par.importlib, "import_module", mode_pil)
        for src, dst in ((png0, "diff_ref1_got1.png"), (png1, "diff_ref0_got0.png")):
            src.symlink_to(dst)
            assert par.main(base_args) == 2 and src.is_symlink() and str(src.readlink()) == dst and not rep_j.exists() and not calls
            src.unlink()
        png0.write_bytes(b"shared"); os.link(png0, png1)
        assert par.main(base_args) == 2 and png0.read_bytes() == b"shared" and not rep_j.exists() and not calls
        png0.unlink(); png1.unlink()
    png0.symlink_to("diff_ref1_got1.png"); png1.symlink_to("diff_ref0_got0.png")
    assert par.main(base_args) == 2 and not rep_j.exists() and not calls
    png0.unlink(); png1.unlink()
    # Unrelated dangling symlink is atomically replaced via os.replace (never written through) when render succeeds
    monkeypatch.setattr(par.importlib, "import_module", lambda _: _make_stub_pil())
    monkeypatch.setattr(par.subprocess, "run", lambda cmd, **kw: (calls.append(cmd), subprocess.CompletedProcess(cmd, 0, b"\x89PNG\r\n\x1a\nok", b""))[1])
    png0.symlink_to(tmp_path / "unrelated_target.png")
    assert par.main(base_args) == 0 and not png0.is_symlink() and png0.read_bytes().startswith(b"\x89PNG") and not (tmp_path / "unrelated_target.png").exists() and len(calls) == 2


def test_r5_r6_r7_unified_plan_dotdot_roles_and_hardlinks(tmp_path: pathlib.Path, monkeypatch):
    ref_p = _make_offline(tmp_path / "r.jsonl", [{"presentation_index": 0, "media_pts_ns": 0}, {"presentation_index": 1, "media_pts_ns": 1_000_000_000}])
    orig_ref, vid, calls = ref_p.read_bytes(), tmp_path / "v.mp4", []
    vid.write_bytes(b"vid")
    monkeypatch.setattr(par.shutil, "which", lambda _: "/usr/bin/ffmpeg")
    monkeypatch.setattr(par.subprocess, "run", lambda cmd, **kw: (calls.append(cmd), subprocess.CompletedProcess(cmd, 1, "", ""))[1])
    for mode_pil in (lambda _: object(), lambda _: (_ for _ in ()).throw(ImportError("no PIL"))):
        monkeypatch.setattr(par.importlib, "import_module", mode_pil)
        tag = str(id(mode_pil))
        d1 = tmp_path / f"c1_{tag}"; out1 = d1 / "out"; out1.mkdir(parents=True)
        j1 = d1 / "j"; j1.write_text("previous report", encoding="utf-8")
        for bad_md in (out1 / "diff_ref0_got0.png" / "report.md", out1 / "diff_ref0_got0.png" / ".." / "m"):
            assert par.main(["--ref", str(ref_p), "--got", str(ref_p), "--video", str(vid), "--render-diff-dir", str(out1), "--json-out", str(j1), "--md-out", str(bad_md)]) == 2
            assert j1.read_text(encoding="utf-8") == "previous report" and list(out1.iterdir()) == [] and not calls
        d2 = tmp_path / f"c2_{tag}"; d2.mkdir()
        assert par.main(["--ref", str(ref_p), "--got", str(ref_p), "--video", str(vid), "--render-diff-dir", str(d2 / "out"), "--json-out", str(d2 / "out"), "--md-out", str(d2 / "m")]) == 2 and list(d2.iterdir()) == [] and not calls
        d3 = tmp_path / f"c3_{tag}"; d3.mkdir()
        for j_arg, m_arg in ((d3 / "a", d3 / "a" / "b.md"), (d3 / "a" / "b.json", d3 / "a"), (d3 / "a", d3 / "a" / ".." / "m"), (d3 / "a" / ".." / "j", d3 / "a")):
            assert par.main(["--ref", str(ref_p), "--got", str(ref_p), "--json-out", str(j_arg), "--md-out", str(m_arg)]) == 2 and list(d3.iterdir()) == []
        # R7-M1: nonexistent intermediate a/.. must NOT skip hardlink inode checks on reports or planned PNGs
        d5 = tmp_path / f"c5_{tag}"; d5.mkdir(); os.link(ref_p, d5 / "j")
        assert par.main(["--ref", str(ref_p), "--got", str(ref_p), "--json-out", str(d5 / "a" / ".." / "j"), "--md-out", str(d5 / "m")]) == 2 and os.path.samefile(ref_p, d5 / "j") and not (d5 / "m").exists() and not (d5 / "a").exists()
        os.link(ref_p, d5 / "m2")
        assert par.main(["--ref", str(ref_p), "--got", str(ref_p), "--md-out", str(d5 / "a" / ".." / "m2"), "--json-out", str(d5 / "j2")]) == 2 and os.path.samefile(ref_p, d5 / "m2") and not (d5 / "j2").exists()
        d6 = tmp_path / f"c6_{tag}"; o6 = d6 / "out"; o6.mkdir(parents=True); os.link(ref_p, o6 / "diff_ref0_got0.png")
        assert par.main(["--ref", str(ref_p), "--got", str(ref_p), "--video", str(vid), "--render-diff-dir", str(d6 / "a" / ".." / "out"), "--json-out", str(d6 / "j"), "--md-out", str(d6 / "m")]) == 2 and os.path.samefile(ref_p, o6 / "diff_ref0_got0.png") and not (d6 / "j").exists() and not calls
        d7 = tmp_path / f"c7_{tag}"; o7 = d7 / "out"; o7.mkdir(parents=True); p7a = o7 / "diff_ref0_got0.png"; p7a.write_bytes(b"old"); os.link(p7a, o7 / "diff_ref1_got1.png")
        assert par.main(["--ref", str(ref_p), "--got", str(ref_p), "--video", str(vid), "--render-diff-dir", str(d7 / "a" / ".." / "out"), "--json-out", str(d7 / "j"), "--md-out", str(d7 / "m")]) == 2 and p7a.read_bytes() == b"old" and not (d7 / "j").exists() and not calls
        # Valid non-conflicting ../ control passes
        d4 = tmp_path / f"c4_{tag}"; (d4 / "sub").mkdir(parents=True)
        assert par.main(["--ref", str(ref_p), "--got", str(ref_p), "--video", str(vid), "--render-diff-dir", str(d4), "--json-out", str(d4 / "j"), "--md-out", str(d4 / "sub" / ".." / "m")]) == 0 and (d4 / "j").is_file() and (d4 / "m").is_file()
        assert ref_p.read_bytes() == orig_ref; calls.clear()


@pytest.mark.skipif(par.shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_r8_real_ffmpeg_pipe_percent_d_dir_and_symlink(tmp_path: pathlib.Path, monkeypatch):
    vid = tmp_path / "v%d.mkv"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "lavfi", "-i", "color=red:size=32x32:rate=1:duration=1", "-f", "lavfi", "-i", "color=blue:size=32x32:rate=1:duration=1", "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0", "-c:v", "ffv1", str(vid)], check=True)
    ref_p = _make_offline(tmp_path / "r.jsonl", [{"presentation_index": 0, "media_pts_ns": 0}, {"presentation_index": 1, "media_pts_ns": 1_000_000_000}], src_w=32, src_h=32)
    orig_ref, ref_ino = ref_p.read_bytes(), ref_p.stat().st_ino
    out1 = tmp_path / "out1"; out1.mkdir(); os.link(ref_p, out1 / "diff_ref0_got0.png")
    prev_j = tmp_path / "prev.json"; prev_j.write_text("prev", encoding="utf-8"); os.link(prev_j, out1 / "diff_ref1_got1.png")
    out_pct = tmp_path / "out%d"; out_pct.mkdir(); link_dir = tmp_path / "link_dir"; link_dir.symlink_to(out_pct)
    _stub, real_import = _make_stub_pil(), par.importlib.import_module
    def _pil_or_stub(name: str):
        try: return real_import(name)
        except ImportError: return _stub
    for rdir, rj in ((out_pct, tmp_path / "j1.json"), (link_dir, tmp_path / "j2.json")):
        for f in out_pct.iterdir(): f.unlink()
        monkeypatch.setattr(par.importlib, "import_module", _pil_or_stub)
        assert par.main(["--ref", str(ref_p), "--got", str(ref_p), "--video", str(vid), "--render-diff-dir", str(rdir), "--json-out", str(rj)]) == 0
        assert (out_pct / "diff_ref0_got0.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n") and (out_pct / "diff_ref1_got1.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        assert ref_p.read_bytes() == orig_ref and ref_p.stat().st_ino == ref_ino and (out1 / "diff_ref0_got0.png").read_bytes() == orig_ref and (out1 / "diff_ref1_got1.png").read_text(encoding="utf-8") == "prev"
    monkeypatch.setattr(par.importlib, "import_module", lambda _: (_ for _ in ()).throw(ImportError("no PIL")))
    rj3 = tmp_path / "j3.json"
    assert par.main(["--ref", str(ref_p), "--got", str(ref_p), "--video", str(vid), "--render-diff-dir", str(tmp_path / "out_nopil%d"), "--json-out", str(rj3)]) == 0
    assert json.loads(rj3.read_text(encoding="utf-8"))["diff_render"]["status"] == "skipped" and ref_p.read_bytes() == orig_ref and (out1 / "diff_ref0_got0.png").read_bytes() == orig_ref
    # R9-M1: duplicate media_pts_ns frames skipped (never sought via ambiguous timestamp), unique PTS frames still rendered
    monkeypatch.setattr(par.importlib, "import_module", _pil_or_stub)
    dup2 = _make_offline(tmp_path / "dup2.jsonl", [{"presentation_index": 0, "media_pts_ns": 0}, {"presentation_index": 1, "media_pts_ns": 0, "detections": [_det([0.1, 0.1, 0.5, 0.5])]}], src_w=32, src_h=32)
    dup2_g = _make_offline(tmp_path / "dup2g.jsonl", [{"presentation_index": 0, "media_pts_ns": 0}, {"presentation_index": 1, "media_pts_ns": 0}], src_w=32, src_h=32)
    for tk, nm in (("2", "all2"), ("1", "only2nd")):
        dd, dj = tmp_path / f"dup_{nm}", tmp_path / f"dup_{nm}.json"
        assert par.main(["--ref", str(dup2), "--got", str(dup2_g), "--duplicate-pts", "rank", "--top-k", tk, "--video", str(vid), "--render-diff-dir", str(dd), "--json-out", str(dj)]) == 0
        dr = json.loads(dj.read_text(encoding="utf-8"))
        assert dr["diff_render"]["status"] == "skipped" and "duplicate" in dr["diff_render"]["reason"] and dr["diff_render"]["rendered"] == [] and all(r["diff_image"] is None for r in dr["top_k_frames"]) and not dd.exists()
    mix3 = _make_offline(tmp_path / "mix3.jsonl", [{"presentation_index": 0, "media_pts_ns": 0}, {"presentation_index": 1, "media_pts_ns": 0}, {"presentation_index": 2, "media_pts_ns": 1_000_000_000}], src_w=32, src_h=32)
    md, mj = tmp_path / "mix_rd", tmp_path / "mix.json"
    assert par.main(["--ref", str(mix3), "--got", str(mix3), "--duplicate-pts", "rank", "--video", str(vid), "--render-diff-dir", str(md), "--json-out", str(mj)]) == 0
    mr = json.loads(mj.read_text(encoding="utf-8"))
    assert mr["diff_render"]["status"] == "rendered" and "skipped 2 frame(s) with duplicate" in mr["diff_render"]["reason"] and len(mr["diff_render"]["rendered"]) == 1
    assert (md / "diff_ref2_got2.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n") and not (md / "diff_ref0_got0.png").exists() and not (md / "diff_ref1_got1.png").exists()
    assert [r["diff_image"] is not None for r in sorted(mr["top_k_frames"], key=lambda x: x["ref_presentation_index"])] == [False, False, True]
