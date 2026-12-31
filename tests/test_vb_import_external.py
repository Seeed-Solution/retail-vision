"""Unit tests for tools/vb_import_external.py (M0-PR1a)."""
from __future__ import annotations

import json, pathlib, subprocess, sys
from typing import Any
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]; IMP_SCRIPT = str(ROOT / "tools" / "vb_import_external.py")


def _write_jsonl(path: pathlib.Path, rows: list[dict[str, Any]]) -> pathlib.Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"); return path


def _run_imp(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, IMP_SCRIPT, *args], text=True, capture_output=True)


def test_four_frozen_formats_with_manifest_and_class_map(tmp_path: pathlib.Path):
    manifest = _write_jsonl(tmp_path / "m.jsonl", [{"stream_id": "camA", "stream_epoch": 1, "presentation_index": 0, "media_pts_ns": 1_000_000_000, "src_w": 1000, "src_h": 500}, {"stream_id": "camA", "stream_epoch": 1, "presentation_index": 1, "media_pts_ns": 1_040_000_000, "src_w": 1000, "src_h": 500}])
    ext_in = _write_jsonl(tmp_path / "ext.jsonl", [{"schema": "vb.external-meta/1", "stream_id": "camA", "stream_epoch": 1, "coord_space": "source_px"}, {"schema": "vb.external-det/1", "presentation_index": 0, "pts_s": 1.0, "detections": [{"class_name": "person", "score": 0.9, "bbox": [100, 50, 300, 250]}, {"class_name": "other", "score": 0.4, "bbox": [10, 10, 20, 20]}]}, {"schema": "vb.external-det/1", "presentation_index": 1, "pts_ms": 1040.0, "detections": []}])
    ult_in = _write_jsonl(tmp_path / "ult.jsonl", [{"frame_index": 0, "objects": [{"class": 0, "name": "person", "confidence": 0.9, "box": {"x1": 100, "y1": 50, "x2": 300, "y2": 250}, "keypoints": {"x": [200], "y": [150], "visible": [0.95]}}]}, {"frame_index": 1, "objects": []}])
    ds_in = _write_jsonl(tmp_path / "ds.jsonl", [{"frame_num": 0, "buf_pts": 1_000_000_000, "objects": [{"class_id": 0, "confidence": 0.9, "rect_params": {"left": 100, "top": 50, "width": 200, "height": 200}}]}, {"frame_num": 1, "buf_pts": 1_040_000_000, "objects": []}])
    trt_in = _write_jsonl(tmp_path / "trt.jsonl", [{"frame_idx": 0, "pts_ns": 1_000_000_000, "boxes_xyxy": [[100, 50, 300, 250]], "scores": [0.9], "class_ids": [0], "keypoints": [[[200, 150, 0.95]]]}, {"frame_idx": 1, "pts_ns": 1_040_000_000, "boxes_xyxy": [], "scores": [], "class_ids": []}])
    for fmt, src, extra in (("external", ext_in, ["--class-map", json.dumps({"person": 0}), "--drop-unmapped-classes"]), ("ultralytics", ult_in, ["--stream-id", "camA", "--stream-epoch", "1"]), ("deepstream", ds_in, ["--stream-id", "camA", "--stream-epoch", "1"]), ("tensorrt", trt_in, ["--stream-id", "camA", "--stream-epoch", "1"])):
        out_p = tmp_path / f"{fmt}_out.jsonl"
        res = _run_imp("--format", fmt, "--in", str(src), "--out", str(out_p), "--frame-manifest", str(manifest), *extra)
        assert res.returncode == 0, f"{fmt}: {res.stderr}"
        recs = [json.loads(ln) for ln in out_p.read_text(encoding="utf-8").splitlines()]
        assert recs[-1]["schema"] == "vb.offline-eof/1" and recs[-1]["frame_completeness"] == "manifest_verified" and recs[-1]["preprocess"]["pts_source"] == "media_pts" and recs[0]["media_pts_ns"] == 1_000_000_000 and recs[0]["detections"][0]["box"] == [0.1, 0.1, 0.3, 0.5]
    assert _run_imp("--format", "ultralytics", "--in", str(ds_in), "--out", str(tmp_path / "x.jsonl"), "--src-w", "1000", "--src-h", "500").returncode == 2


def test_ultralytics_in_dir_numeric_sort_and_all_empty_manifest(tmp_path: pathlib.Path):
    in_dir = tmp_path / "ult_dir"; in_dir.mkdir()
    (in_dir / "10.json").write_text("[]", encoding="utf-8")
    (in_dir / "0.json").write_text(json.dumps([{"class": 0, "confidence": 0.8, "box": {"x1": 0, "y1": 0, "x2": 100, "y2": 100}}]), encoding="utf-8")
    (in_dir / "2.json").write_text("[]", encoding="utf-8")
    out_sparse = tmp_path / "sparse.jsonl"
    res = _run_imp("--format", "ultralytics", "--in-dir", str(in_dir), "--out", str(out_sparse), "--src-w", "1000", "--src-h", "1000", "--synthesize-pts-from-fps", "25")
    assert res.returncode == 0, res.stderr
    recs = [json.loads(ln) for ln in out_sparse.read_text(encoding="utf-8").splitlines()]
    assert [r["presentation_index"] for r in recs[:-1]] == [0, 2, 10] and [r["media_pts_ns"] for r in recs[:-1]] == [0, 80_000_000, 400_000_000]
    assert recs[-1]["frame_completeness"] == "unverified_sparse" and recs[-1]["preprocess"]["pts_source"] == "synthesized_cfr"

    manifest = _write_jsonl(tmp_path / "m.jsonl", [
        {"presentation_index": 0, "media_pts_ns": 0, "src_w": 640, "src_h": 480},
        {"presentation_index": 1, "media_pts_ns": 40_000_000, "src_w": 640, "src_h": 480},
    ])
    empty_in = tmp_path / "empty.json"; empty_in.write_text("[]", encoding="utf-8")
    out_empty = tmp_path / "empty_out.jsonl"
    assert _run_imp("--format", "ultralytics", "--in", str(empty_in), "--out", str(out_empty), "--frame-manifest", str(manifest)).returncode == 2 and not out_empty.exists()
    assert _run_imp("--format", "ultralytics", "--in", str(empty_in), "--out", str(out_empty), "--frame-manifest", str(manifest), "--omit-empty-frames").returncode == 0
    er = [json.loads(ln) for ln in out_empty.read_text(encoding="utf-8").splitlines()]
    assert er[-1]["frame_completeness"] == "manifest_verified" and er[-1]["empty_frames_filled"] == 2


def test_missing_middle_frame_manifest_conflicts_and_no_source_declared_complete(tmp_path: pathlib.Path):
    manifest = _write_jsonl(tmp_path / "m.jsonl", [
        {"stream_id": "s1", "stream_epoch": 0, "presentation_index": 0, "media_pts_ns": 0, "src_w": 100, "src_h": 100},
        {"stream_id": "s1", "stream_epoch": 0, "presentation_index": 1, "media_pts_ns": 33_333_333, "src_w": 100, "src_h": 100},
        {"stream_id": "s1", "stream_epoch": 0, "presentation_index": 2, "media_pts_ns": 66_666_667, "src_w": 100, "src_h": 100},
    ])
    missing_mid = _write_jsonl(tmp_path / "mid.jsonl", [
        {"frame_idx": 0, "pts_ns": 0, "boxes_xyxy": [[10, 10, 50, 50]], "scores": [0.9], "class_ids": [0]},
        {"frame_idx": 2, "pts_ns": 66_666_667, "boxes_xyxy": [[20, 20, 60, 60]], "scores": [0.8], "class_ids": [0]},
    ])
    out_p = tmp_path / "out.jsonl"
    assert _run_imp("--format", "tensorrt", "--in", str(missing_mid), "--out", str(out_p),
                    "--frame-manifest", str(manifest), "--stream-id", "s1").returncode == 2
    assert not out_p.exists()

    assert _run_imp("--format", "tensorrt", "--in", str(missing_mid), "--out", str(out_p),
                    "--frame-manifest", str(manifest), "--stream-id", "s1", "--omit-empty-frames").returncode == 0
    recs = [json.loads(ln) for ln in out_p.read_text(encoding="utf-8").splitlines()]
    assert [r["presentation_index"] for r in recs[:-1]] == [0, 1, 2]
    assert recs[1]["detections"] == []
    assert recs[-1]["frame_completeness"] == "manifest_verified"

    # Out-of-manifest, PTS conflict, stream_id mismatch, duplicate index -> exit 2
    oob = _write_jsonl(tmp_path / "oob.jsonl", [{"frame_idx": 5, "pts_ns": 0, "boxes_xyxy": [], "scores": [], "class_ids": []}])
    pts_bad = _write_jsonl(tmp_path / "pbad.jsonl", [{"frame_idx": 0, "pts_ns": 9, "boxes_xyxy": [], "scores": [], "class_ids": []}])
    dup = _write_jsonl(tmp_path / "dup.jsonl", [
        {"frame_idx": 0, "pts_ns": 0, "boxes_xyxy": [], "scores": [], "class_ids": []},
        {"frame_idx": 0, "pts_ns": 0, "boxes_xyxy": [], "scores": [], "class_ids": []},
    ])
    for bad_p, sid in ((oob, "s1"), (pts_bad, "s1"), (dup, "s1"), (missing_mid, "WRONG")):
        assert _run_imp("--format", "tensorrt", "--in", str(bad_p), "--out", str(tmp_path / "bad.jsonl"),
                        "--frame-manifest", str(manifest), "--stream-id", sid, "--omit-empty-frames").returncode == 2

    # Without manifest: NEVER emit source_declared_complete even when meta.total_frames matches!
    contig = _write_jsonl(tmp_path / "c.jsonl", [
        {"frame_idx": 0, "boxes_xyxy": [], "scores": [], "class_ids": []},
        {"frame_idx": 1, "boxes_xyxy": [], "scores": [], "class_ids": []},
    ])
    meta_tf = tmp_path / "meta_tf.json"
    meta_tf.write_text(json.dumps({"schema": "vb.external-meta/1", "total_frames": 2}), encoding="utf-8")
    out_nom = tmp_path / "nom.jsonl"
    assert _run_imp("--format", "tensorrt", "--in", str(contig), "--out", str(out_nom),
                    "--meta", str(meta_tf), "--src-w", "100", "--src-h", "100").returncode == 0
    nrecs = [json.loads(ln) for ln in out_nom.read_text(encoding="utf-8").splitlines()]
    assert nrecs[-1]["frame_completeness"] == "unverified_coverage"
    assert nrecs[0]["media_pts_ns"] is None
    assert nrecs[0]["preprocess"]["pts_source"] == "none"

    # Mismatched meta.total_frames still rejected (exit 2)
    meta_bad_tf = tmp_path / "meta_bad_tf.json"
    meta_bad_tf.write_text(json.dumps({"schema": "vb.external-meta/1", "total_frames": 5}), encoding="utf-8")
    assert _run_imp("--format", "tensorrt", "--in", str(contig), "--out", str(tmp_path / "x.jsonl"),
                    "--meta", str(meta_bad_tf), "--src-w", "100", "--src-h", "100").returncode == 2


def test_exact_decimal_to_ns_rounding_and_invalid_pts_rejected(tmp_path: pathlib.Path):
    # Codex R4 #1: "0.0000000005" + "0"*50 + "1" MUST round to 1 ns (no prec=50 truncation)
    long_gt_half = "0.0000000005" + ("0" * 50) + "1"
    in_p = tmp_path / "dec.jsonl"
    in_p.write_text("\n".join([
        '{"schema":"vb.external-det/1","presentation_index":0,"pts_s":0.0000000005,"detections":[]}',
        '{"schema":"vb.external-det/1","presentation_index":1,"pts_s":' + long_gt_half + ',"detections":[]}',
        '{"schema":"vb.external-det/1","presentation_index":2,"pts_s":0.0000000015,"detections":[]}',
        '{"schema":"vb.external-det/1","presentation_index":3,"pts_s":123456789.1234567895,"detections":[]}',
    ]) + "\n", encoding="utf-8")
    out_p = tmp_path / "dec_out.jsonl"
    assert _run_imp("--format", "external", "--in", str(in_p), "--out", str(out_p), "--src-w", "100", "--src-h", "100").returncode == 0
    recs = [json.loads(ln) for ln in out_p.read_text(encoding="utf-8").splitlines()]
    assert [r["media_pts_ns"] for r in recs[:-1]] == [0, 1, 2, 123456789123456790]

    for bad_line in (
        '{"frame_num":0,"buf_pts":18446744073709551615,"objects":[]}',
        '{"frame_num":0,"buf_pts":-1,"objects":[]}',
        '{"frame_num":0,"buf_pts":true,"objects":[]}',
        '{"frame_num":0,"buf_pts":NaN,"objects":[]}',
    ):
        bp = tmp_path / "bad.jsonl"
        bp.write_text(bad_line + "\n", encoding="utf-8")
        assert _run_imp("--format", "deepstream", "--in", str(bp), "--out", str(tmp_path / "o.jsonl"),
                        "--src-w", "100", "--src-h", "100").returncode == 2


def test_model_canvas_px_nonsquare_hw_keypoints_and_cli_meta_conflicts(tmp_path: pathlib.Path):
    # Non-square model_hw = [H=384, W=640] on 1280x720, align=center -> scale=0.5, pad_x=0, pad_y=12
    trt_in = _write_jsonl(tmp_path / "canvas.jsonl", [{
        "frame_idx": 0, "pts_ns": 0,
        "boxes_xyxy": [[10, 0, 50, 10], [64, 48, 320, 192]],
        "scores": [0.95, 0.85], "class_ids": [0, 1],
        "keypoints": [[[20, 5, 0.99]], [[192, 120, 0.88]]],
    }])
    out_p = tmp_path / "canvas_out.jsonl"
    res = _run_imp("--format", "tensorrt", "--in", str(trt_in), "--out", str(out_p),
                   "--src-w", "1280", "--src-h", "720", "--coord-space", "model_canvas_px",
                   "--model-hw", "384,640", "--align", "center")
    assert res.returncode == 0, res.stderr
    recs = [json.loads(ln) for ln in out_p.read_text(encoding="utf-8").splitlines()]
    assert recs[-1]["degenerate_boxes_dropped"] == 1
    det = recs[0]["detections"][0]
    assert det["class_id"] == 1 and det["box"] == [0.1, 0.1, 0.5, 0.5] and det["keypoints"] == [[0.3, 0.3, 0.88]]

    # Explicit model_h/model_w in meta works
    meta_ok = tmp_path / "meta_ok.json"
    meta_ok.write_text(json.dumps({
        "schema": "vb.external-meta/1", "coord_space": "model_canvas_px",
        "model_h": 384, "model_w": 640, "align": "center",
    }), encoding="utf-8")
    assert _run_imp("--format", "tensorrt", "--in", str(trt_in), "--out", str(tmp_path / "ok2.jsonl"),
                    "--meta", str(meta_ok), "--src-w", "1280", "--src-h", "720").returncode == 0

    # CLI vs meta conflicts MUST reject with exit 2 (Bug 2)
    meta_full = tmp_path / "meta_full.json"
    meta_full.write_text(json.dumps({
        "schema": "vb.external-meta/1", "coord_space": "model_canvas_px",
        "model_hw": [384, 640], "align": "center", "scale": 0.5, "pad_x": 0.0, "pad_y": 12.0,
    }), encoding="utf-8")
    conflict_cases = [
        ["--coord-space", "source_px"],
        ["--model-hw", "640,384"],
        ["--align", "top_left"],
        ["--scale", "0.25", "--pad-x", "0", "--pad-y", "12"],
        ["--scale", "0.5", "--pad-x", "5", "--pad-y", "12"],
        ["--scale", "0.5", "--pad-x", "0", "--pad-y", "99"],
    ]
    for cli_flags in conflict_cases:
        assert _run_imp("--format", "tensorrt", "--in", str(trt_in), "--out", str(tmp_path / "cf.jsonl"),
                        "--meta", str(meta_full), "--src-w", "1280", "--src-h", "720", *cli_flags).returncode == 2

    # Missing geometry, contradictory dual geometry, scale <= 0, internal meta model_hw vs model_w/h conflict
    for flags in (
        ["--coord-space", "model_canvas_px", "--model-hw", "384,640"],
        ["--coord-space", "model_canvas_px", "--model-hw", "384,640", "--align", "center", "--scale", "0.5", "--pad-x", "0", "--pad-y", "99"],
        ["--coord-space", "model_canvas_px", "--scale", "0", "--pad-x", "0", "--pad-y", "0"],
    ):
        assert _run_imp("--format", "tensorrt", "--in", str(trt_in), "--out", str(tmp_path / "m.jsonl"), "--src-w", "1280", "--src-h", "720", *flags).returncode == 2
    bad_meta = tmp_path / "bad_meta.json"
    bad_meta.write_text(json.dumps({"model_hw": [384, 640], "model_h": 640, "model_w": 384, "coord_space": "model_canvas_px", "align": "center"}), encoding="utf-8")
    assert _run_imp("--format", "tensorrt", "--in", str(trt_in), "--out", str(tmp_path / "m4.jsonl"), "--meta", str(bad_meta), "--src-w", "1280", "--src-h", "720").returncode == 2
    assert (h := _run_imp("--help")).returncode == 0 and "[H, W]" in h.stdout


@pytest.mark.parametrize("fmt,base_rec", [
    ("external", {"schema": "vb.external-det/1", "presentation_index": 0, "detections": []}),
    ("ultralytics", {"frame_index": 0, "objects": []}),
    ("deepstream", {"frame_num": 0, "buf_pts": 0, "objects": []}),
    ("tensorrt", {"frame_idx": 0, "pts_ns": 0, "boxes_xyxy": [], "scores": [], "class_ids": []}),
])
@pytest.mark.parametrize("bad_field", [{"stream_id": "other"}, {"stream_epoch": 1}])
def test_m1_all_four_formats_reject_conflicting_stream_id_and_epoch(tmp_path: pathlib.Path, fmt: str, base_rec: dict[str, Any], bad_field: dict[str, Any]):
    manifest = _write_jsonl(tmp_path / "m.jsonl", [{"stream_id": "stream0", "stream_epoch": 0, "presentation_index": 0, "media_pts_ns": 0, "src_w": 100, "src_h": 100}])
    rec = dict(base_rec); rec.update(bad_field)
    in_p = _write_jsonl(tmp_path / f"{fmt}.jsonl", [rec])
    out_p = tmp_path / "out.jsonl"
    res = _run_imp("--format", fmt, "--in", str(in_p), "--out", str(out_p), "--frame-manifest", str(manifest))
    assert res.returncode == 2 and not out_p.exists()


def test_m2_m3_meta_class_map_bbox_format_wrapped_external_and_source_meta(tmp_path: pathlib.Path):
    # M2: meta.class_map, bbox_format=xywh, producer/source/preprocess preserved, CLI vs meta class_map conflict
    det_jsonl = _write_jsonl(tmp_path / "e.jsonl", [
        {"schema": "vb.external-det/1", "presentation_index": 0, "detections": [{"class_id": 0, "score": 1.0, "bbox": [10, 10, 30, 30]}]},
    ])
    meta_p = tmp_path / "meta.json"
    meta_p.write_text(json.dumps({
        "schema": "vb.external-meta/1", "class_map": {"0": 7}, "bbox_format": "xywh",
        "producer": "cust-pipe", "source": "cam0.mp4", "preprocess": {"mean": 0.5},
    }), encoding="utf-8")
    out_p = tmp_path / "out.jsonl"
    r = _run_imp("--format", "external", "--in", str(det_jsonl), "--meta", str(meta_p), "--out", str(out_p), "--src-w", "100", "--src-h", "100")
    assert r.returncode == 0, r.stderr
    recs = [json.loads(ln) for ln in out_p.read_text(encoding="utf-8").splitlines()]
    assert recs[0]["detections"][0]["class_id"] == 7
    assert recs[0]["detections"][0]["box"] == [0.1, 0.1, 0.4, 0.4]
    assert recs[-1]["source_meta"] == {"producer": "cust-pipe", "source": "cam0.mp4", "preprocess": {"mean": 0.5}}
    # CLI vs meta class_map conflict -> exit 2
    assert _run_imp("--format", "external", "--in", str(det_jsonl), "--meta", str(meta_p), "--class-map", '{"0":8}', "--out", str(tmp_path / "c.jsonl"), "--src-w", "100", "--src-h", "100").returncode == 2
    # Invalid bbox_format -> exit 2
    bad_bf = tmp_path / "bf.json"
    bad_bf.write_text(json.dumps({"bbox_format": "cxcywh"}), encoding="utf-8")
    assert _run_imp("--format", "external", "--in", str(det_jsonl), "--meta", str(bad_bf), "--out", str(tmp_path / "c2.jsonl"), "--src-w", "100", "--src-h", "100").returncode == 2

    # M3: wrapped JSON {"schema":"vb.external-det/1","meta":{...},"frames":[...]} == flat JSONL output
    wrapped = tmp_path / "wrapped.json"
    wrapped.write_text(json.dumps({
        "schema": "vb.external-det/1",
        "meta": {"src_w": 100, "src_h": 100, "coord_space": "source_px"},
        "frames": [{"presentation_index": 0, "detections": [{"class_id": 0, "score": 0.9, "bbox": [10, 10, 30, 30]}]}],
    }), encoding="utf-8")
    flat = _write_jsonl(tmp_path / "flat.jsonl", [
        {"schema": "vb.external-meta/1", "src_w": 100, "src_h": 100, "coord_space": "source_px"},
        {"schema": "vb.external-det/1", "presentation_index": 0, "detections": [{"class_id": 0, "score": 0.9, "bbox": [10, 10, 30, 30]}]},
    ])
    ow, of = tmp_path / "ow.jsonl", tmp_path / "of.jsonl"
    assert _run_imp("--format", "external", "--in", str(wrapped), "--out", str(ow)).returncode == 0
    assert _run_imp("--format", "external", "--in", str(flat), "--out", str(of)).returncode == 0
    assert ow.read_text(encoding="utf-8") == of.read_text(encoding="utf-8")


def test_m4_m5_m6_n1_n2_n3_bounds_atomic_write_and_strict_parsing(tmp_path: pathlib.Path):
    u_in = _write_jsonl(tmp_path / "u.jsonl", [{"frame_index": 0, "objects": []}])
    # M4: FPS bounds fast reject & valid 29.97
    for bad_fps in ("1e309", "1e-400", "1e100000000", "1e-100000000"):
        assert _run_imp("--format", "ultralytics", "--in", str(u_in), "--out", str(tmp_path / "f.jsonl"), "--src-w", "100", "--src-h", "100", "--synthesize-pts-from-fps", bad_fps).returncode == 2
    assert _run_imp("--format", "ultralytics", "--in", str(u_in), "--out", str(tmp_path / "fok.jsonl"), "--src-w", "100", "--src-h", "100", "--synthesize-pts-from-fps", "29.97").returncode == 0
    # M5: meta.scale=0 + --scale 1e-10 rejected; tiny mismatched scales 1e-10 vs 2e-10 rejected
    for sc_m, sc_c in ((0, "1e-10"), (1e-10, "2e-10")):
        mp = tmp_path / f"ms_{sc_c}.json"; mp.write_text(json.dumps({"coord_space": "model_canvas_px", "scale": sc_m, "pad_x": 0, "pad_y": 0}), encoding="utf-8")
        assert _run_imp("--format", "ultralytics", "--in", str(u_in), "--meta", str(mp), "--scale", sc_c, "--out", str(tmp_path / "s.jsonl"), "--src-w", "100", "--src-h", "100").returncode == 2
    # M6: self-overwrite rejected + RLIMIT_FSIZE preserves existing output & leaves zero .tmp files
    orig_u = u_in.read_text(encoding="utf-8")
    assert _run_imp("--format", "ultralytics", "--in", str(u_in), "--out", str(u_in), "--src-w", "100", "--src-h", "100").returncode == 2 and u_in.read_text(encoding="utf-8") == orig_u
    fsize_dir = tmp_path / "fsize"; fsize_dir.mkdir(); prev_out = fsize_dir / "out.jsonl"; prev_out.write_text("previous\n", encoding="utf-8")
    probe = (f"import resource, signal, sys; signal.signal(signal.SIGXFSZ, signal.SIG_IGN); resource.setrlimit(resource.RLIMIT_FSIZE, (64, 64)); "
             f"sys.path.insert(0, {str(ROOT / 'tools')!r}); import vb_import_external as m; "
             f"raise SystemExit(m.main(['--format','ultralytics','--in',{str(u_in)!r},'--out',{str(prev_out)!r},'--src-w','100','--src-h','100']))")
    assert subprocess.run([sys.executable, "-c", probe], text=True, capture_output=True).returncode == 2
    assert prev_out.read_text(encoding="utf-8") == "previous\n" and list(fsize_dir.iterdir()) == [prev_out]
    # N1: extreme numbers / invalid UTF-8 / huge model_hw -> exit 2 with no Traceback
    big_pts = tmp_path / "big_pts.jsonl"; big_pts.write_text('{"schema":"vb.external-det/1","presentation_index":0,"pts_s":1e99999999999999999999,"detections":[]}\n', encoding="utf-8")
    raw_ff = tmp_path / "raw_ff.bin"; raw_ff.write_bytes(b"\xff")
    big_hw = tmp_path / "big_hw.json"; big_hw.write_text('{"coord_space":"model_canvas_px","align":"center","model_hw":[' + str(10**350) + ',640]}', encoding="utf-8")
    for args in (("--format", "external", "--in", str(big_pts)), ("--format", "ultralytics", "--in", str(raw_ff)), ("--format", "ultralytics", "--in", str(u_in), "--meta", str(big_hw))):
        rn = _run_imp(*args, "--src-w", "100", "--src-h", "100", "--out", str(tmp_path / "n1.jsonl"))
        assert rn.returncode == 2 and "Traceback" not in rn.stderr
    # N2: 80-class inline --class-map works identically to file mode
    big_cmap_str = json.dumps({str(i): i for i in range(80)})
    big_cmap_file = tmp_path / "cmap80.json"; big_cmap_file.write_text(big_cmap_str, encoding="utf-8")
    o_in, o_fi = tmp_path / "o80_in.jsonl", tmp_path / "o80_fi.jsonl"
    assert _run_imp("--format", "ultralytics", "--in", str(u_in), "--class-map", big_cmap_str, "--out", str(o_in), "--src-w", "100", "--src-h", "100").returncode == 0
    assert _run_imp("--format", "ultralytics", "--in", str(u_in), "--class-map", str(big_cmap_file), "--out", str(o_fi), "--src-w", "100", "--src-h", "100").returncode == 0
    assert o_in.read_text(encoding="utf-8") == o_fi.read_text(encoding="utf-8")
    # N3: score=-1e-400 rejected, stream_epoch=true vs 1 rejected, duplicate JSON key rejected
    neg_sc = tmp_path / "neg_sc.jsonl"; neg_sc.write_text('{"schema":"vb.external-det/1","presentation_index":0,"detections":[{"class_id":0,"score":-1e-400,"bbox":[10,10,30,30]}]}\n', encoding="utf-8")
    bool_ep = tmp_path / "bool_ep.jsonl"; bool_ep.write_text('{"schema":"vb.external-meta/1","stream_epoch":true}\n{"schema":"vb.external-det/1","presentation_index":0,"detections":[]}\n', encoding="utf-8")
    m_ep1 = tmp_path / "ep1.json"; m_ep1.write_text('{"stream_epoch":1}', encoding="utf-8")
    dup_k = tmp_path / "dupk.jsonl"; dup_k.write_text('{"frame_index":3,"frame_index":0,"objects":[]}\n', encoding="utf-8")
    assert _run_imp("--format", "external", "--in", str(neg_sc), "--out", str(tmp_path / "n3a.jsonl"), "--src-w", "100", "--src-h", "100").returncode == 2
    assert _run_imp("--format", "external", "--in", str(bool_ep), "--meta", str(m_ep1), "--out", str(tmp_path / "n3b.jsonl"), "--src-w", "100", "--src-h", "100").returncode == 2
    assert _run_imp("--format", "ultralytics", "--in", str(dup_k), "--out", str(tmp_path / "n3c.jsonl"), "--src-w", "100", "--src-h", "100").returncode == 2


def test_r2_null_meta_geom_across_coord_spaces_and_decimal_nonneg_wh(tmp_path: pathlib.Path):
    base_e = _write_jsonl(tmp_path / "be.jsonl", [
        {"schema": "vb.external-det/1", "presentation_index": 0, "detections": [{"class_id": 0, "score": 1.0, "bbox": [10, 10, 30, 30]}]},
    ])
    # R2-M1: explicit null bbox_format (and producer/class_map) fails exit 2 in --meta, JSONL meta, and wrapped meta
    m_null = tmp_path / "m_null.json"; m_null.write_text('{"bbox_format":null}', encoding="utf-8")
    out_n = tmp_path / "out_null.jsonl"
    assert _run_imp("--format", "external", "--in", str(base_e), "--meta", str(m_null), "--out", str(out_n), "--src-w", "100", "--src-h", "100").returncode == 2
    assert not out_n.exists()
    j_null = tmp_path / "j_null.jsonl"
    j_null.write_text('{"schema":"vb.external-meta/1","bbox_format":null}\n' + base_e.read_text(encoding="utf-8"), encoding="utf-8")
    assert _run_imp("--format", "external", "--in", str(j_null), "--out", str(out_n), "--src-w", "100", "--src-h", "100").returncode == 2
    w_null = tmp_path / "w_null.json"
    w_null.write_text('{"schema":"vb.external-det/1","meta":{"bbox_format":null,"src_w":100,"src_h":100},"frames":[{"presentation_index":0,"detections":[]}]}', encoding="utf-8")
    assert _run_imp("--format", "external", "--in", str(w_null), "--out", str(out_n)).returncode == 2
    # Omitted bbox_format still defaults to xyxy
    assert _run_imp("--format", "external", "--in", str(base_e), "--out", str(tmp_path / "ok_def.jsonl"), "--src-w", "100", "--src-h", "100").returncode == 0

    # R2-M2: geometry validation & CLI-vs-meta conflict checks run regardless of coord_space
    for meta_obj, extra in (
        ({"scale": 0}, ["--scale", "1e-10"]),
        ({"coord_space": "source_px", "scale": 0.5}, ["--scale", "1"]),
        ({"coord_space": "source_norm", "model_hw": [640, 640]}, ["--model-hw", "384,640"]),
    ):
        mp = tmp_path / "gm.json"; mp.write_text(json.dumps(meta_obj), encoding="utf-8")
        go = tmp_path / "go.jsonl"
        assert _run_imp("--format", "external", "--in", str(base_e), "--meta", str(mp), "--out", str(go), "--src-w", "100", "--src-h", "100", *extra).returncode == 2
        assert not go.exists()
    # Plain source_norm without geometry passes
    assert _run_imp("--format", "external", "--in", str(_write_jsonl(tmp_path / "sn.jsonl", [{"schema": "vb.external-det/1", "presentation_index": 0, "detections": [{"class_id": 0, "score": 0.9, "bbox": [0.1, 0.1, 0.3, 0.3]}]}])),
                    "--coord-space", "source_norm", "--out", str(tmp_path / "sn_out.jsonl"), "--src-w", "100", "--src-h", "100").returncode == 0

    # R2-N1: -1e-400 width/height rejected in external xywh and deepstream rect_params; 0 allowed as degenerate
    m_xywh = tmp_path / "xywh.json"; m_xywh.write_text('{"bbox_format":"xywh"}', encoding="utf-8")
    e_neg = tmp_path / "e_neg.jsonl"; e_neg.write_text('{"schema":"vb.external-det/1","presentation_index":0,"detections":[{"class_id":0,"score":1,"bbox":[10,10,-1e-400,30]}]}\n', encoding="utf-8")
    ds_neg = tmp_path / "ds_neg.jsonl"; ds_neg.write_text('{"frame_num":0,"buf_pts":0,"objects":[{"class_id":0,"confidence":1,"rect_params":{"left":10,"top":10,"width":30,"height":-1e-400}}]}\n', encoding="utf-8")
    assert _run_imp("--format", "external", "--in", str(e_neg), "--meta", str(m_xywh), "--out", str(tmp_path / "x1.jsonl"), "--src-w", "100", "--src-h", "100").returncode == 2
    assert _run_imp("--format", "deepstream", "--in", str(ds_neg), "--out", str(tmp_path / "x2.jsonl"), "--src-w", "100", "--src-h", "100").returncode == 2
    e_zero = tmp_path / "e_zero.jsonl"; e_zero.write_text('{"schema":"vb.external-det/1","presentation_index":0,"detections":[{"class_id":0,"score":1,"bbox":[10,10,0,30]}]}\n', encoding="utf-8")
    oz = tmp_path / "oz.jsonl"
    assert _run_imp("--format", "external", "--in", str(e_zero), "--meta", str(m_xywh), "--out", str(oz), "--src-w", "100", "--src-h", "100").returncode == 0
    assert json.loads(oz.read_text(encoding="utf-8").splitlines()[-1])["degenerate_boxes_dropped"] == 1


@pytest.mark.parametrize("cs,box", [
    ("source_px", [10, 10, 30, 30]), ("source_norm", [0.1, 0.1, 0.3, 0.3]), ("model_canvas_px", [64, 64, 192, 192]),
])
@pytest.mark.parametrize("bad_args,ok_args", [
    (["--scale", "1"], ["--scale", "6.4"]),
    (["--pad-x", "5"], ["--pad-x", "0"]),
    (["--pad-y", "5"], ["--pad-y", "0"]),
    (["--scale", "6.4", "--pad-x", "5"], ["--scale", "6.4", "--pad-x", "0"]),
])
def test_r3_r4_partial_explicit_geom_across_all_coord_spaces(
    tmp_path: pathlib.Path, cs: str, box: list[float], bad_args: list[str], ok_args: list[str],
):
    in_p = _write_jsonl(tmp_path / "in.jsonl", [{"schema": "vb.external-det/1", "presentation_index": 0, "detections": [{"class_id": 0, "score": 1.0, "bbox": box}]}])
    mp = tmp_path / "m.json"; mp.write_text(json.dumps({"coord_space": cs, "model_hw": [640, 640], "align": "center"}), encoding="utf-8")
    out_p = tmp_path / "o.jsonl"; out_p.write_text("old\n", encoding="utf-8")
    assert _run_imp("--format", "external", "--in", str(in_p), "--meta", str(mp), "--out", str(out_p), "--src-w", "100", "--src-h", "100", *bad_args).returncode == 2
    assert out_p.read_text(encoding="utf-8") == "old\n"
    ok_p = tmp_path / "ok.jsonl"
    assert _run_imp("--format", "external", "--in", str(in_p), "--meta", str(mp), "--out", str(ok_p), "--src-w", "100", "--src-h", "100", *ok_args).returncode == 0
    assert json.loads(ok_p.read_text(encoding="utf-8").splitlines()[0])["detections"][0]["box"] == [0.1, 0.1, 0.3, 0.3]
    if cs == "model_canvas_px":
        assert _run_imp("--format", "external", "--in", str(in_p), "--coord-space", cs, "--out", str(out_p), "--src-w", "100", "--src-h", "100", *ok_args).returncode == 2
        assert out_p.read_text(encoding="utf-8") == "old\n"


@pytest.mark.parametrize("fmt,tpl", [
    ("external", '{"schema":"vb.external-det/1","presentation_index":0,"detections":[{"class_id":0,"score":1,"bbox":[X1,Y1,X2,Y2]}]}'),
    ("ultralytics", '{"frame_index":0,"objects":[{"class":0,"confidence":1,"box":{"x1":X1,"y1":Y1,"x2":X2,"y2":Y2}}]}'),
    ("tensorrt", '{"frame_idx":0,"pts_ns":0,"boxes_xyxy":[[X1,Y1,X2,Y2]],"scores":[1],"class_ids":[0]}'),
])
def test_r3_xyxy_raw_decimal_inversion_and_equal_degenerate(tmp_path: pathlib.Path, fmt: str, tpl: str):
    def _mk(name: str, vals: tuple[str, str, str, str]) -> pathlib.Path:
        s = tpl.replace("X1", vals[0]).replace("Y1", vals[1]).replace("X2", vals[2]).replace("Y2", vals[3])
        p = tmp_path / name; p.write_text(s + "\n", encoding="utf-8"); return p
    for nm, vals in (("inv_x.jsonl", ("0", "10", "-1e-400", "30")), ("inv_y.jsonl", ("10", "0", "30", "-1e-400"))):
        assert _run_imp("--format", fmt, "--in", str(_mk(nm, vals)), "--out", str(tmp_path / "bad.jsonl"), "--src-w", "100", "--src-h", "100").returncode == 2
    oz = tmp_path / "deg.jsonl"
    assert _run_imp("--format", fmt, "--in", str(_mk("eq.jsonl", ("0", "10", "0", "30"))), "--out", str(oz), "--src-w", "100", "--src-h", "100").returncode == 0
    assert json.loads(oz.read_text(encoding="utf-8").splitlines()[-1])["degenerate_boxes_dropped"] == 1


def test_native_offline_export_jsonl_with_eof_as_manifest(tmp_path: pathlib.Path):
    ds_in = _write_jsonl(tmp_path / "ds.jsonl", [
        {"frame_num": 0, "buf_pts": 80_000_000, "objects": [{"class_id": 0, "confidence": 0.9, "rect_params": {"left": 100, "top": 50, "width": 200, "height": 200}}]},
        {"frame_num": 1, "buf_pts": 120_000_000, "objects": []},
    ])
    fr0 = {"schema": "vb.offline-frame/1", "stream_id": "cam1", "stream_epoch": 0, "presentation_index": 0, "media_pts_ns": 80_000_000, "src_w": 1000, "src_h": 500, "detections": []}
    fr1 = {"schema": "vb.offline-frame/1", "stream_id": "cam1", "stream_epoch": 0, "presentation_index": 1, "media_pts_ns": 120_000_000, "src_w": 1000, "src_h": 500, "detections": []}
    eof_base = {"schema": "vb.offline-eof/1", "stream_id": "cam1", "stream_epoch": 0, "eof_reason": "eof", "frame_completeness": "decoded_complete", "total_frames": 2, "preprocess": {"pts_source": "media_pts"}}
    for comp in ("decoded_complete", "manifest_verified"):
        m_ok = _write_jsonl(tmp_path / f"ok_{comp}.jsonl", [fr0, fr1, {**eof_base, "frame_completeness": comp}])
        out_ok = tmp_path / f"out_{comp}.jsonl"
        assert _run_imp("--format", "deepstream", "--in", str(ds_in), "--frame-manifest", str(m_ok), "--stream-id", "cam1", "--out", str(out_ok)).returncode == 0
        recs = [json.loads(ln) for ln in out_ok.read_text(encoding="utf-8").splitlines()]
        assert recs[-1]["frame_completeness"] == "manifest_verified" and recs[0]["detections"][0]["box"] == [0.1, 0.1, 0.3, 0.5]
    bad_manifests = [
        [fr0, fr1, eof_base, fr1],  # trailing record after EOF
        [fr0, fr1, eof_base, eof_base],  # duplicate EOF
        [fr0, fr1, {**eof_base, "eof_reason": "cancelled"}],
        [fr0, fr1, {**eof_base, "frame_completeness": "partial"}],
        [fr0, fr1, {**eof_base, "total_frames": 3}],
        [fr0, fr1, {**eof_base, "stream_id": "wrong"}],
        [fr0, fr1, {**eof_base, "stream_epoch": 1}],
        [fr0, fr1, {**eof_base, "preprocess": {"pts_source": "synthetic_generated"}}],
        [{**fr0, "preprocess": {"pts_source": "synthetic_generated"}}, fr1, eof_base],
        [{**fr0, "schema": "vb.other/1"}, fr1, eof_base],
    ]
    for i, rows in enumerate(bad_manifests):
        mp, op = _write_jsonl(tmp_path / f"bad_{i}.jsonl", rows), tmp_path / f"bad_out_{i}.jsonl"
        assert _run_imp("--format", "deepstream", "--in", str(ds_in), "--frame-manifest", str(mp), "--stream-id", "cam1", "--out", str(op)).returncode == 2 and not op.exists()
