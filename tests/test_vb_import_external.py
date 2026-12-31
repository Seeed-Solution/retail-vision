"""Unit tests for tools/vb_import_external.py (M0-PR1a)."""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys
from typing import Any

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
IMP_SCRIPT = str(ROOT / "tools" / "vb_import_external.py")


def _write_jsonl(path: pathlib.Path, rows: list[dict[str, Any]]) -> pathlib.Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _run_imp(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, IMP_SCRIPT, *args], text=True, capture_output=True)


def test_four_frozen_formats_with_manifest_and_class_map(tmp_path: pathlib.Path):
    manifest = _write_jsonl(tmp_path / "m.jsonl", [
        {"stream_id": "camA", "stream_epoch": 1, "presentation_index": 0, "media_pts_ns": 1_000_000_000, "src_w": 1000, "src_h": 500},
        {"stream_id": "camA", "stream_epoch": 1, "presentation_index": 1, "media_pts_ns": 1_040_000_000, "src_w": 1000, "src_h": 500},
    ])

    ext_in = _write_jsonl(tmp_path / "ext.jsonl", [
        {"schema": "vb.external-meta/1", "stream_id": "camA", "stream_epoch": 1, "coord_space": "source_px"},
        {"schema": "vb.external-det/1", "presentation_index": 0, "pts_s": 1.0, "detections": [
            {"class_name": "person", "score": 0.9, "bbox": [100, 50, 300, 250]},
            {"class_name": "other", "score": 0.4, "bbox": [10, 10, 20, 20]},
        ]},
        {"schema": "vb.external-det/1", "presentation_index": 1, "pts_ms": 1040.0, "detections": []},
    ])
    ult_in = _write_jsonl(tmp_path / "ult.jsonl", [
        {"frame_index": 0, "objects": [{"class": 0, "name": "person", "confidence": 0.9,
                                        "box": {"x1": 100, "y1": 50, "x2": 300, "y2": 250},
                                        "keypoints": {"x": [200], "y": [150], "visible": [0.95]}}]},
        {"frame_index": 1, "objects": []},
    ])
    ds_in = _write_jsonl(tmp_path / "ds.jsonl", [
        {"frame_num": 0, "buf_pts": 1_000_000_000, "objects": [
            {"class_id": 0, "confidence": 0.9, "rect_params": {"left": 100, "top": 50, "width": 200, "height": 200}}]},
        {"frame_num": 1, "buf_pts": 1_040_000_000, "objects": []},
    ])
    trt_in = _write_jsonl(tmp_path / "trt.jsonl", [
        {"frame_idx": 0, "pts_ns": 1_000_000_000, "boxes_xyxy": [[100, 50, 300, 250]],
         "scores": [0.9], "class_ids": [0], "keypoints": [[[200, 150, 0.95]]]},
        {"frame_idx": 1, "pts_ns": 1_040_000_000, "boxes_xyxy": [], "scores": [], "class_ids": []},
    ])

    cases = [
        ("external", ext_in, ["--class-map", json.dumps({"person": 0}), "--drop-unmapped-classes"]),
        ("ultralytics", ult_in, ["--stream-id", "camA", "--stream-epoch", "1"]),
        ("deepstream", ds_in, ["--stream-id", "camA", "--stream-epoch", "1"]),
        ("tensorrt", trt_in, ["--stream-id", "camA", "--stream-epoch", "1"]),
    ]
    for fmt, src, extra in cases:
        out_p = tmp_path / f"{fmt}_out.jsonl"
        res = _run_imp("--format", fmt, "--in", str(src), "--out", str(out_p), "--frame-manifest", str(manifest), *extra)
        assert res.returncode == 0, f"{fmt}: {res.stderr}"
        recs = [json.loads(ln) for ln in out_p.read_text(encoding="utf-8").splitlines()]
        assert recs[-1]["schema"] == "vb.offline-eof/1"
        assert recs[-1]["frame_completeness"] == "manifest_verified"
        assert recs[-1]["preprocess"]["pts_source"] == "media_pts"
        assert recs[0]["media_pts_ns"] == 1_000_000_000
        assert recs[0]["detections"][0]["box"] == [0.1, 0.1, 0.3, 0.5]

    # Cross-format mismatch immediately returns 2
    assert _run_imp("--format", "ultralytics", "--in", str(ds_in), "--out", str(tmp_path / "x.jsonl"),
                    "--src-w", "1000", "--src-h", "500").returncode == 2


def test_ultralytics_in_dir_numeric_sort_and_all_empty_manifest(tmp_path: pathlib.Path):
    in_dir = tmp_path / "ult_dir"
    in_dir.mkdir()
    (in_dir / "10.json").write_text("[]", encoding="utf-8")
    (in_dir / "0.json").write_text(json.dumps([
        {"class": 0, "confidence": 0.8, "box": {"x1": 0, "y1": 0, "x2": 100, "y2": 100}}
    ]), encoding="utf-8")
    (in_dir / "2.json").write_text("[]", encoding="utf-8")

    out_sparse = tmp_path / "sparse.jsonl"
    res = _run_imp("--format", "ultralytics", "--in-dir", str(in_dir), "--out", str(out_sparse),
                   "--src-w", "1000", "--src-h", "1000", "--synthesize-pts-from-fps", "25")
    assert res.returncode == 0, res.stderr
    recs = [json.loads(ln) for ln in out_sparse.read_text(encoding="utf-8").splitlines()]
    assert [r["presentation_index"] for r in recs[:-1]] == [0, 2, 10]
    assert [r["media_pts_ns"] for r in recs[:-1]] == [0, 80_000_000, 400_000_000]
    assert recs[-1]["frame_completeness"] == "unverified_sparse"
    assert recs[-1]["preprocess"]["pts_source"] == "synthesized_cfr"

    # All-empty JSON array with manifest requires --omit-empty-frames
    manifest = _write_jsonl(tmp_path / "m.jsonl", [
        {"presentation_index": 0, "media_pts_ns": 0, "src_w": 640, "src_h": 480},
        {"presentation_index": 1, "media_pts_ns": 40_000_000, "src_w": 640, "src_h": 480},
    ])
    empty_in = tmp_path / "empty.json"
    empty_in.write_text("[]", encoding="utf-8")
    out_empty = tmp_path / "empty_out.jsonl"
    assert _run_imp("--format", "ultralytics", "--in", str(empty_in), "--out", str(out_empty),
                    "--frame-manifest", str(manifest)).returncode == 2
    assert not out_empty.exists()
    assert _run_imp("--format", "ultralytics", "--in", str(empty_in), "--out", str(out_empty),
                    "--frame-manifest", str(manifest), "--omit-empty-frames").returncode == 0
    er = [json.loads(ln) for ln in out_empty.read_text(encoding="utf-8").splitlines()]
    assert er[-1]["frame_completeness"] == "manifest_verified"
    assert er[-1]["empty_frames_filled"] == 2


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
    assert _run_imp("--format", "tensorrt", "--in", str(trt_in), "--out", str(tmp_path / "m1.jsonl"),
                    "--src-w", "1280", "--src-h", "720", "--coord-space", "model_canvas_px", "--model-hw", "384,640").returncode == 2
    assert _run_imp("--format", "tensorrt", "--in", str(trt_in), "--out", str(tmp_path / "m2.jsonl"),
                    "--src-w", "1280", "--src-h", "720", "--coord-space", "model_canvas_px",
                    "--model-hw", "384,640", "--align", "center", "--scale", "0.5", "--pad-x", "0", "--pad-y", "99").returncode == 2
    assert _run_imp("--format", "tensorrt", "--in", str(trt_in), "--out", str(tmp_path / "m3.jsonl"),
                    "--src-w", "1280", "--src-h", "720", "--coord-space", "model_canvas_px",
                    "--scale", "0", "--pad-x", "0", "--pad-y", "0").returncode == 2
    bad_meta = tmp_path / "bad_meta.json"
    bad_meta.write_text(json.dumps({"model_hw": [384, 640], "model_h": 640, "model_w": 384, "coord_space": "model_canvas_px", "align": "center"}), encoding="utf-8")
    assert _run_imp("--format", "tensorrt", "--in", str(trt_in), "--out", str(tmp_path / "m4.jsonl"),
                    "--meta", str(bad_meta), "--src-w", "1280", "--src-h", "720").returncode == 2

    # --help explicitly documents [H, W]
    h = _run_imp("--help")
    assert h.returncode == 0 and "[H, W]" in h.stdout
