#!/usr/bin/env python3
"""Import external detector outputs into vb.offline-frame/1 + vb.offline-eof/1 JSONL.

Supported frozen formats: external (vb.external-det/1 JSONL or wrapped JSON with
meta+frames), ultralytics (wrapped JSON/JSONL or --in-dir <idx>.json), deepstream,
and tensorrt.

Coordinate conventions:
  * Output boxes are canonical `source_norm_xyxy` clipped to [0, 1] and rounded
    to 6 decimals; degenerate boxes (`x2 <= x1` or `y2 <= y1`) are dropped and
    counted in `degenerate_boxes_dropped` without shifting keypoints.
  * For `--coord-space model_canvas_px`, `--model-hw` and metadata `model_hw`
    ALWAYS use literal `[H, W]` order (height first, width second), NEVER `[W, H]`.

Exit codes: 0 on success, 2 on any schema/manifest/geometry/PTS/CLI/IO error.
Pure Python standard library only.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import decimal
from decimal import Decimal
from fractions import Fraction
import json
import math
import os
import pathlib
import re
import sys
import tempfile
from typing import Any

MAX_INT64 = (1 << 63) - 1
GST_CLOCK_TIME_NONE = (1 << 64) - 1
MAX_DIM = 10_000_000
VALID_FORMATS = ("external", "ultralytics", "deepstream", "tensorrt")
VALID_COORD_SPACES = ("source_px", "source_norm", "model_canvas_px")
VALID_ALIGNS = ("center", "top_left")
VALID_BBOX_FORMATS = ("xyxy", "xywh")
KNOWN_META_KEYS = (
    "bbox_format", "coord_space", "stream_id", "stream_epoch",
    "producer", "source", "preprocess", "class_map",
    "align", "scale", "pad_x", "pad_y", "model_hw", "model_w", "model_h",
    "src_w", "src_h", "total_frames", "end_frame",
)
_INT_STEM_RE = re.compile(r"^[0-9]+$")
_HW_SEP_RE = re.compile(r"^\s*([0-9]+)\s*[,xX]\s*([0-9]+)\s*$")


class ImportValidationError(ValueError):
    """Raised on any schema, numeric, geometry, manifest, or CLI contract error."""


@dataclass(frozen=True)
class InvGeom:
    src_w: int
    src_h: int
    model_w: int | None
    model_h: int | None
    scale: float
    pad_x: float
    pad_y: float
    align: str | None

    def xy(self, px: float, py: float) -> tuple[float, float]:
        return ((px - self.pad_x) / self.scale) / float(self.src_w), ((py - self.pad_y) / self.scale) / float(self.src_h)


@dataclass
class RawDetection:
    class_id: int | None
    class_name: str | None
    score: float
    bbox: tuple[float, float, float, float]
    keypoints: list[tuple[float, float, float]] | None = None


@dataclass
class RawFrame:
    presentation_index: int
    media_pts_ns: int | None
    detections: list[RawDetection]
    src_w: int | None = None
    src_h: int | None = None
    stream_id: str | None = None
    stream_epoch: int | None = None


@dataclass(frozen=True)
class ManifestEntry:
    presentation_index: int
    media_pts_ns: int
    src_w: int
    src_h: int


def _reject_const(token: str) -> Any:
    raise ImportValidationError(f"non-finite JSON constant not allowed: {token!r}")


def _no_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ImportValidationError(f"duplicate JSON object key: {k!r}")
        out[k] = v
    return out


def _read_text(path: pathlib.Path, desc: str) -> str:
    if not path.is_file():
        raise ImportValidationError(f"missing {desc}: {path}")
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ImportValidationError(f"cannot read {desc} {path}: {exc}") from exc


def _loads_decimal(text: str, desc: str) -> Any:
    try:
        return json.loads(
            text, parse_float=Decimal, parse_constant=_reject_const, object_pairs_hook=_no_dup_pairs,
        )
    except ImportValidationError:
        raise
    except (json.JSONDecodeError, decimal.InvalidOperation, ValueError, OverflowError) as exc:
        raise ImportValidationError(f"{desc}: invalid JSON/number: {exc}") from exc


def _load_json_or_lines(path: pathlib.Path, fmt: str) -> tuple[str, Any]:
    text = _read_text(path, "input file")
    if not text.strip():
        raise ImportValidationError(f"empty input file: {path}")
    try:
        return "json", json.loads(
            text, parse_float=Decimal, parse_constant=_reject_const, object_pairs_hook=_no_dup_pairs,
        )
    except ImportValidationError:
        raise
    except (decimal.InvalidOperation, OverflowError) as exc:
        raise ImportValidationError(f"{path}: invalid number: {exc}") from exc
    except (json.JSONDecodeError, ValueError):
        pass
    recs = [_loads_decimal(ln.strip(), f"{path}:{i}") for i, ln in enumerate(text.splitlines(), 1) if ln.strip()]
    return "jsonl", recs


def _load_records(path: pathlib.Path, fmt: str) -> list[dict[str, Any]]:
    mode, loaded = _load_json_or_lines(path, fmt)
    items = loaded if (mode == "jsonl" or isinstance(loaded, list)) else ([loaded] if isinstance(loaded, dict) else None)
    if items is None:
        raise ImportValidationError(f"{fmt}: invalid top-level JSON")
    for i, item in enumerate(items):
        if not isinstance(item, dict):
            raise ImportValidationError(f"{fmt}: record {i} must be a JSON object")
    return items


def _parse_int(val: Any, name: str, *, min_val: int | None = None, max_val: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ImportValidationError(f"{name} must be an integer, got {val!r}")
    if (min_val is not None and val < min_val) or (max_val is not None and val > max_val):
        raise ImportValidationError(f"{name} out of range [{min_val}, {max_val}], got {val}")
    return val


def _parse_finite_decimal(val: Any, name: str) -> Decimal:
    if isinstance(val, bool):
        raise ImportValidationError(f"{name} must be a number, not bool")
    if isinstance(val, Decimal):
        if val.is_finite():
            return val
        raise ImportValidationError(f"{name} must be finite, got {val!r}")
    if isinstance(val, int):
        return Decimal(val)
    if isinstance(val, float) and math.isfinite(val):
        return Decimal(str(val))
    raise ImportValidationError(f"{name} must be a finite number, got {val!r}")


def _dec_to_float(dec: Decimal, name: str, *, positive: bool = False) -> float:
    try:
        fval = float(dec)
    except OverflowError as exc:
        raise ImportValidationError(f"{name} overflows float64: {dec!r}") from exc
    if not math.isfinite(fval) or (positive and fval <= 0.0):
        raise ImportValidationError(f"{name} invalid float64: {dec!r}")
    return fval


def _parse_float(val: Any, name: str, *, score: bool = False, positive: bool = False, non_negative: bool = False) -> float:
    dec = _parse_finite_decimal(val, name)
    if score and (dec < 0 or dec > 1):
        raise ImportValidationError(f"{name} must be in [0, 1], got {dec}")
    if positive and dec <= 0:
        raise ImportValidationError(f"{name} must be > 0, got {dec}")
    if non_negative and dec < 0:
        raise ImportValidationError(f"{name} must be >= 0, got {dec}")
    return _dec_to_float(dec, name, positive=positive)


def _decimal_to_rounded_int(dec: Decimal, shift: int, name: str) -> int:
    """Exact Decimal * 10**shift rounded half-to-even with zero precision truncation."""
    if not dec.is_finite() or dec < 0:
        raise ImportValidationError(f"{name} must be finite and >= 0, got {dec!r}")
    tup = dec.as_tuple()
    assert isinstance(tup.exponent, int)
    digits = "".join(str(d) for d in tup.digits).lstrip("0")
    if not digits:
        return 0
    total_exp = tup.exponent + shift
    int_digits = len(digits) + total_exp
    if int_digits > 19:
        raise ImportValidationError(f"{name} converted to ns exceeds int64 max ({MAX_INT64})")
    if int_digits < 0:
        return 0
    if int_digits == 0:
        if digits[0] != "5":
            return 1 if digits[0] > "5" else 0
        return 1 if any(ch != "0" for ch in digits[1:]) else 0
    if total_exp >= 0:
        return int(digits) * (10 ** total_exp)
    whole, frac = int(digits[:int_digits]), digits[int_digits:]
    if frac[0] != "5":
        return whole + (1 if frac[0] > "5" else 0)
    return whole + 1 if any(ch != "0" for ch in frac[1:]) else whole + (whole & 1)


def _parse_pts_ns(val: Any, unit: str, name: str) -> int:
    if isinstance(val, bool):
        raise ImportValidationError(f"{name} must not be bool")
    if unit == "ns":
        if not isinstance(val, int):
            raise ImportValidationError(f"{name} must be an integer in ns, got {val!r}")
        if val == GST_CLOCK_TIME_NONE or val < 0 or val > MAX_INT64:
            raise ImportValidationError(f"{name} invalid ns value: {val}")
        return val
    ns = _decimal_to_rounded_int(_parse_finite_decimal(val, name), 6 if unit == "ms" else 9, name)
    if ns == GST_CLOCK_TIME_NONE or ns < 0 or ns > MAX_INT64:
        raise ImportValidationError(f"{name} converted to ns out of [0, {MAX_INT64}]: {ns}")
    return ns


def _extract_pts(obj: dict[str, Any], ctx: str) -> int | None:
    found = [
        (k, _parse_pts_ns(obj[k], unit, f"{ctx}.{k}"))
        for k, unit in (("media_pts_ns", "ns"), ("pts_ms", "ms"), ("pts_s", "s"))
        if obj.get(k) is not None
    ]
    if not found:
        return None
    for k, v in found[1:]:
        if v != found[0][1]:
            raise ImportValidationError(f"{ctx}: conflicting PTS {found[0][0]}={found[0][1]} vs {k}={v}")
    return found[0][1]


def _strict_eq(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(_strict_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_strict_eq(a[k], b[k]) for k in a)
    return bool(a == b)


def _merge_opt(name: str, cli_val: Any, meta_val: Any, *, is_float: bool = False, rel_only: bool = False) -> Any:
    if cli_val is None:
        return meta_val
    if meta_val is None:
        return cli_val
    if is_float:
        same = math.isclose(cli_val, meta_val, rel_tol=1e-9, abs_tol=0.0 if rel_only else 1e-9)
    else:
        same = _strict_eq(cli_val, meta_val)
    if not same:
        raise ImportValidationError(f"CLI --{name} ({cli_val!r}) disagrees with meta.{name} ({meta_val!r})")
    return cli_val


def _extract_hw_pair(hw_val: Any, h_val: Any, w_val: Any, prefix: str) -> tuple[int | None, int | None]:
    hw_h = hw_w = None
    if hw_val is not None:
        if not isinstance(hw_val, (list, tuple)) or len(hw_val) != 2:
            raise ImportValidationError(f"{prefix}model_hw must be a 2-element [H, W] pair")
        hw_h = _parse_int(hw_val[0], f"{prefix}model_hw[0] (H)", min_val=1, max_val=MAX_DIM)
        hw_w = _parse_int(hw_val[1], f"{prefix}model_hw[1] (W)", min_val=1, max_val=MAX_DIM)
    eh = _parse_int(h_val, f"{prefix}model_h", min_val=1, max_val=MAX_DIM) if h_val is not None else None
    ew = _parse_int(w_val, f"{prefix}model_w", min_val=1, max_val=MAX_DIM) if w_val is not None else None
    if (eh is None) != (ew is None) and hw_h is None:
        raise ImportValidationError(f"{prefix}model_h and {prefix}model_w must be provided together")
    if (hw_h is not None and eh is not None and hw_h != eh) or (hw_w is not None and ew is not None and hw_w != ew):
        raise ImportValidationError(f"{prefix}model_hw disagrees with {prefix}model_h/model_w")
    return (hw_h if hw_h is not None else eh), (hw_w if hw_w is not None else ew)


def _letterbox_params(src_w: int, src_h: int, model_w: int, model_h: int, align: str) -> tuple[float, float, float]:
    scale = min(float(model_w) / float(src_w), float(model_h) / float(src_h))
    sw, sh = round(src_w * scale), round(src_h * scale)
    return (scale, float((model_w - sw) // 2), float((model_h - sh) // 2)) if align == "center" else (scale, 0.0, 0.0)


def _resolve_geom(
    coord_space: str, src_w: int, src_h: int, meta: dict[str, Any],
    cli_hw: tuple[int, int] | None, cli_w: int | None, cli_h: int | None,
    cli_align: str | None, cli_scale: float | None, cli_pad_x: float | None, cli_pad_y: float | None,
) -> InvGeom | None:
    mh, mw = _extract_hw_pair(meta.get("model_hw"), meta.get("model_h"), meta.get("model_w"), "meta.")
    ch, cw = _extract_hw_pair(cli_hw, cli_h, cli_w, "CLI ")
    model_h, model_w = _merge_opt("model-h", ch, mh), _merge_opt("model-w", cw, mw)

    m_align = meta.get("align")
    if m_align is not None and (not isinstance(m_align, str) or m_align not in VALID_ALIGNS):
        raise ImportValidationError(f"meta.align must be one of {VALID_ALIGNS}, got {m_align!r}")
    align = _merge_opt("align", cli_align, m_align)

    m_scale = _parse_float(meta["scale"], "meta.scale", positive=True) if meta.get("scale") is not None else None
    c_scale = _parse_float(cli_scale, "--scale", positive=True) if cli_scale is not None else None
    scale = _merge_opt("scale", c_scale, m_scale, is_float=True, rel_only=True)

    m_px = _parse_float(meta["pad_x"], "meta.pad_x") if meta.get("pad_x") is not None else None
    c_px = _parse_float(cli_pad_x, "--pad-x") if cli_pad_x is not None else None
    pad_x = _merge_opt("pad-x", c_px, m_px, is_float=True)

    m_py = _parse_float(meta["pad_y"], "meta.pad_y") if meta.get("pad_y") is not None else None
    c_py = _parse_float(cli_pad_y, "--pad-y") if cli_pad_y is not None else None
    pad_y = _merge_opt("pad-y", c_py, m_py, is_float=True)

    if model_h is not None and model_w is not None and align is not None:
        cs, cpx, cpy = _letterbox_params(src_w, src_h, model_w, model_h, align)
        if ((scale is not None and not math.isclose(scale, cs, rel_tol=1e-9, abs_tol=0.0))
                or (pad_x is not None and not math.isclose(pad_x, cpx, rel_tol=1e-9, abs_tol=1e-9))
                or (pad_y is not None and not math.isclose(pad_y, cpy, rel_tol=1e-9, abs_tol=1e-9))):
            raise ImportValidationError("contradictory dual geometry: explicit scale/pad disagrees with model_hw + align")
        scale = cs if scale is None else scale
        pad_x = cpx if pad_x is None else pad_x
        pad_y = cpy if pad_y is None else pad_y
    if coord_space != "model_canvas_px":
        return None
    if scale is None or pad_x is None or pad_y is None:
        raise ImportValidationError("coord_space=model_canvas_px requires (model_hw [H, W] + align) or explicit (scale, pad_x, pad_y)")
    return InvGeom(src_w, src_h, model_w, model_h, scale, pad_x, pad_y, align)


def _parse_kpts(raw: Any, ctx: str, *, allow_ult_dict: bool = False) -> list[tuple[float, float, float]] | None:
    if raw is None:
        return None
    if allow_ult_dict and isinstance(raw, dict):
        xs, ys = raw.get("x"), raw.get("y")
        if not isinstance(xs, list) or not isinstance(ys, list) or len(xs) != len(ys):
            raise ImportValidationError(f"{ctx}.keypoints dict requires equal-length 'x' and 'y'")
        vis = raw.get("visible", raw.get("conf"))
        if vis is not None and (not isinstance(vis, list) or len(vis) != len(xs)):
            raise ImportValidationError(f"{ctx}.keypoints visible/conf length mismatch")
        return [
            (_parse_float(xs[i], f"{ctx}.kpt.x[{i}]"), _parse_float(ys[i], f"{ctx}.kpt.y[{i}]"),
             _parse_float(vis[i], f"{ctx}.kpt.v[{i}]") if vis is not None else 1.0)
            for i in range(len(xs))
        ]
    if not isinstance(raw, list) or any(not isinstance(pt, list) or len(pt) != 3 for pt in raw):
        raise ImportValidationError(f"{ctx}.keypoints must be [[x, y, conf], ...]")
    return [(_parse_float(pt[0], f"{ctx}.kpt[{k}][0]"), _parse_float(pt[1], f"{ctx}.kpt[{k}][1]"), _parse_float(pt[2], f"{ctx}.kpt[{k}][2]")) for k, pt in enumerate(raw)]


def _parse_xyxy_vals(vals: tuple[Any, ...], labels: tuple[str, ...], ctx: str) -> tuple[float, float, float, float]:
    decs = [_parse_finite_decimal(v, lbl) for v, lbl in zip(vals, labels)]
    if decs[2] < decs[0] or decs[3] < decs[1]:
        raise ImportValidationError(f"{ctx} has inverted coordinates: [{decs[0]}, {decs[1]}, {decs[2]}, {decs[3]}]")
    f = [_dec_to_float(d, lbl) for d, lbl in zip(decs, labels)]
    return f[0], f[1], f[2], f[3]


def _parse_box(raw: Any, ctx: str, bbox_format: str = "xyxy") -> tuple[float, float, float, float]:
    if not isinstance(raw, list) or len(raw) != 4:
        raise ImportValidationError(f"{ctx} must be a 4-element list")
    if bbox_format == "xywh":
        v0, v1 = _parse_float(raw[0], f"{ctx}[0]"), _parse_float(raw[1], f"{ctx}[1]")
        v2 = _parse_float(raw[2], f"{ctx}[2]", non_negative=True)
        v3 = _parse_float(raw[3], f"{ctx}[3]", non_negative=True)
        return v0, v1, v0 + v2, v1 + v3
    return _parse_xyxy_vals(tuple(raw), tuple(f"{ctx}[{i}]" for i in range(4)), ctx)


def _parse_class_fields(obj: dict[str, Any], id_key: str, name_keys: tuple[str, ...], ctx: str) -> tuple[int | None, str | None]:
    cid = _parse_int(obj[id_key], f"{ctx}.{id_key}", min_val=0) if obj.get(id_key) is not None else None
    cname = next((obj[k] for k in name_keys if obj.get(k) is not None), None)
    if cname is not None and (not isinstance(cname, str) or not cname):
        raise ImportValidationError(f"{ctx}: class name must be a non-empty string")
    if cid is None and cname is None:
        raise ImportValidationError(f"{ctx}: must provide {id_key} or {name_keys[0]}")
    return cid, cname


def _extract_dims(obj: dict[str, Any], ctx: str) -> tuple[int | None, int | None]:
    has_w, has_h = obj.get("src_w") is not None, obj.get("src_h") is not None
    if has_w != has_h:
        raise ImportValidationError(f"{ctx}: src_w and src_h must appear together")
    return (
        _parse_int(obj["src_w"], f"{ctx}.src_w", min_val=1, max_val=MAX_DIM),
        _parse_int(obj["src_h"], f"{ctx}.src_h", min_val=1, max_val=MAX_DIM),
    ) if has_w else (None, None)


def _extract_stream_id_epoch(obj: dict[str, Any], ctx: str) -> tuple[str | None, int | None]:
    sid = obj.get("stream_id")
    if sid is not None and (not isinstance(sid, str) or not sid):
        raise ImportValidationError(f"{ctx}.stream_id must be a non-empty string")
    sep = _parse_int(obj["stream_epoch"], f"{ctx}.stream_epoch", min_val=0) if obj.get("stream_epoch") is not None else None
    return sid, sep


def _parse_class_map_dict(obj: Any, ctx: str) -> dict[str, tuple[int, str | None]]:
    if not isinstance(obj, dict):
        raise ImportValidationError(f"{ctx} must be a JSON object")
    out: dict[str, tuple[int, str | None]] = {}
    for k, v in obj.items():
        if not isinstance(k, str):
            raise ImportValidationError(f"{ctx} key must be string, got {k!r}")
        if isinstance(v, dict):
            cid = _parse_int(v.get("class_id", v.get("id")), f"{ctx}[{k!r}].class_id", min_val=0)
            cname = v.get("class_name", v.get("name"))
            if cname is not None and not isinstance(cname, str):
                raise ImportValidationError(f"{ctx}[{k!r}].class_name must be string")
            out[k] = (cid, cname)
        else:
            out[k] = (_parse_int(v, f"{ctx}[{k!r}]", min_val=0), None)
    return out


def _load_class_map_spec(spec: str | None) -> tuple[dict[str, tuple[int, str | None]] | None, pathlib.Path | None]:
    if spec is None:
        return None, None
    if spec.lstrip().startswith("{"):
        return _parse_class_map_dict(_loads_decimal(spec, "--class-map"), "--class-map"), None
    p = pathlib.Path(spec)
    try:
        is_f = p.is_file()
    except OSError as exc:
        raise ImportValidationError(f"invalid --class-map path {spec!r}: {exc}") from exc
    if not is_f:
        raise ImportValidationError(f"--class-map file not found: {spec}")
    return _parse_class_map_dict(_loads_decimal(_read_text(p, "--class-map"), str(p)), str(p)), p


def _resolve_class(det: RawDetection, cmap: dict[str, tuple[int, str | None]] | None, drop: bool, ctx: str) -> tuple[int, str | None] | None:
    if cmap is None:
        if det.class_id is None:
            raise ImportValidationError(f"{ctx}: missing class_id without --class-map")
        return det.class_id, det.class_name
    by_id = cmap.get(str(det.class_id)) if det.class_id is not None else None
    by_name = cmap.get(det.class_name) if det.class_name is not None else None
    if by_id is not None and by_name is not None and by_id[0] != by_name[0]:
        raise ImportValidationError(f"{ctx}: conflicting class-map entries for id={det.class_id} and name={det.class_name!r}")
    chosen = by_id if by_id is not None else by_name
    if chosen is None:
        if drop:
            return None
        raise ImportValidationError(f"{ctx}: unmapped class (id={det.class_id}, name={det.class_name!r})")
    return chosen[0], (chosen[1] if chosen[1] is not None else det.class_name)


def _load_external_raw(path: pathlib.Path) -> tuple[dict[str, Any], list[dict[str, Any]], bool]:
    mode, loaded = _load_json_or_lines(path, "external")
    if mode == "json" and isinstance(loaded, dict) and loaded.get("schema") == "vb.external-det/1" and "frames" in loaded:
        if "presentation_index" in loaded or "detections" in loaded:
            raise ImportValidationError("external wrapper cannot mix 'frames' with flat frame fields")
        frames_raw = loaded["frames"]
        if not isinstance(frames_raw, list) or any(not isinstance(r, dict) for r in frames_raw):
            raise ImportValidationError("external wrapper 'frames' must be a list of objects")
        meta_raw = loaded.get("meta", {})
        if not isinstance(meta_raw, dict):
            raise ImportValidationError("external wrapper 'meta' must be an object")
        if "schema" in meta_raw and meta_raw["schema"] != "vb.external-meta/1":
            raise ImportValidationError(f"external wrapper unexpected meta schema {meta_raw['schema']!r}")
        return dict(meta_raw), frames_raw, True
    records = loaded if (mode == "jsonl" or isinstance(loaded, list)) else ([loaded] if isinstance(loaded, dict) else None)
    if records is None or any(not isinstance(r, dict) for r in records):
        raise ImportValidationError("external: invalid JSON records")
    meta, start = (dict(records[0]), 1) if records and records[0].get("schema") == "vb.external-meta/1" else ({}, 0)
    return meta, records[start:], False


def _parse_external_frames(frame_objs: list[dict[str, Any]], wrapped: bool, bbox_format: str) -> list[RawFrame]:
    frames: list[RawFrame] = []
    for i, rec in enumerate(frame_objs):
        ctx = f"external[{i}]"
        schema = rec.get("schema")
        if (not wrapped and schema != "vb.external-det/1") or (wrapped and schema is not None and schema != "vb.external-det/1"):
            raise ImportValidationError(f"{ctx}: expected schema 'vb.external-det/1', got {schema!r}")
        pidx = _parse_int(rec.get("presentation_index"), f"{ctx}.presentation_index", min_val=0)
        sw, sh = _extract_dims(rec, ctx)
        sid, sep = _extract_stream_id_epoch(rec, ctx)
        raw_dets = rec.get("detections")
        if not isinstance(raw_dets, list):
            raise ImportValidationError(f"{ctx}.detections must be a list")
        dets: list[RawDetection] = []
        for j, rd in enumerate(raw_dets):
            dctx = f"{ctx}.detections[{j}]"
            if not isinstance(rd, dict) or "bbox" not in rd or "score" not in rd:
                raise ImportValidationError(f"{dctx}: must be object with 'bbox' and 'score'")
            cid, cname = _parse_class_fields(rd, "class_id", ("class_name",), dctx)
            dets.append(RawDetection(cid, cname, _parse_float(rd["score"], f"{dctx}.score", score=True), _parse_box(rd["bbox"], f"{dctx}.bbox", bbox_format), _parse_kpts(rd.get("keypoints"), dctx)))
        frames.append(RawFrame(pidx, _extract_pts(rec, ctx), dets, sw, sh, sid, sep))
    return frames


def _parse_ult_objects(objs: Any, ctx: str) -> list[RawDetection]:
    if not isinstance(objs, list):
        raise ImportValidationError(f"{ctx}: objects must be a list")
    dets: list[RawDetection] = []
    for j, obj in enumerate(objs):
        dctx = f"{ctx}[{j}]"
        if not isinstance(obj, dict) or not isinstance(obj.get("box"), dict) or "confidence" not in obj:
            raise ImportValidationError(f"{dctx}: expected ultralytics object with 'box' dict and 'confidence'")
        box = obj["box"]
        if any(k not in box for k in ("x1", "y1", "x2", "y2")):
            raise ImportValidationError(f"{dctx}.box missing x1/y1/x2/y2")
        xyxy = _parse_xyxy_vals(tuple(box[k] for k in ("x1", "y1", "x2", "y2")), tuple(f"{dctx}.box.{k}" for k in ("x1", "y1", "x2", "y2")), f"{dctx}.box")
        cid, cname = _parse_class_fields(obj, "class", ("name",), dctx)
        dets.append(RawDetection(cid, cname, _parse_float(obj["confidence"], f"{dctx}.confidence", score=True), xyxy, _parse_kpts(obj.get("keypoints"), dctx, allow_ult_dict=True)))
    return dets


def _parse_ultralytics(path: pathlib.Path | None, in_dir: pathlib.Path | None) -> tuple[list[RawFrame], list[pathlib.Path]]:
    if in_dir is not None:
        if not in_dir.is_dir():
            raise ImportValidationError(f"missing --in-dir directory: {in_dir}")
        files = sorted(p for p in in_dir.iterdir() if p.is_file() and p.suffix == ".json")
        if not files:
            raise ImportValidationError(f"--in-dir contains no .json files: {in_dir}")
        indexed: list[tuple[int, pathlib.Path]] = []
        seen: set[int] = set()
        for p in files:
            if not _INT_STEM_RE.match(p.stem):
                raise ImportValidationError(f"--in-dir file {p.name!r} not named by non-negative integer")
            idx = int(p.stem)
            if idx in seen:
                raise ImportValidationError(f"--in-dir duplicate frame index {idx}")
            seen.add(idx); indexed.append((idx, p))
        frames = []
        for idx, p in sorted(indexed, key=lambda pair: pair[0]):
            arr = _loads_decimal(_read_text(p, "ultralytics frame file"), str(p))
            if not isinstance(arr, list):
                raise ImportValidationError(f"{p}: ultralytics --in-dir file must be a JSON array")
            frames.append(RawFrame(idx, None, _parse_ult_objects(arr, str(p))))
        return frames, files
    assert path is not None
    frames = []
    for i, rec in enumerate(_load_records(path, "ultralytics")):
        ctx = f"ultralytics[{i}]"
        if "frame_index" not in rec or "objects" not in rec:
            raise ImportValidationError(f"{ctx}: expected 'frame_index' and 'objects'")
        pidx = _parse_int(rec["frame_index"], f"{ctx}.frame_index", min_val=0)
        sw, sh = _extract_dims(rec, ctx)
        sid, sep = _extract_stream_id_epoch(rec, ctx)
        frames.append(RawFrame(pidx, _extract_pts(rec, ctx), _parse_ult_objects(rec["objects"], f"{ctx}.objects"), sw, sh, sid, sep))
    return frames, [path]


def _parse_deepstream(path: pathlib.Path) -> list[RawFrame]:
    frames: list[RawFrame] = []
    for i, rec in enumerate(_load_records(path, "deepstream")):
        ctx = f"deepstream[{i}]"
        if "frame_num" not in rec or not isinstance(rec.get("objects"), list):
            raise ImportValidationError(f"{ctx}: expected 'frame_num' and 'objects' list")
        pidx = _parse_int(rec["frame_num"], f"{ctx}.frame_num", min_val=0)
        pts = _parse_pts_ns(rec["buf_pts"], "ns", f"{ctx}.buf_pts") if rec.get("buf_pts") is not None else None
        sw, sh = _extract_dims(rec, ctx)
        sid, sep = _extract_stream_id_epoch(rec, ctx)
        dets: list[RawDetection] = []
        for j, obj in enumerate(rec["objects"]):
            dctx = f"{ctx}.objects[{j}]"
            if not isinstance(obj, dict) or not isinstance(obj.get("rect_params"), dict) or "confidence" not in obj:
                raise ImportValidationError(f"{dctx}: expected object with 'rect_params' and 'confidence'")
            rp = obj["rect_params"]
            if any(k not in rp for k in ("left", "top", "width", "height")):
                raise ImportValidationError(f"{dctx}.rect_params missing left/top/width/height")
            left, top = _parse_float(rp["left"], f"{dctx}.left"), _parse_float(rp["top"], f"{dctx}.top")
            w = _parse_float(rp["width"], f"{dctx}.width", non_negative=True)
            h = _parse_float(rp["height"], f"{dctx}.height", non_negative=True)
            cid, cname = _parse_class_fields(obj, "class_id", ("class_name", "label"), dctx)
            dets.append(RawDetection(cid, cname, _parse_float(obj["confidence"], f"{dctx}.confidence", score=True), (left, top, left + w, top + h), _parse_kpts(obj.get("keypoints"), dctx)))
        frames.append(RawFrame(pidx, pts, dets, sw, sh, sid, sep))
    return frames


def _parse_tensorrt(path: pathlib.Path) -> list[RawFrame]:
    frames: list[RawFrame] = []
    for i, rec in enumerate(_load_records(path, "tensorrt")):
        ctx = f"tensorrt[{i}]"
        if any(k not in rec for k in ("frame_idx", "boxes_xyxy", "scores", "class_ids")):
            raise ImportValidationError(f"{ctx}: missing required tensorrt fields")
        pidx = _parse_int(rec["frame_idx"], f"{ctx}.frame_idx", min_val=0)
        pts = _parse_pts_ns(rec["pts_ns"], "ns", f"{ctx}.pts_ns") if rec.get("pts_ns") is not None else None
        sw, sh = _extract_dims(rec, ctx)
        sid, sep = _extract_stream_id_epoch(rec, ctx)
        boxes, scores, cids, kpts_all = rec["boxes_xyxy"], rec["scores"], rec["class_ids"], rec.get("keypoints")
        if not (isinstance(boxes, list) and isinstance(scores, list) and isinstance(cids, list)):
            raise ImportValidationError(f"{ctx}: boxes_xyxy, scores, class_ids must be lists")
        n = len(boxes)
        if len(scores) != n or len(cids) != n or (kpts_all is not None and (not isinstance(kpts_all, list) or len(kpts_all) != n)):
            raise ImportValidationError(f"{ctx}: parallel array length mismatch")
        dets = [
            RawDetection(
                _parse_int(cids[j], f"{ctx}.class_ids[{j}]", min_val=0), None,
                _parse_float(scores[j], f"{ctx}.scores[{j}]", score=True),
                _parse_box(boxes[j], f"{ctx}.boxes_xyxy[{j}]", "xyxy"),
                _parse_kpts(kpts_all[j], f"{ctx}.det[{j}]") if kpts_all is not None else None,
            )
            for j in range(n)
        ]
        frames.append(RawFrame(pidx, pts, dets, sw, sh, sid, sep))
    return frames


def _check_manifest_pts_source(obj: dict[str, Any], ctx: str) -> str | None:
    if "preprocess" not in obj:
        return None
    prep = obj["preprocess"]
    if not isinstance(prep, dict):
        raise ImportValidationError(f"{ctx}.preprocess must be an object")
    if "pts_source" not in prep:
        return None
    if prep["pts_source"] != "media_pts":
        raise ImportValidationError(f"{ctx}.preprocess.pts_source must be 'media_pts', got {prep['pts_source']!r}")
    return "media_pts"


def _load_manifest(path: pathlib.Path, target_sid: str, target_ep: int) -> list[ManifestEntry]:
    text = _read_text(path, "--frame-manifest")
    entries: list[ManifestEntry] = []
    sid_flags: set[bool] = set(); ep_flags: set[bool] = set()
    schema_flags: set[bool] = set(); pts_sources: set[str] = set(); seen_eof = False
    for ln, raw in enumerate(text.splitlines(), 1):
        if not raw.strip():
            continue
        if seen_eof:
            raise ImportValidationError(f"{path}:{ln}: unexpected record after vb.offline-eof/1")
        obj = _loads_decimal(raw.strip(), f"{path}:{ln}")
        if not isinstance(obj, dict):
            raise ImportValidationError(f"{path}:{ln}: invalid manifest row")
        schema = obj.get("schema")
        if schema == "vb.offline-eof/1":
            if not entries or False in schema_flags:
                raise ImportValidationError(f"{path}:{ln}: vb.offline-eof/1 requires preceding vb.offline-frame/1 rows")
            seen_eof = True
            if obj.get("eof_reason") != "eof":
                raise ImportValidationError(f"{path}:{ln}: manifest EOF eof_reason must be 'eof', got {obj.get('eof_reason')!r}")
            if obj.get("frame_completeness") not in ("decoded_complete", "manifest_verified"):
                raise ImportValidationError(f"{path}:{ln}: manifest EOF frame_completeness not strict: {obj.get('frame_completeness')!r}")
            if not isinstance(obj.get("stream_id"), str) or obj["stream_id"] != target_sid:
                raise ImportValidationError(f"{path}:{ln}: manifest EOF stream_id {obj.get('stream_id')!r} != {target_sid!r}")
            if _parse_int(obj.get("stream_epoch"), f"manifest[{ln}].stream_epoch", min_val=0) != target_ep:
                raise ImportValidationError(f"{path}:{ln}: manifest EOF stream_epoch != {target_ep}")
            if _parse_int(obj.get("total_frames"), f"manifest[{ln}].total_frames", min_val=1) != len(entries):
                raise ImportValidationError(f"{path}:{ln}: manifest EOF total_frames != {len(entries)}")
            if (ps := _check_manifest_pts_source(obj, f"{path}:{ln}")) is not None:
                pts_sources.add(ps)
            continue
        is_native = "schema" in obj
        if is_native and schema != "vb.offline-frame/1":
            raise ImportValidationError(f"{path}:{ln}: unsupported manifest schema {schema!r}")
        schema_flags.add(is_native)
        if len(schema_flags) > 1:
            raise ImportValidationError(f"{path}:{ln}: cannot mix native vb.offline-frame/1 and plain manifest rows")
        if any(k not in obj for k in ("presentation_index", "media_pts_ns", "src_w", "src_h")):
            raise ImportValidationError(f"{path}:{ln}: invalid manifest row")
        if (ps := _check_manifest_pts_source(obj, f"{path}:{ln}")) is not None:
            pts_sources.add(ps)
        rsid, rep = obj.get("stream_id"), obj.get("stream_epoch")
        sid_flags.add(rsid is not None); ep_flags.add(rep is not None)
        if rsid is not None and (not isinstance(rsid, str) or rsid != target_sid):
            raise ImportValidationError(f"{path}:{ln}: manifest stream_id {rsid!r} != {target_sid!r}")
        if rep is not None and _parse_int(rep, f"manifest[{ln}].stream_epoch", min_val=0) != target_ep:
            raise ImportValidationError(f"{path}:{ln}: manifest stream_epoch {rep!r} != {target_ep}")
        entries.append(ManifestEntry(
            _parse_int(obj["presentation_index"], f"manifest[{ln}].presentation_index", min_val=0),
            _parse_pts_ns(obj["media_pts_ns"], "ns", f"manifest[{ln}].media_pts_ns"),
            _parse_int(obj["src_w"], f"manifest[{ln}].src_w", min_val=1, max_val=MAX_DIM),
            _parse_int(obj["src_h"], f"manifest[{ln}].src_h", min_val=1, max_val=MAX_DIM),
        ))
    if not entries or len(sid_flags) > 1 or len(ep_flags) > 1:
        raise ImportValidationError(f"{path}: empty manifest or inconsistent stream_id/stream_epoch presence")
    if True in schema_flags:
        if not seen_eof:
            raise ImportValidationError(f"{path}: native vb.offline-frame/1 manifest missing trailing vb.offline-eof/1")
        if pts_sources != {"media_pts"}:
            raise ImportValidationError(f"{path}: native manifest must declare preprocess.pts_source='media_pts'")
    w0, h0 = entries[0].src_w, entries[0].src_h
    for i, e in enumerate(entries):
        if e.presentation_index != i or (e.src_w, e.src_h) != (w0, h0) or (i > 0 and e.media_pts_ns < entries[i - 1].media_pts_ns):
            raise ImportValidationError(f"{path}: manifest continuity/dims/PTS error at row {i}")
    return entries


def _convert_detections(
    raw_dets: list[RawDetection], coord_space: str, src_w: int, src_h: int, inv_geom: InvGeom | None,
    cmap: dict[str, tuple[int, str | None]] | None, drop_unmapped: bool, ctx: str,
) -> tuple[list[dict[str, Any]], int, int]:
    def _norm_xy(x: float, y: float) -> tuple[float, float]:
        if coord_space == "source_px":
            return x / src_w, y / src_h
        if coord_space == "model_canvas_px":
            assert inv_geom is not None
            return inv_geom.xy(x, y)
        return x, y

    def _r6(v: float, clamp: bool = False) -> float:
        if clamp:
            v = 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)
        r = round(v, 6)
        return 0.0 if r == 0.0 else r

    out: list[dict[str, Any]] = []; deg = unm = 0
    for i, rd in enumerate(raw_dets):
        resolved = _resolve_class(rd, cmap, drop_unmapped, f"{ctx}.det[{i}]")
        if resolved is None:
            unm += 1; continue
        x1, y1 = _norm_xy(rd.bbox[0], rd.bbox[1])
        x2, y2 = _norm_xy(rd.bbox[2], rd.bbox[3])
        bx1, by1, bx2, by2 = _r6(x1, True), _r6(y1, True), _r6(x2, True), _r6(y2, True)
        if not (bx2 > bx1 and by2 > by1):
            deg += 1; continue
        det: dict[str, Any] = {"class_id": resolved[0], "score": _r6(rd.score), "box": [bx1, by1, bx2, by2]}
        if resolved[1] is not None:
            det["class_name"] = resolved[1]
        if rd.keypoints is not None:
            det["keypoints"] = [[_r6(nx, True), _r6(ny, True), _r6(kc)] for kx, ky, kc in rd.keypoints for nx, ny in (_norm_xy(kx, ky),)]
        out.append(det)
    return out, deg, unm


def _validate_sequence_and_dims(
    frames: list[RawFrame], meta: dict[str, Any], manifest: list[ManifestEntry] | None,
    sid: str, ep: int, cli_w: int | None, cli_h: int | None,
) -> tuple[bool, int, int]:
    if (cli_w is None) != (cli_h is None):
        raise ImportValidationError("must pass both --src-w and --src-h together")
    seen: set[tuple[str, int, int]] = set()
    prev_pidx, prev_pts, has_pts, has_none = -1, None, False, False
    cands: list[tuple[str, int, int]] = []
    if manifest is not None:
        cands.append(("manifest", manifest[0].src_w, manifest[0].src_h))
    mw, mh = _extract_dims(meta, "meta")
    if mw is not None and mh is not None:
        cands.append(("meta", mw, mh))
    if cli_w is not None and cli_h is not None:
        cands.append(("cli", cli_w, cli_h))
    for fr in frames:
        if (fr.stream_id is not None and fr.stream_id != sid) or (fr.stream_epoch is not None and fr.stream_epoch != ep):
            raise ImportValidationError(f"frame {fr.presentation_index}: stream_id/stream_epoch mismatch")
        key = (sid, ep, fr.presentation_index)
        if key in seen or fr.presentation_index <= prev_pidx:
            raise ImportValidationError(f"frame {fr.presentation_index}: duplicate or non-increasing index")
        seen.add(key); prev_pidx = fr.presentation_index
        if fr.media_pts_ns is None:
            has_none = True
        else:
            has_pts = True
            if prev_pts is not None and fr.media_pts_ns < prev_pts:
                raise ImportValidationError(f"backward PTS at frame {fr.presentation_index}")
            prev_pts = fr.media_pts_ns
        if fr.src_w is not None and fr.src_h is not None:
            cands.append((f"frame[{fr.presentation_index}]", fr.src_w, fr.src_h))
    if has_pts and has_none:
        raise ImportValidationError("inconsistent PTS presence across frames")
    if not cands:
        raise ImportValidationError("source dimensions (src_w, src_h) required")
    w0, h0 = cands[0][1], cands[0][2]
    if any((w, h) != (w0, h0) for _, w, h in cands[1:]):
        raise ImportValidationError(f"inconsistent source dimensions (expected {w0}x{h0})")
    return has_pts, w0, h0


def _emit_frames(
    raw_frames: list[RawFrame], manifest: list[ManifestEntry] | None, declared_total: int | None,
    has_pts: bool, fps_frac: Fraction | None, omit_empty: bool, sid: str, ep: int,
    coord_space: str, eff_w: int, eff_h: int, inv_geom: InvGeom | None,
    cmap: dict[str, tuple[int, str | None]] | None, drop_unmapped: bool,
) -> tuple[list[dict[str, Any]], str, str, dict[str, int]]:
    counts = {"empty_filled": 0, "degenerate": 0, "unmapped": 0, "detections": 0}
    out: list[dict[str, Any]] = []

    def _rec(pidx: int, pts: int | None, psrc: str, dets: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "schema": "vb.offline-frame/1", "stream_id": sid, "stream_epoch": ep,
            "presentation_index": pidx, "media_pts_ns": pts, "src_w": eff_w, "src_h": eff_h,
            "coord_space": "source_norm_xyxy", "preprocess": {"pts_source": psrc}, "detections": dets,
        }

    if manifest is not None:
        if fps_frac is not None or (declared_total is not None and declared_total != len(manifest)):
            raise ImportValidationError("manifest cannot combine with --synthesize-pts-from-fps or mismatched meta.total_frames")
        by_idx = {e.presentation_index: e for e in manifest}
        raw_by_idx: dict[int, RawFrame] = {}
        for rf in raw_frames:
            if rf.presentation_index not in by_idx:
                raise ImportValidationError(f"frame {rf.presentation_index} outside manifest 0..{len(manifest) - 1}")
            if rf.media_pts_ns is not None and rf.media_pts_ns != by_idx[rf.presentation_index].media_pts_ns:
                raise ImportValidationError(f"PTS conflict at frame {rf.presentation_index}")
            raw_by_idx[rf.presentation_index] = rf
        missing = [e.presentation_index for e in manifest if e.presentation_index not in raw_by_idx]
        if missing and not omit_empty:
            raise ImportValidationError(f"missing {len(missing)} manifest frame(s) (first: {missing[0]}); pass --omit-empty-frames to fill")
        for me in manifest:
            rf = raw_by_idx.get(me.presentation_index)
            if rf is None:
                dets: list[dict[str, Any]] = []; counts["empty_filled"] += 1
            else:
                dets, d, u = _convert_detections(rf.detections, coord_space, eff_w, eff_h, inv_geom, cmap, drop_unmapped, f"frame[{me.presentation_index}]")
                counts["degenerate"] += d; counts["unmapped"] += u; counts["detections"] += len(dets)
            out.append(_rec(me.presentation_index, me.media_pts_ns, "media_pts", dets))
        return out, "media_pts", "manifest_verified", counts

    if omit_empty or not raw_frames or (has_pts and fps_frac is not None):
        raise ImportValidationError("invalid unmanifested options (check --omit-empty-frames, empty input, or PTS synthesis)")
    contiguous = [rf.presentation_index for rf in raw_frames] == list(range(len(raw_frames)))
    if declared_total is not None and (any(rf.presentation_index >= declared_total for rf in raw_frames) or (contiguous and len(raw_frames) != declared_total)):
        raise ImportValidationError(f"frames inconsistent with meta total_frames ({declared_total})")
    completeness = "unverified_coverage" if contiguous else "unverified_sparse"
    pts_source = "media_pts" if has_pts else ("synthesized_cfr" if fps_frac is not None else "none")
    for rf in raw_frames:
        if pts_source == "synthesized_cfr":
            assert fps_frac is not None
            ns = int(round(Fraction(rf.presentation_index * 1_000_000_000) / fps_frac))
            if ns < 0 or ns > MAX_INT64:
                raise ImportValidationError(f"synthesized PTS out of int64 range at frame {rf.presentation_index}")
            pts: int | None = ns
        else:
            pts = rf.media_pts_ns if pts_source == "media_pts" else None
        dets, d, u = _convert_detections(rf.detections, coord_space, eff_w, eff_h, inv_geom, cmap, drop_unmapped, f"frame[{rf.presentation_index}]")
        counts["degenerate"] += d; counts["unmapped"] += u; counts["detections"] += len(dets)
        out.append(_rec(rf.presentation_index, pts, pts_source, dets))
    return out, pts_source, completeness, counts


def _sanitize_json(val: Any, ctx: str) -> Any:
    if isinstance(val, Decimal):
        return _parse_float(val, ctx)
    if isinstance(val, list):
        return [_sanitize_json(x, ctx) for x in val]
    if isinstance(val, dict):
        return {k: _sanitize_json(v, f"{ctx}.{k}") for k, v in val.items()}
    return val


def _validate_single_meta(meta: dict[str, Any], ctx: str) -> None:
    for key in KNOWN_META_KEYS:
        if key in meta and meta[key] is None:
            raise ImportValidationError(f"{ctx}.{key} cannot be null (omit key to leave unset)")
    if meta.get("stream_id") is not None and (not isinstance(meta["stream_id"], str) or not meta["stream_id"]):
        raise ImportValidationError(f"{ctx}.stream_id must be a non-empty string")
    if meta.get("stream_epoch") is not None:
        _parse_int(meta["stream_epoch"], f"{ctx}.stream_epoch", min_val=0)
    if meta.get("coord_space") is not None and meta["coord_space"] not in VALID_COORD_SPACES:
        raise ImportValidationError(f"{ctx}.coord_space must be one of {VALID_COORD_SPACES}")
    if meta.get("bbox_format") is not None and meta["bbox_format"] not in VALID_BBOX_FORMATS:
        raise ImportValidationError(f"{ctx}.bbox_format must be one of {VALID_BBOX_FORMATS}")
    for key in ("producer", "source"):
        if meta.get(key) is not None and (not isinstance(meta[key], str) or not meta[key]):
            raise ImportValidationError(f"{ctx}.{key} must be a non-empty string")
    if meta.get("preprocess") is not None and not isinstance(meta["preprocess"], dict):
        raise ImportValidationError(f"{ctx}.preprocess must be an object")
    if meta.get("class_map") is not None:
        _parse_class_map_dict(meta["class_map"], f"{ctx}.class_map")


def _merge_meta(inline_meta: dict[str, Any], meta_path: pathlib.Path | None) -> dict[str, Any]:
    _validate_single_meta(inline_meta, "inline_meta")
    if meta_path is None:
        return dict(inline_meta)
    file_meta = _loads_decimal(_read_text(meta_path, "--meta"), str(meta_path))
    if not isinstance(file_meta, dict) or ("schema" in file_meta and file_meta["schema"] != "vb.external-meta/1"):
        raise ImportValidationError(f"{meta_path}: invalid meta JSON/schema")
    _validate_single_meta(file_meta, "meta")
    merged = dict(inline_meta)
    for k, v in file_meta.items():
        if k != "schema":
            if k in merged and not _strict_eq(merged[k], v):
                raise ImportValidationError(f"conflicting metadata for {k!r}")
            merged[k] = v
    return merged


def _parse_fps(raw: str | None) -> tuple[float | None, Fraction | None]:
    if raw is None:
        return None, None
    s = str(raw).strip()
    if len(s) > 64:
        raise ImportValidationError(f"--synthesize-pts-from-fps literal too long: {raw!r}")
    try:
        fps_dec = Decimal(s)
    except (decimal.InvalidOperation, ValueError) as exc:
        raise ImportValidationError(f"invalid --synthesize-pts-from-fps: {raw!r}") from exc
    if not fps_dec.is_finite() or fps_dec < Decimal("1e-6") or fps_dec > Decimal("1e6"):
        raise ImportValidationError(f"--synthesize-pts-from-fps must be in [1e-6, 1e6], got {raw!r}")
    tup = fps_dec.as_tuple()
    assert isinstance(tup.exponent, int)
    if len(tup.digits) > 32 or abs(tup.exponent) > 32:
        raise ImportValidationError(f"--synthesize-pts-from-fps precision/exponent out of bounds: {raw!r}")
    fps_flt = float(fps_dec)
    if not math.isfinite(fps_flt) or fps_flt <= 0.0:
        raise ImportValidationError(f"--synthesize-pts-from-fps not positive finite float64: {raw!r}")
    return fps_flt, Fraction(fps_dec)


def import_external(
    *, fmt: str, input_path: pathlib.Path | None = None, in_dir: pathlib.Path | None = None,
    meta_path: pathlib.Path | None = None, manifest_path: pathlib.Path | None = None,
    omit_empty_frames: bool = False, stream_id: str | None = None, stream_epoch: int | None = None,
    src_w: int | None = None, src_h: int | None = None, coord_space: str | None = None,
    model_hw: tuple[int, int] | None = None, model_w: int | None = None, model_h: int | None = None,
    align: str | None = None, scale: float | None = None, pad_x: float | None = None, pad_y: float | None = None,
    class_map_spec: str | None = None, drop_unmapped_classes: bool = False,
    synthesize_pts_from_fps: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[pathlib.Path]]:
    if fmt not in VALID_FORMATS or (input_path is None) == (in_dir is None) or (in_dir is not None and fmt != "ultralytics"):
        raise ImportValidationError("invalid --format / --in / --in-dir combination")
    if stream_id is not None and (not isinstance(stream_id, str) or not stream_id):
        raise ImportValidationError("--stream-id must be a non-empty string")
    stream_epoch = _parse_int(stream_epoch, "--stream-epoch", min_val=0) if stream_epoch is not None else None
    src_w = _parse_int(src_w, "--src-w", min_val=1, max_val=MAX_DIM) if src_w is not None else None
    src_h = _parse_int(src_h, "--src-h", min_val=1, max_val=MAX_DIM) if src_h is not None else None
    fps_flt, fps_frac = _parse_fps(synthesize_pts_from_fps)

    input_files: list[pathlib.Path] = []
    ext_frame_objs: list[dict[str, Any]] | None = None
    ext_wrapped = False
    inline_meta: dict[str, Any] = {}
    if fmt == "external":
        assert input_path is not None
        inline_meta, ext_frame_objs, ext_wrapped = _load_external_raw(input_path)
        input_files.append(input_path)
    meta = _merge_meta(inline_meta, meta_path)
    if meta_path is not None:
        input_files.append(meta_path)

    bbox_fmt = meta.get("bbox_format", "xyxy")
    if fmt != "external" and bbox_fmt != "xyxy":
        raise ImportValidationError(f"meta.bbox_format={bbox_fmt!r} is only supported for --format external")
    if fmt == "external":
        assert ext_frame_objs is not None
        raw_frames = _parse_external_frames(ext_frame_objs, ext_wrapped, bbox_fmt)
    elif fmt == "ultralytics":
        raw_frames, ult_files = _parse_ultralytics(input_path, in_dir)
        input_files.extend(ult_files)
    else:
        assert input_path is not None
        raw_frames = (_parse_deepstream if fmt == "deepstream" else _parse_tensorrt)(input_path)
        input_files.append(input_path)

    eff_sid = _merge_opt("stream-id", stream_id, meta.get("stream_id")) or "stream0"
    eff_ep = _merge_opt("stream-epoch", stream_epoch, meta.get("stream_epoch"))
    eff_ep = 0 if eff_ep is None else eff_ep
    eff_cs = _merge_opt("coord-space", coord_space, meta.get("coord_space")) or "source_px"
    if eff_cs not in VALID_COORD_SPACES:
        raise ImportValidationError(f"coord_space must be one of {VALID_COORD_SPACES}")

    tot = _parse_int(meta["total_frames"], "meta.total_frames", min_val=1) if meta.get("total_frames") is not None else None
    end_f = _parse_int(meta["end_frame"], "meta.end_frame", min_val=0) if meta.get("end_frame") is not None else None
    if tot is not None and end_f is not None and tot != end_f + 1:
        raise ImportValidationError(f"meta.total_frames ({tot}) != meta.end_frame + 1 ({end_f + 1})")
    declared_total = tot if tot is not None else (end_f + 1 if end_f is not None else None)

    cli_cmap, cmap_file = _load_class_map_spec(class_map_spec)
    if cmap_file is not None:
        input_files.append(cmap_file)
    meta_cmap = _parse_class_map_dict(meta["class_map"], "meta.class_map") if meta.get("class_map") is not None else None
    eff_cmap = _merge_opt("class-map", cli_cmap, meta_cmap)

    manifest = _load_manifest(manifest_path, eff_sid, eff_ep) if manifest_path is not None else None
    if manifest_path is not None:
        input_files.append(manifest_path)
    has_pts, eff_w, eff_h = _validate_sequence_and_dims(raw_frames, meta, manifest, eff_sid, eff_ep, src_w, src_h)
    inv_geom = _resolve_geom(eff_cs, eff_w, eff_h, meta, model_hw, model_w, model_h, align, scale, pad_x, pad_y)

    out_frames, pts_source, completeness, counts = _emit_frames(
        raw_frames, manifest, declared_total, has_pts, fps_frac, omit_empty_frames,
        eff_sid, eff_ep, eff_cs, eff_w, eff_h, inv_geom, eff_cmap, drop_unmapped_classes,
    )
    prep: dict[str, Any] = {
        "source_format": fmt, "input_coord_space": eff_cs, "coord_space": "source_norm_xyxy",
        "bbox_format": bbox_fmt, "pts_source": pts_source, "pts_fps": fps_flt,
    }
    if inv_geom is not None:
        prep.update({"model_hw": [inv_geom.model_h, inv_geom.model_w] if inv_geom.model_h and inv_geom.model_w else None,
                     "align": inv_geom.align, "scale": inv_geom.scale, "pad_x": inv_geom.pad_x, "pad_y": inv_geom.pad_y})
    eof: dict[str, Any] = {
        "schema": "vb.offline-eof/1", "stream_id": eff_sid, "stream_epoch": eff_ep, "eof_reason": "eof",
        "total_frames": len(out_frames), "frame_completeness": completeness, "preprocess": prep,
        "degenerate_boxes_dropped": counts["degenerate"], "unmapped_classes_dropped": counts["unmapped"],
        "empty_frames_filled": counts["empty_filled"], "total_detections": counts["detections"],
    }
    src_meta = {k: _sanitize_json(meta[k], f"meta.{k}") for k in ("producer", "source", "preprocess") if meta.get(k) is not None}
    if src_meta:
        eof["source_meta"] = src_meta
    return out_frames, eof, input_files


def _write_atomic_guarded(out_path: pathlib.Path, frames: list[dict[str, Any]], eof: dict[str, Any], input_files: list[pathlib.Path]) -> None:
    in_inodes: set[tuple[int, int]] = set()
    in_resolved: set[pathlib.Path] = set()
    for p in input_files:
        in_resolved.add(p.resolve())
        try:
            st = p.stat()
            in_inodes.add((st.st_dev, st.st_ino))
        except OSError:
            pass
    if out_path.resolve() in in_resolved:
        raise ImportValidationError(f"--out refuses to overwrite input file: {out_path}")
    if out_path.exists():
        st = out_path.stat()
        if (st.st_dev, st.st_ino) in in_inodes:
            raise ImportValidationError(f"--out matches input inode (refusing self-overwrite): {out_path}")

    payload = "\n".join(json.dumps(r, separators=(",", ":"), allow_nan=False) for r in (*frames, eof)) + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: pathlib.Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=out_path.parent,
            prefix=f".{out_path.name}.", suffix=".tmp", delete=False,
        ) as tf:
            tmp_path = pathlib.Path(tf.name)
            tf.write(payload)
            tf.flush()
            os.fsync(tf.fileno())
        os.replace(tmp_path, out_path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--format", required=True, choices=VALID_FORMATS)
    ap.add_argument("--in", "-i", dest="input_path", type=pathlib.Path)
    ap.add_argument("--in-dir", type=pathlib.Path, help="Directory of <idx>.json files (ultralytics only)")
    ap.add_argument("--out", "-o", required=True, type=pathlib.Path)
    for flag in ("--meta", "--frame-manifest"):
        ap.add_argument(flag, type=pathlib.Path)
    for flag in ("--omit-empty-frames", "--drop-unmapped-classes"):
        ap.add_argument(flag, action="store_true")
    for flag in ("--stream-id", "--class-map", "--synthesize-pts-from-fps"):
        ap.add_argument(flag)
    for flag in ("--stream-epoch", "--src-w", "--src-h", "--model-w", "--model-h"):
        ap.add_argument(flag, type=int)
    for flag in ("--scale", "--pad-x", "--pad-y"):
        ap.add_argument(flag, type=float)
    ap.add_argument("--coord-space", choices=VALID_COORD_SPACES)
    ap.add_argument("--align", choices=VALID_ALIGNS)
    ap.add_argument("--model-hw", help="Model canvas 'H,W' or 'HxW' in literal [H, W] order (height first, width second; NEVER [W, H])")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        parsed_hw = None
        if args.model_hw is not None:
            m = _HW_SEP_RE.match(args.model_hw)
            if not m:
                raise ImportValidationError(f"--model-hw must be 'H,W' or 'HxW' in literal [H, W] order, got {args.model_hw!r}")
            parsed_hw = (_parse_int(int(m.group(1)), "--model-hw[0] (H)", min_val=1, max_val=MAX_DIM),
                         _parse_int(int(m.group(2)), "--model-hw[1] (W)", min_val=1, max_val=MAX_DIM))
        frames, eof, input_files = import_external(
            fmt=args.format, input_path=args.input_path, in_dir=args.in_dir, meta_path=args.meta,
            manifest_path=args.frame_manifest, omit_empty_frames=args.omit_empty_frames,
            stream_id=args.stream_id, stream_epoch=args.stream_epoch, src_w=args.src_w, src_h=args.src_h,
            coord_space=args.coord_space, model_hw=parsed_hw, model_w=args.model_w, model_h=args.model_h,
            align=args.align, scale=args.scale, pad_x=args.pad_x, pad_y=args.pad_y,
            class_map_spec=args.class_map, drop_unmapped_classes=args.drop_unmapped_classes,
            synthesize_pts_from_fps=args.synthesize_pts_from_fps,
        )
        _write_atomic_guarded(args.out, frames, eof, input_files)
    except (ImportValidationError, OSError, ValueError, OverflowError) as exc:
        print(f"vb_import_external: error: {exc}", file=sys.stderr)
        return 2
    print(f"vb_import_external: wrote {eof['total_frames']} frames (completeness={eof['frame_completeness']}, pts_source={eof['preprocess']['pts_source']}, dets={eof['total_detections']}, degenerate_dropped={eof['degenerate_boxes_dropped']}) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
