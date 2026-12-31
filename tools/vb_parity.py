#!/usr/bin/env python3
"""PTS-aligned cross-platform detection parity & optional GT COCO mAP comparator.

Exit code priority (strictly ordered):
  2  Structural, schema, numeric, stream/epoch, PTS, DP-size, GT, or CLI error.
  1  Explicit quality gate failure (NEVER masked by --diagnostic-exit-zero).
  1  Alignment/completeness failure (0 ONLY when no quality failure and
     --diagnostic-exit-zero is passed).
  0  Strict pass (or diagnostic-exit-zero override with zero quality failures).

Pure Python stdlib only (optional lazy ffmpeg + PIL only when --render-diff-dir).
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import decimal
from decimal import Decimal
import importlib
import io
import json
import math
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
from typing import Any

MAX_INT64 = (1 << 63) - 1
GST_CLOCK_TIME_NONE = (1 << 64) - 1
MAX_COMPONENT_CELLS = 1_000_000
COCO_MAX_DETS = 100
COCO_IOU_THRESHOLDS = tuple(round(0.50 + 0.05 * i, 2) for i in range(10))
STRICT_COMPLETENESS = frozenset({"decoded_complete", "manifest_verified"})
VALID_COMPLETENESS = frozenset({"decoded_complete", "manifest_verified", "unverified_coverage", "unverified_sparse", "source_declared_complete"})
VALID_PTS_SOURCES = frozenset({"media_pts", "synthesized_cfr", "synthetic_generated", "none"})


class ParityValidationError(ValueError):
    """Raised on any Stage-1 structural, numeric, GT, or CLI contract error (exit 2)."""


@dataclass(frozen=True)
class OfflineDet:
    class_id: int
    score: float
    box: tuple[float, float, float, float]
    keypoints: tuple[tuple[float, float, float], ...] | None = None
    class_name: str | None = None


@dataclass(frozen=True)
class OfflineFrame:
    presentation_index: int
    media_pts_ns: int | None
    src_w: int
    src_h: int
    detections: tuple[OfflineDet, ...]


@dataclass(frozen=True)
class OfflineStream:
    stream_id: str
    stream_epoch: int
    src_w: int
    src_h: int
    frame_completeness: str
    pts_source: str
    frames: tuple[OfflineFrame, ...]
    eof: dict[str, Any]


@dataclass(frozen=True)
class GtBox:
    class_id: int
    box: tuple[float, float, float, float]
    iscrowd: bool = False
    ignore: bool = False


@dataclass(frozen=True)
class GtDataset:
    key_mode: str  # "index" (int) or "pts" (tuple[int, int])
    frames: dict[Any, list[GtBox]]


def _reject_const(token: str) -> Any:
    raise ParityValidationError(f"non-finite JSON constant not allowed: {token!r}")


def _no_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ParityValidationError(f"duplicate JSON object key: {k!r}")
        out[k] = v
    return out


def _read_text(path: pathlib.Path, desc: str) -> str:
    if not path.is_file():
        raise ParityValidationError(f"missing {desc}: {path}")
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ParityValidationError(f"cannot read {desc} {path}: {exc}") from exc


def _loads_strict(text: str, desc: str) -> Any:
    try:
        return json.loads(text, parse_constant=_reject_const, object_pairs_hook=_no_dup_pairs)
    except ParityValidationError:
        raise
    except (json.JSONDecodeError, ValueError, OverflowError) as exc:
        raise ParityValidationError(f"{desc}: invalid JSON/number: {exc}") from exc


def _parse_int(val: Any, name: str, *, min_val: int | None = None, max_val: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ParityValidationError(f"{name} must be an integer, got {val!r}")
    if (min_val is not None and val < min_val) or (max_val is not None and val > max_val):
        raise ParityValidationError(f"{name} out of range [{min_val}, {max_val}], got {val}")
    return val


def _parse_float(val: Any, name: str, *, min_val: float | None = None, max_val: float | None = None) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ParityValidationError(f"{name} must be a finite number, got {val!r}")
    try:
        fval = float(val)
    except OverflowError as exc:
        raise ParityValidationError(f"{name} overflows float64: {val!r}") from exc
    if not math.isfinite(fval):
        raise ParityValidationError(f"{name} must be finite, got {val!r}")
    if (min_val is not None and fval < min_val) or (max_val is not None and fval > max_val):
        raise ParityValidationError(f"{name} out of range [{min_val}, {max_val}], got {fval}")
    return fval


def _parse_pts_opt(val: Any, name: str) -> int | None:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, int) or val == GST_CLOCK_TIME_NONE or val < 0 or val > MAX_INT64:
        raise ParityValidationError(f"{name} invalid PTS ns: {val!r}")
    return val


def _parse_tol_ms_to_ns(raw: str) -> int:
    try:
        dec = Decimal(str(raw).strip())
    except decimal.InvalidOperation as exc:
        raise ParityValidationError(f"invalid --pts-tol-ms: {raw!r}") from exc
    if not dec.is_finite() or dec < 0 or dec >= Decimal("1e13"):
        raise ParityValidationError(f"--pts-tol-ms invalid or out of range: {raw!r}")
    with decimal.localcontext() as ctx:
        ctx.prec = max(64, len(dec.as_tuple().digits) + 16)
        ctx.rounding = decimal.ROUND_HALF_EVEN
        ns = int(dec.scaleb(6).to_integral_value())
    if ns > MAX_INT64:
        raise ParityValidationError(f"--pts-tol-ms exceeds int64 ns range: {raw!r}")
    return ns


def _parse_det(raw: Any, ctx: str) -> OfflineDet:
    if not isinstance(raw, dict) or any(k not in raw for k in ("class_id", "score", "box")):
        raise ParityValidationError(f"{ctx}: detection requires class_id, score, box")
    cid = _parse_int(raw["class_id"], f"{ctx}.class_id", min_val=0)
    score = _parse_float(raw["score"], f"{ctx}.score", min_val=0.0, max_val=1.0)
    rbox = raw["box"]
    if not isinstance(rbox, list) or len(rbox) != 4:
        raise ParityValidationError(f"{ctx}.box must be a 4-element list")
    x1, y1, x2, y2 = (_parse_float(rbox[i], f"{ctx}.box[{i}]", min_val=0.0, max_val=1.0) for i in range(4))
    if not (x2 > x1 and y2 > y1):
        raise ParityValidationError(f"{ctx}.box must satisfy x2 > x1 and y2 > y1")
    kpts: tuple[tuple[float, float, float], ...] | None = None
    if raw.get("keypoints") is not None:
        rk = raw["keypoints"]
        if not isinstance(rk, list) or any(not isinstance(pt, list) or len(pt) != 3 for pt in rk):
            raise ParityValidationError(f"{ctx}.keypoints must be [[x, y, conf], ...]")
        kpts = tuple(
            (_parse_float(pt[0], f"{ctx}.kpt[{k}][0]", min_val=0.0, max_val=1.0),
             _parse_float(pt[1], f"{ctx}.kpt[{k}][1]", min_val=0.0, max_val=1.0),
             _parse_float(pt[2], f"{ctx}.kpt[{k}][2]"))
            for k, pt in enumerate(rk)
        )
    cname = raw.get("class_name")
    if cname is not None and not isinstance(cname, str):
        raise ParityValidationError(f"{ctx}.class_name must be string")
    return OfflineDet(cid, score, (x1, y1, x2, y2), kpts, cname)


def _select_stream_records(
    records: list[tuple[int, dict[str, Any]]], side: str, stream_id: str | None, stream_epoch: int | None,
) -> tuple[str, int, list[tuple[int, dict[str, Any]]]]:
    sids = sorted({o["stream_id"] for _, o in records})
    if stream_id is None:
        if len(sids) > 1:
            raise ParityValidationError(f"{side}: multiple stream_id values {sids}; pass --stream-id")
        sel_sid = sids[0]
    elif stream_id not in sids:
        raise ParityValidationError(f"{side}: --stream-id {stream_id!r} not found in {sids}")
    else:
        sel_sid = stream_id
    sid_recs = [(ln, o) for ln, o in records if o["stream_id"] == sel_sid]
    epochs = sorted({o["stream_epoch"] for _, o in sid_recs})
    if stream_epoch is None:
        if len(epochs) > 1:
            raise ParityValidationError(f"{side}: multiple stream_epoch values {epochs}; pass --stream-epoch")
        sel_ep = epochs[0]
    elif stream_epoch not in epochs:
        raise ParityValidationError(f"{side}: --stream-epoch {stream_epoch} not found in {epochs}")
    else:
        sel_ep = stream_epoch
    return sel_sid, sel_ep, [(ln, o) for ln, o in sid_recs if o["stream_epoch"] == sel_ep]


def _parse_stream_frames(rows: list[tuple[int, dict[str, Any]]], side: str) -> tuple[list[OfflineFrame], int, int, set[str]]:
    frames: list[OfflineFrame] = []
    frame_ps: set[str] = set()
    prev_pidx, prev_pts, exp_w, exp_h = -1, None, None, None
    for ln, obj in rows:
        ctx = f"{side} line {ln}"
        pidx = _parse_int(obj.get("presentation_index"), f"{ctx}.presentation_index", min_val=0)
        if pidx <= prev_pidx:
            raise ParityValidationError(f"{ctx}: presentation_index must strictly increase ({pidx} <= {prev_pidx})")
        prev_pidx = pidx
        if "media_pts_ns" not in obj:
            raise ParityValidationError(f"{ctx}: missing 'media_pts_ns'")
        pts_ns = _parse_pts_opt(obj["media_pts_ns"], f"{ctx}.media_pts_ns")
        if pts_ns is not None:
            if prev_pts is not None and pts_ns < prev_pts:
                raise ParityValidationError(f"{ctx}: backward media_pts_ns ({pts_ns} < {prev_pts})")
            prev_pts = pts_ns
        sw, sh = _parse_int(obj.get("src_w"), f"{ctx}.src_w", min_val=1), _parse_int(obj.get("src_h"), f"{ctx}.src_h", min_val=1)
        if exp_w is None:
            exp_w, exp_h = sw, sh
        elif (sw, sh) != (exp_w, exp_h):
            raise ParityValidationError(f"{ctx}: inconsistent src_w x src_h")
        if "coord_space" in obj and obj["coord_space"] != "source_norm_xyxy":
            raise ParityValidationError(f"{ctx}: unsupported coord_space {obj['coord_space']!r}")
        fprep = obj.get("preprocess")
        if fprep is not None:
            if not isinstance(fprep, dict):
                raise ParityValidationError(f"{ctx}: preprocess must be an object")
            ps = fprep.get("pts_source")
            if ps is not None:
                if not isinstance(ps, str) or ps not in VALID_PTS_SOURCES:
                    raise ParityValidationError(f"{ctx}: invalid preprocess.pts_source {ps!r}")
                frame_ps.add(ps)
        raw_dets = obj.get("detections")
        if not isinstance(raw_dets, list):
            raise ParityValidationError(f"{ctx}: detections must be a list")
        frames.append(OfflineFrame(pidx, pts_ns, sw, sh, tuple(_parse_det(d, f"{ctx}.det[{i}]") for i, d in enumerate(raw_dets))))
    assert exp_w is not None and exp_h is not None
    return frames, exp_w, exp_h, frame_ps


def load_offline_stream(
    path: pathlib.Path, side: str, stream_id: str | None = None,
    stream_epoch: int | None = None, *, allow_sparse: bool = False,
) -> OfflineStream:
    text = _read_text(path, f"{side} file")
    records: list[tuple[int, dict[str, Any]]] = []
    for ln, raw in enumerate(text.splitlines(), 1):
        if not raw.strip():
            continue
        obj = _loads_strict(raw.strip(), f"{side} {path}:{ln}")
        if not isinstance(obj, dict) or obj.get("schema") not in ("vb.offline-frame/1", "vb.offline-eof/1"):
            raise ParityValidationError(f"{side} {path}:{ln}: invalid record/schema")
        if not isinstance(obj.get("stream_id"), str) or not obj["stream_id"]:
            raise ParityValidationError(f"{side} {path}:{ln}: invalid stream_id")
        _parse_int(obj.get("stream_epoch"), f"{side} {path}:{ln}.stream_epoch", min_val=0)
        records.append((ln, obj))
    if not records:
        raise ParityValidationError(f"{side}: empty file {path}")
    sel_sid, sel_ep, selected = _select_stream_records(records, side, stream_id, stream_epoch)
    eof_pos = [i for i, (_, o) in enumerate(selected) if o["schema"] == "vb.offline-eof/1"]
    if len(eof_pos) != 1 or eof_pos[0] != len(selected) - 1:
        raise ParityValidationError(f"{side}: stream ({sel_sid!r}, epoch={sel_ep}) must end with unique trailing vb.offline-eof/1")
    eof_ln, eof = selected[-1]
    if eof.get("eof_reason") != "eof":
        raise ParityValidationError(f"{side} line {eof_ln}: eof_reason must be 'eof', got {eof.get('eof_reason')!r}")
    total_frames = _parse_int(eof.get("total_frames"), f"{side}.eof.total_frames", min_val=0)
    if total_frames == 0 or total_frames != len(selected) - 1:
        raise ParityValidationError(f"{side}: invalid total_frames={total_frames} (actual={len(selected) - 1})")
    comp = eof.get("frame_completeness")
    if not isinstance(comp, str) or comp not in VALID_COMPLETENESS:
        raise ParityValidationError(f"{side} line {eof_ln}: invalid frame_completeness {comp!r}")
    eof_ps: str | None = None
    if eof.get("preprocess") is not None:
        if not isinstance(eof["preprocess"], dict):
            raise ParityValidationError(f"{side} line {eof_ln}: eof.preprocess must be object")
        ps = eof["preprocess"].get("pts_source")
        if ps is not None:
            if not isinstance(ps, str) or ps not in VALID_PTS_SOURCES:
                raise ParityValidationError(f"{side} line {eof_ln}: invalid eof.preprocess.pts_source {ps!r}")
            eof_ps = ps
    frames, exp_w, exp_h, frame_ps = _parse_stream_frames(selected[:-1], side)
    if any(f.presentation_index != i for i, f in enumerate(frames)):
        if comp != "unverified_sparse":
            raise ParityValidationError(f"{side}: non-sparse stream has non-contiguous presentation_index")
        if not allow_sparse:
            raise ParityValidationError(f"{side}: gapped presentation_index requires --allow-sparse")
    if len(frame_ps) > 1:
        raise ParityValidationError(f"{side}: inconsistent frame pts_source {sorted(frame_ps)}")
    fps = next(iter(frame_ps)) if frame_ps else None
    if eof_ps is not None and fps is not None and eof_ps != fps:
        raise ParityValidationError(f"{side}: eof pts_source ({eof_ps!r}) != frame pts_source ({fps!r})")
    eff_ps = eof_ps if eof_ps is not None else fps
    if eff_ps is None or (eff_ps == "none") == any(f.media_pts_ns is not None for f in frames) or (eff_ps != "none" and any(f.media_pts_ns is None for f in frames)):
        raise ParityValidationError(f"{side}: missing or contradictory preprocess.pts_source={eff_ps!r}")
    return OfflineStream(sel_sid, sel_ep, exp_w, exp_h, comp, eff_ps, tuple(frames), eof)


def _pair_exact_pts(ref_pts: list[int], got_pts: list[int]) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    nr, ng, i, j = len(ref_pts), len(got_pts), 0, 0
    while i < nr and j < ng:
        if ref_pts[i] < got_pts[j]:
            i += 1
        elif got_pts[j] < ref_pts[i]:
            j += 1
        else:
            rv, re, ge = ref_pts[i], i + 1, j + 1
            while re < nr and ref_pts[re] == rv:
                re += 1
            while ge < ng and got_pts[ge] == rv:
                ge += 1
            pairs.extend((i + k, j + k) for k in range(min(re - i, ge - j)))
            i, j = re, ge
    return pairs


def _solve_component_dp(r_slice: list[int], g_slice: list[int], r0: int, g0: int, tol_ns: int) -> list[tuple[int, int]]:
    """Exact O(|R_c|*|G_c|) DP: max K*, min sum|Δpts|, lex min (ref_idx, got_idx)."""
    nr, ng = len(r_slice), len(g_slice)
    i = j = k_star = 0
    while i < nr and j < ng:
        d = r_slice[i] - g_slice[j]
        if -tol_ns <= d <= tol_ns:
            k_star += 1; i += 1; j += 1
        elif d < 0:
            i += 1
        else:
            j += 1
    if k_star == 0:
        return []
    inf_idx = nr + ng + 1
    cnt_nxt, cost_nxt, fr_nxt, fg_nxt = [0] * (ng + 1), [0] * (ng + 1), [inf_idx] * (ng + 1), [inf_idx] * (ng + 1)
    choice = bytearray(nr * ng)
    for i in range(nr - 1, -1, -1):
        rv, row_off = r_slice[i], i * ng
        cnt_cur, cost_cur, fr_cur, fg_cur = [0] * (ng + 1), [0] * (ng + 1), [inf_idx] * (ng + 1), [inf_idx] * (ng + 1)
        for j in range(ng - 1, -1, -1):
            bc, bk, br, bg, ch = cnt_cur[j + 1], cost_cur[j + 1], fr_cur[j + 1], fg_cur[j + 1], 2
            c3, k3, r3, g3 = cnt_nxt[j], cost_nxt[j], fr_nxt[j], fg_nxt[j]
            if c3 > bc or (c3 == bc and (k3 < bk or (k3 == bk and (r3 < br or (r3 == br and g3 < bg))))):
                bc, bk, br, bg, ch = c3, k3, r3, g3, 3
            diff = rv - g_slice[j]
            if diff < 0:
                diff = -diff
            if diff <= tol_ns:
                c1, k1 = cnt_nxt[j + 1] + 1, cost_nxt[j + 1] + diff
                if c1 > bc or (c1 == bc and (k1 < bk or (k1 == bk and (i < br or (i == br and j < bg))))):
                    bc, bk, br, bg, ch = c1, k1, i, j, 1
            cnt_cur[j], cost_cur[j], fr_cur[j], fg_cur[j], choice[row_off + j] = bc, bk, br, bg, ch
        cnt_nxt, cost_nxt, fr_nxt, fg_nxt = cnt_cur, cost_cur, fr_cur, fg_cur
    if cnt_nxt[0] != k_star:
        raise AssertionError(f"DP cardinality {cnt_nxt[0]} != K* {k_star}")
    pairs: list[tuple[int, int]] = []
    i = j = 0
    while i < nr and j < ng:
        ch = choice[i * ng + j]
        if ch == 1:
            pairs.append((r0 + i, g0 + j)); i += 1; j += 1
        elif ch == 2:
            j += 1
        else:
            i += 1
    return pairs


def pair_pts_sequences(ref_pts: list[int], got_pts: list[int], tol_ns: int, duplicate_pts_mode: str = "fail") -> tuple[list[tuple[int, int]], bool, bool]:
    has_dup = any(ref_pts[i] == ref_pts[i - 1] for i in range(1, len(ref_pts))) or any(got_pts[i] == got_pts[i - 1] for i in range(1, len(got_pts)))
    if has_dup and tol_ns > 0:
        raise ParityValidationError("duplicate PTS present with tol > 0: ambiguous pairing rejected")
    if tol_ns == 0:
        return _pair_exact_pts(ref_pts, got_pts), has_dup, (has_dup and duplicate_pts_mode != "rank")
    nr, ng, r, g, pairs = len(ref_pts), len(got_pts), 0, 0, []
    while r < nr and g < ng:
        if ref_pts[r] + tol_ns < got_pts[g]:
            r += 1; continue
        if got_pts[g] + tol_ns < ref_pts[r]:
            g += 1; continue
        r0, g0, r1, g1 = r, g, r + 1, g + 1
        while True:
            adv = False
            while g1 < ng and got_pts[g1] <= ref_pts[r1 - 1] + tol_ns:
                g1 += 1; adv = True
                if (r1 - r0) * (g1 - g0) > MAX_COMPONENT_CELLS:
                    raise ParityValidationError(f"PTS connected component exceeds limit ({r1 - r0}x{g1 - g0} > {MAX_COMPONENT_CELLS})")
            while r1 < nr and ref_pts[r1] <= got_pts[g1 - 1] + tol_ns:
                r1 += 1; adv = True
                if (r1 - r0) * (g1 - g0) > MAX_COMPONENT_CELLS:
                    raise ParityValidationError(f"PTS connected component exceeds limit ({r1 - r0}x{g1 - g0} > {MAX_COMPONENT_CELLS})")
            if not adv:
                break
        pairs.extend(_solve_component_dp(ref_pts[r0:r1], got_pts[g0:g1], r0, g0, tol_ns))
        r, g = r1, g1
    return pairs, False, False


def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    if inter <= 0.0:
        return 0.0
    union = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return inter / union if union > 0.0 else 0.0


def box_iof(pred: tuple[float, float, float, float], crowd: tuple[float, float, float, float]) -> float:
    inter = max(0.0, min(pred[2], crowd[2]) - max(pred[0], crowd[0])) * max(0.0, min(pred[3], crowd[3]) - max(pred[1], crowd[1]))
    p_area = max(0.0, pred[2] - pred[0]) * max(0.0, pred[3] - pred[1])
    return inter / p_area if (inter > 0.0 and p_area > 0.0) else 0.0


def _greedy_match(ref_dets: tuple[OfflineDet, ...], got_dets: tuple[OfflineDet, ...], match_iou: float, *, class_aware: bool) -> list[tuple[float, int, int]]:
    cands = sorted(
        ((ov, i, j) for i, rd in enumerate(ref_dets) for j, gd in enumerate(got_dets)
         if (not class_aware or rd.class_id == gd.class_id) and (ov := box_iou(rd.box, gd.box)) >= match_iou),
        key=lambda x: (-x[0], x[1], x[2]),
    )
    ur: set[int] = set(); ug: set[int] = set(); out: list[tuple[float, int, int]] = []
    for ov, i, j in cands:
        if i not in ur and j not in ug:
            ur.add(i); ug.add(j); out.append((ov, i, j))
    return out


def _percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = p * (len(s) - 1)
    lo, hi = int(math.floor(idx)), int(math.ceil(idx))
    return float(s[lo]) if lo == hi else float(s[lo] + (idx - lo) * (s[hi] - s[lo]))


def _parse_bool01(val: Any, name: str) -> bool:
    if isinstance(val, bool) or (isinstance(val, int) and val in (0, 1)):
        return bool(val)
    raise ParityValidationError(f"{name} must be bool or 0/1, got {val!r}")


def _parse_gt_image_key(target: Any, ctx: str) -> tuple[str, Any]:
    if isinstance(target, int) and not isinstance(target, bool):
        return "index", _parse_int(target, ctx, min_val=0)
    if isinstance(target, list) and len(target) == 2:
        return "pts", (_parse_int(target[0], f"{ctx}[0]", min_val=0, max_val=MAX_INT64), _parse_int(target[1], f"{ctx}[1]", min_val=0))
    if isinstance(target, dict):
        has_idx, has_pts, has_rank = target.get("presentation_index") is not None, target.get("media_pts_ns") is not None, target.get("duplicate_rank") is not None
        if has_idx == has_pts:
            raise ParityValidationError(f"{ctx}: must provide exactly one of presentation_index or media_pts_ns")
        if has_idx:
            if has_rank:
                raise ParityValidationError(f"{ctx}: duplicate_rank requires media_pts_ns")
            return "index", _parse_int(target["presentation_index"], f"{ctx}.presentation_index", min_val=0)
        return "pts", (_parse_int(target["media_pts_ns"], f"{ctx}.media_pts_ns", min_val=0, max_val=MAX_INT64), _parse_int(target["duplicate_rank"], f"{ctx}.duplicate_rank", min_val=0) if has_rank else 0)
    raise ParityValidationError(f"{ctx}: invalid GT image key {target!r}")


def _parse_cat_map(raw: Any, ctx: str) -> dict[int, int]:
    if not isinstance(raw, dict) or not raw:
        raise ParityValidationError(f"{ctx}: category map must be non-empty JSON object")
    out: dict[int, int] = {}; seen_cls: set[int] = set()
    for rk, rv in raw.items():
        try:
            cat_id = int(rk)
        except ValueError as exc:
            raise ParityValidationError(f"{ctx}: category_id must be integer, got {rk!r}") from exc
        cid = _parse_int(rv, f"{ctx}[{rk!r}]", min_val=0)
        if cat_id in out or cid in seen_cls:
            raise ParityValidationError(f"{ctx}: duplicate or conflicting mapping for {cat_id} -> {cid}")
        seen_cls.add(cid); out[cat_id] = cid
    return out


def _load_gt_maps(frame_map_path: pathlib.Path, class_map_path: pathlib.Path | None) -> tuple[str, dict[int, Any], dict[int, int] | None]:
    obj = _loads_strict(_read_text(frame_map_path, "--gt-frame-map"), str(frame_map_path))
    if not isinstance(obj, dict):
        raise ParityValidationError(f"{frame_map_path}: must be a JSON object")
    fkeys = [k for k in ("frames", "image_id_to_frame", "images") if k in obj]
    if len(fkeys) != 1 or not isinstance(obj[fkeys[0]], dict) or not obj[fkeys[0]]:
        raise ParityValidationError(f"{frame_map_path}: requires exactly one non-empty frames mapping")
    raw_frames = obj[fkeys[0]]
    key_mode: str | None = None; img_to_key: dict[int, Any] = {}; seen: set[Any] = set()
    for raw_id, target in raw_frames.items():
        try:
            img_id = int(raw_id)
        except ValueError as exc:
            raise ParityValidationError(f"{frame_map_path}: image_id must be integer, got {raw_id!r}") from exc
        mode, key = _parse_gt_image_key(target, f"{frame_map_path}.frames[{raw_id!r}]")
        if key_mode is None:
            key_mode = mode
        elif mode != key_mode:
            raise ParityValidationError(f"{frame_map_path}: mixed presentation_index and media_pts_ns keys")
        if img_id in img_to_key or key in seen:
            raise ParityValidationError(f"{frame_map_path}: duplicate image_id or target key {key!r}")
        seen.add(key); img_to_key[img_id] = key
    ckeys = [k for k in ("category_map", "categories") if k in obj]
    if len(ckeys) > 1:
        raise ParityValidationError(f"{frame_map_path}: conflicting category alias keys {ckeys}")
    in_map = _parse_cat_map(obj[ckeys[0]], f"{frame_map_path}.{ckeys[0]}") if ckeys else None
    cli_map: dict[int, int] | None = None
    if class_map_path is not None:
        cli_map = _parse_cat_map(_loads_strict(_read_text(class_map_path, "--gt-class-map"), str(class_map_path)), str(class_map_path))
    if in_map is not None and cli_map is not None and in_map != cli_map:
        raise ParityValidationError("conflicting category maps between --gt-frame-map and --gt-class-map")
    assert key_mode is not None
    return key_mode, img_to_key, (cli_map if cli_map is not None else in_map)


def _load_gt_coco(coco: dict[str, Any], gt_path: pathlib.Path, frame_map_path: pathlib.Path | None, class_map_path: pathlib.Path | None, stream_w: int, stream_h: int) -> GtDataset:
    if frame_map_path is None:
        raise ParityValidationError(f"{gt_path}: COCO JSON GT requires --gt-frame-map")
    key_mode, img_to_key, cat_map = _load_gt_maps(frame_map_path, class_map_path)
    raw_images, raw_anns = coco.get("images"), coco.get("annotations")
    if not isinstance(raw_images, list) or not isinstance(raw_anns, list):
        raise ParityValidationError(f"{gt_path}: COCO JSON requires 'images' and 'annotations' lists")
    img_dims: dict[int, tuple[int, int]] = {}
    for i, img in enumerate(raw_images):
        if not isinstance(img, dict):
            raise ParityValidationError(f"{gt_path}: images[{i}] must be object")
        iid = _parse_int(img.get("id"), f"coco.images[{i}].id", min_val=0)
        w, h = _parse_int(img.get("width"), f"coco.images[{i}].width", min_val=1), _parse_int(img.get("height"), f"coco.images[{i}].height", min_val=1)
        if iid in img_dims or (w, h) != (stream_w, stream_h) or iid not in img_to_key:
            raise ParityValidationError(f"{gt_path}: COCO image {iid} duplicate, size mismatch, or unmapped")
        img_dims[iid] = (w, h)
    if any(iid not in img_dims for iid in img_to_key):
        raise ParityValidationError(f"{frame_map_path}: mapped image_id missing from {gt_path}")
    gt_by_key: dict[Any, list[GtBox]] = {k: [] for k in img_to_key.values()}
    for i, ann in enumerate(raw_anns):
        ctx = f"coco.annotations[{i}]"
        if not isinstance(ann, dict):
            raise ParityValidationError(f"{ctx} must be object")
        iid, cat_id = _parse_int(ann.get("image_id"), f"{ctx}.image_id", min_val=0), _parse_int(ann.get("category_id"), f"{ctx}.category_id", min_val=0)
        if iid not in img_dims or (cat_map is not None and cat_id not in cat_map):
            raise ParityValidationError(f"{ctx}: unmapped image_id={iid} or category_id={cat_id}")
        bbox = ann.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            raise ParityValidationError(f"{ctx}.bbox must be [x, y, w, h]")
        bx, by, bw, bh = (_parse_float(bbox[j], f"{ctx}.bbox[{j}]") for j in range(4))
        if bw <= 0.0 or bh <= 0.0:
            raise ParityValidationError(f"{ctx}.bbox width/height must be > 0")
        w, h = img_dims[iid]
        x1, y1, x2, y2 = max(0.0, min(1.0, bx / w)), max(0.0, min(1.0, by / h)), max(0.0, min(1.0, (bx + bw) / w)), max(0.0, min(1.0, (by + bh) / h))
        if not (x2 > x1 and y2 > y1):
            raise ParityValidationError(f"{ctx}.bbox degenerates after normalization")
        gt_by_key[img_to_key[iid]].append(GtBox(cat_id if cat_map is None else cat_map[cat_id], (x1, y1, x2, y2), _parse_bool01(ann.get("iscrowd", 0), f"{ctx}.iscrowd"), _parse_bool01(ann.get("ignore", 0), f"{ctx}.ignore")))
    return GtDataset(key_mode, gt_by_key)


def load_gt(gt_path: pathlib.Path, frame_map_path: pathlib.Path | None, class_map_path: pathlib.Path | None, stream_w: int, stream_h: int) -> GtDataset:
    text = _read_text(gt_path, "--gt")
    if not text.strip():
        raise ParityValidationError(f"empty --gt file: {gt_path}")
    try:
        whole = _loads_strict(text, str(gt_path))
    except ParityValidationError:
        whole = None
    if isinstance(whole, dict) and "images" in whole and "annotations" in whole:
        return _load_gt_coco(whole, gt_path, frame_map_path, class_map_path, stream_w, stream_h)
    if frame_map_path is not None or class_map_path is not None:
        raise ParityValidationError("--gt-frame-map / --gt-class-map only supported with COCO JSON --gt")
    key_mode: str | None = None; gt_by_key: dict[Any, list[GtBox]] = {}
    for ln, raw in enumerate(text.splitlines(), 1):
        if not raw.strip():
            continue
        obj = _loads_strict(raw.strip(), f"{gt_path}:{ln}")
        if not isinstance(obj, dict) or ("schema" in obj and obj["schema"] != "vb.gt-frame/1"):
            raise ParityValidationError(f"{gt_path}:{ln}: invalid GT row/schema")
        if "coord_space" in obj and obj["coord_space"] != "source_norm_xyxy":
            raise ParityValidationError(f"{gt_path}:{ln}: unsupported GT coord_space {obj['coord_space']!r} (expected 'source_norm_xyxy')")
        mode, key = _parse_gt_image_key(obj, f"{gt_path}:{ln}")
        if key_mode is None:
            key_mode = mode
        elif mode != key_mode:
            raise ParityValidationError(f"{gt_path}:{ln}: mixed presentation_index and media_pts_ns keys")
        if key in gt_by_key:
            raise ParityValidationError(f"{gt_path}:{ln}: duplicate GT frame key {key!r}")
        bkeys = [k for k in ("annotations", "boxes", "objects", "detections") if k in obj]
        if len(bkeys) != 1 or not isinstance(obj[bkeys[0]], list):
            raise ParityValidationError(f"{gt_path}:{ln}: requires a single annotations list")
        boxes: list[GtBox] = []
        for j, b in enumerate(obj[bkeys[0]]):
            bctx = f"gt[{ln}].ann[{j}]"
            if not isinstance(b, dict):
                raise ParityValidationError(f"{bctx} must be object")
            cid = _parse_int(b.get("class_id"), f"{bctx}.class_id", min_val=0)
            if "box" in b and "bbox" in b:
                raise ParityValidationError(f"{bctx}: cannot specify both 'box' and 'bbox'")
            rb = b.get("box", b.get("bbox"))
            if not isinstance(rb, list) or len(rb) != 4:
                raise ParityValidationError(f"{bctx}.box must be 4-element list")
            x1, y1, x2, y2 = (_parse_float(rb[k], f"{bctx}.box[{k}]", min_val=0.0, max_val=1.0) for k in range(4))
            if not (x2 > x1 and y2 > y1):
                raise ParityValidationError(f"{bctx}.box must satisfy x2 > x1 and y2 > y1")
            boxes.append(GtBox(cid, (x1, y1, x2, y2), _parse_bool01(b.get("iscrowd", False), f"{bctx}.iscrowd"), _parse_bool01(b.get("ignore", False), f"{bctx}.ignore")))
        gt_by_key[key] = boxes
    if not gt_by_key or key_mode is None:
        raise ParityValidationError(f"empty --gt file: {gt_path}")
    return GtDataset(key_mode, gt_by_key)


def _compute_ap_101(tp_flags: list[int], fp_flags: list[int], num_gt: int) -> float:
    if num_gt <= 0 or not tp_flags:
        return 0.0
    tp_cums, precs, tp_acc, fp_acc = [], [], 0, 0
    for tv, fv in zip(tp_flags, fp_flags):
        tp_acc += tv; fp_acc += fv
        tp_cums.append(tp_acc); precs.append(tp_acc / float(tp_acc + fp_acc))
    for i in range(len(precs) - 2, -1, -1):
        if precs[i] < precs[i + 1]:
            precs[i] = precs[i + 1]
    ap_sum, idx, n_pts = 0.0, 0, len(tp_cums)
    for r_step in range(101):
        while idx < n_pts and tp_cums[idx] * 100 < r_step * num_gt:
            idx += 1
        if idx < n_pts:
            ap_sum += precs[idx]
    return ap_sum / 101.0


def _eval_class_coco(cid: int, gt_keys: list[Any], gt_frames: dict[Any, list[GtBox]], pred_by_key: dict[Any, tuple[OfflineDet, ...]]) -> dict[str, Any]:
    normals: dict[Any, list[tuple[float, float, float, float]]] = {}
    ignores: dict[Any, list[tuple[float, float, float, float]]] = {}
    crowds: dict[Any, list[tuple[float, float, float, float]]] = {}
    num_gt = 0
    for k in gt_keys:
        ns, igs, crs = [], [], []
        for gb in gt_frames[k]:
            if gb.class_id == cid:
                (crs if gb.iscrowd else (igs if gb.ignore else ns)).append(gb.box)
        normals[k], ignores[k], crowds[k] = ns, igs, crs
        num_gt += len(ns)
    preds: list[tuple[float, Any, float, float, float, float]] = []
    for k in gt_keys:
        dets = pred_by_key.get(k)
        if dets:
            per = sorted(((d.score, k, *d.box) for d in dets if d.class_id == cid), key=lambda x: (-x[0], x[1], x[2], x[3], x[4], x[5]))
            preds.extend(per[:COCO_MAX_DETS])
    preds.sort(key=lambda x: (-x[0], x[1], x[2], x[3], x[4], x[5]))
    ap_by_thr: dict[str, float] = {}
    for thr in COCO_IOU_THRESHOLDS:
        u_norm = {k: [False] * len(v) for k, v in normals.items()}
        u_ign = {k: [False] * len(v) for k, v in ignores.items()}
        tp_f: list[int] = []; fp_f: list[int] = []
        for _, k, x1, y1, x2, y2 in preds:
            pbox = (x1, y1, x2, y2)
            bi, bidx = -1.0, -1
            for gi, gb in enumerate(normals[k]):
                if not u_norm[k][gi] and (ov := box_iou(pbox, gb)) >= thr and ov > bi:
                    bi, bidx = ov, gi
            if bidx >= 0:
                u_norm[k][bidx] = True; tp_f.append(1); fp_f.append(0); continue
            ii, iidx = -1.0, -1
            for gi, gb in enumerate(ignores[k]):
                if not u_ign[k][gi] and (ov := box_iou(pbox, gb)) >= thr and ov > ii:
                    ii, iidx = ov, gi
            if iidx >= 0:
                u_ign[k][iidx] = True; continue
            if any(box_iof(pbox, cb) >= thr for cb in crowds[k]):
                continue
            tp_f.append(0); fp_f.append(1)
        ap_by_thr[f"{thr:.2f}"] = _compute_ap_101(tp_f, fp_f, num_gt)
    return {"num_gt": num_gt, "num_preds": len(preds), "ap50": ap_by_thr["0.50"], "ap50_95": sum(ap_by_thr.values()) / float(len(COCO_IOU_THRESHOLDS)), "ap_by_iou": ap_by_thr}


def evaluate_coco_map(stream: OfflineStream, gt_data: GtDataset) -> dict[str, Any]:
    valid_classes = sorted({gb.class_id for bs in gt_data.frames.values() for gb in bs if not gb.iscrowd and not gb.ignore})
    if not valid_classes:
        return {"valid_classes": [], "map50": None, "map50_95": None, "per_class": {}}
    if gt_data.key_mode == "index":
        pred_by_key: dict[Any, tuple[OfflineDet, ...]] = {f.presentation_index: f.detections for f in stream.frames}
    else:
        counts: dict[int, int] = {}; pred_by_key = {}
        for f in stream.frames:
            if f.media_pts_ns is None:
                raise ParityValidationError("PTS-keyed GT requires non-null media_pts_ns on all frames")
            rank = counts.get(f.media_pts_ns, 0); counts[f.media_pts_ns] = rank + 1
            pred_by_key[(f.media_pts_ns, rank)] = f.detections
    gt_keys = sorted(gt_data.frames.keys())
    per_cls = {str(c): _eval_class_coco(c, gt_keys, gt_data.frames, pred_by_key) for c in valid_classes}
    return {
        "valid_classes": valid_classes,
        "map50": sum(v["ap50"] for v in per_cls.values()) / float(len(valid_classes)),
        "map50_95": sum(v["ap50_95"] for v in per_cls.values()) / float(len(valid_classes)),
        "per_class": per_cls,
    }


def _safe_resolve(p: pathlib.Path, label: str) -> pathlib.Path:
    try:
        try:
            p.stat()
        except FileNotFoundError:
            pass
        return p.resolve()
    except (OSError, RuntimeError) as exc:
        raise ParityValidationError(f"{label} invalid path {p}: {exc}") from exc


def _exec_file_path(raw_p: pathlib.Path, label: str) -> pathlib.Path:
    if raw_p.name in ("", ".", ".."):
        raise ParityValidationError(f"{label} points to a directory: {raw_p}")
    return _safe_resolve(raw_p.parent, label) / raw_p.name


def _validate_output_plan(
    input_paths: list[pathlib.Path],
    file_outputs: list[tuple[str, pathlib.Path]],
    dir_outputs: list[tuple[str, pathlib.Path]],
) -> tuple[dict[tuple[str, pathlib.Path], pathlib.Path], dict[tuple[str, pathlib.Path], pathlib.Path]]:
    file_res: set[pathlib.Path] = set(); file_ino: set[tuple[int, int]] = set(); req_dirs: set[pathlib.Path] = set()
    exec_files: dict[tuple[str, pathlib.Path], pathlib.Path] = {}; exec_dirs: dict[tuple[str, pathlib.Path], pathlib.Path] = {}
    for p in input_paths:
        res = _safe_resolve(p, "input"); file_res.add(res)
        try:
            st = res.stat(); file_ino.add((st.st_dev, st.st_ino))
        except OSError:
            pass
    for label, raw_p in file_outputs:
        exec_p = _exec_file_path(raw_p, label); res = _safe_resolve(exec_p, label)
        if res in file_res or exec_p in file_res:
            raise ParityValidationError(f"{label} collides with protected input/output path: {raw_p}")
        if res.is_dir() or exec_p.is_dir():
            raise ParityValidationError(f"{label} points to a directory: {raw_p}")
        if exec_p.exists():
            st = exec_p.stat()
            if (st.st_dev, st.st_ino) in file_ino:
                raise ParityValidationError(f"{label} collides with protected inode: {raw_p}")
            file_ino.add((st.st_dev, st.st_ino))
        file_res.update((exec_p, res)); exec_files[(label, raw_p)] = exec_p
        req_dirs.add(exec_p.parent); req_dirs.update(exec_p.parent.parents); req_dirs.update(res.parents)
    for label, raw_d in dir_outputs:
        d_entry = (_safe_resolve(raw_d.parent, label) / raw_d.name) if raw_d.name not in ("", ".", "..") else raw_d
        exec_d = _safe_resolve(raw_d, label)
        if (exec_d.exists() and not exec_d.is_dir()) or (d_entry.is_symlink() and not d_entry.exists()):
            raise ParityValidationError(f"{label} is not a usable directory: {raw_d}")
        req_dirs.add(exec_d); req_dirs.update(exec_d.parents); exec_dirs[(label, raw_d)] = exec_d
    for label, raw_p in (*file_outputs, *dir_outputs):
        for anc in raw_p.parents:
            anc_e = (_safe_resolve(anc.parent, label) / anc.name) if anc.name not in ("", ".", "..") else anc
            if anc_e.is_symlink() and not anc_e.exists():
                raise ParityValidationError(f"{label} parent is a dangling symlink: {anc}")
            req_dirs.add(_safe_resolve(anc, label))
    if file_res & req_dirs:
        raise ParityValidationError(f"path role conflict (required as both file and directory): {sorted(file_res & req_dirs)[0]}")
    for d in req_dirs:
        if d.exists() and (not d.is_dir() or ((st := d.stat()) and (st.st_dev, st.st_ino) in file_ino)):
            raise ParityValidationError(f"required directory conflicts with file/inode: {d}")
    return exec_files, exec_dirs


def _write_bytes_atomic(out_path: pathlib.Path, payload: bytes) -> None:
    exec_path = _exec_file_path(out_path, "output")
    exec_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: pathlib.Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=exec_path.parent, prefix=f".{exec_path.name}.", suffix=".tmp", delete=False) as tf:
            tmp_path = pathlib.Path(tf.name)
            tf.write(payload); tf.flush(); os.fsync(tf.fileno())
        os.replace(tmp_path, exec_path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _write_text_atomic(out_path: pathlib.Path, payload: str) -> None:
    _write_bytes_atomic(out_path, payload.encode("utf-8"))


def _render_diff_images(
    *, video_path: pathlib.Path | None, render_dir: pathlib.Path | None, top_k_frames: list[dict[str, Any]],
    ref: OfflineStream, got: OfflineStream, pair_by: str, pts_origin: str,
    output_plan: tuple[list[pathlib.Path], list[tuple[str, pathlib.Path]]] | None = None,
) -> dict[str, Any]:
    planned: list[tuple[dict[str, Any], OfflineFrame, OfflineFrame, pathlib.Path]] = []
    if render_dir is not None:
        ref_map, got_map = {f.presentation_index: f for f in ref.frames}, {f.presentation_index: f for f in got.frames}
        planned = [
            (item, rf, got_map[item["got_presentation_index"]], render_dir / f"diff_ref{rf.presentation_index}_got{item['got_presentation_index']}.png")
            for item in top_k_frames
            if (rf := ref_map[item["ref_presentation_index"]]).media_pts_ns is not None
        ]
    in_paths = list(output_plan[0]) if output_plan is not None else []
    file_outs = (list(output_plan[1]) if output_plan is not None else []) + [("diff_image", out_png) for _, _, _, out_png in planned]
    dir_outs = [("--render-diff-dir", render_dir)] if render_dir is not None else []
    exec_files, _ = _validate_output_plan(in_paths, file_outs, dir_outs) if (file_outs or dir_outs) else ({}, {})
    if render_dir is None:
        return {"status": "disabled", "reason": None, "rendered": []}
    if video_path is None or not video_path.is_file():
        return {"status": "skipped", "reason": "missing --video file", "rendered": []}
    if shutil.which("ffmpeg") is None:
        return {"status": "skipped", "reason": "ffmpeg not available in PATH", "rendered": []}
    try:
        pil_img, pil_draw = importlib.import_module("PIL.Image"), importlib.import_module("PIL.ImageDraw")
    except ImportError:
        return {"status": "skipped", "reason": "PIL (Pillow) not installed", "rendered": []}
    if pair_by != "pts" or pts_origin != "absolute" or ref.pts_source != "media_pts" or got.pts_source != "media_pts":
        return {"status": "skipped", "reason": "original media_pts not verifiable in current mode", "rendered": []}
    ref_pts_c = Counter(f.media_pts_ns for f in ref.frames if f.media_pts_ns is not None)
    got_pts_c = Counter(f.media_pts_ns for f in got.frames if f.media_pts_ns is not None)
    rendered: list[str] = []; skipped_dup = 0
    for item, rf, gf, raw_png in planned:
        assert rf.media_pts_ns is not None
        if ref_pts_c[rf.media_pts_ns] > 1 or (gf.media_pts_ns is not None and got_pts_c[gf.media_pts_ns] > 1):
            skipped_dup += 1
            continue
        out_png = exec_files[("diff_image", raw_png)]
        cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-copyts", "-i", str(video_path), "-ss", f"{rf.media_pts_ns / 1e9:.6f}", "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "pipe:1"]
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=30)
        except subprocess.TimeoutExpired:
            continue
        if proc.returncode != 0 or not proc.stdout:
            continue
        try:
            with pil_img.open(io.BytesIO(proc.stdout)) as img:
                rgb = img.convert("RGB"); draw, (w, h) = pil_draw.Draw(rgb), rgb.size
                for dets, color in ((rf.detections, (0, 255, 0)), (gf.detections, (255, 0, 0))):
                    for d in dets:
                        draw.rectangle([d.box[0] * w, d.box[1] * h, d.box[2] * w, d.box[3] * h], outline=color, width=2)
                buf = io.BytesIO(); rgb.save(buf, format="PNG")
        except Exception:
            continue
        _write_bytes_atomic(out_png, buf.getvalue())
        item["diff_image"] = str(out_png); rendered.append(str(out_png))
    if not rendered and skipped_dup:
        return {"status": "skipped", "reason": "duplicate media_pts_ns ambiguous for timestamp seek", "rendered": []}
    if not rendered and top_k_frames:
        return {"status": "skipped", "reason": "ffmpeg failed to extract frames", "rendered": []}
    return {"status": "rendered", "reason": (f"skipped {skipped_dup} frame(s) with duplicate media_pts_ns" if skipped_dup else None), "rendered": rendered}


def _compute_metrics(ref: OfflineStream, got: OfflineStream, pairs: list[tuple[int, int]], match_iou: float, top_k: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    abs_d, sgn_d, ious, sc_d, kpt_means, kpt_pts = [], [], [], [], [], []
    sp_tot = sp_same = 0; rows: list[dict[str, Any]] = []
    for ri, gi in pairs:
        rf, gf = ref.frames[ri], got.frames[gi]
        rd, gd = rf.detections, gf.detections
        signed = len(gd) - len(rd); abs_d.append(abs(signed)); sgn_d.append(signed)
        sp = _greedy_match(rd, gd, match_iou, class_aware=False)
        sp_tot += len(sp); sp_same += sum(1 for _, i, j in sp if rd[i].class_id == gd[j].class_id)
        sc = _greedy_match(rd, gd, match_iou, class_aware=True)
        f_ious = [ov for ov, _, _ in sc]; ious.extend(f_ious)
        for _, i, j in sc:
            sc_d.append(abs(gd[j].score - rd[i].score))
            rk, gk = rd[i].keypoints, gd[j].keypoints
            if rk and gk and len(rk) == len(gk):
                pts = [math.hypot(rx - gx, ry - gy) for (rx, ry, _), (gx, gy, _) in zip(rk, gk)]
                kpt_pts.extend(pts); kpt_means.append(sum(pts) / float(len(pts)))
        rows.append({
            "ref_presentation_index": rf.presentation_index, "got_presentation_index": gf.presentation_index,
            "ref_pts_ns": rf.media_pts_ns, "got_pts_ns": gf.media_pts_ns,
            "delta_pts_ns": (gf.media_pts_ns - rf.media_pts_ns) if (rf.media_pts_ns is not None and gf.media_pts_ns is not None) else None,
            "ref_count": len(rd), "got_count": len(gd), "abs_count_diff": abs(signed), "signed_count_diff": signed,
            "single_sided_empty": bool(rd) != bool(gd), "matched_same_class": len(sc),
            "unmatched_total": (len(rd) - len(sc)) + (len(gd) - len(sc)), "min_iou": min(f_ious) if f_ious else None, "diff_image": None,
        })
    rows.sort(key=lambda r: (-int(r["single_sided_empty"]), -r["unmatched_total"], r["min_iou"] if r["min_iou"] is not None else float("inf"), -r["abs_count_diff"], r["ref_presentation_index"]))
    metrics = {
        "abs_count_diff": {"mean": sum(abs_d) / len(abs_d), "p95": _percentile([float(x) for x in abs_d], 0.95), "max": max(abs_d), "exact_match_rate": sum(x == 0 for x in abs_d) / len(abs_d)} if abs_d else {"mean": None, "p95": None, "max": None, "exact_match_rate": None},
        "signed_count_diff": {"mean": sum(sgn_d) / len(sgn_d), "min": min(sgn_d), "max": max(sgn_d)} if sgn_d else {"mean": None, "min": None, "max": None},
        "class_agreement_rate": (sp_same / float(sp_tot)) if sp_tot > 0 else None,
        "spatial_matches": sp_tot, "spatial_same_class": sp_same, "same_class_matches": len(ious),
        "iou": {"p50": _percentile(ious, 0.50), "p10": _percentile(ious, 0.10), "min": min(ious), "mean": sum(ious) / len(ious)} if ious else {"p50": None, "p10": None, "min": None, "mean": None},
        "score_mae": (sum(sc_d) / len(sc_d)) if sc_d else None, "score_max_diff": max(sc_d) if sc_d else None,
        "keypoints": {"pairs_with_keypoints": len(kpt_means), "mean_l2": sum(kpt_pts) / len(kpt_pts), "p95_l2": _percentile(kpt_pts, 0.95), "max_l2": max(kpt_pts), "pair_mean_l2": sum(kpt_means) / len(kpt_means)} if kpt_means else None,
    }
    return metrics, rows[:top_k]


def _eval_gates(
    ref: OfflineStream, got: OfflineStream, metrics: dict[str, Any], paired_n: int, pair_rate: float,
    *, pair_by: str, pts_origin: str, allow_origin_shift: bool, allow_sparse: bool, allow_synthesized_pts: bool,
    unauth_dup: bool, gate_iou_p10: float | None, gate_max_count_diff: int | None,
    gate_class_agree: float | None, gate_score_mae: float | None, allow_empty_gate: bool,
) -> tuple[bool, list[dict[str, Any]], list[str], bool, list[str]]:
    q_checks: list[dict[str, Any]] = []; q_fail: list[str] = []
    for name, thr, actual, op in (("iou_p10", gate_iou_p10, metrics["iou"]["p10"], ">="), ("max_count_diff", gate_max_count_diff, metrics["abs_count_diff"]["max"], "<="), ("class_agreement_rate", gate_class_agree, metrics["class_agreement_rate"], ">="), ("score_mae", gate_score_mae, metrics["score_mae"], "<=")):
        if thr is None:
            continue
        if actual is None:
            q_checks.append({"gate": name, "threshold": thr, "actual": None, "status": "exempt_empty" if allow_empty_gate else "fail"})
            if not allow_empty_gate:
                q_fail.append(f"{name}: metric is null")
            continue
        ok = (actual >= thr) if op == ">=" else (actual <= thr)
        q_checks.append({"gate": name, "threshold": thr, "actual": actual, "status": "pass" if ok else "fail"})
        if not ok:
            q_fail.append(f"{name}: actual={actual} failed {op} {thr}")
    a_fail = [
        reason for cond, reason in (
            (pair_by != "pts", f"diagnostic_pair_by_{pair_by}"), (pts_origin != "absolute", f"diagnostic_pts_origin_{pts_origin}"),
            (allow_origin_shift, "diagnostic_allow_origin_shift"), (allow_sparse, "diagnostic_allow_sparse"),
            (allow_synthesized_pts, "diagnostic_allow_synthesized_pts"),
            (paired_n != len(ref.frames) or paired_n != len(got.frames), f"frame_pair_rate_below_1 ({pair_rate:.6f})"),
            (ref.pts_source != "media_pts", f"ref_pts_source_not_media_pts ({ref.pts_source})"),
            (got.pts_source != "media_pts", f"got_pts_source_not_media_pts ({got.pts_source})"),
            (ref.frame_completeness not in STRICT_COMPLETENESS, f"ref_completeness_not_strict ({ref.frame_completeness})"),
            (got.frame_completeness not in STRICT_COMPLETENESS, f"got_completeness_not_strict ({got.frame_completeness})"),
            (unauth_dup, "unauthorized_duplicate_pts"),
        )
        if cond
    ]
    return not q_fail, q_checks, q_fail, not a_fail, a_fail


def compare_streams(
    ref: OfflineStream, got: OfflineStream, *,
    pair_by: str = "pts", pts_origin: str = "absolute", pts_tol_ns: int = 0, duplicate_pts: str = "fail",
    allow_origin_shift: bool = False, allow_sparse: bool = False, allow_synthesized_pts: bool = False,
    diagnostic_exit_zero: bool = False, match_iou: float = 0.5, gate_iou_p10: float | None = None,
    gate_max_count_diff: int | None = None, gate_class_agree: float | None = None,
    gate_score_mae: float | None = None, allow_empty_gate: bool = False, top_k: int = 10,
    gt_data: GtDataset | None = None, video_path: pathlib.Path | None = None, render_diff_dir: pathlib.Path | None = None,
    output_plan: tuple[list[pathlib.Path], list[tuple[str, pathlib.Path]]] | None = None,
) -> tuple[int, dict[str, Any]]:
    if pair_by not in ("pts", "index") or pts_origin not in ("absolute", "first") or duplicate_pts not in ("fail", "rank"):
        raise ParityValidationError("invalid pair_by/pts_origin/duplicate_pts")
    pts_tol_ns = _parse_int(pts_tol_ns, "--pts-tol-ns", min_val=0, max_val=MAX_INT64)
    match_iou = _parse_float(match_iou, "--match-iou", min_val=0.0, max_val=1.0)
    if match_iou <= 0.0:
        raise ParityValidationError("--match-iou must be > 0 and <= 1")
    top_k = _parse_int(top_k, "--top-k", min_val=0)
    gate_iou_p10 = _parse_float(gate_iou_p10, "--gate-iou-p10", min_val=0.0, max_val=1.0) if gate_iou_p10 is not None else None
    gate_max_count_diff = _parse_int(gate_max_count_diff, "--gate-max-count-diff", min_val=0) if gate_max_count_diff is not None else None
    gate_class_agree = _parse_float(gate_class_agree, "--gate-class-agree", min_val=0.0, max_val=1.0) if gate_class_agree is not None else None
    gate_score_mae = _parse_float(gate_score_mae, "--gate-score-mae", min_val=0.0) if gate_score_mae is not None else None
    if (ref.src_w, ref.src_h) != (got.src_w, got.src_h):
        raise ParityValidationError(f"source dims differ: ref={ref.src_w}x{ref.src_h} vs got={got.src_w}x{got.src_h}")
    for side_name, st in (("ref", ref), ("got", got)):
        if any(f.presentation_index != i for i, f in enumerate(st.frames)):
            if st.frame_completeness != "unverified_sparse":
                raise ParityValidationError(f"{side_name}: non-sparse stream has non-contiguous presentation_index")
            if not allow_sparse:
                raise ParityValidationError(f"{side_name}: gapped presentation_index requires --allow-sparse")

    def _has_dup_nonnull(frames: tuple[OfflineFrame, ...]) -> bool:
        prev: int | None = None
        for f in frames:
            if f.media_pts_ns is not None:
                if prev is not None and f.media_pts_ns == prev:
                    return True
                prev = f.media_pts_ns
        return False

    has_dup_pre = _has_dup_nonnull(ref.frames) or _has_dup_nonnull(got.frames)
    if has_dup_pre and pts_tol_ns > 0:
        raise ParityValidationError("duplicate PTS present with tol > 0: ambiguous pairing rejected")

    if pair_by == "index":
        got_by_idx = {f.presentation_index: j for j, f in enumerate(got.frames)}
        pairs = [(i, got_by_idx[f.presentation_index]) for i, f in enumerate(ref.frames) if f.presentation_index in got_by_idx]
        has_dup, unauth_dup = has_dup_pre, (has_dup_pre and duplicate_pts != "rank")
    else:
        if any(f.media_pts_ns is None or f.media_pts_ns < 0 for f in ref.frames) or any(f.media_pts_ns is None or f.media_pts_ns < 0 for f in got.frames):
            raise ParityValidationError("--pair-by pts requires non-null non-negative media_pts_ns")
        r_pts = [int(f.media_pts_ns) for f in ref.frames if f.media_pts_ns is not None]
        g_pts = [int(f.media_pts_ns) for f in got.frames if f.media_pts_ns is not None]
        if pts_origin == "first":
            r_pts, g_pts = [p - r_pts[0] for p in r_pts], [p - g_pts[0] for p in g_pts]
        pairs, has_dup, unauth_dup = pair_pts_sequences(r_pts, g_pts, pts_tol_ns, duplicate_pts)

    pair_rate = len(pairs) / float(max(len(ref.frames), len(got.frames)))
    metrics, top_k_frames = _compute_metrics(ref, got, pairs, match_iou, top_k)
    q_pass, q_checks, q_fail, a_pass, a_fail = _eval_gates(
        ref, got, metrics, len(pairs), pair_rate, pair_by=pair_by, pts_origin=pts_origin,
        allow_origin_shift=allow_origin_shift, allow_sparse=allow_sparse, allow_synthesized_pts=allow_synthesized_pts,
        unauth_dup=unauth_dup, gate_iou_p10=gate_iou_p10, gate_max_count_diff=gate_max_count_diff,
        gate_class_agree=gate_class_agree, gate_score_mae=gate_score_mae, allow_empty_gate=allow_empty_gate,
    )
    gt_metrics = None
    if gt_data is not None:
        rm, gm = evaluate_coco_map(ref, gt_data), evaluate_coco_map(got, gt_data)
        gt_metrics = {
            "key_mode": gt_data.key_mode, "valid_classes": rm["valid_classes"], "gt_frame_count": len(gt_data.frames),
            "ref": rm, "got": gm,
            "delta_map50": (gm["map50"] - rm["map50"]) if (gm["map50"] is not None and rm["map50"] is not None) else None,
            "delta_map50_95": (gm["map50_95"] - rm["map50_95"]) if (gm["map50_95"] is not None and rm["map50_95"] is not None) else None,
        }
    diff_render = _render_diff_images(video_path=video_path, render_dir=render_diff_dir, top_k_frames=top_k_frames, ref=ref, got=got, pair_by=pair_by, pts_origin=pts_origin, output_plan=output_plan)
    exit_code = 1 if not q_pass else (0 if (a_pass or diagnostic_exit_zero) else 1)
    strict_verified = bool(q_pass and a_pass)
    smeta = lambda s: {"stream_id": s.stream_id, "stream_epoch": s.stream_epoch, "src_w": s.src_w, "src_h": s.src_h, "total_frames": len(s.frames), "frame_completeness": s.frame_completeness, "pts_source": s.pts_source}
    return exit_code, {
        "schema": "vb.parity-report/1", "exit_code": exit_code, "strict_verified": strict_verified, "alignment_pass": a_pass,
        "quality_gates_pass": q_pass, "diagnostic_exit_zero": diagnostic_exit_zero,
        "config": {"pair_by": pair_by, "pts_origin": pts_origin, "pts_tol_ns": pts_tol_ns, "duplicate_pts": duplicate_pts, "match_iou": match_iou},
        "streams": {"ref": smeta(ref), "got": smeta(got)},
        "alignment": {"paired_frames": len(pairs), "ref_frames": len(ref.frames), "got_frames": len(got.frames), "frame_pair_rate": pair_rate, "has_duplicate_pts": has_dup, "unauthorized_duplicate_pts": unauth_dup, "failures": a_fail},
        "metrics": metrics, "quality_gates": {"pass": q_pass, "checks": q_checks, "failures": q_fail},
        "gt_metrics": gt_metrics, "top_k_frames": top_k_frames, "diff_render": diff_render,
    }


def _fmt_opt(val: float | int | None, digits: int = 4) -> str:
    return "null" if val is None else (str(val) if isinstance(val, int) else f"{val:.{digits}f}")


def format_markdown(report: dict[str, Any]) -> str:
    al, m = report["alignment"], report["metrics"]
    lines = [
        "# VB Offline Parity Report", "",
        f"- **Exit code**: `{report['exit_code']}` | **Strict**: `{report['strict_verified']}` | **Alignment**: `{report['alignment_pass']}` | **Quality**: `{report['quality_gates_pass']}`",
        f"- **Frame pair rate**: `{al['paired_frames']}/{max(al['ref_frames'], al['got_frames'])}` (`{al['frame_pair_rate']:.4f}`)", "",
        "| Metric | Value |", "|---|---|",
        f"| abs_count_diff (mean/p95/max/exact) | {_fmt_opt(m['abs_count_diff']['mean'])} / {_fmt_opt(m['abs_count_diff']['p95'])} / {_fmt_opt(m['abs_count_diff']['max'])} / {_fmt_opt(m['abs_count_diff']['exact_match_rate'])} |",
        f"| signed_count_diff (mean/min/max) | {_fmt_opt(m['signed_count_diff']['mean'])} / {_fmt_opt(m['signed_count_diff']['min'])} / {_fmt_opt(m['signed_count_diff']['max'])} |",
        f"| class_agreement_rate | {_fmt_opt(m['class_agreement_rate'])} ({m['spatial_same_class']}/{m['spatial_matches']}) |",
        f"| IoU (p50/p10/min/mean) | {_fmt_opt(m['iou']['p50'])} / {_fmt_opt(m['iou']['p10'])} / {_fmt_opt(m['iou']['min'])} / {_fmt_opt(m['iou']['mean'])} |",
        f"| score_mae / score_max_diff | {_fmt_opt(m['score_mae'])} / {_fmt_opt(m['score_max_diff'])} |",
    ]
    if report["gt_metrics"] is not None:
        gt = report["gt_metrics"]
        lines.extend(["", "## GT COCO mAP", "", "| Side | mAP@0.5 | mAP@0.5:0.95 |", "|---|---|---|",
                      f"| ref | {_fmt_opt(gt['ref']['map50'])} | {_fmt_opt(gt['ref']['map50_95'])} |",
                      f"| got | {_fmt_opt(gt['got']['map50'])} | {_fmt_opt(gt['got']['map50_95'])} |",
                      f"| delta | {_fmt_opt(gt['delta_map50'])} | {_fmt_opt(gt['delta_map50_95'])} |"])
    return "\n".join(lines) + "\n"


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True, type=pathlib.Path)
    ap.add_argument("--got", required=True, type=pathlib.Path)
    ap.add_argument("--stream-id"); ap.add_argument("--stream-epoch", type=int)
    ap.add_argument("--pair-by", choices=("pts", "index"), default="pts")
    ap.add_argument("--pts-origin", choices=("absolute", "first"))
    ap.add_argument("--pts-tol-ns", type=int); ap.add_argument("--pts-tol-ms")
    ap.add_argument("--duplicate-pts", choices=("fail", "rank"), default="fail")
    for flag in ("--allow-origin-shift", "--allow-sparse", "--allow-synthesized-pts", "--diagnostic-exit-zero", "--allow-empty-gate"):
        ap.add_argument(flag, action="store_true")
    ap.add_argument("--match-iou", type=float, default=0.5)
    for flag in ("--gate-iou-p10", "--gate-class-agree", "--gate-score-mae"):
        ap.add_argument(flag, type=float)
    ap.add_argument("--gate-max-count-diff", type=int); ap.add_argument("--top-k", type=int, default=10)
    for flag in ("--gt", "--gt-frame-map", "--gt-class-map", "--video", "--render-diff-dir", "--json-out", "--md-out"):
        ap.add_argument(flag, type=pathlib.Path)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.pts_tol_ns is not None and args.pts_tol_ms is not None:
            raise ParityValidationError("cannot specify both --pts-tol-ns and --pts-tol-ms")
        if args.gt is None and (args.gt_frame_map is not None or args.gt_class_map is not None):
            raise ParityValidationError("--gt-frame-map / --gt-class-map require --gt")
        tol_ns = _parse_tol_ms_to_ns(args.pts_tol_ms) if args.pts_tol_ms is not None else (_parse_int(args.pts_tol_ns, "--pts-tol-ns", min_val=0, max_val=MAX_INT64) if args.pts_tol_ns is not None else 0)
        eff_origin = args.pts_origin if args.pts_origin is not None else ("first" if args.allow_origin_shift else "absolute")
        ref = load_offline_stream(args.ref, "ref", args.stream_id, args.stream_epoch, allow_sparse=args.allow_sparse)
        got = load_offline_stream(args.got, "got", args.stream_id, args.stream_epoch, allow_sparse=args.allow_sparse)
        gt_data = load_gt(args.gt, args.gt_frame_map, args.gt_class_map, ref.src_w, ref.src_h) if args.gt is not None else None
        in_paths = [p for p in (args.ref, args.got, args.gt, args.gt_frame_map, args.gt_class_map, args.video) if p is not None]
        rep_outs = [(lbl, p) for lbl, p in (("--json-out", args.json_out), ("--md-out", args.md_out)) if p is not None]
        exit_code, report = compare_streams(
            ref, got, pair_by=args.pair_by, pts_origin=eff_origin, pts_tol_ns=tol_ns, duplicate_pts=args.duplicate_pts,
            allow_origin_shift=args.allow_origin_shift, allow_sparse=args.allow_sparse,
            allow_synthesized_pts=args.allow_synthesized_pts, diagnostic_exit_zero=args.diagnostic_exit_zero,
            match_iou=args.match_iou, gate_iou_p10=args.gate_iou_p10, gate_max_count_diff=args.gate_max_count_diff,
            gate_class_agree=args.gate_class_agree, gate_score_mae=args.gate_score_mae,
            allow_empty_gate=args.allow_empty_gate, top_k=args.top_k, gt_data=gt_data,
            video_path=args.video, render_diff_dir=args.render_diff_dir, output_plan=(in_paths, rep_outs),
        )
        if args.json_out is not None:
            _write_text_atomic(args.json_out, json.dumps(report, indent=2, allow_nan=False) + "\n")
        if args.md_out is not None:
            _write_text_atomic(args.md_out, format_markdown(report))
    except (ParityValidationError, OSError, ValueError, OverflowError) as exc:
        print(f"vb_parity: error: {exc}", file=sys.stderr)
        return 2
    al, m = report["alignment"], report["metrics"]
    print(f"vb_parity: {'PASS' if exit_code == 0 else 'FAIL'} exit={exit_code} strict={report['strict_verified']} paired={al['paired_frames']}/{max(al['ref_frames'], al['got_frames'])} iou_p10={_fmt_opt(m['iou']['p10'])} class_agree={_fmt_opt(m['class_agreement_rate'])}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
