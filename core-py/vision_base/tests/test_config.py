"""Config loading/validation tests (M1.2).

- every invalid fixture raises ConfigError whose message contains the field path
- every valid fixture loads and also passes the JSON Schema
- runtime_config output has no `streams` key
"""
from __future__ import annotations

import json
import os
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import jsonschema

from vision_base.config import BaseConfig, ConfigError, load, runtime_config
from vision_base.runtime_client import RuntimeClient, RuntimeGone

FIXTURES = pathlib.Path(__file__).resolve().parents[3] / "contracts" / "fixtures" / "vb"
SCHEMA_PATH = FIXTURES.parent.parent / "vb-config.schema.json"
SCHEMA = json.loads(SCHEMA_PATH.read_text())


def test_top_stage2_reaches_native_config_without_aliasing(tmp_path):
    raw = json.loads((FIXTURES / "config_valid/full.json").read_text())
    raw["stage2"] = {"model_path": "/models/rec.onnx", "input_hw": [32, 96],
                     "charset": ["", "A", "B"], "backend": "cpu", "roi": None}
    jsonschema.validate(raw, SCHEMA)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw))
    cfg = load(str(path))
    native = runtime_config(cfg, 0)
    assert native["stage2"] == raw["stage2"]
    native["stage2"]["charset"].append("C")
    assert cfg.stage2["charset"] == ["", "A", "B"]


def test_top_stage2_rejects_unknown_field_in_python_and_schema(tmp_path):
    raw = json.loads((FIXTURES / "config_valid/full.json").read_text())
    raw["stage2"] = {"model_path": "/models/rec.onnx", "input_hw": [32, 96],
                     "charset": ["", "A"], "unexpected": 1}
    with pytest.raises(jsonschema.ValidationError, match="additionalProperties"):
        jsonschema.validate(raw, SCHEMA)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(ConfigError, match=r"stage2\.unexpected: unknown stage2 key"):
        load(str(path))


def test_native_stage2_rejects_unknown_field_at_startup(tmp_path):
    binary = os.environ.get("VB_STAGE2_RUNTIME_BIN")
    if not binary:
        pytest.skip("VB_STAGE2_RUNTIME_BIN must select a native runtime build")
    path = tmp_path / "native-config.json"
    path.write_text(json.dumps({
        "backend": {"name": "synthetic"},
        "stage2": {"model_path": "/does/not/exist.onnx", "input_hw": [2, 2],
                   "charset": ["", "A"], "unexpected": 1},
    }))
    client = RuntimeClient(
        [binary, "--ipc-fd", "{fd}"], str(path),
        on_frame=lambda *args: None, on_event=lambda *args: None,
        on_stats=lambda *args: None, on_state=lambda *args: None,
        on_exit=lambda *args: None,
    )
    try:
        with pytest.raises(RuntimeGone):
            client.start()
        assert client.proc is not None and client.proc.poll() is not None
    finally:
        client.stop()


@pytest.mark.parametrize("field,value", [
    ("input_hw", [True, 96]), ("input_hw", [32, 2**64-1]),
    ("charset", ["<blank>", "A"]), ("color", "gray"), ("backend", "auto"),
    ("decoder", "beam"), ("pad_char", 1), ("prob_output", "true"),
    ("fallback_cpu", 1), ("roi", [0, 0, 1, 1]), ("classes", [2**64-1]),
    ("scale", float("nan")), ("mean", [0, float("inf"), 0]),
    ("min_gap_s", -1), ("max_per_track", 65), ("max_crops_per_frame", 17),
])
def test_top_stage2_rejects_invalid_fields(tmp_path, field, value):
    raw = json.loads((FIXTURES / "config_valid/full.json").read_text())
    raw["stage2"] = {"model_path": "/models/rec.onnx", "input_hw": [32, 96],
                     "charset": ["", "A"], field: value}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(ConfigError, match="stage2"):
        load(str(path))


def test_top_stage2_slot_argmax_accepts_nonempty_charset0_and_prob_output(tmp_path):
    raw = json.loads((FIXTURES / "config_valid/full.json").read_text())
    raw["stage2"] = {
        "model_path": "/models/cct_s_v2_global.onnx",
        "input_hw": [64, 128],
        "charset": list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_"),
        "ctc_layout": "tc",
        "decoder": "slot_argmax",
        "pad_char": "_",
        "prob_output": True,
        "roi": None,
    }
    jsonschema.validate(raw, SCHEMA)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw))
    cfg = load(str(path))
    native = runtime_config(cfg, 0)
    assert native["stage2"]["decoder"] == "slot_argmax"
    assert native["stage2"]["pad_char"] == "_"
    assert native["stage2"]["prob_output"] is True
    assert native["stage2"]["charset"][0] == "0"

    # pad_char absent from charset must be rejected for slot_argmax
    raw["stage2"]["pad_char"] = "#"
    path.write_text(json.dumps(raw))
    with pytest.raises(ConfigError, match=r"stage2\.pad_char"):
        load(str(path))


@pytest.mark.parametrize("value", [True, float("nan"), float("inf"), -1.0])
def test_stream_max_fps_requires_finite_nonnegative_number(tmp_path, value):
    raw = json.loads((FIXTURES / "config_valid/full.json").read_text())
    raw["streams"] = [{"stream_id": "cam", "url": "synthetic://0",
                        "options": {"max_fps": value}}]
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw, allow_nan=True))
    with pytest.raises(ConfigError, match=r"streams\[0\]\.options\.max_fps"):
        load(str(path))


@pytest.mark.parametrize("roi", [[0.0, 0.0, float("nan"), 1.0],
                                 [0.0, float("inf"), 1.0, 1.0]])
def test_stream_roi_crop_requires_finite_coordinates(tmp_path, roi):
    raw = json.loads((FIXTURES / "config_valid/full.json").read_text())
    raw["streams"] = [{"stream_id": "cam", "url": "synthetic://0",
                        "options": {"roi_crop": roi}}]
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw, allow_nan=True))
    with pytest.raises(ConfigError, match=r"streams\[0\]\.options\.roi_crop"):
        load(str(path))


@pytest.mark.parametrize("options", [None, [], "bad", 1])
def test_stream_options_must_be_object(tmp_path, options):
    raw = json.loads((FIXTURES / "config_valid/full.json").read_text())
    raw["streams"] = [{"stream_id": "cam", "url": "synthetic://0",
                        "options": options}]
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(ConfigError, match=r"streams\[0\]\.options"):
        load(str(path))

# expected field path per invalid fixture (message must contain it)
INVALID_EXPECTED_PATH = {
    "missing_required.json": "mqtt.host",
    "bad_stream_id.json": "streams[0].stream_id",
    "dup_stream_id.json": "streams[1].stream_id",
    "threshold_range.json": "backend.score_threshold",
    "bad_workers.json": "runtime.workers",
    "unknown_key.json": "verbosity",
    "bad_transport.json": "streams[0].transport",
    "relative_binary.json": "native.binary",
    "bad_plugin.json": "analyzers.plugins[0]",
    "bad_anchor.json": "tracker.anchor",
    "bad_roi_crop.json": "streams[0].options.roi_crop",
    "bad_max_fps.json": "streams[0].options.max_fps",
    "missing_topic_root.json": "mqtt.topic_root",
    "workers_capacity.json": "runtime.workers",
    "bad_decoder_type.json": "backend.decoder",
    "classify_with_tracker.json": "backend.decoder",
    "ctc_primary.json": "backend.decoder",
}


def test_all_invalid_fixtures_raise_config_error():
    invalid_dir = FIXTURES / "config_invalid"
    files = sorted(p.name for p in invalid_dir.glob("*.json"))
    assert set(files) == set(INVALID_EXPECTED_PATH), files
    for name, field_path in INVALID_EXPECTED_PATH.items():
        with pytest.raises(ConfigError) as excinfo:
            load(str(invalid_dir / name))
        assert field_path in str(excinfo.value), (name, str(excinfo.value))


def test_valid_fixtures_load_and_pass_schema():
    for path in sorted((FIXTURES / "config_valid").glob("*.json")):
        raw = json.loads(path.read_text())
        jsonschema.validate(instance=raw, schema=SCHEMA)
        cfg = load(str(path))
        assert isinstance(cfg, BaseConfig)
        assert cfg.device_id


def test_runtime_config_has_no_streams():
    cfg = load(str(FIXTURES / "config_valid" / "full.json"))
    rt = runtime_config(cfg, 0)
    assert "streams" not in rt
    # §6.9 rule 4 content
    assert rt["backend"] == cfg.backend
    assert rt["contexts_per_worker"] == cfg.runtime["contexts_per_worker"]
    assert rt["tracker"] == cfg.tracker
    assert rt["analyzers"] == {"plugins": []}
    assert rt["snapshot_ring"] == 2
    assert rt["open_timeout_s"] == 8.0
    rt1 = runtime_config(cfg, 1)
    assert "streams" not in rt1
    with pytest.raises(ConfigError):
        runtime_config(cfg, -1)




@pytest.mark.parametrize("name", ["stage2", "text_vote"])
def test_stage2_analyzers_are_accepted_at_load(tmp_path, name):
    raw = json.loads((FIXTURES / "config_valid/full.json").read_text())
    raw["streams"] = [{"stream_id": "cam", "url": "synthetic://0",
                        "options": {"analyzers": [{"name": name, "config": {}}]}}]
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw))
    load(str(path))


def test_builtin_analyzers_match_native_create_analyzer():
    from vision_base.config import BUILTIN_ANALYZERS, STREAM_SPECIAL_ANALYZERS
    src = (FIXTURES.parents[2] / "core-cpp/vb/src/analyzers/plugin_loader.cpp")
    import re
    body = src.read_text().split("create_analyzer(", 1)[1].split("\n}", 1)[0]
    native = set(re.findall(r'name == "([a-z_]+)"', body))
    assert native == set(BUILTIN_ANALYZERS)
    assert STREAM_SPECIAL_ANALYZERS == frozenset({"stage2"})


@pytest.mark.parametrize("section,key,value,expected", [
    ("backend", "nms_threshold", 0.5, "0.5 is not supported by this vb-runtime (only 0.45)"),
    ("native", "jpeg_quality", 90, "90 is not supported by this vb-runtime (only 85)"),
])
def test_unsupported_non_default_value_is_rejected(tmp_path, section, key, value, expected):
    raw = json.loads((FIXTURES / "config_valid/full.json").read_text())
    raw.setdefault(section, {})[key] = value
    jsonschema.validate(instance=raw, schema=SCHEMA)   # valid vb.config/1 ...
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(ConfigError) as ei:              # ... but not runnable here
        load(str(path))
    assert str(ei.value) == f"{section}.{key}: {expected}"


@pytest.mark.parametrize("backend,align,ok", [
    ("cpu", "top_left", True), ("rknn", "top_left", True),
    ("trt", "top_left", True), ("trt", "center", True),
    ("synthetic", "top_left", True), ("synthetic", "center", True),
    ("hailo", "center", True), ("hailo", "top_left", False)])
def test_align_support_depends_on_backend(tmp_path, backend, align, ok):
    raw = json.loads((FIXTURES / "config_valid/full.json").read_text())
    raw["backend"].update({"name": backend, "align": align})
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw))
    if ok:
        assert load(str(path)).backend["align"] == align
    else:
        with pytest.raises(ConfigError, match=rf"backend\.align: '{align}' is not "
                                              rf"supported by backend '{backend}'"):
            load(str(path))


@pytest.mark.parametrize("section,key,value", [
    ("backend", "align", "center"), ("backend", "nms_threshold", 0.45),
    ("native", "jpeg_quality", 85)])
def test_supported_default_value_is_accepted(tmp_path, section, key, value):
    raw = json.loads((FIXTURES / "config_valid/full.json").read_text())
    raw.setdefault(section, {})[key] = value
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw))
    load(str(path))

def test_runtime_config_uses_custom_open_timeout(tmp_path):
    raw = json.loads((FIXTURES / "config_valid" / "full.json").read_text())
    raw["runtime"]["open_timeout_s"] = 12.0
    path = tmp_path / "custom-timeout.json"
    path.write_text(json.dumps(raw))
    cfg = load(str(path))
    rt = runtime_config(cfg, 0)
    assert rt["open_timeout_s"] == 12.0
    assert "streams" not in rt

def _with_class_groups(tmp_path, groups, decoder_type="yolox"):
    raw = json.loads((FIXTURES / "config_valid/full.json").read_text())
    raw["backend"]["decoder"] = {"type": decoder_type, "class_groups": groups}
    if decoder_type == "classify":
        raw.setdefault("tracker", {})["enabled"] = False
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw))
    return raw, str(path)


@pytest.mark.parametrize("groups", [None, [], [[2, 5, 7]], [[2, 7], [0, 1]]])
def test_class_groups_reach_native_config(tmp_path, groups):
    raw, path = _with_class_groups(tmp_path, groups)
    jsonschema.validate(raw, SCHEMA)
    native = runtime_config(load(path), 0)
    assert native["backend"]["decoder"]["class_groups"] == groups


@pytest.mark.parametrize("groups", [
    7, [2, 7], [[2]], [[2, 2]], [[2, 7], [7, 5]], [[2, 80]], [[-1, 2]],
    [[2, 7.5]], [[2, "7"]], [[True, 2]]])
def test_class_groups_rejects_invalid(tmp_path, groups):
    _, path = _with_class_groups(tmp_path, groups)
    with pytest.raises(ConfigError, match=r"backend\.decoder\.class_groups"):
        load(path)


def test_class_groups_rejects_classify(tmp_path):
    _, path = _with_class_groups(tmp_path, [[0, 1]], "classify")
    with pytest.raises(ConfigError, match="only applies to detection decoders"):
        load(path)


def test_decoder_config_validation():
    """M1.15b: exact spec error strings for classify/ctc."""
    invalid = FIXTURES / "config_invalid"
    for name, needle in (("classify_with_tracker.json",
                          "classify decoder requires tracker.enabled=false"),
                         ("ctc_primary.json",
                          "ctc is only valid in stage2")):
        with pytest.raises(ConfigError) as excinfo:
            load(str(invalid / name))
        assert "backend.decoder" in str(excinfo.value)
        assert needle in str(excinfo.value)
    cfg = load(str(FIXTURES / "config_valid" / "decoder_yolov8.json"))
    assert cfg.backend["decoder"] == {"type": "yolov8", "num_classes": 2}


def test_load_partial_allows_missing_mqtt_app(tmp_path):
    """M1.21: partial=True skips mqtt/app requirements (§6.13.1)."""
    p = tmp_path / "embed.json"
    p.write_text(json.dumps({
        "schema": "vb.config/1", "device_id": "dev-1",
        "backend": {"name": "synthetic", "model_path": "/models/m.onnx"}}))
    cfg = load(str(p), partial=True)
    assert cfg.device_id == "dev-1"
    with pytest.raises(ConfigError) as excinfo:
        load(str(p))
    assert "mqtt" in str(excinfo.value)


def test_runtime_config_deep_copy():
    cfg = load(str(FIXTURES / "config_valid" / "full.json"))
    rt = runtime_config(cfg, 0)
    rt["backend"]["score_threshold"] = 0.9
    assert cfg.backend["score_threshold"] == 0.35


def test_runtime_config_carries_accepted_values():
    cfg = load(str(FIXTURES / "config_valid" / "full.json"))
    cfg.backend["score_threshold"] = 0.3
    cfg.runtime["reconnect_delay_s"] = 7.0
    cfg.tracker["class_aware"] = False
    rt = runtime_config(cfg, 0)
    assert rt["backend"]["score_threshold"] == 0.3
    assert rt["reconnect_delay_s"] == 7.0
    assert rt["tracker"]["class_aware"] is False


def test_streams_file_overrides_streams(tmp_path):
    cfg_raw = json.loads((FIXTURES / "config_valid" / "synthetic.json").read_text())
    streams_file = tmp_path / "streams.json"
    streams_file.write_text(json.dumps(
        [{"stream_id": "file-01", "url": "rtsp://f/1"},
         {"stream_id": "file-02", "url": "rtsp://f/2"}]))
    cfg_raw["streams_file"] = str(streams_file)
    cfg_raw["streams"] = [{"stream_id": "ignored", "url": "rtsp://x"}]
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps(cfg_raw))
    cfg = load(str(p))
    assert [s["stream_id"] for s in cfg.streams] == ["file-01", "file-02"]


def test_health_defaults_to_loopback(tmp_path):
    """Review item 20: /healthz is unauthenticated and must not be reachable
    from the network unless the configuration asks for it."""
    from vision_base.config import DEFAULTS
    assert DEFAULTS["health"]["host"] == "127.0.0.1"
    cfg = {"schema": "vb.config/1", "device_id": "d",
           "backend": {"name": "cpu", "model_path": "/m.onnx"},
           "mqtt": {"host": "127.0.0.1", "topic_root": "t"},
           "app": {"module": "vision_base.hooks:EchoApp"},
           "streams": []}
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(cfg))
    assert load(str(path)).health["host"] == "127.0.0.1"
    # an explicit host is still honoured (opt-in exposure)
    cfg["health"] = {"host": "0.0.0.0", "port": 8099}
    path.write_text(json.dumps(cfg))
    assert load(str(path)).health["host"] == "0.0.0.0"

# ------------------------------------------------- backend.input (§6.11)

FULL_FIXTURE = (pathlib.Path(__file__).resolve().parents[3] / "contracts" / "fixtures" / "vb" / "config_valid" / "full.json")


def _write_with_input(tmp_path, inp, drop=False):
    cfg = json.loads(FULL_FIXTURE.read_text(encoding="utf-8"))
    if drop:
        cfg["backend"].pop("input", None)
    else:
        cfg["backend"]["input"] = inp
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps(cfg), encoding="utf-8")
    return p


@pytest.mark.parametrize("inp", [
    {"color_order": "bgr"}, {"color_order": "rgb"},
    {"divide": 1.0}, {"divide": 255.0},
    {"color_order": "rgb", "divide": 255.0},
])
def test_backend_input_accepts_valid(tmp_path, inp):
    from vision_base.config import load
    load(str(_write_with_input(tmp_path, inp)))


@pytest.mark.parametrize("inp", [
    {"color_order": "gray"},
    {"divide": 0},
    {"divide": -1},
    {"unknown_key": 1},
])
def test_backend_input_rejects_invalid(tmp_path, inp):
    from vision_base.config import load, ConfigError
    with pytest.raises(ConfigError):
        load(str(_write_with_input(tmp_path, inp)))


def test_backend_input_absent_is_fine(tmp_path):
    """It is optional: the backend falls back to the decoder family."""
    from vision_base.config import load
    load(str(_write_with_input(tmp_path, {}, drop=True)))


def test_mqtt_control_enabled_default_and_validation(tmp_path):
    from vision_base.config import load, ConfigError
    base = json.loads(FULL_FIXTURE.read_text(encoding="utf-8"))
    base["mqtt"].pop("control_enabled", None)
    p = tmp_path / "default.json"
    p.write_text(json.dumps(base), encoding="utf-8")
    assert load(str(p)).mqtt["control_enabled"] is True

    for valid in (True, False):
        cfg = json.loads(FULL_FIXTURE.read_text(encoding="utf-8"))
        cfg["mqtt"]["control_enabled"] = valid
        pv = tmp_path / f"valid_{valid}.json"
        pv.write_text(json.dumps(cfg), encoding="utf-8")
        assert load(str(pv)).mqtt["control_enabled"] is valid

    for bad in (0, 1, "false", "true", None, []):
        cfg = json.loads(FULL_FIXTURE.read_text(encoding="utf-8"))
        cfg["mqtt"]["control_enabled"] = bad
        pb = tmp_path / f"bad_{type(bad).__name__}_{bad}.json"
        pb.write_text(json.dumps(cfg), encoding="utf-8")
        with pytest.raises(ConfigError, match="mqtt.control_enabled"):
            load(str(pb))
