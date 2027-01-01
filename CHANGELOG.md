# Changelog

The vision base is developed in
[vision-base](https://github.com/Seeed-Solution/vision-base) since 0.2.1, and its
changes are recorded in [its changelog](https://github.com/Seeed-Solution/vision-base/blob/main/CHANGELOG.md).
The base entries below are from before the move; the paths in them are now paths
in that repository.

## Unreleased

### retail_core

- `cv2_ffmpeg` source: closing it while the camera was silent crashed the process
  about 30 s later. The reader thread now owns its capture and is the only one to
  release it, and a restarted source never shares a capture with the old thread.
- A network stream that was silent for more than 5 s is reopened, and frames that
  FFmpeg had buffered before the silence are no longer returned as current video.
  Opening a stream times out after 15 s and a read after 10 s (both were 30 s,
  OpenCV's default). `stream_open_timeout_ms`, `stream_read_timeout_ms` and
  `stale_after_ms` change this, also on `NativeVideoSource`.

### Repository

- CI no longer builds and tests the copy of the vision base in this repository;
  that happens in vision-base. The copy is not maintained here any more.
- `nlohmann/json` moved from `core-cpp/vb/third_party` to `core-cpp/third_party`.

### vision-base

- **`vb::Analyzer` vtable layout (`core-cpp/vb/include/vb/analyzer.h`)**:
  moved `set_stage2_available()` and `text_vote_dedup_count()` after
  `state_json()` so existing vtable slot offsets are preserved; any C++
  consumers compiled against the intermediate layout must be recompiled.
- Native config validation now rejects unknown `backend.decoder.*` keys,
  explicit `null` values for `align`/`nms_threshold`/`jpeg_quality`, and
  non-integer `jpeg_quality` (e.g. `85.0`).
- `Runtime::add_stream_locked` enforces `open_timeout_s` before and after
  `open()` with bounded backoff, clears transient `open()` errors upon
  success before ROI handshake, and wakes in-flight sources on stop/remove.
- Added `tools/check_zero_skip.py` (exact-line exemptions, case-insensitive
  whole-word skip scanner) and wired it into CI.
- Added `mqtt.control_enabled` (boolean, default `true`) in `vb.config/1`:
  when `false`, the supervisor keeps the control session, LWT, and `status`
  publishing, but never subscribes to `cmd/control` (including across
  reconnects) and never runs `_cmd_loop`.
- TensorRT engine loading (`trt_runner.cpp`) safely strips Ultralytics 4-byte
  little-endian JSON metadata headers via `trt_plan_header.h` (rejecting raw
  NUL bytes inside the declared span, with raw plan fallback and preserved
  whole-file `model_sha256`).
- `Runtime::op_remove` splits two-phase removal (`removing` pauses new pool
  claims while keeping `source_thread` alive so a 2 s busy timeout resumes
  streaming cleanly; irreversible `stop_source` is set only after `!busy` is
  confirmed), detaches/closes/joins outside `streams_mu_` while keeping the
  index occupied until teardown completes; `HailoSource` factory preflights
  without entering `PLAYING`; `test_out` verifies `RETAIN=1` and `QoS=1` on
  initial and reconnect `R/status` publishes.
- Signal shutdown (`main.py` / `supervisor.py`) uses lock-free
  `Supervisor.request_stop()` with idempotent `finally: sup.stop()` cleanup
  and non-overlapping watchdog shard reclamation (`_reclaim_until_exited`).
- **Controlled native `file://` MP4 looping (`W1-1c`, `vision-base 0.2.0`)**:
  - `AllowDirAnchor` + Linux `O_PATH`/`O_NOFOLLOW` + `/proc/self/fd` validation
    in `file_url.{h,cpp}` gated on `VB_ALLOW_FILE_DIR`, consumed uniformly by
    CPU (`GstSource`), Hailo (`HailoSource`), RKNN (`MppSource`), and Jetson
    TRT (`NvSource`) with `appsink sync=TRUE, max-lateness=-1` and cross-loop
    monotonic `seq`.
  - Shared `DemuxBridgeCore` / `DemuxBridgeGst` 3-level-lock session controller
    with `GClosureNotify`, single-track `Idle->Linking->Linked/Failed` claim,
    null-safe close, final deadline check, and `QuarantineRegistry`.
  - `Runtime` unified `StreamRunState` single-enum state machine, full-lifecycle
    `op_remove` (`removing_indices_` + `active_removes_`), `FrameSource`
    irreversible `shutdown_requested_` latch, and `hello.caps.file_source`.
  - Python `control.py` strict remote URL authority validation (rejecting
    `file://` and raw pipelines over MQTT `cmd/control`) and `Shard._send_add`
    strict boolean `caps.file_source` gate for local `file:` URLs.

- **H.264/H.265 streams whose parameter sets exist only in the SDP**: the
  Jetson and Rockchip pipelines (RTSP, `file://` and offline) now set
  `config-interval=-1` on `h264parse`/`h265parse`, so SPS/PPS(/VPS) precede
  every IDR. Joining such a stream mid-GOP left `nvv4l2decoder` without output.

### retail_core 0.2.1

- The MPP sources (`video_mpp.py`, `native.py`) repeat the parameter sets before
  every IDR in the same way.
- **`retail_core.native.NativeVideoSource`**: newest frame at the original
  resolution (BGR), decoded by Rockchip MPP or OpenCV/FFmpeg. A lost stream is
  reopened with the same decoder; only a decoder that does not work triggers the
  fallback, and `status()` reports the decoder in use and the reason.
- `NativeVideoSource` falls back to the CPU when MPP fails to initialise. It
  used to treat that as a lost stream and reconnect forever.
- `gstreamer_mpp` moved from `backends/rknn/video_mpp.py` to
  `retail_core/video_mpp.py`, so the package can be installed without the
  top-level `backends` package. `backends.rknn` still registers it.
- Stream credentials no longer appear in logs, status or error messages of the
  Python video sources; URLs are reduced to scheme and host.
- `numpy` is now a declared dependency.
- **Entry line**: a person counts once the foot point has been on the other side
  for 0.2 s. Standing on the line, or a box cut short for a frame or two, no
  longer counts again and again, and a person hidden while crossing is still
  counted. The rule is the one `line_cross` uses, plus the 0.2 s; new tracker
  options `line_band`, `line_confirm_s` and `line_coast_s`.
- **Entry line direction in Python (Rockchip, Jetson)**: entries and exits were
  swapped compared with the C++ detectors for the same line. They now agree: with
  `ab_in: true`, crossing from the left of a->b to the right is an entry. **If you
  set an `entry_line` on Rockchip or Jetson, invert `ab_in`** to keep the numbers
  you have now.
- **Speed**: measured over 0.2 s instead of from one frame to the next, and over
  the real time when a person is missed for some frames. The peaks are gone and
  `speed_m_s` is closer to the real walking speed at every frame rate.
  `vel_alpha` is now the weight of one 0.2 s sample (default 0.5, was 0.08 per
  frame); new option `vel_sample_s`.
- Track ids, dwell states and `entry_count` without an entry line change as a
  result. Do not compare values from before and after the update.
- **Lost streams**: the Python detectors reconnect with the same decoder instead
  of exiting, so `entry_count` keeps running and Rockchip boards do not fall back
  to CPU decoding after an outage. People not seen for 15 s are forgotten
  (`max_lost_s`).

### Backend

- **"Entries Today"** showed the highest running total of the UTC day, which
  included earlier days and dropped everything before a restart. It now adds up
  the steps since local midnight and handles restarts. Set `SITE_TIMEZONE` for the
  backend (for example `Asia/Shanghai`); without it the browser's zone is used.
  Data already in InfluxDB is shown correctly too, up to the 7 days it is kept.

### Fixes

- **Tracker velocity after missed frames**: the displacement since the last
  detection was divided by one frame interval instead of the time since that
  detection. The estimate was too high by the number of missed frames, so a
  coasting track could be predicted across a line before the object got there and
  be counted again under a new id. This applies to every configuration.

- **`backend.score_threshold` now takes effect**: it was validated but never
  used, so a stream without its own threshold always ran at 0.35. The order is
  now `streams[].score_threshold`, then `backend.score_threshold`, then 0.35.
  **Behaviour change** for configurations whose `backend.score_threshold` is not
  0.35 and whose streams leave theirs null or absent. To keep the previous
  behaviour, set `backend.score_threshold` to 0.35.
- **`tracker.class_aware: false` now takes effect**: the runtime ignored the
  boolean and always matched per class. `true` (the default) is unchanged.
- **`runtime.reconnect_delay_s` now reaches the runtime** when it is started by
  `vision_base`; it always waited 1 second before. The default is still 1 second.

### Additive changes (within `vb.config/1` / 0.1.x)

- **`backend.decoder.class_groups`** (C ABI: `tracker.class_groups`): groups of
  class ids that NMS and the tracker treat as one class, so a vehicle detected as
  both car and truck is counted once. Off by default.
- **Two-stage text recognition**: the `stage2` stream analyzer crops each
  tracked detection and runs a recognition model (`cpu`, `rknn`); a top-level
  `stage2` block enables `infer_image` on a single JPEG, and `Hello` reports
  `stage2_ready`. Decoders: `ctc` (default) and `slot_argmax` (fixed slots, with
  `pad_char` and `prob_output`). `backend: "cpu"` runs recognition on ONNX
  Runtime while detection stays on the NPU.
- **`trt` backend** (NVIDIA Jetson): NVDEC source, CUDA preprocessing, TensorRT
  detection and `stage2`, `align` `center` / `top_left`.
  `docker/base-jetson.Dockerfile` packages a `vb-runtime` built on the device.
- **Built-in `text_vote` analyzer**: per-track voting and de-duplication of
  `stage2` text.
- **`backend.decoder.grid_center_activation`** (`sigmoid` / `none`) for YOLOX
  exports whose grid centers are already decoded.
- **`backend.align: "top_left"`** is accepted for the backends that implement it
  (`cpu`, `rknn`); other backends still accept only `center`.
- **`MqttLite::publish_confirmed`**: QoS 1 publish with a delivery callback.
- Streams are now added on a worker thread, so opening one source no longer
  blocks control commands for the others.
- `docker/base-rk.Dockerfile`: optional `APT_MIRROR`, `ORT_URL` and `BUILD_JOBS`
  build arguments; adds `gstreamer1.0-plugins-bad` for `h264parse`/`h265parse`.

- **Built-in `slot_coverage` analyzer**: convex-polygon parking-slot
  occupancy analyzer using the lower half of detection boxes with hysteresis,
  per-slot/global hold timers (`hold_s`, `occupied_hold_s`, `free_hold_s`),
  strict integer `classes` validation, and transactional reconfigure
  preserving matching slot state. Emits `slot_change` events
  (`slot_id`, `prev_state`, `state`, `coverage`). Registered in
  `BUILTIN_ANALYZERS`; adds convex geometry helpers to `include/vb/geom2d.h`.
- **Built-in `temporal_debounce` analyzer**: M-of-N sliding-window debouncer
  (`window_size`, `min_hits`, `min_confidence`, `cooldown_s`, optional
  `classes`, `zones`, `anchor`) emitting `debounce_active` / `debounce_clear`
  events, per-track attrs `[active, consecutive_hits, hits_in_window]`, and
  frame-level `state_json()`. Registered in `BUILTIN_ANALYZERS`.
- **`vb_config` schema**: optional `streams[].options.analyzers` array
  documented in `contracts/vb-config.schema.json` (additive only).
- **Minimal C ABI `libvb_algo_c.so`** (`include/vb/vb_c_api.h`): opaque-handle
  wrapper exposing `vb_pipe_api_version`, `vb_pipe_create`, `vb_pipe_destroy`,
  `vb_pipe_reconfigure`, `vb_pipe_step`, `vb_pipe_track_removed`, and
  `vb_pipe_last_result` with no extra dependencies on `libvb_algo.a`.

## 0.1.0

First tracked release of the unified vision base (BASE-1, M1.1–M1.26).

### Review fixes (2026-09-27)

- **Stable-surface check tightened**, `contracts/stable-surface.json`
  regenerated (217 → 650 recorded items):
  - nested schema objects are recorded recursively, so a new **required**
    field at any depth fails instead of passing as an addition; declared
    types, defaults, bounds, patterns and enums are part of the comparison,
    so a changed default now fails;
  - `vision_base.types` dataclasses (field names, annotations, defaults) and
    `classmethod` / `property` / public state fields are collected, so
    `Runtime.from_config`, `ConfigApp.wants_frames` or `StreamContext.state`
    can no longer be renamed or removed unnoticed;
  - C ABI struct member lists are compared **in order** — reordering members
    keeps the name set but moves every binary offset, so the old set
    comparison missed it.
- **`health.host` default is `127.0.0.1`** in `vb-config.schema.json`,
  matching the implementation (the endpoint is unauthenticated). Exposing it
  beyond the host now requires setting `health.host` explicitly. Recorded in
  the snapshot; the value was `0.0.0.0` in the schema text only.
- **`backend.model_sha256`** added to the config schema: optional 64
  hex-digit sha256 (either case) of the model file; a mismatch refuses to
  load.
- **`mqtt.keepalive_s` below 1 is rejected at startup** instead of being read
  as MQTT's "keepalive 0 = no keepalive". The schema says minimum 1 and the
  schema is the contract; a disabled keepalive would also drop the
  1.5×-no-inbound dead-link detection.
- **Hot-path lint** resolves import aliases and follows simple dataflow
  (`mod = "numpy"; __import__(mod)`, `import ctypes as C`, byte taint through
  assignment / slicing / `memoryview()` / `bytes`-annotated parameters) and
  flags comprehensions and index loops over a byte buffer. Its `--help` and
  docstring now state that it is a first-pass screen, not a proof; §10.5 ②③
  bound what it cannot see.
- **CI matches the production image**: the native job builds with
  `-DVB_WITH_GST=ON` (it was `OFF`, so the RTSP pipeline path the image ships
  was never compiled in CI) and sets `VB_RUNTIME_BIN`, so the native
  `test_standalone*` tests execute against the built binary instead of
  failing on a missing executable path. `tests/test_control.cpp` asserts the
  snapshot branch the build actually compiles (VBS1 record with JPEG, refusal
  without) instead of only the no-JPEG branch.
- **`vb_algo` install boundary**: only the algorithm headers are installed —
  `runtime.h` used to ship with an include of the uninstalled
  `src/dev_tensor.h`, i.e. a header that could not be compiled on its own.
  The package now also installs `vbConfigVersion.cmake`
  (`SameMinorVersion`, version read from `include/vb/runtime.h`), so an
  embedder can pin the version it was built against.

### Stable external surface (§6.14.1)

Within the same schema id / same base major, these surfaces only receive
additions (new optional fields, new keys with defaults, new optional hook
methods or parameters with defaults). Removals, renames or semantic
changes require a new schema id (`vb.*/2`) or a new base major, with one
minor of dual acceptance. CI enforces this via
`tools/vb_stable_surface.py --check` against
`contracts/stable-surface.json`.

Stable as of 0.1.0:

- **Config schema** `vb.config/1` (`contracts/vb-config.schema.json`):
  all keys and their default values.
- **Event schemas** — required fields of `vb.event/1`, `vb.frame/1`,
  `vb.status/1`, `vb.command/1`, `vb.ack/1`, plus each analyzer's event
  `type` strings and field names (`line_cross`, `count_threshold`,
  `direction`, `dwell`, `zone`, `speed`, `pose_angle`, `count`).
- **Python hook surface**: `AppHooks` method names and parameters,
  `StreamContext` public methods, `Outgoing`, the user-visible dataclasses
  in `vision_base.types`, `ConfigApp`, `vision_base.geom`,
  `vision_base.embed.Runtime`, `vision_base.mqtt` public API.
- **C ABI**: `core-cpp/vb/include/vb/vb_analyzer_abi.h`
  (`VB_ANALYZER_ABI`).

Everything else — VBR1/VBE1/VBC1/VBS1/VBT1 wire formats, control lines,
supervisor↔shard IPC, C++ headers and the `vb_algo` API, `/healthz`
fields not required by the status schema, and CLI flags beyond
`--standalone/--config/--output/--frame-every/--status-every/--version` —
is internal and may change without notice.

`vb-runtime` and `vision_base` must agree on major.minor
(`hello.runtime_version` vs `vision_base.__version__`; patch level may
differ, mismatch fails fast in `RuntimeClient.start`).
