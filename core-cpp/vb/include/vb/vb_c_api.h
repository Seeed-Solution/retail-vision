/* Minimal opaque-handle C ABI over libvb_algo (Tracker + Analyzer chain).
 *
 * Designed for ctypes / foreign-language callers (e.g. reCamera Pro).
 * - Zero exceptions cross the C boundary (allocation-free error reporting).
 * - Zero caller-freed allocations: JSON results are copied into caller buffers
 *   with exact required-length reporting on VB_C_ERR_BUFFER_TOO_SMALL (-2).
 * - Single-owner handle: caller serializes concurrent access to one vb_pipe*.
 * - Precision contract: cx, cy, w, h, score, kpts use IEEE 754 float32
 *   (matching vb::Detection); thresholds such as temporal_debounce min_confidence
 *   compare at float32 precision so decimal literals like 0.35 match 0.35f.
 * - Handle-integrity contract: validation errors happen before mutation and
 *   leave handle state intact. If an internal error (e.g. allocation failure)
 *   occurs after mutation begins, the handle is poisoned, the cached result is
 *   cleared, and subsequent calls return VB_C_ERR until vb_pipe_destroy().
 */
#ifndef VB_C_API_H
#define VB_C_API_H

#include <stddef.h>
#include <stdint.h>

#if defined(__GNUC__) || defined(__clang__)
#define VB_C_API __attribute__((visibility("default")))
#else
#define VB_C_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define VB_C_API_VERSION 1

#define VB_C_OK 0
#define VB_C_ERR -1
#define VB_C_ERR_BUFFER_TOO_SMALL -2

typedef struct vb_pipe vb_pipe;

typedef struct vb_c_det {
    uint32_t track_id;     /* 0 unless config sets "pretracked": true */
    float cx, cy;          /* finite model-normalized center (small overshoot allowed) */
    float w, h;            /* finite, >= 0 */
    float score;           /* finite, [0, 1] */
    int32_t class_id;
    float vx, vy;          /* finite; used only when "pretracked": true */
    uint32_t hits;         /* used only when "pretracked": true */
    uint32_t misses;       /* used only when "pretracked": true */
    double last_seen_s;    /* finite; used only when pretracked and misses > 0 */
    const float* kpts;     /* optional kpt_count * 3 (finite x, y, conf in [0, 1]) */
    uint32_t kpt_count;    /* <= 255 */
} vb_c_det;

typedef struct vb_c_frame_meta {
    uint64_t seq;
    double wall_ms;        /* finite */
    double t_mono_s;       /* finite monotonic clock seconds (negative allowed) */
    int32_t src_w, src_h;  /* > 0 */
    int32_t model_w, model_h; /* > 0 */
    uint8_t align;         /* 0 = center, 1 = top_left */
    uint8_t reserved[7];
} vb_c_frame_meta;

VB_C_API int vb_pipe_api_version(void);

/* Create a pipeline from JSON config:
 *   {
 *     "pretracked": false,                    // optional; requires tracker.enabled=false
 *     "tracker": { "enabled": true, ... },    // optional; matches vb.config/1 tracker
 *     "analyzers": [ {"name": "...", "config": {...}} ]
 *   }
 * Also accepts a vb.config/1 object whose stream analyzer chain lives at
 * streams[0].options.analyzers (with analyzers absent or {"plugins": []}).
 * Unknown keys in tracker, analyzers object, or analyzer entries are rejected.
 * Returns NULL on error and writes a NUL-terminated message to err_buf.
 */
VB_C_API vb_pipe* vb_pipe_create(const char* config_json,
                                 char* err_buf,
                                 size_t err_cap);

/* Destroy a pipeline handle (NULL is a safe no-op). */
VB_C_API void vb_pipe_destroy(vb_pipe* pipe);

/* Reconfigure one analyzer in place by name. Keeps old config and state on
 * failure. Returns VB_C_OK (0) or VB_C_ERR (-1). */
VB_C_API int vb_pipe_reconfigure(vb_pipe* pipe,
                                 const char* analyzer_name,
                                 const char* config_json,
                                 char* err_buf,
                                 size_t err_cap);

/* Process one frame of detections (or pre-tracked tracks when pretracked=true).
 * Writes compact JSON {seq, tracks, removed, events, states} to out_json.
 * On VB_C_OK, *out_len receives bytes written excluding NUL.
 * On VB_C_ERR_BUFFER_TOO_SMALL, the step has ALREADY executed and is cached;
 * *out_len receives the required buffer size INCLUDING NUL — retrieve it via
 * vb_pipe_last_result() without calling vb_pipe_step() again. */
VB_C_API int vb_pipe_step(vb_pipe* pipe,
                          const vb_c_frame_meta* meta,
                          const vb_c_det* dets,
                          size_t det_count,
                          char* out_json,
                          size_t out_cap,
                          size_t* out_len,
                          char* err_buf,
                          size_t err_cap);

/* Notify analyzers that a track was removed (used in pretracked mode).
 * Writes compact JSON {seq, track_id, events} to out_json with the same
 * buffer/caching semantics as vb_pipe_step(). */
VB_C_API int vb_pipe_track_removed(vb_pipe* pipe,
                                   uint32_t track_id,
                                   double t_mono_s,
                                   char* out_json,
                                   size_t out_cap,
                                   size_t* out_len,
                                   char* err_buf,
                                   size_t err_cap);

/* Copy the most recent result JSON produced by vb_pipe_step() or
 * vb_pipe_track_removed() without mutating pipeline state.
 * Returns VB_C_ERR if no successful result exists or if the handle is poisoned. */
VB_C_API int vb_pipe_last_result(const vb_pipe* pipe,
                                 char* out_json,
                                 size_t out_cap,
                                 size_t* out_len);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif  /* VB_C_API_H */
