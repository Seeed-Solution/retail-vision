// Tests for the opaque-handle C ABI (libvb_algo_c.so / vb/vb_c_api.h).
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "check.h"
#include "nlohmann/json.hpp"
#include "vb/vb_c_api.h"

using Json = nlohmann::json;

namespace {

vb_c_frame_meta make_meta(uint64_t seq, double t, int w = 1000, int h = 1000) {
    vb_c_frame_meta m{};
    m.seq = seq;
    m.wall_ms = t * 1000.0;
    m.t_mono_s = t;
    m.src_w = w;
    m.src_h = h;
    m.model_w = w;
    m.model_h = h;
    m.align = 0;
    return m;
}

std::string step_ok(vb_pipe* p, const vb_c_frame_meta& m,
                    const std::vector<vb_c_det>& dets) {
    char buf[65536];
    char err[256] = {0};
    size_t len = 0;
    int rc = vb_pipe_step(p, &m, dets.empty() ? nullptr : dets.data(),
                          dets.size(), buf, sizeof(buf), &len, err, sizeof(err));
    CHECK(rc == VB_C_OK);
    CHECK(len == std::strlen(buf));
    return std::string(buf, len);
}

void test_create_validation() {
    char err[256] = {0};
    CHECK(vb_pipe_api_version() == VB_C_API_VERSION);
    vb_pipe_destroy(nullptr);

    CHECK(vb_pipe_create(nullptr, err, sizeof(err)) == nullptr);
    CHECK(err[0] != '\0');
    CHECK(vb_pipe_create("", err, sizeof(err)) == nullptr);
    CHECK(vb_pipe_create("not json", err, sizeof(err)) == nullptr);
    CHECK(vb_pipe_create("[]", err, sizeof(err)) == nullptr);
    // line_cross requires tracks when pretracked=false and tracker.enabled=false.
    CHECK(vb_pipe_create(
              R"({"tracker":{"enabled":false},"analyzers":[{"name":"line_cross","config":{"lines":[{"id":"l","a":[0.5,0],"b":[0.5,1]}]}}]})",
              err, sizeof(err)) == nullptr);
    CHECK(std::strstr(err, "requires tracks") != nullptr);
    // pretracked=true requires tracker.enabled=false.
    CHECK(vb_pipe_create(
              R"({"pretracked":true,"tracker":{"enabled":true},"analyzers":[]})",
              err, sizeof(err)) == nullptr);
    // Unknown analyzer / duplicate analyzer rejected.
    CHECK(vb_pipe_create(R"({"analyzers":[{"name":"stage2","config":{}}]})",
                         err, sizeof(err)) == nullptr);
    CHECK(vb_pipe_create(
              R"({"analyzers":[{"name":"temporal_debounce","config":{}},{"name":"temporal_debounce","config":{}}]})",
              err, sizeof(err)) == nullptr);
    // Built-in slot_coverage works with tracker.enabled=false and pretracked=false.
    {
        const char* scfg = R"({
          "tracker": {"enabled": false},
          "analyzers": [{
            "name": "slot_coverage",
            "config": {
              "occupied_ratio": 0.4,
              "free_ratio": 0.2,
              "hold_s": 0.0,
              "slots": [{"id": "A1", "polygon": [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]}]
            }
          }]
        })";
        vb_pipe* sp = vb_pipe_create(scfg, err, sizeof(err));
        CHECK(sp != nullptr);
        vb_c_frame_meta sm{};
        sm.seq = 1;
        sm.wall_ms = 0.0;
        sm.t_mono_s = 0.0;
        sm.src_w = 1000;
        sm.src_h = 1000;
        sm.model_w = 1000;
        sm.model_h = 1000;
        sm.align = 0;
        vb_c_det sd{};
        sd.cx = 0.5f;
        sd.cy = 0.2f;
        sd.w = 0.4f;
        sd.h = 1.2f;
        sd.score = 0.9f;
        sd.class_id = 0;
        char out[4096] = {0};
        size_t out_len = 0;
        CHECK(vb_pipe_step(sp, &sm, &sd, 1, out, sizeof(out), &out_len,
                           err, sizeof(err)) == VB_C_OK);
        const Json sj = Json::parse(std::string(out, out_len));
        CHECK(sj.at("events").size() == 1);
        CHECK(sj.at("events")[0].at("type") == "slot_change");
        CHECK(sj.at("events")[0].at("track_id") == 0);
        CHECK(sj.at("events")[0].at("fields").at("state") == "occupied");
        CHECK(sj.at("states").count("slot_coverage") == 0);
        vb_pipe_destroy(sp);
    }

    // Multi-stream vb.config/1 rejected even when root analyzers array is set.
    CHECK(vb_pipe_create(R"({"streams":[{},{}]})", err, sizeof(err)) == nullptr);
    CHECK(vb_pipe_create(R"({"analyzers":[],"streams":[{},{}]})",
                         err, sizeof(err)) == nullptr);
    // Conflicting root + stream analyzer arrays rejected.
    CHECK(vb_pipe_create(
              R"({"analyzers":[],"streams":[{"options":{"analyzers":[]}}]})",
              err, sizeof(err)) == nullptr);
    // Object-valued analyzers only allows empty {"plugins": []}.
    CHECK(vb_pipe_create(R"({"analyzers":{"temporal_debounce":{"min_hits":1}}})",
                         err, sizeof(err)) == nullptr);
    CHECK(vb_pipe_create(R"({"analyzers":{"plugins":["/tmp/p.so"]}})",
                         err, sizeof(err)) == nullptr);
    // Misspelled keys and missing/null config rejected.
    CHECK(vb_pipe_create(R"({"tracker":{"max_missses":5}})",
                         err, sizeof(err)) == nullptr);
    CHECK(vb_pipe_create(R"({"tracker":{"max_lost_s":1e100}})",
                         err, sizeof(err)) == nullptr);
    CHECK(vb_pipe_create(R"({"tracker":{"iou_threshold":1.00000001}})",
                         err, sizeof(err)) == nullptr);
    CHECK(vb_pipe_create(R"({"tracker":{"iou_threshold":-1e-12}})",
                         err, sizeof(err)) == nullptr);
    CHECK(vb_pipe_create(R"({"analyzers":[{"name":"temporal_debounce"}]})",
                         err, sizeof(err)) == nullptr);
    CHECK(vb_pipe_create(R"({"analyzers":[{"name":"temporal_debounce","config":null}]})",
                         err, sizeof(err)) == nullptr);
    CHECK(vb_pipe_create(R"({"analyzers":[{"name":"temporal_debounce","configg":{}}]})",
                         err, sizeof(err)) == nullptr);
    CHECK(vb_pipe_create(R"({"analyzers":[{"name":"temporal_debounce","config":{"min_hit":1}}]})",
                         err, sizeof(err)) == nullptr);
}

void test_vb_config_and_buffer_retry() {
    const char* cfg = R"({
      "schema": "vb.config/1",
      "device_id": "d1",
      "backend": {"name": "cpu", "model_path": "m.onnx"},
      "tracker": {"enabled": false},
      "analyzers": {"plugins": []},
      "mqtt": {"host": "127.0.0.1", "topic_root": "t"},
      "app": {"module": "x:y"},
      "streams": [{
        "stream_id": "s0",
        "url": "camera://0",
        "options": {
          "analyzers": [
            {"name": "temporal_debounce", "config": {"window_size": 2, "min_hits": 1, "min_confidence": 0.35, "cooldown_s": 5.0}}
          ]
        }
      }]
    })";
    char err[256] = {0};
    vb_pipe* p = vb_pipe_create(cfg, err, sizeof(err));
    CHECK(p != nullptr);

    // Before any step or track_removed, last_result must return VB_C_ERR.
    char init_buf[8] = {'x'};
    size_t init_len = 99;
    CHECK(vb_pipe_last_result(p, init_buf, sizeof(init_buf), &init_len) == VB_C_ERR);
    CHECK(init_len == 0 && init_buf[0] == '\0');

    vb_c_det det{};
    det.cx = 0.5f;
    det.cy = 0.5f;
    det.w = 0.1f;
    det.h = 0.1f;
    det.score = 0.35f;  // float32 equality with min_confidence=0.35
    det.class_id = 1;

    // Zero-capacity query: must step ONCE, return -2 and exact need = len + 1.
    size_t need = 0;
    auto m1 = make_meta(1, 0.0);
    int rc = vb_pipe_step(p, &m1, &det, 1, nullptr, 0, &need, err, sizeof(err));
    CHECK(rc == VB_C_ERR_BUFFER_TOO_SMALL);
    CHECK(need > 1);

    // One-byte-short buffer must fail with -2 and report the same required length.
    std::vector<char> short_buf(need - 1, 'z');
    size_t need2 = 0;
    CHECK(vb_pipe_last_result(p, short_buf.data(), short_buf.size(), &need2) ==
          VB_C_ERR_BUFFER_TOO_SMALL);
    CHECK(need2 == need);

    // Exact-fit buffer must succeed, write NUL terminator, and report len == need - 1.
    std::vector<char> exact(need, 'z');
    size_t got = 0;
    rc = vb_pipe_last_result(p, exact.data(), exact.size(), &got);
    CHECK(rc == VB_C_OK);
    CHECK(got == need - 1);
    CHECK(exact[got] == '\0');
    CHECK(std::strlen(exact.data()) == got);

    Json j1 = Json::parse(std::string(exact.data(), got));
    CHECK(j1.at("events").size() == 1);
    CHECK(j1.at("events")[0].at("type") == "debounce_active");
    CHECK(j1.at("states").at("temporal_debounce").at("active") == true);
    CHECK(j1.at("states").at("temporal_debounce").at("consecutive_hits") == 1);
    CHECK(j1.at("tracks")[0].at("attrs").size() == 3);
    CHECK_NEAR(j1.at("tracks")[0].at("attrs")[0].get<double>(), 1.0, 1e-6);

    // Invalid reconfigure preserves state; valid reconfigure resets state.
    CHECK(vb_pipe_reconfigure(p, "temporal_debounce", R"({"window_size":2,"min_hits":3})",
                              err, sizeof(err)) == VB_C_ERR);
    CHECK(vb_pipe_reconfigure(p, "missing", "{}", err, sizeof(err)) == VB_C_ERR);
    Json j2 = Json::parse(step_ok(p, make_meta(2, 1.0), {}));
    CHECK(j2.at("states").at("temporal_debounce").at("active") == true);
    CHECK(j2.at("states").at("temporal_debounce").at("consecutive_hits") == 0);
    CHECK(j2.at("states").at("temporal_debounce").at("hits_in_window") == 1);

    CHECK(vb_pipe_reconfigure(p, "temporal_debounce",
                              R"({"window_size":4,"min_hits":2,"cooldown_s":1.0})",
                              err, sizeof(err)) == VB_C_OK);
    Json j3 = Json::parse(step_ok(p, make_meta(3, 2.0), {}));
    CHECK(j3.at("states").at("temporal_debounce").at("active") == false);

    // Input safety guards: NaN score, out-of-range score, negative w/h, null dets,
    // bad align, null out with cap>0, out-of-range kpt conf.
    char before_invalid[4096];
    size_t before_len = 0;
    CHECK(vb_pipe_last_result(p, before_invalid, sizeof(before_invalid), &before_len) == VB_C_OK);

    char out[256];
    size_t out_len = 0;
    auto m4 = make_meta(4, 3.0);
    vb_c_det bad = det;
    bad.score = std::numeric_limits<float>::quiet_NaN();
    CHECK(vb_pipe_step(p, &m4, &bad, 1, out, sizeof(out), &out_len, err, sizeof(err)) == VB_C_ERR);
    bad = det;
    bad.score = 1.5f;
    CHECK(vb_pipe_step(p, &m4, &bad, 1, out, sizeof(out), &out_len, err, sizeof(err)) == VB_C_ERR);
    bad = det;
    bad.score = -0.1f;
    CHECK(vb_pipe_step(p, &m4, &bad, 1, out, sizeof(out), &out_len, err, sizeof(err)) == VB_C_ERR);
    bad = det;
    bad.w = -0.1f;
    CHECK(vb_pipe_step(p, &m4, &bad, 1, out, sizeof(out), &out_len, err, sizeof(err)) == VB_C_ERR);
    bad = det;
    bad.h = -0.1f;
    CHECK(vb_pipe_step(p, &m4, &bad, 1, out, sizeof(out), &out_len, err, sizeof(err)) == VB_C_ERR);
    float bad_kpt[3] = {0.5f, 0.5f, 1.2f};
    bad = det;
    bad.kpts = bad_kpt;
    bad.kpt_count = 1;
    CHECK(vb_pipe_step(p, &m4, &bad, 1, out, sizeof(out), &out_len, err, sizeof(err)) == VB_C_ERR);
    CHECK(vb_pipe_step(p, &m4, nullptr, 1, out, sizeof(out), &out_len, err, sizeof(err)) == VB_C_ERR);
    CHECK(vb_pipe_step(p, &m4, nullptr, 0, nullptr, 16, &out_len, err, sizeof(err)) == VB_C_ERR);
    auto m_bad = m4;
    m_bad.align = 2;
    CHECK(vb_pipe_step(p, &m_bad, nullptr, 0, out, sizeof(out), &out_len, err, sizeof(err)) == VB_C_ERR);
    CHECK(vb_pipe_track_removed(p, 1, std::numeric_limits<double>::quiet_NaN(),
                                out, sizeof(out), &out_len, err, sizeof(err)) == VB_C_ERR);

    // Invalid calls must leave cached result, handle liveness, and debounce state intact.
    char after_invalid[4096];
    size_t after_len = 0;
    CHECK(vb_pipe_last_result(p, after_invalid, sizeof(after_invalid), &after_len) == VB_C_OK);
    CHECK(after_len == before_len && std::memcmp(before_invalid, after_invalid, before_len) == 0);
    Json j4 = Json::parse(step_ok(p, m4, {det}));
    CHECK(j4.at("states").at("temporal_debounce").at("active") == false);
    CHECK(j4.at("states").at("temporal_debounce").at("consecutive_hits") == 1);
    CHECK(j4.at("states").at("temporal_debounce").at("hits_in_window") == 1);
    Json j5 = Json::parse(step_ok(p, make_meta(5, 4.0), {det}));
    CHECK(j5.at("states").at("temporal_debounce").at("active") == true);
    CHECK(j5.at("states").at("temporal_debounce").at("consecutive_hits") == 2);

    vb_pipe_destroy(p);
}

void test_tracker_class_groups() {
    char err[256] = {0};
    for (bool grouped : {false, true}) {
        const std::string cfg = std::string(R"({"tracker":{"enabled":true)") +
                                (grouped ? R"(,"class_groups":[[2,5,7]])" : "") + "}}";
        vb_pipe* p = vb_pipe_create(cfg.c_str(), err, sizeof(err));
        CHECK(p != nullptr);
        vb_c_det det{};
        det.cx = det.cy = 0.5f;
        det.w = det.h = 0.1f;
        det.score = 0.85f;
        det.class_id = 2;
        step_ok(p, make_meta(1, 0.0), {det});
        det.class_id = 7;
        const Json j = Json::parse(step_ok(p, make_meta(2, 0.1), {det}));
        CHECK(j.at("tracks").size() == (grouped ? 1u : 2u));
        vb_pipe_destroy(p);
    }
    CHECK(vb_pipe_create(R"({"tracker":{"class_groups":[[2]]}})", err, sizeof(err)) == nullptr);
    CHECK(std::string(err).find("tracker: class_groups must be") != std::string::npos);
}

void test_tracker_and_removed_buffer() {
    char err[256] = {0};
    vb_pipe* p = vb_pipe_create(
        R"({"tracker":{"enabled":true,"max_misses":1,"class_aware":true},"analyzers":[{"name":"zone","config":{"zones":[{"id":"z","polygon":[[0.2,0.2],[0.8,0.2],[0.8,0.8],[0.2,0.8]]}]}}]})",
        err, sizeof(err));
    CHECK(p != nullptr);

    vb_c_det det{};
    det.cx = 0.5f;
    det.cy = 0.5f;
    det.w = 0.1f;
    det.h = 0.1f;
    det.score = 0.85f;
    det.class_id = 0;

    Json j1 = Json::parse(step_ok(p, make_meta(1, 0.0), {det}));
    CHECK(j1.at("tracks").size() == 1);
    uint32_t tid = j1.at("tracks")[0].at("track_id").get<uint32_t>();
    CHECK(tid >= 1);
    CHECK(j1.at("events").size() == 1 && j1.at("events")[0].at("type") == "zone_enter");

    Json j2 = Json::parse(step_ok(p, make_meta(2, 0.5), {}));
    CHECK(j2.at("removed").empty());
    Json j3 = Json::parse(step_ok(p, make_meta(3, 1.0), {}));
    CHECK(j3.at("removed").size() == 1 && j3.at("removed")[0].get<uint32_t>() == tid);
    CHECK(j3.at("events").size() == 1 && j3.at("events")[0].at("type") == "zone_exit");

    // Verify exact buffer sizing and recovered payload on a live pretracked track.
    vb_pipe* pp = vb_pipe_create(
        R"({"pretracked":true,"tracker":{"enabled":false},"analyzers":[{"name":"zone","config":{"zones":[{"id":"z","polygon":[[0.2,0.2],[0.8,0.2],[0.8,0.8],[0.2,0.8]]}]}}]})",
        err, sizeof(err));
    CHECK(pp != nullptr);
    vb_c_det pt = det;
    pt.track_id = 7;
    pt.hits = 1;
    Json enter = Json::parse(step_ok(pp, make_meta(10, 1.0), {pt}));
    CHECK(enter.at("events").size() == 1 && enter.at("events")[0].at("type") == "zone_enter");
    size_t need = 0;
    CHECK(vb_pipe_track_removed(pp, 7, 2.5, nullptr, 0, &need, err, sizeof(err)) ==
          VB_C_ERR_BUFFER_TOO_SMALL);
    std::vector<char> exact(need, 'z');
    size_t got = 0;
    CHECK(vb_pipe_last_result(pp, exact.data(), exact.size(), &got) == VB_C_OK);
    CHECK(got == need - 1 && exact[got] == '\0');
    Json rem = Json::parse(std::string(exact.data(), got));
    CHECK(rem.at("seq") == 10 && rem.at("track_id") == 7);
    CHECK(rem.at("events").size() == 1 && rem.at("events")[0].at("type") == "zone_exit");
    CHECK_NEAR(rem.at("events")[0].at("fields").at("dwell_s").get<double>(), 1.5, 1e-6);
    vb_pipe_destroy(pp);
    vb_pipe_destroy(p);
}

}  // namespace

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    test_create_validation();
    test_vb_config_and_buffer_retry();
    test_tracker_class_groups();
    test_tracker_and_removed_buffer();
    std::printf("c_api: all OK\n");
    return 0;
}
