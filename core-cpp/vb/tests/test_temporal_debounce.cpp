// Unit tests for built-in temporal_debounce analyzer:
// golden fixtures, per-frame attrs + state_json on empty/non-empty frames,
// t=0.0 cooldown parity, NaN/Inf and backwards clock guards, invalid configs.
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

#include "analyzer_fixture.h"
#include "check.h"
#include "vb/analyzer.h"
#include "vb/json.h"

namespace {

const char* kFixtures[] = {
    "temporal_debounce_flicker.json",
    "temporal_debounce_trigger_cooldown.json",
    "temporal_debounce_classes_zones.json",
    "temporal_debounce_reconfigure.json",
    "temporal_debounce_bad_config.json",
    "temporal_debounce_bad_default_min_hits.json",
};

vb::Track make_track(uint32_t id, float score, int32_t class_id = 0,
                     uint32_t misses = 0, float cx = 0.5f, float cy = 0.5f) {
    vb::Track tr;
    tr.track_id = id;
    tr.det.cx = cx;
    tr.det.cy = cy;
    tr.det.w = 0.1f;
    tr.det.h = 0.1f;
    tr.det.score = score;
    tr.det.class_id = class_id;
    tr.hits = 1;
    tr.misses = misses;
    return tr;
}

vb::FrameMeta make_meta(uint64_t seq, double t) {
    vb::FrameMeta m;
    m.stream_index = 0;
    m.seq = seq;
    m.wall_ms = t * 1000.0;
    m.t_mono_s = t;
    m.geom = vb::letterbox_fit(1000, 1000, 1000, 1000, vb::Align::Center);
    return m;
}

void test_invalid_configs() {
    const char* bad[] = {
        "not json",
        "[]",
        R"({"window_size":0})",
        R"({"window_size":1025})",
        R"({"window_size":4.5})",
        R"({"window_size":true})",
        R"({"window_size":8,"min_hits":0})",
        R"({"window_size":4,"min_hits":5})",
        R"({"window_size":3})",
        R"({"min_confidence":-0.01})",
        R"({"min_confidence":1.01})",
        R"({"min_confidence":1e309})",
        R"({"min_confidence":"0.5"})",
        R"({"cooldown_s":-0.1})",
        R"({"cooldown_s":1e309})",
        R"({"classes":["fire"]})",
        R"({"zones":[{"id":123,"polygon":[[0,0],[1,0],[1,1]]}]})",
        R"({"zones":[{"id":"z1","polygon":[[0,0],[2,0],[1,1]]}]})",
        R"({"anchor":"top_left"})",
        R"({"min_hit":1})",
        R"({"cooldown":0})",
    };
    for (const char* cfg : bad) {
        std::string err;
        auto a = vb::create_analyzer("temporal_debounce", err);
        CHECK(a != nullptr);
        CHECK(!a->configure(cfg, err));
        CHECK(!err.empty());
    }
}

void test_attrs_state_and_edge_cases() {
    std::string err;
    auto a = vb::create_analyzer("temporal_debounce", err);
    CHECK(a != nullptr);
    CHECK(!a->needs_tracks());
    CHECK(a->attr_count() == 3);
    CHECK(a->configure(R"({"window_size":2,"min_hits":1,"min_confidence":0.5,"cooldown_s":5.0})",
                       err));

    std::vector<vb::AnalyzerEvent> evs;
    // Frame 1 at t=0.0: hit triggers immediately, t=0.0 cooldown must hold.
    std::vector<vb::Track> t1{make_track(0, 0.8f, 1)};
    float attrs[3] = {0, 0, 0};
    a->on_frame(make_meta(1, 0.0), t1, attrs, evs);
    CHECK_NEAR(attrs[0], 1.0, 1e-6);
    CHECK_NEAR(attrs[1], 1.0, 1e-6);
    CHECK_NEAR(attrs[2], 1.0, 1e-6);
    CHECK(evs.size() == 1 && evs[0].type == "debounce_active");
    auto st = vb::json_parse(a->state_json());
    CHECK(st.at("active").get<bool>() == true);
    CHECK(st.at("consecutive_hits").get<int>() == 1);
    CHECK(st.at("hits_in_window").get<int>() == 1);

    // Frame 2 at t=5.0: empty frame; window still has 1 hit -> refreshes last_active_ts to 5.0.
    evs.clear();
    a->on_frame(make_meta(2, 5.0), {}, nullptr, evs);
    CHECK(evs.empty());
    st = vb::json_parse(a->state_json());
    CHECK(st.at("active").get<bool>() == true);
    CHECK(st.at("consecutive_hits").get<int>() == 0);
    CHECK(st.at("hits_in_window").get<int>() == 1);

    // Frame 3 at t=10.0: empty frame; hits_in_window=0, 10.0-5.0 == 5.0 <= cooldown -> held.
    evs.clear();
    a->on_frame(make_meta(3, 10.0), {}, nullptr, evs);
    CHECK(evs.empty());
    st = vb::json_parse(a->state_json());
    CHECK(st.at("active").get<bool>() == true);
    CHECK(st.at("hits_in_window").get<int>() == 0);

    // Frame 4: NaN timestamp must not mutate state or emit events.
    evs.clear();
    std::vector<vb::Track> tnan{make_track(0, std::numeric_limits<float>::quiet_NaN(), 1)};
    a->on_frame(make_meta(4, std::numeric_limits<double>::quiet_NaN()), tnan, attrs, evs);
    CHECK(evs.empty());
    CHECK(vb::json_parse(a->state_json()).at("active").get<bool>() == true);
    CHECK_NEAR(attrs[0], 1.0, 1e-6);

    // Frame 5: NaN score does not count as a hit; backwards clock (4.0 < 5.0) must not latch active.
    evs.clear();
    a->on_frame(make_meta(5, 4.0), tnan, attrs, evs);
    CHECK(evs.size() == 1 && evs[0].type == "debounce_clear");
    CHECK_NEAR(attrs[0], 0.0, 1e-6);
    CHECK_NEAR(attrs[1], 0.0, 1e-6);
    CHECK_NEAR(attrs[2], 0.0, 1e-6);

    // Reconfigure failure keeps old state/config intact.
    CHECK(!a->configure(R"({"window_size":2,"min_hits":3})", err));
    CHECK(vb::json_parse(a->state_json()).at("active").get<bool>() == false);

    // Valid zone config with degenerate geom must not trigger on NaN projection.
    CHECK(a->configure(
        R"({"window_size":1,"min_hits":1,"zones":[{"id":"z","polygon":[[0,0],[1,0],[1,1],[0,1]]}]})",
        err));
    vb::FrameMeta bad_geom{};
    bad_geom.seq = 6;
    bad_geom.t_mono_s = 12.0;
    evs.clear();
    a->on_frame(bad_geom, t1, attrs, evs);
    CHECK(evs.empty());
    CHECK_NEAR(attrs[0], 0.0, 1e-6);
}

void test_t0_cooldown_boundary() {
    std::string err;
    auto a = vb::create_analyzer("temporal_debounce", err);
    CHECK(a != nullptr);
    CHECK(a->configure(R"({"window_size":1,"min_hits":1,"min_confidence":0.5,"cooldown_s":5.0})",
                       err));
    std::vector<vb::AnalyzerEvent> evs;
    a->on_frame(make_meta(1, 0.0), {make_track(0, 0.9f)}, nullptr, evs);
    CHECK(evs.size() == 1 && evs[0].type == "debounce_active");
    evs.clear();
    a->on_frame(make_meta(2, 5.0), {}, nullptr, evs);
    CHECK(evs.empty());
    CHECK(vb::json_parse(a->state_json()).at("active").get<bool>() == true);
    evs.clear();
    a->on_frame(make_meta(3, 5.001), {}, nullptr, evs);
    CHECK(evs.size() == 1 && evs[0].type == "debounce_clear");
    // Stale cleared cooldown window must never reactivate on a backwards timestamp.
    evs.clear();
    a->on_frame(make_meta(4, 2.0), {}, nullptr, evs);
    CHECK(evs.empty());
    CHECK(vb::json_parse(a->state_json()).at("active").get<bool>() == false);
}

void test_float32_threshold_equality() {
    std::string err;
    auto a = vb::create_analyzer("temporal_debounce", err);
    CHECK(a != nullptr);
    CHECK(a->configure(R"({"window_size":8,"min_hits":5,"min_confidence":0.35,"cooldown_s":5.0})",
                       err));
    std::vector<vb::AnalyzerEvent> evs;
    // 0.35f promotes to 0.3499999940395355 as double; must still match 0.35.
    for (int i = 0; i < 5; ++i) {
        evs.clear();
        a->on_frame(make_meta(static_cast<uint64_t>(i + 1), static_cast<double>(i)),
                    {make_track(0, 0.35f, 1)}, nullptr, evs);
    }
    CHECK(evs.size() == 1 && evs[0].type == "debounce_active");
    CHECK(vb::json_parse(a->state_json()).at("active").get<bool>() == true);
    CHECK(vb::json_parse(a->state_json()).at("consecutive_hits").get<uint64_t>() == 5);

    // Strictly below float32 threshold (0.3499f) must break consecutive hits.
    evs.clear();
    a->on_frame(make_meta(6, 5.0), {make_track(0, 0.3499f, 1)}, nullptr, evs);
    CHECK(vb::json_parse(a->state_json()).at("consecutive_hits").get<uint64_t>() == 0);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: test_temporal_debounce <fixtures-dir>\n");
        return 2;
    }
    const std::string dir = argv[1];
    for (const char* f : kFixtures) {
        std::string err;
        auto a = vb::create_analyzer("temporal_debounce", err);
        CHECK(a != nullptr);
        auto j = vb::json_parse(read_file(dir + "/" + f));
        auto r = vb_fixture::run_analyzer_fixture(*a, j);
        if (!r.ok) {
            std::fprintf(stderr, "%s: FAIL: %s\n", f, r.fail.c_str());
            return 1;
        }
        std::printf("  %s: OK\n", f);
    }
    test_invalid_configs();
    test_attrs_state_and_edge_cases();
    test_t0_cooldown_boundary();
    test_float32_threshold_equality();
    std::printf("temporal_debounce: all OK\n");
    return 0;
}
