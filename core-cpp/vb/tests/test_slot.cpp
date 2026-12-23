#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

#include "analyzer_fixture.h"
#include "check.h"
#include "vb/analyzer.h"
#include "vb/geom2d.h"
#include "vb/json.h"

namespace {

vb::FrameMeta unit_meta(uint64_t seq, double t) {
    vb::FrameMeta m;
    m.seq = seq;
    m.wall_ms = t * 1000.0;
    m.t_mono_s = t;
    m.geom = vb::letterbox_fit(1000, 1000, 1000, 1000, vb::Align::Center);
    return m;
}

vb::Track make_tr(uint32_t id, float cx, float cy, float w, float h,
                  int32_t class_id = 0, uint32_t misses = 0) {
    vb::Track tr;
    tr.track_id = id;
    tr.det.cx = cx;
    tr.det.cy = cy;
    tr.det.w = w;
    tr.det.h = h;
    tr.det.class_id = class_id;
    tr.misses = misses;
    return tr;
}

void test_geometry() {
    vb::Polygon cw{{0.2f, 0.2f}, {0.2f, 0.8f}, {0.8f, 0.8f}, {0.8f, 0.2f}};
    vb::Polygon ccw{{0.2f, 0.2f}, {0.8f, 0.2f}, {0.8f, 0.8f}, {0.2f, 0.8f}};
    CHECK_NEAR(vb::polygon_area(cw), 0.36, 1e-6);
    CHECK_NEAR(vb::polygon_area(ccw), 0.36, 1e-6);
    CHECK(vb::valid_convex_polygon(cw));
    CHECK(vb::valid_convex_polygon(ccw));
    vb::Polygon star{{0.5f, 0.05f}, {0.62f, 0.4f}, {0.98f, 0.4f}, {0.69f, 0.62f}, {0.82f, 0.96f},
                     {0.5f, 0.75f}, {0.18f, 0.96f}, {0.31f, 0.62f}, {0.02f, 0.4f}, {0.38f, 0.4f}};
    CHECK(!vb::valid_convex_polygon(star));
    vb::Polygon triangle{{0.0f, 0.0f}, {1.0f, 0.0f}, {0.0f, 1.0f}};
    vb::Polygon pentagon{{0.0f, 0.3f}, {0.25f, 0.0f}, {0.75f, 0.0f}, {1.0f, 0.3f}, {0.5f, 1.0f}};
    vb::Polygon collinear{{0.0f, 0.0f}, {0.5f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 1.0f}};
    vb::Polygon same_turn_star{{0.5f, 0.0f}, {0.024f, 0.345f}, {0.794f, 0.905f}, {0.206f, 0.905f}, {0.976f, 0.345f}};
    vb::Polygon backtrack{{0.0f, 0.0f}, {0.5f, 0.0f}, {1.0f, 0.0f}, {0.5f, 0.0f}, {1.0f, 1.0f}, {0.0f, 1.0f}};
    vb::Polygon concave_dent{{0.0f, 0.0f}, {0.000001f, 0.0f}, {0.000002f, 0.0000004f},
                             {0.000003f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 1.0f}};
    vb::Polygon narrow_concave{{0.0f, 0.0f}, {0.5f, 0.0000002f}, {1.0f, 0.0f},
                               {1.0f, 0.0000012f}, {0.0f, 0.0000012f}};
    vb::Polygon tiny{{0.0f, 0.0f}, {0.001f, 0.0f}, {0.001f, 0.0005f}, {0.0f, 0.0005f}};
    CHECK(vb::valid_convex_polygon(triangle));
    CHECK(vb::valid_convex_polygon(pentagon));
    CHECK(vb::valid_convex_polygon(collinear));
    CHECK(!vb::valid_convex_polygon(same_turn_star));
    CHECK(!vb::valid_convex_polygon(backtrack));
    CHECK(!vb::valid_convex_polygon(concave_dent));
    CHECK(!vb::valid_convex_polygon(narrow_concave));
    CHECK(!vb::valid_convex_polygon(tiny));
    CHECK_NEAR(vb::polygon_intersection_area_rect(cw, 0.3f, 0.3f, 0.7f, 0.7f), 0.16, 1e-6);
    CHECK(vb::clip_polygon_rect(cw, 0.3f, 0.3f, std::numeric_limits<float>::quiet_NaN(), 0.7f).empty());
    // Thin triangle must not clip to > original area.
    vb::Polygon thin{{0.5f, 0.49999997f}, {0.9905f, 0.99f}, {0.5f, 0.50001f}};
    CHECK(vb::polygon_intersection_area_rect(thin, 0.0f, 0.5f, 1.0f, 1.0f) <= vb::polygon_area(thin));
}

void test_clock_and_invalid_inputs() {
    std::string err;
    auto a = vb::create_analyzer("slot_coverage", err);
    CHECK(a != nullptr);
    CHECK(a->configure(R"({"slots":[{"id":"s1","polygon":[[0,0],[1,0],[1,1],[0,1]]}],"hold_s":3.0,"occupied_ratio":0.35,"free_ratio":0.15})", err));
    std::vector<vb::AnalyzerEvent> evs;

    // Negative initial timestamp ignored.
    a->on_frame(unit_meta(1, -5.0), {make_tr(1, 0.5f, 0.5f, 1.0f, 1.0f)}, nullptr, evs);
    CHECK(evs.empty());

    // Initialize free at t=100, then ignore backwards t=1 and confirm t=100.1 does not emit prematurely.
    a->on_frame(unit_meta(2, 100.0), {}, nullptr, evs);
    CHECK(evs.size() == 1);
    CHECK(vb::json_parse(evs[0].fields_json).at("state") == "free");
    evs.clear();

    a->on_frame(unit_meta(3, 1.0), {make_tr(7, 0.5f, 0.5f, 1.0f, 1.0f)}, nullptr, evs);
    CHECK(evs.empty());
    a->on_frame(unit_meta(4, 100.1), {make_tr(7, 0.5f, 0.5f, 1.0f, 1.0f)}, nullptr, evs);
    CHECK(evs.empty());  // starts pending at 100.1, NOT 1.0!
    // +Inf / -Inf ignored during pending transition.
    a->on_frame(unit_meta(5, std::numeric_limits<double>::infinity()), {}, nullptr, evs);
    a->on_frame(unit_meta(6, -std::numeric_limits<double>::infinity()), {}, nullptr, evs);
    a->on_frame(unit_meta(7, 103.09), {make_tr(7, 0.5f, 0.5f, 1.0f, 1.0f)}, nullptr, evs);
    CHECK(evs.empty());
    a->on_frame(unit_meta(8, 103.1), {make_tr(7, 0.5f, 0.5f, 1.0f, 1.0f)}, nullptr, evs);
    CHECK(evs.size() == 1);
    CHECK(evs[0].track_id == 7);
    CHECK(vb::json_parse(evs[0].fields_json).at("state") == "occupied");
    evs.clear();

    // Invalid geometry must NOT trigger false occupied -> free (even with hold_s=0).
    CHECK(a->configure(R"({"slots":[{"id":"s1","polygon":[[0,0],[1,0],[1,1],[0,1]]}],"hold_s":0.0,"occupied_ratio":0.35,"free_ratio":0.15})", err));
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    vb::FrameMeta bad_geom = unit_meta(9, 104.0);
    bad_geom.geom.scale = 0.0f;
    a->on_frame(bad_geom, {make_tr(7, 0.5f, 0.5f, 1.0f, 1.0f)}, nullptr, evs);
    bad_geom.geom.scale = nan;
    a->on_frame(bad_geom, {make_tr(7, 0.5f, 0.5f, 1.0f, 1.0f)}, nullptr, evs);
    bad_geom.geom = unit_meta(10, 104.0).geom;
    bad_geom.geom.src_w = 0;
    a->on_frame(bad_geom, {make_tr(7, 0.5f, 0.5f, 1.0f, 1.0f)}, nullptr, evs);
    CHECK(evs.empty());

    // Invalid-only detection geometry (non-finite / negative width / overflowed transform)
    // must NOT emit false occupied -> free.
    a->on_frame(unit_meta(11, 104.5), {make_tr(1, nan, 0.5f, 1.0f, 1.0f)}, nullptr, evs);
    a->on_frame(unit_meta(12, 104.6), {make_tr(2, 0.5f, inf, 1.0f, 1.0f)}, nullptr, evs);
    a->on_frame(unit_meta(13, 104.7), {make_tr(3, 0.5f, 0.5f, -0.5f, 1.0f)}, nullptr, evs);
    vb::FrameMeta tiny_scale = unit_meta(14, 104.8);
    tiny_scale.geom.scale = 1e-38f;
    a->on_frame(tiny_scale, {make_tr(4, 1.0f, 1.0f, 1.0f, 1.0f)}, nullptr, evs);
    CHECK(evs.empty());

    // Mixed invalid + valid occupied detections starting from FREE must emit occupied (track 7).
    auto m = vb::create_analyzer("slot_coverage", err);
    CHECK(m->configure(R"({"slots":[{"id":"s1","polygon":[[0,0],[1,0],[1,1],[0,1]]}],"hold_s":0.0})", err));
    m->on_frame(unit_meta(1, 0.0), {}, nullptr, evs);
    CHECK(evs.size() == 1 && vb::json_parse(evs[0].fields_json).at("state") == "free");
    evs.clear();
    m->on_frame(unit_meta(2, 1.0), {
        make_tr(1, nan, 0.5f, 1.0f, 1.0f),
        make_tr(2, 0.5f, inf, 1.0f, 1.0f),
        make_tr(3, 0.5f, 0.5f, nan, 1.0f),
        make_tr(4, 0.5f, 0.5f, 1.0f, inf),
        make_tr(5, 0.5f, 0.5f, -0.5f, 1.0f),
        make_tr(7, 0.5f, 0.5f, 1.0f, 1.0f),
    }, nullptr, evs);
    CHECK(evs.size() == 1);
    CHECK(evs[0].track_id == 7);
    const auto mj = vb::json_parse(evs[0].fields_json);
    CHECK(mj.at("state") == "occupied");
    CHECK_NEAR(mj.at("coverage").get<double>(), 0.5, 1e-12);
    evs.clear();

    // Analyzer-wide clock watermark persists across reconfigure (added slot & replaced polygon).
    CHECK(a->configure(R"({"slots":[
        {"id":"s1","polygon":[[0,0],[1,0],[1,1],[0,1]]},
        {"id":"s_new","polygon":[[0,0],[1,0],[1,1],[0,1]]}
    ],"hold_s":0.0})", err));
    a->on_frame(unit_meta(16, 1.0), {make_tr(7, 0.5f, 0.5f, 1.0f, 1.0f)}, nullptr, evs);
    CHECK(evs.empty());
    CHECK(a->configure(R"({"slots":[
        {"id":"s1","polygon":[[0,0],[0.9,0],[0.9,0.9],[0,0.9]]},
        {"id":"s_new","polygon":[[0,0],[1,0],[1,1],[0,1]]}
    ],"hold_s":0.0})", err));
    a->on_frame(unit_meta(17, 2.0), {make_tr(7, 0.5f, 0.5f, 1.0f, 1.0f)}, nullptr, evs);
    CHECK(evs.empty());
    a->on_frame(unit_meta(18, 105.1), {make_tr(7, 0.5f, 0.5f, 1.0f, 1.0f)}, nullptr, evs);
    CHECK(evs.size() == 2);
    CHECK(vb::json_parse(evs[0].fields_json).at("slot_id") == "s1");
    CHECK(vb::json_parse(evs[1].fields_json).at("slot_id") == "s_new");
    evs.clear();

    a->on_track_removed(7, 106.0, evs);
    CHECK(evs.empty());
}

void test_double_polygon_validation_and_fractional_hold() {
    std::string err;
    auto a = vb::create_analyzer("slot_coverage", err);
    // Trigger A: concave indentation lost under float32 truncation must be rejected.
    CHECK(!a->configure(R"({"slots":[{"id":"a","polygon":[
        [0.5,0.5],[0.500001,0.50000002],[0.500002,0.5],[1,0.5],[1,1],[0.5,1]
    ]}]})", err));
    // Trigger B: mathematically collinear diagonal vertices must be accepted.
    CHECK(a->configure(R"({"slots":[{"id":"b","polygon":[
        [0.5,0.5],[0.501,0.5005],[0.502,0.501],[1,0.75],[1,1],[0.5,1]
    ]}]})", err));
    // Trigger C: true area 9.9e-7 < 1e-6 must be rejected even if float32 rounds up.
    CHECK(!a->configure(R"({"slots":[{"id":"c","polygon":[
        [0,0.5],[1,0.5],[1,0.50000099],[0,0.50000099]
    ]}]})", err));
    // R3 m1: narrow concave indentation must be rejected on double polygon too.
    CHECK(!a->configure(R"({"slots":[{"id":"nc","polygon":[
        [0,0],[0.5,0.0000002],[1,0],[1,0.0000012],[0,0.0000012]
    ]}]})", err));

    // R3 M1 & R4 M1: exact 0.5 coverage must classify identically across both windings and
    // all 4 cyclic rotations for both an axis-aligned rectangle and a thin oblique parallelogram.
    const std::vector<std::vector<std::array<double, 2>>> shapes{
        {{0.2, 0.25}, {0.8, 0.25}, {0.8, 0.75}, {0.2, 0.75}},
        {{0.045, 0.0449994}, {0.945, 0.9449994}, {0.955, 0.9550006}, {0.055, 0.0550006}},
    };
    for (const auto& base : shapes) {
        for (int dir : {1, -1}) {
            for (size_t rot = 0; rot < 4; ++rot) {
                vb::Json poly = vb::Json::array();
                for (size_t k = 0; k < 4; ++k) {
                    const auto& pt = base[dir == 1 ? (rot + k) % 4 : (rot + 4 - k) % 4];
                    poly.push_back(vb::Json::array({pt[0], pt[1]}));
                }
                auto r = vb::create_analyzer("slot_coverage", err);
                vb::Json cfg{{"occupied_ratio", 0.5}, {"free_ratio", 0.2}, {"hold_s", 0.0},
                             {"slots", vb::Json::array({{{"id", "R"}, {"polygon", poly}}})}};
                CHECK(r->configure(cfg.dump(), err));
                std::vector<vb::AnalyzerEvent> revs;
                r->on_frame(unit_meta(1, 0.0), {make_tr(4, 0.5f, 0.5f, 1.0f, 1.0f)}, nullptr, revs);
                CHECK(revs.size() == 1);
                CHECK(revs[0].track_id == 4);
                CHECK(vb::json_parse(revs[0].fields_json).at("state") == "occupied");
                CHECK_NEAR(vb::json_parse(revs[0].fields_json).at("coverage").get<double>(), 0.5, 1e-10);
            }
        }
    }

    // R3 m2 & R4 m1: disjoint narrow axis-aligned AND disjoint thin oblique slots must NOT preserve state.
    auto d = vb::create_analyzer("slot_coverage", err);
    CHECK(d->configure(R"({"slots":[{"id":"n","polygon":[[0,0],[0.000001,0],[0.000001,1],[0,1]]}],"hold_s":5.0})", err));
    std::vector<vb::AnalyzerEvent> devs;
    d->on_frame(unit_meta(1, 0.0), {}, nullptr, devs);
    CHECK(devs.size() == 1 && vb::json_parse(devs[0].fields_json).at("prev_state") == "unknown");
    devs.clear();
    CHECK(d->configure(R"({"slots":[{"id":"n","polygon":[[0.000001,0],[0.000002,0],[0.000002,1],[0.000001,1]]}],"hold_s":5.0})", err));
    d->on_frame(unit_meta(2, 1.0), {}, nullptr, devs);
    CHECK(devs.size() == 1 && vb::json_parse(devs[0].fields_json).at("prev_state") == "unknown");
    devs.clear();
    CHECK(d->configure(R"({"slots":[{"id":"diag","polygon":[[0.045,0.0449994],[0.945,0.9449994],[0.955,0.9550006],[0.055,0.0550006]]}],"hold_s":5.0})", err));
    d->on_frame(unit_meta(3, 2.0), {}, nullptr, devs);
    CHECK(devs.size() == 1 && vb::json_parse(devs[0].fields_json).at("prev_state") == "unknown");
    devs.clear();
    CHECK(d->configure(R"({"slots":[{"id":"diag","polygon":[[0.0449991,0.0450003],[0.9449991,0.9450003],[0.9549991,0.9550015],[0.0549991,0.0550015]]}],"hold_s":5.0})", err));
    d->on_frame(unit_meta(4, 3.0), {}, nullptr, devs);
    CHECK(devs.size() == 1 && vb::json_parse(devs[0].fields_json).at("prev_state") == "unknown");

    // R4 m2: tiny hysteresis gap (occupied_ratio=1e-13, free_ratio=0) must keep repeated empty frames free.
    auto g = vb::create_analyzer("slot_coverage", err);
    CHECK(g->configure(R"({"occupied_ratio":1e-13,"free_ratio":0,"hold_s":0,"slots":[{"id":"A","polygon":[[0,0],[1,0],[1,1],[0,1]]}]})", err));
    std::vector<vb::AnalyzerEvent> gevs;
    g->on_frame(unit_meta(1, 0.0), {}, nullptr, gevs);
    CHECK(gevs.size() == 1 && vb::json_parse(gevs[0].fields_json).at("state") == "free");
    gevs.clear();
    g->on_frame(unit_meta(2, 1.0), {}, nullptr, gevs);
    g->on_frame(unit_meta(3, 2.0), {}, nullptr, gevs);
    CHECK(gevs.empty());

    // R5 M1: valid coverage in hysteresis band (0.25) alongside NaN eligible track
    // must cancel pending vacancy so t=4 does not emit occupied->free prematurely.
    auto hb = vb::create_analyzer("slot_coverage", err);
    CHECK(hb->configure(R"({"occupied_ratio":0.35,"free_ratio":0.15,"hold_s":3.0,"slots":[{"id":"s","polygon":[[0,0],[1,0],[1,1],[0,1]]}]})", err));
    std::vector<vb::AnalyzerEvent> hbevs;
    hb->on_frame(unit_meta(1, 0.0), {make_tr(1, 0.5f, 0.5f, 1.0f, 1.0f)}, nullptr, hbevs);
    CHECK(hbevs.size() == 1 && vb::json_parse(hbevs[0].fields_json).at("state") == "occupied");
    hbevs.clear();
    hb->on_frame(unit_meta(2, 1.0), {}, nullptr, hbevs);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    hb->on_frame(unit_meta(3, 2.0), {
        make_tr(2, 0.5f, 0.5f, 0.5f, 1.0f),  // lower-half coverage = 0.25 (hysteresis band)
        make_tr(3, nan, 0.5f, 1.0f, 1.0f),
    }, nullptr, hbevs);
    hb->on_frame(unit_meta(4, 4.0), {}, nullptr, hbevs);
    CHECK(hbevs.empty());
    hb->on_frame(unit_meta(5, 6.99), {}, nullptr, hbevs);
    CHECK(hbevs.empty());
    hb->on_frame(unit_meta(6, 7.0), {}, nullptr, hbevs);
    CHECK(hbevs.size() == 1 && vb::json_parse(hbevs[0].fields_json).at("state") == "free");

    // R5 m1: canonicalized winding/rotation yields identical classification even on narrow gap.
    const std::vector<std::array<double, 2>> narrow_base{
        {0.0625, 0.062499428167939186},
        {0.953125, 0.9531244281679392},
        {0.9375, 0.9375005718320608},
        {0.046875, 0.046875571832060814},
    };
    std::string ref_state;
    double ref_cov = 0.0;
    for (int dir : {1, -1}) {
        for (size_t rot = 0; rot < 4; ++rot) {
            vb::Json poly = vb::Json::array();
            for (size_t k = 0; k < 4; ++k) {
                const auto& pt = narrow_base[dir == 1 ? (rot + k) % 4 : (rot + 4 - k) % 4];
                poly.push_back(vb::Json::array({pt[0], pt[1]}));
            }
            auto nr = vb::create_analyzer("slot_coverage", err);
            vb::Json cfg{{"occupied_ratio", 0.5}, {"free_ratio", 0.49999999999999}, {"hold_s", 0.0},
                         {"slots", vb::Json::array({{{"id", "D"}, {"polygon", poly}}})}};
            CHECK(nr->configure(cfg.dump(), err));
            std::vector<vb::AnalyzerEvent> nrevs;
            nr->on_frame(unit_meta(1, 0.0), {make_tr(4, 0.5f, 0.5f, 1.0f, 1.0f)}, nullptr, nrevs);
            CHECK(nrevs.size() == 1);
            const auto nj = vb::json_parse(nrevs[0].fields_json);
            if (dir == 1 && rot == 0) {
                ref_state = nj.at("state").get<std::string>();
                ref_cov = nj.at("coverage").get<double>();
            } else {
                CHECK(nj.at("state").get<std::string>() == ref_state);
                CHECK(nj.at("coverage").get<double>() == ref_cov);
            }
        }
    }

    // R5 m2: tiny positive hold_s=1e-10 must NOT transition with zero elapsed time.
    auto th = vb::create_analyzer("slot_coverage", err);
    CHECK(th->configure(R"({"hold_s":1e-10,"slots":[{"id":"t","polygon":[[0,0],[1,0],[1,1],[0,1]]}]})", err));
    std::vector<vb::AnalyzerEvent> thevs;
    th->on_frame(unit_meta(1, 0.0), {}, nullptr, thevs);
    CHECK(thevs.size() == 1 && vb::json_parse(thevs[0].fields_json).at("state") == "free");
    thevs.clear();
    th->on_frame(unit_meta(2, 1.0), {make_tr(1, 0.5f, 0.5f, 1.0f, 1.0f)}, nullptr, thevs);
    th->on_frame(unit_meta(3, 1.0), {make_tr(1, 0.5f, 0.5f, 1.0f, 1.0f)}, nullptr, thevs);
    CHECK(thevs.empty());
    th->on_frame(unit_meta(4, 1.0 + 1e-9), {make_tr(1, 0.5f, 0.5f, 1.0f, 1.0f)}, nullptr, thevs);
    CHECK(thevs.size() == 1 && vb::json_parse(thevs[0].fields_json).at("state") == "occupied");

    // Fractional hold deadline: 1.2 - 1.0 == 0.19999999999999996 must satisfy hold_s=0.2.
    CHECK(a->configure(R"({"slots":[{"id":"f","polygon":[[0,0],[1,0],[1,1],[0,1]]}],"hold_s":0.2})", err));
    std::vector<vb::AnalyzerEvent> evs;
    a->on_frame(unit_meta(1, 0.0), {}, nullptr, evs);
    CHECK(evs.size() == 1 && vb::json_parse(evs[0].fields_json).at("state") == "free");
    evs.clear();
    a->on_frame(unit_meta(2, 1.0), {make_tr(5, 0.5f, 0.5f, 1.0f, 1.0f)}, nullptr, evs);
    CHECK(evs.empty());
    a->on_frame(unit_meta(3, 1.1999), {make_tr(5, 0.5f, 0.5f, 1.0f, 1.0f)}, nullptr, evs);
    CHECK(evs.empty());
    a->on_frame(unit_meta(4, 1.2), {make_tr(5, 0.5f, 0.5f, 1.0f, 1.0f)}, nullptr, evs);
    CHECK(evs.size() == 1 && vb::json_parse(evs[0].fields_json).at("state") == "occupied");
    evs.clear();

    // R3 m3: long-uptime (~194 days) fractional hold deadline must transition at 16777216.4.
    auto u = vb::create_analyzer("slot_coverage", err);
    CHECK(u->configure(R"({"slots":[{"id":"u","polygon":[[0,0],[1,0],[1,1],[0,1]]}],"hold_s":0.4})", err));
    u->on_frame(unit_meta(1, 16777215.0), {}, nullptr, evs);
    CHECK(evs.size() == 1 && vb::json_parse(evs[0].fields_json).at("state") == "free");
    evs.clear();
    u->on_frame(unit_meta(2, 16777216.0), {make_tr(6, 0.5f, 0.5f, 1.0f, 1.0f)}, nullptr, evs);
    CHECK(evs.empty());
    u->on_frame(unit_meta(3, 16777216.3999), {make_tr(6, 0.5f, 0.5f, 1.0f, 1.0f)}, nullptr, evs);
    CHECK(evs.empty());
    u->on_frame(unit_meta(4, 16777216.4), {make_tr(6, 0.5f, 0.5f, 1.0f, 1.0f)}, nullptr, evs);
    CHECK(evs.size() == 1 && vb::json_parse(evs[0].fields_json).at("state") == "occupied");
}

void test_per_slot_hold_precedence() {
    struct Case {
        const char* override_json;
        double occ_hold;
        double free_hold;
    };
    const Case cases[] = {
        {R"("hold_s":1)", 1.0, 1.0},
        {R"("occupied_hold_s":1)", 1.0, 7.0},
        {R"("occupied_hold_s":1,"free_hold_s":null)", 1.0, 1.0},
        {R"("hold_s":1,"occupied_hold_s":5)", 1.0, 1.0},
    };
    for (const auto& tc : cases) {
        std::string err;
        auto a = vb::create_analyzer("slot_coverage", err);
        const std::string cfg = std::string(R"({"hold_s":3,"free_hold_s":7,"slots":[{"id":"s","polygon":[[0,0],[1,0],[1,1],[0,1]],)") +
                                tc.override_json + "}]}";
        CHECK(a->configure(cfg, err));
        std::vector<vb::AnalyzerEvent> evs;
        a->on_frame(unit_meta(1, 0.0), {}, nullptr, evs);
        CHECK(evs.size() == 1 && vb::json_parse(evs[0].fields_json).at("state") == "free");
        evs.clear();
        a->on_frame(unit_meta(2, 1.0), {make_tr(1, 0.5f, 0.5f, 1.0f, 1.0f)}, nullptr, evs);
        CHECK(evs.empty());
        a->on_frame(unit_meta(3, 1.0 + tc.occ_hold - 0.01), {make_tr(1, 0.5f, 0.5f, 1.0f, 1.0f)}, nullptr, evs);
        CHECK(evs.empty());
        a->on_frame(unit_meta(4, 1.0 + tc.occ_hold), {make_tr(1, 0.5f, 0.5f, 1.0f, 1.0f)}, nullptr, evs);
        CHECK(evs.size() == 1 && vb::json_parse(evs[0].fields_json).at("state") == "occupied");
        evs.clear();
        const double t_leave = 1.0 + tc.occ_hold + 1.0;
        a->on_frame(unit_meta(5, t_leave), {}, nullptr, evs);
        CHECK(evs.empty());
        a->on_frame(unit_meta(6, t_leave + tc.free_hold - 0.01), {}, nullptr, evs);
        CHECK(evs.empty());
        a->on_frame(unit_meta(7, t_leave + tc.free_hold), {}, nullptr, evs);
        CHECK(evs.size() == 1 && vb::json_parse(evs[0].fields_json).at("state") == "free");
    }
}

void test_precision_and_bounds() {
    std::string err;
    // Exact binary-representable hysteresis boundaries: 0.35 and 0.15.
    auto a = vb::create_analyzer("slot_coverage", err);
    CHECK(a != nullptr);
    CHECK(a->configure(R"({"slots":[{"id":"s","polygon":[[0,0],[0.625,0],[0.625,1],[0,1]]}],"hold_s":0.0})", err));
    std::vector<vb::AnalyzerEvent> evs;
    a->on_frame(unit_meta(1, 0.0), {}, nullptr, evs);
    CHECK(evs.size() == 1 && vb::json_parse(evs[0].fields_json).at("state") == "free");
    evs.clear();
    // 0.4375 * 0.5 / 0.625 = exact 0.35 -> occupied
    a->on_frame(unit_meta(2, 1.0), {make_tr(3, 0.3125f, 0.5f, 0.4375f, 1.0f)}, nullptr, evs);
    CHECK(evs.size() == 1);
    CHECK(evs[0].track_id == 3);
    CHECK(vb::json_parse(evs[0].fields_json).at("state") == "occupied");
    CHECK_NEAR(vb::json_parse(evs[0].fields_json).at("coverage").get<double>(), 0.35, 1e-12);
    evs.clear();
    // 0.1875 * 0.5 / 0.625 = exact 0.15 -> free
    a->on_frame(unit_meta(3, 2.0), {make_tr(3, 0.3125f, 0.5f, 0.1875f, 1.0f)}, nullptr, evs);
    CHECK(evs.size() == 1);
    CHECK(evs[0].track_id == 0);
    CHECK(vb::json_parse(evs[0].fields_json).at("state") == "free");
    CHECK_NEAR(vb::json_parse(evs[0].fields_json).at("coverage").get<double>(), 0.15, 1e-12);
    evs.clear();

    // Thin triangle coverage must be clamped to <= 1.0.
    auto t = vb::create_analyzer("slot_coverage", err);
    CHECK(t->configure(R"({"slots":[{"id":"thin","polygon":[[0.5,0.49999997],[0.9905,0.99],[0.5,0.50001]]}],"hold_s":0.0})", err));
    t->on_frame(unit_meta(1, 0.0), {make_tr(9, 0.5f, 0.5f, 1.0f, 1.0f)}, nullptr, evs);
    CHECK(evs.size() == 1);
    const double cov = vb::json_parse(evs[0].fields_json).at("coverage").get<double>();
    CHECK(cov >= 0.0 && cov <= 1.0);
}

void test_classes_precedence_reconfigure_and_competing_tracks() {
    std::string err;
    auto a = vb::create_analyzer("slot_coverage", err);
    CHECK(a->configure(R"({"classes":[1],"hold_s":1.0,"occupied_hold_s":5.0,"free_hold_s":2.0,"slots":[
        {"id":"s1","polygon":[[0,0],[1,0],[1,1],[0,1]],"classes":[2]},
        {"id":"s2","polygon":[[0,0],[1,0],[1,1],[0,1]],"classes":[]}
    ]})", err));
    std::vector<vb::AnalyzerEvent> evs;
    // Frame 1: class 1 hits s2 only (empty override inherits global [1]); s1 requires [2]. Missed track ignored.
    a->on_frame(unit_meta(1, 0.0), {
        make_tr(11, 0.5f, 0.5f, 1.0f, 1.0f, 1, 0),
        make_tr(12, 0.5f, 0.5f, 1.0f, 1.0f, 2, 1),
    }, nullptr, evs);
    CHECK(evs.size() == 2);
    CHECK(vb::json_parse(evs[0].fields_json).at("slot_id") == "s1");
    CHECK(vb::json_parse(evs[0].fields_json).at("state") == "free");
    CHECK(vb::json_parse(evs[1].fields_json).at("slot_id") == "s2");
    CHECK(vb::json_parse(evs[1].fields_json).at("state") == "occupied");
    evs.clear();

    // Verify hold_s (1.0) takes precedence over occupied_hold_s (5.0), and free_hold_s (2.0) governs s2 exit.
    a->on_frame(unit_meta(2, 1.0), {make_tr(21, 0.5f, 0.5f, 1.0f, 1.0f, 2, 0)}, nullptr, evs);
    CHECK(evs.empty());
    a->on_frame(unit_meta(3, 1.99), {make_tr(21, 0.5f, 0.5f, 1.0f, 1.0f, 2, 0)}, nullptr, evs);
    CHECK(evs.empty());
    a->on_frame(unit_meta(4, 2.0), {make_tr(21, 0.5f, 0.5f, 1.0f, 1.0f, 2, 0)}, nullptr, evs);
    CHECK(evs.size() == 1);
    CHECK(vb::json_parse(evs[0].fields_json).at("slot_id") == "s1");
    CHECK(vb::json_parse(evs[0].fields_json).at("state") == "occupied");
    CHECK(evs[0].track_id == 21);
    evs.clear();
    a->on_frame(unit_meta(5, 2.99), {make_tr(21, 0.5f, 0.5f, 1.0f, 1.0f, 2, 0)}, nullptr, evs);
    CHECK(evs.empty());
    a->on_frame(unit_meta(6, 3.0), {make_tr(21, 0.5f, 0.5f, 1.0f, 1.0f, 2, 0)}, nullptr, evs);
    CHECK(evs.size() == 1);
    CHECK(vb::json_parse(evs[0].fields_json).at("slot_id") == "s2");
    CHECK(vb::json_parse(evs[0].fields_json).at("state") == "free");
    evs.clear();

    // Polygon equivalence (reversed winding + cyclic rotation) preserves state, and
    // failed reconfigure with valid first slot + invalid second slot rolls back cleanly.
    CHECK(!a->configure(R"({"slots":[
        {"id":"s1","polygon":[[1,1],[0,1],[0,0],[1,0]]},
        {"id":"bad","polygon":[[0,0],[0.5,0],[0.5,0.5],[0.4,0.1]]}
    ]})", err));
    CHECK(a->configure(R"({"slots":[
        {"id":"s1","polygon":[[1,1],[1,0],[0,0],[0,1]]}
    ],"hold_s":1.0})", err));
    // s1 stayed occupied; empty frame should NOT emit unknown->free.
    a->on_frame(unit_meta(7, 4.0), {}, nullptr, evs);
    CHECK(evs.empty());

    // Competing tracks: higher coverage wins; equal coverage keeps first track.
    auto c = vb::create_analyzer("slot_coverage", err);
    CHECK(c->configure(R"({"slots":[{"id":"s","polygon":[[0,0],[1,0],[1,1],[0,1]]}],"hold_s":0.0})", err));
    c->on_frame(unit_meta(1, 0.0), {
        make_tr(10, 0.5f, 0.5f, 0.8f, 1.0f),
        make_tr(20, 0.5f, 0.5f, 1.0f, 1.0f),
        make_tr(30, 0.5f, 0.5f, 1.0f, 1.0f),
    }, nullptr, evs);
    CHECK(evs.size() == 1);
    CHECK(evs[0].track_id == 20);
    CHECK_NEAR(vb::json_parse(evs[0].fields_json).at("coverage").get<double>(), 0.5, 1e-12);
}

}  // namespace

int main(int argc, char** argv) {
    test_geometry();
    if (argc < 2) return 2;
    std::string err;
    for (const char* name : {"slot_basic.json", "slot_m41_geometry.json", "slot_m41_hold.json",
                             "slot_m41_reconfigure.json", "slot_m41_clip_lower_occupied.json",
                             "slot_m41_triangle_coverage.json", "slot_m41_default_hold.json",
                             "slot_m41_pending_transaction.json"}) {
        auto a = vb::create_analyzer("slot_coverage", err);
        CHECK(a != nullptr);
        CHECK(!a->needs_tracks());
        auto j = vb::json_parse(read_file(std::string(argv[1]) + "/" + name));
        auto r = vb_fixture::run_analyzer_fixture(*a, j);
        if (!r.ok) {
            std::fprintf(stderr, "%s: FAIL: %s\n", name, r.fail.c_str());
            return 1;
        }
        std::printf("%s: OK\n", name);
    }
    for (const char* name : {"slot_invalid.json", "slot_m41_invalid.json",
                             "slot_m41_classes_uint64_max.json",
                             "slot_m41_classes_uint64_max_minus_1.json",
                             "slot_m41_classes_null.json"}) {
        auto bad = vb::create_analyzer("slot_coverage", err);
        CHECK(bad != nullptr);
        auto bj = vb::json_parse(read_file(std::string(argv[1]) + "/" + name));
        auto br = vb_fixture::run_analyzer_fixture(*bad, bj);
        if (!br.ok) {
            std::fprintf(stderr, "%s: FAIL: %s\n", name, br.fail.c_str());
            return 1;
        }
        std::printf("%s: OK\n", name);
    }

    auto strict = vb::create_analyzer("slot_coverage", err);
    CHECK(strict != nullptr);
    std::string strict_err;
    CHECK(!strict->configure(R"({"slots":[{"id":"dot.id","polygon":[[0,0],[1,0],[1,1],[0,1]]}],"free_ratio":0.35,"occupied_ratio":0.35})", strict_err));
    CHECK(!strict->configure(R"({"slots":[{"id":"x","polygon":[[0,0],[1,0],[1,1],[0,1]]}],"hold_s":"3"})", strict_err));
    CHECK(!strict->configure(R"({"slots":[{"id":"x","polygon":[[0,0],[1,0],[1,1],[0,1]]}],"hold_s":1.0,"occupied_hold_s":"bad"})", strict_err));
    CHECK(!strict->configure(R"({"slots":[{"id":"x","polygon":[[0,0],[1,0],[1,1],[0,1]]}],"free_hold_s":-1})", strict_err));
    CHECK(!strict->configure(R"({"slots":[{"id":"x","polygon":[[0,0],[1,0],[1,1],[0,1]]}],"classes":null})", strict_err));
    CHECK(strict_err.find("classes must be an array of ints") != std::string::npos);
    CHECK(strict->configure(R"({"slots":[{"id":"x","polygon":[[0,0],[1,0],[1,1],[0,1]],"classes":[-2147483648,2147483647]}],"classes":[-2147483648,2147483647]})", strict_err));
    CHECK(!strict->configure(R"({"slots":[{"id":"x","polygon":[[0,0],[1,0],[1,1],[0,1]]}],"classes":[2147483648]})", strict_err));
    CHECK(!strict->configure(R"({"slots":[{"id":"x","polygon":[[0,0],[1,0],[1,1],[0,1]],"classes":[2147483648]}]})", strict_err));
    CHECK(!strict->configure(R"({"slots":[{"id":"x","polygon":[[0,0],[1,0],[1,1],[0,1]]}],"classes":[18446744073709551615]})", strict_err));
    CHECK(!strict->configure(R"({"slots":[{"id":"x","polygon":[[0,0],[1,0],[1,1],[0,1]]}],"classes":[18446744073709551614]})", strict_err));
    CHECK(!strict->configure(R"({"slots":[{"id":"x","polygon":[[0,0],[1,0],[1,1],[0,1]]}],"classes":[-2147483649]})", strict_err));
    CHECK(!strict->configure(R"({"slots":[{"id":"x","polygon":[[0,0],[1,0],[1,1],[0,1]]}],"classes":[1.0]})", strict_err));
    CHECK(!strict->configure(R"({"slots":[{"id":"bad id","polygon":[[0,0],[1,0],[1,1],[0,1]]}]})", strict_err));
    CHECK(!strict->configure(R"({"slots":[{"id":"bad","polygon":[[0.5,0.05],[0.62,0.4],[0.98,0.4],[0.69,0.62],[0.82,0.96],[0.5,0.75],[0.18,0.96],[0.31,0.62],[0.02,0.4],[0.38,0.4]]}]})", strict_err));
    CHECK(strict_err == "slot bad: polygon not convex");

    test_clock_and_invalid_inputs();
    test_double_polygon_validation_and_fractional_hold();
    test_per_slot_hold_precedence();
    test_precision_and_bounds();
    test_classes_precedence_reconfigure_and_competing_tracks();
    return 0;
}
