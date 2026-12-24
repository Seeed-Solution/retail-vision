// M1.5 tracker test: reproduces the retail-vision behaviour fixture
// core-py/retail_core/tests/fixtures/tracker_sequence.json (expectations from
// the authoritative C++ person_tracker) plus the generic-tracker cases in
// contracts/fixtures/vb/tracker_generic.json.
//
// Note on ids: the retail fixture predates the base track_id semantics
// (§6.2: ids start at 1, 0 = unmatched), so its 0-based expectations are
// compared with a +1 offset.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

#include "check.h"
#include "vb/analyzer.h"
#include "vb/json.h"
#include "vb/letterbox.h"
#include "vb/tracker.h"

namespace {

vb::TrackerConfig config_from_json(const vb::Json& j) {
    vb::TrackerConfig c;
    if (j.contains("iou_threshold")) c.iou_threshold = j.at("iou_threshold").get<float>();
    if (j.contains("dist_threshold")) c.dist_threshold = j.at("dist_threshold").get<float>();
    if (j.contains("max_misses")) c.max_misses = j.at("max_misses").get<int>();
    if (j.contains("max_lost_s")) c.max_lost_s = j.at("max_lost_s").get<float>();
    if (j.contains("min_hits")) c.min_hits = j.at("min_hits").get<int>();
    if (j.contains("class_aware")) c.class_aware = j.at("class_aware").get<bool>();
    if (j.contains("class_groups")) c.class_groups = j.at("class_groups").get<vb::ClassGroups>();
    if (j.contains("anchor") && j.at("anchor").get<std::string>() == "bottom_center") {
        c.anchor = vb::TrackerConfig::BottomCenter;
    }
    return c;
}

std::vector<uint32_t> visible_ids(const std::vector<vb::Track>& alive) {
    std::vector<uint32_t> ids;
    for (const auto& t : alive) {
        if (t.misses == 0) ids.push_back(t.track_id);  // "visible" in the retail sense
    }
    return ids;  // alive is in ascending-id order
}

void run_retail_sequence(const vb::Json& j) {
    const double fps = j.at("fps").get<double>();
    vb::Tracker tr(vb::TrackerConfig{});
    std::vector<uint32_t> removed;
    size_t ei = 0;
    const auto& expect = j.at("expect_frames");
    const auto& frames = j.at("frames");
    for (size_t f = 0; f < frames.size(); ++f) {
        std::vector<vb::Detection> dets;
        for (const auto& d : frames[f]) {
            vb::Detection det;
            det.cx = d[0].get<float>();
            det.cy = d[1].get<float>();
            det.w = d[2].get<float>();
            det.h = d[3].get<float>();
            det.score = d[4].get<float>();
            det.class_id = 0;
            dets.push_back(det);
        }
        const std::vector<vb::Track>& alive =
            tr.update(dets, {}, static_cast<double>(f) / fps, removed);
        if (ei < expect.size() && expect[ei].at("frame").get<size_t>() == f) {
            auto got = visible_ids(alive);
            std::vector<uint32_t> want;
            for (int id : expect[ei].at("track_ids")) want.push_back(static_cast<uint32_t>(id + 1));
            CHECK(got == want);
            ++ei;
        }
    }
    CHECK(ei == expect.size());
    std::printf("  retail sequence: %zu frames, %zu checkpoints OK\n", frames.size(), expect.size());
}

void run_generic_cases(const vb::Json& j) {
    for (const auto& c : j.at("cases")) {
        const std::string name = c.at("name").get<std::string>();
        const double fps = c.at("fps").get<double>();
        vb::Tracker tr(config_from_json(c.value("config", vb::Json::object())));
        std::vector<uint32_t> removed;
        struct Rem { size_t frame; std::vector<uint32_t> ids; };
        std::vector<Rem> rems;
        for (const auto& e : c.value("expect_removed", vb::Json::array())) {
            Rem r{e.at("frame").get<size_t>(), {}};
            for (uint32_t id : e.at("removed")) r.ids.push_back(id);
            std::sort(r.ids.begin(), r.ids.end());
            rems.push_back(r);
        }
        size_t ei = 0, ri = 0;
        const auto& expect = c.at("expect");
        const auto& frames = c.at("frames");
        for (size_t f = 0; f < frames.size(); ++f) {
            std::vector<vb::Detection> dets;
            for (const auto& d : frames[f]) {
                vb::Detection det;
                det.cx = d[0].get<float>();
                det.cy = d[1].get<float>();
                det.w = d[2].get<float>();
                det.h = d[3].get<float>();
                det.score = d[4].get<float>();
                det.class_id = d.size() > 5 ? d[5].get<int>() : 0;
                dets.push_back(det);
            }
            const std::vector<vb::Track>& alive =
                tr.update(dets, {}, static_cast<double>(f) / fps, removed);
            if (ei < expect.size() && expect[ei].at("frame").get<size_t>() == f) {
                auto got = visible_ids(alive);
                std::vector<uint32_t> want;
                for (uint32_t id : expect[ei].at("track_ids")) want.push_back(id);
                CHECK(got == want);
                if (expect[ei].contains("det_track_ids")) {
                    std::vector<uint32_t> got_dets, want_dets;
                    for (const auto& d : dets) got_dets.push_back(d.track_id);
                    for (uint32_t id : expect[ei].at("det_track_ids")) want_dets.push_back(id);
                    CHECK(got_dets == want_dets);
                }
                ++ei;
            }
            if (ri < rems.size() && rems[ri].frame == f) {
                auto got = removed;
                std::sort(got.begin(), got.end());
                CHECK(got == rems[ri].ids);
                ++ri;
            }
        }
        CHECK(ei == expect.size());
        CHECK(ri == rems.size());
        std::printf("  case %s: OK\n", name.c_str());
    }
}

void check_anchor_cases_differ(const vb::Json& j) {
    // M1.5 review finding / M1.9 fix: the anchor_center_no_fallback_match and
    // anchor_bottom_center_fallback_match pair must assign different ids on
    // frame 1 (the anchors change the fallback reference point only).
    std::vector<uint32_t> center, bottom;
    for (const auto& c : j.at("cases")) {
        const std::string name = c.at("name").get<std::string>();
        if (name != "anchor_center_no_fallback_match" &&
            name != "anchor_bottom_center_fallback_match")
            continue;
        for (const auto& e : c.at("expect"))
            if (e.at("frame").get<size_t>() == 1)
                for (uint32_t id : e.at("track_ids"))
                    (name.rfind("anchor_center", 0) == 0 ? center : bottom)
                        .push_back(id);
    }
    CHECK(!center.empty() && !bottom.empty());
    CHECK(center != bottom);
    std::printf("  anchor pair: center -> id %u, bottom_center -> id %u (differ)\n",
                center[0], bottom[0]);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: test_tracker <tracker_sequence.json> <tracker_generic.json>\n");
        return 2;
    }
    std::printf("retail fixture (%s):\n", argv[1]);
    run_retail_sequence(vb::json_parse(read_file(argv[1])));
    std::printf("generic fixture (%s):\n", argv[2]);
    run_generic_cases(vb::json_parse(read_file(argv[2])));
    check_anchor_cases_differ(vb::json_parse(read_file(argv[2])));

    // reset(): ids restart from 1
    {
        vb::Tracker tr;
        std::vector<uint32_t> removed;
        std::vector<vb::Detection> d{{0.5f, 0.5f, 0.1f, 0.1f, 0.9f, 0}};
        const auto& a1 = tr.update(d, {}, 0.0, removed);
        CHECK(a1.size() == 1 && a1[0].track_id == 1);
        tr.reset();
        const auto& a2 = tr.update(d, {}, 1.0, removed);
        CHECK(a2.size() == 1 && a2[0].track_id == 1);
        // unmatched dets always receive a non-zero id (0 is reserved)
        CHECK(d[0].track_id == 1);
    }
    // keypoints follow the detection into the track
    {
        vb::Tracker tr;
        std::vector<uint32_t> removed;
        std::vector<vb::Detection> d{{0.5f, 0.5f, 0.1f, 0.1f, 0.9f, 0}};
        d[0].kpt_offset = 0;
        d[0].kpt_count = 2;
        std::vector<vb::Keypoint> kp{{0.4f, 0.4f, 0.9f}, {0.6f, 0.6f, 0.8f}};
        const auto& alive = tr.update(d, kp, 0.0, removed);
        CHECK(alive.size() == 1 && alive[0].kpts.size() == 2);
        CHECK_NEAR(alive[0].kpts[1].x, 0.6f, 1e-6);
    }
    // M2 end-to-end: Tracker(BottomCenter) -> line_cross at 2 fps with height growth
    // where bottom-anchor displacement is 0.16 > dist_threshold (0.15) while IoU is
    // 0.2424 and box-center displacement is 0.09 <= 0.15.
    {
        for (float final_cy : {0.56f, 0.58f}) {
            vb::TrackerConfig tc;
            tc.anchor = vb::TrackerConfig::BottomCenter;
            vb::Tracker tr(tc);
            std::string err;
            auto lc = vb::create_analyzer("line_cross", err);
            CHECK(lc != nullptr);
            CHECK(lc->configure(
                R"({"lines":[{"id":"L","a":[0,0.62],"b":[1,0.62]}],"band":0.03,"min_track_frames":3,"min_travel":0.06})",
                err));
            std::vector<std::vector<vb::Detection>> seq = {
                {{0.5f, 0.475f, 0.2f, 0.15f, 0.9f, 2}},
                {{0.5f, 0.49f, 0.2f, 0.18f, 0.9f, 2}},
                {{0.5f, final_cy, 0.4f, 0.32f, 0.9f, 2}},
            };
            std::vector<vb::AnalyzerEvent> events;
            vb::LetterboxGeom geom = vb::letterbox_fit(1000, 1000, 1000, 1000, vb::Align::Center);
            for (size_t f = 0; f < seq.size(); ++f) {
                std::vector<uint32_t> removed;
                const auto& alive = tr.update(seq[f], {}, static_cast<double>(f) * 0.5, removed);
                CHECK(seq[f][0].track_id == 1);
                vb::FrameMeta m{};
                m.seq = f + 1;
                m.t_mono_s = static_cast<double>(f) * 0.5;
                m.wall_ms = m.t_mono_s * 1000.0;
                m.geom = geom;
                lc->on_frame(m, alive, nullptr, events);
            }
            CHECK(events.size() == 1);
            CHECK(events[0].type == "line_cross" && events[0].track_id == 1);
            vb::Json fj = vb::Json::parse(events[0].fields_json);
            CHECK(fj.at("direction").get<std::string>() == "backward");
        }
    }
    // m4: NaN thresholds fail closed (tested after 6 misses so pass-2 fallback
    // cannot mask the guard, and with identical boxes for iou_threshold so the
    // weak-edge distance veto cannot mask it).
    {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        vb::TrackerConfig tc_iou;
        tc_iou.max_misses = 10;
        tc_iou.iou_threshold = nan;
        vb::Tracker tr_iou(tc_iou);
        std::vector<uint32_t> removed;
        std::vector<vb::Detection> d0{{0.5f, 0.5f, 0.2f, 0.2f, 0.9f, 0}};
        std::vector<vb::Detection> d1{{0.5f, 0.5f, 0.2f, 0.2f, 0.9f, 0}};
        tr_iou.update(d0, {}, 0.0, removed);
        for (int f = 1; f <= 6; ++f) {
            std::vector<vb::Detection> empty;
            tr_iou.update(empty, {}, f * 0.1, removed);
        }
        tr_iou.update(d1, {}, 0.7, removed);
        CHECK(d1[0].track_id == 2);

        vb::TrackerConfig tc_dist;
        tc_dist.max_misses = 10;
        tc_dist.dist_threshold = nan;
        vb::Tracker tr_dist(tc_dist);
        std::vector<vb::Detection> w0{{0.5f, 0.5f, 0.2f, 0.2f, 0.9f, 0}};
        std::vector<vb::Detection> w1{{0.5f, 0.5f, 0.4f, 0.4f, 0.9f, 0}};
        tr_dist.update(w0, {}, 0.0, removed);
        for (int f = 1; f <= 6; ++f) {
            std::vector<vb::Detection> empty;
            tr_dist.update(empty, {}, f * 0.1, removed);
        }
        tr_dist.update(w1, {}, 0.7, removed);
        CHECK(w1[0].track_id == 2);
    }
    // M1-R2: no greedy cliff at component size > 128 (exact Hungarian on 129x129).
    {
        vb::Tracker tr;
        std::vector<uint32_t> removed;
        std::vector<vb::Detection> f0, f1;
        f0.push_back({0.30f, 0.50f, 0.20f, 0.20f, 0.9f, 0});
        for (int i = 0; i < 128; ++i) f0.push_back({0.42f, 0.50f, 0.20f, 0.20f, 0.9f, 0});
        f1.push_back({0.39f, 0.50f, 0.20f, 0.20f, 0.9f, 0});
        f1.push_back({0.51f, 0.50f, 0.20f, 0.20f, 0.9f, 0});
        for (int i = 0; i < 127; ++i) f1.push_back({0.42f, 0.50f, 0.20f, 0.20f, 0.9f, 0});
        const auto& a0 = tr.update(f0, {}, 0.0, removed);
        CHECK(a0.size() == 129);
        const auto& a1 = tr.update(f1, {}, 0.1, removed);
        auto ids = visible_ids(a1);
        CHECK(ids.size() == 129 && ids.front() == 1 && ids.back() == 129);
    }
    // m1-R2: exact binary 2^40 scaling preserves float32 near-ties.
    {
        vb::Tracker tr;
        std::vector<uint32_t> removed;
        std::vector<vb::Detection> f0{
            {static_cast<float>(0.3146356507100143), 0.50f, 0.20f, 0.20f, 0.9f, 0},
            {static_cast<float>(0.31466385609892156), 0.50f, 0.20f, 0.20f, 0.9f, 0},
        };
        std::vector<vb::Detection> f1{
            {static_cast<float>(0.4447051221488825), 0.50f, 0.20f, 0.20f, 0.9f, 0},
            {static_cast<float>(0.44474855194782653), 0.50f, 0.20f, 0.20f, 0.9f, 0},
        };
        tr.update(f0, {}, 0.0, removed);
        tr.update(f1, {}, 0.1, removed);
        CHECK(f1[0].track_id == 2 && f1[1].track_id == 1);
    }
    // m3-R2: rectangular Hungarian orientations + disconnected noncontiguous indices.
    {
        vb::Tracker tr_wide;
        std::vector<uint32_t> removed;
        std::vector<vb::Detection> f0{
            {0.30f, 0.50f, 0.20f, 0.20f, 0.9f, 0},
            {0.42f, 0.50f, 0.20f, 0.20f, 0.9f, 0},
            {0.52f, 0.50f, 0.20f, 0.20f, 0.9f, 0},
        };
        std::vector<vb::Detection> f1{
            {0.51f, 0.50f, 0.20f, 0.20f, 0.9f, 0},
            {0.39f, 0.50f, 0.20f, 0.20f, 0.9f, 0},
        };
        tr_wide.update(f0, {}, 0.0, removed);
        tr_wide.update(f1, {}, 0.1, removed);
        CHECK(f1[0].track_id == 3 && f1[1].track_id == 2);

        vb::Tracker tr_tall;
        std::vector<vb::Detection> g0{
            {0.51f, 0.50f, 0.20f, 0.20f, 0.9f, 0},
            {0.39f, 0.50f, 0.20f, 0.20f, 0.9f, 0},
        };
        std::vector<vb::Detection> g1{
            {0.30f, 0.50f, 0.20f, 0.20f, 0.9f, 0},
            {0.42f, 0.50f, 0.20f, 0.20f, 0.9f, 0},
            {0.52f, 0.50f, 0.20f, 0.20f, 0.9f, 0},
        };
        tr_tall.update(g0, {}, 0.0, removed);
        tr_tall.update(g1, {}, 0.1, removed);
        CHECK(g1[0].track_id == 3 && g1[1].track_id == 2 && g1[2].track_id == 1);

        // Two disconnected 2x2 components with interleaved global indices.
        vb::Tracker tr_disc;
        std::vector<vb::Detection> h0{
            {0.10f, 0.20f, 0.10f, 0.10f, 0.9f, 0},
            {0.70f, 0.80f, 0.10f, 0.10f, 0.9f, 0},
            {0.16f, 0.20f, 0.10f, 0.10f, 0.9f, 0},
            {0.76f, 0.80f, 0.10f, 0.10f, 0.9f, 0},
        };
        std::vector<vb::Detection> h1{
            {0.745f, 0.80f, 0.10f, 0.10f, 0.9f, 0},
            {0.145f, 0.20f, 0.10f, 0.10f, 0.9f, 0},
            {0.205f, 0.20f, 0.10f, 0.10f, 0.9f, 0},
            {0.805f, 0.80f, 0.10f, 0.10f, 0.9f, 0},
        };
        tr_disc.update(h0, {}, 0.0, removed);
        tr_disc.update(h1, {}, 0.1, removed);
        CHECK(h1[0].track_id == 2 && h1[1].track_id == 1 &&
              h1[2].track_id == 3 && h1[3].track_id == 4);
    }
    // Strong match must NOT be sacrificed for two weak overlaps whose sum is lower
    // (mirrors trace_run4_b_swap frame 10): T2->D1 (0.8605) > T1->D1 (0.3115) + T2->D2 (0.3559).
    // Pass 1 keeps T2->D1, and pass 2 matches T1->D2 by distance or leaves T1 coasting.
    {
        vb::Tracker tr;
        std::vector<uint32_t> removed;
        std::vector<vb::Detection> f0{
            {0.30f, 0.50f, 0.20f, 0.20f, 0.9f, 0},
            {0.42f, 0.50f, 0.20f, 0.20f, 0.9f, 0},
        };
        std::vector<vb::Detection> f1{
            {0.405f, 0.50f, 0.20f, 0.20f, 0.9f, 0},
            {0.515f, 0.50f, 0.20f, 0.20f, 0.9f, 0},
        };
        tr.update(f0, {}, 0.0, removed);
        tr.update(f1, {}, 0.1, removed);
        CHECK(f1[0].track_id == 2 && f1[1].track_id == 3);
    }
    // m2: in a 1-det component, exact tie goes to higher hits even if created later.
    {
        vb::Tracker tr;
        std::vector<uint32_t> removed;
        // T1 born at frame 0 (hits=1), misses frames 1..2; T2 born at frame 1 (hits=2).
        std::vector<vb::Detection> f0{{0.375f, 0.5f, 0.25f, 0.25f, 0.9f, 0}};
        std::vector<vb::Detection> f1{{0.625f, 0.5f, 0.25f, 0.25f, 0.9f, 0}};
        std::vector<vb::Detection> f2{{0.625f, 0.5f, 0.25f, 0.25f, 0.9f, 0}};
        std::vector<vb::Detection> f3{{0.5f, 0.5f, 0.25f, 0.25f, 0.9f, 0}};
        tr.update(f0, {}, 0.0, removed);
        tr.update(f1, {}, 0.1, removed);
        tr.update(f2, {}, 0.2, removed);
        tr.update(f3, {}, 0.3, removed);
        CHECK(f3[0].track_id == 2);
    }
    std::printf("tracker: all OK\n");
    return 0;
}
