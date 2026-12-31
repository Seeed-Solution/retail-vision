// class_groups end to end: shared NMS -> tracker -> line_cross, in the order
// pool.cpp runs them. A COCO model often reports one vehicle as both car and
// truck; grouped classes must count it once without merging real neighbours.
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include "check.h"
#include "vb/analyzer.h"
#include "vb/decoder.h"
#include "vb/post.h"
#include "vb/tracker.h"

using namespace vb;

namespace {

constexpr int kCar = 2, kMoto = 3, kTruck = 7;
const ClassGroups kVehicles{{2, 5, 7}};

Detection box(float cx, float cy, float w, float h, float score, int cls) {
    Detection d;
    d.cx = cx; d.cy = cy; d.w = w; d.h = h; d.score = score; d.class_id = cls;
    return d;
}

// Moves the scene left to right over a vertical line; returns the crossings.
int crossings(const ClassGroups& groups,
              const std::function<std::vector<Detection>(int frame, float x)>& scene) {
    TrackerConfig cfg;
    cfg.max_lost_s = 1.5f;
    cfg.anchor = TrackerConfig::BottomCenter;
    cfg.class_groups = groups;
    Tracker tracker(cfg);
    std::string err;
    auto line = create_analyzer("line_cross", err);
    CHECK(line != nullptr);
    CHECK(line->configure(R"({"lines":[{"id":"main","a":[0.5,0.0],"b":[0.5,1.0]}],
        "band":0.03,"min_travel":0.06,"reborn_window_s":2.0,"reborn_dist":0.08,
        "classes":[2,3,5,7]})", err));
    int count = 0;
    for (int f = 0; f < 90; ++f) {
        const double t = f / 30.0;
        std::vector<Detection> dets = scene(f, 0.1f + 0.01f * static_cast<float>(f));
        std::vector<Keypoint> kpts;
        nms(dets, kpts, 0.45f, true, groups);
        std::vector<uint32_t> removed;
        std::vector<AnalyzerEvent> events;
        FrameMeta m;
        m.seq = static_cast<uint64_t>(f);
        m.t_mono_s = t;
        m.geom = LetterboxGeom::fit(1000, 1000, 1000, 1000, Align::Center);
        line->on_frame(m, tracker.update(dets, kpts, t, removed), nullptr, events);
        for (uint32_t id : removed) line->on_track_removed(id, t, events);
        count += static_cast<int>(events.size());
    }
    return count;
}

void test_counting() {
    auto duplicate = [](int, float x) {
        return std::vector<Detection>{box(x, 0.5f, 0.16f, 0.3f, 0.8f, kCar),
                                      box(x, 0.505f, 0.165f, 0.31f, 0.4f, kTruck)};
    };
    CHECK(crossings({}, duplicate) == 2);
    CHECK(crossings(kVehicles, duplicate) == 1);

    auto flicker = [](int f, float x) {
        return std::vector<Detection>{box(x, 0.5f, 0.16f, 0.3f, 0.6f, f % 2 ? kCar : kTruck)};
    };
    CHECK(crossings({}, flicker) == 2);
    CHECK(crossings(kVehicles, flicker) == 1);

    // Two vehicles side by side (IoU 0.33) and one partly hiding another
    // (IoU 0.41), each pair with mixed classes.
    auto side_by_side = [](int, float x) {
        return std::vector<Detection>{box(x, 0.40f, 0.16f, 0.3f, 0.8f, kCar),
                                      box(x, 0.55f, 0.16f, 0.3f, 0.7f, kTruck)};
    };
    CHECK(crossings(kVehicles, side_by_side) == 2);
    auto occluded = [](int, float x) {
        return std::vector<Detection>{box(x, 0.5f, 0.20f, 0.3f, 0.8f, kTruck),
                                      box(x - 0.084f, 0.5f, 0.20f, 0.3f, 0.6f, kCar)};
    };
    CHECK(crossings(kVehicles, occluded) == 2);

    // A motorcycle is not in the group: it survives even at a high overlap.
    auto motorcycle = [](int, float x) {
        return std::vector<Detection>{box(x, 0.5f, 0.16f, 0.3f, 0.8f, kCar),
                                      box(x + 0.02f, 0.52f, 0.13f, 0.26f, 0.5f, kMoto)};
    };
    CHECK(crossings(kVehicles, motorcycle) == 2);
}

// NMS inside the shared decoder honours the config key.
void test_decoder() {
    std::vector<float> rows(2 * 85, 0.0f);
    auto put = [&](int r, float x1, float y1, float x2, float y2, int cls, float score) {
        float* p = rows.data() + r * 85;
        p[0] = x1; p[1] = y1; p[2] = x2; p[3] = y2; p[4] = 1.0f; p[5 + cls] = score;
    };
    put(0, 100, 100, 200, 200, kCar, 0.8f);
    put(1, 101, 101, 201, 203, kTruck, 0.4f);
    TensorView v;
    v.data = rows.data();
    v.count = rows.size();
    v.dims = {2, 85};
    auto decode = [&](const char* json) {
        std::string err;
        auto dec = make_decoder(json, err);
        CHECK_STREQ(err, "");
        DetectionResult out;
        CHECK(dec->decode(&v, 1, 416, 416, 0.35f, 0.45f, out, err));
        return out.dets;
    };
    CHECK(decode(R"({"type":"yolox"})").size() == 2);
    const auto merged = decode(R"({"type":"yolox","class_groups":[[2,5,7]]})");
    CHECK(merged.size() == 1);
    CHECK(merged[0].class_id == kCar);
}

void test_bad_config() {
    for (const char* groups : {"7", "[2,7]", "[[2]]", "[[2,2]]", "[[2,7],[7,5]]", "[[2,80]]",
                               "[[-1,2]]", "[[2,7.5]]", "[[2,\"7\"]]"}) {
        std::string err;
        CHECK(make_decoder(std::string(R"({"type":"yolox","class_groups":)") + groups + "}",
                           err) == nullptr);
        CHECK_STREQ(err, "decoder: class_groups must be an array of disjoint groups of at "
                         "least two class ids in 0..79");
    }
    std::string err;
    CHECK(make_decoder(R"({"type":"classify","class_groups":[[0,1]]})", err) == nullptr);
    CHECK_STREQ(err, "decoder: class_groups only applies to detection decoders");
    CHECK(make_decoder(R"({"type":"yolox","class_groups":[]})", err) != nullptr);
    CHECK(make_decoder(R"({"type":"yolox","unknown_knob":1})", err) == nullptr);
    CHECK_STREQ(err, "backend.decoder.unknown_knob: unknown decoder key");
}

// R1 m01: ungrouped class 0, multiple disjoint groups, class_aware=false,
// tie-score stability, and yolo_pose (end-to-end + split) keypoint compaction.
void test_edge_cases_and_pose() {
    // 1) Ungrouped class 0 must not collide with group index 0; multiple disjoint
    //    groups suppress within each group only, never across groups.
    {
        const ClassGroups groups{{2, 5, 7}, {1, 3}};
        std::vector<Detection> dets{
            box(0.5f, 0.5f, 0.2f, 0.2f, 0.90f, 0),  // ungrouped class 0
            box(0.5f, 0.5f, 0.2f, 0.2f, 0.85f, 2),  // group 0 winner
            box(0.5f, 0.5f, 0.2f, 0.2f, 0.70f, 7),  // group 0 suppressed
            box(0.5f, 0.5f, 0.2f, 0.2f, 0.80f, 1),  // group 1 winner
            box(0.5f, 0.5f, 0.2f, 0.2f, 0.60f, 3),  // group 1 suppressed
        };
        std::vector<Keypoint> kpts;
        nms(dets, kpts, 0.45f, true, groups);
        CHECK(dets.size() == 3);
        CHECK(dets[0].class_id == 0);
        CHECK(dets[1].class_id == 2);
        CHECK(dets[2].class_id == 1);
    }

    // 2) class_aware=false suppresses across all classes regardless of groups.
    {
        const ClassGroups groups{{2, 5, 7}};
        std::vector<Detection> dets{
            box(0.5f, 0.5f, 0.2f, 0.2f, 0.90f, 0),
            box(0.5f, 0.5f, 0.2f, 0.2f, 0.80f, 2),
        };
        std::vector<Keypoint> kpts;
        nms(dets, kpts, 0.45f, false, groups);
        CHECK(dets.size() == 1);
        CHECK(dets[0].class_id == 0);
    }

    // 3) Equal-score tie stability: stable_sort preserves earlier element.
    {
        const ClassGroups groups{{2, 7}};
        std::vector<Detection> dets{
            box(0.5f, 0.5f, 0.2f, 0.2f, 0.75f, 7),
            box(0.5f, 0.5f, 0.2f, 0.2f, 0.75f, 2),
        };
        std::vector<Keypoint> kpts;
        nms(dets, kpts, 0.45f, true, groups);
        CHECK(dets.size() == 1);
        CHECK(dets[0].class_id == 7);
    }

    // 4) yolo_pose end-to-end (class 0 fixed) + keypoint slice compaction.
    {
        constexpr int K = 2;
        std::vector<float> rows(2 * (5 + 3 * K), 0.0f);
        auto set_row = [&](int r, float cx, float cy, float w, float h, float s,
                           float k0x, float k0y, float k1x, float k1y) {
            float* p = rows.data() + r * (5 + 3 * K);
            p[0] = cx; p[1] = cy; p[2] = w; p[3] = h; p[4] = s;
            p[5] = k0x; p[6] = k0y; p[7] = 0.9f;
            p[8] = k1x; p[9] = k1y; p[10] = 0.8f;
        };
        // Row 0 (lower score) and row 1 (higher score) overlap heavily.
        set_row(0, 200, 200, 100, 100, 0.6f, 10, 20, 30, 40);
        set_row(1, 202, 202, 100, 100, 0.9f, 50, 60, 70, 80);
        TensorView v;
        v.data = rows.data();
        v.count = rows.size();
        v.dims = {2, 5 + 3 * K};
        std::string err;
        auto dec = make_decoder(R"({"type":"yolo_pose","keypoints":2,"class_groups":[[0,1]]})", err);
        CHECK(dec != nullptr);
        DetectionResult out;
        CHECK(dec->decode(&v, 1, 400, 400, 0.35f, 0.45f, out, err));
        CHECK(out.dets.size() == 1);
        CHECK(out.dets[0].kpt_offset == 0);
        CHECK(out.dets[0].kpt_count == 2);
        CHECK(out.kpts.size() == 2);
        CHECK_NEAR(out.kpts[0].x, 50.0f / 400.0f, 1e-5);
        CHECK_NEAR(out.kpts[1].y, 80.0f / 400.0f, 1e-5);
    }

    // 5) yolo_pose split head: two overlapping cells with grouped classes 0 & 1
    //    suppress to 1 detection and compact keypoints to offset 0.
    {
        constexpr int K = 2, rm = 1, H = 1, W = 2, nc = 2;
        // box [4*rm, H, W]: all 0 -> DFL dist = 0 for all 4 sides -> box [gx+0.5, gy+0.5]
        // Use rm=2 with bins [0, 10] -> dist ~ 1.0 -> overlapping boxes across cells (0,0) and (1,0).
        constexpr int rm2 = 2;
        std::vector<float> box_t(4 * rm2 * H * W, 0.0f);
        for (int side = 0; side < 4; ++side) {
            for (int cell = 0; cell < H * W; ++cell) {
                box_t[(side * rm2 + 1) * (H * W) + cell] = 10.0f;  // dist ~= 1.0 stride
            }
        }
        // cls [nc, H, W]: cell 0 -> class 0 (0.9), cell 1 -> class 1 (0.7)
        std::vector<float> cls_t(nc * H * W, 0.05f);
        cls_t[0 * (H * W) + 0] = 0.90f;
        cls_t[1 * (H * W) + 1] = 0.70f;
        // kpt [3*K, H, W]: distinct coordinates per cell
        std::vector<float> kpt_t(3 * K * H * W, 0.0f);
        kpt_t[0 * (H * W) + 0] = 1.0f;  // cell 0 kpt0 x
        kpt_t[1 * (H * W) + 0] = 2.0f;  // cell 0 kpt0 y
        kpt_t[2 * (H * W) + 0] = 5.0f;  // cell 0 kpt0 conf logit
        kpt_t[0 * (H * W) + 1] = 9.0f;  // cell 1 kpt0 x
        TensorView tv[3];
        tv[0].data = box_t.data(); tv[0].count = box_t.size(); tv[0].dims = {4 * rm2, H, W}; tv[0].name = "box";
        tv[1].data = cls_t.data(); tv[1].count = cls_t.size(); tv[1].dims = {nc, H, W}; tv[1].name = "cls";
        tv[2].data = kpt_t.data(); tv[2].count = kpt_t.size(); tv[2].dims = {3 * K, H, W}; tv[2].name = "kpt";
        std::string err;
        auto dec = make_decoder(
            R"({"type":"yolo_pose","keypoints":2,"reg_max":2,"strides":[8],"num_classes":2,"class_groups":[[0,1]]})",
            err);
        CHECK(dec != nullptr);
        DetectionResult out;
        // Model 16x8, stride 8 -> H=1, W=2. Cell 0 box [-4,12], Cell 1 box [4,20] -> IoU = 8/24 = 0.333 > 0.25
        CHECK(dec->decode(tv, 3, 16, 8, 0.35f, 0.25f, out, err));
        CHECK(out.dets.size() == 1);
        CHECK(out.dets[0].class_id == 0);
        CHECK(out.dets[0].kpt_offset == 0);
        CHECK(out.dets[0].kpt_count == 2);
        CHECK(out.kpts.size() == 2);
        // cell 0 kpt0 x = (2*1 + 0)*8 / 16 = 1.0
        CHECK_NEAR(out.kpts[0].x, 1.0f, 1e-5);
    }
}

}  // namespace

int main() {
    test_counting();
    test_decoder();
    test_bad_config();
    test_edge_cases_and_pose();
    std::printf("class_groups OK\n");
    return 0;
}
