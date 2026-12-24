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
}

}  // namespace

int main() {
    test_counting();
    test_decoder();
    test_bad_config();
    std::printf("class_groups OK\n");
    return 0;
}
