// Runs the shared retail tracker fixtures through the C++ tracker.
// core-py/retail_core/tests/test_tracker_fixture.py runs the same files through
// the Python tracker, and builds and runs this program.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"
#include "person_tracker.h"

using namespace retail_vision;
using Json = nlohmann::json;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (ok) return;
    std::printf("FAIL  %s\n", what.c_str());
    ++failures;
}

void run_case(const std::string& name, const Json& c, const Json& expect) {
    PersonTracker tracker;
    const double fps = c.at("fps").get<double>();
    float top_speed = 0.0f;
    size_t next = 0;
    const Json& frames = c.at("frames");
    for (size_t f = 0; f < frames.size(); ++f) {
        std::vector<DetectionBox> dets;
        for (const auto& d : frames[f]) {
            dets.push_back({d[0].get<float>(), d[1].get<float>(), d[2].get<float>(),
                            d[3].get<float>(), d[4].get<float>(), 0});
        }
        const auto persons = tracker.update(dets, static_cast<float>((f + 1) / fps));
        std::vector<int> ids;
        for (const auto& p : persons) {
            ids.push_back(p.track_id);
            top_speed = std::max(top_speed, p.speed_px_s);
        }
        if (next >= expect.size() || expect[next].at("frame").get<size_t>() != f) continue;
        const Json& want = expect[next++];
        const std::string where = name + " frame " + std::to_string(f);
        const bool same_ids = ids == want.at("track_ids").get<std::vector<int>>();
        check(same_ids, where + ": track ids");
        if (!same_ids) continue;
        for (const auto& p : persons) {
            const std::string id = std::to_string(p.track_id);
            if (want.contains("states") && want["states"].contains(id)) {
                check(want["states"][id] == getDwellStateName(p.dwell_state),
                      where + ": state " + getDwellStateName(p.dwell_state));
            }
        }
        if (want.contains("speed_px_s")) {
            check(std::fabs(persons[0].speed_px_s - want["speed_px_s"].get<float>()) <= 0.5f,
                  where + ": speed " + std::to_string(persons[0].speed_px_s));
        }
    }
    check(next == expect.size(), name + ": every expected frame was reached");
    if (c.contains("max_speed_px_s")) {
        check(top_speed <= c["max_speed_px_s"].get<float>(),
              name + ": top speed " + std::to_string(top_speed));
    }
    if (c.contains("expect_final")) {
        check(tracker.getEntryCount() == c["expect_final"]["entry_count"].get<int>(),
              name + ": entry count");
    }
}

}  // namespace

int main(int argc, char** argv) {
    int cases = 0;
    for (int i = 1; i < argc; ++i) {
        const Json j = Json::parse(std::ifstream(argv[i]));
        if (j.contains("cases")) {
            for (const auto& c : j["cases"]) {
                run_case(c.at("name").get<std::string>(), c, c.at("expect"));
                ++cases;
            }
        } else {
            run_case("sequence", j, j.at("expect_frames"));
            ++cases;
        }
    }
    std::printf("%s (%d cases, %d failures)\n", failures ? "FAILED" : "OK", cases, failures);
    return failures || cases == 0 ? 1 : 0;
}
