// Runs the shared retail tracker fixtures through the C++ tracker.
// core-py/retail_core/tests/test_tracker_fixture.py runs the same files through
// the Python tracker, and builds and runs this program.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "line_counter.h"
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

// contracts/fixtures/vb/analyzers/line_cross_*.json
void run_line_case(const std::string& name, const Json& c) {
    const Json& cfg = c.at("config");
    const Json& line = cfg.at("lines").at(0);
    LineRule rule;
    rule.band = cfg.value("band", rule.band);
    rule.segment_margin = cfg.value("segment_margin", rule.segment_margin);
    rule.min_travel = cfg.value("min_travel", rule.min_travel);
    rule.reborn_window_s = cfg.value("reborn_window_s", rule.reborn_window_s);
    rule.reborn_dist = cfg.value("reborn_dist", rule.reborn_dist);
    rule.min_track_frames = cfg.value("min_track_frames", rule.min_track_frames);
    rule.confirm_s = cfg.value("confirm_s", rule.confirm_s);
    LineCounter counter(line.at("a").get<geom::Point>(), line.at("b").get<geom::Point>(), rule);
    Json got = Json::array(), want = Json::array();
    for (const Json& frame : c.at("frames")) {
        const double now = frame.at("t").get<double>();
        for (const Json& tr : frame.at("tracks")) {
            const int id = tr.at("track_id").get<int>();
            const double lost_s =
                tr.at("misses").get<int>() ? now - tr.at("last_seen").get<double>() : 0.0;
            const double x = tr.at("cx").get<double>() + tr.value("vx", 0.0) * lost_s;
            const double y = tr.at("cy").get<double>() + tr.at("h").get<double>() / 2 +
                             tr.value("vy", 0.0) * lost_s;
            const int dir = counter.update(id, static_cast<float>(x), static_cast<float>(y), now);
            if (dir) got.push_back({frame.at("seq"), id, dir > 0 ? "forward" : "backward"});
        }
        for (const Json& id : frame.value("removed", Json::array())) {
            counter.remove(id.get<int>(), now);
        }
    }
    for (const Json& e : c.at("expect_events")) {
        want.push_back({e.at("seq"), e.at("track_id"), e.at("fields").at("direction")});
    }
    check(got == want, name + ": got " + got.dump() + ", want " + want.dump());
}

}  // namespace

int main(int argc, char** argv) {
    int cases = 0;
    for (int i = 1; i < argc; ++i) {
        const Json j = Json::parse(std::ifstream(argv[i]));
        if (j.contains("analyzer")) {
            run_line_case(argv[i], j);
            ++cases;
        } else if (j.contains("cases")) {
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
