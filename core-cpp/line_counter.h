#ifndef _RETAIL_LINE_COUNTER_H_
#define _RETAIL_LINE_COUNTER_H_

// Directed line crossing with hysteresis.
//
// Port of the `line_cross` analyzer in core-cpp/vb/src/analyzers/line_cross.cpp
// of https://github.com/Seeed-Solution/retail-vision, held to the same
// contracts/fixtures/vb/analyzers/line_cross_*.json. `confirm_s` is the one
// addition: a box that jumps across the line for a frame or two, which is what
// an occluded person looks like, is not a crossing.

#include <cmath>
#include <map>
#include <vector>

#include "geometry.h"

namespace retail_vision {

struct LineRule {
    float band = 0.0f;            // no side change this close to the line
    float segment_margin = 0.05f; // tolerance past the ends of the segment
    float min_travel = 0.02f;     // distance between two counts of one track
    float reborn_window_s = 1.5f; // a new track this soon after a counted one
    float reborn_dist = 0.05f;    // and this close to it inherits its state
    int min_track_frames = 3;
    float confirm_s = 0.0f;       // time on the new side before it counts
};

class LineCounter {
public:
    LineCounter() = default;
    LineCounter(const geom::Point& a, const geom::Point& b, const LineRule& rule)
        : a_(a), b_(b), rule_(rule) {}

    // +1 when the point crosses from the left of a->b to the right, -1 back, else 0.
    int update(int track_id, float x, float y, double now) {
        const bool is_new = tracks_.find(track_id) == tracks_.end();
        Track& tr = tracks_[track_id];
        if (is_new) inherit(tr, x, y, now);
        ++tr.age;
        tr.x = x;
        tr.y = y;

        const float dx = b_[0] - a_[0], dy = b_[1] - a_[1];
        const float length = std::hypot(dx, dy);
        if (length == 0.0f) return 0;
        const float rx = x - a_[0], ry = y - a_[1];
        const float distance = (dx * ry - dy * rx) / length;
        if (std::fabs(distance) <= rule_.band) return 0;
        const int side = distance > 0 ? 1 : -1;
        if (tr.side == 0 || tr.side == side) {
            tr.side = side;
            tr.pending = false;
            return 0;
        }
        if (!tr.pending) {
            const float along = (rx * dx + ry * dy) / (length * length);
            if (along < -rule_.segment_margin || along > 1 + rule_.segment_margin ||
                tr.age < rule_.min_track_frames || tr.counted == tr.side ||
                std::hypot(x - tr.counted_x, y - tr.counted_y) < rule_.min_travel) {
                tr.side = side;
                return 0;
            }
            tr.pending = true;
            tr.pending_t = now;
            tr.pending_x = x;
            tr.pending_y = y;
        }
        if (now - tr.pending_t < rule_.confirm_s) return 0;
        tr.counted = tr.side;
        tr.side = side;
        tr.counted_x = tr.pending_x;
        tr.counted_y = tr.pending_y;
        tr.pending = false;
        return tr.counted;
    }

    void remove(int track_id, double now) {
        const auto it = tracks_.find(track_id);
        if (it != tracks_.end()) {
            const Track& tr = it->second;
            if (tr.counted) lost_.push_back({now, tr.x, tr.y, tr.side, tr.counted});
            tracks_.erase(it);
        }
        size_t kept = 0;
        for (const Lost& lost : lost_) {
            if (now - lost.t <= rule_.reborn_window_s) lost_[kept++] = lost;
        }
        lost_.resize(kept);
    }

private:
    struct Track {
        int side = 0, counted = 0, age = 0;
        float x = 0, y = 0;
        float counted_x = 1e9f, counted_y = 1e9f;  // stays far away until this track is counted
        bool pending = false;
        double pending_t = 0;
        float pending_x = 0, pending_y = 0;
    };
    struct Lost {
        double t;
        float x, y;
        int side, counted;
    };

    void inherit(Track& tr, float x, float y, double now) {
        for (auto it = lost_.begin(); it != lost_.end(); ++it) {
            if (now - it->t <= rule_.reborn_window_s &&
                std::hypot(x - it->x, y - it->y) <= rule_.reborn_dist) {
                tr.side = it->side;
                tr.counted = it->counted;
                lost_.erase(it);
                return;
            }
        }
    }

    geom::Point a_{}, b_{};
    LineRule rule_;
    std::map<int, Track> tracks_;
    std::vector<Lost> lost_;
};

}  // namespace retail_vision

#endif  // _RETAIL_LINE_COUNTER_H_
