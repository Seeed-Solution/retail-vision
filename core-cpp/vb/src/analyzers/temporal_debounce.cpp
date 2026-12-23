// Built-in temporal_debounce analyzer: M-of-N sliding-window debouncer with
// monotonic cooldown (parity with fire_smoke_core/smoother.py).
//
// needs_tracks() = false (works with tracker.enabled = false or true).
// Coasting tracks (misses > 0) are ignored so stale boxes never create hits.
// Score comparison uses float32 precision (matching vb::Detection::score and
// vb_c_det::score) so e.g. 0.35f matches min_confidence=0.35 inclusively.
//
// Per-track attrs (attr_count() = 3):
//   [0] active            (0.0 or 1.0)
//   [1] consecutive_hits  (float32; exact integer up to 2^24 = 16,777,216)
//   [2] hits_in_window    (frames)
// Frame-level state_json():
//   {"active": bool, "consecutive_hits": uint64, "hits_in_window": int}
// Events (track_id = 0, emitted on active state transitions):
//   debounce_active {active, consecutive_hits, hits_in_window, valid_count, max_confidence}
//   debounce_clear  {active, consecutive_hits, hits_in_window, reason}
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>

#include "analyzers/motion_util.h"
#include "analyzers/temporal_debounce.h"

namespace vb {
namespace {

constexpr int kMaxWindowSize = 1024;

bool read_int_field(const Json& j, const char* key, int dflt, int lo, int hi,
                    int& out, std::string& err) {
    out = dflt;
    auto it = j.find(key);
    if (it == j.end() || it->is_null()) return true;
    if (!it->is_number_integer()) {
        err = std::string("temporal_debounce: ") + key + " must be an integer";
        return false;
    }
    long long v = it->get<long long>();
    if (v < lo || v > hi) {
        err = std::string("temporal_debounce: ") + key + " out of range [" +
              std::to_string(lo) + ", " + std::to_string(hi) + "]";
        return false;
    }
    out = static_cast<int>(v);
    return true;
}

bool read_double_field(const Json& j, const char* key, double dflt, double lo,
                       bool has_hi, double hi, double& out, std::string& err) {
    out = dflt;
    auto it = j.find(key);
    if (it == j.end() || it->is_null()) return true;
    if (!it->is_number()) {
        err = std::string("temporal_debounce: ") + key + " must be a number";
        return false;
    }
    double v = it->get<double>();
    if (!std::isfinite(v) || v < lo || (has_hi && v > hi)) {
        err = std::string("temporal_debounce: ") + key + " must be finite and >= " +
              std::to_string(lo) +
              (has_hi ? (" and <= " + std::to_string(hi)) : "");
        return false;
    }
    out = v;
    return true;
}

bool check_allowed_keys(const Json& j, std::string& err) {
    static const std::unordered_set<std::string> kAllowed = {
        "window_size", "min_hits", "min_confidence", "cooldown_s",
        "classes", "zones", "anchor",
    };
    for (auto it = j.begin(); it != j.end(); ++it) {
        if (!kAllowed.count(it.key())) {
            err = "temporal_debounce: unknown config key: " + it.key();
            return false;
        }
    }
    return true;
}

struct TemporalDebounceAnalyzer : public Analyzer {
    struct Cfg {
        int window_size = 8;
        int min_hits = 5;
        double min_confidence = 0.35;
        float min_conf_f = 0.35f;
        double cooldown_s = 5.0;
        std::vector<int> classes;
        std::vector<ZoneCfg> zones;  // empty = full frame
        std::string anchor = "bottom_center";
    };

    const char* name() const override { return "temporal_debounce"; }
    uint32_t attr_count() const override { return 3; }
    bool needs_tracks() const override { return false; }

    std::string state_json() const override {
        return Json{{"active", active_},
                    {"consecutive_hits", consecutive_hits_},
                    {"hits_in_window", hits_in_window_}}
            .dump();
    }

    static bool parse_cfg(const Json& j, Cfg& c, std::string& err) {
        if (!j.is_object()) {
            err = "temporal_debounce: config must be an object";
            return false;
        }
        if (!check_allowed_keys(j, err)) return false;
        if (!read_int_field(j, "window_size", 8, 1, kMaxWindowSize,
                            c.window_size, err)) {
            return false;
        }
        auto mh = j.find("min_hits");
        if (mh != j.end() && !mh->is_null()) {
            if (!mh->is_number_integer()) {
                err = "temporal_debounce: min_hits must be an integer";
                return false;
            }
            long long v = mh->get<long long>();
            if (v < 1 || v > c.window_size) {
                err = "temporal_debounce: require 1 <= min_hits <= window_size";
                return false;
            }
            c.min_hits = static_cast<int>(v);
        } else {
            c.min_hits = 5;
            if (c.min_hits > c.window_size) {
                err = "temporal_debounce: require 1 <= min_hits <= window_size";
                return false;
            }
        }
        if (!read_double_field(j, "min_confidence", 0.35, 0.0, true, 1.0,
                               c.min_confidence, err)) {
            return false;
        }
        c.min_conf_f = static_cast<float>(c.min_confidence);
        if (!read_double_field(j, "cooldown_s", 5.0, 0.0, false, 0.0,
                               c.cooldown_s, err)) {
            return false;
        }
        if (!parse_classes(j, "temporal_debounce", c.classes, err)) return false;
        if (!parse_zones(j, "temporal_debounce", c.zones, err)) return false;
        if (!parse_anchor(j, "temporal_debounce", c.anchor, err)) return false;
        return true;
    }

    bool configure(const std::string& json, std::string& err) override {
        Cfg c;
        std::vector<uint8_t> new_ring;
        try {
            Json j = Json::parse(json);
            if (!parse_cfg(j, c, err)) return false;
            // Strong exception guarantee: allocate ring before committing cfg_.
            new_ring.assign(static_cast<size_t>(c.window_size), 0);
        } catch (const std::exception& e) {
            err = std::string("temporal_debounce: invalid config: ") + e.what();
            return false;
        }
        cfg_ = std::move(c);
        ring_.swap(new_ring);
        head_ = 0;
        count_ = 0;
        hits_in_window_ = 0;
        consecutive_hits_ = 0;
        active_ = false;
        has_last_active_ = false;
        last_active_ts_ = 0.0;
        return true;
    }

    void push_hit(bool hit) {
        if (ring_.empty()) return;
        const uint8_t v = hit ? 1u : 0u;
        if (count_ == ring_.size()) {
            hits_in_window_ -= ring_[head_];
        } else {
            ++count_;
        }
        ring_[head_] = v;
        hits_in_window_ += v;
        head_ = (head_ + 1) % ring_.size();
    }

    void write_attrs(size_t n_tracks, float* attrs) const {
        if (!attrs) return;
        const float active_f = active_ ? 1.0f : 0.0f;
        const float consec_f = static_cast<float>(consecutive_hits_);
        const float hits_f = static_cast<float>(hits_in_window_);
        for (size_t i = 0; i < n_tracks; ++i) {
            attrs[i * 3 + 0] = active_f;
            attrs[i * 3 + 1] = consec_f;
            attrs[i * 3 + 2] = hits_f;
        }
    }

    bool track_hits(const Track& tr, const LetterboxGeom& geom) const {
        if (tr.misses != 0) return false;
        if (!class_ok(cfg_.classes, tr.det.class_id)) return false;
        // Compare in float32 (vb::Detection::score precision) with negated test
        // so NaN scores are rejected and decimal thresholds like 0.35 match 0.35f.
        if (!std::isfinite(tr.det.score) || !(tr.det.score >= cfg_.min_conf_f)) {
            return false;
        }
        if (cfg_.zones.empty()) return true;
        if (geom.src_w <= 0 || geom.src_h <= 0 || geom.model_w <= 0 ||
            geom.model_h <= 0 || !(geom.scale > 0.0f)) {
            return false;
        }
        float px = 0.0f, py = 0.0f;
        anchor_point(tr, geom, cfg_.anchor, px, py);
        if (!std::isfinite(px) || !std::isfinite(py)) return false;
        std::string zid;
        return zone_of(cfg_.zones, px, py, zid) != nullptr;
    }

    void on_frame(const FrameMeta& m, const std::vector<Track>& tracks, float* attrs,
                  std::vector<AnalyzerEvent>& out) override {
        const double now = m.t_mono_s;
        if (!std::isfinite(now)) {
            write_attrs(tracks.size(), attrs);
            return;
        }

        int valid_count = 0;
        double max_conf = 0.0;
        for (const auto& tr : tracks) {
            if (!track_hits(tr, m.geom)) continue;
            ++valid_count;
            max_conf = std::max(max_conf, static_cast<double>(tr.det.score));
        }

        const bool hit = valid_count > 0;
        push_hit(hit);
        if (hit) {
            if (consecutive_hits_ < std::numeric_limits<uint64_t>::max()) {
                ++consecutive_hits_;
            }
        } else {
            consecutive_hits_ = 0;
        }

        bool next_active = false;
        if (hits_in_window_ >= cfg_.min_hits) {
            last_active_ts_ = now;
            has_last_active_ = true;
            next_active = true;
        } else if (active_ && has_last_active_ && now >= last_active_ts_ &&
                   (now - last_active_ts_) <= cfg_.cooldown_s) {
            // Note: requiring active_ prevents a stale cleared alarm from
            // reactivating on a backwards clock jump; now >= last_active_ts_
            // matches smoother.py on monotonic clocks without latching forever.
            next_active = true;
        } else {
            has_last_active_ = false;
        }

        const bool prev_active = active_;
        active_ = next_active;
        write_attrs(tracks.size(), attrs);

        if (!prev_active && next_active) {
            const double rounded_conf = std::round(max_conf * 10000.0) / 10000.0;
            emit_event(out, "debounce_active", 0,
                       Json{{"active", true},
                            {"consecutive_hits", consecutive_hits_},
                            {"hits_in_window", hits_in_window_},
                            {"valid_count", valid_count},
                            {"max_confidence", rounded_conf}});
        } else if (prev_active && !next_active) {
            emit_event(out, "debounce_clear", 0,
                       Json{{"active", false},
                            {"consecutive_hits", consecutive_hits_},
                            {"hits_in_window", hits_in_window_},
                            {"reason", "cooldown_expired"}});
        }
    }

    void on_track_removed(uint32_t track_id, double t_mono_s,
                          std::vector<AnalyzerEvent>& out) override {
        (void)track_id;
        (void)t_mono_s;
        (void)out;
    }

    Cfg cfg_;
    std::vector<uint8_t> ring_;
    size_t head_ = 0;
    size_t count_ = 0;
    int hits_in_window_ = 0;
    uint64_t consecutive_hits_ = 0;
    bool active_ = false;
    bool has_last_active_ = false;
    double last_active_ts_ = 0.0;
};

}  // namespace

std::unique_ptr<Analyzer> make_temporal_debounce_analyzer() {
    return std::make_unique<TemporalDebounceAnalyzer>();
}

}  // namespace vb
