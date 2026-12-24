// Generic tracker implementation (spec BASE-1 §6.2, M1.5).
// Two-pass IoU + distance matching with velocity prediction for coasting
// tracks. Pass 1 intentionally diverges from retail-vision
// core-cpp/person_tracker.cpp: it uses maximum-total-IoU matching per connected
// component with O(T + D) scratch memory and a box-center distance veto on weak
// edges (IoU < 0.5). Pass 2 retains anchor-based fallback matching.
#include "vb/tracker.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace vb {
namespace {

// Retail thresholds are expressed in px/s on a 640x640 canvas; the generic
// tracker works in normalized units per second, so divide by 640.
constexpr float kVelZero = 3.0f / 640.0f;      // below: velocity clamps to 0
constexpr float kVelDwellSpeed = 10.0f / 640.0f;
constexpr float kVelSuddenStartPrev = 5.0f / 640.0f;
constexpr float kVelSuddenStartInst = 50.0f / 640.0f;
constexpr float kVelAlpha = 0.08f;
constexpr float kVelAlphaSudden = 0.6f;
constexpr float kPredictMinSpeed = 1.0f / 640.0f;  // predict only if faster than this
constexpr int kFallbackMaxMisses = 5;              // centre-distance fallback window
constexpr float kWeakIouThreshold = 0.5f;          // pass-1 edges below this also check center distance
// Exact binary scaling (2^40) preserves float32 IoU precision down to 2^-16
// without decimal rounding drift, and keeps n * kIouScale well below INT64_MAX/4
// for up to ~2M rows.
constexpr int kIouShift = 40;

float iou(const Detection& a, const Detection& b) {
    float ax1 = a.cx - a.w / 2, ay1 = a.cy - a.h / 2;
    float ax2 = a.cx + a.w / 2, ay2 = a.cy + a.h / 2;
    float bx1 = b.cx - b.w / 2, by1 = b.cy - b.h / 2;
    float bx2 = b.cx + b.w / 2, by2 = b.cy + b.h / 2;
    float ix1 = std::max(ax1, bx1), iy1 = std::max(ay1, by1);
    float ix2 = std::min(ax2, bx2), iy2 = std::min(ay2, by2);
    float iw = std::max(0.0f, ix2 - ix1), ih = std::max(0.0f, iy2 - iy1);
    float inter = iw * ih;
    float uni = a.w * a.h + b.w * b.h - inter;
    return uni > 0 ? inter / uni : 0.0f;
}

float eligible_pass1_iou(const Detection& pred, const Detection& det,
                         const TrackerConfig& cfg) {
    if (cfg.class_aware &&
        !same_class_group(pred.class_id, det.class_id, cfg.class_groups))
        return -1.0f;
    const float v = iou(pred, det);
    // Negated comparisons fail closed on NaN thresholds or values.
    if (!std::isfinite(v) || !(v > cfg.iou_threshold)) return -1.0f;
    if (v < kWeakIouThreshold) {
        const float cdist = std::hypot(det.cx - pred.cx, det.cy - pred.cy);
        if (!std::isfinite(cdist) || !(cdist <= cfg.dist_threshold)) return -1.0f;
    }
    return v;
}

int64_t iou_to_cost(float v) {
    const double clamped = std::clamp(static_cast<double>(v), 0.0, 1.0);
    const int64_t q = std::max<int64_t>(1, std::llround(std::ldexp(clamped, kIouShift)));
    return -q;
}

struct Dsu {
    std::vector<size_t> parent;
    std::vector<uint8_t> rank;
    explicit Dsu(size_t n) : parent(n), rank(n, 0) {
        std::iota(parent.begin(), parent.end(), 0);
    }
    size_t find(size_t x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }
    void unite(size_t a, size_t b) {
        a = find(a);
        b = find(b);
        if (a == b) return;
        if (rank[a] < rank[b]) std::swap(a, b);
        parent[b] = a;
        if (rank[a] == rank[b]) ++rank[a];
    }
};

// Solves exact maximum-total-IoU assignment on one connected component using
// O(n + m) memory (costs are evaluated on the fly from `preds` and `dets`).
// Non-eligible pairs have cost 0, so a strong exact match is never sacrificed
// for two weak edges whose sum is lower. Component vectors must be sorted
// (comp_t by order_pos asc, comp_d by det asc).
void solve_component_hungarian(const std::vector<size_t>& comp_t,
                               const std::vector<size_t>& comp_d,
                               const std::vector<size_t>& order,
                               const std::vector<Detection>& preds,
                               const std::vector<Detection>& dets,
                               const TrackerConfig& cfg,
                               std::vector<int>& track_match,
                               std::vector<char>& det_used) {
    const bool transpose = comp_d.size() < comp_t.size();
    const size_t n = transpose ? comp_d.size() : comp_t.size();
    const size_t m = transpose ? comp_t.size() : comp_d.size();
    auto pair_cost = [&](size_t r, size_t c) -> int64_t {
        const size_t lt = transpose ? c : r;
        const size_t ld = transpose ? r : c;
        const float v = eligible_pass1_iou(preds[comp_t[lt]], dets[comp_d[ld]], cfg);
        return v >= 0.0f ? iou_to_cost(v) : 0;
    };

    constexpr int64_t kInf = std::numeric_limits<int64_t>::max() / 4;
    std::vector<int64_t> u(n + 1, 0), v(m + 1, 0), minv(m + 1, kInf);
    std::vector<size_t> p(m + 1, 0), way(m + 1, 0);
    std::vector<char> used(m + 1, 0);

    for (size_t i = 1; i <= n; ++i) {
        p[0] = i;
        size_t j0 = 0;
        std::fill(minv.begin(), minv.end(), kInf);
        std::fill(used.begin(), used.end(), 0);
        do {
            used[j0] = 1;
            const size_t i0 = p[j0];
            int64_t delta = kInf;
            size_t j1 = 0;
            for (size_t j = 1; j <= m; ++j) {
                if (used[j]) continue;
                const int64_t cur = pair_cost(i0 - 1, j - 1) - u[i0] - v[j];
                if (cur < minv[j]) {
                    minv[j] = cur;
                    way[j] = j0;
                }
                if (minv[j] < delta) {
                    delta = minv[j];
                    j1 = j;
                }
            }
            for (size_t j = 0; j <= m; ++j) {
                if (used[j]) {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
        } while (p[j0] != 0);
        do {
            const size_t j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0 != 0);
    }

    for (size_t j = 1; j <= m; ++j) {
        if (p[j] == 0) continue;
        const size_t r = p[j] - 1;
        const size_t c = j - 1;
        if (pair_cost(r, c) >= 0) continue;  // non-eligible filler assignment
        const size_t lt = transpose ? c : r;
        const size_t ld = transpose ? r : c;
        const size_t ti = order[comp_t[lt]];
        const size_t di = comp_d[ld];
        track_match[ti] = static_cast<int>(di);
        det_used[di] = 1;
    }
}

void assign_pass1(const std::vector<size_t>& order,
                  const std::vector<Detection>& preds,
                  const std::vector<Detection>& dets,
                  const TrackerConfig& cfg,
                  std::vector<int>& track_match,
                  std::vector<char>& det_used) {
    const size_t num_tracks = order.size();
    const size_t num_dets = dets.size();
    if (num_tracks == 0 || num_dets == 0) return;

    // Group eligible (track, det) pairs into connected components with O(T + D)
    // memory — never materializing a quadratic edge list.
    Dsu dsu(num_tracks + num_dets);
    std::vector<char> touched_t(num_tracks, 0), touched_d(num_dets, 0);
    bool any_edge = false;
    for (size_t op = 0; op < num_tracks; ++op) {
        for (size_t d = 0; d < num_dets; ++d) {
            if (eligible_pass1_iou(preds[op], dets[d], cfg) < 0.0f) continue;
            dsu.unite(op, num_tracks + d);
            touched_t[op] = 1;
            touched_d[d] = 1;
            any_edge = true;
        }
    }
    if (!any_edge) return;

    // Bucket touched nodes by component root while keeping `comp_t` sorted by
    // order_pos asc and `comp_d` sorted by det asc.
    std::vector<size_t> root_to_comp(num_tracks + num_dets,
                                     std::numeric_limits<size_t>::max());
    std::vector<std::vector<size_t>> comp_ts, comp_ds;
    auto comp_of = [&](size_t node) -> size_t {
        const size_t r = dsu.find(node);
        if (root_to_comp[r] == std::numeric_limits<size_t>::max()) {
            root_to_comp[r] = comp_ts.size();
            comp_ts.emplace_back();
            comp_ds.emplace_back();
        }
        return root_to_comp[r];
    };
    for (size_t op = 0; op < num_tracks; ++op)
        if (touched_t[op]) comp_ts[comp_of(op)].push_back(op);
    for (size_t d = 0; d < num_dets; ++d)
        if (touched_d[d]) comp_ds[comp_of(num_tracks + d)].push_back(d);

    for (size_t ci = 0; ci < comp_ts.size(); ++ci) {
        const auto& comp_t = comp_ts[ci];
        const auto& comp_d = comp_ds[ci];
        // Fast exact path for 1-to-1, 1-to-many, and many-to-1 components:
        // best IoU wins; strict `>` preserves ties with higher hits, then
        // earlier insertion (lower id), then lower det index.
        if (comp_t.size() == 1 && comp_d.size() == 1) {
            const size_t ti = order[comp_t[0]];
            const size_t di = comp_d[0];
            track_match[ti] = static_cast<int>(di);
            det_used[di] = 1;
            continue;
        }
        if (comp_t.size() == 1 || comp_d.size() == 1) {
            float best_iou = -1.0f;
            size_t best_op = 0, best_d = 0;
            for (size_t op : comp_t) {
                for (size_t d : comp_d) {
                    const float v = eligible_pass1_iou(preds[op], dets[d], cfg);
                    if (v > best_iou) {
                        best_iou = v;
                        best_op = op;
                        best_d = d;
                    }
                }
            }
            const size_t ti = order[best_op];
            track_match[ti] = static_cast<int>(best_d);
            det_used[best_d] = 1;
            continue;
        }

        solve_component_hungarian(comp_t, comp_d, order, preds, dets, cfg,
                                  track_match, det_used);
    }
}

}  // namespace

Tracker::Tracker(TrackerConfig c) : cfg_(c) {}

void Tracker::reset() {
    tracks_.clear();
    alive_.clear();
    next_id_ = 1;
}

void Tracker::update_velocity(Track& tr, float ncx, float ncy, double dt) {
    if (dt <= 0.001) return;
    float dx = ncx - tr.det.cx, dy = ncy - tr.det.cy;
    float ivx = static_cast<float>(dx / dt), ivy = static_cast<float>(dy / dt);
    float inst = std::hypot(ivx, ivy);
    float prev = std::hypot(tr.vx, tr.vy);

    if (inst < kVelZero) {
        tr.vx = tr.vy = 0;
        return;
    }
    bool sudden_stop = prev > kVelDwellSpeed && (prev - inst) / prev > 0.5f;
    bool sudden_start = prev < kVelSuddenStartPrev && inst > kVelSuddenStartInst;
    float alpha = (sudden_stop || sudden_start) ? kVelAlphaSudden : kVelAlpha;
    tr.vx = (1 - alpha) * tr.vx + alpha * ivx;
    tr.vy = (1 - alpha) * tr.vy + alpha * ivy;
}

const std::vector<Track>& Tracker::update(std::vector<Detection>& dets,
                                          const std::vector<Keypoint>& kpts,
                                          double t_mono_s,
                                          std::vector<uint32_t>& removed) {
    removed.clear();

    // Tracks ordered by descending hits, then insertion (ascending id), stable.
    std::vector<size_t> order(tracks_.size());
    for (size_t i = 0; i < tracks_.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [this](size_t a, size_t b) {
        return tracks_[a].hits > tracks_[b].hits;
    });

    std::vector<char> det_used(dets.size(), 0);
    std::vector<int> track_match(tracks_.size(), -1);  // det index or -1

    auto predicted = [t_mono_s](const Track& tr, float& px, float& py) {
        px = tr.det.cx;
        py = tr.det.cy;
        if (tr.misses > 0 && std::hypot(tr.vx, tr.vy) > kPredictMinSpeed) {
            float dts = static_cast<float>(t_mono_s - tr.last_seen_s);
            px += tr.vx * dts;
            py += tr.vy * dts;
        }
    };

    auto class_ok = [this](const Detection& a, const Detection& b) {
        return !cfg_.class_aware ||
               same_class_group(a.class_id, b.class_id, cfg_.class_groups);
    };

    // Pass 1: IoU on velocity-predicted boxes, solved per connected component
    // for maximum total IoU with O(T + D) scratch memory. In 1-to-many
    // components, exact ties go to higher `hits`, then earlier insertion
    // (lower id), then lower det index. A weak edge (IoU < kWeakIouThreshold)
    // whose box-center displacement exceeds dist_threshold is vetoed; using
    // box center avoids rejecting genuine low-FPS approaching boxes under
    // anchor=BottomCenter.
    std::vector<Detection> preds(order.size());
    for (size_t op = 0; op < order.size(); ++op) {
        preds[op] = tracks_[order[op]].det;
        predicted(tracks_[order[op]], preds[op].cx, preds[op].cy);
    }
    assign_pass1(order, preds, dets, cfg_, track_match, det_used);

    std::vector<size_t> unmatched;
    for (size_t oi : order)
        if (track_match[oi] < 0) unmatched.push_back(oi);

    // Pass 2: anchor-distance fallback for recently lost tracks.
    // The reference point depends on cfg_.anchor (§6.2): Center = box
    // centre, BottomCenter = bottom-edge midpoint (ground point).
    auto anchor_xy = [this](const Detection& d, float& ax, float& ay) {
        ax = d.cx;
        ay = (cfg_.anchor == TrackerConfig::BottomCenter) ? d.cy + d.h / 2 : d.cy;
    };
    for (size_t oi : unmatched) {
        Track& tr = tracks_[oi];
        if (static_cast<int>(tr.misses) > kFallbackMaxMisses) continue;
        float px, py;
        predicted(tr, px, py);
        Detection pred = tr.det;
        pred.cx = px;
        pred.cy = py;
        float pax, pay;
        anchor_xy(pred, pax, pay);
        float best_dist = cfg_.dist_threshold;
        int best = -1;
        for (size_t d = 0; d < dets.size(); ++d) {
            if (det_used[d]) continue;
            if (!class_ok(tr.det, dets[d])) continue;
            float dax, day;
            anchor_xy(dets[d], dax, day);
            float dist = std::hypot(dax - pax, day - pay);
            if (dist < best_dist) {
                best_dist = dist;
                best = static_cast<int>(d);
            }
        }
        if (best >= 0) {
            det_used[best] = 1;
            track_match[oi] = best;
        }
    }

    // Update matched tracks.
    for (size_t i = 0; i < tracks_.size(); ++i) {
        int d = track_match[i];
        if (d < 0) continue;
        Track& tr = tracks_[i];
        Detection nd = dets[d];
        // Displacement is measured from the last associated detection, so after
        // missed frames it spans more than one frame interval.
        update_velocity(tr, nd.cx, nd.cy, t_mono_s - tr.last_seen_s);
        tr.det = nd;
        tr.kpts.clear();
        uint32_t off = nd.kpt_offset, cnt = nd.kpt_count;
        if (cnt > 0 && off + cnt <= kpts.size()) {
            tr.kpts.assign(kpts.begin() + off, kpts.begin() + off + cnt);
        }
        tr.hits++;
        tr.misses = 0;
        tr.last_seen_s = t_mono_s;
        dets[d].track_id = tr.track_id;
    }

    // Age unmatched tracks; remove on timeout.
    for (size_t i = 0; i < tracks_.size();) {
        if (track_match[i] >= 0) {
            ++i;
            continue;
        }
        Track& tr = tracks_[i];
        tr.misses++;
        bool by_misses = static_cast<int>(tr.misses) > cfg_.max_misses;
        bool by_time = cfg_.max_lost_s > 0 && (t_mono_s - tr.last_seen_s) > cfg_.max_lost_s;
        if (by_misses || by_time) {
            removed.push_back(tr.track_id);
            tracks_.erase(tracks_.begin() + i);
            track_match.erase(track_match.begin() + i);
        } else {
            ++i;
        }
    }

    // New tracks for unmatched detections.
    for (size_t d = 0; d < dets.size(); ++d) {
        if (det_used[d]) continue;
        Track tr;
        tr.track_id = next_id_++;
        tr.det = dets[d];
        uint32_t off = dets[d].kpt_offset, cnt = dets[d].kpt_count;
        if (cnt > 0 && off + cnt <= kpts.size()) {
            tr.kpts.assign(kpts.begin() + off, kpts.begin() + off + cnt);
        }
        tr.hits = 1;
        tr.misses = 0;
        tr.first_seen_s = tr.last_seen_s = t_mono_s;
        dets[d].track_id = tr.track_id;
        tracks_.push_back(std::move(tr));
    }

    // Alive list: insertion (ascending-id) order, filtered by min_hits.
    alive_.clear();
    for (const auto& tr : tracks_) {
        if (static_cast<int>(tr.hits) >= cfg_.min_hits) alive_.push_back(tr);
    }
    return alive_;
}

}  // namespace vb
