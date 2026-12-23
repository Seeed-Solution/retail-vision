// Parking-slot occupancy from the lower half of detection boxes (BASE-1 M4.1).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "analyzers/slot_coverage.h"
#include "vb/json.h"

namespace vb {
namespace {

using PolygonD = std::vector<std::array<double, 2>>;
using PolygonLD = std::vector<std::array<long double, 2>>;

long double polygon_signed_area_ld(const PolygonLD& poly) {
    if (poly.size() < 3) return 0.0L;
    // Translate relative to poly[0] to prevent origin-offset cancellation.
    const long double ox = poly[0][0], oy = poly[0][1];
    long double s = 0.0L;
    for (size_t i = 1; i + 1 < poly.size(); ++i) {
        const long double ax = poly[i][0] - ox, ay = poly[i][1] - oy;
        const long double bx = poly[i + 1][0] - ox, by = poly[i + 1][1] - oy;
        s += ax * by - bx * ay;
    }
    return s * 0.5L;
}

long double polygon_area_ld(const PolygonLD& poly) {
    return std::fabs(polygon_signed_area_ld(poly));
}

void canonicalize_polygon_ld(PolygonLD& poly) {
    if (poly.size() < 3) return;
    if (polygon_signed_area_ld(poly) < 0.0L) {
        std::reverse(poly.begin(), poly.end());
    }
    auto min_it = std::min_element(poly.begin(), poly.end(), [](const auto& a, const auto& b) {
        return (a[0] < b[0]) || (a[0] == b[0] && a[1] < b[1]);
    });
    std::rotate(poly.begin(), min_it, poly.end());
}

double polygon_area_d(const PolygonD& poly) {
    PolygonLD p;
    p.reserve(poly.size());
    for (const auto& q : poly) p.push_back({static_cast<long double>(q[0]), static_cast<long double>(q[1])});
    return static_cast<double>(polygon_area_ld(p));
}

bool valid_convex_polygon_d(const PolygonD& poly, std::string* err) {
    constexpr double kDupEps = 1e-12;
    auto fail = [&](const char* why) {
        if (err) *err = why;
        return false;
    };
    if (poly.size() < 3 || poly.size() > 16) return fail("polygon must have 3..16 vertices");
    for (const auto& p : poly) {
        if (!std::isfinite(p[0]) || !std::isfinite(p[1])) {
            return fail("polygon coordinates must be finite");
        }
    }
    for (size_t i = 0; i < poly.size(); ++i) {
        const auto& a = poly[i];
        const auto& b = poly[(i + 1) % poly.size()];
        const double dx = b[0] - a[0];
        const double dy = b[1] - a[1];
        if (dx * dx + dy * dy <= kDupEps * kDupEps) {
            return fail("polygon has duplicate vertices");
        }
    }
    if (polygon_area_d(poly) < 1e-6) return fail("polygon area is too small");
    int sign = 0;
    for (size_t i = 0; i < poly.size(); ++i) {
        const auto& a = poly[i];
        const auto& b = poly[(i + 1) % poly.size()];
        const auto& c = poly[(i + 2) % poly.size()];
        const double abx = b[0] - a[0];
        const double aby = b[1] - a[1];
        const double bcx = c[0] - b[0];
        const double bcy = c[1] - b[1];
        const double ab_len = std::hypot(abx, aby);
        const double bc_len = std::hypot(bcx, bcy);
        const double cross = abx * bcy - aby * bcx;
        // Determinant rounding bound for double vertices in [0,1]: O(eps*(|ab|+|bc|)).
        if (std::fabs(cross) <= 1e-13 * (ab_len + bc_len)) {
            if (abx * bcx + aby * bcy < 0.0) return fail("polygon must be convex and simple");
            continue;
        }
        const int cs = cross > 0.0 ? 1 : -1;
        if (!sign) sign = cs;
        else if (sign != cs) return fail("polygon must be convex and simple");
    }
    constexpr double kPi = 3.14159265358979323846;
    double turn_sum = 0.0;
    for (size_t i = 0; i < poly.size(); ++i) {
        const auto& a = poly[(i + poly.size() - 1) % poly.size()];
        const auto& b = poly[i];
        const auto& c = poly[(i + 1) % poly.size()];
        const double u = std::atan2(b[1] - a[1], b[0] - a[0]);
        const double v = std::atan2(c[1] - b[1], c[0] - b[0]);
        double d = v - u;
        while (d <= -kPi) d += 2.0 * kPi;
        while (d > kPi) d -= 2.0 * kPi;
        turn_sum += d;
    }
    if (std::fabs(std::fabs(turn_sum) - 2.0 * kPi) > 1e-6) {
        return fail("polygon exterior angle sum is invalid");
    }
    return true;
}

template <typename Inside, typename Intersect>
PolygonLD clip_edge_ld(const PolygonLD& in, Inside inside, Intersect intersect) {
    PolygonLD out;
    if (in.empty()) return out;
    auto prev = in.back();
    bool prev_in = inside(prev);
    for (const auto& cur : in) {
        const bool cur_in = inside(cur);
        if (cur_in != prev_in) out.push_back(intersect(prev, cur));
        if (cur_in) out.push_back(cur);
        prev = cur;
        prev_in = cur_in;
    }
    return out;
}

long double intersection_area_rect_ld(const PolygonLD& poly, long double x0, long double y0,
                                      long double x1, long double y1) {
    if (!std::isfinite(x0) || !std::isfinite(y0) || !std::isfinite(x1) || !std::isfinite(y1) ||
        x1 <= x0 || y1 <= y0) {
        return 0.0L;
    }
    PolygonLD p = poly;
    p = clip_edge_ld(p, [x0](const auto& q) { return q[0] >= x0; },
                     [x0](const auto& a, const auto& b) {
                         const long double t = (x0 - a[0]) / (b[0] - a[0]);
                         return std::array<long double, 2>{x0, a[1] + t * (b[1] - a[1])};
                     });
    p = clip_edge_ld(p, [x1](const auto& q) { return q[0] <= x1; },
                     [x1](const auto& a, const auto& b) {
                         const long double t = (x1 - a[0]) / (b[0] - a[0]);
                         return std::array<long double, 2>{x1, a[1] + t * (b[1] - a[1])};
                     });
    p = clip_edge_ld(p, [y0](const auto& q) { return q[1] >= y0; },
                     [y0](const auto& a, const auto& b) {
                         const long double t = (y0 - a[1]) / (b[1] - a[1]);
                         return std::array<long double, 2>{a[0] + t * (b[0] - a[0]), y0};
                     });
    p = clip_edge_ld(p, [y1](const auto& q) { return q[1] <= y1; },
                     [y1](const auto& a, const auto& b) {
                         const long double t = (y1 - a[1]) / (b[1] - a[1]);
                         return std::array<long double, 2>{a[0] + t * (b[0] - a[0]), y1};
                     });
    return polygon_area_ld(p);
}

struct SlotAnalyzer final : Analyzer {
    struct Slot {
        std::string id;
        PolygonD poly;
        PolygonLD poly_ld;
        long double area_ld = 0.0L;
        double area = 0.0;
        double occupied = 0.5;
        double free = 0.2;
        double occupied_hold = 0.0;
        double free_hold = 0.0;
        std::vector<int> classes;
    };
    struct State {
        std::string value = "unknown";
        double since = 0.0;
        double pending_since = 0.0;
        std::string pending;
        uint32_t track_id = 0;
    };
    struct Config {
        std::vector<Slot> slots;
        std::vector<int> classes;
    };

    const char* name() const override { return "slot_coverage"; }
    bool needs_tracks() const override { return false; }

    static bool finite_num(const Json& x) {
        return x.is_number() && std::isfinite(x.get<double>());
    }
    static bool valid_id(const std::string& id) {
        if (id.empty() || id.size() > 32) return false;
        for (unsigned char ch : id) {
            const bool ok = (ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') ||
                            (ch >= '0' && ch <= '9') || ch == '_' || ch == '.' || ch == '-';
            if (!ok) return false;
        }
        return true;
    }
    static bool parse_classes(const Json& j, std::vector<int>& out, std::string& err) {
        if (!j.is_array()) {
            err = "slot_coverage: classes must be an array of ints";
            return false;
        }
        for (const auto& x : j) {
            if (!x.is_number_integer()) {
                err = "slot_coverage: classes must be an array of ints";
                return false;
            }
            if (x.is_number_unsigned()) {
                const auto v = x.get<uint64_t>();
                if (v > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
                    err = "slot_coverage: classes must be an array of ints";
                    return false;
                }
                out.push_back(static_cast<int>(v));
            } else {
                const auto v = x.get<int64_t>();
                if (v < std::numeric_limits<int>::min() ||
                    v > std::numeric_limits<int>::max()) {
                    err = "slot_coverage: classes must be an array of ints";
                    return false;
                }
                out.push_back(static_cast<int>(v));
            }
        }
        return true;
    }
    static bool ratio(const Json& j, const char* key, double& out, std::string& err) {
        if (!finite_num(j) || j.get<double>() < 0.0 || j.get<double>() > 1.0) {
            err = std::string("slot_coverage: ") + key + " must be finite in [0,1]";
            return false;
        }
        out = j.get<double>();
        return true;
    }
    static bool hold(const Json& j, const char* key, double& out, std::string& err) {
        if (!finite_num(j) || j.get<double>() < 0.0) {
            err = std::string("slot_coverage: ") + key + " must be finite and >= 0";
            return false;
        }
        out = j.get<double>();
        return true;
    }
    static bool parse_hold(const Json& j, const char* key, double& out,
                           const double inherited, std::string& err) {
        if (!j.contains(key) || j.at(key).is_null()) {
            out = inherited;
            return true;
        }
        return hold(j.at(key), key, out, err);
    }
    static bool parse(const Json& j, Config& c, std::string& err) {
        if (!j.is_object() || !j.contains("slots") || !j.at("slots").is_array() ||
            j.at("slots").empty() || j.at("slots").size() > 64) {
            err = "slot_coverage: slots must be a non-empty array (1..64)";
            return false;
        }
        double def_occ = 0.35, def_free = 0.15, def_hold = 3.0, def_fh = 3.0;
        if (j.contains("occupied_ratio") &&
            !ratio(j.at("occupied_ratio"), "occupied_ratio", def_occ, err)) {
            return false;
        }
        if (j.contains("free_ratio") &&
            !ratio(j.at("free_ratio"), "free_ratio", def_free, err)) {
            return false;
        }
        if (def_free >= def_occ) {
            err = "slot_coverage: free_ratio must be < occupied_ratio";
            return false;
        }
        if (j.contains("hold_s") && !hold(j.at("hold_s"), "hold_s", def_hold, err)) {
            return false;
        }
        if (j.contains("occupied_hold_s")) {
            double tmp = 0.0;
            if (!hold(j.at("occupied_hold_s"), "occupied_hold_s", tmp, err)) return false;
            if (!j.contains("hold_s")) def_hold = tmp;
        }
        if (!parse_hold(j, "free_hold_s", def_fh, def_hold, err)) return false;
        if (j.contains("classes") && !parse_classes(j.at("classes"), c.classes, err)) {
            return false;
        }
        for (const auto& x : j.at("slots")) {
            if (!x.is_object() || !x.contains("id") || !x.contains("polygon") ||
                !x.at("id").is_string()) {
                err = "slot_coverage: each slot needs id and polygon";
                return false;
            }
            Slot s;
            s.id = x.at("id").get<std::string>();
            s.occupied = def_occ;
            s.free = def_free;
            s.occupied_hold = def_hold;
            s.free_hold = def_fh;
            if (!valid_id(s.id)) {
                err = "slot_coverage: invalid slot id";
                return false;
            }
            for (const auto& old : c.slots) {
                if (old.id == s.id) {
                    err = "slot_coverage: duplicate slot id";
                    return false;
                }
            }
            const auto& p = x.at("polygon");
            if (!p.is_array() || p.size() < 3 || p.size() > 16) {
                err = "slot_coverage: polygon must have 3..16 vertices";
                return false;
            }
            s.poly.reserve(p.size());
            s.poly_ld.reserve(p.size());
            for (const auto& q : p) {
                if (!q.is_array() || q.size() != 2 || !finite_num(q[0]) || !finite_num(q[1]) ||
                    q[0].get<double>() < 0.0 || q[0].get<double>() > 1.0 ||
                    q[1].get<double>() < 0.0 || q[1].get<double>() > 1.0) {
                    err = "slot_coverage: polygon coords must be finite in [0,1]";
                    return false;
                }
                const double qx = q[0].get<double>();
                const double qy = q[1].get<double>();
                s.poly.push_back({qx, qy});
                s.poly_ld.push_back({static_cast<long double>(qx), static_cast<long double>(qy)});
            }
            // Validate convexity, winding, and area directly on the double-precision
            // coordinates stored for clipping and coverage math.
            std::string polygon_err;
            if (!valid_convex_polygon_d(s.poly, &polygon_err)) {
                const bool degenerate =
                    polygon_err.find("area is too small") != std::string::npos ||
                    polygon_err.find("duplicate vertices") != std::string::npos;
                err = "slot " + s.id + ": " +
                      (degenerate ? "degenerate polygon" : "polygon not convex");
                return false;
            }
            // Canonicalize winding (CCW) and starting vertex (lex-min) so equivalent
            // polygon representations produce identical clipping/area arithmetic.
            canonicalize_polygon_ld(s.poly_ld);
            s.area_ld = polygon_area_ld(s.poly_ld);
            s.area = static_cast<double>(s.area_ld);
            if (!(s.area_ld > 0.0L) || !std::isfinite(s.area)) {
                err = "slot " + s.id + ": degenerate polygon";
                return false;
            }
            if (x.contains("occupied_ratio") &&
                !ratio(x.at("occupied_ratio"), "occupied_ratio", s.occupied, err)) {
                return false;
            }
            if (x.contains("free_ratio") &&
                !ratio(x.at("free_ratio"), "free_ratio", s.free, err)) {
                return false;
            }
            if (s.free >= s.occupied) {
                err = "slot_coverage: free_ratio must be < occupied_ratio";
                return false;
            }
            if (x.contains("hold_s") &&
                !hold(x.at("hold_s"), "hold_s", s.occupied_hold, err)) {
                return false;
            }
            if (x.contains("occupied_hold_s")) {
                double tmp = 0.0;
                if (!hold(x.at("occupied_hold_s"), "occupied_hold_s", tmp, err)) return false;
                if (!x.contains("hold_s")) s.occupied_hold = tmp;
            }
            if (x.contains("hold_s")) s.free_hold = s.occupied_hold;
            if (x.contains("free_hold_s")) {
                if (x.at("free_hold_s").is_null()) {
                    s.free_hold = s.occupied_hold;
                } else if (!hold(x.at("free_hold_s"), "free_hold_s", s.free_hold, err)) {
                    return false;
                }
            }
            if (x.contains("classes") && !parse_classes(x.at("classes"), s.classes, err)) {
                return false;
            }
            c.slots.push_back(std::move(s));
        }
        return true;
    }
    // Effective thickness (2 * area / perimeter) catches both thin axis-aligned
    // rectangles and thin oblique parallelograms where min_edge_len stays large.
    static double poly_thickness(const PolygonD& p, double area) {
        double perim = 0.0;
        for (size_t i = 0; i < p.size(); ++i) {
            const auto& a = p[i];
            const auto& b = p[(i + 1) % p.size()];
            perim += std::hypot(b[0] - a[0], b[1] - a[1]);
        }
        return perim > 0.0 ? (2.0 * area / perim) : 0.0;
    }
    static bool same_polygon(const PolygonD& a, double area_a,
                             const PolygonD& b, double area_b) {
        if (a.size() != b.size()) return false;
        const double tol = std::min(1e-6, 1e-3 * std::min(poly_thickness(a, area_a),
                                                          poly_thickness(b, area_b)));
        const size_t n = a.size();
        for (int dir : {1, -1}) {
            for (size_t start = 0; start < n; ++start) {
                bool ok = true;
                for (size_t k = 0; k < n; ++k) {
                    const size_t j = (dir == 1) ? (start + k) % n : (start + n - k) % n;
                    if (std::fabs(a[k][0] - b[j][0]) > tol ||
                        std::fabs(a[k][1] - b[j][1]) > tol) {
                        ok = false;
                        break;
                    }
                }
                if (ok) return true;
            }
        }
        return false;
    }
    static bool meets_occupied(double cov, const Slot& s) {
        // Bound ratio epsilon to 1/4 of the hysteresis gap and never promote cov==0.
        const double eps = std::min(1e-9, (s.occupied - s.free) * 0.25);
        return cov > 0.0 && (cov + eps) >= s.occupied;
    }
    static bool meets_free(double cov, const Slot& s) {
        const double eps = std::min(1e-9, (s.occupied - s.free) * 0.25);
        return (cov - eps) <= s.free;
    }
    bool configure(const std::string& text, std::string& err) override {
        Config next;
        Json j;
        try {
            j = Json::parse(text);
        } catch (const std::exception& e) {
            err = std::string("slot_coverage: invalid json: ") + e.what();
            return false;
        }
        try {
            if (!parse(j, next, err)) return false;
        } catch (const std::exception&) {
            err = "slot_coverage: invalid field type";
            return false;
        }
        std::vector<State> ns(next.slots.size());
        for (size_t i = 0; i < next.slots.size(); ++i) {
            for (size_t k = 0; k < cfg_.slots.size(); ++k) {
                if (next.slots[i].id == cfg_.slots[k].id &&
                    same_polygon(next.slots[i].poly, next.slots[i].area,
                                 cfg_.slots[k].poly, cfg_.slots[k].area) &&
                    k < state_.size()) {
                    ns[i] = state_[k];
                }
            }
        }
        cfg_ = std::move(next);
        state_ = std::move(ns);
        return true;
    }
    static bool class_ok(const std::vector<int>& classes, int id) {
        return classes.empty() ||
               std::find(classes.begin(), classes.end(), id) != classes.end();
    }
    void on_frame(const FrameMeta& m, const std::vector<Track>& tracks, float*,
                  std::vector<AnalyzerEvent>& out) override {
        if (!std::isfinite(m.t_mono_s) || m.t_mono_s < 0.0) return;
        if (m.geom.src_w <= 0 || m.geom.src_h <= 0 || m.geom.model_w <= 0 ||
            m.geom.model_h <= 0 || !std::isfinite(m.geom.scale) || !(m.geom.scale > 0.0f) ||
            !std::isfinite(m.geom.pad_x) || !std::isfinite(m.geom.pad_y)) {
            return;
        }
        if (has_last_t_ && m.t_mono_s < last_t_) return;
        has_last_t_ = true;
        last_t_ = m.t_mono_s;

        for (size_t i = 0; i < cfg_.slots.size(); ++i) {
            const Slot& s = cfg_.slots[i];
            double best = 0.0;
            uint32_t best_id = 0;
            bool saw_invalid_eligible = false;
            const auto& allowed = s.classes.empty() ? cfg_.classes : s.classes;
            for (const auto& tr : tracks) {
                if (tr.misses != 0 || !class_ok(allowed, tr.det.class_id)) continue;
                if (!std::isfinite(tr.det.cx) || !std::isfinite(tr.det.cy) ||
                    !std::isfinite(tr.det.w) || !std::isfinite(tr.det.h) ||
                    tr.det.w < 0.0f || tr.det.h < 0.0f) {
                    saw_invalid_eligible = true;
                    continue;
                }
                float fcx = 0.0f, fcy = 0.0f, fw = 0.0f, fh = 0.0f;
                m.geom.box_to_source_norm(tr.det.cx, tr.det.cy, tr.det.w, tr.det.h,
                                          fcx, fcy, fw, fh);
                if (!std::isfinite(fcx) || !std::isfinite(fcy) ||
                    !std::isfinite(fw) || !std::isfinite(fh)) {
                    saw_invalid_eligible = true;
                    continue;
                }
                const long double cx = static_cast<long double>(fcx);
                const long double cy = static_cast<long double>(fcy);
                const long double w = static_cast<long double>(fw);
                const long double h = static_cast<long double>(fh);
                const long double x0 = std::max(0.0L, cx - w * 0.5L);
                const long double x1 = std::min(1.0L, cx + w * 0.5L);
                const long double y0 = std::max(0.0L, cy - h * 0.5L);
                const long double y1 = std::min(1.0L, cy + h * 0.5L);
                const long double lower_y0 = y0 + (y1 - y0) * 0.5L;
                const long double raw_ld =
                    intersection_area_rect_ld(s.poly_ld, x0, lower_y0, x1, y1) / s.area_ld;
                const double raw = static_cast<double>(raw_ld);
                const double cov = std::isfinite(raw) ? std::clamp(raw, 0.0, 1.0) : 0.0;
                if (cov > best) {
                    best = cov;
                    best_id = tr.track_id;
                }
            }
            // Invalid eligible tracks can only hide a higher coverage, never reduce best.
            // For occupied slots, valid evidence above free_ratio still cancels pending vacancy;
            // for unknown/free slots, valid evidence at/above occupied_ratio still proves occupancy.
            const bool proved = (state_[i].value == "occupied") ? !meets_free(best, s)
                                                                : meets_occupied(best, s);
            if (saw_invalid_eligible && !proved) continue;
            step(i, best, best_id, m.t_mono_s, out);
        }
    }
    void step(size_t i, double cov, uint32_t tid, double now,
              std::vector<AnalyzerEvent>& out) {
        const Slot& s = cfg_.slots[i];
        State& st = state_[i];
        std::string want = st.value;
        if (st.value == "unknown" || st.value == "free") {
            want = meets_occupied(cov, s) ? "occupied" : "free";
        } else {
            want = meets_free(cov, s) ? "free" : "occupied";
        }
        if (st.value == "unknown") {
            const uint32_t out_tid = (want == "free") ? 0u : tid;
            emit(i, st.value, want, cov, out_tid, out);
            st.value = want;
            st.since = now;
            st.pending.clear();
            st.track_id = out_tid;
            return;
        }
        if (want == st.value) {
            st.pending.clear();
            st.track_id = (st.value == "free") ? 0u : tid;
            return;
        }
        if (st.pending != want) {
            st.pending = want;
            st.pending_since = now;
        }
        const double hold_s = (want == "occupied") ? s.occupied_hold : s.free_hold;
        bool hold_elapsed = false;
        if (hold_s == 0.0) {
            hold_elapsed = (now >= st.pending_since);
        } else if (now > st.pending_since) {
            const double raw_tol =
                std::max(1e-9, 8.0 * std::numeric_limits<double>::epsilon() *
                                   std::max({1.0, now, st.pending_since, hold_s}));
            const double hold_tol = std::min(raw_tol, hold_s * 0.25);
            hold_elapsed = ((now - st.pending_since + hold_tol) >= hold_s);
        }
        if (hold_elapsed) {
            const uint32_t out_tid = (want == "free") ? 0u : tid;
            emit(i, st.value, want, cov, out_tid, out);
            st.value = want;
            st.since = now;
            st.pending.clear();
            st.track_id = out_tid;
        }
    }
    void emit(size_t i, const std::string& prev, const std::string& state, double cov,
              uint32_t tid, std::vector<AnalyzerEvent>& out) {
        Json f{{"slot_id", cfg_.slots[i].id},
               {"prev_state", prev},
               {"state", state},
               {"coverage", cov}};
        AnalyzerEvent e;
        e.type = "slot_change";
        e.track_id = tid;
        e.fields_json = f.dump();
        out.push_back(std::move(e));
    }
    void on_track_removed(uint32_t, double, std::vector<AnalyzerEvent>&) override {}

    Config cfg_;
    std::vector<State> state_;
    bool has_last_t_ = false;
    double last_t_ = 0.0;
};

}  // namespace

std::unique_ptr<Analyzer> make_slot_coverage_analyzer() {
    return std::make_unique<SlotAnalyzer>();
}

}  // namespace vb
