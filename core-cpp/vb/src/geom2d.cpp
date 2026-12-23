// Shared 2D geometry helpers (spec BASE-1 §6.2.5, M1.16; extended in M4.1).
#include <cmath>
#include <cstddef>
#include "vb/geom2d.h"

namespace vb {

bool point_in_polygon(float x, float y, const Polygon& poly) {
    bool inside = false;
    size_t n = poly.size();
    for (size_t i = 0, j = n - 1; i < n; j = i++) {
        float xi = poly[i][0], yi = poly[i][1];
        float xj = poly[j][0], yj = poly[j][1];
        if ((yi > y) != (yj > y) &&
            x < (xj - xi) * (y - yi) / (yj - yi) + xi)
            inside = !inside;
    }
    return inside;
}

float polygon_signed_area(const Polygon& poly) {
    if (poly.size() < 3) return 0.0f;
    // Translate relative to poly[0] to avoid origin-offset cancellation.
    const double ox = static_cast<double>(poly[0][0]);
    const double oy = static_cast<double>(poly[0][1]);
    double s = 0.0;
    for (size_t i = 1; i + 1 < poly.size(); ++i) {
        const double ax = static_cast<double>(poly[i][0]) - ox;
        const double ay = static_cast<double>(poly[i][1]) - oy;
        const double bx = static_cast<double>(poly[i + 1][0]) - ox;
        const double by = static_cast<double>(poly[i + 1][1]) - oy;
        s += ax * by - bx * ay;
    }
    return static_cast<float>(s * 0.5);
}

float polygon_area(const Polygon& poly) { return std::fabs(polygon_signed_area(poly)); }

bool valid_convex_polygon(const Polygon& poly, std::string* err) {
    constexpr double kCrossEps = 1e-12;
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
        const double dx = static_cast<double>(b[0]) - static_cast<double>(a[0]);
        const double dy = static_cast<double>(b[1]) - static_cast<double>(a[1]);
        if (dx * dx + dy * dy <= kCrossEps * kCrossEps) {
            return fail("polygon has duplicate vertices");
        }
    }
    if (polygon_area(poly) < 1e-6) return fail("polygon area is too small");
    int sign = 0;
    for (size_t i = 0; i < poly.size(); ++i) {
        const auto& a = poly[i];
        const auto& b = poly[(i + 1) % poly.size()];
        const auto& c = poly[(i + 2) % poly.size()];
        const double abx = static_cast<double>(b[0]) - static_cast<double>(a[0]);
        const double aby = static_cast<double>(b[1]) - static_cast<double>(a[1]);
        const double bcx = static_cast<double>(c[0]) - static_cast<double>(b[0]);
        const double bcy = static_cast<double>(c[1]) - static_cast<double>(b[1]);
        const double ab_len = std::hypot(abx, aby);
        const double bc_len = std::hypot(bcx, bcy);
        const double cross = abx * bcy - aby * bcx;
        // Determinant rounding bound for float32 vertices in [0,1]: O(eps*(|ab|+|bc|)).
        if (std::fabs(cross) <= 1e-7 * (ab_len + bc_len)) {
            if (abx * bcx + aby * bcy < 0.0) return fail("polygon must be convex and simple");
            continue;
        }
        const int cs = cross > 0.0 ? 1 : -1;
        if (!sign) sign = cs;
        else if (sign != cs) return fail("polygon must be convex and simple");
    }
    // A constant-turn polygon with all turns in one direction has exterior
    // angle sum 2*pi; rejecting other totals catches self-intersecting stars.
    constexpr double kPi = 3.14159265358979323846;
    double turn_sum = 0.0;
    for (size_t i = 0; i < poly.size(); ++i) {
        const auto& a = poly[(i + poly.size() - 1) % poly.size()];
        const auto& b = poly[i];
        const auto& c = poly[(i + 1) % poly.size()];
        const double u = std::atan2(static_cast<double>(b[1]) - static_cast<double>(a[1]),
                                    static_cast<double>(b[0]) - static_cast<double>(a[0]));
        const double v = std::atan2(static_cast<double>(c[1]) - static_cast<double>(b[1]),
                                    static_cast<double>(c[0]) - static_cast<double>(b[0]));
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

namespace {
using PolygonD = std::vector<std::array<double, 2>>;

double polygon_area_d(const PolygonD& poly) {
    if (poly.size() < 3) return 0.0;
    const double ox = poly[0][0], oy = poly[0][1];
    double s = 0.0;
    for (size_t i = 1; i + 1 < poly.size(); ++i) {
        const double ax = poly[i][0] - ox, ay = poly[i][1] - oy;
        const double bx = poly[i + 1][0] - ox, by = poly[i + 1][1] - oy;
        s += ax * by - bx * ay;
    }
    return std::fabs(s * 0.5);
}

template <typename Inside, typename Intersect>
PolygonD clip_edge_d(const PolygonD& in, Inside inside, Intersect intersect) {
    PolygonD out;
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

PolygonD clip_polygon_rect_d(const Polygon& poly, float x0, float y0, float x1, float y1) {
    if (!std::isfinite(x0) || !std::isfinite(y0) || !std::isfinite(x1) || !std::isfinite(y1) ||
        x1 <= x0 || y1 <= y0) {
        return {};
    }
    PolygonD p;
    p.reserve(poly.size());
    for (const auto& q : poly) {
        if (!std::isfinite(q[0]) || !std::isfinite(q[1])) return {};
        p.push_back({static_cast<double>(q[0]), static_cast<double>(q[1])});
    }
    const double dx0 = static_cast<double>(x0), dy0 = static_cast<double>(y0);
    const double dx1 = static_cast<double>(x1), dy1 = static_cast<double>(y1);
    p = clip_edge_d(p, [dx0](const auto& q) { return q[0] >= dx0; },
                    [dx0](const auto& a, const auto& b) {
                        const double t = (dx0 - a[0]) / (b[0] - a[0]);
                        return std::array<double, 2>{dx0, a[1] + t * (b[1] - a[1])};
                    });
    p = clip_edge_d(p, [dx1](const auto& q) { return q[0] <= dx1; },
                    [dx1](const auto& a, const auto& b) {
                        const double t = (dx1 - a[0]) / (b[0] - a[0]);
                        return std::array<double, 2>{dx1, a[1] + t * (b[1] - a[1])};
                    });
    p = clip_edge_d(p, [dy0](const auto& q) { return q[1] >= dy0; },
                    [dy0](const auto& a, const auto& b) {
                        const double t = (dy0 - a[1]) / (b[1] - a[1]);
                        return std::array<double, 2>{a[0] + t * (b[0] - a[0]), dy0};
                    });
    p = clip_edge_d(p, [dy1](const auto& q) { return q[1] <= dy1; },
                    [dy1](const auto& a, const auto& b) {
                        const double t = (dy1 - a[1]) / (b[1] - a[1]);
                        return std::array<double, 2>{a[0] + t * (b[0] - a[0]), dy1};
                    });
    return p;
}
}  // namespace

Polygon clip_polygon_rect(const Polygon& poly, float x0, float y0, float x1, float y1) {
    const PolygonD p = clip_polygon_rect_d(poly, x0, y0, x1, y1);
    Polygon out;
    out.reserve(p.size());
    for (const auto& q : p) out.push_back({static_cast<float>(q[0]), static_cast<float>(q[1])});
    return out;
}

float polygon_intersection_area_rect(const Polygon& poly, float x0, float y0, float x1, float y1) {
    return static_cast<float>(polygon_area_d(clip_polygon_rect_d(poly, x0, y0, x1, y1)));
}

}  // namespace vb
