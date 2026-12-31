#include "vb/post.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace vb {
namespace {

float half_to_float(uint16_t h) {
    uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, f = h & 1023, u;
    if (!e) {
        if (!f) {
            u = s << 31;
        } else {
            int shift = 0;
            while ((f & 0x400) == 0) {
                f <<= 1;
                ++shift;
            }
            f &= 0x3ff;
            u = (s << 31) | (static_cast<uint32_t>(113 - shift) << 23) | (f << 13);
        }
    } else if (e == 31) {
        u = (s << 31) | 0x7f800000u | (f << 13);
    } else {
        u = (s << 31) | ((e + 112) << 23) | (f << 13);
    }
    float x;
    std::memcpy(&x, &u, 4);
    return x;
}

bool shape_2d(const TensorView& v, int64_t& c, int64_t& s, CtcLayout l) {
    if (v.dims.size() != 2 || v.dims[0] <= 0 || v.dims[1] <= 0) return false;
    c = (l == CtcLayout::CT) ? v.dims[0] : v.dims[1];
    s = (l == CtcLayout::CT) ? v.dims[1] : v.dims[0];
    const uint64_t a = static_cast<uint64_t>(v.dims[0]);
    const uint64_t b = static_cast<uint64_t>(v.dims[1]);
    if (a > std::numeric_limits<size_t>::max() / b) return false;
    const size_t expected = static_cast<size_t>(a * b);
    if (v.count == 0 || v.count != expected) return false;
    if (!v.raw_data && !v.data) return false;
    return true;
}

float value_at(const TensorView& v, size_t i) {
    const auto* p = v.raw_data ? v.raw_data : static_cast<const void*>(v.data);
    if (v.dtype == 0) return static_cast<const float*>(p)[i];
    if (v.dtype == 1)
        return static_cast<float>((static_cast<double>(static_cast<const int8_t*>(p)[i]) -
                                   static_cast<double>(v.zero_point)) *
                                  static_cast<double>(v.scale));
    if (v.dtype == 2)
        return static_cast<float>((static_cast<double>(static_cast<const uint8_t*>(p)[i]) -
                                   static_cast<double>(v.zero_point)) *
                                  static_cast<double>(v.scale));
    if (v.dtype == 3) return half_to_float(static_cast<const uint16_t*>(p)[i]);
    return std::numeric_limits<float>::quiet_NaN();
}

}  // namespace

std::string slot_argmax(const TensorView& scores, CtcLayout layout,
                        const std::vector<std::string>& charset,
                        const std::string& pad_char, bool prob_output,
                        float* mean_conf, float* min_char_conf) {
    if (mean_conf) *mean_conf = -1.0f;
    if (min_char_conf) *min_char_conf = -1.0f;
    int64_t C = 0, S = 0;
    if (!shape_2d(scores, C, S, layout) || C != static_cast<int64_t>(charset.size())) return {};

    auto offset = [&](int64_t s, int64_t c) -> uint64_t {
        return (layout == CtcLayout::CT)
                   ? static_cast<uint64_t>(c) * static_cast<uint64_t>(S) + static_cast<uint64_t>(s)
                   : static_cast<uint64_t>(s) * static_cast<uint64_t>(C) + static_cast<uint64_t>(c);
    };

    std::string out;
    std::vector<float> conf;
    conf.reserve(static_cast<size_t>(S));

    for (int64_t s = 0; s < S; ++s) {
        int64_t best_c = 0;
        float best_p = 0.0f;
        if (prob_output) {
            float mx = -std::numeric_limits<float>::infinity();
            for (int64_t c = 0; c < C; ++c) {
                const uint64_t off = offset(s, c);
                if (off >= scores.count) return {};
                const float x = value_at(scores, static_cast<size_t>(off));
                if (!std::isfinite(x) || x < -1e-3f || x > 1.001f) return {};
                if (c == 0 || x > mx) {
                    mx = x;
                    best_c = c;
                }
            }
            best_p = std::clamp(mx, 0.0f, 1.0f);
        } else {
            float mx = -std::numeric_limits<float>::infinity();
            for (int64_t c = 0; c < C; ++c) {
                const uint64_t off = offset(s, c);
                if (off >= scores.count) return {};
                const float x = value_at(scores, static_cast<size_t>(off));
                if (!std::isfinite(x)) return {};
                if (c == 0 || x > mx) {
                    mx = x;
                    best_c = c;
                }
            }
            float sum = 0.0f;
            for (int64_t c = 0; c < C; ++c) {
                const float x = value_at(scores, static_cast<size_t>(offset(s, c)));
                sum += std::exp(x - mx);
            }
            if (!std::isfinite(sum) || sum <= 0.0f) return {};
            best_p = std::clamp(1.0f / sum, 0.0f, 1.0f);
        }

        const std::string& sym = charset[static_cast<size_t>(best_c)];
        if (!pad_char.empty() && sym == pad_char) continue;
        out += sym;
        conf.push_back(best_p);
    }

    if (conf.empty()) {
        if (mean_conf) *mean_conf = 0.0f;
        if (min_char_conf) *min_char_conf = 0.0f;
    } else {
        float sum = 0.0f, mn = 1.0f;
        for (float x : conf) {
            sum += x;
            mn = std::min(mn, x);
        }
        if (mean_conf) *mean_conf = sum / static_cast<float>(conf.size());
        if (min_char_conf) *min_char_conf = mn;
    }
    return out;
}

}  // namespace vb
