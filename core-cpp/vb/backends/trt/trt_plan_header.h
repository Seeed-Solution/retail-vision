// Safe Ultralytics 4-byte little-endian JSON metadata header stripper for
// TensorRT .engine files (M4). Pure C++17 / no CUDA dependency so CPU unit
// tests can cover every malformed/overflow edge case.
#pragma once

#include "vb/json.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

namespace vb {

inline constexpr size_t kTrtHeaderMaxBytes = 1024u * 1024u;  // 1 MiB upper bound

struct TrtPlanSlice {
    const uint8_t* data = nullptr;
    size_t size = 0;
    size_t offset = 0;
    bool stripped = false;
};

// Inspect a loaded TensorRT engine buffer. Ultralytics exports `.engine` files
// as [uint32_le meta_len][meta_json][raw_trt_plan]. Strip the prefix only when:
//   - size > 4 and 0 < meta_len <= kTrtHeaderMaxBytes and meta_len < size - 4
//   - bytes [4, 4 + meta_len) parse as a JSON object containing at least one
//     Ultralytics metadata key ("names", "stride", "imgsz", "batch").
// Any mismatch safely falls back to the unmodified buffer (offset 0).
inline TrtPlanSlice extract_trt_plan(const uint8_t* data, size_t size) {
    const TrtPlanSlice raw{data, size, 0, false};
    if (!data || size <= 4u) return raw;

    const size_t len = static_cast<size_t>(data[0])
                     | (static_cast<size_t>(data[1]) << 8)
                     | (static_cast<size_t>(data[2]) << 16)
                     | (static_cast<size_t>(data[3]) << 24);
    if (len == 0u || len > kTrtHeaderMaxBytes || len >= size - 4u) {
        return raw;
    }
    // Reject any raw NUL byte inside [4, 4 + len): nlohmann/json may stop
    // parsing at '\0' and accept a valid prefix followed by trailing garbage.
    if (std::memchr(data + 4u, '\0', len) != nullptr) {
        return raw;
    }

    try {
        const std::string header(reinterpret_cast<const char*>(data + 4u), len);
        const Json j = json_parse(header);
        if (!j.is_object()) return raw;
        if (!(j.contains("names") || j.contains("stride")
              || j.contains("imgsz") || j.contains("batch"))) {
            return raw;
        }
    } catch (...) {
        return raw;
    }

    const size_t offset = 4u + len;
    return TrtPlanSlice{data + offset, size - offset, offset, true};
}

}  // namespace vb
