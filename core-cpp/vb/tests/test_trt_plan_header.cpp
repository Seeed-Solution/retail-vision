// Pure CPU unit tests for Ultralytics 4-byte JSON header stripping (M4).
#include "trt_plan_header.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

std::vector<uint8_t> pack_u32le(uint32_t len, const std::string& header,
                                const std::vector<uint8_t>& plan) {
    std::vector<uint8_t> out;
    out.reserve(4 + header.size() + plan.size());
    out.push_back(static_cast<uint8_t>(len & 0xFFu));
    out.push_back(static_cast<uint8_t>((len >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>((len >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((len >> 24) & 0xFFu));
    out.insert(out.end(), header.begin(), header.end());
    out.insert(out.end(), plan.begin(), plan.end());
    return out;
}

void assert_raw(const vb::TrtPlanSlice& s, const uint8_t* data, size_t size,
                const char* label) {
    check(!s.stripped, label);
    check(s.offset == 0u, label);
    check(s.data == data, label);
    check(s.size == size, label);
}

}  // namespace

int main() {
    const std::vector<uint8_t> plan = {'f', 't', 'r', 't', 0x10, 0x20, 0x30, 0x40};

    // 1. Null / tiny buffers (size <= 4) fall back cleanly.
    {
        auto s0 = vb::extract_trt_plan(nullptr, 0);
        assert_raw(s0, nullptr, 0, "null/empty buffer");
        const uint8_t tiny[4] = {1, 0, 0, 0};
        auto s4 = vb::extract_trt_plan(tiny, sizeof(tiny));
        assert_raw(s4, tiny, sizeof(tiny), "4-byte tiny buffer");
    }

    // 2. UINT32_MAX overflow length falls back without UB.
    {
        auto buf = pack_u32le(0xFFFFFFFFu, "{\"names\":{\"0\":\"a\"}}", plan);
        auto s = vb::extract_trt_plan(buf.data(), buf.size());
        assert_raw(s, buf.data(), buf.size(), "UINT32_MAX length overflow");
    }

    // 3. Truncated header (declared len > remaining bytes) falls back.
    {
        const std::string hdr = "{\"names\":{\"0\":\"fire\"}}";
        auto buf = pack_u32le(static_cast<uint32_t>(hdr.size() + 100), hdr, plan);
        auto s = vb::extract_trt_plan(buf.data(), buf.size());
        assert_raw(s, buf.data(), buf.size(), "truncated header len");
    }

    // 4. Empty plan payload (4 + len == size) falls back.
    {
        const std::string hdr = "{\"names\":{\"0\":\"fire\"}}";
        auto buf = pack_u32le(static_cast<uint32_t>(hdr.size()), hdr, {});
        auto s = vb::extract_trt_plan(buf.data(), buf.size());
        assert_raw(s, buf.data(), buf.size(), "empty plan payload (4+len==size)");
    }

    // 5. Header exceeding 1 MiB upper bound falls back.
    {
        std::string huge = "{\"names\":{\"0\":\"";
        huge.append(vb::kTrtHeaderMaxBytes, 'a');
        huge.append("\"}}");
        auto buf = pack_u32le(static_cast<uint32_t>(huge.size()), huge, plan);
        auto s = vb::extract_trt_plan(buf.data(), buf.size());
        assert_raw(s, buf.data(), buf.size(), "header exceeds 1 MiB bound");
    }

    // 6. Fake '{' garbage / malformed JSON falls back.
    {
        const std::string bad = "{\"names\": broken";
        auto buf = pack_u32le(static_cast<uint32_t>(bad.size()), bad, plan);
        auto s = vb::extract_trt_plan(buf.data(), buf.size());
        assert_raw(s, buf.data(), buf.size(), "fake '{' malformed JSON");
    }

    // 7. Valid JSON array / scalar / non-Ultralytics object all fall back.
    {
        for (const std::string& hdr : {
                 std::string("[\"names\",\"stride\"]"),
                 std::string("12345"),
                 std::string("{\"foo\":\"bar\"}"),
             }) {
            auto buf = pack_u32le(static_cast<uint32_t>(hdr.size()), hdr, plan);
            auto s = vb::extract_trt_plan(buf.data(), buf.size());
            assert_raw(s, buf.data(), buf.size(), "non-Ultralytics JSON rejected");
        }
    }

    // 8. Raw TRT plan without header falls back untouched.
    {
        auto s = vb::extract_trt_plan(plan.data(), plan.size());
        assert_raw(s, plan.data(), plan.size(), "raw TRT plan untouched");
    }

    // 9. Valid Ultralytics metadata header strips cleanly to exact plan bytes.
    {
        const std::string hdr =
            "{\"stride\":32,\"batch\":1,\"imgsz\":[640,640],"
            "\"names\":{\"0\":\"fire\",\"1\":\"smoke\"}}";
        auto buf = pack_u32le(static_cast<uint32_t>(hdr.size()), hdr, plan);
        auto s = vb::extract_trt_plan(buf.data(), buf.size());
        check(s.stripped, "valid Ultralytics header stripped");
        check(s.offset == 4u + hdr.size(), "valid Ultralytics offset exact");
        check(s.size == plan.size(), "valid Ultralytics size exact");
        check(s.data == buf.data() + 4u + hdr.size(), "valid Ultralytics ptr exact");
        check(std::memcmp(s.data, plan.data(), plan.size()) == 0,
              "valid Ultralytics payload matches raw plan");
    }

    // 10. Each supported Ultralytics key triggers stripping independently.
    {
        for (const std::string& hdr : {
                 std::string("{\"names\":{\"0\":\"person\"}}"),
                 std::string("{\"stride\":32}"),
                 std::string("{\"imgsz\":[640,640]}"),
                 std::string("{\"batch\":1}"),
             }) {
            auto buf = pack_u32le(static_cast<uint32_t>(hdr.size()), hdr, plan);
            auto s = vb::extract_trt_plan(buf.data(), buf.size());
            check(s.stripped && s.offset == 4u + hdr.size() && s.size == plan.size(),
                  "single Ultralytics key triggers strip");
        }
    }

    // 11. Raw NUL + trailing junk inside declared header span is rejected (M6).
    {
        std::string hdr = "{\"stride\":32}";
        hdr.push_back('\0');
        hdr.append("junk");
        auto buf = pack_u32le(static_cast<uint32_t>(hdr.size()), hdr, plan);
        auto s = vb::extract_trt_plan(buf.data(), buf.size());
        assert_raw(s, buf.data(), buf.size(), "raw NUL + junk in header span");
    }

    // 12. Single trailing raw NUL inside declared header span is rejected (M6).
    {
        std::string hdr = "{\"stride\":32}";
        hdr.push_back('\0');
        auto buf = pack_u32le(static_cast<uint32_t>(hdr.size()), hdr, plan);
        auto s = vb::extract_trt_plan(buf.data(), buf.size());
        assert_raw(s, buf.data(), buf.size(), "single trailing raw NUL in header span");
    }

    // 13. Legal JSON escape sequences inside header string values are accepted (M6).
    {
        const std::string hdr =
            "{\"names\":{\"0\":\"fire \\\"a\\\"\\nline\"},\"stride\":32}";
        auto buf = pack_u32le(static_cast<uint32_t>(hdr.size()), hdr, plan);
        auto s = vb::extract_trt_plan(buf.data(), buf.size());
        check(s.stripped, "valid escaped JSON header stripped");
        check(s.offset == 4u + hdr.size(), "valid escaped JSON offset exact");
        check(s.size == plan.size(), "valid escaped JSON size exact");
        check(s.data == buf.data() + 4u + hdr.size(), "valid escaped JSON ptr exact");
        check(std::memcmp(s.data, plan.data(), plan.size()) == 0,
              "valid escaped JSON payload matches raw plan");
    }

    if (g_fail) {
        std::fprintf(stderr, "test_trt_plan_header: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("test_trt_plan_header: ok\n");
    return 0;
}
