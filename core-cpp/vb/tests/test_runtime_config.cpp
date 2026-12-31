// RuntimeConfig::from_json rejects values this runtime would ignore
// (backend.align, backend.nms_threshold, native.jpeg_quality) with the same
// messages as vision_base/config.py, and accepts the defaults or absent keys.
#include <string>

#include "check.h"
#include "vb/json.h"
#include "vb/runtime.h"

using namespace vb;

static std::string load_err(const char* text) {
    std::string err;
    RuntimeConfig::from_json(json_parse(text), err, false);
    return err;
}

int main() {
    // absent keys and defaults are accepted
    CHECK_STREQ(load_err(R"({"backend": {"name": "synthetic"}})"), "");
    CHECK_STREQ(load_err(R"({"backend": {"name": "synthetic", "align": "center",
                                         "nms_threshold": 0.45},
                             "native": {"jpeg_quality": 85}})"), "");
    // cpu / rknn / trt / synthetic honor both center and top_left
    CHECK_STREQ(load_err(R"({"backend": {"name": "synthetic", "align": "top_left"}})"), "");
    CHECK_STREQ(load_err(R"({"backend": {"name": "rknn", "align": "top_left"}})"), "");
    CHECK_STREQ(load_err(R"({"backend": {"name": "trt", "align": "top_left"}})"), "");
    CHECK_STREQ(load_err(R"({"backend": {"name": "cpu", "align": "top_left"}})"), "");
    // hailo only supports center; cvi only supports top_left
    CHECK_STREQ(load_err(R"({"backend": {"name": "hailo", "align": "center"}})"), "");
    CHECK_STREQ(load_err(R"({"backend": {"name": "hailo", "align": "top_left"}})"),
                "backend.align: 'top_left' is not supported by backend 'hailo' "
                "(only 'center')");
    CHECK_STREQ(load_err(R"({"backend": {"name": "cvi", "align": "top_left"}})"), "");
    CHECK_STREQ(load_err(R"({"backend": {"name": "cvi", "align": "center"}})"),
                "backend.align: 'center' is not supported by backend 'cvi' "
                "(only 'top_left')");
    CHECK_STREQ(load_err(R"({"backend": {"name": "cvi"}})"),
                "backend.align: 'center' is not supported by backend 'cvi' "
                "(only 'top_left')");
    CHECK_STREQ(load_err(R"({"backend": {"name": "synthetic", "align": "bottom"}})"),
                "backend.align: must be 'center' or 'top_left'");
    // Explicit null and non-integer float quality must be rejected (matching Python config.py)
    CHECK_STREQ(load_err(R"({"backend": {"name": "synthetic", "align": null}})"),
                "backend.align: must be 'center' or 'top_left'");
    CHECK_STREQ(load_err(R"({"backend": {"name": "synthetic", "nms_threshold": null}})"),
                "backend.nms_threshold: must be a number");
    CHECK_STREQ(load_err(R"({"backend": {"name": "synthetic"},
                             "native": {"jpeg_quality": null}})"),
                "native.jpeg_quality: must be an integer");
    CHECK_STREQ(load_err(R"({"backend": {"name": "synthetic"},
                             "native": {"jpeg_quality": 85.0}})"),
                "native.jpeg_quality: must be an integer");
    // Unknown backend.decoder keys (e.g. unmerged class_groups) must fail closed
    CHECK_STREQ(load_err(R"({"backend": {"name": "synthetic",
                                         "decoder": {"type": "yolox", "class_groups": [[2, 5, 7]]}}})"),
                "backend.decoder.class_groups: unknown decoder key");
    CHECK_STREQ(load_err(R"({"backend": {"name": "synthetic", "nms_threshold": 0.5}})"),
                "backend.nms_threshold: 0.5 is not supported by this vb-runtime "
                "(only 0.45)");
    CHECK_STREQ(load_err(R"({"backend": {"name": "synthetic"},
                             "native": {"jpeg_quality": 90}})"),
                "native.jpeg_quality: 90 is not supported by this vb-runtime "
                "(only 85)");
    return 0;
}
