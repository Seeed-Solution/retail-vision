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

    for (const char* name : {"cpu", "rknn", "trt", "synthetic"})
        CHECK_STREQ(load_err((std::string(R"({"backend": {"align": "top_left", "name": ")") +
                              name + "\"}}").c_str()), "");
    CHECK_STREQ(load_err(R"({"backend": {"name": "hailo", "align": "center"}})"), "");
    CHECK_STREQ(load_err(R"({"backend": {"name": "hailo", "align": "top_left"}})"),
                "backend.align: 'top_left' is not supported by backend 'hailo'");
    CHECK_STREQ(load_err(R"({"backend": {"name": "synthetic", "align": "bottom"}})"),
                "backend.align: must be 'center' or 'top_left'");
    // Explicit null and non-integer float quality must fail closed (matching config.py).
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
    // Unknown backend.decoder keys must fail closed.
    CHECK_STREQ(load_err(R"({"backend": {"name": "synthetic",
                                         "decoder": {"type": "yolox", "unknown_knob": 1}}})"),
                "backend.decoder.unknown_knob: unknown decoder key");
    CHECK_STREQ(load_err(R"({"backend": {"name": "synthetic", "nms_threshold": 0.5}})"),
                "backend.nms_threshold: 0.5 is not supported by this vb-runtime "
                "(only 0.45)");
    CHECK_STREQ(load_err(R"({"backend": {"name": "synthetic"},
                             "native": {"jpeg_quality": 90}})"),
                "native.jpeg_quality: 90 is not supported by this vb-runtime "
                "(only 85)");

    // Values the validator accepts must reach the runtime.
    auto parse = [](const char* text) {
        std::string e;
        auto c = RuntimeConfig::from_json(json_parse(text), e, false);
        CHECK_STREQ(e, "");
        return c;
    };
    CHECK_NEAR(parse(R"({"backend": {"name": "synthetic"}})").score_threshold, 0.35, 1e-6);
    CHECK_NEAR(parse(R"({"backend": {"name": "synthetic", "score_threshold": null}})")
                   .score_threshold, 0.35, 1e-6);
    CHECK_NEAR(parse(R"({"backend": {"name": "synthetic", "score_threshold": 0.3}})")
                   .score_threshold, 0.30, 1e-6);
    for (const char* bad : {"1.5", "-0.1", "\"0.3\"", "true"})
        CHECK_STREQ(load_err((std::string(R"({"backend": {"name": "synthetic", "score_threshold": )") +
                              bad + "}}").c_str()),
                    "backend.score_threshold: must be a number in [0, 1]");
    CHECK(parse(R"({"backend": {"name": "synthetic"}})").tracker.class_aware);
    CHECK(!parse(R"({"backend": {"name": "synthetic"}, "tracker": {"class_aware": false}})")
               .tracker.class_aware);
    CHECK_STREQ(load_err(R"({"backend": {"name": "synthetic"}, "tracker": {"class_aware": 0}})"),
                "tracker.class_aware: must be a boolean");

    // decoder.class_groups also reaches the tracker
    std::string err;
    const auto cfg = RuntimeConfig::from_json(
        json_parse(R"({"backend": {"name": "synthetic", "decoder":
                       {"type": "yolox", "class_groups": [[2, 5, 7]]}}})"), err, false);
    CHECK_STREQ(err, "");
    CHECK(cfg.tracker.class_groups == (ClassGroups{{2, 5, 7}}));
    CHECK_STREQ(load_err(R"({"backend": {"name": "synthetic", "decoder":
                              {"type": "yolox", "class_groups": [[2]]}}})"),
                "backend.decoder: class_groups must be an array of disjoint groups of at "
                "least two class ids in 0..79");
    return 0;
}
