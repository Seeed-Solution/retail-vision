#include "check.h"
#include "vb/backend.h"
#include "vb/letterbox.h"
#include "vb/post.h"
#include "vb/runtime.h"
#include "vb/wire.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace vb;

std::vector<std::string> fast_plate_charset() {
    const std::string chars = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_";
    std::vector<std::string> cs;
    cs.reserve(chars.size());
    for (char c : chars) cs.emplace_back(1, c);
    return cs;
}

int index_of(const std::vector<std::string>& cs, const std::string& sym) {
    for (size_t i = 0; i < cs.size(); ++i) {
        if (cs[i] == sym) return static_cast<int>(i);
    }
    return -1;
}

// Build a [S, C] probability tensor where each slot's target symbol has p=win_p
// and the remaining C-1 classes split (1 - win_p) uniformly.
std::vector<float> make_prob_tc(const std::vector<std::string>& cs,
                                const std::vector<std::string>& slots,
                                float win_p) {
    const size_t S = slots.size();
    const size_t C = cs.size();
    const float rest = (1.0f - win_p) / static_cast<float>(C - 1);
    std::vector<float> data(S * C, rest);
    for (size_t s = 0; s < S; ++s) {
        int idx = index_of(cs, slots[s]);
        CHECK(idx >= 0);
        data[s * C + static_cast<size_t>(idx)] = win_p;
    }
    return data;
}

// Build a [C, S] probability tensor.
std::vector<float> make_prob_ct(const std::vector<std::string>& cs,
                                const std::vector<std::string>& slots,
                                float win_p) {
    const size_t S = slots.size();
    const size_t C = cs.size();
    const float rest = (1.0f - win_p) / static_cast<float>(C - 1);
    std::vector<float> data(C * S, rest);
    for (size_t s = 0; s < S; ++s) {
        int idx = index_of(cs, slots[s]);
        CHECK(idx >= 0);
        data[static_cast<size_t>(idx) * S + s] = win_p;
    }
    return data;
}

uint16_t float_to_half_simple(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((u >> 23) & 0xffu) - 127 + 15;
    uint32_t frac = (u >> 13) & 0x03ffu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | frac);
}

void test_ctc_cn_regression() {
    // Verify existing CTC greedy behavior is 100% unchanged:
    // adjacent duplicates collapse, blank separates repeated chars, CN UTF-8 works.
    const std::vector<std::string> cs = {"", "粤", "B", "8", "2"};
    const std::vector<int> seq = {1, 1, 0, 2, 3, 3, 0, 3, 4, 0};  // 粤B882
    const size_t C = cs.size();
    const size_t T = seq.size();
    std::vector<float> logits(C * T, -8.0f);
    for (size_t t = 0; t < T; ++t) {
        logits[static_cast<size_t>(seq[t]) * T + t] = 8.0f;
    }
    TensorView tv;
    tv.data = logits.data();
    tv.count = logits.size();
    tv.dims = {static_cast<int64_t>(C), static_cast<int64_t>(T)};
    float mean = -1, minc = -1;
    std::string out = ctc_greedy(tv, CtcLayout::CT, cs, &mean, &minc);
    CHECK(out == "粤B882");
    CHECK(mean > 0.999f && mean <= 1.0f);
    CHECK(minc > 0.999f && minc <= 1.0f);
}

void test_slot_argmax_repeated_chars_and_prob_output() {
    const auto cs = fast_plate_charset();
    CHECK(cs.size() == 37);

    // Case 1: 7AA8822___ (repeated A and 8 and 2, trailing pad '_') with prob_output=true.
    {
        const std::vector<std::string> slots = {"7", "A", "A", "8", "8", "2", "2", "_", "_", "_"};
        auto probs = make_prob_tc(cs, slots, 0.99f);
        // Make pad slots low-confidence (0.51) to prove pad slots do NOT drag down min_char_conf.
        const int pad_idx = index_of(cs, "_");
        for (size_t s = 7; s < 10; ++s) {
            for (size_t c = 0; c < cs.size(); ++c) probs[s * cs.size() + c] = 0.49f / 36.0f;
            probs[s * cs.size() + static_cast<size_t>(pad_idx)] = 0.51f;
        }
        TensorView tv;
        tv.data = probs.data();
        tv.count = probs.size();
        tv.dims = {10, 37};

        float mean = -1, minc = -1;
        std::string txt = slot_argmax(tv, CtcLayout::TC, cs, "_", /*prob_output=*/true, &mean, &minc);
        CHECK(txt == "7AA8822");
        CHECK_NEAR(mean, 0.99, 1e-4);
        CHECK_NEAR(minc, 0.99, 1e-4);

        // Contrast with prob_output=false on the SAME probabilities (double-softmax collapse ~0.0695).
        float collapsed_mean = -1, collapsed_minc = -1;
        std::string txt2 = slot_argmax(tv, CtcLayout::TC, cs, "_", /*prob_output=*/false,
                                       &collapsed_mean, &collapsed_minc);
        CHECK(txt2 == "7AA8822");
        CHECK(collapsed_mean < 0.08f && collapsed_mean > 0.06f);
        CHECK(collapsed_minc < 0.08f && collapsed_minc > 0.06f);
    }

    // Case 2: 8XYZ999 with CT layout and interior pad skipped.
    {
        const std::vector<std::string> slots = {"8", "X", "Y", "_", "Z", "9", "9", "9", "_", "_"};
        auto probs = make_prob_ct(cs, slots, 0.95f);
        TensorView tv;
        tv.data = probs.data();
        tv.count = probs.size();
        tv.dims = {37, 10};

        float mean = -1, minc = -1;
        std::string txt = slot_argmax(tv, CtcLayout::CT, cs, "_", /*prob_output=*/true, &mean, &minc);
        CHECK(txt == "8XYZ999");
        CHECK_NEAR(mean, 0.95, 1e-4);
        CHECK_NEAR(minc, 0.95, 1e-4);
    }

    // Case 3: raw logits with prob_output=false (calibrated softmax) and rejection under prob_output=true.
    {
        const std::vector<std::string> slots = {"0", "0", "0", "_"};
        const size_t S = slots.size(), C = cs.size();
        std::vector<float> logits(S * C, -8.0f);
        for (size_t s = 0; s < S; ++s) {
            logits[s * C + static_cast<size_t>(index_of(cs, slots[s]))] = 8.0f;
        }
        TensorView tv;
        tv.data = logits.data();
        tv.count = logits.size();
        tv.dims = {static_cast<int64_t>(S), static_cast<int64_t>(C)};

        float mean = -1, minc = -1;
        std::string txt = slot_argmax(tv, CtcLayout::TC, cs, "_", /*prob_output=*/false, &mean, &minc);
        CHECK(txt == "000");
        CHECK(mean > 0.999f && minc > 0.999f);

        // Passing raw logits (8.0) with prob_output=true must fail cleanly.
        float bad_mean = 1, bad_minc = 1;
        std::string bad = slot_argmax(tv, CtcLayout::TC, cs, "_", /*prob_output=*/true, &bad_mean, &bad_minc);
        CHECK(bad.empty() && bad_mean < 0 && bad_minc < 0);
    }

    // Case 4: empty pad_char preserves '_', all-pad yields "" with conf=0, NaN rejected, fp16 works.
    {
        const std::vector<std::string> slots = {"_", "_", "_"};
        auto probs = make_prob_tc(cs, slots, 0.98f);
        TensorView tv;
        tv.data = probs.data();
        tv.count = probs.size();
        tv.dims = {3, 37};

        float mean = -1, minc = -1;
        CHECK(slot_argmax(tv, CtcLayout::TC, cs, "_", true, &mean, &minc).empty());
        CHECK(mean == 0.0f && minc == 0.0f);

        CHECK(slot_argmax(tv, CtcLayout::TC, cs, "", true, &mean, &minc) == "___");
        CHECK_NEAR(mean, 0.98, 1e-4);

        // FP16 support
        std::vector<uint16_t> fp16(probs.size());
        for (size_t i = 0; i < probs.size(); ++i) fp16[i] = float_to_half_simple(probs[i]);
        TensorView tv16;
        tv16.raw_data = fp16.data();
        tv16.count = fp16.size();
        tv16.dims = {3, 37};
        tv16.dtype = 3;
        CHECK(slot_argmax(tv16, CtcLayout::TC, cs, "", true, &mean, &minc) == "___");
        CHECK(mean > 0.97f && mean <= 1.0f);

        // NaN rejection
        probs[5] = std::numeric_limits<float>::quiet_NaN();
        CHECK(slot_argmax(tv, CtcLayout::TC, cs, "_", true, &mean, &minc).empty());
        CHECK(mean < 0 && minc < 0);
    }
}

// ---- Runtime + Pool integration test (slot_argmax + NV12->Host RGB crop bridge) ----

struct BridgeProbe {
    std::atomic<int> copy_calls{0};
    std::atomic<int> infer_crop_calls{0};
    std::atomic<bool> saw_host_rgb{false};
};

class DmaBufSource final : public FrameSource {
    std::atomic<uint64_t> seq_{0};
public:
    bool open(std::string&) override { return true; }
    int read(FrameBuf& out, int) override {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        out = FrameBuf{};
        out.w = 16;
        out.h = 16;
        out.full_w = 16;
        out.full_h = 16;
        out.stride = 16;
        out.fmt = PixFmt::NV12;
        out.mem = Mem::DmaBuf;
        out.host = nullptr;
        out.seq = ++seq_;
        out.t_mono_s = static_cast<double>(out.seq) * 0.05;
        out.wall_ms = static_cast<double>(out.seq) * 50.0;
        return 1;
    }
    void close() override {}
    const char* decode_path() const override { return "dmabuf-test"; }
};

class StubInferContext final : public InferenceContext {
    std::shared_ptr<BridgeProbe> probe_;
public:
    explicit StubInferContext(std::shared_ptr<BridgeProbe> p) : probe_(std::move(p)) {}
    int infer(const FrameBuf* const*, size_t n, float, float,
              DetectionResult* out, std::string&) override {
        for (size_t i = 0; i < n; ++i) {
            out[i] = DetectionResult{};
            out[i].geom = letterbox_fit(16, 16, 16, 16, Align::TopLeft);
            Detection d;
            d.cx = 0.5f;
            d.cy = 0.5f;
            d.w = 0.4f;
            d.h = 0.2f;
            d.score = 0.95f;
            d.class_id = 0;
            out[i].dets.push_back(d);
        }
        return 0;
    }
    bool copy_snapshot_rgb(const FrameBuf& frame, std::vector<uint8_t>& pixels,
                           int& w, int& h, std::string&) override {
        ++probe_->copy_calls;
        w = frame.full_w > 0 ? frame.full_w : frame.w;
        h = frame.full_h > 0 ? frame.full_h : frame.h;
        pixels.assign(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u, 128);
        return true;
    }
};

class SlotStage2Context final : public Stage2Context {
    std::shared_ptr<BridgeProbe> probe_;
    std::vector<float> probs_;
public:
    SlotStage2Context(std::shared_ptr<BridgeProbe> p, std::vector<float> probs)
        : probe_(std::move(p)), probs_(std::move(probs)) {}
    int infer_crops(const FrameBuf& frame, const CropReq*, size_t n,
                    TensorView* outs, std::string& err) override {
        ++probe_->infer_crop_calls;
        if (frame.mem != Mem::Host || frame.fmt != PixFmt::RGB888 || !frame.host) {
            err = "expected bridged host RGB888 frame";
            return -1;
        }
        probe_->saw_host_rgb = true;
        for (size_t i = 0; i < n; ++i) {
            outs[i].data = probs_.data();
            outs[i].count = probs_.size();
            outs[i].dims = {10, 37};
            outs[i].dtype = 0;
            outs[i].raw_data = nullptr;
        }
        return 0;
    }
    int infer_rgb(const uint8_t*, int, int, int, TensorView* out, std::string&) override {
        out->data = probs_.data();
        out->count = probs_.size();
        out->dims = {10, 37};
        out->dtype = 0;
        out->raw_data = nullptr;
        return 0;
    }
};

class SlotTestBackend final : public Backend {
    std::shared_ptr<BridgeProbe> probe_;
    std::vector<float> probs_;
public:
    SlotTestBackend(std::shared_ptr<BridgeProbe> p, std::vector<float> probs)
        : probe_(std::move(p)), probs_(std::move(probs)) {}
    // Named "cpu" so target.stage2_backend == "cpu" exercises pool.cpp's NV12->Host bridge.
    const char* name() const override { return "cpu"; }
    Caps caps() const override {
        Caps c;
        c.max_batch = 1;
        c.max_contexts = 1;
        return c;
    }
    std::pair<int, int> model_hw() const override { return {16, 16}; }
    std::string model_sha256() const override { return "slot-test"; }
    std::unique_ptr<FrameSource> create_source(const StreamSpec&, std::string&) override {
        return std::make_unique<DmaBufSource>();
    }
    std::unique_ptr<InferenceContext> create_context(int, std::string&) override {
        return std::make_unique<StubInferContext>(probe_);
    }
    std::unique_ptr<Stage2Context> create_stage2(const Stage2Spec&, std::string&) override {
        return std::make_unique<SlotStage2Context>(probe_, probs_);
    }
};

void test_runtime_stage2_slot_argmax_and_bridge() {
    const auto cs = fast_plate_charset();
    const std::vector<std::string> slots = {"7", "A", "A", "8", "8", "2", "2", "_", "_", "_"};
    const auto probs = make_prob_tc(cs, slots, 0.99f);
    auto probe = std::make_shared<BridgeProbe>();

    std::mutex mu;
    std::condition_variable cv;
    std::vector<Json> replies;
    std::vector<Json> events;

    Writer writer;
    writer.start([&](const uint8_t* data, size_t len) {
        if (len >= 8 && std::memcmp(data, "VBE1", 4) == 0) {
            uint32_t plen = 0;
            std::memcpy(&plen, data + 4, 4);
            if (len >= 8 + plen) {
                std::string s(reinterpret_cast<const char*>(data + 8), plen);
                std::lock_guard<std::mutex> lk(mu);
                events.push_back(json_parse(s));
                cv.notify_all();
            }
        }
    });

    RuntimeConfig cfg;
    cfg.snapshot_ring = 0;  // ensure copy_snapshot_rgb is triggered ONLY by stage2 bridge
    Runtime rt(std::make_unique<SlotTestBackend>(probe, probs), cfg, writer);
    rt.on_reply_record = [&](const Json& r) {
        if (r.value("op", "") == "reply") {
            std::lock_guard<std::mutex> lk(mu);
            replies.push_back(r);
            cv.notify_all();
        }
    };
    std::string err;
    CHECK(rt.start(err));

    auto wait_reply = [&](const std::string& req) -> Json {
        std::unique_lock<std::mutex> lk(mu);
        bool ok = cv.wait_for(lk, std::chrono::seconds(3), [&] {
            for (const auto& r : replies) {
                if (r.value("req", "") == req) return true;
            }
            return false;
        });
        CHECK(ok);
        for (const auto& r : replies) {
            if (r.value("req", "") == req) return r;
        }
        return Json();
    };

    // 1. Default CTC decoder MUST still reject non-empty charset[0].
    rt.handle_line(Json{
        {"op", "add"},
        {"req", "ctc-bad"},
        {"stream", {{"index", 1}, {"url", "dmabuf://0"}}},
        {"analyzers", Json::array({
            {{"name", "stage2"}, {"config", {
                {"model_path", "unused.onnx"},
                {"input_hw", {64, 128}},
                {"charset", cs},
                {"ctc_layout", "tc"},
            }}},
        })},
    });
    auto r_bad = wait_reply("ctc-bad");
    CHECK(!r_bad.at("ok").get<bool>());
    CHECK(r_bad.at("error").get<std::string>().find("charset[0] must be blank") != std::string::npos);

    // 2. Explicit pad_char absent from charset MUST be rejected for slot_argmax.
    rt.handle_line(Json{
        {"op", "add"},
        {"req", "pad-bad"},
        {"stream", {{"index", 2}, {"url", "dmabuf://0"}}},
        {"analyzers", Json::array({
            {{"name", "stage2"}, {"config", {
                {"model_path", "unused.onnx"},
                {"input_hw", {64, 128}},
                {"charset", cs},
                {"ctc_layout", "tc"},
                {"decoder", "slot_argmax"},
                {"pad_char", "#"},
                {"prob_output", true},
            }}},
        })},
    });
    auto r_pad = wait_reply("pad-bad");
    CHECK(!r_pad.at("ok").get<bool>());
    CHECK(r_pad.at("error").get<std::string>().find("pad_char") != std::string::npos);

    // 3. Valid slot_argmax (omitting pad_char to verify default '_') + prob_output=true + NV12 bridge.
    rt.handle_line(Json{
        {"op", "add"},
        {"req", "slot-ok"},
        {"stream", {{"index", 3}, {"url", "dmabuf://0"}}},
        {"analyzers", Json::array({
            {{"name", "stage2"}, {"config", {
                {"model_path", "unused.onnx"},
                {"input_hw", {64, 128}},
                {"charset", cs},
                {"ctc_layout", "tc"},
                {"decoder", "slot_argmax"},
                {"prob_output", true},
            }}},
            {{"name", "text_vote"}, {"config", {
                {"source", "stage2"},
                {"window", 3},
                {"min_agree", 1},
                {"min_conf", 0.9},
            }}},
        })},
    });
    auto r_ok = wait_reply("slot-ok");
    CHECK(r_ok.at("ok").get<bool>());

    // Wait for text_read event.
    Json text_ev;
    {
        std::unique_lock<std::mutex> lk(mu);
        bool got = cv.wait_for(lk, std::chrono::seconds(3), [&] {
            for (const auto& e : events) {
                if (e.value("type", "") == "text_read") {
                    text_ev = e;
                    return true;
                }
            }
            return false;
        });
        CHECK(got);
    }

    CHECK(probe->copy_calls.load() >= 1);
    CHECK(probe->infer_crop_calls.load() >= 1);
    CHECK(probe->saw_host_rgb.load());
    const auto& fields = text_ev.at("fields");
    CHECK(fields.at("text").get<std::string>() == "7AA8822");
    CHECK_NEAR(fields.at("min_char_conf").get<double>(), 0.99, 1e-4);

    rt.stop();
    writer.stop();
}

}  // namespace

int main() {
    test_ctc_cn_regression();
    test_slot_argmax_repeated_chars_and_prob_output();
    test_runtime_stage2_slot_argmax_and_bridge();
    return 0;
}
