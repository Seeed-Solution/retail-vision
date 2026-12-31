// Runtime acceptance test for the BASE-1 review-fix batch (B1, A4, B4, B8, C2
// and the pool/stats defects). Deterministic: every wait is bounded and every
// assertion is on a value the test drives itself (no sleep-until-lucky).
//
//   usage: test_runtime <fixtures-dir>
//
// Sections:
//   1  B1  a control line with missing fields fails its request, no exit
//   2  A4  tracker.enabled is parsed, honoured (track_id 0), and gates
//          needs_tracks() analyzers
//   3  C2  analyzer names can never carry a load path
//   4      plugin API table validation (null mandatory callbacks)
//   5      plugin load failure reports one usable message (no null string)
//   6      configured plugin end-to-end + attribute interleaving (needs cc)
//   7      attribute interleaving unit
//   8      remove semantics: no frame after the reply, timeout != success
//   9      set_threshold: applied value on success, failure when not applied
//   10 B8  cancellable/bounded writes and stop() with a stalled peer
//   11     stats FPS window follows the query time
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <sys/socket.h>
#include <sys/wait.h>
#include <sys/types.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "check.h"
#include "pool.h"
#include "vb/backend.h"
#include "vb/json.h"
#include "vb/runtime.h"
#if defined(VB_HAVE_JPEG)
#include <turbojpeg.h>
#endif

using namespace vb;

namespace {

#if defined(VB_HAVE_JPEG)
double decode_jpeg_mean_luma(const std::vector<uint8_t>& jpg) {
    CHECK(!jpg.empty());
    tjhandle dec = tjInitDecompress();
    CHECK(dec != nullptr);
    int w = 0, h = 0, subsamp = 0, cs = 0;
    CHECK(tjDecompressHeader3(dec, jpg.data(), static_cast<unsigned long>(jpg.size()),
                              &w, &h, &subsamp, &cs) == 0);
    CHECK(w > 0 && h > 0);
    std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
    CHECK(tjDecompress2(dec, jpg.data(), static_cast<unsigned long>(jpg.size()),
                        rgb.data(), w, 0, h, TJPF_RGB, 0) == 0);
    tjDestroy(dec);
    double sum = 0.0;
    for (uint8_t v : rgb) sum += static_cast<double>(v);
    return sum / static_cast<double>(rgb.size());
}
#endif

// ---- capture sink: keeps every wire record the runtime emits --------------

struct Rec {
    std::string magic;
    std::vector<uint8_t> bytes;  // whole record (header included)
    uint32_t stream_index = 0;
};

struct Capture {
    std::mutex mu;
    std::vector<Rec> recs;

    void install(Writer& w) {
        w.start([this](const uint8_t* data, size_t /*len*/) { add(data); });
    }
    void add(const uint8_t* data) {
        uint32_t body_len;
        std::memcpy(&body_len, data + 4, 4);
        Rec r;
        r.magic.assign(data, data + 4);
        r.bytes.assign(data, data + 8 + body_len);
        if (r.magic == "VBR1" || r.magic == "VBE1")
            std::memcpy(&r.stream_index, data + 8, 4);
        std::lock_guard<std::mutex> lk(mu);
        recs.push_back(std::move(r));
    }
    size_t count(const char* magic) {
        std::lock_guard<std::mutex> lk(mu);
        size_t n = 0;
        for (auto& r : recs)
            if (r.magic == magic) ++n;
        return n;
    }
    // Control records (VBC1) with the given op.
    std::vector<Json> control(const char* op) {
        std::lock_guard<std::mutex> lk(mu);
        std::vector<Json> out;
        for (auto& r : recs) {
            if (r.magic != "VBC1") continue;
            Json j = json_parse(std::string(r.bytes.begin() + 8, r.bytes.end()));
            if (j.value("op", std::string()) == op) out.push_back(j);
        }
        return out;
    }
    std::vector<Json> snapshots() {
        std::lock_guard<std::mutex> lk(mu);
        std::vector<Json> out;
        for (auto& r : recs) {
            if (r.magic != "VBS1" || r.bytes.size() < 12) continue;
            uint32_t mlen = 0;
            std::memcpy(&mlen, r.bytes.data() + 8, 4);
            if (12 + mlen > r.bytes.size()) continue;
            out.push_back(json_parse(std::string(r.bytes.begin() + 12, r.bytes.begin() + 12 + mlen)));
        }
        return out;
    }
    std::vector<std::vector<uint8_t>> snapshot_jpegs() {
        std::lock_guard<std::mutex> lk(mu);
        std::vector<std::vector<uint8_t>> out;
        for (auto& r : recs) {
            if (r.magic != "VBS1" || r.bytes.size() < 12) continue;
            uint32_t mlen = 0;
            std::memcpy(&mlen, r.bytes.data() + 8, 4);
            if (12 + mlen >= r.bytes.size()) continue;
            out.emplace_back(r.bytes.begin() + 12 + mlen, r.bytes.end());
        }
        return out;
    }
    // Returns index of first matching record in actual Writer output order, or -1.
    int find_rec_index(const std::function<bool(const Rec&)>& pred, size_t start = 0) {
        std::lock_guard<std::mutex> lk(mu);
        for (size_t i = start; i < recs.size(); ++i) {
            if (pred(recs[i])) return static_cast<int>(i);
        }
        return -1;
    }
    Json reply_for(const std::string& req) {
        for (auto& j : control("reply"))
            if (j.value("req", std::string()) == req) return j;
        return Json();
    }
    size_t frames(uint32_t stream) {
        std::lock_guard<std::mutex> lk(mu);
        size_t n = 0;
        for (auto& r : recs) {
            if (r.magic != "VBR1" || r.stream_index != stream) continue;
            ++n;
        }
        return n;
    }
    // Last VBR1 record of a stream, or nullptr.
    bool last_frame(uint32_t stream, std::vector<uint8_t>& out) {
        std::lock_guard<std::mutex> lk(mu);
        for (auto it = recs.rbegin(); it != recs.rend(); ++it) {
            if (it->magic == "VBR1" && it->stream_index == stream) {
                out = it->bytes;
                return true;
            }
        }
        return false;
    }
    bool has_control(const char* op, const char* key, const char* value) {
        for (auto& j : control(op)) {
            if (j.dump().find(std::string("\"") + key + "\":\"" + value + "\"") !=
                std::string::npos)
                return true;
        }
        return false;
    }
    // Record order: nothing of `stream` may follow its "stopped" record.
    bool stopped_after_last_data(uint32_t stream) {
        std::lock_guard<std::mutex> lk(mu);
        size_t stopped_at = size_t(-1), last_data = 0;
        for (size_t i = 0; i < recs.size(); ++i) {
            if ((recs[i].magic == "VBR1" || recs[i].magic == "VBE1") &&
                recs[i].stream_index == stream) {
                last_data = i;
            } else if (recs[i].magic == "VBC1") {
                Json j = json_parse(
                    std::string(recs[i].bytes.begin() + 8, recs[i].bytes.end()));
                if (j.value("op", std::string()) == "stream_state" &&
                    j.value("stream_index", -1) == static_cast<int>(stream) &&
                    j.value("state", std::string()) == "stopped") {
                    stopped_at = i;
                }
            }
        }
        return stopped_at != size_t(-1) && last_data < stopped_at;
    }
};

// ---- VBR1 body decoding (spec §6.3) --------------------------------------
// `body` starts at the record's byte 8.

struct FrameView {
    uint32_t stream_index = 0, n_det = 0, kpt_per_det = 0, attr_per_det = 0;
    std::vector<uint32_t> track_ids;
    std::vector<float> attrs;
    size_t body_len = 0;

    static FrameView parse(const std::vector<uint8_t>& rec) {
        FrameView v;
        std::memcpy(&v.body_len, rec.data() + 4, 4);
        const uint8_t* b = rec.data() + 8;
        std::memcpy(&v.stream_index, b, 4);
        v.kpt_per_det = b[49];
        uint16_t n_det = 0;
        std::memcpy(&n_det, b + 50, 2);
        v.n_det = n_det;
        v.attr_per_det = b[60];
        size_t off = 64;
        for (uint32_t i = 0; i < v.n_det; ++i) {
            uint32_t tid;
            std::memcpy(&tid, b + off + 24, 4);
            v.track_ids.push_back(tid);
            off += 28;
        }
        off += size_t(v.n_det) * v.kpt_per_det * 3 * 4;
        for (uint32_t i = 0; i < v.n_det * v.attr_per_det; ++i) {
            float f;
            std::memcpy(&f, b + off, 4);
            v.attrs.push_back(f);
            off += 4;
        }
        return v;
    }
};

// ---- runtime helpers -----------------------------------------------------

Json add_line(uint32_t index, const std::string& url, const Json& analyzers,
              float score = 0.35f) {
    Json j;
    j["op"] = "add";
    j["req"] = "r-" + std::to_string(index);
    Json st;
    st["index"] = index;
    st["id"] = "syn-" + std::to_string(index);
    st["url"] = url;
    st["transport"] = "tcp";
    st["score_threshold"] = score;
    st["options"] = Json::object();
    j["stream"] = st;
    j["analyzers"] = analyzers;
    return j;
}

RuntimeConfig cfg_for(const Json& extra) {
    Json base{{"backend", {{"name", "synthetic"}, {"max_batch", 1}, {"infer_ms", 0}}},
              {"contexts_per_worker", 1},
              {"open_timeout_s", 3.0},
              {"reconnect_delay_s", 1.0},
              {"tracker", Json::object()},
              {"analyzers", Json::object({{"plugins", Json::array()}})}};
    for (auto it = extra.begin(); it != extra.end(); ++it) base[it.key()] = it.value();
    std::string ignore;
    return RuntimeConfig::from_json(base, ignore);
}

std::unique_ptr<Runtime> make_runtime(Writer& w, const Json& extra = Json::object()) {
    RuntimeConfig cfg = cfg_for(extra);
    std::string err;
    auto backend = create_backend(cfg.backend_name, cfg.backend_json, err);
    CHECK(backend != nullptr);
    return std::make_unique<Runtime>(std::move(backend), cfg, w);
}

// Bounded polling helper: returns false instead of blocking when `pred` never
// becomes true.
template <typename Pred>
bool wait_until(Pred pred, int timeout_ms = 5000) {
    auto deadline = std::chrono::steady_clock::now() +
                    std::chrono::milliseconds(timeout_ms);
    while (std::chrono::steady_clock::now() < deadline) {
        if (pred()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return pred();
}

// True while a context thread holds the stream: either it is inside
// process() (holder_mu is held for the whole frame) or it claimed the stream
// and has not released it yet. Never blocks, so a 3 s frame cannot stall the
// poll loop on the lock.
bool busy(const std::shared_ptr<StreamState>& s) {
    if (!s) return false;
    std::unique_lock<std::mutex> lk(s->holder_mu, std::try_to_lock);
    if (!lk.owns_lock()) return true;
    return s->busy;
}

// Replies travel through the Writer thread, so wait for the record to land.
Json wait_reply(Capture& cap, const std::string& req, int timeout_ms = 4000) {
    Json r;
    wait_until(
        [&] {
            r = cap.reply_for(req);
            return !r.is_null();
        },
        timeout_ms);
    return r;
}

// ---- test plugin sources -------------------------------------------------
// Compiled at test time with the system compiler against the real ABI header,
// derived from this file's path so no extra CMake plumbing is needed.

const char* kPluginSource = R"PLUGIN(
#include "vb/vb_analyzer_abi.h"
#include <stdlib.h>
#include <string.h>

#if !defined(TP_ATTRS)
#define TP_ATTRS 1
#endif

static const char* const kNames[] = {TP_ATTRS == 2 ? "tp.a0" : "tp.a",
                                     TP_ATTRS == 2 ? "tp.a1" : "tp.a"};

static void* tp_create(const char* cfg, char* err, size_t errlen) {
    (void)cfg;
    if (err && errlen) err[0] = 0;
    return calloc(1, 8);
}
static void tp_destroy(void* self) { free(self); }

static int tp_on_frame(void* self, const vb_frame_meta* m, const vb_track* tracks,
                       size_t n, float* attrs_out, vb_emit_fn emit, void* sink) {
    (void)self; (void)m; (void)emit; (void)sink;
    for (size_t i = 0; i < n; i++) {
        if (!attrs_out) continue;
#if TP_ATTRS == 2
        attrs_out[i * 2 + 0] = TP_BASE + (float)tracks[i].track_id;
        attrs_out[i * 2 + 1] = TP_BASE + 100.0f + (float)tracks[i].track_id;
#else
        attrs_out[i] = TP_BASE + (float)tracks[i].track_id;
#endif
    }
    return 0;
}
static void tp_removed(void* self, uint32_t id, double t) { (void)self; (void)id; (void)t; }

static const vb_analyzer_api kApi = {
    VB_ANALYZER_ABI,
    TP_NAME,
    TP_ATTRS,
    kNames,
#if TP_NULL_CREATE
    NULL,
#else
    tp_create,
#endif
    tp_destroy,
    tp_on_frame,
    tp_removed,
};

const vb_analyzer_api* vb_analyzer_entry(void) { return &kApi; }
)PLUGIN";

// Dummy callbacks for the synthetic API tables in section 4.
void* dummy_create(const char*, char*, size_t) { return nullptr; }
void dummy_destroy(void*) {}
int dummy_on_frame(void*, const vb_frame_meta*, const vb_track*, size_t, float*,
                   vb_emit_fn, void*) {
    return 0;
}
void dummy_on_track_removed(void*, uint32_t, double) {}

std::string dir_of_this_file() {
    std::string f = __FILE__;
    size_t slash = f.find_last_of('/');
    return slash == std::string::npos ? std::string(".") : f.substr(0, slash);
}

// Compiles one test plugin; empty string when the compiler is unavailable.
std::string build_plugin(const std::string& dir, const std::string& name,
                         const char* plugin_name, int attrs, float base,
                         bool null_create) {
    std::string src = dir + "/" + name + ".c";
    std::string so = dir + "/" + name + ".so";
    {
        std::ofstream f(src);
        f << kPluginSource;
    }
    std::string cmd = "cc -shared -fPIC -o " + so + " " + src + " -I" + dir_of_this_file() +
                      "/../include -DTP_NAME=\\\"" + plugin_name + "\\\" -DTP_ATTRS=" +
                      std::to_string(attrs) + " -DTP_BASE=" + std::to_string(base) +
                      "f -DTP_NULL_CREATE=" + (null_create ? "1" : "0") + " 2>/dev/null";
    if (std::system(cmd.c_str()) != 0) return "";
    if (!std::filesystem::exists(so)) return "";
    return so;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);  // keep progress visible on a crash
    const std::string fixtures = argc > 1 ? argv[1] : ".";
    // Directory of this test binary: the vb-runtime executable is its sibling.
    std::string prog_dir = ".";
    {
        std::string a0 = argc > 0 ? argv[0] : "";
        size_t slash = a0.find_last_of('/');
        if (slash != std::string::npos) prog_dir = a0.substr(0, slash);
    }

    // ---- 1) B1: malformed control lines fail, the process survives --------
    {
        Writer w;
        Capture cap;
        cap.install(w);
        auto rt = make_runtime(w, Json{{"contexts_per_worker", 1}});
        std::string err;
        CHECK(rt->start(err));
        Json ok_add = add_line(0, "synthetic://?w=64&h=48&fps=30", Json::array());
        rt->handle_line(ok_add);
        CHECK(wait_until([&] { return cap.frames(0) > 0; }));

        struct Case {
            const char* line;
            const char* req;
        };
        // Every field a handler dereferences, with the field missing.
        const Case cases[] = {
            {R"({"op":"snapshot","req":"b1-1"})", "b1-1"},
            {R"({"op":"snapshot","req":"b1-2","stream_index":"x"})", "b1-2"},
            {R"({"op":"remove","req":"b1-3"})", "b1-3"},
            {R"({"op":"add","req":"b1-4"})", "b1-4"},
            {R"({"op":"add","req":"b1-5","stream":{"url":"synthetic://"}})", "b1-5"},
            {R"({"op":"add","req":"b1-6","stream":{"index":9}})", "b1-6"},
            {R"({"op":"add","req":"b1-7","stream":{"index":9,"url":"synthetic://"},"analyzers":7})", "b1-7"},
            {R"({"op":"set_threshold","req":"b1-8","stream_index":0})", "b1-8"},
            {R"({"op":"set_threshold","req":"b1-9","value":0.5})", "b1-9"},
            {R"({"op":"configure_analyzer","req":"b1-10","stream_index":0})", "b1-10"},
            {R"({"op":"configure_analyzer","req":"b1-11","name":"line_cross"})", "b1-11"},
            {R"({"op":"nonsense","req":"b1-12"})", "b1-12"},
            {R"({"op":12345})", ""},
        };
        for (const auto& c : cases) {
            rt->handle_line(json_parse(c.line));
            Json r = wait_reply(cap, c.req);
            CHECK(!r.is_null());
            CHECK(r.at("ok").get<bool>() == false);
            CHECK(r.contains("error"));
        }
        // Still alive and still producing frames.
        size_t before = cap.frames(0);
        CHECK(wait_until([&] { return cap.frames(0) > before; }));
        // A valid command still works afterwards.
        Json rm;
        rm["op"] = "remove";
        rm["req"] = "b1-rm";
        rm["stream_index"] = 0;
        rt->handle_line(rm);
        CHECK(wait_reply(cap, "b1-rm").at("ok").get<bool>() == true);
        rt->stop();
        w.stop();
        std::printf("B1 missing-field replies: OK\n");
    }

    // ---- 2) A4: tracker.enabled -------------------------------------------
    {
        std::string err;
        // Type rule matches config.py:285 (must be a boolean).
        std::string e1;
        RuntimeConfig bad = RuntimeConfig::from_json(
            Json{{"backend", {{"name", "synthetic"}}}, {"tracker", {{"enabled", "yes"}}}},
            e1);
        CHECK(!e1.empty());
        CHECK(e1.find("tracker.enabled") != std::string::npos);
        std::string e2;
        RuntimeConfig rc = RuntimeConfig::from_json(
            Json{{"backend", {{"name", "synthetic"}}}, {"tracker", {{"enabled", false}}}},
            e2);
        CHECK(e2.empty());
        CHECK(rc.tracker_enabled == false);
        std::string e3;
        RuntimeConfig rc2 = RuntimeConfig::from_json(
            Json{{"backend", {{"name", "synthetic"}}}, {"tracker", Json::object()}}, e3);
        CHECK(rc2.tracker_enabled == true);  // default

        Writer w;
        Capture cap;
        cap.install(w);
        auto rt = make_runtime(w, Json{{"tracker", {{"enabled", false}}}});
        CHECK(rt->start(err));
        // A needs_tracks() analyzer is refused at add time.
        Json lines = Json::array();
        lines.push_back(Json{{"name", "line_cross"},
                             {"config", {{"lines", Json::array({Json{{"id", "l"},
                                                                    {"a", Json::array({0.0, 0.5})},
                                                                    {"b", Json::array({1.0, 0.5})}}})}}}});
        Json add = add_line(4, "synthetic://?w=64&h=48&fps=60", lines);
        rt->handle_line(add);
        Json r = wait_reply(cap, "r-4");
        CHECK(!r.is_null());
        CHECK(r.at("ok").get<bool>() == false);
        CHECK(r.at("error").get<std::string>().find("requires tracks") != std::string::npos);
        // A needs_tracks()==false analyzer is accepted.
        Json ct = Json::array();
        ct.push_back(Json{{"name", "count_threshold"}, {"config", {{"max_count", 5}}}});
        Json add2 = add_line(4, "synthetic://?w=64&h=48&fps=60", ct);
        add2["req"] = "r-4b";
        rt->handle_line(add2);
        Json r2 = wait_reply(cap, "r-4b");
        CHECK(r2.at("ok").get<bool>() == true);
        // Every detection carries track_id 0 (no tracker ran).
        std::vector<uint8_t> rec;
        CHECK(wait_until([&] { return cap.last_frame(4, rec); }));
        FrameView v = FrameView::parse(rec);
        CHECK(v.n_det == 3);
        for (uint32_t id : v.track_ids) CHECK(id == 0);
        CHECK(v.attr_per_det == 0);
        rt->stop();
        w.stop();
        std::printf("A4 tracker.enabled=false: OK\n");
    }

    // ---- 3) C2: analyzer names never carry a path -------------------------
    {
        Writer w;
        Capture cap;
        cap.install(w);
        auto rt = make_runtime(w);
        std::string err;
        CHECK(rt->start(err));
        const char* names[] = {"evil.so", "/tmp/evil.so", "../../etc/evil.so",
                               "plugin:/tmp/evil.so", "sub/dir.so"};
        int i = 0;
        for (const char* n : names) {
            Json an = Json::array();
            an.push_back(Json{{"name", n}, {"config", Json::object()}});
            std::string req = "c2-" + std::to_string(i);
            Json add = add_line(7, "synthetic://?w=32&h=32&fps=5", an);
            add["req"] = req;
            rt->handle_line(add);
            Json r = wait_reply(cap, req);
            CHECK(!r.is_null());
            CHECK(r.at("ok").get<bool>() == false);
            std::string e = r.at("error").get<std::string>();
            // Rejected as a name, never attempted as a load path: a dlopen of
            // e.g. /tmp/evil.so would report "plugin load failed".
            CHECK(e.find("must not be a path") != std::string::npos);
            CHECK(e.find("plugin load failed") == std::string::npos);
            ++i;
        }
        // An unregistered plugin id is refused too.
        Json an = Json::array();
        an.push_back(Json{{"name", "plugin:count"}, {"config", Json::object()}});
        Json add = add_line(7, "synthetic://?w=32&h=32&fps=5", an);
        add["req"] = "c2-unreg";
        rt->handle_line(add);
        Json r = wait_reply(cap, "c2-unreg");
        CHECK(!r.is_null());
        CHECK(r.at("ok").get<bool>() == false);
        CHECK(r.at("error").get<std::string>().find("unknown plugin") != std::string::npos);
        CHECK(rt->stream_count() == 0);
        rt->stop();
        w.stop();
        std::printf("C2 plugin path rejection: OK (%d names)\n", i);
    }

    // ---- 4) plugin API table validation -----------------------------------
    {
        auto table = [](const char* name, uint32_t attrs, const char* const* names_) {
            vb_analyzer_api a{};
            a.abi = VB_ANALYZER_ABI;
            a.name = name;
            a.attr_count = attrs;
            a.attr_names = names_;
            a.create = dummy_create;
            a.destroy = dummy_destroy;
            a.on_frame = dummy_on_frame;
            a.on_track_removed = dummy_on_track_removed;
            return a;
        };
        static const char* const kOne[] = {"a.b"};
        std::string err;
        vb_analyzer_api good = table("tp", 1, kOne);
        CHECK(validate_plugin_api(&good, err));

        // Each mandatory callback, null in turn.
        {
            vb_analyzer_api t = good;
            t.create = nullptr;
            CHECK(!validate_plugin_api(&t, err));
            CHECK(err.find("create") != std::string::npos);
        }
        {
            vb_analyzer_api t = good;
            t.destroy = nullptr;
            CHECK(!validate_plugin_api(&t, err));
            CHECK(err.find("destroy") != std::string::npos);
        }
        {
            vb_analyzer_api t = good;
            t.on_frame = nullptr;
            CHECK(!validate_plugin_api(&t, err));
            CHECK(err.find("on_frame") != std::string::npos);
        }
        {
            vb_analyzer_api t = good;
            t.on_track_removed = nullptr;
            CHECK(!validate_plugin_api(&t, err));
            CHECK(err.find("on_track_removed") != std::string::npos);
        }
        {
            vb_analyzer_api t = good;
            t.name = nullptr;
            CHECK(!validate_plugin_api(&t, err));
        }
        {
            vb_analyzer_api t = good;
            t.attr_names = nullptr;  // attr_count 1, no names
            CHECK(!validate_plugin_api(&t, err));
            CHECK(err.find("attr_names") != std::string::npos);
        }
        {
            vb_analyzer_api t = good;
            t.attr_count = 256;  // cannot be expressed in VBR1
            CHECK(!validate_plugin_api(&t, err));
            CHECK(err.find("255") != std::string::npos);
        }
        {
            vb_analyzer_api t = good;
            t.attr_count = 0;
            t.attr_names = nullptr;  // fine: no attributes
            CHECK(validate_plugin_api(&t, err));
        }
        std::printf("plugin api validation: OK\n");
    }

    // ---- 5) dlopen failure reports one usable message ---------------------
    {
        std::string err;
        CHECK(load_plugin_analyzer("/nonexistent/dir/vb_missing_plugin.so", err) == nullptr);
        CHECK(!err.empty());
        CHECK(err.find("plugin load failed") != std::string::npos);
        // A loadable library without the entry symbol is rejected with a
        // message, not a null string.
        std::string err2;
        auto a = load_plugin_analyzer("libSystem.B.dylib", err2);
        CHECK(a == nullptr);
        CHECK(!err2.empty());
        std::printf("plugin load errors: OK (%s)\n", err.c_str());
    }

    // ---- 6) configured plugin end-to-end + attribute interleaving ---------
    bool cc_ok = true;
    {
        std::string base = std::filesystem::temp_directory_path().string() +
                           "/vb_test_runtime_" + std::to_string(::getpid());
        std::error_code ec;
        std::filesystem::create_directories(base, ec);
        std::string so_a = build_plugin(base, "tp_a", "tp_a", 2, 10.0f, false);
        std::string so_b = build_plugin(base, "tp_b", "tp_b", 1, 30.0f, false);
        if (so_a.empty() || so_b.empty()) {
            cc_ok = false;
            std::printf("plugin end-to-end: SKIP (no working cc)\n");
        } else {
            Writer w;
            Capture cap;
            cap.install(w);
            RuntimeConfig cfg = cfg_for(Json::object());
            cfg.plugin_paths = {so_a, so_b};
            std::string err;
            auto backend = create_backend(cfg.backend_name, cfg.backend_json, err);
            CHECK(backend != nullptr);
            Runtime rt(std::move(backend), cfg, w);
            CHECK(rt.start(err));

            Json an = Json::array();
            an.push_back(Json{{"name", "plugin:tp_a"}, {"config", Json::object()}});
            an.push_back(Json{{"name", "plugin:tp_b"}, {"config", Json::object()}});
            rt.handle_line(add_line(0, "synthetic://?w=64&h=48&fps=30", an));
            Json r = wait_reply(cap, "r-0");
            CHECK(!r.is_null());
            CHECK(r.at("ok").get<bool>() == true);

            std::vector<uint8_t> rec;
            CHECK(wait_until([&] { return cap.last_frame(0, rec); }));
            FrameView v = FrameView::parse(rec);
            CHECK(v.n_det == 3);
            CHECK(v.attr_per_det == 3);  // 2 from tp_a + 1 from tp_b
            CHECK(v.attrs.size() == v.n_det * 3u);
            // [track][attribute]: tp_a's two values, then tp_b's one, per track.
            bool layout_ok = true;
            for (uint32_t i = 0; i < v.n_det; ++i) {
                float id = static_cast<float>(v.track_ids[i]);
                CHECK(v.track_ids[i] != 0);
                float* row = &v.attrs[i * 3];
                if (row[0] != 10.0f + id) layout_ok = false;
                if (row[1] != 110.0f + id) layout_ok = false;
                if (row[2] != 30.0f + id) layout_ok = false;
            }
            CHECK(layout_ok);
            rt.stop();
            w.stop();

            // A configured plugin with a null create must abort start().
            std::string so_bad = build_plugin(base, "tp_bad", "tp_bad", 1, 0.0f, true);
            CHECK(!so_bad.empty());
            {
                Writer w2;
                RuntimeConfig cfg2 = cfg_for(Json::object());
                cfg2.plugin_paths = {so_bad};
                std::string err2;
                auto b2 = create_backend(cfg2.backend_name, cfg2.backend_json, err2);
                Runtime rt2(std::move(b2), cfg2, w2);
                CHECK(!rt2.start(err2));
                CHECK(err2.find("create") != std::string::npos);
            }
            std::printf("plugin end-to-end + attr layout: OK\n");
        }
        std::filesystem::remove_all(base, ec);
    }

    // ---- 7) attribute interleaving + u8 count guard -----------------------
    {
        // Two analyzers, tracks t0/t1, spans 2 and 1 -> [track][attribute].
        const float a[] = {11, 21, 12, 22};  // analyzer A: 2 tracks x 2 attrs
        const float b[] = {31, 32};          // analyzer B: 2 tracks x 1 attr
        float out[6] = {0, 0, 0, 0, 0, 0};
        interleave_attrs(a, 2, 2, 3, 0, out);
        interleave_attrs(b, 2, 1, 3, 2, out);
        const float want[6] = {11, 21, 31, 12, 22, 32};
        for (int i = 0; i < 6; ++i) CHECK(out[i] == want[i]);
        // VBR1's per-detection counts are u8: 255 is encodable, 256 is not, and
        // the frame has to be dropped rather than sent with a clamped count.
        std::string err;
        CHECK(vbr1_counts_ok(0, 0, err));
        CHECK(vbr1_counts_ok(17, 2, err));
        CHECK(vbr1_counts_ok(255, 255, err));
        CHECK(!vbr1_counts_ok(256, 0, err));
        CHECK(err.find("keypoint count 256") != std::string::npos);
        CHECK(!vbr1_counts_ok(17, 256, err));
        CHECK(err.find("attribute count 256") != std::string::npos);
        std::printf("attr interleave + count guard: OK\n");
    }

    // ---- 8) remove: no frame after the reply, timeout is not success ------
    {
        Writer w;
        Capture cap;
        cap.install(w);
        // The frame lasts far longer than the runtime's 2 s remove timeout,
        // and the stream is observed at its *first* claim (busy was false
        // before, so the poll lands at the start of the frame), so the timeout
        // is deterministic instead of racing the end of the frame.
        auto rt = make_runtime(w, Json{{"backend", {{"name", "synthetic"},
                                                    {"max_batch", 1},
                                                    {"infer_ms", 6000}}}});
        std::string err;
        CHECK(rt->start(err));
        rt->handle_line(add_line(0, "synthetic://?w=64&h=48&fps=30", Json::array()));
        CHECK(wait_until([&] { return rt->stream(0) != nullptr; }));
        auto s = rt->stream(0);
        CHECK(s != nullptr);
        // Wait until a context thread is inside process() for this stream.
        CHECK(wait_until([&] { return busy(s); }, 4000));
        Json rm;
        rm["op"] = "remove";
        rm["req"] = "rm-slow";
        rm["stream_index"] = 0;
        auto t0 = std::chrono::steady_clock::now();
        rt->handle_line(rm);
        auto dt = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - t0).count();
        Json r = wait_reply(cap, "rm-slow");
        CHECK(!r.is_null());
        CHECK(r.at("ok").get<bool>() == false);
        CHECK(r.at("error").get<std::string>().find("timeout") != std::string::npos);
        CHECK(dt < 4000);
        CHECK(!cap.has_control("stream_state", "state", "stopped"));
        rt->stop();
        w.stop();
        std::printf("remove timeout (no success, %lld ms): OK\n", (long long)dt);
    }
    // ---- 8b) R2 M1: after busy-timeout remove fails, source_thread stays
    //          alive, emits strictly increasing frame seqs, and a later remove
    //          succeeds cleanly once the slow frame completes. ----
    {
        struct SlowFirst {
            std::atomic<int> calls{0};
        };
        class SlowFirstContext final : public InferenceContext {
        public:
            SlowFirstContext(std::unique_ptr<InferenceContext> inner,
                             std::shared_ptr<SlowFirst> st)
                : inner_(std::move(inner)), st_(std::move(st)) {}
            int infer(const FrameBuf* const* batch, size_t n, float score_thr, float nms_thr,
                      DetectionResult* out, std::string& err) override {
                if (st_->calls.fetch_add(1) == 0) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(2600));
                } else {
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                }
                return inner_->infer(batch, n, score_thr, nms_thr, out, err);
            }
        private:
            std::unique_ptr<InferenceContext> inner_;
            std::shared_ptr<SlowFirst> st_;
        };
        class SlowFirstBackend final : public Backend {
        public:
            explicit SlowFirstBackend(std::shared_ptr<SlowFirst> st) : st_(std::move(st)) {
                std::string e;
                delegate_ = create_backend("synthetic", R"({"name":"synthetic","infer_ms":0})", e);
                CHECK(delegate_ != nullptr);
            }
            const char* name() const override { return "slow_first"; }
            Caps caps() const override { return delegate_->caps(); }
            std::pair<int, int> model_hw() const override { return delegate_->model_hw(); }
            std::string model_sha256() const override { return "slow_first"; }
            std::unique_ptr<FrameSource> create_source(const StreamSpec& s, std::string& e) override {
                return delegate_->create_source(s, e);
            }
            std::unique_ptr<InferenceContext> create_context(int i, std::string& e) override {
                auto c = delegate_->create_context(i, e);
                if (!c) return nullptr;
                return std::make_unique<SlowFirstContext>(std::move(c), st_);
            }
        private:
            std::shared_ptr<SlowFirst> st_;
            std::unique_ptr<Backend> delegate_;
        };

        auto st = std::make_shared<SlowFirst>();
        Writer w;
        Capture cap;
        cap.install(w);
        RuntimeConfig cfg;
        cfg.backend_name = "slow_first";
        cfg.contexts = 1;
        cfg.open_timeout_s = 2.0;
        Runtime rt(std::make_unique<SlowFirstBackend>(st), cfg, w);
        std::string err;
        CHECK(rt.start(err));
        rt.handle_line(add_line(0, "synthetic://?w=64&h=48&fps=30", Json::array()));
        CHECK(wait_until([&] { return rt.stream(0) != nullptr; }));
        auto s = rt.stream(0);
        CHECK(s != nullptr);
        CHECK(wait_until([&] { return busy(s); }, 2000));

        // 1) First remove hits 2s busy timeout and MUST fail without killing source_thread.
        rt.handle_line(Json{{"op", "remove"}, {"req", "rm-busy-1"}, {"stream_index", 0}});
        Json r1 = wait_reply(cap, "rm-busy-1");
        CHECK(!r1.is_null() && r1.at("ok").get<bool>() == false);
        CHECK(r1.at("error").get<std::string>().find("timeout") != std::string::npos);
        CHECK(!cap.has_control("stream_state", "state", "stopped"));

        // 2) After slow frame 0 finishes, source_thread must keep delivering
        //    frames with strictly increasing seq numbers.
        auto get_seqs = [&]() -> std::vector<uint64_t> {
            std::lock_guard<std::mutex> lk(cap.mu);
            std::vector<uint64_t> out;
            for (const auto& rec : cap.recs) {
                if (rec.magic == "VBR1" && rec.stream_index == 0 && rec.bytes.size() >= 20) {
                    uint64_t seq = 0;
                    std::memcpy(&seq, rec.bytes.data() + 12, 8);
                    out.push_back(seq);
                }
            }
            return out;
        };
        CHECK(wait_until([&] { return get_seqs().size() >= 4; }, 5000));
        auto seqs = get_seqs();
        CHECK(seqs.size() >= 4);
        for (size_t i = 1; i < seqs.size(); ++i) {
            CHECK(seqs[i] > seqs[i - 1]);
        }

        // 3) Second remove now succeeds cleanly once the slow frame is done.
        rt.handle_line(Json{{"op", "remove"}, {"req", "rm-busy-2"}, {"stream_index", 0}});
        Json r2 = wait_reply(cap, "rm-busy-2");
        CHECK(!r2.is_null() && r2.at("ok").get<bool>() == true);
        CHECK(cap.has_control("stream_state", "state", "stopped"));
        CHECK(rt.stream(0) == nullptr);
        rt.stop();
        w.stop();
        std::printf("remove busy-timeout recovery (%zu frames, last seq=%llu) + second remove: OK\n",
                    seqs.size(), static_cast<unsigned long long>(seqs.back()));
    }
    {
        // Mid-batch removal: the frame of the removed stream must never land
        // after the remove reply, and a removal that succeeds must be silent
        // for that stream from then on.
        Writer w;
        Capture cap;
        cap.install(w);
        auto rt = make_runtime(w, Json{{"backend", {{"name", "synthetic"},
                                                    {"max_batch", 2},
                                                    {"infer_ms", 400}}}});
        std::string err;
        CHECK(rt->start(err));
        rt->handle_line(add_line(0, "synthetic://?w=64&h=48&fps=60", Json::array()));
        rt->handle_line(add_line(1, "synthetic://?w=64&h=48&fps=60", Json::array()));
        CHECK(wait_until([&] { return rt->stream(1) != nullptr; }));
        auto s1 = rt->stream(1);
        CHECK(s1 != nullptr);
        CHECK(wait_until([&] { return busy(s1); }, 4000));
        Json rm;
        rm["op"] = "remove";
        rm["req"] = "rm-1";
        rm["stream_index"] = 1;
        rt->handle_line(rm);
        size_t after = cap.frames(1);
        Json r = wait_reply(cap, "rm-1");
        CHECK(!r.is_null());
        CHECK(r.at("ok").get<bool>() == true);
        CHECK(cap.has_control("stream_state", "state", "stopped"));
        CHECK(cap.stopped_after_last_data(1));  // record order, not just counts
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        CHECK(cap.frames(1) == after);   // nothing after the reply
        CHECK(cap.frames(0) > 0);        // the other stream kept running
        rt->stop();
        w.stop();
        std::printf("remove mid-batch: OK\n");
    }

    // ---- 8b) a held stream does not block the streams after it -------------
    {
        // The claim loop must try_lock: while stream 0 is held (a long frame,
        // or a control op between frames), stream 1 in the same batch has to
        // keep running. With a blocking lock the single context thread would
        // park on stream 0 and neither stream would progress.
        Writer w;
        Capture cap;
        cap.install(w);
        auto rt = make_runtime(w, Json{{"backend", {{"name", "synthetic"},
                                                    {"max_batch", 2},
                                                    {"infer_ms", 0}}}});
        std::string err;
        CHECK(rt->start(err));
        rt->handle_line(add_line(0, "synthetic://?w=64&h=48&fps=60", Json::array()));
        rt->handle_line(add_line(1, "synthetic://?w=64&h=48&fps=60", Json::array()));
        CHECK(wait_until([&] { return rt->stream(0) != nullptr; }));
        auto s0 = rt->stream(0);
        CHECK(s0 != nullptr);
        // Hold stream 0 the way a frame does, from outside the pool.
        std::unique_lock<std::mutex> held(s0->holder_mu);
        size_t frames0_before = cap.frames(0);
        size_t frames1_before = cap.frames(1);
        CHECK(wait_until([&] { return cap.frames(1) > frames1_before + 5; }, 3000));
        CHECK(cap.frames(0) == frames0_before);  // stream 0 really is held
        held.unlock();
        rt->stop();
        w.stop();
        std::printf("held stream does not block others: OK\n");
    }

    // ---- 8b) stream threshold, else backend.score_threshold, else 0.35 ----
    for (bool configured : {true, false}) {
        Writer w;
        Capture cap;
        cap.install(w);
        Json backend{{"name", "synthetic"}, {"max_batch", 1}, {"infer_ms", 0}};
        if (configured) backend["score_threshold"] = 0.2;
        auto rt = make_runtime(w, Json{{"backend", backend}});
        std::string err;
        CHECK(rt->start(err));
        const double fallback = configured ? 0.2 : 0.35;
        const std::vector<std::pair<Json, double>> cases{
            {Json(), fallback}, {Json("absent"), fallback}, {Json(0.5), 0.5}, {Json(0.0), 0.0}};
        for (uint32_t i = 0; i < cases.size(); ++i) {
            Json line = add_line(i, "synthetic://?w=64&h=48&fps=60", Json::array());
            if (cases[i].first.is_string()) line["stream"].erase("score_threshold");
            else line["stream"]["score_threshold"] = cases[i].first;
            rt->handle_line(line);
            CHECK(wait_until([&] { return rt->stream(i) != nullptr; }));
            CHECK_NEAR(rt->stream(i)->spec.score_threshold, cases[i].second, 1e-6);
        }
        rt->stop();
        w.stop();
    }

    // ---- 9) set_threshold semantics ---------------------------------------
    {
        Writer w;
        Capture cap;
        cap.install(w);
        auto rt = make_runtime(w);
        std::string err;
        CHECK(rt->start(err));
        rt->handle_line(add_line(0, "synthetic://?w=64&h=48&fps=60", Json::array()));
        CHECK(wait_until([&] { return cap.frames(0) > 0; }));
        Json st;
        st["op"] = "set_threshold";
        st["req"] = "th-ok";
        st["stream_index"] = 0;
        st["value"] = 0.44;
        rt->handle_line(st);
        Json r = wait_reply(cap, "th-ok");
        CHECK(!r.is_null());
        CHECK(r.at("ok").get<bool>() == true);
        CHECK_NEAR(r.at("applied").at("value").get<double>(), 0.44, 1e-6);
        auto s = rt->stream(0);
        CHECK_NEAR(s->spec.score_threshold, 0.44, 1e-6);
        rt->stop();
        w.stop();
    }
    {
        // No frame within the apply window: failure, and the pending value is
        // dropped instead of landing later. As above, the stream is observed
        // at its first claim so the next frame is seconds away, not
        // milliseconds.
        Writer w;
        Capture cap;
        cap.install(w);
        auto rt = make_runtime(w, Json{{"backend", {{"name", "synthetic"},
                                                    {"max_batch", 1},
                                                    {"infer_ms", 6000}}}});
        std::string err;
        CHECK(rt->start(err));
        rt->handle_line(add_line(2, "synthetic://?w=64&h=48&fps=30", Json::array()));
        CHECK(wait_until([&] { return rt->stream(2) != nullptr; }));
        auto s = rt->stream(2);
        CHECK(s != nullptr);
        CHECK(wait_until([&] { return busy(s); }, 4000));
        Json st;
        st["op"] = "set_threshold";
        st["req"] = "th-slow";
        st["stream_index"] = 2;
        st["value"] = 0.9;
        rt->handle_line(st);
        Json r = wait_reply(cap, "th-slow");
        CHECK(!r.is_null());
        CHECK(r.at("ok").get<bool>() == false);
        CHECK(r.at("error").get<std::string>().find("not applied") != std::string::npos);
        CHECK_NEAR(s->spec.score_threshold, 0.35, 1e-6);  // unchanged
        rt->stop();
        w.stop();
        std::printf("set_threshold timeout: OK\n");
    }

    // ---- 10) B8: bounded/cancellable writes, stop() with a stalled peer ---
    {
        // write_all_fd: a peer that never reads must not block; the cancel
        // predicate and the deadline both end the call.
        int sv[2];
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
        int sndbuf = 4096;
        ::setsockopt(sv[1], SOL_SOCKET, SO_SNDBUF, &sndbuf, sizeof(sndbuf));
        std::vector<uint8_t> bulk(1 << 20, 0x5a);
        // Cancel from another thread after 100 ms.
        std::atomic<bool> cancel{false};
        std::thread flagger([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            cancel = true;
        });
        auto t0 = std::chrono::steady_clock::now();
        bool ok = write_all_fd(sv[1], bulk.data(), bulk.size(),
                               [&] { return cancel.load(); });
        auto dt = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - t0).count();
        flagger.join();
        CHECK(!ok);
        CHECK(dt < 1500);
        // The deadline bounds the call even when nothing cancels.
        t0 = std::chrono::steady_clock::now();
        ok = write_all_fd(sv[1], bulk.data(), bulk.size(), {}, 200);
        dt = std::chrono::duration_cast<std::chrono::milliseconds>(
                 std::chrono::steady_clock::now() - t0).count();
        CHECK(!ok);
        CHECK(dt < 1500);
        // A readable peer still receives everything (nothing cancels here).
        std::atomic<bool> never{false};
        std::thread reader([&] {
            std::vector<uint8_t> got;
            uint8_t buf[8192];
            ssize_t n;
            while ((n = ::recv(sv[0], buf, sizeof(buf), 0)) > 0)
                got.insert(got.end(), buf, buf + n);
        });
        ok = write_all_fd(sv[1], bulk.data(), bulk.size(),
                          [&] { return never.load(); });
        CHECK(ok);
        ::shutdown(sv[1], SHUT_WR);
        reader.join();
        ::close(sv[0]);
        ::close(sv[1]);
        std::printf("write_all_fd bounded/cancellable: OK\n");
    }
    {
        // Writer: a sink blocked on a peer that stopped reading must not stop
        // stop() from returning, and producers parked on backpressure must be
        // released.
        WriterConfig cfg;
        cfg.event_backpressure_limit = 8;
        cfg.stop_flush_ms = 200;
        Writer w(cfg);
        std::atomic<int> sink_calls{0};
        std::atomic<bool> sink_blocked{false};
        w.start([&](const uint8_t*, size_t) {
            ++sink_calls;
            sink_blocked = true;
            // Stand-in for a socket write whose peer is gone.
            while (!w.flush_expired()) std::this_thread::sleep_for(std::chrono::milliseconds(2));
        });
        std::atomic<int> pushed{0};
        std::atomic<bool> producers_done{false};
        std::vector<std::thread> producers;
        for (int i = 0; i < 3; ++i) {
            producers.emplace_back([&] {
                for (int k = 0; k < 100; ++k) {
                    std::vector<uint8_t> rec{'V', 'B', 'E', '1', 0, 0, 0, 0};
                    w.push_event(std::move(rec));
                    ++pushed;
                }
                producers_done = true;
            });
        }
        CHECK(wait_until([&] { return sink_blocked.load(); }, 2000));
        // The precondition: producers really are parked on backpressure.
        CHECK(wait_until([&] { return w.event_backpressure() > 0; }, 2000));
        auto t0 = std::chrono::steady_clock::now();
        w.stop();
        auto dt = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - t0).count();
        for (auto& t : producers) t.join();
        CHECK(producers_done.load());
        CHECK(dt < 3000);
        CHECK(w.flush_expired());  // the window expired, the sink gave up
        std::printf("Writer stop with stalled sink: OK (%lld ms, pushed %d, sink %d)\n",
                    (long long)dt, pushed.load(), sink_calls.load());
    }
    {
        // Runtime level: the context threads park in push_event() behind the
        // blocked sink, and rt.stop() has to release them before joining the
        // pool (otherwise the join deadlocks). A dwell analyzer with a 1 ms
        // repeat emits on every frame, so the queue overflows on its own.
        WriterConfig cfg;
        cfg.event_backpressure_limit = 4;
        cfg.stop_flush_ms = 200;
        Writer w(cfg);
        std::atomic<bool> sink_blocked{false};
        w.start([&](const uint8_t*, size_t) {
            sink_blocked = true;
            while (!w.flush_expired()) std::this_thread::sleep_for(std::chrono::milliseconds(2));
        });
        auto rt = make_runtime(w, Json{{"contexts_per_worker", 2}});
        std::string err;
        CHECK(rt->start(err));
        Json an = Json::array();
        an.push_back(Json{{"name", "dwell"},
                          {"config", {{"min_dwell_s", 0.0}, {"repeat_s", 0.001}}}});
        // Once the queue is over the limit an add() blocks in push_event (the
        // specified backpressure), so the adds run on their own thread and the
        // test body only calls stop().
        std::atomic<bool> adds_done{false};
        std::thread adder([&] {
            for (uint32_t i = 0; i < 3; ++i)
                rt->handle_line(add_line(i, "synthetic://?w=64&h=48&fps=120", an));
            adds_done = true;
        });
        CHECK(wait_until([&] { return sink_blocked.load(); }, 4000));
        CHECK(wait_until([&] { return w.event_backpressure() > 0; }, 4000));
        auto t0 = std::chrono::steady_clock::now();
        rt->stop();   // must release the parked producers before joining
        w.stop();
        auto dt = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - t0).count();
        CHECK(wait_until([&] { return adds_done.load(); }, 4000));
        adder.join();
        CHECK(dt < 3000);
        std::printf("Runtime stop with stalled sink: OK (%lld ms)\n", (long long)dt);
    }

    // ---- 11) stats FPS window ---------------------------------------------
    {
        StreamMetrics m;
        using namespace std::chrono;
        double now = duration_cast<duration<double, std::milli>>(
                         system_clock::now().time_since_epoch()).count();
        // Frames recorded 5 s ago: outside the window at query time.
        for (int i = 0; i < 30; ++i)
            m.record_frame(10.0f, 0.0f, now - 5000.0 + i * 10.0);
        Json j = m.to_json(0);
        CHECK_NEAR(j.at("fps").get<double>(), 0.0, 1e-9);
        // A single frame anywhere in the active one-second window counts as
        // one frame per second, regardless of the query phase.
        for (double age_ms : {100.0, 500.0, 900.0}) {
            StreamMetrics phase;
            phase.record_frame(10.0f, 0.0f, now - age_ms);
            Json phase_json = phase.to_json(0);
            CHECK_NEAR(phase_json.at("fps").get<double>(), 1.0, 1e-9);
        }
        // A live stream still reports a rate.
        StreamMetrics m2;
        for (int i = 0; i < 30; ++i)
            m2.record_frame(10.0f, 0.0f, now - 900.0 + i * 30.0);
        Json j2 = m2.to_json(0);
        CHECK(j2.at("fps").get<double>() > 10.0);
        CHECK(j2.at("fps").get<double>() < 60.0);
        CHECK(j2.at("processed_frames").get<uint64_t>() == 30);
        CHECK(j2.at("inference_ms_p50").get<double>() == 10.0);
        CHECK_NEAR(j2.at("last_frame_wall_ms").get<double>(), now - 900.0 + 29 * 30.0, 1e-6);
        CHECK(j2.at("infer_errors").get<uint64_t>() == 0);
        StreamMetrics fresh;
        Json jf = fresh.to_json(0);
        CHECK_NEAR(jf.at("last_frame_wall_ms").get<double>(), 0.0, 1e-9);
        CHECK(jf.at("infer_errors").get<uint64_t>() == 0);
        fresh.record_infer_error();
        fresh.record_infer_error();
        CHECK(fresh.to_json(0).at("infer_errors").get<uint64_t>() == 2);
        std::printf("stats fps window: OK (%.2f)\n", j2.at("fps").get<double>());
    }

    // ---- 12) stats JSON carries process context/time observability ---------
    {
        Writer w;
        Capture cap;
        cap.install(w);
        auto rt = make_runtime(w, Json{{"contexts_per_worker", 999}});
        std::string err;
        CHECK(rt->start(err));
        rt->emit_stats();
        CHECK(wait_until([&] { return !cap.control("stats").empty(); }));
        auto records = cap.control("stats");
        CHECK(!records.empty());
        const Json& stats = records.back();
        CHECK(stats.at("effective_contexts").is_number_unsigned());
        CHECK(stats.at("effective_contexts").get<size_t>() == rt->config().contexts);
        CHECK(stats.at("effective_contexts").get<size_t>() ==
              static_cast<size_t>(rt->backend().caps().max_contexts));
        CHECK(stats.at("stats_monotonic_ms").is_number_integer());
        CHECK(stats.at("stats_wall_ms").is_number_integer());
        CHECK(stats.at("stats_pid").get<int>() > 0);
        rt->stop();
        w.stop();
        std::printf("stats context/time JSON: OK (%zu contexts)\n",
                    stats.at("effective_contexts").get<size_t>());
    }

    // ---- 13) B4: a start failure after the writer is running exits cleanly --
    {
        // vb-runtime lives next to this test binary in the build tree. The
        // failure is triggered by a configured plugin that cannot be loaded,
        // which is where Runtime::start() fails *after* main() started the
        // writer thread: returning without stopping it used to run a joinable
        // std::thread into ~Writer and terminate (SIGABRT) instead of exiting 1.
        std::string exe = prog_dir + "/vb-runtime";
        if (!std::filesystem::exists(exe)) {
            std::printf("start-failure exit: SKIP (no %s)\n", exe.c_str());
        } else {
            std::string cfg_path = prog_dir + "/test_runtime_bad_plugin.json";
            {
                std::ofstream f(cfg_path);
                f << R"({"backend":{"name":"synthetic"},)"
                     R"("contexts_per_worker":1,)"
                     R"("analyzers":{"plugins":["/nonexistent/vb_no_such_plugin.so"]}})";
            }
            std::string cmd = exe + " --ipc-fd 0 --config " + cfg_path +
                              " >/dev/null 2>&1";
            int rc = std::system(cmd.c_str());
            std::filesystem::remove(cfg_path);
            CHECK(WIFEXITED(rc));
            CHECK(WEXITSTATUS(rc) == 1);
            std::printf("start-failure exit code: OK (%d)\n", WEXITSTATUS(rc));
        }
    }

    // ---- 14) M1 + R4-m1: open() deadline, bounded retry, and err.clear() ----
    {
        struct Probe {
            std::atomic<int> open_calls{0};
            std::atomic<int> close_calls{0};
            int delay_ms = 0;
            int fail_first_n = 0;
            bool return_ok = false;
            std::string fail_err = "probe open failed";
        };
        class ProbeSource final : public FrameSource {
        public:
            explicit ProbeSource(std::shared_ptr<Probe> p) : p_(std::move(p)) {}
            bool open(std::string& err) override {
                const int n = ++p_->open_calls;
                if (p_->delay_ms > 0)
                    std::this_thread::sleep_for(std::chrono::milliseconds(p_->delay_ms));
                if (p_->fail_first_n > 0) {
                    if (n <= p_->fail_first_n) { err = p_->fail_err; return false; }
                    return true;
                }
                if (!p_->return_ok) { err = p_->fail_err; return false; }
                return true;
            }
            int read(FrameBuf&, int) override { return 0; }
            void close() override { ++p_->close_calls; }
            const char* decode_path() const override { return "probe"; }
        private:
            std::shared_ptr<Probe> p_;
        };
        class ProbeBackend final : public Backend {
        public:
            explicit ProbeBackend(std::shared_ptr<Probe> p) : p_(std::move(p)) {
                std::string e;
                delegate_ = create_backend("synthetic", "{}", e);
                CHECK(delegate_ != nullptr);
            }
            const char* name() const override { return "probe"; }
            Caps caps() const override { return delegate_->caps(); }
            std::pair<int, int> model_hw() const override { return delegate_->model_hw(); }
            std::string model_sha256() const override { return "probe"; }
            std::unique_ptr<FrameSource> create_source(const StreamSpec&, std::string&) override {
                return std::make_unique<ProbeSource>(p_);
            }
            std::unique_ptr<InferenceContext> create_context(int i, std::string& e) override {
                return delegate_->create_context(i, e);
            }
        private:
            std::shared_ptr<Probe> p_;
            std::unique_ptr<Backend> delegate_;
        };

        // Case A: open() fails once after 30ms with open_timeout_s=0.08 ->
        // remaining 50ms < 100ms backoff -> exits at deadline with open_calls==1.
        {
            auto probe = std::make_shared<Probe>();
            probe->delay_ms = 30;
            probe->return_ok = false;
            Writer w;
            Capture cap;
            cap.install(w);
            RuntimeConfig cfg;
            cfg.backend_name = "probe";
            cfg.open_timeout_s = 0.08;
            Runtime rt(std::make_unique<ProbeBackend>(probe), cfg, w);
            std::string err;
            CHECK(rt.start(err));
            rt.handle_line(Json{
                {"op", "add"}, {"req", "open-retry-bound"},
                {"stream", {{"index", 0}, {"id", "p0"}, {"url", "probe://0"}}},
            });
            CHECK(wait_until([&] { return !cap.reply_for("open-retry-bound").is_null(); }, 2000));
            Json rep = cap.reply_for("open-retry-bound");
            CHECK(!rep.value("ok", true));
            CHECK_STREQ(rep.value("error", std::string()), "probe open failed");
            CHECK(probe->open_calls.load() == 1);
            CHECK(rt.stream(0) == nullptr);
            rt.stop();
            w.stop();
        }
        // Case B: open() returns true AFTER open_timeout_s (150ms > 50ms) ->
        // must close immediately, fail with "open timeout", and never register.
        {
            auto probe = std::make_shared<Probe>();
            probe->delay_ms = 150;
            probe->return_ok = true;
            Writer w;
            Capture cap;
            cap.install(w);
            RuntimeConfig cfg;
            cfg.backend_name = "probe";
            cfg.open_timeout_s = 0.05;
            Runtime rt(std::make_unique<ProbeBackend>(probe), cfg, w);
            std::string err;
            CHECK(rt.start(err));
            rt.handle_line(Json{
                {"op", "add"}, {"req", "open-slow-true"},
                {"stream", {{"index", 0}, {"id", "p1"}, {"url", "probe://1"}}},
            });
            CHECK(wait_until([&] { return !cap.reply_for("open-slow-true").is_null(); }, 2000));
            Json rep = cap.reply_for("open-slow-true");
            CHECK(!rep.value("ok", true));
            CHECK_STREQ(rep.value("error", std::string()), "open timeout");
            CHECK(probe->open_calls.load() == 1);
            CHECK(probe->close_calls.load() >= 1);
            CHECK(rt.stream(0) == nullptr);
            rt.stop();
            w.stop();
        }
        // Case C (R4-m1): first open() fails with "pending", second succeeds,
        // ROI read() keeps returning 0 -> err must have been cleared on open
        // success so final error is exactly "roi handshake timeout".
        {
            auto probe = std::make_shared<Probe>();
            probe->delay_ms = 5;
            probe->fail_first_n = 1;
            probe->fail_err = "pending";
            Writer w;
            Capture cap;
            cap.install(w);
            RuntimeConfig cfg;
            cfg.backend_name = "probe";
            cfg.open_timeout_s = 0.25;
            Runtime rt(std::make_unique<ProbeBackend>(probe), cfg, w);
            std::string err;
            CHECK(rt.start(err));
            rt.handle_line(Json{
                {"op", "add"}, {"req", "open-retry-roi-timeout"},
                {"stream", {
                    {"index", 0}, {"id", "p2"}, {"url", "probe://2"},
                    {"options", {{"roi_crop", {0.1, 0.1, 0.9, 0.9}}}},
                }},
            });
            CHECK(wait_until([&] { return !cap.reply_for("open-retry-roi-timeout").is_null(); }, 2000));
            Json rep = cap.reply_for("open-retry-roi-timeout");
            CHECK(!rep.value("ok", true));
            CHECK_STREQ(rep.value("error", std::string()), "roi handshake timeout");
            CHECK(probe->open_calls.load() == 2);
            CHECK(probe->close_calls.load() >= 1);
            CHECK(rt.stream(0) == nullptr);
            rt.stop();
            w.stop();
        }
        std::printf("open deadline + R4-m1 err.clear: OK\n");
    }

    // ---- 15) M1 + M2: non-blocking op_remove (long read & reconnect backoff)
    //          and cancel of slow in-flight open() ----
    {
        // M1a: registered stream with long read_delay_ms=3000 + healthy stream 1.
        // Removing stream 0 must wake read(), join outside streams_mu_ so other
        // stream queries stay unblocked, emit no spurious "reconnecting", and
        // allow clean index 0 reuse afterwards.
        {
            Writer w;
            Capture cap;
            cap.install(w);
            RuntimeConfig cfg;
            cfg.backend_name = "synthetic";
            cfg.backend_json = R"({"name":"synthetic","infer_ms":0})";
            cfg.open_timeout_s = 2.0;
            cfg.reconnect_delay_s = 2.0;
            std::string err;
            auto b = create_backend("synthetic", cfg.backend_json, err);
            CHECK(b != nullptr);
            Runtime rt(std::move(b), cfg, w);
            CHECK(rt.start(err));
            rt.handle_line(Json{
                {"op", "add"}, {"req", "m1a-add0"},
                {"stream", {{"index", 0}, {"id", "slow0"},
                            {"url", "synthetic://?w=64&h=48&fps=5&read_delay_ms=3000"}}},
            });
            rt.handle_line(Json{
                {"op", "add"}, {"req", "m1a-add1"},
                {"stream", {{"index", 1}, {"id", "fast1"},
                            {"url", "synthetic://?w=64&h=48&fps=20"}}},
            });
            CHECK(wait_until([&] {
                return !cap.reply_for("m1a-add0").is_null() &&
                       !cap.reply_for("m1a-add1").is_null();
            }, 3000));
            CHECK(cap.reply_for("m1a-add0").value("ok", false));
            CHECK(cap.reply_for("m1a-add1").value("ok", false));
            std::this_thread::sleep_for(std::chrono::milliseconds(80));

            // Verify streams_mu_ is released during remove teardown and that
            // index 0 stays reserved until close()+join() finishes by also
            // exercising a gated slow-closing source alongside stream 1.
            const auto t0 = std::chrono::steady_clock::now();
            rt.handle_line(Json{{"op", "remove"}, {"req", "m1a-rm0"}, {"stream_index", 0}});
            const auto dt_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0).count();

            CHECK(wait_until([&] { return !cap.reply_for("m1a-rm0").is_null(); }, 1000));
            Json rm_rep = cap.reply_for("m1a-rm0");
            CHECK(rm_rep.value("ok", false));
            CHECK(dt_ms < 500);
            CHECK(rt.stream(0) == nullptr);
            CHECK(rt.stream(1) != nullptr);

            // Zero spurious "reconnecting" for stream 0; "stopped" must be present.
            int s0_reconnecting = 0, s0_stopped = 0;
            for (const auto& j : cap.control("stream_state")) {
                if (j.value("stream_index", -1) != 0) continue;
                const std::string st = j.value("state", std::string());
                if (st == "reconnecting") ++s0_reconnecting;
                if (st == "stopped") ++s0_stopped;
            }
            CHECK(s0_reconnecting == 0);
            CHECK(s0_stopped >= 1);

            // Index 0 can be reused cleanly after remove finishes.
            rt.handle_line(Json{
                {"op", "add"}, {"req", "m1a-reuse0"},
                {"stream", {{"index", 0}, {"id", "reused0"},
                            {"url", "synthetic://?w=64&h=48&fps=20"}}},
            });
            CHECK(wait_until([&] { return !cap.reply_for("m1a-reuse0").is_null(); }, 2000));
            CHECK(cap.reply_for("m1a-reuse0").value("ok", false));
            CHECK(rt.stream(0) != nullptr);
            rt.stop();
            w.stop();
        }

        // M1a-lock: deterministic barrier inside FrameSource::close() proves
        // streams_mu_ is NOT held while closing/joining AND stream index 0
        // remains occupied until teardown finishes.
        {
            struct Gate {
                std::mutex mu;
                std::condition_variable cv;
                bool in_close = false;
                bool allow_close = false;
                bool closed = false;
            };
            class GatedSource final : public FrameSource {
            public:
                explicit GatedSource(std::shared_ptr<Gate> g) : g_(std::move(g)) {}
                bool open(std::string&) override { return true; }
                int read(FrameBuf&, int timeout_ms) override {
                    std::unique_lock<std::mutex> lk(g_->mu);
                    g_->cv.wait_for(lk, std::chrono::milliseconds(timeout_ms > 0 ? timeout_ms : 20),
                                    [&] { return g_->closed; });
                    return g_->closed ? -1 : 0;
                }
                void close() override {
                    std::unique_lock<std::mutex> lk(g_->mu);
                    g_->closed = true;
                    g_->in_close = true;
                    g_->cv.notify_all();
                    g_->cv.wait_for(lk, std::chrono::milliseconds(2000),
                                    [&] { return g_->allow_close; });
                }
                const char* decode_path() const override { return "gated"; }
            private:
                std::shared_ptr<Gate> g_;
            };
            class GatedBackend final : public Backend {
            public:
                explicit GatedBackend(std::shared_ptr<Gate> g) : g_(std::move(g)) {
                    std::string e;
                    delegate_ = create_backend("synthetic", "{}", e);
                }
                const char* name() const override { return "gated"; }
                Caps caps() const override { return delegate_->caps(); }
                std::pair<int, int> model_hw() const override { return delegate_->model_hw(); }
                std::string model_sha256() const override { return "gated"; }
                std::unique_ptr<FrameSource> create_source(const StreamSpec& spec, std::string& e) override {
                    if (spec.index == 0 && spec.id == "gated0")
                        return std::make_unique<GatedSource>(g_);
                    return delegate_->create_source(spec, e);
                }
                std::unique_ptr<InferenceContext> create_context(int i, std::string& e) override {
                    return delegate_->create_context(i, e);
                }
            private:
                std::shared_ptr<Gate> g_;
                std::unique_ptr<Backend> delegate_;
            };

            auto gate = std::make_shared<Gate>();
            Writer w;
            Capture cap;
            cap.install(w);
            RuntimeConfig cfg;
            cfg.backend_name = "gated";
            cfg.open_timeout_s = 2.0;
            Runtime rt(std::make_unique<GatedBackend>(gate), cfg, w);
            std::string err;
            CHECK(rt.start(err));
            rt.handle_line(Json{
                {"op", "add"}, {"req", "g-add0"},
                {"stream", {{"index", 0}, {"id", "gated0"}, {"url", "gated://0"}}},
            });
            rt.handle_line(Json{
                {"op", "add"}, {"req", "g-add1"},
                {"stream", {{"index", 1}, {"id", "other1"}, {"url", "synthetic://?w=64&h=48&fps=20"}}},
            });
            CHECK(wait_until([&] {
                return !cap.reply_for("g-add0").is_null() && !cap.reply_for("g-add1").is_null();
            }, 2000));
            CHECK(cap.reply_for("g-add0").value("ok", false));
            CHECK(cap.reply_for("g-add1").value("ok", false));

            std::thread remover([&] {
                rt.handle_line(Json{{"op", "remove"}, {"req", "g-rm0"}, {"stream_index", 0}});
            });
            {
                std::unique_lock<std::mutex> lk(gate->mu);
                CHECK(gate->cv.wait_for(lk, std::chrono::milliseconds(1500),
                                        [&] { return gate->in_close; }));
            }
            // While op_remove is blocked inside close(), streams_mu_ must be
            // unlocked (stream(1) returns immediately) AND index 0 detached
            // from streams_ while reserved in removing_indices_ against reuse.
            CHECK(rt.stream(1) != nullptr);
            CHECK(rt.stream(0) == nullptr);
            rt.handle_line(Json{
                {"op", "add"}, {"req", "g-reuse0"},
                {"stream", {{"index", 0}, {"id", "reuse0"}, {"url", "synthetic://?w=64&h=48&fps=20"}}},
            });
            CHECK(wait_until([&] { return !cap.reply_for("g-reuse0").is_null(); }, 1000));
            CHECK(!cap.reply_for("g-reuse0").value("ok", true));
            {
                std::lock_guard<std::mutex> lk(gate->mu);
                gate->allow_close = true;
            }
            gate->cv.notify_all();
            remover.join();
            CHECK(wait_until([&] { return !cap.reply_for("g-rm0").is_null(); }, 1000));
            CHECK(cap.reply_for("g-rm0").value("ok", false));
            CHECK(rt.stream(0) == nullptr);
            rt.stop();
            w.stop();
        }

        // M1b: registered stream in long reconnect backoff (reconnect_delay_s=5.0)
        // must exit immediately on op_remove without waiting the backoff.
        {
            Writer w;
            Capture cap;
            cap.install(w);
            RuntimeConfig cfg;
            cfg.backend_name = "synthetic";
            cfg.backend_json = R"({"name":"synthetic","infer_ms":0})";
            cfg.open_timeout_s = 2.0;
            cfg.reconnect_delay_s = 5.0;
            std::string err;
            auto b = create_backend("synthetic", cfg.backend_json, err);
            CHECK(b != nullptr);
            Runtime rt(std::move(b), cfg, w);
            CHECK(rt.start(err));
            rt.handle_line(Json{
                {"op", "add"}, {"req", "m1b-add0"},
                {"stream", {{"index", 0}, {"id", "flaky0"},
                            {"url", "synthetic://?w=64&h=48&fps=50&fail_at_seq=1"}}},
            });
            CHECK(wait_until([&] {
                for (const auto& j : cap.control("stream_state")) {
                    if (j.value("stream_index", -1) == 0 &&
                        j.value("state", std::string()) == "reconnecting")
                        return true;
                }
                return false;
            }, 3000));

            const auto t0 = std::chrono::steady_clock::now();
            rt.handle_line(Json{{"op", "remove"}, {"req", "m1b-rm0"}, {"stream_index", 0}});
            const auto dt_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0).count();
            CHECK(wait_until([&] { return !cap.reply_for("m1b-rm0").is_null(); }, 1000));
            CHECK(cap.reply_for("m1b-rm0").value("ok", false));
            CHECK(dt_ms < 500);
            CHECK(rt.stream(0) == nullptr);

            int s0_reconnecting = 0, s0_stopped = 0;
            for (const auto& j : cap.control("stream_state")) {
                if (j.value("stream_index", -1) != 0) continue;
                const std::string st = j.value("state", std::string());
                if (st == "reconnecting") ++s0_reconnecting;
                if (st == "stopped") ++s0_stopped;
            }
            CHECK(s0_reconnecting == 1);
            CHECK(s0_stopped >= 1);

            rt.handle_line(Json{
                {"op", "add"}, {"req", "m1b-reuse0"},
                {"stream", {{"index", 0}, {"id", "reused0"},
                            {"url", "synthetic://?w=64&h=48&fps=20"}}},
            });
            CHECK(wait_until([&] { return !cap.reply_for("m1b-reuse0").is_null(); }, 2000));
            CHECK(cap.reply_for("m1b-reuse0").value("ok", false));
            rt.stop();
            w.stop();
        }

        // M2: cancelling an in-flight slow open() via remove wakes active_source
        // immediately via close() and prevents registration.
        {
            struct CancelProbe {
                std::mutex mu;
                std::condition_variable cv;
                bool in_open = false;
                bool closed = false;
                std::atomic<int> close_calls{0};
            };
            class CancelSource final : public FrameSource {
            public:
                explicit CancelSource(std::shared_ptr<CancelProbe> p) : p_(std::move(p)) {}
                bool open(std::string& err) override {
                    std::unique_lock<std::mutex> lk(p_->mu);
                    p_->in_open = true;
                    p_->cv.notify_all();
                    if (p_->cv.wait_for(lk, std::chrono::milliseconds(3000),
                                        [&] { return p_->closed; })) {
                        err = "cancelled";
                        return false;
                    }
                    return true;
                }
                int read(FrameBuf&, int) override { return 0; }
                void close() override {
                    ++p_->close_calls;
                    {
                        std::lock_guard<std::mutex> lk(p_->mu);
                        p_->closed = true;
                    }
                    p_->cv.notify_all();
                }
                const char* decode_path() const override { return "cancel_probe"; }
            private:
                std::shared_ptr<CancelProbe> p_;
            };
            class CancelBackend final : public Backend {
            public:
                explicit CancelBackend(std::shared_ptr<CancelProbe> p) : p_(std::move(p)) {
                    std::string e;
                    delegate_ = create_backend("synthetic", "{}", e);
                }
                const char* name() const override { return "cancel_probe"; }
                Caps caps() const override { return delegate_->caps(); }
                std::pair<int, int> model_hw() const override { return delegate_->model_hw(); }
                std::string model_sha256() const override { return "cancel_probe"; }
                std::unique_ptr<FrameSource> create_source(const StreamSpec&, std::string&) override {
                    return std::make_unique<CancelSource>(p_);
                }
                std::unique_ptr<InferenceContext> create_context(int i, std::string& e) override {
                    return delegate_->create_context(i, e);
                }
            private:
                std::shared_ptr<CancelProbe> p_;
                std::unique_ptr<Backend> delegate_;
            };

            auto cp = std::make_shared<CancelProbe>();
            Writer w;
            Capture cap;
            cap.install(w);
            RuntimeConfig cfg;
            cfg.backend_name = "cancel_probe";
            cfg.open_timeout_s = 5.0;
            Runtime rt(std::make_unique<CancelBackend>(cp), cfg, w);
            std::string err;
            CHECK(rt.start(err));
            rt.handle_line(Json{
                {"op", "add"}, {"req", "m2-slow-add"},
                {"stream", {{"index", 0}, {"id", "c0"}, {"url", "probe://c0"}}},
            });
            {
                std::unique_lock<std::mutex> lk(cp->mu);
                CHECK(cp->cv.wait_for(lk, std::chrono::milliseconds(1500),
                                      [&] { return cp->in_open; }));
            }
            const auto t0 = std::chrono::steady_clock::now();
            rt.handle_line(Json{{"op", "remove"}, {"req", "m2-cancel"}, {"stream_index", 0}});
            CHECK(wait_until([&] {
                return !cap.reply_for("m2-slow-add").is_null() &&
                       !cap.reply_for("m2-cancel").is_null();
            }, 1500));
            const auto dt_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0).count();
            CHECK(dt_ms < 500);
            CHECK(cap.reply_for("m2-cancel").value("ok", false));
            CHECK(!cap.reply_for("m2-slow-add").value("ok", true));
            CHECK(cp->close_calls.load() >= 1);
            CHECK(rt.stream(0) == nullptr);
            rt.stop();
            w.stop();
        }
        std::printf("non-blocking op_remove + slow open cancel: OK\n");
    }

    // ---- W1-1c M07 / M1 / M2 / M3 / m04 regression suite ----
    {
        auto make_rgb_frame = [](uint64_t seq, uint8_t fill = 0x40) {
            auto pix = std::make_shared<std::vector<uint8_t>>(64 * 48 * 3, fill);
            FrameBuf f;
            f.seq = seq; f.w = 64; f.h = 48; f.stride = 64 * 3;
            f.fmt = PixFmt::RGB888; f.mem = Mem::Host;
            f.host = pix->data(); f.full_host = f.host;
            f.full_stride = f.stride; f.full_w = 64; f.full_h = 48;
            f.t_mono_s = std::chrono::duration<double>(
                             std::chrono::steady_clock::now().time_since_epoch()).count();
            f.hold = pix;
            return f;
        };

        // 0. M1: Controlled file:// first-frame read MUST reuse original add deadline.
        //    (a) slow open (160ms) + slow first frame (160ms) > open_timeout_s (0.25s)
        //        -> add fails, never registers, never emits running.
        //    (b) slow open (120ms) + timely first frame (60ms) < open_timeout_s (0.50s)
        //        -> add succeeds, registers, emits running.
        for (bool should_succeed : {false, true}) {
            struct SlowFirstSource : public FrameSource {
                int open_ms, first_ms;
                uint64_t seq = 0;
                SlowFirstSource(int om, int fm) : open_ms(om), first_ms(fm) {}
                bool open(std::string&) override {
                    std::this_thread::sleep_for(std::chrono::milliseconds(open_ms));
                    return !is_shutdown();
                }
                int read(FrameBuf& out, int timeout_ms) override {
                    if (seq == 0) {
                        const int wait_ms = std::min(first_ms, std::max(1, timeout_ms));
                        std::this_thread::sleep_for(std::chrono::milliseconds(wait_ms));
                        first_ms -= wait_ms;
                        if (first_ms > 0) return kReadTimeout;
                    } else {
                        std::this_thread::sleep_for(std::chrono::milliseconds(15));
                    }
                    auto pix = std::make_shared<std::vector<uint8_t>>(64 * 48 * 3, 0x33);
                    out.seq = seq++; out.w = 64; out.h = 48; out.stride = 64 * 3;
                    out.fmt = PixFmt::RGB888; out.mem = Mem::Host;
                    out.host = pix->data(); out.full_host = out.host;
                    out.full_stride = out.stride; out.full_w = 64; out.full_h = 48;
                    out.t_mono_s = 1.0 + static_cast<double>(out.seq) * 0.01;
                    out.hold = pix;
                    return kReadFrame;
                }
                void close() override {}
                const char* decode_path() const override { return "slow_first"; }
            };
            struct SlowFirstBackend : public Backend {
                int om, fm;
                std::unique_ptr<Backend> del;
                SlowFirstBackend(int o, int f) : om(o), fm(f) {
                    std::string e; del = create_backend("synthetic", "{}", e);
                }
                const char* name() const override { return "slow_first"; }
                Caps caps() const override { Caps c = del->caps(); c.file_source = true; return c; }
                std::pair<int, int> model_hw() const override { return del->model_hw(); }
                std::string model_sha256() const override { return "slow_first"; }
                std::unique_ptr<FrameSource> create_source(const StreamSpec&, std::string&) override {
                    return std::make_unique<SlowFirstSource>(om, fm);
                }
                std::unique_ptr<InferenceContext> create_context(int i, std::string& e) override {
                    return del->create_context(i, e);
                }
            };
            Writer w; Capture cap; cap.install(w);
            RuntimeConfig cfg;
            cfg.backend_name = "slow_first";
            cfg.open_timeout_s = should_succeed ? 0.50 : 0.25;
            Runtime rt(std::make_unique<SlowFirstBackend>(
                           should_succeed ? 120 : 160, should_succeed ? 60 : 160), cfg, w);
            std::string err;
            CHECK(rt.start(err));
            rt.handle_line(Json{
                {"op", "add"}, {"req", "m1-add"},
                {"stream", {{"index", 0}, {"id", "f0"}, {"url", "file:///virtual/m1.mp4"}}},
            });
            CHECK(wait_until([&] { return !cap.reply_for("m1-add").is_null(); }, 2500));
            if (!should_succeed) {
                CHECK(!cap.reply_for("m1-add").value("ok", true));
                CHECK(rt.stream(0) == nullptr);
                CHECK(!cap.has_control("stream_state", "state", "running"));
            } else {
                CHECK(cap.reply_for("m1-add").value("ok", false));
                CHECK(rt.stream(0) != nullptr);
                CHECK(wait_until([&] { return cap.has_control("stream_state", "state", "running"); }, 2000));
            }
            rt.stop();
            w.stop();
        }

        // 1. M2: Deterministic shutdown-return barrier + open/join counters on real
        //    SyntheticSource(open_delay_ms=2000) wrapper (zero sleep guesswork).
        {
            struct TrackedSyntheticSource : public FrameSource {
                std::unique_ptr<FrameSource> inner;
                std::atomic<int>* open_calls;
                std::mutex* smu;
                std::condition_variable* scv;
                bool* shutdown_done;
                TrackedSyntheticSource(std::unique_ptr<FrameSource> in, std::atomic<int>* oc,
                                       std::mutex* m, std::condition_variable* c, bool* sd)
                    : inner(std::move(in)), open_calls(oc), smu(m), scv(c), shutdown_done(sd) {}
                bool open(std::string& e) override {
                    open_calls->fetch_add(1, std::memory_order_acq_rel);
                    return inner->open(e);
                }
                bool open_until(double dl, std::string& e, bool* nr = nullptr) override {
                    if (is_shutdown()) {
                        if (nr) *nr = true;
                        e = "source shut down";
                        return false;
                    }
                    open_calls->fetch_add(1, std::memory_order_acq_rel);
                    return inner->open_until(dl, e, nr);
                }
                int read(FrameBuf& out, int ms) override { return inner->read(out, ms); }
                void close() override { inner->close(); }
                void shutdown() override {
                    FrameSource::shutdown();
                    inner->shutdown();
                    {
                        std::lock_guard<std::mutex> lk(*smu);
                        *shutdown_done = true;
                    }
                    scv->notify_all();
                }
                const char* decode_path() const override { return inner->decode_path(); }
            };
            struct TrackedSynBackend : public Backend {
                std::unique_ptr<Backend> del;
                std::atomic<int>* open_calls;
                std::mutex* smu;
                std::condition_variable* scv;
                bool* shutdown_done;
                TrackedSynBackend(std::atomic<int>* oc, std::mutex* m,
                                  std::condition_variable* c, bool* sd)
                    : open_calls(oc), smu(m), scv(c), shutdown_done(sd) {
                    std::string e;
                    del = create_backend("synthetic", R"({"name":"synthetic","infer_ms":0})", e);
                }
                const char* name() const override { return "synthetic"; }
                Caps caps() const override { return del->caps(); }
                std::pair<int, int> model_hw() const override { return del->model_hw(); }
                std::string model_sha256() const override { return del->model_sha256(); }
                std::unique_ptr<FrameSource> create_source(const StreamSpec& sp, std::string& e) override {
                    auto in = del->create_source(sp, e);
                    if (!in) return nullptr;
                    return std::make_unique<TrackedSyntheticSource>(
                        std::move(in), open_calls, smu, scv, shutdown_done);
                }
                std::unique_ptr<InferenceContext> create_context(int i, std::string& e) override {
                    return del->create_context(i, e);
                }
            };

            std::atomic<int> open_calls{0}, join_count{0};
            std::mutex bmu;
            std::condition_variable bcv;
            bool at_barrier = false, shutdown_done = false, release_barrier = false;

            Writer w; Capture cap; cap.install(w);
            RuntimeConfig cfg;
            cfg.backend_name = "synthetic";
            cfg.open_timeout_s = 4.0;
            cfg.reconnect_delay_s = 0.0;
            Runtime rt(std::make_unique<TrackedSynBackend>(
                           &open_calls, &bmu, &bcv, &shutdown_done), cfg, w);
            rt.on_source_joined_hook = [&](uint32_t) { join_count.fetch_add(1); };
            rt.on_reopen_before_open_hook = [&](uint32_t) {
                std::unique_lock<std::mutex> lk(bmu);
                at_barrier = true;
                bcv.notify_all();
                bcv.wait(lk, [&] { return release_barrier; });
            };
            std::string err;
            CHECK(rt.start(err));
            rt.handle_line(Json{
                {"op", "add"}, {"req", "m2-syn-add"},
                {"stream", {{"index", 0}, {"id", "syn0"},
                            {"url", "synthetic://?w=64&h=48&fps=50&open_delay_ms=2000&fail_at_seq=1"}}},
            });
            CHECK(wait_until([&] { return !cap.reply_for("m2-syn-add").is_null(); }, 5000));
            CHECK(cap.reply_for("m2-syn-add").value("ok", false));
            CHECK(open_calls.load() == 1);
            {
                std::unique_lock<std::mutex> lk(bmu);
                CHECK(bcv.wait_for(lk, std::chrono::milliseconds(3000), [&] { return at_barrier; }));
            }
            std::thread remover([&] {
                rt.handle_line(Json{{"op", "remove"}, {"req", "m2-syn-rm"}, {"stream_index", 0}});
            });
            // Deterministic barrier: wait until shutdown() has actually returned!
            {
                std::unique_lock<std::mutex> lk(bmu);
                CHECK(bcv.wait_for(lk, std::chrono::milliseconds(2000), [&] { return shutdown_done; }));
                release_barrier = true;
            }
            const auto t0 = std::chrono::steady_clock::now();
            bcv.notify_all();
            remover.join();
            const auto dt_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                   std::chrono::steady_clock::now() - t0).count();
            CHECK(dt_ms < 400);
            CHECK(open_calls.load() == 1);  // NEVER entered SyntheticSource::open() after shutdown
            CHECK(join_count.load() == 1);  // joined exactly once
            CHECK(wait_until([&] { return !cap.reply_for("m2-syn-rm").is_null(); }, 1000));
            CHECK(cap.reply_for("m2-syn-rm").value("ok", false));
            rt.stop();
            CHECK(join_count.load() == 1);
            w.stop();
        }

        // 2. M3a (normal remove): removing_indices_ rejects concurrent add/dup remove,
        //    and actual Writer record stream obeys strict order:
        //    old stream_state=stopped < remove ok reply < re-add ok reply < gen-2 VBR1 frame.
        {
            Writer w; Capture cap; cap.install(w);
            RuntimeConfig cfg;
            cfg.backend_name = "synthetic";
            cfg.backend_json = R"({"name":"synthetic","infer_ms":0})";
            std::string err;
            auto b = create_backend("synthetic", cfg.backend_json, err);
            Runtime rt(std::move(b), cfg, w);
            CHECK(rt.start(err));
            rt.handle_line(Json{
                {"op", "add"}, {"req", "m3a-add0"},
                {"stream", {{"index", 0}, {"id", "s0"}, {"url", "synthetic://?w=64&h=48&fps=30"}}},
            });
            CHECK(wait_until([&] { return !cap.reply_for("m3a-add0").is_null(); }, 2000));
            CHECK(cap.reply_for("m3a-add0").value("ok", false));

            std::mutex bmu; std::condition_variable bcv;
            bool paused = false, go = false;
            rt.on_remove_before_stopped_hook = [&](uint32_t) {
                std::unique_lock<std::mutex> lk(bmu);
                paused = true;
                bcv.notify_all();
                bcv.wait(lk, [&] { return go; });
            };
            std::thread rm([&] {
                rt.handle_line(Json{{"op", "remove"}, {"req", "m3a-rm0"}, {"stream_index", 0}});
            });
            {
                std::unique_lock<std::mutex> lk(bmu);
                CHECK(bcv.wait_for(lk, std::chrono::milliseconds(2000), [&] { return paused; }));
            }
            rt.handle_line(Json{
                {"op", "add"}, {"req", "m3a-add-blocked"},
                {"stream", {{"index", 0}, {"id", "s0-new"}, {"url", "synthetic://?w=64&h=48&fps=30"}}},
            });
            rt.handle_line(Json{{"op", "remove"}, {"req", "m3a-rm-dup"}, {"stream_index", 0}});
            rt.handle_line(Json{{"op", "remove"}, {"req", "m3a-rm-99"}, {"stream_index", 99}});
            rt.handle_line(Json{
                {"op", "add"}, {"req", "m3a-add-still-blocked"},
                {"stream", {{"index", 0}, {"id", "s0-new2"}, {"url", "synthetic://?w=64&h=48&fps=30"}}},
            });
            CHECK(wait_until([&] {
                return !cap.reply_for("m3a-add-blocked").is_null() &&
                       !cap.reply_for("m3a-rm-dup").is_null() &&
                       !cap.reply_for("m3a-rm-99").is_null() &&
                       !cap.reply_for("m3a-add-still-blocked").is_null();
            }, 2000));
            CHECK(!cap.reply_for("m3a-add-blocked").value("ok", true));
            CHECK(!cap.reply_for("m3a-rm-dup").value("ok", true));
            CHECK(!cap.reply_for("m3a-rm-99").value("ok", true));
            CHECK(!cap.reply_for("m3a-add-still-blocked").value("ok", true));

            { std::lock_guard<std::mutex> lk(bmu); go = true; }
            bcv.notify_all();
            rm.join();
            CHECK(wait_until([&] { return !cap.reply_for("m3a-rm0").is_null(); }, 1000));
            CHECK(cap.reply_for("m3a-rm0").value("ok", false));

            rt.on_remove_before_stopped_hook = nullptr;
            rt.handle_line(Json{
                {"op", "add"}, {"req", "m3a-readd"},
                {"stream", {{"index", 0}, {"id", "s0-gen2"}, {"url", "synthetic://?w=64&h=48&fps=30"}}},
            });
            CHECK(wait_until([&] { return !cap.reply_for("m3a-readd").is_null(); }, 2000));
            CHECK(cap.reply_for("m3a-readd").value("ok", false));
            const int idx_stopped = cap.find_rec_index([](const Rec& r) {
                if (r.magic != "VBC1") return false;
                auto j = json_parse(std::string(r.bytes.begin() + 8, r.bytes.end()));
                return j.value("op", std::string()) == "stream_state" &&
                       j.value("stream_index", -1) == 0 &&
                       j.value("state", std::string()) == "stopped";
            });
            const int idx_rm_reply = cap.find_rec_index([](const Rec& r) {
                if (r.magic != "VBC1") return false;
                auto j = json_parse(std::string(r.bytes.begin() + 8, r.bytes.end()));
                return j.value("op", std::string()) == "reply" &&
                       j.value("req", std::string()) == "m3a-rm0" && j.value("ok", false);
            });
            const int idx_readd_reply = cap.find_rec_index([](const Rec& r) {
                if (r.magic != "VBC1") return false;
                auto j = json_parse(std::string(r.bytes.begin() + 8, r.bytes.end()));
                return j.value("op", std::string()) == "reply" &&
                       j.value("req", std::string()) == "m3a-readd" && j.value("ok", false);
            });
            CHECK(idx_stopped >= 0 && idx_rm_reply > idx_stopped && idx_readd_reply > idx_rm_reply);
            // Wait for at least one gen-2 VBR1 frame, then scan the FULL interval
            // starting at idx_stopped + 1 so no premature gen-2 running/VBR1 record
            // before remove's ok:true reply can be skipped (R2 Minor).
            CHECK(wait_until([&] {
                return cap.find_rec_index([](const Rec& r) {
                    return r.magic == "VBR1" && r.stream_index == 0;
                }, static_cast<size_t>(idx_stopped + 1)) > idx_stopped;
            }, 2000));
            const int first_gen2_idx = cap.find_rec_index([](const Rec& r) {
                if (r.magic == "VBR1" && r.stream_index == 0) return true;
                if (r.magic == "VBC1") {
                    auto j = json_parse(std::string(r.bytes.begin() + 8, r.bytes.end()));
                    return j.value("op", std::string()) == "stream_state" &&
                           j.value("stream_index", -1) == 0 &&
                           j.value("state", std::string()) == "running";
                }
                return false;
            }, static_cast<size_t>(idx_stopped + 1));
            CHECK(first_gen2_idx > idx_rm_reply);
            rt.stop();
            w.stop();
        }

        // 3. M3b (M2 deterministic concurrency): controllable blocking sink +
        //    push_event() filling events_queued_ to real backpressure, explicit
        //    stop() wait-point hook (active_removes_ == 0), takeover failure reply
        //    emitted outside streams_mu_ (verified by calling rt.stream(0) inside
        //    on_reply_record), and exact single join across both phases.
        for (int phase = 0; phase < 2; ++phase) {
            WriterConfig wcfg;
            wcfg.event_backpressure_limit = 4;
            wcfg.stop_flush_ms = 80;
            Writer w(wcfg);
            std::mutex smu; std::condition_variable scv;
            bool block_sink = false, sink_blocked = false, release_sink = false;
            w.start([&](const uint8_t*, size_t) {
                std::unique_lock<std::mutex> lk(smu);
                if (block_sink && !release_sink) {
                    sink_blocked = true;
                    scv.notify_all();
                    scv.wait(lk, [&] { return release_sink; });
                }
            });
            RuntimeConfig cfg;
            cfg.backend_name = "synthetic";
            cfg.backend_json = R"({"name":"synthetic","infer_ms":0})";
            std::string err;
            auto b = create_backend("synthetic", cfg.backend_json, err);
            Runtime rt(std::move(b), cfg, w);
            std::atomic<int> join_count{0};
            std::atomic<bool> added_ok{false}, rm_reply_seen{false}, rm_reply_ok{false};
            std::atomic<bool> stopped_seen{false}, streams_mu_free_in_reply{false};
            rt.on_source_joined_hook = [&](uint32_t) { join_count.fetch_add(1); };
            rt.on_reply_record = [&](const Json& j) {
                const std::string op = j.value("op", std::string());
                if (op == "reply" && j.value("req", std::string()) == "m3b-add" && j.value("ok", false))
                    added_ok = true;
                if (op == "stream_state" && j.value("state", std::string()) == "stopped")
                    stopped_seen = true;
                if (op == "reply" && j.value("req", std::string()) == "m3b-rm") {
                    // Must NOT hold streams_mu_ when invoking on_reply_record / reply!
                    (void)rt.stream(0);
                    streams_mu_free_in_reply = true;
                    rm_reply_ok = j.value("ok", false);
                    rm_reply_seen = true;
                }
            };
            CHECK(rt.start(err));
            rt.handle_line(Json{
                {"op", "add"}, {"req", "m3b-add"},
                {"stream", {{"index", 0}, {"id", "s0"}, {"url", "synthetic://?w=64&h=48&fps=30"}}},
            });
            CHECK(wait_until([&] { return added_ok.load(); }, 2000));

            std::mutex bmu; std::condition_variable bcv;
            bool hit = false, release_rm = false, stop_at_wait = false;
            auto hook = [&](uint32_t) {
                std::unique_lock<std::mutex> lk(bmu);
                hit = true;
                bcv.notify_all();
                bcv.wait(lk, [&] { return release_rm; });
            };
            if (phase == 0) rt.on_remove_phase1_hook = hook;
            else rt.on_remove_before_stopped_hook = hook;
            rt.on_stop_waiting_removes_hook = [&] {
                std::lock_guard<std::mutex> lk(bmu);
                stop_at_wait = true;
                bcv.notify_all();
            };

            std::thread rm([&] {
                rt.handle_line(Json{{"op", "remove"}, {"req", "m3b-rm"}, {"stream_index", 0}});
            });
            {
                std::unique_lock<std::mutex> lk(bmu);
                CHECK(bcv.wait_for(lk, std::chrono::milliseconds(2000), [&] { return hit; }));
            }

            // Block the Writer sink and fill events_queued_ via push_event() to
            // prove real event backpressure.
            { std::lock_guard<std::mutex> lk(smu); block_sink = true; }
            std::vector<uint8_t> ev;
            wire_encode_json_record("VBC1", R"({"op":"stats"})", ev);
            w.push_event(ev);  // triggers sink_blocked
            {
                std::unique_lock<std::mutex> lk(smu);
                CHECK(scv.wait_for(lk, std::chrono::milliseconds(2000), [&] { return sink_blocked; }));
            }
            // Push 4 more events to fill events_queued_ == event_backpressure_limit (4).
            for (int i = 0; i < 4; ++i) w.push_event(ev);
            // Prove 5th push_event blocks on real backpressure until Writer drains/stops.
            std::atomic<bool> bp_pusher_done{false};
            std::thread bp_pusher([&] { w.push_event(ev); bp_pusher_done = true; });
            CHECK(wait_until([&] { return w.event_backpressure() > 0; }, 2000));
            CHECK(!bp_pusher_done.load());

            std::atomic<bool> stop_done{false};
            std::thread stopper([&] { rt.stop(); stop_done = true; });
            // Deterministic barrier: stop() MUST reach active_removes_ wait point and NOT return!
            {
                std::unique_lock<std::mutex> lk(bmu);
                CHECK(bcv.wait_for(lk, std::chrono::milliseconds(2000), [&] { return stop_at_wait; }));
            }
            CHECK(!stop_done.load());
            // Release sink while stop() is still waiting on op_remove, OR keep sink
            // blocked until stop() finishes: test w.stop() discards cleanly in phase 1
            // and both push_event calls return cleanly once sink/stop releases.
            {
                std::lock_guard<std::mutex> lk(smu);
                release_sink = true;
            }
            scv.notify_all();
            bp_pusher.join();
            CHECK(bp_pusher_done.load());
            CHECK(!stop_done.load());  // STILL blocked in stop() on active_removes_ == 1!

            { std::lock_guard<std::mutex> lk(bmu); release_rm = true; }
            bcv.notify_all();
            rm.join();
            stopper.join();
            CHECK(stop_done.load());
            CHECK(join_count.load() == 1);  // exact single join across both phases!
            CHECK(rm_reply_seen.load() && streams_mu_free_in_reply.load());
            if (phase == 0) {
                CHECK(!rm_reply_ok.load());  // taken over by stop()
            } else {
                CHECK(stopped_seen.load() && rm_reply_ok.load());
            }
            w.stop();
        }

        // 4. Exact raw VBC1 counts (4 failures -> 2 reconnecting + 1 error;
        //    recovery + EOF loops -> 1 more running).
        {
            struct FailureThenLoopSource : public FrameSource {
                int phase = 0, failures_done = 0, loop_frames = 0;
                uint64_t seq = 0;
                std::atomic<int> total_frames{0}, total_eofs{0};
                bool open(std::string& e) override {
                    if (phase == 1 && failures_done < 3) {
                        ++failures_done; e = "reopen err"; return false;
                    }
                    if (phase == 1) phase = 2;
                    loop_frames = 0;
                    return true;
                }
                int read(FrameBuf& out, int) override {
                    if (phase == 0 && seq == 1) { phase = 1; return kReadError; }
                    if (phase == 2 && loop_frames >= 3) { total_eofs.fetch_add(1); return kReadEof; }
                    if (total_frames.load() >= 12) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(10));
                        return kReadTimeout;
                    }
                    ++loop_frames;
                    auto pix = std::make_shared<std::vector<uint8_t>>(64 * 48 * 3, static_cast<uint8_t>(seq & 0xff));
                    out.seq = seq++; total_frames.fetch_add(1);
                    out.w = 64; out.h = 48; out.stride = 64 * 3;
                    out.fmt = PixFmt::RGB888; out.mem = Mem::Host;
                    out.host = pix->data(); out.full_host = out.host;
                    out.full_stride = out.stride; out.full_w = 64; out.full_h = 48;
                    out.t_mono_s = 1.0 + static_cast<double>(out.seq) * 0.01;
                    out.hold = pix;
                    return kReadFrame;
                }
                void close() override {}
                const char* decode_path() const override { return "fl"; }
            };
            struct FLBackend : public Backend {
                std::unique_ptr<Backend> del_;
                FailureThenLoopSource* src_ = nullptr;
                FLBackend() { std::string e; del_ = create_backend("synthetic", "{}", e); }
                const char* name() const override { return "fl"; }
                Caps caps() const override { Caps c = del_->caps(); c.file_source = true; return c; }
                std::pair<int, int> model_hw() const override { return del_->model_hw(); }
                std::string model_sha256() const override { return "fl"; }
                std::unique_ptr<FrameSource> create_source(const StreamSpec&, std::string&) override {
                    auto s = std::make_unique<FailureThenLoopSource>();
                    src_ = s.get();
                    return s;
                }
                std::unique_ptr<InferenceContext> create_context(int i, std::string& e) override {
                    return del_->create_context(i, e);
                }
            };
            auto flb = std::make_unique<FLBackend>();
            auto* flb_raw = flb.get();
            Writer w; Capture cap; cap.install(w);
            RuntimeConfig cfg;
            cfg.backend_name = "fl"; cfg.open_timeout_s = 2.0; cfg.reconnect_delay_s = 0.01;
            Runtime rt(std::move(flb), cfg, w);
            std::string err; CHECK(rt.start(err));
            rt.handle_line(Json{
                {"op", "add"}, {"req", "vbc1-add"},
                {"stream", {{"index", 0}, {"id", "f0"}, {"url", "file:///virtual/clip.mp4"}}},
            });
            CHECK(wait_until([&] { return !cap.reply_for("vbc1-add").is_null(); }, 2000));
            CHECK(cap.reply_for("vbc1-add").value("ok", false));
            CHECK(wait_until([&] {
                return flb_raw->src_ && flb_raw->src_->total_frames.load() >= 10 &&
                       flb_raw->src_->total_eofs.load() >= 2;
            }, 3000));
            rt.stop(); w.stop();
            int n_reconn = 0, n_err = 0, n_run = 0;
            for (const auto& j : cap.control("stream_state")) {
                const std::string st = j.value("state", std::string());
                if (st == "reconnecting") ++n_reconn;
                else if (st == "error") ++n_err;
                else if (st == "running") ++n_run;
            }
            CHECK(n_reconn == 2 && n_err == 1 && n_run == 2);
        }

        // 4b. M3 / R2-M2: Same-clock >5s live vs file stall comparison using
        //     independent shared_ptr<StallProbe> (zero post-stop raw-pointer UAF)
        //     and explicit monotonic elapsed-time assertions (>5.0s on both streams).
        {
            auto mono_s = []() {
                return std::chrono::duration<double>(
                           std::chrono::steady_clock::now().time_since_epoch()).count();
            };
            struct StallProbe {
                std::atomic<int> opens{0}, frames_sent{0};
                std::atomic<bool> resume_live{false};
                std::mutex tmu;
                double stall_start_s = 0.0;
                double stall_end_s = 0.0;
            };
            struct StallCmpSource : public FrameSource {
                bool is_file;
                std::shared_ptr<StallProbe> probe;
                int loop_frames = 0;
                uint64_t seq = 0;
                StallCmpSource(bool f, std::shared_ptr<StallProbe> p)
                    : is_file(f), probe(std::move(p)) {}
                static double now_mono() {
                    return std::chrono::duration<double>(
                               std::chrono::steady_clock::now().time_since_epoch()).count();
                }
                bool open(std::string&) override {
                    const int op = probe->opens.fetch_add(1) + 1;
                    loop_frames = 0;
                    if (is_file) {
                        std::lock_guard<std::mutex> lk(probe->tmu);
                        if (op == 2 && probe->stall_start_s == 0.0) probe->stall_start_s = now_mono();
                        else if (op == 3 && probe->stall_end_s == 0.0) probe->stall_end_s = now_mono();
                    }
                    return !is_shutdown();
                }
                int read(FrameBuf& out, int timeout_ms) override {
                    const int op = probe->opens.load();
                    if (!is_file) {
                        if (seq == 0 || probe->resume_live.load()) {
                            if (seq == 1) {
                                std::lock_guard<std::mutex> lk(probe->tmu);
                                if (probe->stall_end_s == 0.0) probe->stall_end_s = now_mono();
                            }
                            auto pix = std::make_shared<std::vector<uint8_t>>(64 * 48 * 3, 0x22);
                            out.seq = seq++; probe->frames_sent.fetch_add(1);
                            out.w = 64; out.h = 48; out.stride = 64 * 3;
                            out.fmt = PixFmt::RGB888; out.mem = Mem::Host;
                            out.host = pix->data(); out.full_host = out.host;
                            out.full_stride = out.stride; out.full_w = 64; out.full_h = 48;
                            out.t_mono_s = 1.0 + static_cast<double>(out.seq) * 0.01;
                            out.hold = pix;
                            if (seq > 1) std::this_thread::sleep_for(std::chrono::milliseconds(15));
                            return kReadFrame;
                        }
                        {
                            std::lock_guard<std::mutex> lk(probe->tmu);
                            if (probe->stall_start_s == 0.0) probe->stall_start_s = now_mono();
                        }
                        std::this_thread::sleep_for(std::chrono::milliseconds(std::min(timeout_ms, 50)));
                        return kReadTimeout;
                    }
                    // Controlled file stream:
                    //   open 1 (loop 1): 2 frames then kReadEof
                    //   open 2 (post-reopen): stall >5s -> triggers stall reopen!
                    //   open >= 3 (after stall recovery): deliver frames cleanly.
                    if (op == 1 && loop_frames >= 2) return kReadEof;
                    if (op == 2) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(std::min(timeout_ms, 50)));
                        return kReadTimeout;
                    }
                    ++loop_frames;
                    auto pix = std::make_shared<std::vector<uint8_t>>(64 * 48 * 3, 0x44);
                    out.seq = seq++; probe->frames_sent.fetch_add(1);
                    out.w = 64; out.h = 48; out.stride = 64 * 3;
                    out.fmt = PixFmt::RGB888; out.mem = Mem::Host;
                    out.host = pix->data(); out.full_host = out.host;
                    out.full_stride = out.stride; out.full_w = 64; out.full_h = 48;
                    out.t_mono_s = 1.0 + static_cast<double>(out.seq) * 0.01;
                    out.hold = pix;
                    if (op >= 3) std::this_thread::sleep_for(std::chrono::milliseconds(15));
                    return kReadFrame;
                }
                void close() override {}
                const char* decode_path() const override { return "stall_cmp"; }
            };
            struct StallCmpBackend : public Backend {
                std::unique_ptr<Backend> del_;
                std::shared_ptr<StallProbe> live_probe, file_probe;
                StallCmpBackend(std::shared_ptr<StallProbe> lp, std::shared_ptr<StallProbe> fp)
                    : live_probe(std::move(lp)), file_probe(std::move(fp)) {
                    std::string e; del_ = create_backend("synthetic", "{}", e);
                }
                const char* name() const override { return "stall_cmp"; }
                Caps caps() const override { Caps c = del_->caps(); c.file_source = true; return c; }
                std::pair<int, int> model_hw() const override { return del_->model_hw(); }
                std::string model_sha256() const override { return "stall_cmp"; }
                std::unique_ptr<FrameSource> create_source(const StreamSpec& sp, std::string&) override {
                    const bool is_f = sp.url.rfind("file://", 0) == 0;
                    return std::make_unique<StallCmpSource>(is_f, is_f ? file_probe : live_probe);
                }
                std::unique_ptr<InferenceContext> create_context(int i, std::string& e) override {
                    return del_->create_context(i, e);
                }
            };
            auto live_probe = std::make_shared<StallProbe>();
            auto file_probe = std::make_shared<StallProbe>();
            Writer w; Capture cap; cap.install(w);
            RuntimeConfig cfg;
            cfg.backend_name = "stall_cmp";
            cfg.open_timeout_s = 1.0;  // stall_timeout_s = max(1.0, 5.0) = 5.0s
            cfg.reconnect_delay_s = 0.02;
            Runtime rt(std::make_unique<StallCmpBackend>(live_probe, file_probe), cfg, w);
            std::string err; CHECK(rt.start(err));
            rt.handle_line(Json{
                {"op", "add"}, {"req", "live-add"},
                {"stream", {{"index", 0}, {"id", "live0"}, {"url", "rtsp://live/0"}}},
            });
            rt.handle_line(Json{
                {"op", "add"}, {"req", "file-add"},
                {"stream", {{"index", 1}, {"id", "file1"}, {"url", "file:///virtual/stall.mp4"}}},
            });
            CHECK(wait_until([&] {
                return !cap.reply_for("live-add").is_null() && !cap.reply_for("file-add").is_null();
            }, 2000));
            CHECK(cap.reply_for("live-add").value("ok", false));
            CHECK(cap.reply_for("file-add").value("ok", false));
            // Wait until file stream stalls >5s after loop-1 reopen, triggers open #3,
            // AND live stream has been silent for >5.05s on the real monotonic clock.
            CHECK(wait_until([&] {
                double ls = 0.0;
                { std::lock_guard<std::mutex> lk(live_probe->tmu); ls = live_probe->stall_start_s; }
                return file_probe->opens.load() >= 3 && file_probe->frames_sent.load() >= 3 &&
                       ls > 0.0 && (mono_s() - ls) >= 5.05;
            }, 8500));
            live_probe->resume_live = true;
            CHECK(wait_until([&] { return live_probe->frames_sent.load() >= 2; }, 2000));
            rt.stop(); w.stop();
            double live_silent_s = 0.0, file_stall_s = 0.0;
            {
                std::lock_guard<std::mutex> lk(live_probe->tmu);
                live_silent_s = live_probe->stall_end_s - live_probe->stall_start_s;
            }
            {
                std::lock_guard<std::mutex> lk(file_probe->tmu);
                file_stall_s = file_probe->stall_end_s - file_probe->stall_start_s;
            }
            int live_reconn = 0, live_err = 0, file_reconn = 0;
            for (const auto& j : cap.control("stream_state")) {
                const int idx = j.value("stream_index", -1);
                const std::string st = j.value("state", std::string());
                if (idx == 0 && st == "reconnecting") ++live_reconn;
                if (idx == 0 && st == "error") ++live_err;
                if (idx == 1 && st == "reconnecting") ++file_reconn;
            }
            CHECK(live_silent_s >= 5.0);
            CHECK(file_stall_s >= 5.0);
            CHECK(live_reconn == 0 && live_err == 0);
            CHECK(live_probe->opens.load() == 1);  // live stream NEVER reopened on >5s timeout
            CHECK(file_reconn >= 1 && file_probe->opens.load() >= 3);
        }

        // 4c. Backoff wakeup barrier (on_reopen_before_backoff_hook): op_remove
        //     triggered right before reopen_cv.wait_for(5s) wakes < 200ms.
        {
            Writer w; Capture cap; cap.install(w);
            RuntimeConfig cfg;
            cfg.backend_name = "synthetic";
            cfg.backend_json = R"({"name":"synthetic","infer_ms":0})";
            cfg.open_timeout_s = 2.0; cfg.reconnect_delay_s = 5.0;
            std::string err;
            auto b = create_backend("synthetic", cfg.backend_json, err);
            Runtime rt(std::move(b), cfg, w);
            CHECK(rt.start(err));
            std::mutex bmu; std::condition_variable bcv;
            bool before_wait = false, go = false;
            rt.on_reopen_before_backoff_hook = [&](uint32_t) {
                std::unique_lock<std::mutex> lk(bmu);
                before_wait = true; bcv.notify_all();
                bcv.wait(lk, [&] { return go; });
            };
            rt.handle_line(Json{
                {"op", "add"}, {"req", "bo-add"},
                {"stream", {{"index", 0}, {"id", "bo0"},
                            {"url", "synthetic://?w=64&h=48&fps=50&fail_at_seq=1"}}},
            });
            CHECK(wait_until([&] { return !cap.reply_for("bo-add").is_null(); }, 2000));
            {
                std::unique_lock<std::mutex> lk(bmu);
                CHECK(bcv.wait_for(lk, std::chrono::milliseconds(2000), [&] { return before_wait; }));
            }
            std::thread rm([&] {
                rt.handle_line(Json{{"op", "remove"}, {"req", "bo-rm"}, {"stream_index", 0}});
            });
            std::this_thread::sleep_for(std::chrono::milliseconds(40));
            const auto t0 = std::chrono::steady_clock::now();
            { std::lock_guard<std::mutex> lk(bmu); go = true; }
            bcv.notify_all();
            rm.join();
            const auto dt_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                   std::chrono::steady_clock::now() - t0).count();
            CHECK(dt_ms < 200);
            CHECK(wait_until([&] { return !cap.reply_for("bo-rm").is_null(); }, 1000));
            CHECK(cap.reply_for("bo-rm").value("ok", false));
            rt.stop(); w.stop();
        }

        // 5. m04 + M3: snapshot_ring=3 eviction fallback, seq=0 latest, AND
        //    actual decoded JPEG pixel identity verification (3 / 5 / 7 / 7).
        {
            Writer w; Capture cap; cap.install(w);
            RuntimeConfig cfg;
            cfg.backend_name = "synthetic";
            cfg.backend_json = R"({"name":"synthetic","infer_ms":0})";
            cfg.snapshot_ring = 3;
            std::string err;
            auto b = create_backend("synthetic", cfg.backend_json, err);
            Runtime rt(std::move(b), cfg, w);
            CHECK(rt.start(err));
            rt.handle_line(Json{
                {"op", "add"}, {"req", "snap-add"},
                {"stream", {{"index", 0}, {"id", "s0"}, {"url", "synthetic://?w=64&h=48&fps=5"}}},
            });
            CHECK(wait_until([&] { return !cap.reply_for("snap-add").is_null(); }, 2000));
            CHECK(cap.reply_for("snap-add").value("ok", false));
            auto st = rt.stream(0);
            CHECK(st != nullptr);
            st->quiescing = true;
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            {
                std::lock_guard<std::mutex> hlk(st->holder_mu);
                st->ring.clear();
                for (uint64_t sq = 0; sq <= 5; ++sq) {
                    SnapshotRingEntry e;
                    e.seq = sq; e.w = 16; e.h = 16;
                    e.pixels.assign(16 * 16 * 3, static_cast<uint8_t>(sq * 20));
                    st->ring.push_back(std::move(e));
                    while (static_cast<int>(st->ring.size()) > st->ring_cap) st->ring.pop_front();
                }
                CHECK(st->ring.size() == 3);
                CHECK(st->ring.front().seq == 3 && st->ring.back().seq == 5);
            }
            rt.handle_line(Json{{"op", "snapshot"}, {"req", "snap-hit3"}, {"stream_index", 0}, {"seq", 3}, {"crop", false}});
            rt.handle_line(Json{{"op", "snapshot"}, {"req", "snap-hit5"}, {"stream_index", 0}, {"seq", 5}, {"crop", false}});
#if defined(VB_HAVE_JPEG)
            CHECK(wait_until([&] { return cap.snapshots().size() >= 2; }, 2000));
            CHECK(cap.snapshots()[0].at("seq").get<uint64_t>() == 3);
            CHECK(cap.snapshots()[1].at("seq").get<uint64_t>() == 5);
#else
            CHECK(wait_until([&] {
                return !cap.reply_for("snap-hit3").is_null() && !cap.reply_for("snap-hit5").is_null();
            }, 2000));
#endif
            {
                std::lock_guard<std::mutex> hlk(st->holder_mu);
                for (uint64_t sq = 6; sq <= 7; ++sq) {
                    SnapshotRingEntry e;
                    e.seq = sq; e.w = 16; e.h = 16;
                    e.pixels.assign(16 * 16 * 3, static_cast<uint8_t>(sq * 20));
                    st->ring.push_back(std::move(e));
                    while (static_cast<int>(st->ring.size()) > st->ring_cap) st->ring.pop_front();
                }
                CHECK(st->ring.size() == 3);
                CHECK(st->ring.front().seq == 5 && st->ring.back().seq == 7);
            }
            rt.handle_line(Json{{"op", "snapshot"}, {"req", "snap-evict"}, {"stream_index", 0}, {"seq", 3}, {"crop", false}});
            rt.handle_line(Json{{"op", "snapshot"}, {"req", "snap-zero"}, {"stream_index", 0}, {"seq", 0}, {"crop", false}});
#if defined(VB_HAVE_JPEG)
            CHECK(wait_until([&] { return cap.snapshots().size() >= 4; }, 2000));
            CHECK(cap.snapshots()[2].at("seq").get<uint64_t>() == 7);
            CHECK(cap.snapshots()[3].at("seq").get<uint64_t>() == 7);
            auto jpegs = cap.snapshot_jpegs();
            CHECK(jpegs.size() >= 4);
            // M3: Decode actual JPEG bytes and verify pixel brightness matches
            // solid fills for seq 3 (60), 5 (100), 7 (140), 7 (140).
            const double expect_luma[4] = {60.0, 100.0, 140.0, 140.0};
            for (int k = 0; k < 4; ++k) {
                const double luma = decode_jpeg_mean_luma(jpegs[static_cast<size_t>(k)]);
                CHECK(std::fabs(luma - expect_luma[k]) <= 12.0);
            }
#else
            CHECK(wait_until([&] {
                return !cap.reply_for("snap-evict").is_null() && !cap.reply_for("snap-zero").is_null();
            }, 2000));
#endif
            st->quiescing = false;
            rt.stop();
            w.stop();
        }
        (void)make_rgb_frame;
        std::printf("W1-1c M07/M1/M2/M3/m04 runtime tests: OK\n");
    }

    (void)fixtures;
    std::printf("test_runtime: all OK (plugin end-to-end: %s)\n",
                cc_ok ? "ran" : "SKIPPED (no working cc)");
    return 0;
}
