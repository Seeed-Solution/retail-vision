// Runtime: stream lifecycle, control ops (§6.3), hello/stats/stream_state
// records, source threads (reconnect per §5.4), parity hook (spec M1.7/M1.8).
#include <mutex>
#include <thread>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/un.h>

#include "pool.h"
#include "snapshot.h"
#include "sources/file_url.h"
#include "vb/letterbox.h"
#if defined(VB_HAVE_JPEG)
#include <turbojpeg.h>
#endif

#if defined(VB_HAVE_CPU_BACKEND)
namespace vb { std::unique_ptr<Stage2Context> make_cpu_stage2(const Stage2Spec&, std::string&); }
#endif

namespace vb {

namespace {

// Bounded waits at the control boundary: how long the application of a
// control item may take before the reply reports failure, and how long a
// remove waits for the context pool to release the stream.
constexpr int kControlApplyTimeoutMs = 1000;
constexpr int kRemoveBusyTimeoutMs = 2000;

double now_s() {
    using namespace std::chrono;
    return duration_cast<duration<double>>(steady_clock::now().time_since_epoch()).count();
}

std::string json_get_str(const Json& j, const char* key, const std::string& dflt = "") {
    auto it = j.find(key);
    if (it == j.end() || it->is_null()) return dflt;
    if (!it->is_string()) return dflt;
    return it->get<std::string>();
}

// ---- Required-field accessors (B1) ----
// A control line is untrusted input (it may arrive over the MQTT control
// plane). Handlers validate their required fields with these instead of
// nlohmann's at(), whose out_of_range would escape to the fd server and
// terminate the process.

bool need_object(const Json& j, const char* key, const Json*& out, std::string& err) {
    auto it = j.find(key);
    if (it == j.end() || !it->is_object()) {
        err = std::string("missing or invalid field: ") + key;
        return false;
    }
    out = &*it;
    return true;
}

bool need_u32(const Json& j, const char* key, uint32_t& out, std::string& err) {
    auto it = j.find(key);
    if (it == j.end() || !it->is_number_integer()) {
        err = std::string("missing or invalid field: ") + key;
        return false;
    }
    int64_t v = it->get<int64_t>();
    if (v < 0 || v > static_cast<int64_t>(UINT32_MAX)) {
        err = std::string("out of range field: ") + key;
        return false;
    }
    out = static_cast<uint32_t>(v);
    return true;
}

bool need_u64(const Json& j, const char* key, uint64_t& out, std::string& err) {
    auto it = j.find(key);
    if (it == j.end() || !it->is_number_integer()) {
        err = std::string("missing or invalid field: ") + key;
        return false;
    }
    int64_t v = it->get<int64_t>();
    if (v < 0) {
        err = std::string("out of range field: ") + key;
        return false;
    }
    out = static_cast<uint64_t>(v);
    return true;
}

bool need_int(const Json& j, const char* key, int& out, std::string& err) {
    auto it = j.find(key);
    if (it == j.end() || !it->is_number_integer()) {
        err = std::string("missing or invalid field: ") + key;
        return false;
    }
    out = it->get<int>();
    return true;
}

bool need_number(const Json& j, const char* key, double& out, std::string& err) {
    auto it = j.find(key);
    if (it == j.end() || !it->is_number()) {
        err = std::string("missing or invalid field: ") + key;
        return false;
    }
    out = it->get<double>();
    return true;
}

bool need_string(const Json& j, const char* key, std::string& out, std::string& err) {
    auto it = j.find(key);
    if (it == j.end() || !it->is_string()) {
        err = std::string("missing or invalid field: ") + key;
        return false;
    }
    out = it->get<std::string>();
    return true;
}

bool need_bool(const Json& j, const char* key, bool& out, std::string& err) {
    auto it = j.find(key);
    if (it == j.end() || !it->is_boolean()) {
        err = std::string("missing or invalid field: ") + key;
        return false;
    }
    out = it->get<bool>();
    return true;
}

// Reads an optional field: absent/null keeps the default, a present field of
// the wrong type is an error rather than a silent fallback.
bool opt_u64(const Json& j, const char* key, uint64_t dflt, uint64_t& out,
             std::string& err) {
    auto it = j.find(key);
    if (it == j.end() || it->is_null()) {
        out = dflt;
        return true;
    }
    return need_u64(j, key, out, err);
}

bool opt_u32(const Json& j, const char* key, uint32_t dflt, uint32_t& out,
             std::string& err) {
    auto it = j.find(key);
    if (it == j.end() || it->is_null()) {
        out = dflt;
        return true;
    }
    return need_u32(j, key, out, err);
}

bool opt_int(const Json& j, const char* key, int dflt, int& out, std::string& err) {
    auto it = j.find(key);
    if (it == j.end() || it->is_null()) {
        out = dflt;
        return true;
    }
    return need_int(j, key, out, err);
}

bool opt_bool(const Json& j, const char* key, bool dflt, bool& out, std::string& err) {
    auto it = j.find(key);
    if (it == j.end() || it->is_null()) {
        out = dflt;
        return true;
    }
    return need_bool(j, key, out, err);
}

bool has_so_suffix(const std::string& name) {
    return name.size() > 3 && name.compare(name.size() - 3, 3, ".so") == 0;
}

// vb.config/1 keeps backend.align, backend.nms_threshold and
// native.jpeg_quality, but this runtime implements a subset: letterbox
// alignment depends on the backend (see align_supported), the pool runs NMS at
// 0.45 and snapshots are encoded at quality 85. Reject anything else at startup
// rather than run with a different setting than requested. Same messages as
// vision_base/config.py; absent keys are accepted.
std::string py_repr(const Json& v) {
    if (v.is_string()) return "'" + v.get<std::string>() + "'";
    return json_dump(v);
}

// cpu, rknn, trt and synthetic letterbox either way; hailo is fixed to center.
// Mirrors TOP_LEFT_BACKENDS in vision_base/config.py.
bool align_supported(const std::string& backend, const std::string& align) {
    return align == "center" ||
           (align == "top_left" &&
            (backend == "cpu" || backend == "rknn" || backend == "trt" ||
             backend == "synthetic"));
}

bool check_supported_values(const Json& j, std::string& err) {
    const Json& backend = j.at("backend");
    if (backend.is_object()) {
        const std::string name = json_get_str(backend, "name");
        auto al = backend.find("align");
        if (al != backend.end()) {
            if (!al->is_string()) {
                err = "backend.align: must be 'center' or 'top_left'";
                return false;
            }
            const std::string align = al->get<std::string>();
            if (align != "center" && align != "top_left") {
                err = "backend.align: must be 'center' or 'top_left'";
                return false;
            }
            if (!align_supported(name, align)) {
                err = "backend.align: " + py_repr(*al) +
                      " is not supported by backend " + py_repr(name);
                return false;
            }
        }
        auto nms = backend.find("nms_threshold");
        if (nms != backend.end()) {
            if (!nms->is_number()) {
                err = "backend.nms_threshold: must be a number";
                return false;
            }
            if (nms->get<double>() != 0.45) {
                err = "backend.nms_threshold: " + py_repr(*nms) +
                      " is not supported by this vb-runtime (only 0.45)";
                return false;
            }
        }
        auto dec = backend.find("decoder");
        if (dec != backend.end() && !dec->is_null()) {
            if (!dec->is_object()) {
                err = "backend.decoder: must be an object";
                return false;
            }
            static const char* const kKnownDecoderKeys[] = {
                "type", "num_classes", "reg_max", "strides",
                "keypoints", "top_k", "softmax", "grid_center_activation",
                "class_groups",
            };
            for (auto it = dec->begin(); it != dec->end(); ++it) {
                bool known = false;
                for (const char* k : kKnownDecoderKeys) {
                    if (it.key() == k) { known = true; break; }
                }
                if (!known) {
                    err = "backend.decoder." + it.key() + ": unknown decoder key";
                    return false;
                }
            }
        }
    }
    auto native = j.find("native");
    if (native != j.end() && native->is_object()) {
        auto q = native->find("jpeg_quality");
        if (q != native->end()) {
            if (!q->is_number_integer()) {
                err = "native.jpeg_quality: must be an integer";
                return false;
            }
            if (q->get<long long>() != 85) {
                err = "native.jpeg_quality: " + py_repr(*q) +
                      " is not supported by this vb-runtime (only 85)";
                return false;
            }
        }
    }
    return true;
}

bool strict_b64_size(const std::string& s, size_t max_bytes, std::string& err) {
    if (s.empty() || (s.size() & 3) != 0 || s.size() > 2u * 1024u * 1024u) {
        err = "jpeg_b64 must be padded base64 under 2 MiB"; return false;
    }
    size_t pad = (!s.empty() && s.back() == '=') + (s.size() > 1 && s[s.size()-2] == '=');
    for (size_t i=0; i<s.size(); ++i) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                  (c >= '0' && c <= '9') || c == '+' || c == '/' ||
                  (c == '=' && i >= s.size() - pad);
        if (!ok) { err = "jpeg_b64 contains invalid base64"; return false; }
    }
    size_t decoded = s.size() / 4 * 3 - pad;
    if (decoded == 0 || decoded > max_bytes) { err = "image too large"; return false; }
    if (pad && s.find('=', 0) < s.size() - pad) { err = "jpeg_b64 has invalid padding"; return false; }
    return true;
}

std::vector<uint8_t> decode_b64(const std::string& s) {
    auto digit = [](char c) -> uint32_t {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        return c == '+' ? 62 : c == '/' ? 63 : 0;
    };
    std::vector<uint8_t> out;
    out.reserve(s.size() / 4 * 3);
    for (size_t i = 0; i < s.size(); i += 4) {
        uint32_t n = digit(s[i]) << 18 | digit(s[i + 1]) << 12 |
                     digit(s[i + 2]) << 6 | digit(s[i + 3]);
        out.push_back(static_cast<uint8_t>(n >> 16));
        if (s[i + 2] != '=') out.push_back(static_cast<uint8_t>(n >> 8));
        if (s[i + 3] != '=') out.push_back(static_cast<uint8_t>(n));
    }
    return out;
}

}  // namespace

// ---- RuntimeConfig ----

RuntimeConfig RuntimeConfig::from_json(const Json& j, std::string& err,
                                       bool allow_dev) {
    RuntimeConfig c;
    try {
        if (!dev_config_from_json(j, allow_dev, c.dev, err)) return c;
        const Json& backend = j.at("backend");
        if (!check_supported_values(j, err)) return c;
        c.backend_name = backend.at("name").get<std::string>();
        c.backend_json = json_dump(backend);
        auto score = backend.find("score_threshold");
        if (score != backend.end() && !score->is_null()) {
            const double v = score->is_number() ? score->get<double>() : -1.0;
            if (!(v >= 0.0 && v <= 1.0)) {
                err = "backend.score_threshold: must be a number in [0, 1]";
                return c;
            }
            c.score_threshold = static_cast<float>(v);
        }
        auto stage2 = j.find("stage2");
        if (stage2 != j.end() && !stage2->is_null()) {
            if (!stage2->is_object()) { err = "stage2 must be an object"; return c; }
            c.stage2_json = stage2->dump();
        }
        auto read_int = [&](const char* key, int dflt) {
            auto it = j.find(key);
            if (it != j.end() && !it->is_null()) return it->get<int>();
            // also accept runtime.<key>
            auto rt = j.find("runtime");
            if (rt != j.end() && rt->is_object()) {
                auto it2 = rt->find(key);
                if (it2 != rt->end() && !it2->is_null()) return it2->get<int>();
            }
            return dflt;
        };
        c.contexts = std::max(1, read_int("contexts_per_worker", 1));
        auto read_dbl = [&](const char* key, double dflt) {
            auto it = j.find(key);
            if (it != j.end() && !it->is_number()) {
                if (it == j.end() || it->is_null()) return dflt;
            }
            if (it != j.end() && it->is_number()) return it->get<double>();
            auto rt = j.find("runtime");
            if (rt != j.end() && rt->is_object()) {
                auto it2 = rt->find(key);
                if (it2 != rt->end() && it2->is_number()) return it2->get<double>();
            }
            return dflt;
        };
        c.open_timeout_s = read_dbl("open_timeout_s", 5.0);
        c.reconnect_delay_s = std::max(0.0, read_dbl("reconnect_delay_s", 1.0));
        c.status_interval_s = std::max(0.2, read_dbl("status_interval_s", 1.0));
        // One key drives both NMS (inside the decoder) and the tracker.
        auto dec = backend.find("decoder");
        if (dec != backend.end() && dec->is_object() &&
            !parse_class_groups(*dec, dec->value("num_classes", 80), "backend.decoder",
                                c.tracker.class_groups, err))
            return c;
        auto tr = j.find("tracker");
        if (tr != j.end() && tr->is_object()) {
            // §6.6: tracker.enabled is the single key config.py validates
            // (§6.11 classify requires it false) and the runtime executes on;
            // the type rule matches config.py:285.
            auto en = tr->find("enabled");
            if (en != tr->end() && !en->is_null()) {
                if (!en->is_boolean()) {
                    err = "tracker.enabled: must be a boolean";
                    return c;
                }
                c.tracker_enabled = en->get<bool>();
            }
            auto rd = [&](const char* k, double d) {
                auto it = tr->find(k);
                return (it != tr->end() && it->is_number()) ? it->get<double>() : d;
            };
            auto ri = [&](const char* k, int d) {
                auto it = tr->find(k);
                return (it != tr->end() && it->is_number()) ? it->get<int>() : d;
            };
            c.tracker.iou_threshold = static_cast<float>(rd("iou_threshold", 0.2));
            c.tracker.dist_threshold = static_cast<float>(rd("dist_threshold", 0.15));
            c.tracker.max_misses = ri("max_misses", 15);
            c.tracker.max_lost_s = static_cast<float>(rd("max_lost_s", 0.0));
            c.tracker.min_hits = ri("min_hits", 1);
            auto ca = tr->find("class_aware");
            if (ca != tr->end() && !ca->is_null()) {
                if (!ca->is_boolean()) {
                    err = "tracker.class_aware: must be a boolean";
                    return c;
                }
                c.tracker.class_aware = ca->get<bool>();
            }
            std::string anchor = json_get_str(*tr, "anchor", "center");
            c.tracker.anchor = (anchor == "bottom_center") ? TrackerConfig::BottomCenter
                                                           : TrackerConfig::Center;
        }
        auto an = j.find("analyzers");
        if (an != j.end() && an->is_object()) {
            auto pl = an->find("plugins");
            if (pl != an->end() && pl->is_array())
                for (const auto& p : *pl) c.plugin_paths.push_back(p.get<std::string>());
        }
        auto ring = j.find("snapshot_ring");
        if (ring != j.end()) {
            if (ring->is_number())
                c.snapshot_ring = std::max(0, ring->get<int>());
            else if (ring->is_object()) {
                auto fr = ring->find("frames");
                if (fr != ring->end() && fr->is_number())
                    c.snapshot_ring = std::max(0, fr->get<int>());
                else if (fr != ring->end() && fr->is_string())
                    c.snapshot_ring = std::max(0, std::stoi(fr->get<std::string>()));
            } else if (ring->is_string()) {
                c.snapshot_ring = std::max(0, std::stoi(ring->get<std::string>()));
            }
        }
        return c;
    } catch (const std::exception& e) {
        err = std::string("runtime config: ") + e.what();
        return c;
    }
}

RuntimeConfig RuntimeConfig::load(const std::string& path, std::string& err,
                                  bool allow_dev) {
    std::ifstream f(path);
    if (!f) {
        err = "cannot open config: " + path;
        return RuntimeConfig();
    }
    std::stringstream ss;
    ss << f.rdbuf();
    try {
        return from_json(json_parse(ss.str()), err, allow_dev);
    } catch (const std::exception& e) {
        err = "bad config json: " + std::string(e.what());
        return RuntimeConfig();
    }
}

// ---- Runtime ----

Runtime::Runtime(std::unique_ptr<Backend> backend, RuntimeConfig cfg, Writer& writer)
    : backend_(std::move(backend)), cfg_(std::move(cfg)), writer_(writer) {
    caps_ = backend_->caps();
    max_batch_ = std::max(1, caps_.max_batch);
    cfg_.contexts = std::min(cfg_.contexts, std::max(1, caps_.max_contexts));
    // §6.12: VBT1 is sent only when dev.raw_tensors=true (already gated by
    // --dev at config load) and the backend decoder is "raw".
    if (cfg_.dev.raw_tensors) {
        std::string decoder_type;
        try {
            Json bj = json_parse(cfg_.backend_json);
            auto d = bj.find("decoder");
            if (d != bj.end() && d->is_object())
                decoder_type = d->value("type", std::string());
        } catch (...) {
        }
        dev_active_ = decoder_type == "raw";
    }
}

Runtime::~Runtime() { stop(); }

bool Runtime::load_configured_plugins(std::string& err) {
    for (const auto& path : cfg_.plugin_paths) {
        const vb_analyzer_api* api = nullptr;
        std::shared_ptr<void> handle = load_plugin_api(path, &api, err);
        if (!handle) return false;
        // §6.2: the plugin's own api.name is the id control lines select it
        // by. Two paths registering the same id would make that ambiguous.
        for (const auto& e : plugins_) {
            if (e.id == api->name) {
                err = "duplicate analyzer plugin id '" + std::string(api->name) +
                      "' (" + e.path + ", " + path + ")";
                return false;
            }
        }
        AnalyzerPlugin e;
        e.id = api->name;
        e.path = path;
        e.handle = std::move(handle);
        e.api = api;
        plugins_.push_back(std::move(e));
    }
    return true;
}

std::unique_ptr<Analyzer> Runtime::make_stream_analyzer(const std::string& name,
                                                       std::string& err) const {
    // C2: a request-supplied name that carries a path is rejected outright and
    // never reaches dlopen. Only ids declared in analyzers.plugins (protected
    // config, loaded at start) can select a plugin.
    if (name.find('/') != std::string::npos || has_so_suffix(name)) {
        err = "analyzer name must not be a path: " + name;
        return nullptr;
    }
    static const char kPluginPrefix[] = "plugin:";
    if (name.compare(0, sizeof(kPluginPrefix) - 1, kPluginPrefix) == 0) {
        std::string id = name.substr(sizeof(kPluginPrefix) - 1);
        for (const auto& p : plugins_) {
            if (p.id == id) return make_plugin_analyzer(p.handle, p.api);
        }
        err = "unknown plugin: " + id + " (not registered in analyzers.plugins)";
        return nullptr;
    }
    return create_analyzer(name, err);
}

bool Runtime::start(std::string& err) {
    if (!backend_) {
        err = "no backend";
        return false;
    }
    // §6.2: analyzers.plugins is the plugin whitelist; loading it here means a
    // plugin that fails to load (or an incomplete API table) aborts startup
    // instead of being skipped silently, and no add() can name an unknown path.
    if (!load_configured_plugins(err)) return false;
    if (!cfg_.stage2_json.empty()) {
        auto image = std::make_unique<StreamState>();
        if (!configure_stage2(*image, json_parse(cfg_.stage2_json), err, false)) return false;
        image_stage2_ = std::move(image);
        image_ready_ = true;
    }
    for (int i = 0; i < cfg_.contexts; ++i) {
        auto ctx = backend_->create_context(i, err);
        if (!ctx) return false;
        contexts_.push_back(std::move(ctx));
    }
    pool_ = std::make_unique<ContextPool>(this);
    pool_->start();
    {
        std::lock_guard<std::mutex> lk(add_mu_);
        add_stopping_ = false;
    }
    add_thread_ = std::thread([this] { add_worker(); });
    {
        std::lock_guard<std::mutex> lk(image_mu_);
        image_stopping_ = false;
    }
    image_thread_ = std::thread([this] { image_thread(); });
    stats_thread_ = std::thread([this] { stats_thread(); });
    return true;
}

void Runtime::stop() {
    if (stopping_.exchange(true)) return;
    stop_requested_ = true;
    // B8: release the writer's queue waits before joining the context pool.
    // With the output peer gone, producers park in Writer::push_event once the
    // event queue is over the backpressure limit, and the pool join would wait
    // for them forever.
    writer_.request_stop();
    std::vector<std::shared_ptr<AddRequest>> cancelled_adds;
    std::vector<std::shared_ptr<FrameSource>> active_add_sources;
    {
        std::lock_guard<std::mutex> lk(add_mu_);
        add_stopping_ = true;
        for (auto& r : add_queue_) { r->cancelled = true; cancelled_adds.push_back(r); }
        add_queue_.clear();
        for (auto& kv : opening_) {
            kv.second->cancelled = true;
            if (kv.second->active_source)
                active_add_sources.push_back(kv.second->active_source);
        }
    }
    for (const auto& src : active_add_sources) src->shutdown();
    for (const auto& r : cancelled_adds) reply(r->req, false, Json(), "add cancelled by stop");
    add_cv_.notify_all();
    if (add_thread_.joinable()) add_thread_.join();
    image_ready_ = false;
    {
        std::lock_guard<std::mutex> lk(image_mu_);
        image_stopping_ = true;
        image_queue_.clear();
    }
    image_cv_.notify_all();
    if (image_thread_.joinable()) image_thread_.join();
    image_stage2_.reset();
    if (pool_) pool_->stop();
    // Atomically take ownership of remaining streams and source threads under
    // one streams_mu_ lock (W1-1c §4.1), then shut down & join outside lock.
    std::map<uint32_t, std::shared_ptr<StreamState>> owned_streams;
    std::vector<std::pair<uint32_t, std::thread>> owned_threads;
    {
        std::lock_guard<std::mutex> lk(streams_mu_);
        owned_streams = std::move(streams_);
        streams_.clear();
        owned_threads = std::move(source_threads_);
        source_threads_.clear();
    }
    for (auto& kv : owned_streams) {
        auto& st = kv.second;
        st->quiescing = true;
        st->holder_cv.notify_all();
        {
            std::lock_guard<std::mutex> rlk(st->reopen_mu);
            st->remove_committed = true;
        }
        st->reopen_cv.notify_all();
        if (st->source) st->source->shutdown();
    }
    for (auto& t : owned_threads) {
        if (t.second.joinable()) {
            t.second.join();
            if (on_source_joined_hook) on_source_joined_hook(t.first);
        }
    }
    for (auto& kv : owned_streams) kv.second->source.reset();
    if (stats_thread_.joinable()) stats_thread_.join();
    // Wait until every registered op_remove finishes emitting/replying and
    // releases its index reservation before stop() returns (W1-1c §4.1 M3).
    std::unique_lock<std::mutex> lk(streams_mu_);
    if ((active_removes_ > 0 || !removing_indices_.empty()) && on_stop_waiting_removes_hook) {
        auto hook = on_stop_waiting_removes_hook;
        lk.unlock();
        hook();
        lk.lock();
    }
    streams_cv_.wait(lk, [this] {
        return active_removes_ == 0 && removing_indices_.empty();
    });
}

void Runtime::push_reply_record(const Json& j) {
    if (on_reply_record) on_reply_record(j);
    std::vector<uint8_t> rec;
    wire_encode_json_record("VBC1", json_dump(j), rec);
    writer_.push_event(std::move(rec));
}

void Runtime::reply(const std::string& req, bool ok, const Json& applied,
                    const std::string& error) {
    Json j;
    j["op"] = "reply";
    j["req"] = req;
    j["ok"] = ok;
    if (ok) j["applied"] = applied;
    else j["error"] = error;
    push_reply_record(j);
}

void Runtime::emit_stream_state(std::shared_ptr<StreamState> s, const std::string& state,
                                const std::string& error) {
    std::string prev = s->metrics.state();
    s->metrics.record_state(state, error);
    Json j;
    j["op"] = "stream_state";
    j["stream_index"] = s->index;
    j["state"] = state;
    if (!error.empty()) j["error"] = error;
    push_reply_record(j);
    (void)prev;
}

void Runtime::emit_hello() {
    auto hw = backend_->model_hw();
    Json j;
    j["op"] = "hello";
    j["runtime_version"] = runtime_version();
    j["abi"] = 1;
    j["backend"] = backend_->name();
    Json caps;
    caps["max_contexts"] = caps_.max_contexts;
    caps["max_batch"] = caps_.max_batch;
    caps["keypoints"] = caps_.keypoints;
    caps["exclusive_device"] = caps_.exclusive_device;
    caps["file_source"] = caps_.file_source;
    j["caps"] = caps;
    j["model_hw"] = Json::array({hw.first, hw.second});
    j["model_sha256"] = backend_->model_sha256();
    j["attr_names"] = Json::array();
    j["stage2_ready"] = image_ready_.load();
    j["pid"] = static_cast<int>(::getpid());
    push_reply_record(j);
}

void Runtime::emit_stats() {
    struct rusage ru;
    Json j;
    j["op"] = "stats";
    const auto mono_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    const auto wall_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    // Snapshot timestamps: monotonic_ms supports interval deltas within one
    // native process; wall_ms is Unix epoch time for cross-process evidence.
    j["stats_monotonic_ms"] = mono_ms;
    j["stats_wall_ms"] = wall_ms;
    j["stats_pid"] = static_cast<int>(::getpid());
    j["effective_contexts"] = contexts_.size();
    if (::getrusage(RUSAGE_SELF, &ru) == 0) {
        long rss_kb;
#if defined(__APPLE__)
        rss_kb = ru.ru_maxrss / 1024;  // macOS reports bytes
#else
        rss_kb = ru.ru_maxrss;         // Linux reports KiB
#endif
        j["rss_kb"] = rss_kb;
        j["cpu_s"] = static_cast<double>(ru.ru_utime.tv_sec) + ru.ru_utime.tv_usec / 1e6 +
                     static_cast<double>(ru.ru_stime.tv_sec) + ru.ru_stime.tv_usec / 1e6;
    } else {
        j["rss_kb"] = 0;
        j["cpu_s"] = 0.0;
    }
    Json streams = Json::array();
    std::lock_guard<std::mutex> lk(streams_mu_);
    for (auto& kv : streams_) streams.push_back(kv.second->metrics.to_json(kv.first));
    j["streams"] = streams;
    if (dev_active_) {  // §6.12: status records flag dev mode
        j["dev_mode"] = true;
        j["dev_tensor_oversize"] = dev_tensor_oversize_.load();
    }
    push_reply_record(j);
}

void Runtime::stats_thread() {
    double next = now_s() + cfg_.status_interval_s;
    for (;;) {
        if (stopping_) return;
        double now = now_s();
        if (now >= next) {
            emit_stats();
            next = now + cfg_.status_interval_s;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
}

bool Runtime::handle_line(const Json& line) {
    std::string op = json_get_str(line, "op");
    std::string req = json_get_str(line, "req");
    bool stop = false;
    try {
        if (op == "add") op_add(line);
        else if (op == "remove") op_remove(line);
        else if (op == "set_threshold") op_set_threshold(line);
        else if (op == "configure_analyzer") op_configure_analyzer(line);
        else if (op == "snapshot") op_snapshot(line);
        else if (op == "infer_image") op_infer_image(line);
        else if (op == "stop") op_stop(line);
        else reply(req, false, Json(), "unknown op: " + (op.empty() ? "?" : op));
        stop = (op == "stop");
    } catch (const std::exception& e) {
        // B1: a malformed control line fails its request. The handlers check
        // their required fields, this is the backstop for anything they miss;
        // letting the exception escape would terminate the whole runtime (the
        // control plane is reachable from MQTT).
        reply(req, false, Json(),
              std::string("bad ") + (op.empty() ? "command" : op) + ": " + e.what());
    }
    return stop;
}

void Runtime::op_infer_image(const Json& line) {
    std::string req = json_get_str(line, "req");
#if !defined(VB_HAVE_JPEG)
    reply(req, false, Json(), "jpeg unsupported"); return;
#endif
    if (!image_ready_) { reply(req, false, Json(), "stage2 not configured"); return; }
    auto it = line.find("jpeg_b64");
    if (it == line.end() || !it->is_string()) { reply(req, false, Json(), "missing or invalid field: jpeg_b64"); return; }
    std::string err;
    if (!strict_b64_size(it->get<std::string>(), 1024u * 1024u, err)) { reply(req, false, Json(), err); return; }
    std::string queue_error;
    {
        std::lock_guard<std::mutex> lk(image_mu_);
        if (image_stopping_) queue_error = "runtime stopping";
        else if (image_queue_.size() >= kImageQueueLimit) queue_error = "infer_image queue full";
        else image_queue_.push_back(line);
    }
    // Writer may block; never hold the image queue mutex while replying.
    if (!queue_error.empty()) { reply(req, false, Json(), queue_error); return; }
    image_cv_.notify_one();
}

void Runtime::image_thread() {
    for (;;) {
        Json line;
        {
            std::unique_lock<std::mutex> lk(image_mu_);
            image_cv_.wait(lk, [this] { return image_stopping_ || !image_queue_.empty(); });
            if (image_queue_.empty() && image_stopping_) return;
            line = std::move(image_queue_.front());
            image_queue_.pop_front();
        }
        const std::string req = json_get_str(line, "req");
#if defined(VB_HAVE_JPEG)
        try {
            auto jpeg = decode_b64(line.at("jpeg_b64").get<std::string>());
            struct JpegHandle { tjhandle p = tjInitDecompress(); ~JpegHandle() { if (p) tjDestroy(p); } } decoder;
            int w = 0, h = 0, subsample = 0, color = 0;
            if (!decoder.p || tjDecompressHeader3(decoder.p, jpeg.data(), jpeg.size(), &w, &h, &subsample, &color) != 0 ||
                w <= 0 || h <= 0 || w > 8192 || h > 8192 || static_cast<uint64_t>(w) * h > 16777216) {
                reply(req, false, Json(), "bad jpeg"); continue;
            }
            std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
            if (tjDecompress2(decoder.p, jpeg.data(), jpeg.size(), rgb.data(), w, w * 3, h,
                              TJPF_RGB, TJFLAG_STOPONWARNING) != 0) {
                reply(req, false, Json(), "bad jpeg"); continue;
            }
            TensorView out;
            std::string err;
            double began = now_s();
            auto& image = *image_stage2_;
            if (image.stage2->infer_rgb(rgb.data(), w, h, w * 3, &out, err) != 0) {
                reply(req, false, Json(), err); continue;
            }
            float mean = -1, minc = -1;
            std::string text = (image.stage2_decoder == Stage2Decoder::SlotArgmax)
                ? slot_argmax(out, image.stage2_layout, image.stage2_charset,
                              image.stage2_pad_char, image.stage2_prob_output, &mean, &minc)
                : ctc_greedy(out, image.stage2_layout, image.stage2_charset, &mean, &minc);
            if (mean < 0 || minc < 0) { reply(req, false, Json(), "invalid stage2 output"); continue; }
            Json applied{{"text", text}, {"mean_conf", mean}, {"min_char_conf", minc},
                         {"w", w}, {"h", h}, {"infer_ms", (now_s() - began) * 1000}};
            reply(req, true, applied, "");
        } catch (const std::exception& e) { reply(req, false, Json(), std::string("infer_image: ") + e.what()); }
#else
        reply(req, false, Json(), "jpeg unsupported");
#endif
    }
}

void Runtime::op_add(const Json& line) {
    std::string req = json_get_str(line, "req");
    std::string err;
    const Json* sj = nullptr;
    if (!need_object(line, "stream", sj, err)) {
        reply(req, false, Json(), err);
        return;
    }
    StreamSpec spec;
    std::string url;
    if (!need_u32(*sj, "index", spec.index, err) ||
        !need_string(*sj, "url", url, err)) {
        reply(req, false, Json(), err);
        return;
    }
    spec.url = url;
    spec.id = json_get_str(*sj, "id");
    spec.name = json_get_str(*sj, "name");
    spec.transport = json_get_str(*sj, "transport", "tcp");
    spec.score_threshold = cfg_.score_threshold;
    auto sth = sj->find("score_threshold");
    if (sth != sj->end() && !sth->is_null()) {
        if (!sth->is_number()) {
            reply(req, false, Json(), "invalid field: score_threshold");
            return;
        }
        spec.score_threshold = sth->get<float>();
    }
    auto opts = sj->find("options");
    if (opts != sj->end()) {
        if (!opts->is_object()) {
            reply(req, false, Json(), "stream options must be an object");
            return;
        }
        try {
            if (auto it = opts->find("max_fps"); it != opts->end()) {
                if (!it->is_number() || !std::isfinite(it->get<double>()) || it->get<double>() < 0.0) {
                    reply(req, false, Json(), "stream options.max_fps must be a finite number >= 0");
                    return;
                }
                spec.max_fps = static_cast<float>(it->get<double>());
            }
            if (auto it = opts->find("roi_crop"); it != opts->end() && !it->is_null()) {
                if (!it->is_array() || it->size() != 4) {
                    reply(req, false, Json(), "stream options.roi_crop must be null or 4 numbers");
                    return;
                }
                for (size_t i = 0; i < 4; ++i) {
                    if (!it->at(i).is_number() || !std::isfinite(it->at(i).get<double>())) {
                        reply(req, false, Json(), "stream options.roi_crop must contain finite numbers");
                        return;
                    }
                    spec.roi_crop[i] = static_cast<float>(it->at(i).get<double>());
                }
                if (!(spec.roi_crop[0] >= 0 && spec.roi_crop[0] < spec.roi_crop[2] && spec.roi_crop[2] <= 1 &&
                      spec.roi_crop[1] >= 0 && spec.roi_crop[1] < spec.roi_crop[3] && spec.roi_crop[3] <= 1 &&
                      spec.roi_crop[2] - spec.roi_crop[0] >= .05f && spec.roi_crop[3] - spec.roi_crop[1] >= .05f)) {
                    reply(req, false, Json(), "stream options.roi_crop bounds/span invalid");
                    return;
                }
                spec.has_roi_crop = true;
            }
            spec.options_json = json_dump(*opts);
        } catch (const std::exception& e) {
            reply(req, false, Json(), std::string("invalid stream options: ") + e.what());
            return;
        }
    }

    static const Json kNoAnalyzers = Json::array();
    const Json& analyzers = line.contains("analyzers") ? line.at("analyzers") : kNoAnalyzers;
    if (!analyzers.is_array()) {
        reply(req, false, Json(), "invalid field: analyzers");
        return;
    }
    auto request = std::make_shared<AddRequest>();
    request->req = req;
    request->spec = spec;
    request->analyzers = analyzers;
    {
        std::lock_guard<std::mutex> lk(add_mu_);
        std::lock_guard<std::mutex> slk(streams_mu_);
        if (stopping_) { reply(req, false, Json(), "runtime stopping"); return; }
        if (streams_.count(spec.index) || opening_.count(spec.index) ||
            removing_indices_.count(spec.index)) {
            reply(req, false, Json(), "stream index already in use: " + std::to_string(spec.index));
            return;
        }
        if (add_queue_.size() + add_inflight_ >= 16) {
            reply(req, false, Json(), "add queue full");
            return;
        }
        opening_[spec.index] = request;
        add_queue_.push_back(request);
    }
    add_cv_.notify_one();
}

void Runtime::add_worker() {
    for (;;) {
        std::shared_ptr<AddRequest> request;
        {
            std::unique_lock<std::mutex> lk(add_mu_);
            add_cv_.wait(lk, [this] { return add_stopping_ || !add_queue_.empty(); });
            if (add_queue_.empty() && add_stopping_) return;
            request = std::move(add_queue_.front());
            add_queue_.pop_front();
            ++add_inflight_;
        }
        std::string err;
        std::shared_ptr<StreamState> s;
        if (!request->cancelled && !stopping_)
            s = add_stream_locked(request->spec, request->analyzers, request, err);
        if (!s && err.empty()) err = request->cancelled ? "add cancelled" : "runtime stopping";
        {
            std::lock_guard<std::mutex> lk(add_mu_);
            std::lock_guard<std::mutex> slk(streams_mu_);
            auto ri = opening_.find(request->spec.index);
            if (ri != opening_.end() && ri->second == request)
                opening_.erase(ri);
            --add_inflight_;
        }
        if (s) {
            Json applied; applied["stream_index"] = request->spec.index;
            reply(request->req, true, applied, "");
        } else {
            reply(request->req, false, Json(), err);
        }
    }
}

bool Runtime::configure_stage2(StreamState& target, const Json& x, std::string& err, bool stream) {
    StreamState s;
    err.clear();
    try {
        if (!x.is_object())
            throw std::invalid_argument("stage2 config must be an object");
        static constexpr const char* kStage2Keys[] = {
            "model_path", "input_hw", "charset", "color", "ctc_layout", "decoder",
            "pad_char", "prob_output", "backend", "fallback_cpu", "scale", "mean",
            "expand", "min_gap_s", "min_score", "max_per_track",
            "max_crops_per_frame", "classes", "roi",
        };
        for (auto it = x.begin(); it != x.end(); ++it) {
            bool known = false;
            for (const char* key : kStage2Keys) {
                if (it.key() == key) { known = true; break; }
            }
            if (!known)
                throw std::invalid_argument("unknown stage2 key: " + it.key());
        }
        if (!x.contains("model_path") || !x.at("model_path").is_string() ||
            !x.contains("input_hw") || !x.at("input_hw").is_array() || x.at("input_hw").size() != 2 ||
            !x.contains("charset") || !x.at("charset").is_array() || x.at("charset").size() < 2)
            throw std::invalid_argument("stage2 requires model_path, input_hw and charset");
        auto integer = [](const Json& v, int64_t lo, int64_t hi) -> int {
            if (!v.is_number_integer()) throw std::invalid_argument("stage2 integer required");
            if (v.is_number_unsigned()) {
                uint64_t n = v.get<uint64_t>();
                if (n > static_cast<uint64_t>(hi)) throw std::invalid_argument("stage2 integer out of range");
                if (n < static_cast<uint64_t>(lo)) throw std::invalid_argument("stage2 integer out of range");
                return static_cast<int>(n);
            }
            int64_t n = v.get<int64_t>();
            if (n < lo || n > hi) throw std::invalid_argument("stage2 integer out of range");
            return static_cast<int>(n);
        };
        auto number = [](const Json& v, double lo, double hi) -> double {
            if (!v.is_number()) throw std::invalid_argument("stage2 number required");
            double n = v.get<double>();
            if (!std::isfinite(n) || n < lo || n > hi) throw std::invalid_argument("stage2 number out of range");
            return n;
        };
        auto optional_number = [&](const char* k, double d, double lo, double hi) {
            return x.contains(k) ? number(x.at(k), lo, hi) : d;
        };
        auto optional_integer = [&](const char* k, int d, int lo, int hi) {
            return x.contains(k) ? integer(x.at(k), lo, hi) : d;
        };
        Stage2Spec ss;
        ss.model_path = x.at("model_path").get<std::string>();
        ss.in_h = integer(x.at("input_hw")[0], 1, 4096);
        ss.in_w = integer(x.at("input_hw")[1], 1, 4096);
        for (const auto& c : x.at("charset")) {
            if (!c.is_string()) throw std::invalid_argument("stage2 charset must contain strings");
            s.stage2_charset.push_back(c.get<std::string>());
        }
        std::string decoder = "ctc";
        if (x.contains("decoder")) {
            if (!x.at("decoder").is_string()) throw std::invalid_argument("stage2 decoder must be a string");
            decoder = x.at("decoder").get<std::string>();
        }
        if (decoder != "ctc" && decoder != "slot_argmax")
            throw std::invalid_argument("stage2 decoder must be ctc or slot_argmax");
        s.stage2_decoder = (decoder == "slot_argmax") ? Stage2Decoder::SlotArgmax : Stage2Decoder::Ctc;
        if (s.stage2_decoder == Stage2Decoder::Ctc) {
            if (!s.stage2_charset.front().empty()) throw std::invalid_argument("stage2 charset[0] must be blank");
        }
        if (x.contains("pad_char")) {
            if (!x.at("pad_char").is_string()) throw std::invalid_argument("stage2 pad_char must be a string");
            s.stage2_pad_char = x.at("pad_char").get<std::string>();
            if (s.stage2_decoder == Stage2Decoder::SlotArgmax && !s.stage2_pad_char.empty() &&
                std::find(s.stage2_charset.begin(), s.stage2_charset.end(), s.stage2_pad_char) == s.stage2_charset.end()) {
                throw std::invalid_argument("stage2 pad_char must exist in charset");
            }
        } else if (s.stage2_decoder == Stage2Decoder::SlotArgmax) {
            s.stage2_pad_char = "_";
        }
        if (x.contains("prob_output")) {
            if (!x.at("prob_output").is_boolean()) throw std::invalid_argument("stage2 prob_output must be a boolean");
            s.stage2_prob_output = x.at("prob_output").get<bool>();
        }
        std::string color = x.value("color", std::string("rgb"));
        if (color != "rgb" && color != "bgr") throw std::invalid_argument("stage2 color must be rgb or bgr");
        ss.bgr = color == "bgr";
        ss.scale = static_cast<float>(optional_number("scale", 1.0 / 255, 0, std::numeric_limits<float>::max()));
        if (ss.scale <= 0) throw std::invalid_argument("stage2 scale must be positive");
        if (x.contains("mean")) {
            const auto& mean = x.at("mean");
            if (!mean.is_array() || mean.size() != 3) throw std::invalid_argument("stage2 mean must have 3 numbers");
            for (int i = 0; i < 3; ++i) ss.mean[i] = static_cast<float>(number(mean[i], -std::numeric_limits<float>::max(), std::numeric_limits<float>::max()));
        }
        s.stage2_filter.expand = static_cast<float>(optional_number("expand", .08, 0, .5));
        s.stage2_filter.min_gap_s = optional_number("min_gap_s", 0, 0, std::numeric_limits<double>::max());
        s.stage2_filter.min_score = static_cast<float>(optional_number("min_score", 0, 0, 1));
        s.stage2_filter.max_per_track = optional_integer("max_per_track", 7, 1, 64);
        s.stage2_filter.max_crops_per_frame = optional_integer("max_crops_per_frame", 4, 1, 16);
        if (x.contains("classes")) {
            if (!x.at("classes").is_array()) throw std::invalid_argument("stage2 classes must be an array");
            for (const auto& c : x.at("classes")) s.stage2_filter.classes.push_back(integer(c, 0, INT32_MAX));
        }
        if (x.contains("roi") && !x.at("roi").is_null()) {
            const auto& roi = x.at("roi");
            if (!roi.is_array() || roi.size() < 3 || roi.size() > 16) throw std::invalid_argument("stage2 roi must contain 3..16 points");
            for (const auto& p : roi) {
                if (!p.is_array() || p.size() != 2) throw std::invalid_argument("stage2 roi point must contain x,y");
                s.stage2_filter.roi_polygon.push_back(static_cast<float>(number(p[0], 0, 1)));
                s.stage2_filter.roi_polygon.push_back(static_cast<float>(number(p[1], 0, 1)));
            }
        }
        std::string layout = x.value("ctc_layout", std::string("ct"));
        if (layout != "ct" && layout != "tc") throw std::invalid_argument("stage2 ctc_layout must be ct or tc");
        s.stage2_layout = layout == "ct" ? CtcLayout::CT : CtcLayout::TC;
        s.stage2_spec = ss;
        std::string requested = x.value("backend", std::string());
        if (requested != "" && requested != "cpu") throw std::invalid_argument("stage2 backend must be empty or cpu");
        bool fallback = x.value("fallback_cpu", false);
        std::string reason;
        bool fallback_used = false;
        if (requested != "cpu") s.stage2 = backend_->create_stage2(ss, err);
        if (!s.stage2 && (requested == "cpu" || fallback)) {
            if (requested != "cpu") reason = err;
#if defined(VB_HAVE_CPU_BACKEND)
            s.stage2 = make_cpu_stage2(ss, err);
#else
            err = "stage2 cpu backend is not built";
#endif
            s.stage2_backend = "cpu";
            fallback_used = requested != "cpu";
            if (fallback_used && reason.empty()) reason = "requested backend unavailable; using cpu fallback";
        } else s.stage2_backend = backend_->name();
        if (!s.stage2) { if (err.empty()) err = "stage2 unsupported"; return false; }
        (void)stream;
        std::vector<uint8_t> zero(static_cast<size_t>(ss.in_w) * ss.in_h * 3);
        TensorView output;
        if (s.stage2->infer_rgb(zero.data(), ss.in_w, ss.in_h, ss.in_w * 3, &output, err) != 0) return false;
        if (output.dims.size() != 2) throw std::invalid_argument("stage2 output must be 2D after batch");
        int64_t classes = output.dims[s.stage2_layout == CtcLayout::CT ? 0 : 1];
        if (classes != static_cast<int64_t>(s.stage2_charset.size())) {
            err = "charset size " + std::to_string(s.stage2_charset.size()) + " != model classes " + std::to_string(classes);
            return false;
        }
        target.stage2 = std::move(s.stage2);
        target.stage2_spec = s.stage2_spec;
        target.stage2_charset = std::move(s.stage2_charset);
        target.stage2_layout = s.stage2_layout;
        target.stage2_decoder = s.stage2_decoder;
        target.stage2_pad_char = std::move(s.stage2_pad_char);
        target.stage2_prob_output = s.stage2_prob_output;
        target.stage2_filter = std::move(s.stage2_filter);
        target.stage2_backend = s.stage2_backend;
        target.stage2_fallback_reason = reason;
        target.stage2_tracks.clear();
        target.metrics.set_stage2_backend(target.stage2_backend, fallback_used);
        err.clear();
        return true;
    } catch (const std::exception& e) { err = std::string("stage2 config: ") + e.what(); return false; }
}

std::shared_ptr<StreamState> Runtime::add_stream_locked(const StreamSpec& spec,
                                                        const Json& analyzers,
                                                        const std::shared_ptr<AddRequest>& request,
                                                        std::string& err) {
    {
        std::lock_guard<std::mutex> lk(streams_mu_);
        if (streams_.count(spec.index) || removing_indices_.count(spec.index)) {
            err = "stream index already in use: " + std::to_string(spec.index);
            return nullptr;
        }
        // §6.12: dev mode is limited to dev.max_streams (validated == 1).
        if (cfg_.dev.raw_tensors &&
            streams_.size() >= static_cast<size_t>(cfg_.dev.max_streams)) {
            err = "dev mode allows " + std::to_string(cfg_.dev.max_streams) + " stream";
            return nullptr;
        }
    }
    std::shared_ptr<FrameSource> src(backend_->create_source(spec, err).release());
    if (!src) return nullptr;
    {
        std::lock_guard<std::mutex> alk(add_mu_);
        if (request->cancelled || stopping_) {
            err = request->cancelled ? "add cancelled" : "runtime stopping";
            return nullptr;
        }
        request->active_source = src;
    }
    struct ClearActiveSource {
        std::mutex& mu;
        const std::shared_ptr<AddRequest>& req;
        ~ClearActiveSource() {
            std::lock_guard<std::mutex> lk(mu);
            req->active_source.reset();
        }
    } clear_active{add_mu_, request};

    const bool controlled_file = is_file_uri_prefix(spec.url);
    auto s = std::make_shared<StreamState>();
    s->index = spec.index;
    s->spec = spec;
    s->is_controlled_file = controlled_file;
    s->track_enabled = cfg_.tracker_enabled;
    s->tracker = Tracker(cfg_.tracker);
    s->ring_cap = cfg_.snapshot_ring;
    s->metrics.record_state("starting", "");
    s->metrics.set_decode_path(src->decode_path());
    s->dev_limiter.set_max_fps(cfg_.dev.max_fps);
    s->rate_limiter.set_max_fps(spec.max_fps);

    for (const auto& aj : analyzers) {
        if (!aj.is_object()) { err = "analyzer entry must be an object"; return nullptr; }
        if (json_get_str(aj, "name") != "stage2") continue;
        if (s->stage2) { err = "only one stage2 analyzer is allowed"; return nullptr; }
        auto config = aj.find("config");
        if (config == aj.end() || !configure_stage2(*s, *config, err)) return nullptr;
    }

    // Analyzers: built-in names, or "plugin:<id>" for a plugin registered from
    // analyzers.plugins. The name is what configure_analyzer matches against,
    // so it is stored as given.
    for (const auto& aj : analyzers) {
        if (!aj.is_object()) {
            err = "analyzer entry must be an object";
            return nullptr;
        }
        std::string name;
        if (!need_string(aj, "name", name, err)) return nullptr;
        std::string cfg_json = "{}";
        auto cj = aj.find("config");
        if (cj != aj.end() && !cj->is_null()) {
            if (!cj->is_object()) {
                err = "analyzer config must be an object";
                return nullptr;
            }
            cfg_json = json_dump(*cj);
        }
        if (name == "stage2") {
            continue;
        }
        std::unique_ptr<Analyzer> a = make_stream_analyzer(name, err);
        if (!a) return nullptr;
        a->set_stage2_available(s->stage2 != nullptr);
        // §6.2: with tracker.enabled=false detections arrive as track_id=0
        // single-frame tracks, so an analyzer that needs a track lifecycle
        // cannot be enabled on this runtime.
        if (!s->track_enabled && a->needs_tracks()) {
            err = name + " requires tracks (tracker.enabled=false)";
            return nullptr;
        }
        // §6.2.5: pose_angle-class analyzers need a model with keypoints
        // (checked after configure: min_keypoints depends on the joints).
        if (!a->configure(cfg_json, err)) return nullptr;
        if (a->min_keypoints() > 0 &&
            static_cast<uint32_t>(caps_.keypoints) < a->min_keypoints()) {
            err = name + " requires keypoints";
            return nullptr;
        }
        s->analyzer_names.push_back(name);
        s->analyzers.push_back(std::move(a));
    }

    emit_stream_state(s, "starting", "");
    if (!s->stage2_fallback_reason.empty())
        emit_stream_state(s, "starting", "stage2 fallback: " + s->stage2_fallback_reason);

    // Open the source (add-phase deadline: open_timeout_s), §6.3/§6.5.2.
    double deadline = now_s() + cfg_.open_timeout_s;
    for (;;) {
        if (request->cancelled || stopping_) {
            err = request->cancelled ? "add cancelled" : "runtime stopping";
            return nullptr;
        }
        if (now_s() >= deadline) {
            if (err.empty()) err = "open timeout";
            return nullptr;
        }
        std::string open_err;
        bool non_retryable = false;
        if (src->open_until(deadline, open_err, &non_retryable)) {
            if (request->cancelled || stopping_) {
                err = request->cancelled ? "add cancelled" : "runtime stopping";
                src->shutdown();
                return nullptr;
            }
            if (now_s() >= deadline) {
                err = "open timeout";
                src->shutdown();
                return nullptr;
            }
            // R4-m1: clear any transient open error from an earlier retry so it
            // cannot mask a subsequent first-frame/ROI handshake timeout.
            err.clear();
            break;
        }
        err = open_err;
        if (non_retryable) {
            if (err.empty()) err = "non-retryable source open failure";
            return nullptr;
        }
        if (request->cancelled || stopping_) {
            err = request->cancelled ? "add cancelled" : "runtime stopping";
            return nullptr;
        }
        const double rem_s = deadline - now_s();
        if (rem_s <= 0.0) {
            if (err.empty()) err = "open timeout";
            return nullptr;
        }
        const double sleep_s = std::min(0.1, rem_s);
        bool woke_cancel = false;
        {
            std::unique_lock<std::mutex> lk(add_mu_);
            woke_cancel = add_cv_.wait_for(lk, std::chrono::duration<double>(sleep_s), [&] {
                return request->cancelled.load() || stopping_.load();
            });
        }
        if (woke_cancel || request->cancelled || stopping_) {
            err = request->cancelled ? "add cancelled" : "runtime stopping";
            return nullptr;
        }
        if (sleep_s >= rem_s || now_s() >= deadline) {
            if (err.empty()) err = "open timeout";
            return nullptr;
        }
    }

    // Source open/read/crop are deliberately outside streams_mu_: an add
    // handshake must not pause stats, existing stream controls, or remove.
    // Controlled file:// sources always pre-read the first frame at add time
    // (W1-1c §4.2) so unreadable/empty files fail add cleanly without
    // emitting stream_state=error.
    std::optional<FrameBuf> first;
    if (spec.has_roi_crop || controlled_file) {
        first.emplace();
        // M1: controlled file:// streams (with or without ROI) reuse the original
        // add deadline and cap each read timeout to remaining time; non-file ROI
        // keeps its own open_timeout_s handshake window.
        const double first_deadline =
            controlled_file ? deadline : (now_s() + cfg_.open_timeout_s);
        bool got = false;
        while (!request->cancelled && !stopping_) {
            const double rem_s = first_deadline - now_s();
            if (rem_s <= 0.0) break;
            const int slice_ms =
                controlled_file
                    ? std::max(1, std::min(100, static_cast<int>(rem_s * 1000.0)))
                    : 100;
            int rr = src->read(*first, slice_ms);
            if (request->cancelled || stopping_) {
                err = request->cancelled ? "add cancelled" : "runtime stopping";
                break;
            }
            if (rr == FrameSource::kReadFrame) {
                if (now_s() >= first_deadline) {
                    err = spec.has_roi_crop ? "roi handshake timeout" : "first frame timeout";
                    break;
                }
                got = true;
                break;
            }
            if (rr < 0) {
                err = (rr == FrameSource::kReadEof)
                          ? "source reached eof before first frame"
                          : (spec.has_roi_crop ? "source read failed during roi handshake"
                                               : "source read failed before first frame");
                break;
            }
        }
        if (!got) {
            if (err.empty()) {
                err = request->cancelled
                          ? "add cancelled"
                          : (spec.has_roi_crop ? "roi handshake timeout" : "first frame timeout");
            }
            src->shutdown();
            return nullptr;
        }
        if (spec.has_roi_crop) {
            try {
                CropRectPx crop = crop_rect_px(spec.roi_crop,
                                               first->full_w > 0 ? first->full_w : first->w,
                                               first->full_h > 0 ? first->full_h : first->h);
                if (!host_crop_frame(*first, crop, err)) { src->shutdown(); return nullptr; }
            } catch (const std::exception& e) {
                err = std::string("roi crop: ") + e.what();
                src->shutdown();
                return nullptr;
            }
        }
    }
    // Reservation identity is checked under add_mu_. A cancelled request may
    // have been erased and replaced by a new request using the same index.
    bool registered = false;
    {
        std::lock_guard<std::mutex> alk(add_mu_);
        std::lock_guard<std::mutex> slk(streams_mu_);
        auto ri = opening_.find(spec.index);
        if (stopping_ || request->cancelled || ri == opening_.end() || ri->second != request ||
            streams_.count(spec.index) || removing_indices_.count(spec.index)) {
            err = request->cancelled ? "add cancelled" : "runtime stopping or reservation lost";
        } else if (controlled_file && now_s() >= deadline) {
            err = spec.has_roi_crop ? "roi handshake timeout" : "first frame timeout";
        } else {
            s->source = src;
            streams_[spec.index] = s;
            source_threads_.emplace_back(spec.index,
                                         std::thread([this, s, src, first = std::move(first)]() mutable {
                                             source_thread(s, std::move(src), std::move(first));
                                         }));
            registered = true;
        }
    }
    if (!registered) { src->shutdown(); return nullptr; }
    return s;
}

void Runtime::source_thread(std::shared_ptr<StreamState> s,
                            std::shared_ptr<FrameSource> src,
                            std::optional<FrameBuf> first) {
    enum class StreamRunState : uint8_t { Starting, Running, Reconnecting, Error };
    StreamRunState run_state = StreamRunState::Starting;
    bool loop_delivered_frame = false;
    uint64_t loop_count = 0;
    int consecutive_failures = 0;
    double last_progress_s = now_s();
    const double stall_timeout_s = std::max(cfg_.open_timeout_s, 5.0);

    auto is_stopped = [&]() -> bool {
        if (stopping_.load(std::memory_order_acquire)) return true;
        std::lock_guard<std::mutex> lk(s->reopen_mu);
        return s->remove_committed;
    };
    auto reset_loop_state = [&]() {
        loop_delivered_frame = false;
        last_progress_s = now_s();
    };

    auto handle_failure_and_reopen = [&](std::string reason) -> bool {
        for (;;) {
            if (is_stopped()) return false;
            ++consecutive_failures;
            if (consecutive_failures < 3) {
                run_state = StreamRunState::Reconnecting;
                emit_stream_state(s, "reconnecting", reason);
            } else if (consecutive_failures == 3 && run_state != StreamRunState::Error) {
                run_state = StreamRunState::Error;
                emit_stream_state(s, "error", reason);
            } else {
                s->metrics.record_state("error", reason);
            }
            src->close();

            const double base_delay = cfg_.reconnect_delay_s > 0.0 ? cfg_.reconnect_delay_s : 0.0;
            const double backoff_s =
                base_delay > 0.0
                    ? std::min(8.0, base_delay * std::pow(2.0, std::min(consecutive_failures - 1, 10)))
                    : 0.0;
            if (backoff_s > 0.0) {
                if (on_reopen_before_backoff_hook) on_reopen_before_backoff_hook(s->index);
                std::unique_lock<std::mutex> rlk(s->reopen_mu);
                s->reopen_cv.wait_for(
                    rlk, std::chrono::duration<double>(backoff_s),
                    [&] { return stopping_.load(std::memory_order_acquire) || s->remove_committed; });
                if (stopping_.load(std::memory_order_acquire) || s->remove_committed) return false;
            } else {
                if (is_stopped()) return false;
            }

            // Release reopen_mu BEFORE any blocking open_until() (W1-1c §4.1).
            if (on_reopen_before_open_hook) on_reopen_before_open_hook(s->index);
            reset_loop_state();
            std::string open_err;
            bool non_retryable = false;
            if (src->open_until(now_s() + cfg_.open_timeout_s, open_err, &non_retryable)) {
                if (is_stopped()) {
                    src->shutdown();
                    return false;
                }
                return true;
            }
            if (is_stopped()) return false;
            reason = open_err.empty() ? "reopen failed" : open_err;
        }
    };

    FrameBuf f;
    for (;;) {
        if (is_stopped()) break;
        int r = first.has_value() ? FrameSource::kReadFrame : src->read(f, 100);
        if (is_stopped()) break;
        if (first.has_value()) { f = std::move(*first); first.reset(); }

        if (r == FrameSource::kReadFrame) {
            loop_delivered_frame = true;
            last_progress_s = now_s();
            consecutive_failures = 0;
            if (run_state != StreamRunState::Running) {
                run_state = StreamRunState::Running;
                emit_stream_state(s, "running", "");
            }
            f.stream_index = s->index;
            if (s->spec.has_roi_crop && f.full_w > 0 && f.full_h > 0 &&
                (f.w == f.full_w && f.h == f.full_h)) {
                try {
                    CropRectPx crop = crop_rect_px(s->spec.roi_crop, f.full_w, f.full_h);
                    std::string crop_err;
                    if (!host_crop_frame(f, crop, crop_err)) {
                        s->metrics.record_state("error", crop_err);
                        continue;
                    }
                } catch (const std::exception& e) {
                    s->metrics.record_state("error", std::string("roi crop: ") + e.what());
                    continue;
                }
            }
            if (!s->rate_limiter.accept(f.t_mono_s)) {
                s->metrics.add_rate_skipped(1);
                continue;
            }
            s->latest.put(std::move(f));
        } else if (r == FrameSource::kReadTimeout) {
            if (s->is_controlled_file && (now_s() - last_progress_s >= stall_timeout_s)) {
                if (!handle_failure_and_reopen("file source stalled")) break;
            }
            continue;
        } else if (r == FrameSource::kReadEof && s->is_controlled_file && loop_delivered_frame) {
            // Seamless EOF loop: stay in StreamRunState::Running without emitting
            // reconnecting/running churn (W1-1c §4.2).
            ++loop_count;
            src->close();
            if (on_file_eof_before_reopen_hook) on_file_eof_before_reopen_hook(s->index, loop_count);
            if (is_stopped()) break;
            if (on_reopen_before_open_hook) on_reopen_before_open_hook(s->index);
            reset_loop_state();
            std::string open_err;
            bool non_retryable = false;
            if (!src->open_until(now_s() + cfg_.open_timeout_s, open_err, &non_retryable)) {
                if (is_stopped()) break;
                if (!handle_failure_and_reopen(open_err.empty() ? "file reopen failed" : open_err))
                    break;
            } else if (is_stopped()) {
                src->shutdown();
                break;
            }
        } else {
            const std::string why = (r == FrameSource::kReadEof) ? "unexpected eof" : "read failed";
            if (!handle_failure_and_reopen(why)) break;
        }
    }
}

void Runtime::op_remove(const Json& line) {
    std::string req = json_get_str(line, "req");
    uint32_t idx = 0;
    std::string err;
    if (!need_u32(line, "stream_index", idx, err)) {
        reply(req, false, Json(), err);
        return;
    }

    // Track active_removes_ from lookup entry until op_remove returns; only the
    // committing owner (owns_index == true) may erase removing_indices_[idx].
    struct ActiveRemoveGuard {
        Runtime* rt;
        bool active = false;
        bool owns_index = false;
        uint32_t owned_idx = 0;
        ~ActiveRemoveGuard() {
            if (!active) return;
            std::lock_guard<std::mutex> lk(rt->streams_mu_);
            if (owns_index) rt->removing_indices_.erase(owned_idx);
            --rt->active_removes_;
            rt->streams_cv_.notify_all();
        }
    } guard{this};

    std::shared_ptr<StreamState> s;
    std::shared_ptr<AddRequest> pending;
    std::shared_ptr<FrameSource> pending_src;
    {
        std::lock_guard<std::mutex> alk(add_mu_);
        std::lock_guard<std::mutex> lk(streams_mu_);
        ++active_removes_;
        guard.active = true;
        auto it = streams_.find(idx);
        if (it == streams_.end()) {
            auto ai = opening_.find(idx);
            if (ai != opening_.end()) {
                pending = ai->second;
                pending->cancelled = true;
                pending_src = pending->active_source;
                opening_.erase(ai);
            }
        } else {
            s = it->second;
        }
    }
    if (pending_src) pending_src->shutdown();
    if (pending) add_cv_.notify_all();
    if (pending || !s) {
        if (pending) {
            Json applied; applied["stream_index"] = idx;
            reply(req, true, applied, "");
        } else {
            reply(req, false, Json(), "no stream " + std::to_string(idx));
        }
        return;
    }

    // Phase 1 (try_quiesce): pause new inference claims; reject duplicate remove.
    if (s->quiescing.exchange(true)) {
        reply(req, false, Json(),
              "remove already in progress for stream " + std::to_string(idx));
        return;
    }
    s->holder_cv.notify_all();
    if (on_remove_phase1_hook) on_remove_phase1_hook(idx);

    const double deadline = now_s() + kRemoveBusyTimeoutMs / 1000.0;
    bool released = false;
    for (;;) {
        {
            std::unique_lock<std::mutex> hlk(s->holder_mu, std::try_to_lock);
            if (hlk.owns_lock() && !s->busy) {
                released = true;
                break;
            }
        }
        if (now_s() >= deadline) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    if (!released) {
        s->quiescing = false;
        if (pool_) pool_->notify();
        reply(req, false, Json(),
              "remove timeout: stream " + std::to_string(idx) + " still busy");
        return;
    }

    // Phase 2 (commit_remove): detach from streams_, reserve idx in
    // removing_indices_ until after stopped + reply return (W1-1c §4.1 M3).
    std::shared_ptr<FrameSource> active_src;
    std::thread src_thread;
    bool taken_over = false;
    {
        std::lock_guard<std::mutex> lk(streams_mu_);
        auto it = streams_.find(idx);
        if (it == streams_.end() || it->second != s) {
            taken_over = true;
        } else {
            streams_.erase(it);
            removing_indices_.insert(idx);
            guard.owns_index = true;
            guard.owned_idx = idx;
            active_src = s->source;
            for (auto tt = source_threads_.begin(); tt != source_threads_.end(); ++tt) {
                if (tt->first == idx) {
                    src_thread = std::move(tt->second);
                    source_threads_.erase(tt);
                    break;
                }
            }
        }
    }
    if (taken_over) {
        // M2: emit takeover failure reply outside streams_mu_.
        reply(req, false, Json(), "no stream " + std::to_string(idx));
        return;
    }
    {
        std::lock_guard<std::mutex> rlk(s->reopen_mu);
        s->remove_committed = true;
    }
    s->reopen_cv.notify_all();
    if (active_src) active_src->shutdown();
    if (src_thread.joinable()) {
        src_thread.join();
        if (on_source_joined_hook) on_source_joined_hook(idx);
    }
    s->source.reset();

    if (on_remove_before_stopped_hook) on_remove_before_stopped_hook(idx);

    // Emit stopped + reply outside streams_mu_ while removing_indices_ holds idx.
    emit_stream_state(s, "stopped", "");
    Json applied;
    applied["stream_index"] = idx;
    reply(req, true, applied, "");
}

void Runtime::op_set_threshold(const Json& line) {
    std::string req = json_get_str(line, "req");
    uint32_t idx = 0;
    double value = 0.0;
    std::string err;
    if (!need_u32(line, "stream_index", idx, err) ||
        !need_number(line, "value", value, err)) {
        reply(req, false, Json(), err);
        return;
    }
    auto s = stream(idx);
    if (!s) {
        reply(req, false, Json(), "no stream " + std::to_string(idx));
        return;
    }
    float applied_value = 0.0f;
    bool applied = false;
    {
        std::unique_lock<std::mutex> lk(s->ctl_mu);
        s->pending_score = static_cast<float>(value);
        // Applied by the holder thread before the next frame (§6.3). The
        // result and the value are read under ctl_mu, the same lock the holder
        // writes spec.score_threshold with, so the reply cannot carry a stale
        // or racy value.
        applied = s->ctl_cv.wait_for(lk, std::chrono::milliseconds(kControlApplyTimeoutMs),
                                     [&] { return !s->pending_score.has_value(); });
        if (applied) {
            applied_value = s->spec.score_threshold;
        } else {
            // No frame within the window (idle or reconnecting stream): drop
            // the pending value so the failed reply matches the real state.
            s->pending_score.reset();
        }
    }
    if (!applied) {
        reply(req, false, Json(), "stream has no frames; threshold not applied");
        return;
    }
    Json applied_json;
    applied_json["stream_index"] = s->index;
    applied_json["value"] = applied_value;
    reply(req, true, applied_json, "");
}

void Runtime::op_configure_analyzer(const Json& line) {
    std::string req = json_get_str(line, "req");
    uint32_t idx = 0;
    std::string name;
    std::string err;
    if (!need_u32(line, "stream_index", idx, err) ||
        !need_string(line, "name", name, err)) {
        reply(req, false, Json(), err);
        return;
    }
    auto s = stream(idx);
    if (!s) {
        reply(req, false, Json(), "no stream " + std::to_string(idx));
        return;
    }
    std::string cfg_json = "{}";
    auto cj = line.find("config");
    if (cj != line.end() && !cj->is_null()) {
        if (!cj->is_object()) {
            reply(req, false, Json(), "invalid field: config");
            return;
        }
        cfg_json = json_dump(*cj);
    }
    {
        std::unique_lock<std::mutex> lk(s->ctl_mu);
        if (s->pending_cfg.has_value() && !s->pending_cfg->done) {
            // Wait for the in-flight one first.
            s->ctl_cv.wait_for(lk, std::chrono::seconds(1),
                               [&] { return !s->pending_cfg.has_value() || s->pending_cfg->done; });
        }
        PendingAnalyzerCfg c;
        c.name = name;
        c.json = cfg_json;
        s->pending_cfg = c;
        bool done = s->ctl_cv.wait_for(lk, std::chrono::seconds(1),
                                       [&] { return s->pending_cfg->done || stopping_; });
        bool ok = false;
        std::string err = "stream has no frames; configure not applied";
        if (done && s->pending_cfg.has_value() && s->pending_cfg->done) {
            ok = s->pending_cfg->ok;
            err = s->pending_cfg->err;
        } else {
            // No frame for 1 s: apply directly under the busy-set protection.
            lk.unlock();
            {
                std::lock_guard<std::mutex> hlk(s->holder_mu);
                Analyzer* a = nullptr;
                for (size_t i = 0; i < s->analyzers.size(); ++i)
                    if (s->analyzer_names[i] == name) a = s->analyzers[i].get();
                if (name == "stage2" && s->stage2) {
                    try { ok = configure_stage2(*s, json_parse(cfg_json), err); }
                    catch (const std::exception& e) { ok = false; err = e.what(); }
                } else if (!a) {
                    ok = false;
                    err = "no analyzer " + name + " on stream " + std::to_string(s->index);
                } else {
                    ok = a->configure(cfg_json, err);
                }
            }
            lk.lock();
        }
        s->pending_cfg.reset();
        if (ok) {
            Json applied;
            applied["stream_index"] = s->index;
            applied["name"] = name;
            reply(req, true, applied, "");
        } else {
            reply(req, false, Json(), err);
        }
    }
}

void Runtime::op_snapshot(const Json& line) {
    std::string req = json_get_str(line, "req");
    uint32_t idx = 0, track_id = 0;
    uint64_t seq = 0;
    bool crop = true;
    int max_side = 640;
    std::string err;
    if (!need_u32(line, "stream_index", idx, err) ||
        !opt_u64(line, "seq", 0, seq, err) ||
        !opt_u32(line, "track_id", 0, track_id, err) ||
        !opt_bool(line, "crop", true, crop, err) ||
        !opt_int(line, "max_side", 640, max_side, err)) {
        reply(req, false, Json(), err);
        return;
    }
    auto s = stream(idx);
    if (!s) {
        reply(req, false, Json(), "no stream " + std::to_string(idx));
        return;
    }

    std::vector<uint8_t> jpeg;
    int w = 0, h = 0;
    bool ok = false;
    uint64_t used_seq = 0;
    {
        std::lock_guard<std::mutex> hlk(s->holder_mu);
        const SnapshotRingEntry* pick = nullptr;
        if (s->ring.empty()) {
            err = "no frame available";
        } else if (seq == 0) {
            pick = &s->ring.back();
        } else {
            for (const auto& e : s->ring)
                if (e.seq == seq) pick = &e;
            if (!pick) pick = &s->ring.back();  // fall back to newest
        }
        if (pick) {
            used_seq = pick->seq;
            ok = snapshot_encode_jpeg(*pick, track_id, crop, max_side, jpeg, w, h, err);
        }
    }
    if (!ok) {
        reply(req, false, Json(), err.empty() ? "snapshot unsupported" : err);
        return;
    }
    Json meta;
    meta["req"] = req;
    meta["stream_index"] = s->index;
    meta["seq"] = used_seq;
    meta["track_id"] = track_id;
    meta["w"] = w;
    meta["h"] = h;
    meta["mime"] = "image/jpeg";
    std::vector<uint8_t> rec;
    wire_encode_vbs1(json_dump(meta), jpeg.data(), jpeg.size(), rec);
    writer_.push_event(std::move(rec));
}

void Runtime::op_stop(const Json& line) {
    std::string req = json_get_str(line, "req");
    Json applied;
    applied["stopped"] = true;
    reply(req, true, applied, "");
    stop_requested_ = true;
}

size_t Runtime::stream_count() {
    std::lock_guard<std::mutex> lk(streams_mu_);
    return streams_.size();
}

void Runtime::maybe_send_dev_tensors(StreamState& s, const FrameBuf& f,
                                     const DetectionResult& res,
                                     InferenceContext* ctx) {
    if (!dev_active_) return;
    if (!s.dev_limiter.try_send(now_s())) return;  // dev.max_fps per stream
    auto* raw = dynamic_cast<RawTensorSource*>(ctx);
    if (!raw) return;  // backend does not expose raw outputs
    DevTensorFrame tf;
    tf.stream_index = s.index;
    tf.seq = f.seq;
    tf.wall_ms = f.wall_ms;
    tf.src_w = f.w;
    tf.src_h = f.h;
    tf.model_w = res.geom.model_w;
    tf.model_h = res.geom.model_h;
    tf.scale = res.geom.scale;
    tf.pad_x = res.geom.pad_x;
    tf.pad_y = res.geom.pad_y;
    tf.align = static_cast<uint8_t>(res.geom.align);
    if (!raw->last_raw_tensors(tf.tensors)) return;
    std::vector<uint8_t> rec;
    std::string err;
    if (!wire_encode_vbt1(tf, rec, err)) {  // > 16 MiB: drop + count
        ++dev_tensor_oversize_;
        return;
    }
    writer_.push_event(std::move(rec));  // dev records are never dropped
}

std::shared_ptr<StreamState> Runtime::stream(uint32_t index) {
    std::lock_guard<std::mutex> lk(streams_mu_);
    auto it = streams_.find(index);
    return it == streams_.end() ? nullptr : it->second;
}

// ---- fd serving ----

bool write_all_fd(int fd, const uint8_t* data, size_t len,
                  const std::function<bool()>& cancel, int deadline_ms) {
    // The send timeout, not MSG_DONTWAIT, is what makes this cancellable: on
    // macOS a unix-domain send() whose peer has stopped reading blocks even
    // with MSG_DONTWAIT set, whereas SO_SNDTIMEO returns EAGAIN after the
    // timeout. The timeout bounds a single send() call, so the loop gets back
    // to the cancel predicate and the deadline every 50 ms. ENOTSOCK (a
    // non-socket fd) is left alone; its send() then fails on its own.
    constexpr int kSendTimeoutMs = 50;
    struct timeval tv{};
    tv.tv_sec = 0;
    tv.tv_usec = kSendTimeoutMs * 1000;
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    const double deadline = deadline_ms > 0 ? now_s() + deadline_ms / 1000.0 : 0.0;
    size_t off = 0;
    while (off < len) {
        if (cancel && cancel()) return false;
        if (deadline > 0.0 && now_s() >= deadline) return false;
        ssize_t n = ::send(fd, data + off, len - off, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            // Timed out mid-write: re-check cancel/deadline and resume.
            if (errno == EAGAIN || errno == EWOULDBLOCK) continue;
            return false;
        }
        if (n == 0) return false;
        off += static_cast<size_t>(n);
    }
    return true;
}

void serve_fd(int conn_fd, Runtime& rt) {
    int flag = 1;
#if defined(SO_NOSIGPIPE)
    ::setsockopt(conn_fd, SOL_SOCKET, SO_NOSIGPIPE, &flag, sizeof(flag));
#endif
    std::string buf;
    buf.reserve(4096);
    char chunk[4096];
    const size_t kMaxLine = 2u * 1024 * 1024;  // §6.3 single-line cap
    for (;;) {
        ssize_t n = ::recv(conn_fd, chunk, sizeof(chunk), 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (n == 0) break;  // EOF
        buf.append(chunk, static_cast<size_t>(n));
        size_t pos;
        while ((pos = buf.find('\n')) != std::string::npos) {
            std::string line = buf.substr(0, pos);
            buf.erase(0, pos + 1);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            if (line.size() > kMaxLine) return;  // close, record error via stderr
            Json j;
            try {
                j = json_parse(line);
            } catch (const std::exception& e) {
                Json r;
                r["op"] = "reply";
                r["req"] = "";
                r["ok"] = false;
                r["error"] = std::string("bad json: ") + e.what();
                std::vector<uint8_t> rec;
                wire_encode_json_record("VBC1", json_dump(r), rec);
                rt.writer_.push_event(std::move(rec));
                continue;
            }
            if (rt.handle_line(j)) return;  // stop: exit within 1 s
        }
        if (buf.size() > kMaxLine) return;
    }
}

}  // namespace vb
