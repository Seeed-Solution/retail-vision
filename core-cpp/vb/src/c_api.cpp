// Minimal opaque-handle C ABI wrapper over libvb_algo.
#include "vb/vb_c_api.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "vb/analyzer.h"
#include "vb/json.h"
#include "vb/decoder.h"
#include "vb/letterbox.h"
#include "vb/tracker.h"

namespace {

constexpr size_t kMaxDetsPerFrame = 100000;
constexpr uint32_t kMaxKeypointsPerDet = 255;

// Allocation-free noexcept error writer so catch handlers can never throw.
void set_err(char* buf, size_t cap, const char* msg) noexcept {
    if (!buf || cap == 0) return;
    if (!msg) {
        buf[0] = '\0';
        return;
    }
    size_t n = 0;
    while (n < cap - 1 && msg[n] != '\0') {
        buf[n] = msg[n];
        ++n;
    }
    buf[n] = '\0';
}

int copy_out(const std::string& src, char* out, size_t cap,
             size_t* out_len) noexcept {
    const size_t need = src.size() + 1;
    if (out_len) *out_len = need;
    if (!out && cap > 0) return VB_C_ERR;
    if (!out || cap < need) return VB_C_ERR_BUFFER_TOO_SMALL;
    std::memcpy(out, src.data(), src.size());
    out[src.size()] = '\0';
    if (out_len) *out_len = src.size();
    return VB_C_OK;
}

bool check_keys(const vb::Json& obj, const std::unordered_set<std::string>& allowed,
                const char* scope, std::string& err) {
    for (auto it = obj.begin(); it != obj.end(); ++it) {
        if (!allowed.count(it.key())) {
            err = std::string(scope) + ": unknown key: " + it.key();
            return false;
        }
    }
    return true;
}

bool read_opt_bool(const vb::Json& j, const char* key, bool dflt, bool& out,
                   std::string& err) {
    out = dflt;
    auto it = j.find(key);
    if (it == j.end() || it->is_null()) return true;
    if (!it->is_boolean()) {
        err = std::string(key) + ": must be a boolean";
        return false;
    }
    out = it->get<bool>();
    return true;
}

bool read_opt_float(const vb::Json& j, const char* key, float dflt, float lo,
                    bool has_hi, float hi, float& out, std::string& err) {
    out = dflt;
    auto it = j.find(key);
    if (it == j.end() || it->is_null()) return true;
    if (!it->is_number()) {
        err = std::string(key) + ": must be a number";
        return false;
    }
    const double v = it->get<double>();
    if (!std::isfinite(v) || v < static_cast<double>(lo) ||
        (has_hi && v > static_cast<double>(hi)) ||
        v < static_cast<double>(std::numeric_limits<float>::lowest()) ||
        v > static_cast<double>(std::numeric_limits<float>::max())) {
        err = std::string(key) + ": out of range";
        return false;
    }
    const float fv = static_cast<float>(v);
    if (!std::isfinite(fv) || fv < lo || (has_hi && fv > hi)) {
        err = std::string(key) + ": out of range";
        return false;
    }
    out = fv;
    return true;
}

bool read_opt_int(const vb::Json& j, const char* key, int dflt, int lo,
                  int& out, std::string& err) {
    out = dflt;
    auto it = j.find(key);
    if (it == j.end() || it->is_null()) return true;
    if (!it->is_number_integer()) {
        err = std::string(key) + ": must be an integer";
        return false;
    }
    long long v = it->get<long long>();
    if (v < lo || v > 1000000) {
        err = std::string(key) + ": out of range";
        return false;
    }
    out = static_cast<int>(v);
    return true;
}

bool parse_tracker_cfg(const vb::Json& root, bool& enabled,
                       vb::TrackerConfig& cfg, std::string& err) {
    static const std::unordered_set<std::string> kKeys = {
        "enabled", "iou_threshold", "dist_threshold", "max_misses",
        "max_lost_s", "min_hits", "class_aware", "class_groups", "anchor",
    };
    enabled = true;
    auto it = root.find("tracker");
    if (it == root.end() || it->is_null()) return true;
    if (!it->is_object()) {
        err = "tracker: must be an object";
        return false;
    }
    if (!check_keys(*it, kKeys, "tracker", err)) return false;
    if (!read_opt_bool(*it, "enabled", true, enabled, err)) return false;
    if (!read_opt_float(*it, "iou_threshold", cfg.iou_threshold, 0.0f, true, 1.0f,
                        cfg.iou_threshold, err)) {
        return false;
    }
    if (!read_opt_float(*it, "dist_threshold", cfg.dist_threshold, 0.0f, true, 1.0f,
                        cfg.dist_threshold, err)) {
        return false;
    }
    if (!read_opt_int(*it, "max_misses", cfg.max_misses, 0, cfg.max_misses, err)) {
        return false;
    }
    if (!read_opt_float(*it, "max_lost_s", cfg.max_lost_s, 0.0f, false, 0.0f,
                        cfg.max_lost_s, err)) {
        return false;
    }
    if (!read_opt_int(*it, "min_hits", cfg.min_hits, 1, cfg.min_hits, err)) {
        return false;
    }
    if (!read_opt_bool(*it, "class_aware", cfg.class_aware, cfg.class_aware, err)) {
        return false;
    }
    // The C ABI takes detections, not a decoder, so the groups sit on the tracker.
    if (!vb::parse_class_groups(*it, std::numeric_limits<int>::max(), "tracker",
                                cfg.class_groups, err)) {
        return false;
    }
    auto anc = it->find("anchor");
    if (anc != it->end() && !anc->is_null()) {
        if (!anc->is_string()) {
            err = "tracker.anchor: must be a string";
            return false;
        }
        const std::string s = anc->get<std::string>();
        if (s == "center") cfg.anchor = vb::TrackerConfig::Center;
        else if (s == "bottom_center") cfg.anchor = vb::TrackerConfig::BottomCenter;
        else {
            err = "tracker.anchor: must be 'center' or 'bottom_center'";
            return false;
        }
    }
    return true;
}

const vb::Json* resolve_analyzers_array(const vb::Json& root, std::string& err) {
    static const std::unordered_set<std::string> kObjKeys = {"plugins"};
    const vb::Json* root_an = nullptr;
    const vb::Json* stream_an = nullptr;

    auto an = root.find("analyzers");
    if (an != root.end() && !an->is_null()) {
        if (an->is_array()) {
            root_an = &*an;
        } else if (an->is_object()) {
            if (!check_keys(*an, kObjKeys, "analyzers", err)) return nullptr;
            auto pl = an->find("plugins");
            if (pl != an->end() && !pl->is_null()) {
                if (!pl->is_array()) {
                    err = "analyzers.plugins: must be an array";
                    return nullptr;
                }
                if (!pl->empty()) {
                    err = "vb_pipe_create does not support analyzer plugins";
                    return nullptr;
                }
            }
        } else {
            err = "analyzers: must be an array or object";
            return nullptr;
        }
    }

    auto streams = root.find("streams");
    if (streams != root.end() && !streams->is_null()) {
        if (!streams->is_array()) {
            err = "streams: must be an array";
            return nullptr;
        }
        if (streams->size() > 1) {
            err = "vb_pipe_create accepts at most 1 stream";
            return nullptr;
        }
        if (streams->size() == 1) {
            const auto& s0 = (*streams)[0];
            if (!s0.is_object()) {
                err = "streams[0]: must be an object";
                return nullptr;
            }
            auto opts = s0.find("options");
            if (opts != s0.end() && !opts->is_null()) {
                if (!opts->is_object()) {
                    err = "streams[0].options: must be an object";
                    return nullptr;
                }
                auto sa = opts->find("analyzers");
                if (sa != opts->end() && !sa->is_null()) {
                    if (!sa->is_array()) {
                        err = "streams[0].options.analyzers: must be an array";
                        return nullptr;
                    }
                    stream_an = &*sa;
                }
            }
        }
    }

    if (root_an && stream_an) {
        err = "conflicting analyzers: specify either top-level analyzers or streams[0].options.analyzers";
        return nullptr;
    }
    return root_an ? root_an : stream_an;
}

void append_events(vb::Json& arr, uint64_t seq, const char* analyzer_name,
                   const std::vector<vb::AnalyzerEvent>& events) {
    for (const auto& ev : events) {
        vb::Json ej;
        ej["seq"] = seq;
        ej["analyzer"] = analyzer_name;
        ej["type"] = ev.type;
        ej["track_id"] = ev.track_id;
        ej["fields"] = vb::json_parse(ev.fields_json);
        arr.push_back(std::move(ej));
    }
}

void interleave_attrs(const float* scratch, size_t n_tracks, size_t n_attr,
                      size_t total_attrs, size_t attr_off, float* out) noexcept {
    for (size_t t = 0; t < n_tracks; ++t) {
        std::memcpy(out + t * total_attrs + attr_off, scratch + t * n_attr,
                    n_attr * sizeof(float));
    }
}

bool validate_meta(const vb_c_frame_meta* meta, vb::LetterboxGeom& geom,
                   std::string& err) {
    if (!meta) {
        err = "meta is null";
        return false;
    }
    if (meta->align > 1) {
        err = "meta.align must be 0 (center) or 1 (top_left)";
        return false;
    }
    if (meta->src_w <= 0 || meta->src_h <= 0 || meta->model_w <= 0 ||
        meta->model_h <= 0) {
        err = "meta dimensions must be > 0";
        return false;
    }
    if (!std::isfinite(meta->t_mono_s) || !std::isfinite(meta->wall_ms)) {
        err = "meta timestamps must be finite";
        return false;
    }
    geom = vb::letterbox_fit(meta->src_w, meta->src_h, meta->model_w,
                             meta->model_h, vb::align_from_int(meta->align));
    return true;
}

bool validate_dets(const vb_c_det* dets, size_t det_count, bool pretracked,
                   std::string& err) {
    if (det_count > kMaxDetsPerFrame) {
        err = "det_count exceeds maximum";
        return false;
    }
    if (det_count > 0 && !dets) {
        err = "dets is null with non-zero det_count";
        return false;
    }
    for (size_t i = 0; i < det_count; ++i) {
        const vb_c_det& d = dets[i];
        if (!std::isfinite(d.cx) || !std::isfinite(d.cy) ||
            !std::isfinite(d.w) || !std::isfinite(d.h) ||
            !std::isfinite(d.score)) {
            err = "det box/score must be finite";
            return false;
        }
        if (d.w < 0.0f || d.h < 0.0f) {
            err = "det w/h must be >= 0";
            return false;
        }
        if (d.score < 0.0f || d.score > 1.0f) {
            err = "det score must be in [0, 1]";
            return false;
        }
        if (pretracked && (!std::isfinite(d.vx) || !std::isfinite(d.vy) ||
                           (d.misses > 0 && !std::isfinite(d.last_seen_s)))) {
            err = "pretracked velocity/last_seen_s must be finite";
            return false;
        }
        if (d.kpt_count > kMaxKeypointsPerDet) {
            err = "kpt_count exceeds maximum (255)";
            return false;
        }
        if (d.kpt_count > 0) {
            if (!d.kpts) {
                err = "kpts is null with non-zero kpt_count";
                return false;
            }
            for (uint32_t k = 0; k < d.kpt_count; ++k) {
                const float x = d.kpts[k * 3];
                const float y = d.kpts[k * 3 + 1];
                const float conf = d.kpts[k * 3 + 2];
                if (!std::isfinite(x) || !std::isfinite(y) ||
                    !std::isfinite(conf) || conf < 0.0f || conf > 1.0f) {
                    err = "keypoint values must be finite with conf in [0, 1]";
                    return false;
                }
            }
        }
    }
    return true;
}

bool build_analyzers(const vb::Json* an_arr, bool tracker_enabled, bool pretracked,
                     std::vector<std::string>& names,
                     std::vector<std::unique_ptr<vb::Analyzer>>& analyzers,
                     std::string& err) {
    static const std::unordered_set<std::string> kEntryKeys = {"name", "config"};
    if (!an_arr) return true;
    std::unordered_set<std::string> seen;
    for (const auto& aj : *an_arr) {
        if (!aj.is_object()) {
            err = "analyzer entry must be an object";
            return false;
        }
        if (!check_keys(aj, kEntryKeys, "analyzer", err)) return false;
        auto nit = aj.find("name");
        if (nit == aj.end() || !nit->is_string() ||
            nit->get<std::string>().empty()) {
            err = "analyzer name must be a non-empty string";
            return false;
        }
        const std::string name = nit->get<std::string>();
        if (!seen.insert(name).second) {
            err = "duplicate analyzer name: " + name;
            return false;
        }
        auto cit = aj.find("config");
        if (cit == aj.end() || !cit->is_object()) {
            err = "analyzer config must be an object: " + name;
            return false;
        }
        auto a = vb::create_analyzer(name, err);
        if (!a) return false;
        if (!tracker_enabled && !pretracked && a->needs_tracks()) {
            err = name + " requires tracks (tracker.enabled=false)";
            return false;
        }
        if (!a->configure(cit->dump(), err)) return false;
        names.push_back(name);
        analyzers.push_back(std::move(a));
    }
    return true;
}

}  // namespace

struct vb_pipe {
    bool pretracked = false;
    bool tracker_enabled = true;
    bool poisoned = false;
    bool has_result = false;
    vb::Tracker tracker{vb::TrackerConfig{}};
    std::vector<std::string> analyzer_names;
    std::vector<std::unique_ptr<vb::Analyzer>> analyzers;
    uint64_t last_seq = 0;
    std::string last_result_json;
};

namespace {

void poison_handle(vb_pipe* pipe) noexcept {
    pipe->poisoned = true;
    pipe->has_result = false;
    pipe->last_result_json.clear();
}

}  // namespace

extern "C" {

int vb_pipe_api_version(void) {
    return VB_C_API_VERSION;
}

vb_pipe* vb_pipe_create(const char* config_json, char* err_buf, size_t err_cap) {
    try {
        if (!config_json || config_json[0] == '\0') {
            set_err(err_buf, err_cap, "config_json is empty");
            return nullptr;
        }
        vb::Json root = vb::json_parse(config_json);
        if (!root.is_object()) {
            set_err(err_buf, err_cap, "config_json must be an object");
            return nullptr;
        }
        std::string err;
        bool pretracked = false;
        if (!read_opt_bool(root, "pretracked", false, pretracked, err)) {
            set_err(err_buf, err_cap, err.c_str());
            return nullptr;
        }
        vb::TrackerConfig tcfg;
        bool tracker_enabled = true;
        if (!parse_tracker_cfg(root, tracker_enabled, tcfg, err)) {
            set_err(err_buf, err_cap, err.c_str());
            return nullptr;
        }
        if (pretracked && tracker_enabled) {
            set_err(err_buf, err_cap,
                    "pretracked=true requires tracker.enabled=false");
            return nullptr;
        }
        const vb::Json* an_arr = resolve_analyzers_array(root, err);
        if (!err.empty()) {
            set_err(err_buf, err_cap, err.c_str());
            return nullptr;
        }

        auto pipe = std::make_unique<vb_pipe>();
        pipe->pretracked = pretracked;
        pipe->tracker_enabled = tracker_enabled;
        pipe->tracker = vb::Tracker(tcfg);
        if (!build_analyzers(an_arr, tracker_enabled, pretracked,
                             pipe->analyzer_names, pipe->analyzers, err)) {
            set_err(err_buf, err_cap, err.c_str());
            return nullptr;
        }
        return pipe.release();
    } catch (const std::exception& e) {
        set_err(err_buf, err_cap, e.what());
        return nullptr;
    } catch (...) {
        set_err(err_buf, err_cap, "internal error");
        return nullptr;
    }
}

void vb_pipe_destroy(vb_pipe* pipe) {
    delete pipe;
}

int vb_pipe_reconfigure(vb_pipe* pipe, const char* analyzer_name,
                        const char* config_json, char* err_buf, size_t err_cap) {
    try {
        if (!pipe) {
            set_err(err_buf, err_cap, "pipe is null");
            return VB_C_ERR;
        }
        if (pipe->poisoned) {
            set_err(err_buf, err_cap,
                    "pipeline handle is poisoned after internal error; destroy and recreate");
            return VB_C_ERR;
        }
        if (!analyzer_name || analyzer_name[0] == '\0') {
            set_err(err_buf, err_cap, "analyzer_name is empty");
            return VB_C_ERR;
        }
        if (!config_json || config_json[0] == '\0') {
            set_err(err_buf, err_cap, "config_json is empty");
            return VB_C_ERR;
        }
        for (size_t i = 0; i < pipe->analyzer_names.size(); ++i) {
            if (pipe->analyzer_names[i] == analyzer_name) {
                std::string err;
                if (!pipe->analyzers[i]->configure(config_json, err)) {
                    set_err(err_buf, err_cap, err.c_str());
                    return VB_C_ERR;
                }
                return VB_C_OK;
            }
        }
        set_err(err_buf, err_cap, "unknown analyzer on pipeline");
        return VB_C_ERR;
    } catch (const std::exception& e) {
        set_err(err_buf, err_cap, e.what());
        return VB_C_ERR;
    } catch (...) {
        set_err(err_buf, err_cap, "internal error");
        return VB_C_ERR;
    }
}

int vb_pipe_step(vb_pipe* pipe, const vb_c_frame_meta* meta,
                 const vb_c_det* dets, size_t det_count,
                 char* out_json, size_t out_cap, size_t* out_len,
                 char* err_buf, size_t err_cap) {
    bool mutating = false;
    try {
        if (!pipe) {
            set_err(err_buf, err_cap, "pipe is null");
            return VB_C_ERR;
        }
        if (pipe->poisoned) {
            set_err(err_buf, err_cap,
                    "pipeline handle is poisoned after internal error; destroy and recreate");
            return VB_C_ERR;
        }
        if (!out_json && out_cap > 0) {
            set_err(err_buf, err_cap, "out_json is null with non-zero out_cap");
            return VB_C_ERR;
        }
        vb::LetterboxGeom geom{};
        std::string err;
        if (!validate_meta(meta, geom, err) ||
            !validate_dets(dets, det_count, pipe->pretracked, err)) {
            set_err(err_buf, err_cap, err.c_str());
            return VB_C_ERR;
        }

        std::vector<vb::Track> direct_tracks;
        std::vector<vb::Detection> vdets;
        std::vector<vb::Keypoint> vkpts;
        std::vector<uint32_t> removed;
        const std::vector<vb::Track>* alive_ptr = nullptr;
        if (pipe->tracker_enabled) {
            vdets.reserve(det_count);
            for (size_t i = 0; i < det_count; ++i) {
                const vb_c_det& d = dets[i];
                vb::Detection det;
                det.cx = d.cx;
                det.cy = d.cy;
                det.w = d.w;
                det.h = d.h;
                det.score = d.score;
                det.class_id = d.class_id;
                det.kpt_offset = static_cast<uint32_t>(vkpts.size());
                det.kpt_count = d.kpt_count;
                for (uint32_t k = 0; k < d.kpt_count; ++k) {
                    vkpts.push_back(
                        vb::Keypoint{d.kpts[k * 3], d.kpts[k * 3 + 1], d.kpts[k * 3 + 2]});
                }
                vdets.push_back(det);
            }
            mutating = true;
            alive_ptr = &pipe->tracker.update(vdets, vkpts, meta->t_mono_s, removed);
        } else {
            direct_tracks.reserve(det_count);
            for (size_t i = 0; i < det_count; ++i) {
                const vb_c_det& d = dets[i];
                vb::Track t;
                t.track_id = pipe->pretracked ? d.track_id : 0u;
                t.det.cx = d.cx;
                t.det.cy = d.cy;
                t.det.w = d.w;
                t.det.h = d.h;
                t.det.score = d.score;
                t.det.class_id = d.class_id;
                t.det.track_id = t.track_id;
                t.vx = pipe->pretracked ? d.vx : 0.0f;
                t.vy = pipe->pretracked ? d.vy : 0.0f;
                t.hits = pipe->pretracked ? d.hits : 1u;
                t.misses = pipe->pretracked ? d.misses : 0u;
                t.first_seen_s = meta->t_mono_s;
                t.last_seen_s = (pipe->pretracked && d.misses > 0) ? d.last_seen_s
                                                                   : meta->t_mono_s;
                for (uint32_t k = 0; k < d.kpt_count; ++k) {
                    t.kpts.push_back(
                        vb::Keypoint{d.kpts[k * 3], d.kpts[k * 3 + 1], d.kpts[k * 3 + 2]});
                }
                direct_tracks.push_back(std::move(t));
            }
            alive_ptr = &direct_tracks;
        }

        const std::vector<vb::Track>& alive = *alive_ptr;
        const size_t n_tracks = alive.size();
        size_t total_attrs = 0;
        for (const auto& a : pipe->analyzers) total_attrs += a->attr_count();
        std::vector<float> attrs(n_tracks * total_attrs, 0.0f);
        std::vector<float> scratch;

        vb::FrameMeta fm;
        fm.stream_index = 0;
        fm.seq = meta->seq;
        fm.wall_ms = meta->wall_ms;
        fm.t_mono_s = meta->t_mono_s;
        fm.geom = geom;

        vb::Json ev_arr = vb::Json::array();
        vb::Json states = vb::Json::object();
        std::vector<vb::AnalyzerEvent> evs;
        size_t attr_off = 0;
        mutating = true;
        for (size_t i = 0; i < pipe->analyzers.size(); ++i) {
            vb::Analyzer* a = pipe->analyzers[i].get();
            const size_t n_attr = a->attr_count();
            evs.clear();
            if (n_attr == 0) {
                a->on_frame(fm, alive, nullptr, evs);
            } else {
                scratch.assign(n_tracks * n_attr, 0.0f);
                a->on_frame(fm, alive, scratch.data(), evs);
                interleave_attrs(scratch.data(), n_tracks, n_attr, total_attrs,
                                 attr_off, attrs.data());
            }
            attr_off += n_attr;
            append_events(ev_arr, fm.seq, a->name(), evs);
            const std::string st = a->state_json();
            if (!st.empty()) states[pipe->analyzer_names[i]] = vb::json_parse(st);
        }
        for (uint32_t rid : removed) {
            for (const auto& a : pipe->analyzers) {
                evs.clear();
                a->on_track_removed(rid, meta->t_mono_s, evs);
                append_events(ev_arr, fm.seq, a->name(), evs);
            }
        }

        vb::Json tr_arr = vb::Json::array();
        for (size_t i = 0; i < n_tracks; ++i) {
            const vb::Track& t = alive[i];
            vb::Json tj{{"track_id", t.track_id},
                        {"cx", t.det.cx},
                        {"cy", t.det.cy},
                        {"w", t.det.w},
                        {"h", t.det.h},
                        {"score", t.det.score},
                        {"class_id", t.det.class_id},
                        {"vx", t.vx},
                        {"vy", t.vy},
                        {"hits", t.hits},
                        {"misses", t.misses}};
            if (total_attrs > 0) {
                vb::Json aa = vb::Json::array();
                for (size_t k = 0; k < total_attrs; ++k) {
                    aa.push_back(attrs[i * total_attrs + k]);
                }
                tj["attrs"] = std::move(aa);
            }
            tr_arr.push_back(std::move(tj));
        }

        vb::Json res{{"seq", meta->seq},
                     {"tracks", std::move(tr_arr)},
                     {"removed", removed},
                     {"events", std::move(ev_arr)},
                     {"states", std::move(states)}};
        std::string serialized = vb::json_dump(res);
        pipe->last_result_json.swap(serialized);
        pipe->has_result = true;
        pipe->last_seq = meta->seq;
        return copy_out(pipe->last_result_json, out_json, out_cap, out_len);
    } catch (const std::exception& e) {
        if (mutating && pipe) poison_handle(pipe);
        set_err(err_buf, err_cap, e.what());
        return VB_C_ERR;
    } catch (...) {
        if (mutating && pipe) poison_handle(pipe);
        set_err(err_buf, err_cap, "internal error");
        return VB_C_ERR;
    }
}

int vb_pipe_track_removed(vb_pipe* pipe, uint32_t track_id, double t_mono_s,
                          char* out_json, size_t out_cap, size_t* out_len,
                          char* err_buf, size_t err_cap) {
    bool mutating = false;
    try {
        if (!pipe) {
            set_err(err_buf, err_cap, "pipe is null");
            return VB_C_ERR;
        }
        if (pipe->poisoned) {
            set_err(err_buf, err_cap,
                    "pipeline handle is poisoned after internal error; destroy and recreate");
            return VB_C_ERR;
        }
        if (!out_json && out_cap > 0) {
            set_err(err_buf, err_cap, "out_json is null with non-zero out_cap");
            return VB_C_ERR;
        }
        if (!std::isfinite(t_mono_s)) {
            set_err(err_buf, err_cap, "t_mono_s must be finite");
            return VB_C_ERR;
        }
        vb::Json ev_arr = vb::Json::array();
        std::vector<vb::AnalyzerEvent> evs;
        mutating = true;
        for (const auto& a : pipe->analyzers) {
            evs.clear();
            a->on_track_removed(track_id, t_mono_s, evs);
            append_events(ev_arr, pipe->last_seq, a->name(), evs);
        }
        vb::Json res{{"seq", pipe->last_seq},
                     {"track_id", track_id},
                     {"events", std::move(ev_arr)}};
        std::string serialized = vb::json_dump(res);
        pipe->last_result_json.swap(serialized);
        pipe->has_result = true;
        return copy_out(pipe->last_result_json, out_json, out_cap, out_len);
    } catch (const std::exception& e) {
        if (mutating && pipe) poison_handle(pipe);
        set_err(err_buf, err_cap, e.what());
        return VB_C_ERR;
    } catch (...) {
        if (mutating && pipe) poison_handle(pipe);
        set_err(err_buf, err_cap, "internal error");
        return VB_C_ERR;
    }
}

int vb_pipe_last_result(const vb_pipe* pipe, char* out_json, size_t out_cap,
                        size_t* out_len) {
    if (!pipe || pipe->poisoned || !pipe->has_result) {
        if (out_len) *out_len = 0;
        if (out_json && out_cap > 0) out_json[0] = '\0';
        return VB_C_ERR;
    }
    return copy_out(pipe->last_result_json, out_json, out_cap, out_len);
}

}  // extern "C"
