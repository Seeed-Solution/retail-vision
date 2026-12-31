// Jetson TensorRT backend (BASE-1 M2.2). No OpenCV or parking business logic.
#include "trt_backend.h"
#include "trt_runner.h"
#include "trt_stage2.h"
#include "trt_source.h"
#include "../rknn/model_sha256.h"
#include "vb/decoder.h"
#include "vb/json.h"
#include "vb/post.h"
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <fstream>
#include <cmath>
#include <limits>

namespace vb { namespace {
bool sha_ok(const std::string& s){if(s.empty())return true;if(s.size()!=64)return false;for(char c:s)if(!std::isxdigit(static_cast<unsigned char>(c)))return false;return true;}
std::string lower(std::string s){for(char&c:s)c=static_cast<char>(std::tolower(static_cast<unsigned char>(c)));return s;}
class TrtContext final : public InferenceContext {
public: TrtContext(std::shared_ptr<TrtShared> shared,std::unique_ptr<Decoder> decoder,InputSpec input):shared_(std::move(shared)),runner_(shared_),decoder_(std::move(decoder)),input_(input){}
 int infer(const FrameBuf* const* frames,size_t n,float score,float nms_th,DetectionResult* out,std::string& err) override {if(n!=1){err="trt backend max_batch is 1";return -1;} views_.clear();storage_.clear();if(!runner_.infer(*frames[0],input_,views_,storage_,out[0],err))return -1;out[0].dets.clear();out[0].kpts.clear();if(!decoder_){if(views_.size()!=1){err="trt backend requires backend.decoder for multiple outputs";return -1;}const auto&v=views_[0];if(v.dims.size()!=2){err="trt backend: YOLOX output must be rank 2 after batch";return -1;}int a=0,c=0;bool t=false;if(v.dims[1]>=6&&v.dims[1]<=200){a=v.dims[0];c=static_cast<int>(v.dims[1])-5;}else if(v.dims[0]>=6&&v.dims[0]<=200){a=v.dims[1];c=static_cast<int>(v.dims[0])-5;t=true;}if(a<=0||c<=0){err="trt backend: unexpected YOLOX output shape";return -1;}if(t){tmp_.resize(static_cast<size_t>(a)*(c+5));for(int i=0;i<a;++i)for(int j=0;j<c+5;++j)tmp_[static_cast<size_t>(i)*(c+5)+j]=v.data[static_cast<size_t>(j)*a+i];yolox_decode(tmp_.data(),a,c,shared_->model_w,shared_->model_h,score,out[0].dets);}else yolox_decode(v.data,a,c,shared_->model_w,shared_->model_h,score,out[0].dets);nms(out[0].dets,out[0].kpts,nms_th,true);}else if(!decoder_->decode(views_.data(),views_.size(),shared_->model_w,shared_->model_h,score,nms_th,out[0],err))return -1;return 0;}
private: std::shared_ptr<TrtShared> shared_; TrtRunner runner_; std::unique_ptr<Decoder> decoder_; InputSpec input_{}; std::vector<TensorView> views_; std::vector<std::vector<float>> storage_; std::vector<float> tmp_;
};
struct TrtParsedCfg { std::string model_path, want_sha, dec = "yolox", decoder_json; InputSpec in{}; int max_contexts = 1; };
bool parse_trt_config(const Json& j, TrtParsedCfg& out, std::string& err, bool check_dec = true) {
    if (!j.is_object()) { err = "trt backend config must be object"; return false; }
    if (auto mp = j.find("model_path"); mp == j.end() || !mp->is_string() || mp->get<std::string>().empty()) { err = "trt backend requires backend.model_path"; return false; }
    else out.model_path = mp->get<std::string>();
    if (auto sh = j.find("model_sha256"); sh != j.end() && !sh->is_null()) {
        if (!sh->is_string()) { err = "backend.model_sha256 must be string"; return false; }
        out.want_sha = sh->get<std::string>(); if (!sha_ok(out.want_sha)) { err = "backend.model_sha256 must be 64 hex characters"; return false; }
    }
    if (auto dj = j.find("decoder"); dj != j.end() && !dj->is_null()) {
        if (dj->is_object()) {
            if (!dj->empty()) {
                if (auto t = dj->find("type"); t != dj->end()) { if (!t->is_string()) { err = "backend.decoder.type must be string"; return false; } out.dec = t->get<std::string>(); }
                out.decoder_json = dj->dump(); if (check_dec && !make_decoder(out.decoder_json, err)) return false;
            }
        } else if (dj->is_string()) { out.dec = dj->get<std::string>(); if (out.dec != "yolox") { err = "trt backend: unsupported decoder '" + out.dec + "'"; return false; } }
        else { err = "backend.decoder must be object or string"; return false; }
    }
    out.in = InputSpec::default_for_decoder(out.dec);
    if (auto aj = j.find("align"); aj != j.end() && !aj->is_null()) {
        if (!aj->is_string()) { err = "backend.align must be center or top_left"; return false; }
        try { out.in.align = align_from_string(aj->get<std::string>()); } catch (const std::invalid_argument&) { err = "backend.align must be center or top_left"; return false; }
    }
    if (auto ij = j.find("input"); ij != j.end() && !ij->is_null()) {
        if (!ij->is_object()) { err = "backend.input must be object"; return false; }
        if (auto cj = ij->find("color_order"); cj != ij->end() && !cj->is_null()) {
            if (!cj->is_string()) { err = "backend.input.color_order must be bgr or rgb"; return false; }
            const std::string co = cj->get<std::string>();
            if (co == "rgb") out.in.color_order = ColorOrder::RGB; else if (co == "bgr") out.in.color_order = ColorOrder::BGR;
            else { err = "backend.input.color_order must be bgr or rgb"; return false; }
        }
        if (auto dvj = ij->find("divide"); dvj != ij->end() && !dvj->is_null()) {
            if (!dvj->is_number()) { err = "backend.input.divide must be number"; return false; }
            const double d = dvj->get<double>(); const float f = static_cast<float>(d);
            const double mp = (f > 0.0f) ? (255.0 / static_cast<double>(f)) : -1.0;
            if (!std::isfinite(d) || !std::isfinite(f) || !(f > 0.0f) || !std::isfinite(mp) || mp > static_cast<double>(std::numeric_limits<float>::max())) { err = "backend.input.divide must be finite positive float32"; return false; }
            out.in.divide = f;
        }
    }
    if (auto mc = j.find("max_contexts"); mc != j.end() && !mc->is_null()) {
        if (!mc->is_number_integer() || (mc->is_number_unsigned() && mc->get<uint64_t>() > 2)) { err = "trt backend max_contexts must be 1..2"; return false; }
        const int64_t v = mc->is_number_unsigned() ? static_cast<int64_t>(mc->get<uint64_t>()) : mc->get<int64_t>();
        if (v < 1 || v > 2) { err = "trt backend max_contexts must be 1..2"; return false; }
        out.max_contexts = static_cast<int>(v);
    }
    return true;
}

class TrtBackend final : public Backend {
public: explicit TrtBackend(const std::string& text,std::string& err){Json j;try{j=text.empty()?Json::object():json_parse(text);}catch(const std::exception&e){err=std::string("trt backend json: ")+e.what();return;}TrtParsedCfg pc;if(!parse_trt_config(j,pc,err,false))return;path_=pc.model_path;std::ifstream f(path_,std::ios::binary);std::vector<uint8_t>b((std::istreambuf_iterator<char>(f)),{});if(b.empty()){err="trt backend: model file is empty or unreadable";return;}sha_=rknn_detail::sha256_hex(b);if(!pc.want_sha.empty()&&lower(sha_)!=lower(pc.want_sha)){err="model sha256 mismatch: expected "+pc.want_sha+", got "+sha_;return;}shared_=load_trt_engine(path_,err);if(!shared_)return;decoder_json_=pc.decoder_json;input_=pc.in;max_contexts_=pc.max_contexts;ok_=true;}
 bool ok()const{return ok_;}const char*name()const override{return "trt";}Caps caps()const override{Caps c;c.max_contexts=max_contexts_;c.max_batch=1;c.exclusive_device=false;return c;}std::pair<int,int>model_hw()const override{return{shared_->model_w,shared_->model_h};}std::string model_sha256()const override{return sha_;}
 std::unique_ptr<FrameSource>create_source(const StreamSpec&s,std::string&err)override{return make_trt_source(s,err);}std::unique_ptr<InferenceContext>create_context(int i,std::string&err)override{if(i<0||i>=max_contexts_){err="trt backend: context index outside configured range";return nullptr;}std::unique_ptr<Decoder>d;if(!decoder_json_.empty()){d=make_decoder(decoder_json_,err);if(!d)return nullptr;}return std::make_unique<TrtContext>(shared_,std::move(d),input_);}std::unique_ptr<Stage2Context>create_stage2(const Stage2Spec&s,std::string&err)override{auto m=load_trt_stage2_model(s,err);return m?make_trt_stage2_context(m,s,err):nullptr;}
private:std::string path_,sha_,decoder_json_;std::shared_ptr<TrtShared>shared_;InputSpec input_{};int max_contexts_=1;bool ok_=false;
};
}
std::unique_ptr<Backend>make_trt_backend(const std::string&j,std::string&e){e.clear();auto b=std::make_unique<TrtBackend>(j,e);if(!e.empty()||!b->ok())return nullptr;return b;}
bool trt_effective_preprocess(const std::string& text, EffectivePreprocess& out, std::string& err) {
    try {
        TrtParsedCfg pc;
        const Json j = text.empty() ? Json::object() : json_parse(text);
        if (!parse_trt_config(j, pc, err, true)) return false;
        out = EffectivePreprocess{};
        out.color_order = (pc.in.color_order == ColorOrder::RGB) ? "rgb" : "bgr";
        out.divide = static_cast<double>(pc.in.divide);
        out.align = (pc.in.align == Align::TopLeft) ? "top_left" : "center";
        out.pad_value = 114;
        out.decoder_type = pc.dec;
        return true;
    } catch (const std::exception& e) {
        err = std::string("trt backend json: ") + e.what();
        return false;
    }
}
}
