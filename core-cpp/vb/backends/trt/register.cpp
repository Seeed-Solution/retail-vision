// TensorRT backend self-registration (BASE-1 §6.1). Kept in OBJECT library.
#include "sources/offline_source.h"
#include "trt_backend.h"
#include "trt_source.h"
#include "vb/backend.h"
namespace vb {
namespace {
std::unique_ptr<OfflineSource> make_trt_offline(const OfflineSourceSpec& s, std::string& err) {
    if (s.url.rfind("synthetic://", 0) == 0) return make_synthetic_offline_source(s, err);
    if (s.url.rfind("file://", 0) != 0) {
        err = "trt offline supports file:// or synthetic://";
        return nullptr;
    }
    return make_trt_offline_source(s, err);
}
struct Register {
    Register() {
        register_backend("trt", &make_trt_backend);
        register_offline_source("trt", &make_trt_offline);
        register_effective_preprocess("trt", &trt_effective_preprocess);
    }
};
static Register reg;
}  // namespace
}  // namespace vb
