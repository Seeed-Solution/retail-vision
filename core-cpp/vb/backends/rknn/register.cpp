// RK3576 / RK3588 backend self-registration (spec BASE-1 §6.1): a static object
// calls register_backend() at load time; core code never branches on names.
#include "mpp_source.h"
#include "rknn_backend.h"
#include "sources/offline_source.h"
#include "vb/backend.h"

namespace vb {

namespace {
std::unique_ptr<OfflineSource> make_rknn_offline(const OfflineSourceSpec& s, std::string& err) {
    if (s.url.rfind("synthetic://", 0) == 0) return make_synthetic_offline_source(s, err);
    if (s.url.rfind("file://", 0) != 0) {
        err = "rknn offline supports file:// or synthetic://";
        return nullptr;
    }
    return make_mpp_offline_source(s, err);
}

struct RknnBackendRegister {
    RknnBackendRegister() {
        register_backend("rknn", &make_rknn_backend);
        register_offline_source("rknn", &make_rknn_offline);
        register_effective_preprocess("rknn", &rknn_effective_preprocess);
    }
};
static RknnBackendRegister g_register;

}  // namespace

}  // namespace vb
