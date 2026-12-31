// Hailo backend self-registration (spec BASE-1 §6.1): a static object calls
// register_backend() at load time; core code never branches on names.
#include "hailo_backend.h"
#include "hailo_source.h"
#include "sources/offline_source.h"
#include "vb/backend.h"

namespace vb {

namespace {
std::unique_ptr<OfflineSource> make_hailo_offline(const OfflineSourceSpec& s, std::string& err) {
    if (s.url.rfind("synthetic://", 0) == 0) return make_synthetic_offline_source(s, err);
    if (s.url.rfind("file://", 0) != 0) {
        err = "hailo offline supports file:// or synthetic://";
        return nullptr;
    }
#if defined(VB_WITH_GST)
    return make_hailo_offline_source(s, err);
#else
    err = "hailo offline file:// requires VB_WITH_GST=ON";
    return nullptr;
#endif
}

struct HailoBackendRegister {
    HailoBackendRegister() {
        register_backend("hailo", &make_hailo_backend);
        register_offline_source("hailo", &make_hailo_offline);
        register_effective_preprocess("hailo", &hailo_effective_preprocess);
    }
};
static HailoBackendRegister g_register;

}  // namespace

}  // namespace vb
