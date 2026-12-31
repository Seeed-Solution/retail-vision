// CPU backend self-registration (spec BASE-1 §6.1): a static object calls
// register_backend() at load time; core code never branches on names.
#include "cpu_backend.h"
#include "sources/offline_source.h"
#include "vb/backend.h"

namespace vb {

bool cpu_effective_preprocess(const std::string& backend_json,
                              EffectivePreprocess& out, std::string& err);

namespace {
struct CpuBackendRegister {
    CpuBackendRegister() {
        register_backend("cpu", &make_cpu_backend);
        register_effective_preprocess("cpu", &cpu_effective_preprocess);
    }
};
static CpuBackendRegister g_register;

}  // namespace

}  // namespace vb
