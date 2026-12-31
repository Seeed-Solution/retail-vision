#pragma once
#include <memory>
#include <string>
#include "sources/offline_source.h"
#include "vb/backend.h"
namespace vb {
std::unique_ptr<FrameSource> make_trt_source(const StreamSpec&, std::string&);
std::unique_ptr<OfflineSource> make_trt_offline_source(const OfflineSourceSpec&, std::string&);
}
