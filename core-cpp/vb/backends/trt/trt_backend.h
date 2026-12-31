#pragma once
#include <memory>
#include <string>
#include "sources/offline_source.h"
#include "vb/backend.h"
namespace vb {
std::unique_ptr<Backend> make_trt_backend(const std::string&, std::string&);
bool trt_effective_preprocess(const std::string&, EffectivePreprocess&, std::string&);
}
