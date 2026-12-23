// Internal factory for the built-in temporal_debounce analyzer.
#pragma once

#include <memory>

#include "vb/analyzer.h"

namespace vb {
std::unique_ptr<Analyzer> make_temporal_debounce_analyzer();
}  // namespace vb
