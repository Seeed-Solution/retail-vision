// Internal factory for the built-in slot_coverage analyzer.
#pragma once

#include <memory>

#include "vb/analyzer.h"

namespace vb {
std::unique_ptr<Analyzer> make_slot_coverage_analyzer();
}  // namespace vb
