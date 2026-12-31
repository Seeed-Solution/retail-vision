// Shared double-precision letterbox inverse geometry (M0-PR2).
#pragma once
#include "vb/types.h"
namespace vb {
struct InvGeom {
    double src_w, src_h, model_w, model_h, scale, pad_x, pad_y;
    explicit InvGeom(const LetterboxGeom& g)
        : src_w(g.src_w), src_h(g.src_h), model_w(g.model_w), model_h(g.model_h),
          scale(g.scale), pad_x(g.pad_x), pad_y(g.pad_y) {}
    double x(double mx) const { return ((mx * model_w - pad_x) / scale) / src_w; }
    double y(double my) const { return ((my * model_h - pad_y) / scale) / src_h; }
    double w(double mw) const { return mw * model_w / (scale * src_w); }
    double h(double mh) const { return mh * model_h / (scale * src_h); }
};
}  // namespace vb
