// Shared post-processing (spec BASE-1 §6.1, M1.9). Platform-agnostic;
// decoders emit model-canvas normalized Detections.
#pragma once

#include <vector>
#include <string>
#include "vb/decoder.h"

#include "vb/types.h"

namespace vb {

// Greedy NMS by descending score; class_aware = per-class suppression, where
// the members of one entry of `groups` count as the same class.
// Detection kpt slices (kpt_offset/kpt_count) are compacted along with the
// kept detections.
void nms(std::vector<Detection>& dets, std::vector<Keypoint>& kpts, float iou,
         bool class_aware, const ClassGroups& groups = {});

// YOLOX head decode. `out` is the [1, n_anchors, 5 + n_cls] output tensor
// (row-major, batch 1): rows are x1, y1, x2, y2, obj, cls[0..n_cls) in model
// canvas pixels; obj/cls are already sigmoid scores. Detections are emitted
// in model-canvas normalized units, one per anchor (best class only), with
// score = obj * max(cls) > `score`.
void yolox_decode(const float* out, int n_anchors, int n_cls, int model_w,
                  int model_h, float score, std::vector<Detection>& dets);

enum class CtcLayout : uint8_t { CT = 0, TC = 1 };
enum class Stage2Decoder : uint8_t { Ctc = 0, SlotArgmax = 1 };

std::string ctc_greedy(const TensorView& logits, CtcLayout layout,
                       const std::vector<std::string>& charset,
                       float* mean_conf, float* min_char_conf);

// Fixed-slot OCR decoder for [S, C] (CtcLayout::TC) or [C, S] (CtcLayout::CT).
// Preserves repeated adjacent characters (no CTC collapse), skips slots equal
// to pad_char (when non-empty), and reads probabilities directly when
// prob_output is true to avoid double-softmax confidence collapse.
std::string slot_argmax(const TensorView& scores, CtcLayout layout,
                        const std::vector<std::string>& charset,
                        const std::string& pad_char, bool prob_output,
                        float* mean_conf, float* min_char_conf);

}  // namespace vb
