// Shared h264parse/h265parse setup for the hardware-decode pipelines.
#pragma once

#include <gst/gst.h>

namespace vb {

// Parameter sets that exist only out of band (RTSP SDP, MP4 codec_data) are
// emitted once by default, ahead of the first access unit. When that unit is
// not an IDR, the next IDR reaches the decoder without SPS/PPS and
// nvv4l2decoder never outputs a frame. -1 repeats them before every IDR.
inline void resend_parameter_sets_with_idr(GstElement* parser) {
    g_object_set(parser, "config-interval", -1, nullptr);
}

}  // namespace vb
