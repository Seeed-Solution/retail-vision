// Out-of-band parameter sets (RTSP SDP, MP4 codec_data) on hardware-decode paths.
//   1. The real Jetson and Rockchip RTSP builders, H.264 and H.265, configure the
//      parser with config-interval=-1. Stand-in decoder elements record it.
//   2. Real H.264/H.265 streams joined mid-GOP, with parameter sets only in
//      codec_data, go through the production demux callbacks (file:// bridge and
//      offline). Every IDR must carry its parameter sets; the same run with
//      config-interval=0 must not, which proves the check catches a regression.
//   3. A stream that already has in-band parameter sets does not get duplicates.
#include <gst/app/gstappsink.h>
#include <gst/app/gstappsrc.h>
#include <gst/gst.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "check.h"
#include "mpp_source.h"
#include "sources/demux_bridge_gst.h"
#include "sources/gst_offline_util.h"
#include "trt_source.h"

namespace {

// ---- 1. RTSP builders against stand-in decoder elements ----

std::string g_parser;
int g_interval = 0;

struct FakeDecoder { GstElement parent; };
struct FakeDecoderClass { GstElementClass parent_class; };
G_DEFINE_TYPE(FakeDecoder, fake_decoder, GST_TYPE_ELEMENT)

GstStaticPadTemplate g_sink_tmpl =
    GST_STATIC_PAD_TEMPLATE("sink", GST_PAD_SINK, GST_PAD_ALWAYS, GST_STATIC_CAPS_ANY);
GstStaticPadTemplate g_src_tmpl =
    GST_STATIC_PAD_TEMPLATE("src", GST_PAD_SRC, GST_PAD_ALWAYS, GST_STATIC_CAPS_ANY);

// Reads the parser linked upstream as the built pipeline starts.
GstStateChangeReturn fake_decoder_change_state(GstElement* el, GstStateChange tr) {
    if (tr == GST_STATE_CHANGE_NULL_TO_READY) {
        GstPad* sink = gst_element_get_static_pad(el, "sink");
        GstPad* peer = gst_pad_get_peer(sink);
        GstElement* up = peer ? gst_pad_get_parent_element(peer) : nullptr;
        if (up && g_object_class_find_property(G_OBJECT_GET_CLASS(up), "config-interval")) {
            g_parser = GST_OBJECT_NAME(gst_element_get_factory(up));
            g_object_get(up, "config-interval", &g_interval, nullptr);
        }
        if (up) gst_object_unref(up);
        if (peer) gst_object_unref(peer);
        gst_object_unref(sink);
    }
    return GST_ELEMENT_CLASS(fake_decoder_parent_class)->change_state(el, tr);
}

void fake_decoder_class_init(FakeDecoderClass* klass) {
    auto* go = G_OBJECT_CLASS(klass);
    auto* ge = GST_ELEMENT_CLASS(klass);
    // The mppvideodec properties set by the Rockchip source.
    go->set_property = [](GObject*, guint, const GValue*, GParamSpec*) {};
    const auto flags = static_cast<GParamFlags>(G_PARAM_WRITABLE | G_PARAM_STATIC_STRINGS);
    g_object_class_install_property(go, 1, g_param_spec_boolean("fast-mode", "", "", FALSE, flags));
    g_object_class_install_property(go, 2, g_param_spec_int("format", "", "", 0, 100, 0, flags));
    g_object_class_install_property(go, 3, g_param_spec_boolean("dma-feature", "", "", FALSE, flags));
    gst_element_class_set_static_metadata(ge, "fake decoder", "Decoder/Video", "test", "test");
    gst_element_class_add_static_pad_template(ge, &g_sink_tmpl);
    gst_element_class_add_static_pad_template(ge, &g_src_tmpl);
    ge->change_state = fake_decoder_change_state;
}

void fake_decoder_init(FakeDecoder* self) {
    gst_element_add_pad(GST_ELEMENT(self), gst_pad_new_from_static_template(&g_sink_tmpl, "sink"));
    gst_element_add_pad(GST_ELEMENT(self), gst_pad_new_from_static_template(&g_src_tmpl, "src"));
}

void test_rtsp_builders() {
    for (const char* name : {"nvv4l2decoder", "nvvidconv", "mppvideodec"})
        CHECK(gst_element_register(nullptr, name, GST_RANK_NONE, fake_decoder_get_type()));
    using Maker = std::unique_ptr<vb::FrameSource> (*)(const vb::StreamSpec&, std::string&);
    const std::pair<const char*, Maker> makers[] = {{"trt", vb::make_trt_source},
                                                    {"rknn", vb::make_mpp_source}};
    for (auto [name, make] : makers) {
        for (const std::string codec : {"h264", "h265"}) {
            vb::StreamSpec spec;
            spec.url = "rtsp://127.0.0.1:9/none";  // refused: the pipeline is built, not fed
            spec.options_json = "{\"codec\":\"" + codec + "\"}";
            std::string err;
            auto src = make(spec, err);
            CHECK(src != nullptr);
            g_parser.clear();
            g_interval = 0;
            CHECK(!src->open_until(vb::steady_now_s() + 1.0, err, nullptr));
            src->shutdown();
            CHECK_STREQ(g_parser, codec + "parse");
            CHECK(g_interval == -1);
            std::printf("gst_parser_config: %s rtsp %s config-interval=-1 OK\n", name, codec.c_str());
        }
    }
}

// ---- 2/3. Real streams through the production callbacks ----

struct Codec {
    const char* name;
    const char* ffmpeg;
    const char* caps;
    std::vector<int> param_sets;
    int nal_type(guint8 b) const { return name[3] == '4' ? b & 0x1f : (b >> 1) & 0x3f; }
    bool is_idr(int t) const { return name[3] == '4' ? t == 5 : t == 19 || t == 20; }
};

const Codec kCodecs[] = {
    {"h264", "-c:v libx264 -x264-params keyint=5:min-keyint=5:scenecut=0:bframes=0",
     "video/x-h264", {7, 8}},
    {"h265",
     "-c:v libx265 -tag:v hvc1 -x265-params "
     "keyint=5:min-keyint=5:scenecut=0:bframes=0:open-gop=0:log-level=error",
     "video/x-h265", {32, 33, 34}},
};

struct Stream {
    GstCaps* caps = nullptr;
    std::vector<GstBuffer*> units;
    ~Stream() {
        for (GstBuffer* b : units) gst_buffer_unref(b);
        if (caps) gst_caps_unref(caps);
    }
};

void drain(GstElement* pipeline, GstElement* sink, Stream& out) {
    while (GstSample* s = gst_app_sink_try_pull_sample(GST_APP_SINK(sink), 10 * GST_SECOND)) {
        if (!out.caps) out.caps = gst_caps_ref(gst_sample_get_caps(s));
        out.units.push_back(gst_buffer_ref(gst_sample_get_buffer(s)));
        gst_sample_unref(s);
    }
    std::string err;
    bool eos = false;
    vb::poll_gst_bus(pipeline, err, eos);
    if (!err.empty()) std::fprintf(stderr, "pipeline error: %s\n", err.c_str());
    CHECK(err.empty());
    CHECK(gst_app_sink_is_eos(GST_APP_SINK(sink)));
}

// 15 access units with an IDR at 0, 5 and 10. extra is inserted after qtdemux.
void load_mp4(const Codec& c, const std::string& path, const std::string& extra, Stream& out) {
    GstElement* pl = gst_parse_launch(("filesrc location=" + path + " ! qtdemux ! " + extra +
                                       "appsink name=sink sync=false").c_str(), nullptr);
    CHECK(pl != nullptr);
    GstElement* sink = gst_bin_get_by_name(GST_BIN(pl), "sink");
    gst_element_set_state(pl, GST_STATE_PLAYING);
    drain(pl, sink, out);
    gst_element_set_state(pl, GST_STATE_NULL);
    gst_object_unref(sink);
    gst_object_unref(pl);
    CHECK(out.units.size() == 15);
    CHECK(gst_structure_has_name(gst_caps_get_structure(out.caps, 0), c.caps));
}

std::vector<int> nal_types(const Codec& c, GstBuffer* buf) {
    GstMapInfo m;
    CHECK(gst_buffer_map(buf, &m, GST_MAP_READ));
    std::vector<int> types;
    for (gsize i = 0; i + 3 < m.size; ++i)
        if (m.data[i] == 0 && m.data[i + 1] == 0 && m.data[i + 2] == 1)
            types.push_back(c.nal_type(m.data[i + 3]));
    gst_buffer_unmap(buf, &m);
    return types;
}

enum class Path { FileBridge, Offline };

// Feeds `in` from access unit `first` through the parser the production pad-added
// callback creates, and returns the byte-stream the decoder would receive.
void run_path(const Codec& c, Path path, const Stream& in, size_t first, bool negative_control,
              Stream& out) {
    GstElement* pl = gst_pipeline_new(nullptr);
    GstElement* src = gst_element_factory_make("appsrc", nullptr);
    GstElement* demux = gst_element_factory_make("identity", nullptr);
    GstElement* dec = gst_element_factory_make("capsfilter", nullptr);
    GstElement* sink = gst_element_factory_make("appsink", nullptr);
    CHECK(pl && src && demux && dec && sink);
    GstCaps* bs = gst_caps_new_simple(c.caps, "stream-format", G_TYPE_STRING, "byte-stream",
                                      "alignment", G_TYPE_STRING, "au", nullptr);
    g_object_set(dec, "caps", bs, nullptr);
    gst_caps_unref(bs);
    g_object_set(src, "caps", in.caps, "format", GST_FORMAT_TIME, nullptr);
    g_object_set(sink, "sync", FALSE, nullptr);
    gst_bin_add_many(GST_BIN(pl), src, demux, dec, sink, nullptr);
    CHECK(gst_element_link(src, demux) && gst_element_link(dec, sink));

    // A demuxer announces its pad with caps already set.
    GstPad* pad = gst_element_get_static_pad(demux, "src");
    gst_pad_set_active(pad, TRUE);
    gst_pad_set_caps(pad, in.caps);
    if (path == Path::FileBridge) {
        vb::DemuxSignalClosure cl;
        cl.bridge = std::make_shared<vb::DemuxBridgeCore>();
        cl.bridge->pipeline_ptr = pl;
        cl.bridge->decoder_ptr = dec;
        vb::on_gst_demux_pad_added(demux, pad, &cl);
        CHECK(cl.bridge->state == vb::TrackSelectState::Linked);
    } else {
        auto st = std::make_shared<vb::PadState>();
        st->pipeline = pl;
        st->video_target = dec;
        vb::gst_offline_pad_added_hw_parse(demux, pad, &st);
        CHECK(st->video_linked);
    }
    gst_pad_set_active(pad, FALSE);
    GstPad* peer = gst_pad_get_peer(pad);
    GstElement* parser = gst_pad_get_parent_element(peer);
    gint interval = 0;
    g_object_get(parser, "config-interval", &interval, nullptr);
    CHECK(interval == -1);
    if (negative_control) g_object_set(parser, "config-interval", 0, nullptr);
    gst_object_unref(parser);
    gst_object_unref(peer);
    gst_object_unref(pad);

    CHECK(gst_element_set_state(pl, GST_STATE_PLAYING) != GST_STATE_CHANGE_FAILURE);
    for (size_t i = first; i < in.units.size(); ++i)
        CHECK(gst_app_src_push_buffer(GST_APP_SRC(src), gst_buffer_copy_deep(in.units[i])) ==
              GST_FLOW_OK);
    gst_app_src_end_of_stream(GST_APP_SRC(src));
    drain(pl, sink, out);
    gst_element_set_state(pl, GST_STATE_NULL);
    gst_object_unref(pl);
    CHECK(out.units.size() == in.units.size() - first);
}

// Parameter-set NALs in front of the IDR slice, for each IDR access unit.
std::vector<std::vector<int>> sets_before_idr(const Codec& c, const Stream& s) {
    std::vector<std::vector<int>> result;
    for (GstBuffer* b : s.units) {
        const auto types = nal_types(c, b);
        const auto idr = std::find_if(types.begin(), types.end(), [&](int t) { return c.is_idr(t); });
        if (idr == types.end()) continue;
        std::vector<int> sets;
        std::copy_if(types.begin(), idr, std::back_inserter(sets), [&](int t) {
            return std::count(c.param_sets.begin(), c.param_sets.end(), t) > 0;
        });
        result.push_back(sets);
    }
    return result;
}

void test_streams(const std::string& dir) {
    for (const Codec& c : kCodecs) {
        const std::string mp4 = dir + "/" + c.name + ".mp4";
        CHECK(std::system(("ffmpeg -y -loglevel error -f lavfi -i testsrc2=d=1.5:s=160x120:r=10 " +
                           std::string(c.ffmpeg) + " -pix_fmt yuv420p " + mp4).c_str()) == 0);
        Stream oob, inband;
        load_mp4(c, mp4, "", oob);
        load_mp4(c, mp4, std::string(c.name) + "parse config-interval=-1 ! " + c.caps +
                             ",stream-format=byte-stream,alignment=au ! ", inband);
        CHECK(gst_structure_has_field(gst_caps_get_structure(oob.caps, 0), "codec_data"));

        for (Path path : {Path::FileBridge, Path::Offline}) {
            const char* label = path == Path::FileBridge ? "file bridge" : "offline";
            // Starting at unit 2 makes a P frame the first access unit.
            Stream fixed, control, repeated;
            run_path(c, path, oob, 2, false, fixed);
            CHECK(sets_before_idr(c, fixed) ==
                  std::vector<std::vector<int>>(2, c.param_sets));

            run_path(c, path, oob, 2, true, control);
            // GStreamer 1.28 holds the one-time H.264 sets back until the first IDR,
            // so only the second IDR is bare on every version.
            const auto bare = sets_before_idr(c, control);
            CHECK(bare.size() == 2 && bare.back().empty());

            run_path(c, path, inband, 0, false, repeated);
            CHECK(sets_before_idr(c, repeated) ==
                  std::vector<std::vector<int>>(3, c.param_sets));
            std::printf("gst_parser_config: %s %s sets before every IDR, "
                        "none with config-interval=0, in-band not duplicated OK\n", label, c.name);
        }
        std::remove(mp4.c_str());
    }
}

}  // namespace

int main() {
    gst_init(nullptr, nullptr);
    test_rtsp_builders();
    char dir[] = "/tmp/vb_parser_XXXXXX";
    CHECK(::mkdtemp(dir) != nullptr);
    test_streams(dir);
    ::rmdir(dir);
    std::printf("test_gst_parser_config: all checks passed\n");
    return 0;
}
