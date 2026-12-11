// gst_camera.cpp -- see gst_camera.hpp; sysid_logger.CameraCapture, method for method.
#include "gst_camera.hpp"

#include <gst/app/gstappsink.h>
#include <gst/gst.h>
#include <gst/video/video.h>
#include <opencv2/imgproc.hpp>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <stdexcept>

namespace cam {

namespace {

const char* DEFAULT_PIPELINE =
    "nvarguscamerasrc sensor-id={sensor_id} {argus_props} ! "
    "video/x-raw(memory:NVMM),width={width},height={height},framerate={fps}/1,format=NV12 ! "
    "identity name=stamp silent=true ! "
    "nvvidconv flip-method={flip} ! video/x-raw(memory:NVMM),format=NV12 ! "
    "nvv4l2h264enc bitrate={bitrate_bps} insert-sps-pps=true iframeinterval={fps} idrinterval={fps} ! "
    "h264parse config-interval=-1 ! video/x-h264,stream-format=byte-stream,alignment=au ! "
    "appsink name=sink emit-signals=true sync=false max-buffers=16 drop=false";
const char* TEST_PIPELINE_H264 =
    "videotestsrc is-live=true pattern=ball ! "
    "video/x-raw,format=I420,width={width},height={height},framerate={fps}/1 ! "
    "identity name=stamp silent=true ! "
    "x264enc key-int-max={fps} tune=zerolatency speed-preset=ultrafast bitrate={bitrate_kbps} ! "
    "h264parse config-interval=-1 ! video/x-h264,stream-format=byte-stream,alignment=au ! "
    "appsink name=sink emit-signals=true sync=false max-buffers=16 drop=false";
const char* TEST_PIPELINE_JPEG =
    "videotestsrc is-live=true pattern=ball ! "
    "video/x-raw,format=I420,width={width},height={height},framerate={fps}/1 ! "
    "identity name=stamp silent=true ! jpegenc ! "
    "appsink name=sink emit-signals=true sync=false max-buffers=16 drop=false";
const char* STAMP = "identity name=stamp silent=true ! ";

double mono_s() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
}

int64_t clock_ns(clockid_t id) {
    timespec ts;
    clock_gettime(id, &ts);
    return static_cast<int64_t>(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
}

void replace_all(std::string& s, const std::string& key, const std::string& value) {
    for (size_t at = s.find(key); at != std::string::npos; at = s.find(key, at + value.size())) s.replace(at, key.size(), value);
}

void on_handoff(GstElement*, GstBuffer* buf, gpointer self) { static_cast<GstCamera*>(self)->handle_frame(buf); }

GstFlowReturn on_tap_sample(GstElement* sink, gpointer self) {
    static_cast<GstCamera*>(self)->handle_tap(sink);
    return GST_FLOW_OK;
}

GstFlowReturn on_new_sample(GstElement* sink, gpointer self) {
    static_cast<GstCamera*>(self)->handle_sample(sink);
    return GST_FLOW_OK;
}

}  // namespace

void gst_init_once() {
    static std::once_flag once;
    std::call_once(once, [] { gst_init(nullptr, nullptr); });
}

std::string GstCamera::with_tap(const std::string& tmpl, int tap_width, int tap_height, bool test_source) {
    size_t at = tmpl.find(STAMP);
    if (at == std::string::npos)
        throw std::runtime_error("camera tap: the pipeline has no `identity name=stamp` to tee after");
    std::string conv = test_source ? "videoconvert ! videoscale ! video/x-raw,format=BGRx"
                                   : "nvvidconv flip-method={flip} ! video/x-raw,format=BGRx";
    std::string scale = tap_width > 0 ? ",width=" + std::to_string(tap_width) + ",height=" + std::to_string(tap_height) : "";
    std::string branch = " split. ! queue leaky=downstream max-size-buffers=1 ! " + conv + scale +
                         " ! appsink name=tap emit-signals=true sync=false max-buffers=1 drop=true";
    std::string out = tmpl;
    out.replace(at, std::strlen(STAMP), std::string(STAMP) + "tee name=split ! queue max-size-buffers=4 ! ");
    return out + branch;
}

GstCamera::GstCamera(const CameraConfig& cfg) {
    gst_init_once();
    std::string tmpl = cfg.pipeline;
    if (tmpl.empty()) {
        if (cfg.test_source) {
            GstElementFactory* f = gst_element_factory_find("x264enc");
            tmpl = f ? TEST_PIPELINE_H264 : TEST_PIPELINE_JPEG;
            if (f) gst_object_unref(f);
        } else {
            tmpl = DEFAULT_PIPELINE;
        }
    }
    if (cfg.tap) {
        int tw = cfg.tap_width;
        int th = tw > 0 ? static_cast<int>(std::nearbyint(tw * cfg.height / static_cast<double>(cfg.width))) : 0;
        tmpl = with_tap(tmpl, tw, th, cfg.test_source);
    }
    replace_all(tmpl, "{sensor_id}", std::to_string(cfg.sensor_id));
    replace_all(tmpl, "{width}", std::to_string(cfg.width));
    replace_all(tmpl, "{height}", std::to_string(cfg.height));
    replace_all(tmpl, "{fps}", std::to_string(cfg.fps));
    replace_all(tmpl, "{bitrate_bps}", std::to_string(cfg.bitrate_kbps * 1000));
    replace_all(tmpl, "{bitrate_kbps}", std::to_string(cfg.bitrate_kbps));
    replace_all(tmpl, "{flip}", std::to_string(cfg.flip));
    replace_all(tmpl, "{argus_props}", cfg.argus_props);
    desc_ = tmpl;

    GError* err = nullptr;
    pipeline_ = gst_parse_launch(desc_.c_str(), &err);
    if (pipeline_ == nullptr || err != nullptr) {
        // any parse error refuses the pipeline (Gst.parse_launch raises on it): the C call hands
        // back what it could build of a pipeline with an element missing
        std::string what = err ? err->message : "gst_parse_launch failed";
        if (err) g_error_free(err);
        if (pipeline_) gst_object_unref(pipeline_);
        pipeline_ = nullptr;
        throw std::runtime_error(what);
    }
    GstElement* stamp = gst_bin_get_by_name(GST_BIN(pipeline_), "stamp");
    GstElement* sink = gst_bin_get_by_name(GST_BIN(pipeline_), "sink");
    if (stamp == nullptr || sink == nullptr) {
        if (stamp) gst_object_unref(stamp);
        if (sink) gst_object_unref(sink);
        gst_object_unref(pipeline_);
        pipeline_ = nullptr;
        throw std::runtime_error("camera pipeline must contain `identity name=stamp` right after the "
                                 "source and end in `appsink name=sink emit-signals=true`");
    }
    g_signal_connect(stamp, "handoff", G_CALLBACK(on_handoff), this);
    g_signal_connect(sink, "new-sample", G_CALLBACK(on_new_sample), this);
    gst_object_unref(stamp);
    gst_object_unref(sink);
    GstElement* tap = gst_bin_get_by_name(GST_BIN(pipeline_), "tap");
    if (tap != nullptr) {
        g_signal_connect(tap, "new-sample", G_CALLBACK(on_tap_sample), this);
        gst_object_unref(tap);
    }
    GstClock* clk = gst_system_clock_obtain();           // CLOCK_MONOTONIC; not whatever clock an element offers
    gst_pipeline_use_clock(GST_PIPELINE(pipeline_), clk);
    gst_object_unref(clk);
    bus_ = gst_element_get_bus(pipeline_);
}

GstCamera::~GstCamera() {
    if (pipeline_ != nullptr) {
        gst_element_set_state(pipeline_, GST_STATE_NULL);
        if (bus_) gst_object_unref(bus_);
        gst_object_unref(pipeline_);
    }
}

void GstCamera::event(const std::string& kind, const std::string& detail) {
    if (on_event) on_event(kind, detail);
}

void GstCamera::halt() {
    gst_element_set_state(pipeline_, GST_STATE_NULL);    // returns with the streaming threads stopped, and the bus empty
    std::lock_guard<std::mutex> lk(mu_);
    base_ = 0;
}

bool GstCamera::read_base() {
    if (!base_) {
        base_ = static_cast<int64_t>(gst_element_get_base_time(pipeline_));
        if (!first_base_) first_base_ = base_;
    }
    return base_ != 0;
}

void GstCamera::start() {
    int64_t resumed_at, unencoded;
    {
        std::lock_guard<std::mutex> lk(mu_);
        resumed_at = frames_;
        unencoded = frames_ - encoded_;                  // a restart: what the old stream's encoder still held
        encoded_ = frames_;
    }
    {
        std::lock_guard<std::mutex> lk(tap_mu_);
        tap_.reset();
    }
    if (gst_element_set_state(pipeline_, GST_STATE_PLAYING) == GST_STATE_CHANGE_FAILURE) {
        poll_bus();                                      // the element's own words, as events
        halt();
        throw std::runtime_error("camera pipeline failed to start; run it under gst-launch-1.0 to see why:\n  " + desc_);
    }
    if (gst_element_get_state(pipeline_, nullptr, nullptr, 5 * GST_SECOND) != GST_STATE_CHANGE_SUCCESS) {
        poll_bus();
        halt();
        throw std::runtime_error("camera pipeline did not reach PLAYING within 5 s "
                                 "(camera busy? only one client gets Argus)");
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        read_base();
    }
    GstClock* clk = gst_element_get_clock(pipeline_);
    if (clk != nullptr) {
        int64_t gst_now = static_cast<int64_t>(gst_clock_get_time(clk));
        gst_object_unref(clk);
        int64_t d_mono = std::llabs(gst_now - clock_ns(CLOCK_MONOTONIC));
        int64_t d_real = std::llabs(gst_now - clock_ns(CLOCK_REALTIME));
        if (std::min(d_mono, d_real) > 1000000000LL) clock_domain_ = "custom";
        else clock_domain_ = d_mono < d_real ? "monotonic" : "realtime";
    }
    if (clock_domain_ != "monotonic") {
        halt();
        throw std::runtime_error("camera pipeline clock is " + clock_domain_ +
                                 ", not monotonic: the pictures' times would not be on the FC log's clock");
    }
    running_ = true;
    event("camera_started", "clock=" + clock_domain_ + " base_ns=" + std::to_string(first_base_) +
                                (resumed_at ? " from frame " + std::to_string(resumed_at) + " on, the last " +
                                                  std::to_string(unencoded) + " before it not encoded"
                                            : ""));
}

void GstCamera::stop() {
    running_ = false;
    halt();
    event("camera_stopped", std::to_string(frames_) + " frames");
}

std::optional<double> GstCamera::t_mono_of_pts(int64_t pts) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!first_base_) return std::nullopt;
    return static_cast<double>(first_base_ + pts) / 1e9;
}

std::string GstCamera::encoded_caps() const {
    std::lock_guard<std::mutex> lk(mu_);
    return caps_;
}

void GstCamera::handle_frame(GstBuffer* buf) {
    double t_cb = mono_s();
    if (!GST_BUFFER_PTS_IS_VALID(buf)) {
        ++no_pts_;
        return;
    }
    int64_t pts = static_cast<int64_t>(GST_BUFFER_PTS(buf));
    FrameRecord r;
    {
        std::lock_guard<std::mutex> lk(mu_);
        // Frames can flow before start() has returned from get_state(); the base time is
        // valid as soon as the pipeline is PLAYING, so read it here.
        if (!read_base()) {
            ++no_pts_;
            return;
        }
        pts += base_ - first_base_;                      // on the first start's base time
        r.t_mono = static_cast<double>(first_base_ + pts) / 1e9;
        r.dt_ms = prev_pts_ ? static_cast<double>(pts - *prev_pts_) / 1e6 : 0.0;
        prev_pts_ = pts;
        r.frame = frames_;
        pts_by_frame_[r.frame] = pts;
        while (pts_by_frame_.size() > 240) pts_by_frame_.erase(pts_by_frame_.begin());
    }
    r.pts_ns = pts;
    r.t_handoff = t_cb;
    r.latency_ms = (t_cb - r.t_mono) * 1e3;
    if (on_frame) on_frame(r);
    std::lock_guard<std::mutex> lk(mu_);
    ++frames_;
}

void GstCamera::handle_tap(GstElement* sink) {
    // The raw branch: keep only the newest frame; a consumer that is slower than the camera
    // sees the latest picture, never a backlog.
    GstSample* sample = gst_app_sink_pull_sample(GST_APP_SINK(sink));
    if (sample == nullptr) return;
    GstBuffer* buf = gst_sample_get_buffer(sample);
    GstCaps* caps = gst_sample_get_caps(sample);
    int w = 0, h = 0;
    if (caps != nullptr && gst_caps_get_size(caps) > 0) {
        const GstStructure* st = gst_caps_get_structure(caps, 0);
        gst_structure_get_int(st, "width", &w);
        gst_structure_get_int(st, "height", &h);
    }
    GstMapInfo info;
    if (buf == nullptr || w <= 0 || h <= 0 || !gst_buffer_map(buf, &info, GST_MAP_READ)) {
        gst_sample_unref(sample);
        return;
    }
    // the row length the buffer states; one that states none is divided into its rows, as flown
    const GstVideoMeta* vm = gst_buffer_get_video_meta(buf);
    const size_t stride = vm ? static_cast<size_t>(vm->stride[0]) : info.size / static_cast<size_t>(h);
    const size_t row = 4 * static_cast<size_t>(w), offset = vm ? vm->offset[0] : 0;
    tap_stride_ = static_cast<int>(stride);
    if (stride < row || offset + stride * static_cast<size_t>(h - 1) + row > info.size) {
        if (!tap_short_)
            event("camera_warning", "tap pictures dropped: " + std::to_string(info.size) + " bytes, rows of " + std::to_string(stride) +
                                        ", are no " + std::to_string(w) + "x" + std::to_string(h) + " BGRx picture");
        tap_short_ = true;
        gst_buffer_unmap(buf, &info);
        gst_sample_unref(sample);
        return;
    }
    cv::Mat img(h, w, CV_8UC3);
    // NEON-vectorized BGRx -> BGR strip (replaces scalar loop; respects GstVideoMeta offset and row stride)
    cv::cvtColor(cv::Mat(h, w, CV_8UC4, info.data + offset, stride), img, cv::COLOR_BGRA2BGR);
    gst_buffer_unmap(buf, &info);
    bool has_pts = GST_BUFFER_PTS_IS_VALID(buf);
    int64_t pts = has_pts ? static_cast<int64_t>(GST_BUFFER_PTS(buf)) : -1;
    gst_sample_unref(sample);
    Image im;
    im.stamp = mono_s();
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (has_pts && read_base()) {
            im.pts_ns = pts + base_ - first_base_;
            im.stamp = static_cast<double>(base_ + pts) / 1e9;
        }
    }
    im.width = w;
    im.height = h;
    im.data = img;
    {
        std::lock_guard<std::mutex> lk(tap_mu_);
        if (tap_) ++tap_dropped_;
        tap_ = std::move(im);
        ++tapped_;
    }
    tap_cv_.notify_one();
}

bool GstCamera::take(Image& out, double timeout_s) {
    std::unique_lock<std::mutex> lk(tap_mu_);
    if (!tap_) tap_cv_.wait_for(lk, std::chrono::duration<double>(std::max(0.0, timeout_s)));
    if (!tap_) return false;
    out = std::move(*tap_);
    tap_.reset();
    return true;
}

void GstCamera::handle_sample(GstElement* sink) {
    GstSample* sample = gst_app_sink_pull_sample(GST_APP_SINK(sink));
    if (sample == nullptr) return;
    if (!on_encoded) {                  // nobody records: the encoder runs on (it is the pipeline's only sink), its bytes are not copied
        gst_sample_unref(sample);
        std::lock_guard<std::mutex> lk(mu_);
        ++encoded_;
        return;
    }
    GstBuffer* buf = gst_sample_get_buffer(sample);
    rec::EncodedFrame item;
    bool have = false;
    if (buf != nullptr) {
        size_t n = gst_buffer_get_size(buf);
        auto data = std::make_shared<std::vector<uint8_t>>(n);
        gst_buffer_extract(buf, 0, data->data(), n);
        item.data = data;
        if (GST_BUFFER_DURATION_IS_VALID(buf)) item.duration_ns = static_cast<int64_t>(GST_BUFFER_DURATION(buf));
        item.keyframe = !GST_BUFFER_FLAG_IS_SET(buf, GST_BUFFER_FLAG_DELTA_UNIT);
        std::lock_guard<std::mutex> lk(mu_);
        if (caps_.empty()) {
            GstCaps* caps = gst_sample_get_caps(sample);
            if (caps != nullptr) {
                gchar* s = gst_caps_to_string(caps);
                caps_ = s;
                g_free(s);
            }
        }
        int64_t frame = encoded_++;
        auto it = pts_by_frame_.find(frame);             // the capture time of this frame
        if (it != pts_by_frame_.end()) {
            item.pts_ns = it->second;
            item.frame = frame;
            pts_by_frame_.erase(it);
            have = true;
        }
    }
    gst_sample_unref(sample);
    if (have) on_encoded(item);
}

bool GstCamera::poll_bus() {
    for (;;) {
        GstMessage* msg = gst_bus_pop_filtered(
            bus_, static_cast<GstMessageType>(GST_MESSAGE_ERROR | GST_MESSAGE_WARNING | GST_MESSAGE_EOS));
        if (msg == nullptr) return true;
        GstMessageType type = GST_MESSAGE_TYPE(msg);
        if (type == GST_MESSAGE_ERROR) {
            GError* err = nullptr;
            gchar* dbg = nullptr;
            gst_message_parse_error(msg, &err, &dbg);
            event("camera_error", std::string(err ? err->message : "?") + " (" + (dbg ? dbg : "None") + ")");
            if (err) g_error_free(err);
            g_free(dbg);
            gst_message_unref(msg);
            return false;
        }
        if (type == GST_MESSAGE_WARNING) {
            GError* err = nullptr;
            gchar* dbg = nullptr;
            gst_message_parse_warning(msg, &err, &dbg);
            event("camera_warning", err ? err->message : "?");
            if (err) g_error_free(err);
            g_free(dbg);
        } else if (type == GST_MESSAGE_EOS) {
            event("camera_eos", "pipeline ended on its own");
            gst_message_unref(msg);
            return false;
        }
        gst_message_unref(msg);
    }
}

}  // namespace cam
