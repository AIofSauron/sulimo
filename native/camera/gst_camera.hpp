// gst_camera.hpp -- the live camera as an image source: onboard/sysid_logger.py's CameraCapture
// in C++ (stage 5 of the C++ port). One GStreamer pipeline, captured and encoded continuously
// from start:
//
//   source ! identity name=stamp ! [tee ! ] encoder ! appsink name=sink     the encoded stream
//                                  [  ... ! BGRx ! appsink name=tap ]       the raw tap (cfg.tap)
//
// The capture element's buffer PTS is the frame boundary's timestamp and pipeline base time +
// PTS is CLOCK_MONOTONIC (the pipeline is given the system clock; any other is refused at the
// start), so every frame is stamped on the FC log's clock at the `stamp` identity, before the
// encoder: one FrameRecord per frame (the `camera_frame` topic), index = frames since the first
// start. The encoder emits one access unit per input frame, in order, so the k-th
// encoded buffer is frame k and is handed on with frame k's capture PTS (on_encoded): the
// recording belongs to the logging module (native/recording/video_recorder.hpp).
//
// start() works again after a stop() or a start() that threw: the PTS begin near 0 again, and
// every pts_ns handed out is moved onto the first start's base time, so the times and the frame
// numbers of one camera go on rising across restarts, in the log and in camera.mkv. The frames the
// old encoder still held at the stop are in no video: from there on camera.mkv's n-th frame is not
// camera frame first_frame + n (the file's own times stay right; camera_started says how many).
//
// Jetson Argus (nvarguscamerasrc, nvv4l2h264enc) on the board: kept, not testable without one.
// test_source: videotestsrc through x264enc (or jpegenc), which runs anywhere.
#pragma once

#include <atomic>
#include <condition_variable>
#include <functional>
#include <map>
#include <mutex>
#include <optional>

#include "../recording/video_recorder.hpp"
#include "image_source.hpp"

typedef struct _GstElement GstElement;
typedef struct _GstBus GstBus;
typedef struct _GstBuffer GstBuffer;

namespace cam {

void gst_init_once();

struct CameraConfig {               // sysid_logger DEFAULTS["camera"] / sysid_logger.yaml `camera:`
    std::string pipeline;           // empty: the built-in one for the source
    int sensor_id = 0, width = 1920, height = 1080, fps = 30, bitrate_kbps = 8000, flip = 0;
    std::string argus_props;
    bool tap = false;
    int tap_width = 0;              // 0: the tap at the capture size
    bool test_source = false;
};

struct FrameRecord {                // the `camera_frame` topic, stamped t_mono
    int64_t frame = 0, pts_ns = 0;
    double t_mono = 0.0, t_handoff = 0.0, dt_ms = 0.0, latency_ms = 0.0;
};

class GstCamera : public ImageSource {
   public:
    explicit GstCamera(const CameraConfig& cfg);   // throws std::runtime_error: a pipeline that does not parse
    ~GstCamera() override;

    // set before start(); called on GStreamer's streaming threads (frame, encoded) and on the
    // caller's own (event: start, stop, poll_bus; a tap picture that does not fit comes from the tap's)
    std::function<void(const FrameRecord&)> on_frame;
    std::function<void(const rec::EncodedFrame&)> on_encoded;
    std::function<void(const std::string& kind, const std::string& detail)> on_event;

    void start() override;                         // throws: the pipeline did not reach PLAYING, or not on the monotonic clock
    void stop() override;
    bool take(Image& out, double timeout_s) override;      // CameraCapture.take_tap
    int64_t frames() const override { return frames_; }
    std::string describe() const override { return desc_; }
    // errors and warnings off the bus, without a main loop; false on a fatal error or EOS
    bool poll_bus();

    int64_t base_ns() const { return first_base_; }    // what every pts_ns counts from
    std::optional<double> t_mono_of_pts(int64_t pts) const;
    std::string encoded_caps() const;              // the encoded stream's caps as text; empty until the first sample
    const std::string& clock_domain() const { return clock_domain_; }
    long encoded() const { return encoded_; }
    long no_pts() const { return no_pts_; }
    long tapped() const { return tapped_; }
    long tap_dropped() const { return tap_dropped_; }
    int tap_stride() const { return tap_stride_; }     // bytes from one row of the tap's BGRx buffer to the next; 0 before the first
    bool running() const { return running_; }

    static std::string with_tap(const std::string& tmpl, int tap_width, int tap_height, bool test_source);
    // GStreamer's streaming threads (the signal trampolines call these)
    void handle_frame(GstBuffer* buf);
    void handle_tap(GstElement* sink);
    void handle_sample(GstElement* sink);

   private:
    void event(const std::string& kind, const std::string& detail);
    void halt();                                   // the pipeline to NULL, and this start's base time forgotten
    bool read_base();                              // this start's base time, once it has one; mu_ held

    std::string desc_;
    GstElement* pipeline_ = nullptr;
    GstBus* bus_ = nullptr;
    mutable std::mutex mu_;
    std::map<int64_t, int64_t> pts_by_frame_;      // capture PTS of recent stamped frames
    int64_t frames_ = 0;
    long encoded_ = 0, no_pts_ = 0, tapped_ = 0, tap_dropped_ = 0;
    std::optional<int64_t> prev_pts_;
    int64_t base_ = 0, first_base_ = 0;            // this start's base time (0: not read yet), the first start's
    std::string clock_domain_ = "unknown";
    std::string caps_;
    bool running_ = false;
    std::mutex tap_mu_;
    std::condition_variable tap_cv_;
    std::optional<Image> tap_;
    std::atomic<int> tap_stride_{0};
    bool tap_short_ = false;                       // a buffer too small for its picture was reported
};

}  // namespace cam
