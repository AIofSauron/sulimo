// video_recorder.hpp -- the run's video recording in C++: stage 5 of the C++ port
// (docs/architecture/cpp-port-and-ros2.md: "Recording (camera.mkv, the encoded pre-roll ring)
// moves to the logging module"). It takes already-encoded frames from an image source
// (native/camera) and owns what onboard/sysid_logger.py's CameraCapture owned for the file:
//
//   EncodedRing    sysid_logger.EncodedRing: the last seconds of encoded frames, from a keyframe
//   VideoWriter    sysid_logger.VideoWriter: one camera.mkv for one run (appsrc ! [h264parse !]
//                  matroskamux ! filesink), the file's time rebased to zero
//   VideoRecorder  the two together: every frame into the ring and, while a run is open, the file
//
// GStreamer's C API (gstreamer-1.0, gstreamer-app-1.0). gst_init is the caller's (cam::gst_init_once).
#pragma once

#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

typedef struct _GstElement GstElement;
typedef struct _GstBus GstBus;

namespace rec {

struct EncodedFrame {
    int64_t pts_ns = 0;                            // the frame's capture PTS
    std::optional<int64_t> dts_ns;
    std::optional<int64_t> duration_ns;
    bool keyframe = false;
    std::shared_ptr<const std::vector<uint8_t>> data;
    int64_t frame = 0;                             // the camera_frame index
};

class EncodedRing {
   public:
    explicit EncodedRing(double horizon_s);
    void add(EncodedFrame item);
    // entries from the last keyframe at or before pts_from (else the first keyframe)
    std::vector<EncodedFrame> from_pts(int64_t pts_from_ns) const;
    size_t size() const { return items_.size(); }
    size_t bytes() const { return bytes_; }
    const std::deque<EncodedFrame>& items() const { return items_; }

   private:
    int64_t horizon_ns_;
    std::deque<EncodedFrame> items_;
    size_t bytes_ = 0;
};

struct WriterStats {                               // what start_sequence.close_run reads off the writer
    std::string path;
    long frames = 0, preroll_frames = 0, errors = 0;
    std::optional<int64_t> first_frame;
    std::optional<int64_t> t0_pts;
    int64_t size_bytes = 0;
};

class VideoWriter {
   public:
    // caps: the encoded stream's caps as text (gst_caps_to_string); empty: none set
    VideoWriter(const std::string& path, const std::string& caps);
    ~VideoWriter();
    void push(const EncodedFrame& item, bool preroll = false);
    void close();
    WriterStats stats() const;

   private:
    std::string path_;
    GstElement* pipeline_ = nullptr;
    GstElement* src_ = nullptr;
    GstBus* bus_ = nullptr;
    WriterStats st_;
    bool closed_ = false;
};

class VideoRecorder {
   public:
    explicit VideoRecorder(double preroll_s);      // the ring keeps preroll_s + 1.5 s
    void set_caps(const std::string& caps);
    void add(const EncodedFrame& item);            // the camera's streaming thread
    // this run's camera.mkv: the ring from the keyframe at or before pts_from, then every live frame
    void attach(const std::string& run_dir, int64_t pts_from_ns);
    // the run's writer, still open, and none attached any more (nullptr when none was): its close() waits up to 5 s for the EOS
    std::unique_ptr<VideoWriter> release();
    std::optional<WriterStats> detach();           // release() and EOS the file; nullopt when none was open
    size_t ring_frames() const;

   private:
    mutable std::mutex mu_;
    EncodedRing ring_;
    std::string caps_;
    std::unique_ptr<VideoWriter> writer_;
};

}  // namespace rec
