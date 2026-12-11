// mkv_source.hpp -- a recorded run's camera.mkv as an image source: tools/replay/harness.py's
// Video and ReplayCamera in C++. File frame k is camera frame k + first_frame (the run's
// meta.json video.first_frame; never assumed 0, docs/testing/replay.md), decoded in order and
// scaled to the tap width with bilinear interpolation, the same OpenCV calls the harness makes
// (cv::VideoCapture, cv::resize INTER_LINEAR), so the pixels are the harness's.
//
// Two ways to read it:
//   frame(n)   the picture of camera frame n (in increasing order): what the replay's feeder asks
//   take()     playback: the frames at their recorded capture stamps (the run's camera_frame
//              records), paced by a clock the caller supplies -- the ROS image_source node
#pragma once

#include <functional>
#include <utility>
#include <vector>

#include <opencv2/videoio.hpp>

#include "image_source.hpp"

namespace cam {

class MkvSource : public ImageSource {
   public:
    MkvSource(const std::string& path, int64_t first_frame);
    void tap_width(int w);                        // 0: the file's own size
    // camera frame n scaled to the tap; empty when the file has no such frame.
    // Throws std::runtime_error when n is before a frame already read.
    cv::Mat frame(int64_t camera_frame);
    long n_decoded() const { return n_decoded_; }

    // playback: (capture stamp s, camera frame) in time order, and the clock to pace by
    void set_stamps(std::vector<std::pair<double, int64_t>> stamps);
    // the run's camera_frame records from its flight.aigplog
    static std::vector<std::pair<double, int64_t>> stamps_from_log(const std::string& aigplog);
    void set_clock(std::function<double()> now) { now_ = std::move(now); }
    const std::vector<std::pair<double, int64_t>>& stamps() const { return stamps_; }

    void start() override {}
    void stop() override {}
    // the newest stamped frame whose capture time has come and that has not been handed out
    bool take(Image& out, double timeout_s) override;
    int64_t frames() const override;             // stamps at or before now (harness.ReplayCamera.frames)
    std::string describe() const override;
    bool at_end() const { return next_idx_ >= stamps_.size(); }

   private:
    std::string path_;
    cv::VideoCapture cap_;
    int64_t first_;
    int64_t pos_ = 0;                             // the file frame the next read returns
    int tap_w_ = 0, tap_h_ = 0;
    long n_decoded_ = 0;
    std::vector<std::pair<double, int64_t>> stamps_;
    size_t next_idx_ = 0;                         // the first stamp not yet handed out
    std::function<double()> now_;
};

}  // namespace cam
