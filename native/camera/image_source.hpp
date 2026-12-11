// image_source.hpp -- the camera module's interface: stage 5 of the C++ port
// (docs/architecture/cpp-port-and-ros2.md, module 2). An image source hands out the tap image
// (BGR, the detector's input) with its capture stamp on the session's monotonic clock. Three
// implementations: MkvSource (a recorded camera.mkv at its recorded capture times, mkv_source.hpp),
// GstCamera (a GStreamer pipeline: Jetson Argus on the board, videotestsrc anywhere;
// gst_camera.hpp), and the Gazebo camera, which is a ROS subscription and lives with the nodes
// (ros2_ws/src/aigp_nodes).
#pragma once

#include <cstdint>
#include <string>

#include <opencv2/core.hpp>

namespace cam {

struct Image {                      // the design's `Image` struct: sensor_msgs/Image in ROS
    double stamp = 0.0;             // capture time, s, the session's monotonic clock
    int64_t frame = -1;             // the camera_frame index (frames since capture start)
    int64_t pts_ns = -1;            // the pipeline's PTS, -1 where there is none
    int width = 0, height = 0;
    std::string encoding = "bgr8";
    cv::Mat data;                   // height x width, CV_8UC3
};

class ImageSource {
   public:
    virtual ~ImageSource() = default;
    virtual void start() = 0;
    virtual void stop() = 0;
    // The newest image not yet handed out, waiting up to timeout_s for one; false: none came.
    // A consumer slower than the source sees the latest picture, never a backlog.
    virtual bool take(Image& out, double timeout_s) = 0;
    virtual int64_t frames() const = 0;          // frames captured since start
    virtual std::string describe() const = 0;
};

}  // namespace cam
