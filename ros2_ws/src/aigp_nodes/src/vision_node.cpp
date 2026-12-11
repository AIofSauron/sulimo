// vision_node -- the camera and the gate detector in ONE process (the design's "image_source and
// gate_detector as components in one container, zero-copy"): image_source_node's and
// gate_detector_node's classes, composed with intra-process communication, so a frame goes from
// the source to the detector as a pointer. Between two processes the tap image is 1.5 MB of
// best-effort DDS traffic per frame, and frames are lost on the way (measured: half of them).
//
// The parameters are the two nodes' own (image_source: source, path, ...; both: bundle); a launch
// gives them to this process and each node reads its own.
#define AIGP_COMPOSED
#include "gate_detector_node.cpp"
#include "image_source_node.cpp"

int main(int argc, char** argv) {
    aigp::init(argc, argv);
    {   // the nodes end before rclcpp::shutdown(), which takes the signal handlers away: a Ctrl-C comes twice (the terminal's and the
        // launch's), and the second would end the process while the camera's node still closes camera.mkv
        // the picture's publisher and subscription ask for intra-process themselves
        auto detector = std::make_shared<GateDetectorNode>();
        auto source = std::make_shared<ImageSourceNode>();
        rclcpp::executors::MultiThreadedExecutor ex(rclcpp::ExecutorOptions(), 3);
        ex.add_node(detector);
        ex.add_node(source);
        ex.spin();
    }
    rclcpp::shutdown();
    return 0;
}
