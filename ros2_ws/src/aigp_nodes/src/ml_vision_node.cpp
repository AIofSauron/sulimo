// ml_vision_node -- the camera and the learned detector (the main net on TensorRT, ml_detector_node) in ONE process: vision_node's
// composition for --gate-detector learned. image_source_node's and gate_detector_node's (AIGP_WITH_ML) classes with intra-process
// communication, so a frame goes from the source to the detector as a pointer. Between two processes the tap image is 1.5 MB of
// best-effort DDS traffic per frame, and a third to a half of the frames are lost on the way (the Python node's 40 %; measured again on the
// C++ node in two processes: 1281 of 1966 frames). Composed, the detector sees every frame it has time for.
//
// The parameters are the two nodes' own (image_source: source, path, ...; detector: bundle, net_engine, ml_stats, repo).
#define AIGP_COMPOSED
#include "gate_detector_node.cpp"
#include "image_source_node.cpp"

int main(int argc, char** argv) {
    aigp::init(argc, argv);
    {   // the nodes end before rclcpp::shutdown(), which takes the signal handlers away: a Ctrl-C comes twice (the terminal's and the
        // launch's), and the second would end the process while the camera's node still closes camera.mkv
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
