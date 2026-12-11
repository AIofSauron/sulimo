// ml_gsc_node -- detector_mode ml_gsc in ONE process (2026-11-11; ml_gsc_combined:=true, the default in every launch file since
// 2026-11-12): the camera (image_source_node), the main net (gate_detector_node with AIGP_WITH_ML, TensorRT) and GSC (gsc_node: its
// TensorRT net and the CUDA solver), ml_vision_node + gsc_node composed. ml_gsc_combined:=false runs the two-process graph
// (ml_vision_node + gsc_node over DDS), unchanged.
//
// What is the same as the two processes: every class, parameter and rule. Both TensorRT engines run on the SAME frame (the camera's
// picture reaches both intra-process, as a pointer), each on its own CUDA stream: the main net's at the device's HIGHEST stream priority
// (gnet::TrtRunner), GSC's net and the solver's streams at the LOWEST (gsc::GscNetGpu low_priority, the solver's default-priority streams),
// so the GPU runs the main net's kernels first whenever both are queued. Each detector keeps its own threads and its own newest-frame rule:
// the main net publishes its sightings the moment its frame is done and never waits for GSC.
//
// What differs: GSC's cascade rule (gsc_policy frame: its rows go to the fusion only on frames where the main net published no
// range-trusted sighting; owner: the near-owner rule) reads the main net's frames in process -- GateDetectorNode::on_publish hands each
// published SightingArray to GscNode::primary_frame, the same function the /vision/sightings subscription calls in gsc_node -- so the
// rule is the same and its input arrives sooner. GSC's picture is not copied out of the camera's message (intra-process, const).
//
// gsc_green_sms:=N (a parameter, default 0: off; diagnostics only): the whole process -- both nets and the solver -- in ONE CUDA green
// context of N SMs (gsc_fast.hpp set_green_sms / green_bind), an Orin-like SM count (8) on the laptop. It is read (by a parameter-only
// node, `ml_gsc`) before any engine loads. Every thread that does CUDA work binds it first: the main thread before the
// engines load, the main net's executor thread (AIGP_CUDA_THREAD_BIND below), GSC's worker and chainer, the solver's group threads.
//
// The parameters are the three nodes' own (image_source: source, path, ...; detector: bundle, net_engine, ml_stats, ...; gsc: gsc_onnx,
// gsc_engine, gsc_policy, gsc_stats, gsc_dump, ...).
#include <cuda_runtime_api.h>

#include "gsc/cuda/gsc_fast.hpp"

namespace {
void aigp_cuda_thread_bind() {
    thread_local const bool bound = (gsc::fast::green_bind(), true);
    (void)bound;
}
}  // namespace

#define AIGP_COMPOSED
#define AIGP_CUDA_THREAD_BIND() aigp_cuda_thread_bind()
#include "gate_detector_node.cpp"
#include "image_source_node.cpp"
#include "gsc_node.cpp"

int main(int argc, char** argv) {
    aigp::init(argc, argv);
    int rc = 0;
    try {
        int gsc_green_sms = 0;
        {   // gsc_green_sms:= before any CUDA work: the launch's parameters reach every node of the process
            auto cfg = std::make_shared<rclcpp::Node>("ml_gsc");
            const YAML::Node b = aigp::load_bundle(*cfg);
            aigp::BundleParams bp(*cfg, b);
            gsc_green_sms = bp.get<int>("gsc_green_sms", 0);
            if (gsc_green_sms < 0) throw std::runtime_error("gsc_green_sms:=" + std::to_string(gsc_green_sms) + ": 0 (off) or the SM count");
        }
        gsc::fast::set_green_sms(gsc_green_sms);
        gsc::fast::green_bind();               // gsc_green_sms: the engines load into the green context (0: nothing)
        auto detector = std::make_shared<GateDetectorNode>();
        auto gsc = std::make_shared<GscNode>(true);
        std::weak_ptr<GscNode> gw = gsc;
        detector->on_publish = [gw](const aigp_msgs::msg::SightingArray& m) {
            if (auto g = gw.lock()) g->primary_frame(m);
        };
        auto source = std::make_shared<ImageSourceNode>();
        int lo = 0, hi = 0;
        cudaDeviceGetStreamPriorityRange(&lo, &hi);
        RCLCPP_INFO(gsc->get_logger(), "ml_gsc_node: the main net and GSC in one process on the same frames; CUDA stream priorities: main net %d "
                    "(highest), GSC net and solver %d (lowest)%s; GSC's cascade rule on the main net's frames in process", hi, lo,
                    gsc::fast::green_sm_count() > 0 ? (", green context " + std::to_string(gsc::fast::green_sm_count()) + " SMs (gsc_green_sms:=" + std::to_string(gsc_green_sms) + ")").c_str() : "");
        // the detector's two groups, the camera's, GSC's two (image, estimator / primary)
        rclcpp::executors::MultiThreadedExecutor ex(rclcpp::ExecutorOptions(), 5);
        ex.add_node(detector);
        ex.add_node(gsc);
        ex.add_node(source);
        ex.spin();
        detector->on_publish = nullptr;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ml_gsc_node: %s\n", e.what());
        rc = 1;
    }
    rclcpp::shutdown();
    return rc;
}
