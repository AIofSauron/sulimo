// camera_stage_cuda_stub.cpp -- the GpuStage when the build found no nvcc: every call says so.
#include <stdexcept>

#include "../camera_stage.hpp"

namespace simcam {

struct GpuStage::Impl {};

bool gpu_available(std::string* why) {
    if (why) *why = "built without CUDA (no nvcc when native/build.sh sim_camera ran)";
    return false;
}

GpuStage::GpuStage(const Lens&, const Pinhole&, const cv::Mat&, const cv::Mat&) {
    throw std::runtime_error("camera_stage: built without CUDA (no nvcc when native/build.sh sim_camera ran)");
}
GpuStage::~GpuStage() = default;
void GpuStage::set_scene(const Scene&) {}
void GpuStage::scene_depth(const double*, const double*) {}
void GpuStage::set_depth(const cv::Mat&) {}
cv::Mat GpuStage::depth() const { return {}; }
cv::Mat GpuStage::frame(const cv::Mat&, const Motion&, const Shutter&, const SensorModel*, uint64_t, Stats*) { return {}; }
cv::Mat GpuStage::expose(const cv::Mat&, const Motion&, const Shutter&, double, double, Stats*) { return {}; }
cv::Mat GpuStage::sensor(const cv::Mat&, const SensorModel&, uint64_t) { return {}; }
void GpuStage::source_map(const Motion&, const Shutter&, double, cv::Mat&, cv::Mat&, cv::Mat*, Stats*) {}

}  // namespace simcam
