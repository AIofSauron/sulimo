// lane_cuda.hpp with no CUDA in the build: nothing is ever launched, so the classical lane computes its chamfer
// maps on the CPU (native/detector/chamfer.cpp), as before. Compiled instead of lane_cuda.cu wherever mask_cuda_stub.cpp is.
#include "lane_cuda.hpp"

namespace gv2 {
namespace gpu {

bool lane_available() { return false; }
const char* lane_status() { return "lane cuda: not built"; }
void lane_kernel_time(double* ms, unsigned long long* calls, double* wait_ms) {
    if (ms) *ms = 0.0;
    if (calls) *calls = 0;
    if (wait_ms) *wait_ms = 0.0;
}
void lane_set_zero_copy(int) {}
void lane_set_profile(bool) {}
void lane_set_thread_init(void (*)()) {}
void lane_set_kernel_repeat(int) {}
void lane_stage_ms(double out[kLaneStages], unsigned long long* launches) {
    for (int i = 0; i < kLaneStages; i++) out[i] = 0.0;
    if (launches) *launches = 0;
}

struct ChamferMaps::Impl {};
ChamferMaps::ChamferMaps() {}
ChamferMaps::~ChamferMaps() = default;
bool ChamferMaps::launch(const cv::Mat&, const cv::Rect&, const std::vector<double>&, const std::vector<int>&) { return false; }
bool ChamferMaps::launch_transform(const cv::Mat&) { return false; }
bool ChamferMaps::launch_blurs(const cv::Rect&, const std::vector<double>&, const std::vector<int>&) { return false; }
bool ChamferMaps::launch_reblur(const cv::Mat&, const cv::Rect&, const std::vector<double>&, const std::vector<int>&) {
    return false;
}
const void* ChamferMaps::transform_pending() const { return nullptr; }
const void* ChamferMaps::pending() const { return nullptr; }
bool ChamferMaps::fetch(cv::Mat&, std::vector<cv::Mat>&, cv::Rect*) { return false; }

}  // namespace gpu
}  // namespace gv2
