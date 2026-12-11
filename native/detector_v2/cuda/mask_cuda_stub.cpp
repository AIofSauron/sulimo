// mask_cuda.hpp with no CUDA in the build: every entry point declines, so the caller runs
// the CPU stage. native/build.sh compiles this instead of mask_cuda.cu whenever GATE_V2_CUDA
// is unset or nvcc is not on the machine, which is the default everywhere (the laptop
// without GATE_V2_CUDA=1, and any board built the ordinary way). The module then links
// exactly as it did before the GPU path existed.
#include "mask_cuda.hpp"

namespace gv2 {
namespace gpu {

bool built() { return false; }
bool available() { return false; }

const char* status() { return "cuda: not built"; }

bool red_gate_mask_stage(const cv::Mat&, const MaskParams&, cv::Mat&, cv::Mat&) { return false; }

bool red_gate_mask_hyst(const cv::Mat&, const MaskParams&, cv::Mat&) { return false; }

unsigned long long mask_hyst_done() { return 0; }

bool hyst_weakc(const cv::Mat&, const cv::Mat&, int, int, int, cv::Mat&) { return false; }

bool red_dominance_f32(const cv::Mat&, cv::Mat&) { return false; }

bool dense_stage(const cv::Mat&, const MaskParams&, cv::Mat*, cv::Mat*, cv::Mat*) { return false; }

bool chroma_new(const cv::Mat&, const cv::Mat&, const ChromaParams&, int, cv::Mat&) { return false; }

bool hyst_weakc_or(const cv::Mat&, const cv::Mat&, int, int, int, const cv::Mat&, cv::Mat&) { return false; }

bool hyst_seg(const cv::Mat&, const cv::Mat&, const HystSegParams&, const cv::Mat*, bool, bool, cv::Mat&, bool&, MaskComps*,
              MaskComps*) {
    return false;
}

bool chroma_seg(const cv::Mat&, const cv::Mat&, const HystSegParams&, const ChromaParams&, const cv::Mat&, bool, cv::Mat&, bool& same,
                MaskComps*, MaskComps*) {
    same = false;
    return false;
}

bool chroma_seg_launch(const cv::Mat&, const cv::Mat&, const HystSegParams&, const ChromaParams&, const cv::Mat&, bool, bool) {
    return false;
}

bool chroma_seg_collect(cv::Mat&, bool& same, MaskComps*, MaskComps*) {
    same = false;
    return false;
}

FrameKey bind_frame(const cv::Mat&) { return FrameKey(); }

void restore_frame(const FrameKey&) {}

unsigned long long bound_id(const cv::Mat&) { return 0; }

unsigned long long image_uploads() { return 0; }

void set_kernel_repeat(int) {}

void set_fused_kernels(bool) {}

void set_comps_profile(bool) {}

int comps_profile(double*, const char**, int, unsigned long long* calls) {
    if (calls) *calls = 0;
    return 0;
}

void prefetch_chroma_half(const ChromaParams*) {}

bool refine_edges(const cv::Mat&, const float*, const EdgeJob* const*, const int*, EdgeRes* const*, int) { return false; }

void set_zero_copy(int) {}

bool zero_copy() { return false; }

void kernel_time(double* ms, unsigned long long* calls, double* wait_ms) {
    if (ms) *ms = 0.0;
    if (calls) *calls = 0;
    if (wait_ms) *wait_ms = 0.0;
}

}  // namespace gpu
}  // namespace gv2
