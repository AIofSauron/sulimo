// gsc_cuda_stub.cpp -- gsc_cu.hpp where there is no nvcc (native/build.sh gsc --cuda 0, or no CUDA toolkit): compiled() is false and the
// core's CUDA path is never selected (gsc_cuda_path.cpp checks compiled() / device_ok() first); every kernel entry throws.
#include <stdexcept>

#include "gsc_cu.hpp"

namespace gsc {
namespace cu {

bool compiled() { return false; }

bool device_ok(std::string* why) {
    if (why) *why = "built without CUDA (native/build.sh gsc found no nvcc, or --cuda 0)";
    return false;
}

std::string device_info() { return "built without CUDA"; }

void participant(bool) {}

void set_gather_us(long long) {}
void batch_counts(long long* rounds, long long* jobs) {
    if (rounds) *rounds = 0;
    if (jobs) *jobs = 0;
}

void supports(const ProbHost&, int, const double*, const double*, double*, float*, uint8_t*, long long*) {
    throw std::runtime_error("gsc cuda: built without CUDA");
}

void refines(const ProbHost&, int, const double*, const double*, int, double, RefRes*) {
    throw std::runtime_error("gsc cuda: built without CUDA");
}

void print_regs(const PrintTex&, int, const int*, const int*, const float*, const float*, const double*, const double*, int, const double*,
                double*, long long*) {
    throw std::runtime_error("gsc cuda: built without CUDA");
}

}  // namespace cu
}  // namespace gsc
