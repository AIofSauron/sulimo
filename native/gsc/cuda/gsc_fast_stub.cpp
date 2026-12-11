// gsc_fast_stub.cpp -- gsc_fast.hpp where there is no nvcc: compiled() false, the fast path is never selected, every kernel entry throws.
#include <stdexcept>

#include "gsc_fast.hpp"

namespace gsc {
namespace fast {

bool compiled() { return false; }
bool device_ok(std::string* why) {
    if (why) *why = "built without CUDA (native/build.sh gsc found no nvcc, or --cuda 0)";
    return false;
}
static void no() { throw std::runtime_error("gsc fast: built without CUDA"); }
void ippe_supports(const Prob&, int, const int*, float*, float*, uint8_t*, float*, const Preempt*, uint8_t*) { no(); }
void supports(const Prob&, int, const float*, const float*, float*) { no(); }
void refines(const Prob&, int, const float*, const float*, int, float, RefOut*, float*) { no(); }
bool solve_round(const Prob&, int, const int*, float*, float*, uint8_t*, float*, const Preempt*, uint8_t*, int, int, float, int*, RefOut*,
                 float*) {
    no();
    return false;
}
void print_regs(const PrintTex&, int, const int*, const int*, const float*, const float*, const float*, int, const float*, float*, const Preempt*,
                uint8_t*) {
    no();
}
Stats stats() { return Stats(); }
void reset_stats() {}
void set_ref_sub(int, int) {}
void set_green_sms(int) {}
bool green_bind() { return false; }
int green_sm_count() { return 0; }

}  // namespace fast
}  // namespace gsc
