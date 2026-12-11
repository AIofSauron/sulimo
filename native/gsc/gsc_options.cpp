// gsc_options.cpp -- the core's run-time switches (gsc_options.hpp). The kernels' own copies (the fast refine's subset phase, the green
// context's SM count, the CUDA batcher's gather wait) live with the kernels, in native/gsc/cuda, and are set from here.
#include "gsc_options.hpp"

#include <cstdio>
#include <mutex>
#include <stdexcept>

#include "cuda/gsc_cu.hpp"
#include "cuda/gsc_fast.hpp"

namespace gsc {

namespace {
std::mutex g_mu;
Options g_opt;
}  // namespace

Options options() {
    std::lock_guard<std::mutex> lk(g_mu);
    return g_opt;
}

void set_options(const Options& o) {
    if (o.cuda_wave < 1 || o.cuda_wave > 256) throw std::invalid_argument("gsc options: cuda_wave " + std::to_string(o.cuda_wave) + ": 1..256");
    if (o.green_sms < 0) throw std::invalid_argument("gsc options: green_sms " + std::to_string(o.green_sms) + ": >= 0");
    {
        std::lock_guard<std::mutex> lk(g_mu);
        g_opt = o;
    }
    fast::set_ref_sub(o.fast_ref_sub.stride, o.fast_ref_sub.top);
    fast::set_green_sms(o.green_sms);
    cu::set_gather_us(o.cuda_gather_us);
}

StrideTop parse_stride_top(const std::string& s, StrideTop dflt) {
    int a = 0, b = 0;
    char tail = 0;
    const int k = std::sscanf(s.c_str(), "%d,%d%c", &a, &b, &tail);
    if (k == 1 && s.find(',') == std::string::npos) return StrideTop{a, dflt.top};
    if (k == 2) return StrideTop{a, b};
    throw std::invalid_argument("gsc options: '" + s + "': stride[,top] (integers)");
}

}  // namespace gsc
