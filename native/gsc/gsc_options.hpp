// gsc_options.hpp -- the core's run-time switches, set by the caller (gsc_node's parameters, mode_probe's options, the bindings'
// set_options), never read from the environment (2026-11-11; they were environment variables GSC_* until then). The defaults are the
// values the code used when no variable was set, so a caller that sets nothing runs exactly as before.
//
//   field                default   was             what
//   cuda_check           false     GSC_CUDA_CHECK  the CUDA path also computes the CPU's values and records the distance (stats only)
//   cuda_wave            16        GSC_CUDA_WAVE   stage-1 speculation per GPU wave (1..256): rounds vs GPU work, never a result
//   cuda_gather_us       0         GSC_CUDA_GATHER_US  the CUDA batcher's leader waits up to this for the other threads' jobs
//   fast_preempt         {8, 64}   GSC_FAST_PREEMPT    the fast solver's preemptive supports: stride, top (stride <= 1: every pose's
//                                                      full support)
//   fast_preempt_check   false     GSC_FAST_PREEMPT_CHECK  diagnostics: every pose's full support too, the candidates compared
//   fast_print_pre       {4, 16}   GSC_FAST_PRINT_PRE  the print registration's preemption: stride, top (stride <= 1: every shift)
//   fast_print_check     false     GSC_FAST_PRINT_CHECK    diagnostics: every shift's full correlation too, the maxima compared
//   fast_ref_sub         {1, 2}    GSC_FAST_REF_SUB    the fast refine's subset phase: stride, last (stride <= 1: every cell)
//   green_sms            0         GSC_GREEN_SMS   > 0: this process in one CUDA green context of that many SMs (gsc_fast.hpp
//                                                  set_green_sms / green_bind: the solver's threads bind it, and so does every
//                                                  caller thread that does CUDA work; occupancy studies on a big GPU); 0: off. Another
//                                                  value once the context is made is refused
//
// The CUDA path itself is switched with set_cuda (gsc_cuda.hpp, was GSC_CUDA) and the real-time path with set_fast (gsc_fastpath.hpp,
// was GSC_FAST); both are off until set. set_options before the first solver call: green_sms in particular takes effect only before
// the first fast kernel (the context is made once).
#pragma once

#include <string>

namespace gsc {

struct StrideTop {
    int stride = 0;
    int top = 0;
};

struct Options {
    bool cuda_check = false;
    int cuda_wave = 16;
    long long cuda_gather_us = 0;
    StrideTop fast_preempt{8, 64};
    bool fast_preempt_check = false;
    StrideTop fast_print_pre{4, 16};
    bool fast_print_check = false;
    StrideTop fast_ref_sub{1, 2};
    int green_sms = 0;
};

Options options();                      // the options in force (a copy)
void set_options(const Options& o);     // replaces them all

// "stride,top" as the variables were spelt ("0" or a stride <= 1: off, the top kept from `dflt` when only the stride is given);
// throws std::invalid_argument on anything else
StrideTop parse_stride_top(const std::string& s, StrideTop dflt);

}  // namespace gsc
