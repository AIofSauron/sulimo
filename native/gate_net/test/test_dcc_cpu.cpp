// test_dcc_cpu.cpp -- gnet::DccCpu (native/gate_net/dcc_cpu.cpp) as a command, for tools/test_dcc_cpu.py (against mmpose's torch DCC)
// and tools/learned/export/dcc_cpu_parity.py (against the in-graph DCC on real frames). Plain C++17, no OpenCV / TensorRT:
//
//   test_dcc_cpu run W.dcc IN.f32 OUT.f32 [THREADS]   IN: int32 n, then n rows of P pose floats, 4 box floats (xyxy canvas px) and
//                                                     the anchor index as a float; OUT: n x 8 x 2 floats (canvas px)
//   test_dcc_cpu bench W.dcc [THREADS] [REPS]          per-frame time of 1..6 instances (pose vectors and boxes from a fixed
//                                                     generator; the time does not depend on the values), one JSON line per n
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "../dcc_cpu.hpp"

namespace {

int run(int argc, char** argv) {
    if (argc < 5) throw std::invalid_argument("run W.dcc IN.f32 OUT.f32 [THREADS]");
    gnet::DccCpu dcc(argv[2]);
    if (argc > 5) dcc.set_threads(std::atoi(argv[5]));
    std::FILE* f = std::fopen(argv[3], "rb");
    if (!f) throw std::runtime_error(std::string("cannot read ") + argv[3]);
    int32_t n = 0;
    if (std::fread(&n, 4, 1, f) != 1 || n < 0) throw std::runtime_error("bad input header");
    const int P = dcc.pose_dim(), R = P + 5;
    std::vector<float> in(static_cast<size_t>(n) * R);
    if (n && std::fread(in.data(), 4, in.size(), f) != in.size()) throw std::runtime_error("truncated input");
    std::fclose(f);
    std::vector<float> pose(static_cast<size_t>(n) * P), box(4 * static_cast<size_t>(n)), kp(16 * static_cast<size_t>(n));
    std::vector<int> an(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        const float* r = &in[static_cast<size_t>(i) * R];
        std::copy(r, r + P, pose.begin() + static_cast<size_t>(i) * P);
        std::copy(r + P, r + P + 4, box.begin() + 4 * static_cast<size_t>(i));
        an[static_cast<size_t>(i)] = static_cast<int>(r[P + 4] + 0.5f);
    }
    dcc.run(n, pose.data(), box.data(), an.data(), kp.data());
    std::FILE* o = std::fopen(argv[4], "wb");
    if (!o || std::fwrite(kp.data(), 4, kp.size(), o) != kp.size()) throw std::runtime_error(std::string("cannot write ") + argv[4]);
    std::fclose(o);
    return 0;
}

int bench(int argc, char** argv) {
    gnet::DccCpu dcc(argv[2]);
    const int T = argc > 3 ? std::atoi(argv[3]) : 1;
    const int reps = argc > 4 ? std::atoi(argv[4]) : 400;
    dcc.set_threads(T);
    const int P = dcc.pose_dim();
    uint32_t st = 12345u;
    auto rnd = [&]() { st = st * 1664525u + 1013904223u; return (static_cast<float>(st >> 8) / 16777216.0f) * 2.0f - 1.0f; };
    const int NMAX = 6;
    std::vector<float> pose(static_cast<size_t>(NMAX) * P), box(4 * NMAX), kp(16 * NMAX);
    std::vector<int> an(NMAX);
    for (auto& v : pose) v = rnd();
    for (int i = 0; i < NMAX; ++i) {
        const float cx = 320 + 200 * rnd(), cy = 192 + 100 * rnd(), w = 40 + 30 * rnd(), h = 40 + 30 * rnd();
        box[4 * i] = cx - w, box[4 * i + 1] = cy - h, box[4 * i + 2] = cx + w, box[4 * i + 3] = cy + h;
        an[i] = (i * 197) % dcc.n_priors();
    }
    for (int n = 1; n <= NMAX; ++n) {
        std::vector<double> t;
        for (int r = 0; r < reps + 20; ++r) {
            const auto t0 = std::chrono::steady_clock::now();
            dcc.run(n, pose.data(), box.data(), an.data(), kp.data());
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (r >= 20) t.push_back(ms);
        }
        std::sort(t.begin(), t.end());
        const auto q = [&](double p) { return t[std::min(t.size() - 1, static_cast<size_t>(p * t.size()))]; };
        std::printf("{\"n\": %d, \"threads\": %d, \"median_ms\": %.4f, \"p90_ms\": %.4f, \"p99_ms\": %.4f, \"min_ms\": %.4f, "
                    "\"per_instance_median_ms\": %.4f, \"check\": %.6f}\n",
                    n, dcc.threads(), q(0.5), q(0.9), q(0.99), t.front(), q(0.5) / n, kp[0]);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc >= 3 && std::strcmp(argv[1], "run") == 0) return run(argc, argv);
        if (argc >= 3 && std::strcmp(argv[1], "bench") == 0) return bench(argc, argv);
        std::fprintf(stderr, "usage: test_dcc_cpu run W.dcc IN.f32 OUT.f32 [THREADS] | bench W.dcc [THREADS] [REPS]\n");
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "test_dcc_cpu: %s\n", e.what());
        return 1;
    }
}
