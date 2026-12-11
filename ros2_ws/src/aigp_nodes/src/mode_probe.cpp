// mode_probe -- the startup self-timing probe (docs/runbooks/mode-probe.md): does detector_mode ml_gsc keep the frame budget on THIS
// machine, at THIS camera rate, with margin? It measures the real per-frame GPU and CPU cost of ml_gsc's two gate processes on a short
// canned clip and picks ml_gsc only if every check passes; anything else (a failed check, an error, a crash, the timeout) picks v3_gsc,
// the conservative fallback, with the reason. C++ only: no Python in the measurement or the decision. It READS system state (nvpmodel's
// mode, the GPU clock, /proc) and never changes any.
//
//   mode_probe --bundle ML_GSC_BUNDLE.json --repo REPO --clip CLIP.mkv [--pose CLIP.mkv.pose.csv] [--camera-hz 0 (the bundle's)]
//              [--out-dir DIR (the bundle's runs_dir/mode_probe)] [--cache-dir DIR (~/.cache/aigp/mode_probe)] [--verdict FILE]
//              [--force 0] [--timeout-s 120] [--warmup-s 3] [--measure-s 10] [--margin 0.85] [--min-main-frac 0.98]
//              [--gsc-max-hz 30] [--min-gsc-hz 0 (0.95 x min(gsc_max_hz, camera_hz))] [--gsc-p99-ms 0 (the bundle's oosm window - 50)]
//              [--net-refine 0|1] [--net-refine-foreign-bar 0.1] [--net-refine-max-range-m 14]  (the node's net_refine*, from the bundle's node_params when not given)
//              [--net-dcc-threads 3]  (the node's net_dcc_threads: a stage-D engine's DCC on the CPU; from the bundle's node_params when not given)
//              [--cpu-frac 0.75] [--min-att-frac 0.9] [--net-engine E] [--net-topk 64] [--gsc-onnx O] [--gsc-engine E] [--gsc-cam C]
//              [--gsc-threads 4] [--gsc-fp16 1] [--clip-max-frames 150] [--form two | one] [--gsc-green-sms 0]
//              [--gsc-fast-solve1 0|1] [--gsc-fast-ncand 0]  (the GSC solver's opt-ins, default off; the verdict's inputs record them)
//              [--cuda-graph 1|0]  (both nets' launches as one captured CUDA graph, the nodes' cuda_graph param; default 1, bit-identical)
//              [--frame-deadline-ms 33.3]  (the nodes' frame_deadline_ms, the launch's: the main net's observe budget and GSC's chain cut at it,
//              GSC's gsc_max_hz newest-frame as the node's; 0 off; the verdict's inputs record it)
//              [--mode ml_gsc | v3_gsc | v3 | ml | v1pv2_gsc]  (the detector mode timed; default ml_gsc) [--v3-cuda 1|0] [--v3-classical-thread 1|0]
//              (the V3 node's v3_cuda / v3_classical_thread, from the bundle's node_params when not given)
//
// --mode (2026-11-23; docs/runbooks/mode-probe.md "Every mode"): ml_gsc (the default) times the main net beside GSC as below. v3_gsc
// times V3 (--role v3: gate_detector_node's gv2::FrameDriver, built as vision_node builds it, with its v3_cuda and v3_classical_thread)
// beside GSC (--role gsc), two processes as the live graph (vision_node + gsc_node), on the same clip at the same rate: the primary and
// GSC run CONCURRENTLY on every frame, never one after the other. v3 times V3 alone (no GSC child; the GSC checks do not apply). The
// checks are the same with the primary in place of the main net; the verdict's `mode` names the mode timed and `pass` its outcome
// (`choice` keeps its old words for ml_gsc). ml (2026-12-06) times the main net alone (--role main, no GSC child: the GSC checks do not
// apply), as ml_vision_node runs it. v1pv2_gsc (2026-12-06) times V1pV2 (--role v3: the same FrameDriver, built from the bundle, which
// has no V3 arms) beside GSC, as v3_gsc; its bundle must have been made with --gate-detector V1pV2 (and a v3 / v3_gsc bundle with V3).
// The launch probes ml_gsc only; the other modes are timed by hand or by tools/preflight_day_one.py --all-modes. Advisory everywhere: no
// mode is ever switched on a verdict.
//
// --form (2026-11-11): two (the default) times the two-process graph (ml_vision_node + gsc_node), as below; one times the one-process
// form (ml_gsc_node, the launch's ml_gsc_combined:=true): ONE child (--role both) runs the main net's loop and GSC's worker + chainer as
// threads of one process, one CUDA context, the main net's stream at the highest priority and GSC's at the lowest, as ml_gsc_node does.
// The checks are the same; the verdict's inputs.form says which form was timed, and the CPU check's main / gsc split is then one process's
// (reported under main, gsc 0). The launch passes --form one when ml_gsc_combined:=true.
// --gsc-green-sms N (diagnostics; default 0: off): each child's CUDA work in one green context of N SMs (the launch passes ml_gsc_node's
// gsc_green_sms:=); the verdict's inputs.gsc_green_sms records it.
//
// HOW IT REPRODUCES ml_gsc. The live graph runs the main net (ml_vision_node: gnet::LearnedFrameDriver + gv2::NetStage) and GSC
// (gsc_node: native/gsc/net's TensorRT engine + the chain with the real-time solver) as two processes with two CUDA contexts. The probe
// forks and execs ITSELF twice (--role main, --role gsc): two processes, two contexts, the same classes the nodes construct, from the same
// bundle and engine files (ml::engine_path, GscNetGpu's loader -- which builds a missing GSC engine from its ONNX, as the node does; the
// main net's missing engine is refused, as the node refuses it). The parent decodes the clip ONCE (no CUDA in the parent) into raw tap
// frames in its own scratch directory under /dev/shm and presents them at the camera rate (looping the clip): a futex word holds the newest
// presented frame, and each child takes the NEWEST frame when it is free (newest wins, the nodes' rule). The GSC child keeps gsc_node's
// threading: a worker takes the newest frame (gsc_max_hz throttle as the node's), runs the net and leaves the result in one slot; a chainer
// solves the newest netted frame meanwhile. Its attitude is the flown estimator's at each clip frame (CLIP.pose.csv, tools/ros2/probe_clip.py)
// through gsc::att_record, as the node makes it from /est/state; without a pose every group abstains and the cost would be understated, so
// a clip without one is refused.
//
// NOT reproduced (the same in both modes, or not the detectors' cost): the camera (decode, tap resize, DDS), the estimator, guidance, the
// logger; the GSC publisher thread's near-owner wait (off the solver's path in the node). The CPU check's 0.25 headroom is for them.
//
// MEASURED (after a warm-up of --warmup-s, over --measure-s): per frame the processing wall time, the latency from presentation, the thread
// CPU time; the main net's letterbox / TensorRT (the synchronous call's wall: H2D, enqueue, D2H) / decode / pose stage; GSC's net (wall and
// its CUDA events: H2D, resize, TensorRT, decode, D2H), the chain (wall, stages) and the fast path's GPU time (fast_counts gns_*); frames
// presented vs processed; the children's process CPU from /proc (the parent samples it), the system's, and the Jetson GPU load if readable.
//
// THE DECISION (B = 1000 / camera_hz ms): ml_gsc only if the main net processed >= min_main_frac of the presented frames with p99
// processing wall time <= B x margin; GSC solved >= min_gsc_hz with p99 latency <= gsc_p99_ms; the children's CPU <= cpu_frac x the online
// cores; >= min_att_frac of GSC's frames had a pose; no error, crash or timeout. Else v3_gsc, every failing reason logged.
//
// THE CACHE: a verdict's measurements are kept under a key of the engines' and the clip's content hashes, the camera rate, the power mode,
// the online cores, the TensorRT version and the probe's own settings; the same key reuses them (the decision is re-made with the
// thresholds given now) unless --force 1. Only a PASS is cached (a `.pass.txt` marker beside it, no entry without one is read): a
// measurement that fails, and a run that fails with an error or a timeout, are never cached -- the key does not hold the machine's
// load, so a FAIL measured on a busy machine would be replayed as fresh. The verdict says cached_age_s (the entry's age).
//
// OUTPUT: the verdict JSON on stdout, in --out-dir as verdict_<stamp>.json and latest.json, and at --verdict. Exit 0 whenever a verdict was
// written (whatever the choice); 2 on a usage error.
#include <dirent.h>
#include <fcntl.h>
#include <glob.h>
#include <linux/futex.h>
#include <poll.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <yaml-cpp/yaml.h>

#include "aigp_nodes/common.hpp"
#include "aigp_nodes/ml_setup.hpp"
#include "detector_v2/cuda/mask_cuda.hpp"
#include "detector_v2/frame_driver_load.hpp"
#include "detector_v2/gate_v2_core.hpp"
#include "gsc/gsc_chain.hpp"
#include "gsc/gsc_fastpath.hpp"
#include "gsc/net/gsc_net.hpp"

using namespace aigp;
namespace fs = std::filesystem;

namespace {

const char* kProbeVersion = "mode_probe 3 (2026-11-09; --form 2026-11-11; key with the gpu clock cap and the verdict inputs 2026-11-20; --mode v3_gsc | v3 2026-11-23)";
constexpr uint64_t kMagic = 0x41494750504f5231ULL;   // "AIGPPOR1"
constexpr int kRing = 16384;                         // presentation stamps kept (273 s at 60 Hz; the probe's timeout is far below)

// ---------------------------------------------------------------------------------------------------------- small helpers
int64_t now_ns() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<int64_t>(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
}
int64_t thread_cpu_ns() {
    timespec ts;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return static_cast<int64_t>(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
}
double mono() { return static_cast<double>(now_ns()) * 1e-9; }
void sleep_until_ns(int64_t t) {
    timespec ts{static_cast<time_t>(t / 1000000000LL), static_cast<long>(t % 1000000000LL)};
    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) == EINTR) {
    }
}
bool file_exists(const std::string& p) { return std::ifstream(p).good(); }
bool ends_with(const std::string& s, const std::string& e) { return s.size() >= e.size() && s.compare(s.size() - e.size(), e.size(), e) == 0; }

double pct(std::vector<double> v, double q) {          // gsc_node's percentile (linear between the order statistics)
    if (v.empty()) return NAN;
    std::sort(v.begin(), v.end());
    const double r = q / 100.0 * static_cast<double>(v.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(r)), hi = std::min(lo + 1, v.size() - 1);
    return v[lo] + (r - static_cast<double>(lo)) * (v[hi] - v[lo]);
}
double mean(const std::vector<double>& v) {
    if (v.empty()) return NAN;
    double s = 0;
    for (double x : v) s += x;
    return s / static_cast<double>(v.size());
}

// ---- JSON out (the verdict): values are rendered strings
std::string jstr(const std::string& s) {
    std::string o = "\"";
    for (char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char b[8];
                    std::snprintf(b, sizeof b, "\\u%04x", c);
                    o += b;
                } else {
                    o += c;
                }
        }
    }
    return o + "\"";
}
std::string jnum(double v) {
    if (!std::isfinite(v)) return "null";
    char b[64];
    std::snprintf(b, sizeof b, "%.6g", v);
    return b;
}
std::string jint(long long v) { return std::to_string(v); }
std::string jbool(bool b) { return b ? "true" : "false"; }
using Kv = std::vector<std::pair<std::string, std::string>>;
std::string jobj(const Kv& kv, int ind = 0) {
    std::string pad(static_cast<size_t>(ind + 1), ' '), o = "{";
    for (size_t i = 0; i < kv.size(); ++i) o += (i ? ",\n" : "\n") + pad + jstr(kv[i].first) + ": " + kv[i].second;
    return o + (kv.empty() ? "}" : "\n" + std::string(static_cast<size_t>(ind), ' ') + "}");
}
std::string jarr(const std::vector<std::string>& v) {
    std::string o = "[";
    for (size_t i = 0; i < v.size(); ++i) o += (i ? ", " : "") + v[i];
    return o + "]";
}
std::string jstats(const std::vector<double>& v, int ind) {
    return jobj({{"n", jint(static_cast<long long>(v.size()))}, {"mean", jnum(mean(v))}, {"p50", jnum(pct(v, 50))}, {"p90", jnum(pct(v, 90))},
                 {"p99", jnum(pct(v, 99))}, {"max", jnum(v.empty() ? NAN : *std::max_element(v.begin(), v.end()))}}, ind);
}

// ---- FNV-1a 64 of a file's bytes (the cache key's content hashes; no crypto needed: it detects a changed engine, not an attacker)
std::string fnv_file(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return "missing";
    uint64_t h = 1469598103934665603ULL;
    std::vector<char> buf(1 << 20);
    while (f) {
        f.read(buf.data(), static_cast<std::streamsize>(buf.size()));
        const std::streamsize n = f.gcount();
        for (std::streamsize i = 0; i < n; ++i) {
            h ^= static_cast<unsigned char>(buf[static_cast<size_t>(i)]);
            h *= 1099511628211ULL;
        }
    }
    char o[24];
    std::snprintf(o, sizeof o, "%016llx", static_cast<unsigned long long>(h));
    return o;
}
std::string fnv_text(const std::string& s) {
    uint64_t h = 1469598103934665603ULL;
    for (char c : s) {
        h ^= static_cast<unsigned char>(c);
        h *= 1099511628211ULL;
    }
    char o[24];
    std::snprintf(o, sizeof o, "%016llx", static_cast<unsigned long long>(h));
    return o;
}
// a file's identity for the verdict: path, size, mtime, content hash
std::string jfile(const std::string& p, int ind, std::string* hash_out = nullptr) {
    struct stat st {};
    const bool ok = !p.empty() && ::stat(p.c_str(), &st) == 0;
    const std::string h = ok ? fnv_file(p) : std::string("missing");
    if (hash_out) *hash_out = h;
    return jobj({{"path", jstr(p)}, {"exists", jbool(ok)}, {"size", ok ? jint(static_cast<long long>(st.st_size)) : "null"},
                 {"mtime", ok ? jint(static_cast<long long>(st.st_mtime)) : "null"}, {"fnv1a64", jstr(h)}}, ind);
}

std::string read_first_line(const std::string& p) {
    std::ifstream f(p);
    std::string s;
    if (f) std::getline(f, s);
    return s;
}

// a read-only command's stdout (nvpmodel -q), bounded in time; never a shell
std::string run_query(const std::vector<std::string>& argv, double timeout_s) {
    int fd[2];
    if (pipe(fd) != 0) return "";
    const pid_t pid = fork();
    if (pid < 0) {
        close(fd[0]);
        close(fd[1]);
        return "";
    }
    if (pid == 0) {
        dup2(fd[1], 1);
        const int dn = open("/dev/null", O_RDWR);
        if (dn >= 0) dup2(dn, 2), dup2(dn, 0);
        close(fd[0]);
        std::vector<char*> av;
        for (const auto& s : argv) av.push_back(const_cast<char*>(s.c_str()));
        av.push_back(nullptr);
        execv(av[0], av.data());
        _exit(127);
    }
    close(fd[1]);
    std::string out;
    const int64_t t_end = now_ns() + static_cast<int64_t>(timeout_s * 1e9);
    char buf[512];
    while (now_ns() < t_end) {
        pollfd p{fd[0], POLLIN, 0};
        const int r = poll(&p, 1, 50);
        if (r > 0) {
            const ssize_t n = read(fd[0], buf, sizeof buf);
            if (n <= 0) break;
            out.append(buf, static_cast<size_t>(n));
            if (out.size() > 8192) break;
        }
    }
    close(fd[0]);
    int stt;
    if (waitpid(pid, &stt, WNOHANG) == 0) {
        kill(pid, SIGKILL);
        waitpid(pid, &stt, 0);
    }
    return out;
}

// nvpmodel's mode (Jetson), read only: its status file, else `nvpmodel -q`; "" off a Jetson
std::string power_mode() {
    std::string s = read_first_line("/var/lib/nvpmodel/status");
    if (s.empty()) {
        for (const char* exe : {"/usr/sbin/nvpmodel", "/usr/bin/nvpmodel"})
            if (access(exe, X_OK) == 0) {
                s = run_query({exe, "-q"}, 3.0);
                break;
            }
    }
    std::string o;
    for (char c : s) o += (c == '\n' || c == '\r') ? ' ' : c;
    while (!o.empty() && o.back() == ' ') o.pop_back();
    return o;
}

std::vector<std::string> globs(const std::vector<std::string>& pats) {
    std::vector<std::string> out;
    for (const auto& p : pats) {
        glob_t g{};
        if (glob(p.c_str(), 0, nullptr, &g) == 0)
            for (size_t i = 0; i < g.gl_pathc; ++i)
                if (std::find(out.begin(), out.end(), g.gl_pathv[i]) == out.end()) out.push_back(g.gl_pathv[i]);
        globfree(&g);
    }
    return out;
}
// the Jetson GPU's load (0..1000) files and its devfreq node, if readable
std::vector<std::string> gpu_load_files() {
    return globs({"/sys/devices/gpu.0/load", "/sys/devices/platform/gpu.0/load", "/sys/devices/platform/*.gpu/load",
                  "/sys/devices/platform/bus@0/*.gpu/load"});
}
std::string gpu_freq_text() {
    std::string o;
    for (const auto& d : globs({"/sys/class/devfreq/*gpu*", "/sys/class/devfreq/*ga10b*", "/sys/class/devfreq/*gv11b*"})) {
        o += (o.empty() ? "" : "; ") + fs::path(d).filename().string() + ": cur " + read_first_line(d + "/cur_freq") + " min " +
             read_first_line(d + "/min_freq") + " max " + read_first_line(d + "/max_freq");
    }
    return o;
}

// the GPU clock CAP (min and max of each devfreq node, not the instantaneous cur): what a verdict depends on, so a changed power mode / clock
// lock gives another cache key (the cur_freq moves with the governor and would make every key new)
std::string gpu_freq_cap_text() {
    std::string o;
    for (const auto& d : globs({"/sys/class/devfreq/*gpu*", "/sys/class/devfreq/*ga10b*", "/sys/class/devfreq/*gv11b*"}))
        o += (o.empty() ? "" : "; ") + fs::path(d).filename().string() + ": min " + read_first_line(d + "/min_freq") + " max " + read_first_line(d + "/max_freq");
    return o;
}

// /proc/<pid>/stat utime + stime (ticks)
long long proc_ticks(pid_t pid) {
    std::ifstream f("/proc/" + std::to_string(pid) + "/stat");
    std::string s;
    std::getline(f, s);
    const size_t r = s.rfind(')');
    if (r == std::string::npos) return -1;
    std::istringstream is(s.substr(r + 2));
    std::string tok;
    long long ut = 0, stt = 0;
    for (int i = 3; is >> tok; ++i) {       // field 3 is the state
        if (i == 14) ut = std::atoll(tok.c_str());
        if (i == 15) {
            stt = std::atoll(tok.c_str());
            break;
        }
    }
    return ut + stt;
}
// /proc/stat's cpu line: (busy, total) ticks
std::pair<long long, long long> sys_ticks() {
    std::ifstream f("/proc/stat");
    std::string cpu;
    long long v[10] = {0};
    f >> cpu;
    for (long long& x : v) f >> x;
    long long tot = 0;
    for (int i = 0; i < 8; ++i) tot += v[i];
    return {tot - v[3] - v[4], tot};
}

// ---- the control block: the parent and both children map it shared (a file in the scratch directory)
struct Ctl {
    uint64_t magic;
    std::atomic<int32_t> seq;                 // the newest presented frame (-1: none yet); a futex word
    std::atomic<int32_t> stop;
    std::atomic<int32_t> frames_ready;
    std::atomic<int32_t> ready[2];            // main, gsc: loaded, warm, frames mapped
    std::atomic<int32_t> failed[2];
    int32_t n_frames, w, h, step;
    int64_t t_present_ns[kRing];
};
static_assert(sizeof(std::atomic<int32_t>) == sizeof(int32_t), "futex word");
static_assert(std::atomic<int32_t>::is_always_lock_free, "shared atomics");

void fwait(std::atomic<int32_t>* a, int32_t v, int ms) {
    timespec ts{ms / 1000, (ms % 1000) * 1000000L};
    syscall(SYS_futex, reinterpret_cast<int32_t*>(a), FUTEX_WAIT, v, &ts, nullptr, 0);
}
void fwake(std::atomic<int32_t>* a) { syscall(SYS_futex, reinterpret_cast<int32_t*>(a), FUTEX_WAKE, INT_MAX, nullptr, nullptr, 0); }

Ctl* map_ctl(const std::string& path, bool create) {
    const int fd = open(path.c_str(), create ? (O_RDWR | O_CREAT | O_EXCL) : O_RDWR, 0600);
    if (fd < 0) throw std::runtime_error("cannot open " + path + ": " + std::strerror(errno));
    if (create && ftruncate(fd, sizeof(Ctl)) != 0) {
        close(fd);
        throw std::runtime_error("cannot size " + path);
    }
    void* p = mmap(nullptr, sizeof(Ctl), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (p == MAP_FAILED) throw std::runtime_error("cannot map " + path);
    return static_cast<Ctl*>(p);
}

struct Frames {           // the presented pictures (the child's view: copy-on-write private, so no stage can touch the other's)
    const uint8_t* base = nullptr;
    size_t bytes = 0;
    int n = 0, w = 0, h = 0, step = 0;
    cv::Mat at(int32_t seq) const {
        const int k = static_cast<int>(seq % n);
        return cv::Mat(h, w, CV_8UC3, const_cast<uint8_t*>(base) + static_cast<size_t>(k) * static_cast<size_t>(h) * static_cast<size_t>(step),
                       static_cast<size_t>(step));
    }
};
Frames map_frames(const std::string& path, const Ctl& c) {
    Frames f;
    f.n = c.n_frames, f.w = c.w, f.h = c.h, f.step = c.step;
    f.bytes = static_cast<size_t>(f.n) * static_cast<size_t>(f.h) * static_cast<size_t>(f.step);
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open " + path);
    void* p = mmap(nullptr, f.bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_POPULATE, fd, 0);
    close(fd);
    if (p == MAP_FAILED) throw std::runtime_error("cannot map " + path);
    f.base = static_cast<const uint8_t*>(p);
    return f;
}

// the clip's poses (probe_clip.py): k -> (n, e, d, roll, pitch, yaw)
std::vector<std::array<double, 6>> load_pose(const std::string& path) {
    std::vector<std::array<double, 6>> out;
    std::ifstream f(path);
    if (!f) throw std::runtime_error("no pose file " + path + " (tools/ros2/probe_clip.py writes it beside the clip)");
    std::string ln;
    while (std::getline(f, ln)) {
        if (ln.empty() || ln[0] == '#' || ln[0] == 'k') continue;
        int k;
        double t, v[6];
        if (std::sscanf(ln.c_str(), "%d,%lf,%lf,%lf,%lf,%lf,%lf,%lf", &k, &t, &v[0], &v[1], &v[2], &v[3], &v[4], &v[5]) != 8) continue;
        if (k < 0) continue;
        if (static_cast<size_t>(k) >= out.size()) out.resize(static_cast<size_t>(k) + 1, {NAN, NAN, NAN, NAN, NAN, NAN});
        for (int i = 0; i < 6; ++i) out[static_cast<size_t>(k)][static_cast<size_t>(i)] = v[i];
    }
    if (out.empty()) throw std::runtime_error("pose file " + path + " has no rows");
    return out;
}

using Args = std::map<std::string, std::string>;
std::string arg(const Args& a, const std::string& k, const std::string& def = "") {
    const auto it = a.find(k);
    return it == a.end() ? def : it->second;
}
double argd(const Args& a, const std::string& k, double def) {
    const std::string s = arg(a, k);
    return s.empty() ? def : std::atof(s.c_str());
}

// the result file a child writes (one line a record): "S key value", "M ...", "N ...", "C ..."
struct ResultWriter {
    explicit ResultWriter(std::string p) : path(std::move(p)) {}
    std::string path;
    std::ostringstream o;
    void scalar(const std::string& k, const std::string& v) {
        std::string vv;
        for (char c : v) vv += (c == '\n') ? ' ' : c;
        o << "S " << k << " " << vv << "\n";
    }
    void write() {
        const std::string tmp = path + ".tmp";
        {
            std::ofstream f(tmp);
            f << o.str();
        }
        std::rename(tmp.c_str(), path.c_str());
    }
};

// ======================================================================================================= the children
volatile sig_atomic_t g_child_term = 0;

// ---- --role main: the main net's frame (ml_vision_node / gate_detector_node's ml_frame), newest frame when free
// --role both: the two loops set up one after the other. Each builds an engine's context and records CUDA graphs, which must not run
// while the other does (ml_gsc_node builds its nodes one after the other too). Two processes: no contention, each holds its own.
std::mutex g_setup_mu;

int run_main(const Args& a) {
    ResultWriter rw{arg(a, "--result")};
    Ctl* ctl = nullptr;
    try {
        gsc::fast::set_green_sms(std::atoi(arg(a, "--gsc-green-sms", "0").c_str()));   // --gsc-green-sms (diagnostics; 0: off)
        gsc::fast::green_bind();          // this thread into the green context (off: nothing)
        ctl = map_ctl(arg(a, "--ctl"), false);
        const YAML::Node b = YAML::LoadFile(arg(a, "--bundle"));
        const YAML::Node d = b["vision"]["detector"];
        if (d["mode"].as<std::string>() != "learned") throw std::runtime_error("the bundle's detector is not learned");
        const gv2::DriverConfig dc = gv2_load::driver_config_from(YamlAcc(d));
        const YAML::Node n = d["net"];
        const std::string eng = arg(a, "--net-engine");
        gnet::DriverConfig nc = ml::driver_config(n, eng, nullptr, std::atoi(arg(a, "--net-dcc-threads", std::to_string(ml::kDefaultDccThreads)).c_str()));   // the node's net_dcc_threads
        nc.cuda_graph = arg(a, "--cuda-graph", "1") != "0";
        while (!ctl->frames_ready.load() && !ctl->stop.load()) usleep(2000);   // before the lock: GSC's set-up does not wait for the frames
        std::unique_lock<std::mutex> setup(g_setup_mu);
        gnet::LearnedFrameDriver net(nc);
        gv2::NetStageConfig sc = ml::stage_config(n);   // --net-refine 0|1 (the node's net_refine), --net-refine-foreign-bar
        ml::set_refine(sc, n, arg(a, "--net-refine", "0") != "0", std::atof(arg(a, "--net-refine-foreign-bar", "0.1").c_str()),
                       std::atof(arg(a, "--net-refine-max-range-m", "14").c_str()), ml::kRefineSigmaRawPx,
                       ml::kRefineSigmaRefinedPx);
        gv2::NetStage stage(dc, sc);
        const double deadline_ms = argd(a, "--frame-deadline-ms", 0.0);   // the node's frame_deadline_ms (0 off)
        const double shift_canvas = ml::label_shift_canvas(eng);
        const std::string upright = d["upright"] ? d["upright"].as<std::string>() : std::string("body");
        const double tilt = d["camera_tilt_rad"] ? d["camera_tilt_rad"].as<double>() : 0.0;
        std::vector<std::array<double, 6>> pose;
        if (upright == "level") pose = load_pose(arg(a, "--pose"));
        rw.scalar("device", net.runner().device_name());
        rw.scalar("trt_version", gnet::trt_version());
        rw.scalar("engine", eng);
        rw.scalar("rows", std::to_string(net.rows()) + (net.topk() ? " (top-K)" : " (every anchor)"));
        rw.scalar("upright", upright);
        const Frames fr = map_frames(arg(a, "--frames"), *ctl);
        {   // the first call's lazy costs before the clock starts (the warm-up excludes the rest)
            const cv::Mat warm = fr.at(0);
            const gnet::NetResult nr = net.infer(warm);
            (void)stage.frame(warm, ml::instances(nr, 0.0), nullptr);
        }
        setup.unlock();
        ctl->ready[0].store(1);
        int32_t last = -1;
        long n_err = 0;
        std::vector<std::string> rows;
        rows.reserve(8192);
        while (!ctl->stop.load() && !g_child_term) {
            const int32_t s = ctl->seq.load(std::memory_order_acquire);
            if (s <= last) {
                fwait(&ctl->seq, s, 20);
                continue;
            }
            last = s;                                          // the newest: the frames between were never taken (dropped)
            const cv::Mat img = fr.at(s);
            const int64_t t0 = now_ns(), c0 = thread_cpu_ns();
            double pre = NAN, inf = NAN, dec = NAN, stg = NAN;
            size_t n_inst = 0, n_sight = 0;
            int err = 0;
            try {
                std::optional<Upright> up;
                if (upright == "level") {
                    const auto& p = pose[static_cast<size_t>(s % static_cast<int32_t>(pose.size()))];
                    if (std::isfinite(p[3])) up = upright_from_rp(p[3], p[4], tilt);
                }
                stage.set_deadline(aigp::dl::Deadline::after(aigp::dl::clk::now(), deadline_ms));
                const gnet::NetResult nr = net.infer(img);
                const double sc = std::min(nc.input_w / static_cast<double>(img.cols), nc.input_h / static_cast<double>(img.rows));
                const gv2::NetStageResult sr = stage.frame(img, ml::instances(nr, shift_canvas / sc), up ? &*up : nullptr);
                pre = nr.ms_pre, inf = nr.ms_infer, dec = nr.ms_decode, stg = sr.total_ms;
                n_inst = sr.n_inst, n_sight = sr.sightings.size();
            } catch (const std::exception& e) {
                err = 1;
                if (++n_err <= 3) std::fprintf(stderr, "mode_probe main: frame %d: %s\n", s, e.what());
            }
            const int64_t t1 = now_ns(), c1 = thread_cpu_ns();
            char ln[256];
            std::snprintf(ln, sizeof ln, "M %d %lld %lld %lld %.4f %.4f %.4f %.4f %zu %zu %d", s, static_cast<long long>(t0),
                          static_cast<long long>(t1), static_cast<long long>(c1 - c0), pre, inf, dec, stg, n_inst, n_sight, err);
            rows.emplace_back(ln);
        }
        rw.scalar("errors", std::to_string(n_err));
        for (const auto& r : rows) rw.o << r << "\n";
        rw.scalar("ok", "1");
        rw.write();
        return 0;
    } catch (const std::exception& e) {
        rw.scalar("error", e.what());
        rw.write();
        if (ctl) ctl->failed[0].store(1);
        std::fprintf(stderr, "mode_probe main: %s\n", e.what());
        return 1;
    }
}

// ---- --role v3: V3's frame (vision_node: gate_detector_node's FrameDriver path), newest frame when free (--mode v3_gsc / v3)
// The node's construction: gv2::FrameDriver from the bundle's vision.detector with the node's v3_cuda and v3_classical_thread (the
// bundle's node_params gate_detector.*, as the node reads them); --gate-upright level takes the clip's pose for each frame's vertical,
// and the level frame of DET_V3_PARTIAL_LEVEL_MAX_TILT_DEG / the occlusion fit comes from the clip's pose too (the node takes the
// estimator's). Not reproduced: the rolling-shutter motion hint (DET_RS_CORRECT; the node's comes from the gyro): nullptr here.
// Its rows are the main role's "M" rows (pre / inf / dec NaN; stg the driver's total_ms), so the parent reads both the same way.
int run_v3(const Args& a) {
    ResultWriter rw{arg(a, "--result")};
    Ctl* ctl = nullptr;
    try {
        gsc::fast::set_green_sms(std::atoi(arg(a, "--gsc-green-sms", "0").c_str()));   // diagnostics, as the other roles (0: off)
        gsc::fast::green_bind();
        ctl = map_ctl(arg(a, "--ctl"), false);
        const YAML::Node b = YAML::LoadFile(arg(a, "--bundle"));
        const YAML::Node d = b["vision"]["detector"];
        if (d["mode"].as<std::string>() == "learned") throw std::runtime_error("the bundle's detector is learned, not V3 (a v3_gsc / v3 bundle)");
        gv2::DriverConfig dc = gv2_load::driver_config_from(YamlAcc(d));
        dc.v3_cuda = arg(a, "--v3-cuda", "1") != "0";                       // the node's v3_cuda (default true since 2026-11-17)
        dc.classical_thread = arg(a, "--v3-classical-thread", "1") != "0";  // the node's v3_classical_thread
        if (dc.v3_cuda) {                                                  // the node refuses to start without V3's GPU stages
            if (!dc.gpu) throw std::runtime_error("v3: v3_cuda on but the bundle's vision.detector.gpu is false (DET_V2_GPU=0)");
            const std::string gerr = gv2::v3_cuda_startup_error(true);
            if (!gerr.empty()) throw std::runtime_error("v3: " + gerr);
        }
        gv2::FrameDriver drv(dc);
        const bool partial_level = dc.frame.partial_level_max_tilt_deg > 0.0;
        const double deadline_ms = argd(a, "--frame-deadline-ms", 0.0);   // the node's frame_deadline_ms (0 off)
        const std::string upright = d["upright"] ? d["upright"].as<std::string>() : std::string("body");
        const double tilt = d["camera_tilt_rad"] ? d["camera_tilt_rad"].as<double>() : 0.0;
        const std::vector<std::array<double, 6>> pose = load_pose(arg(a, "--pose"));
        rw.scalar("device", gv2::v3_cuda_status());
        rw.scalar("v3_cuda", dc.v3_cuda ? "1" : "0");
        rw.scalar("v3_classical_thread", dc.classical_thread ? "1" : "0");
        rw.scalar("v3_threads", std::to_string(gv2::WorkPool::resolve(dc.detect.speed.threads)));
        rw.scalar("upright", upright);
        while (!ctl->frames_ready.load() && !ctl->stop.load()) usleep(2000);
        const Frames fr = map_frames(arg(a, "--frames"), *ctl);
        {   // the first call's lazy costs before the clock starts (the warm-up excludes the rest)
            const cv::Mat warm = fr.at(0);
            (void)drv.frame(warm, nullptr, nullptr, nullptr);
        }
        ctl->ready[0].store(1);
        int32_t last = -1;
        long n_err = 0, n_gpu_err = 0;
        std::vector<std::string> rows;
        rows.reserve(8192);
        while (!ctl->stop.load() && !g_child_term) {
            const int32_t s = ctl->seq.load(std::memory_order_acquire);
            if (s <= last) {
                fwait(&ctl->seq, s, 20);
                continue;
            }
            last = s;                                          // the newest: the frames between were never taken (dropped)
            const cv::Mat img = fr.at(s);
            const int64_t t0 = now_ns(), c0 = thread_cpu_ns();
            double stg = NAN;
            size_t n_cand = 0, n_sight = 0;
            int err = 0;
            try {
                const auto& p = pose[static_cast<size_t>(s % static_cast<int32_t>(pose.size()))];
                const bool has_rp = std::isfinite(p[3]) && std::isfinite(p[4]);
                std::optional<Upright> up, up_lv;
                if (upright == "level" && has_rp) up = upright_from_rp(p[3], p[4], tilt);
                if (partial_level && has_rp) up_lv = upright_from_rp(p[3], p[4], tilt);
                drv.set_deadline(aigp::dl::Deadline::after(aigp::dl::clk::now(), deadline_ms));
                const gv2::DriverFrame df = drv.frame(img, nullptr, up ? &*up : nullptr, up_lv ? &*up_lv : nullptr);
                if (df.gpu_error) ++n_gpu_err;
                stg = df.total_ms, n_cand = df.n_candidates, n_sight = df.sightings.size();
            } catch (const std::exception& e) {
                err = 1;
                if (++n_err <= 3) std::fprintf(stderr, "mode_probe v3: frame %d: %s\n", s, e.what());
            }
            const int64_t t1 = now_ns(), c1 = thread_cpu_ns();
            char ln[256];
            std::snprintf(ln, sizeof ln, "M %d %lld %lld %lld %.4f %.4f %.4f %.4f %zu %zu %d", s, static_cast<long long>(t0),
                          static_cast<long long>(t1), static_cast<long long>(c1 - c0), NAN, NAN, NAN, stg, n_cand, n_sight, err);
            rows.emplace_back(ln);
        }
        rw.scalar("errors", std::to_string(n_err));
        rw.scalar("gpu_error_frames", std::to_string(n_gpu_err));   // v3_cuda on, frames whose GPU stages ran on the CPU (frame_driver.cpp)
        for (const auto& r : rows) rw.o << r << "\n";
        rw.scalar("ok", "1");
        rw.write();
        return 0;
    } catch (const std::exception& e) {
        rw.scalar("error", e.what());
        rw.write();
        if (ctl) ctl->failed[0].store(1);
        std::fprintf(stderr, "mode_probe v3: %s\n", e.what());
        return 1;
    }
}

// ---- --role gsc: gsc_node's worker + chainer on the presented frames (the node's construction, its threading, its throttle)
int run_gsc(const Args& a) {
    ResultWriter rw{arg(a, "--result")};
    Ctl* ctl = nullptr;
    try {
        gsc::fast::set_green_sms(std::atoi(arg(a, "--gsc-green-sms", "0").c_str()));
        gsc::fast::green_bind();
        ctl = map_ctl(arg(a, "--ctl"), false);
        const YAML::Node b = YAML::LoadFile(arg(a, "--bundle"));
        const YAML::Node v = b["vision"];
        if (!v || !v["map_mode"] || !v["map_mode"].as<bool>())
            throw std::runtime_error("gsc: the bundle needs a `vision` section in map mode (--gate-source camera --gate-map)");
        const std::string repo = arg(a, "--repo");
        const std::string engine = arg(a, "--gsc-engine"), build_from = arg(a, "--gsc-onnx");
        const bool fp16 = arg(a, "--gsc-fp16", "1") != "0";
        const int threads = std::atoi(arg(a, "--gsc-threads", "4").c_str());
        const double max_hz = argd(a, "--gsc-max-hz", 30.0);
        const double deadline_ms = argd(a, "--frame-deadline-ms", 0.0);          // the node's frame_deadline_ms (0 off)
        const double frame_period_s = argd(a, "--frame-period-s", 1.0 / 30.0);   // the presented frames' period (the seq -> time of the throttle)
        const YAML::Node est = b["est"];
        const double tilt_deg = est["host"]["camera_tilt_rad"].as<double>() * 180.0 / M_PI;
        const auto lv = vec3(est["cam_offset"]);
        const gsc::Vec3 lever(lv[0], lv[1], lv[2]);
        std::vector<std::pair<std::string, gsc::Vec3>> gates;
        for (const auto& g : est["gates"]) {
            const auto p = vec3(g["p"]);
            gates.push_back({g["label"].as<std::string>(), gsc::Vec3(p[0], p[1], p[2])});
        }
        const gsc::Camera cam = gsc::load_camera(arg(a, "--gsc-cam"));
        const std::vector<std::array<double, 6>> pose = load_pose(arg(a, "--pose"));
        const bool had_engine = file_exists(engine);
        std::unique_lock<std::mutex> setup(g_setup_mu);
        const double t_load0 = mono();
        gsc::GscNetGpu net(engine, build_from, fp16, 0.3f, true);    // builds the engine from the ONNX when missing, as gsc_node
        if (!had_engine && !build_from.empty())   // the ONNX it was built from, for the launch's stale-engine warning (aigp_nodes/sha256.hpp)
            std::ofstream(engine + ".json") << "{\"sha256\": \"" << aigp::sha256_file(engine) << "\", \"onnx_sha256\": \"" << aigp::sha256_file(build_from)
                                            << "\", \"builder\": \"mode_probe (native/gsc/net/gsc_net.cpp build_engine)\"}\n";
        net.set_cuda_graph(arg(a, "--cuda-graph", "1") != "0");
        const double t_load = mono() - t_load0;
        if (!gsc::set_fast(true)) throw std::runtime_error("gsc: the real-time solver is not available (no CUDA device, or built without gsc_fast.cu)");
        gsc::set_fast_solve1(arg(a, "--gsc-fast-solve1", "0") != "0");             // GSC solver opt-ins (default off)
        gsc::set_fast_ncand(std::atoi(arg(a, "--gsc-fast-ncand", "0").c_str()));
        gsc::ChainConfig cc;
        cc.calib_json = repo + "/native/gsc/calib/gsc_e2l_calib.json";
        cc.print_png = repo + "/tools/ros2/venue/gate_face.png";
        cc.threads = threads;
        cc.inner = 1;
        cc.real = true;
        cc.set_name = "ros";
        gsc::Chain chain(cc);
        {   // gsc_node's warm-up: every lazy cost before the first frame
            std::vector<uint8_t> pic(640 * 360 * 3, 0);
            gsc::NetCells cells;
            std::vector<uint8_t> pic640;
            net.run(pic.data(), 640, 360, 640 * 3, cells, pic640);
            chain.publish(cam, cells.view(), pic640.data(), nullptr, 0);
        }
        {   // gsc_node's CUDA graphs, at set-up as there: the bundle's tap size and 640 x 360
            const YAML::Node vc = v["camera"];
            const int sw = vc && vc["width"] ? vc["width"].as<int>() : 1920, sh = vc && vc["height"] ? vc["height"].as<int>() : 1080;
            const int tw = v["tap_width"] ? v["tap_width"].as<int>() : 0;
            const int w = tw > 0 ? tw : sw, h = static_cast<int>(std::lround(static_cast<double>(sh) * w / sw));
            net.prepare_graphs({{w, h, w * 3}, {640, 360, 640 * 3}});
        }
        setup.unlock();
        rw.scalar("net_info", net.info());
        rw.scalar("engine", engine);
        rw.scalar("engine_built_here", had_engine ? "0" : "1");
        rw.scalar("load_s", std::to_string(t_load));
        rw.scalar("threads", std::to_string(threads));
        rw.scalar("max_hz", std::to_string(max_hz));
        while (!ctl->frames_ready.load() && !ctl->stop.load()) usleep(2000);
        const Frames fr = map_frames(arg(a, "--frames"), *ctl);
        ctl->ready[1].store(1);

        struct Netted {
            int32_t seq = 0;
            int64_t t_done = 0;
            gsc::NetCells cells;
            std::vector<uint8_t> pic640;
        };
        std::mutex mu, rmu;
        std::condition_variable cv;
        std::unique_ptr<Netted> slot;
        std::atomic<bool> quit{false};
        std::atomic<long> n_err{0}, n_replaced{0}, n_skipped{0}, n_att{0}, n_noatt{0};
        std::vector<std::string> rows;
        rows.reserve(16384);
        auto stopping = [&] { return ctl->stop.load() || g_child_term || quit.load(); };

        std::thread chainer([&] {
            gsc::fast::green_bind();
            while (true) {
                std::unique_ptr<Netted> n;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait_for(lk, std::chrono::milliseconds(20), [&] { return quit.load() || slot != nullptr; });
                    if (quit.load()) return;
                    if (!slot) continue;
                    n = std::move(slot);
                }
                const auto& p = pose[static_cast<size_t>(n->seq % static_cast<int32_t>(pose.size()))];
                gsc::Att att;
                const bool has_att = std::isfinite(p[0]) && std::isfinite(p[3]);
                if (has_att) att = gsc::att_record(gsc::R_nb_from_rpy(p[3], p[4], p[5]), gsc::Vec3(p[0], p[1], p[2]), tilt_deg, lever, gates);
                ++(has_att ? n_att : n_noatt);
                const int64_t t0 = now_ns(), c0 = thread_cpu_ns();
                const gsc::FastCounts f0 = gsc::fast_counts();
                gsc::ChainTiming ct;
                size_t n_inst = 0;
                int err = 0;
                try {
                    chain.set_deadline(aigp::dl::Deadline::after(aigp::dl::clk::now(), deadline_ms));
                    n_inst = chain.publish(cam, n->cells.view(), n->pic640.data(), has_att ? &att : nullptr, n->seq, &ct).size();
                } catch (const std::exception& e) {
                    err = 1;
                    if (++n_err <= 3) std::fprintf(stderr, "mode_probe gsc chain: frame %d: %s\n", n->seq, e.what());
                }
                const gsc::FastCounts f1 = gsc::fast_counts();
                const int64_t t1 = now_ns(), c1 = thread_cpu_ns();
                char ln[512];
                std::snprintf(ln, sizeof ln, "C %d %lld %lld %lld %.4f %.4f %.4f %.4f %.4f %.4f %.4f %d %d %.4f %.4f %.4f %.4f %lld %d %zu %d", n->seq,
                              static_cast<long long>(t0), static_cast<long long>(t1), static_cast<long long>(c1 - c0), ct.total, ct.prep, ct.s1,
                              ct.e2f_e2g, ct.r0p, ct.e2h, ct.decide, ct.n_groups, ct.n_e2h, (f1.gns_ippe - f0.gns_ippe) * 1e-6,
                              (f1.gns_sup - f0.gns_sup) * 1e-6, (f1.gns_ref - f0.gns_ref) * 1e-6, (f1.gns_print - f0.gns_print) * 1e-6,
                              static_cast<long long>(ct.gpu_rounds), has_att ? 1 : 0, n_inst, err);
                std::lock_guard<std::mutex> lk(rmu);
                rows.emplace_back(ln);
            }
        });

        // the worker (gsc_node::run): the newest frame at wake-up, the gsc_max_hz throttle (newest-frame: a frame presented less than
        // 0.75 / max_hz after the last one taken is skipped, never held), then the net
        int32_t last = -1, last_taken = -1;
        while (!stopping()) {
            const int32_t s = ctl->seq.load(std::memory_order_acquire);
            if (s <= last) {
                fwait(&ctl->seq, s, 20);
                continue;
            }
            if (last >= 0) n_skipped += s - last - 1;
            last = s;
            const int64_t t_take = now_ns();
            if (max_hz > 0 && last_taken >= 0 && (s - last_taken) * frame_period_s < 0.75 / max_hz) continue;
            last_taken = s;
            auto n = std::make_unique<Netted>();
            n->seq = s;
            const cv::Mat img = fr.at(s);
            const int64_t t0 = now_ns(), c0 = thread_cpu_ns();
            gsc::NetTiming nt;
            int err = 0;
            try {
                net.run(img.data, img.cols, img.rows, img.step, n->cells, n->pic640, &nt);
            } catch (const std::exception& e) {
                err = 1;
                if (++n_err <= 3) std::fprintf(stderr, "mode_probe gsc net: frame %d: %s\n", s, e.what());
            }
            const int64_t t1 = now_ns(), c1 = thread_cpu_ns();
            n->t_done = t1;
            char ln[384];
            std::snprintf(ln, sizeof ln, "N %d %lld %lld %lld %lld %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %d", s, static_cast<long long>(t_take),
                          static_cast<long long>(t0), static_cast<long long>(t1), static_cast<long long>(c1 - c0), nt.total, nt.gpu, nt.stage,
                          static_cast<double>(nt.h2d), static_cast<double>(nt.prep), static_cast<double>(nt.infer), static_cast<double>(nt.decode),
                          static_cast<double>(nt.d2h), err);
            {
                std::lock_guard<std::mutex> lk(rmu);
                rows.emplace_back(ln);
            }
            if (!err) {
                std::lock_guard<std::mutex> lk(mu);
                if (slot) ++n_replaced;
                slot = std::move(n);
            }
            cv.notify_all();
        }
        quit.store(true);
        cv.notify_all();
        chainer.join();
        rw.scalar("errors", std::to_string(n_err.load()));
        rw.scalar("replaced", std::to_string(n_replaced.load()));
        rw.scalar("skipped", std::to_string(n_skipped.load()));
        rw.scalar("att_frames", std::to_string(n_att.load()));
        rw.scalar("noatt_frames", std::to_string(n_noatt.load()));
        for (const auto& r : rows) rw.o << r << "\n";
        rw.scalar("ok", "1");
        rw.write();
        return 0;
    } catch (const std::exception& e) {
        rw.scalar("error", e.what());
        rw.write();
        if (ctl) ctl->failed[1].store(1);
        std::fprintf(stderr, "mode_probe gsc: %s\n", e.what());
        return 1;
    }
}

// ======================================================================================================= the parent
// the backstop (SIGALRM, timeout + 30 s): the children killed, our scratch removed, exit -- whatever the parent was blocked in
pid_t g_kids[2] = {-1, -1};
char g_scratch[3][512] = {{0}, {0}, {0}};          // ctl, frames, the directory
volatile sig_atomic_t g_sig = 0;

void on_alarm(int) {
    for (pid_t p : g_kids)
        if (p > 0) kill(p, SIGKILL);
    if (g_scratch[0][0]) unlink(g_scratch[0]);
    if (g_scratch[1][0]) unlink(g_scratch[1]);
    if (g_scratch[2][0]) rmdir(g_scratch[2]);
    static const char msg[] = "mode_probe: the backstop timeout fired; no verdict (the launch falls back to v3_gsc)\n";
    ssize_t r = write(2, msg, sizeof msg - 1);
    (void)r;
    _exit(3);
}
void on_term(int) { g_sig = 1; }

struct ChildResult {
    std::map<std::string, std::string> s;
    std::vector<std::vector<double>> m, n, c;
};
ChildResult read_result(const std::string& path) {
    ChildResult r;
    std::ifstream f(path);
    std::string ln;
    while (std::getline(f, ln)) {
        if (ln.size() < 2) continue;
        if (ln[0] == 'S') {
            const size_t sp = ln.find(' ', 2);
            r.s[ln.substr(2, sp == std::string::npos ? std::string::npos : sp - 2)] = sp == std::string::npos ? "" : ln.substr(sp + 1);
            continue;
        }
        std::istringstream is(ln.substr(2));
        std::vector<double> row;
        std::string tok;
        while (is >> tok) row.push_back(tok == "nan" || tok == "-nan" ? NAN : std::strtod(tok.c_str(), nullptr));
        (ln[0] == 'M' ? r.m : ln[0] == 'N' ? r.n : r.c).push_back(std::move(row));
    }
    return r;
}

std::string tail_of(const std::string& path, size_t n = 600) {
    std::ifstream f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    std::string s = ss.str();
    if (s.size() > n) s = "..." + s.substr(s.size() - n);
    return s;
}

// the inputs of the decision (the cache keeps them beside the measurements' JSON; a hit re-decides with the thresholds of now)
struct Decide {
    double camera_hz = NAN, main_presented = 0, main_processed = 0, main_p99 = NAN, gsc_rate = NAN, gsc_p99_lat = NAN, cpu_cores = NAN,
           online_cores = NAN, main_errors = 0, gsc_errors = 0, att_frac = NAN, gsc_solved = 0;
    std::string text() const {
        char b[512];
        std::snprintf(b, sizeof b, "%.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g\n", camera_hz, main_presented, main_processed,
                      main_p99, gsc_rate, gsc_p99_lat, cpu_cores, online_cores, main_errors, gsc_errors, att_frac, gsc_solved);
        return b;
    }
    bool from(const std::string& s) {
        std::istringstream is(s);
        double* f[] = {&camera_hz, &main_presented, &main_processed, &main_p99, &gsc_rate, &gsc_p99_lat, &cpu_cores, &online_cores, &main_errors,
                       &gsc_errors, &att_frac, &gsc_solved};
        for (double* x : f) {
            std::string t;
            if (!(is >> t)) return false;
            *x = std::strtod(t.c_str(), nullptr);
        }
        return true;
    }
};
struct Thresholds {
    double margin, min_main_frac, min_gsc_hz, gsc_p99_ms, cpu_frac, min_att_frac;
};

// the rules; reasons: why not ml_gsc (empty: ml_gsc), passed: the checks that held
// prim: the primary's name ("main": the main net; "v3": V3; "v1pv2": V1pV2); has_gsc false (--mode v3 / ml): no GSC child, its checks do not apply
void decide(const Decide& d, const Thresholds& th, std::vector<std::string>& reasons, std::vector<std::string>& passed,
            const std::string& prim = "main", bool has_gsc = true) {
    char b[512];
    const char* pn = prim.c_str();
    const double B = 1000.0 / d.camera_hz;
    const double frac = d.main_presented > 0 ? d.main_processed / d.main_presented : 0.0;
    std::snprintf(b, sizeof b, "%s: processed %.0f of %.0f presented frames (%.1f %%, need >= %.1f %%)", pn, d.main_processed, d.main_presented,
                  100 * frac, 100 * th.min_main_frac);
    (frac >= th.min_main_frac && d.main_presented > 0 ? passed : reasons).push_back(b);
    std::snprintf(b, sizeof b, "%s: p99 processing %.2f ms (need <= %.2f ms: budget %.2f ms at %.0f Hz x margin %.2f)", pn, d.main_p99,
                  B * th.margin, B, d.camera_hz, th.margin);
    (std::isfinite(d.main_p99) && d.main_p99 <= B * th.margin ? passed : reasons).push_back(b);
    if (has_gsc) {
        std::snprintf(b, sizeof b, "gsc: solved %.2f frames/s (need >= %.2f)", d.gsc_rate, th.min_gsc_hz);
        (std::isfinite(d.gsc_rate) && d.gsc_rate >= th.min_gsc_hz ? passed : reasons).push_back(b);
        std::snprintf(b, sizeof b, "gsc: p99 latency presentation -> solved %.1f ms (need <= %.1f ms)", d.gsc_p99_lat, th.gsc_p99_ms);
        (std::isfinite(d.gsc_p99_lat) && d.gsc_p99_lat <= th.gsc_p99_ms ? passed : reasons).push_back(b);
    }
    std::snprintf(b, sizeof b, "cpu: the %s used %.2f cores (need <= %.2f: %.2f x %.0f online)", has_gsc ? "detector processes" : "detector process",
                  d.cpu_cores, th.cpu_frac * d.online_cores, th.cpu_frac, d.online_cores);
    (std::isfinite(d.cpu_cores) && d.cpu_cores <= th.cpu_frac * d.online_cores ? passed : reasons).push_back(b);
    if (has_gsc) {
        std::snprintf(b, sizeof b, "gsc: %.1f %% of its solved frames had an estimator pose (need >= %.1f %%: without one it abstains and costs less)",
                      100 * d.att_frac, 100 * th.min_att_frac);
        (std::isfinite(d.att_frac) && d.att_frac >= th.min_att_frac ? passed : reasons).push_back(b);
    }
    std::snprintf(b, sizeof b, "errors: %s %.0f, gsc %.0f frame errors (need 0)", pn, d.main_errors, d.gsc_errors);
    (d.main_errors == 0 && d.gsc_errors == 0 ? passed : reasons).push_back(b);
}

std::string stamp_local() {
    const std::time_t t = std::time(nullptr);
    std::tm tm{};
    localtime_r(&t, &tm);
    char b[32];
    std::strftime(b, sizeof b, "%Y%m%d-%H%M%S", &tm);
    return b;
}
std::string iso_utc() {
    const std::time_t t = std::time(nullptr);
    std::tm tm{};
    gmtime_r(&t, &tm);
    char b[32];
    std::strftime(b, sizeof b, "%Y-%m-%dT%H:%M:%SZ", &tm);
    return b;
}

bool write_text(const std::string& path, const std::string& text) {
    try {
        if (fs::path(path).has_parent_path()) fs::create_directories(fs::path(path).parent_path());
    } catch (const std::exception&) {
        return false;
    }
    const std::string tmp = path + ".tmp" + std::to_string(getpid());
    {
        std::ofstream f(tmp);
        if (!f) return false;
        f << text;
        if (!f) return false;
    }
    return std::rename(tmp.c_str(), path.c_str()) == 0;
}
std::string read_text(const std::string& path) {
    std::ifstream f(path);
    if (!f) return "";
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// our own scratch directories left by a probe that was killed (its pid gone): /dev/shm/aigp_mode_probe.<pid>.*
void sweep_stale(const std::string& root) {
    DIR* d = opendir(root.c_str());
    if (!d) return;
    const std::string pre = "aigp_mode_probe.";
    while (dirent* e = readdir(d)) {
        const std::string nm = e->d_name;
        if (nm.compare(0, pre.size(), pre) != 0) continue;
        const long pid = std::atol(nm.c_str() + pre.size());
        if (pid <= 0 || (kill(static_cast<pid_t>(pid), 0) == 0 || errno != ESRCH)) continue;
        const std::string dir = root + "/" + nm;
        for (const char* f : {"/ctl", "/frames"}) unlink((dir + f).c_str());
        for (const char* f : {"/main.res", "/gsc.res", "/main.res.tmp", "/gsc.res.tmp"}) unlink((dir + f).c_str());
        rmdir(dir.c_str());
    }
    closedir(d);
}

int run_parent(const Args& a, const std::string& self) {
    const int64_t T0 = now_ns();
    const double timeout_s = argd(a, "--timeout-s", 120.0);
    const int64_t deadline = T0 + static_cast<int64_t>(timeout_s * 1e9);
    signal(SIGALRM, on_alarm);
    alarm(static_cast<unsigned>(std::max(1.0, timeout_s + 30.0)));
    signal(SIGTERM, on_term);
    signal(SIGINT, on_term);
    signal(SIGHUP, on_term);
    signal(SIGPIPE, SIG_IGN);

    const double warmup_s = argd(a, "--warmup-s", 3.0), measure_s = argd(a, "--measure-s", 10.0);
    const bool force = arg(a, "--force", "0") != "0" && arg(a, "--force", "0") != "false";
    const std::string bundle = arg(a, "--bundle"), repo = arg(a, "--repo"), clip = arg(a, "--clip");
    const std::string pose_path = arg(a, "--pose", clip + ".pose.csv");
    const int net_topk = std::atoi(arg(a, "--net-topk", std::to_string(ml::kDefaultTopK)).c_str());
    const double gsc_max_hz = argd(a, "--gsc-max-hz", 30.0);
    const int gsc_threads = std::atoi(arg(a, "--gsc-threads", "4").c_str());
    const std::string gsc_fp16 = arg(a, "--gsc-fp16", "1") != "0" ? "1" : "0";
    const int clip_max = std::atoi(arg(a, "--clip-max-frames", "150").c_str());
    const std::string form = arg(a, "--form", "two");
    const bool one = form == "one";              // ml_gsc_node: the main net and GSC as threads of ONE process (one CUDA context)
    // --mode (2026-11-23): the detector mode timed. ml_gsc (the default: the main net + GSC, as before); v3_gsc (V3, vision_node, beside
    // gsc_node: two processes, as the live graph); v3 (V3 alone, no GSC child: the GSC checks do not apply)
    // ml (2026-12-06): the main net alone (ml_vision_node, no GSC child); v1pv2_gsc (2026-12-06): V1pV2 (vision_node, no V3 arms) beside
    // gsc_node, timed exactly as v3_gsc (the classical driver is built from the bundle, which holds the arms or not)
    const std::string mode = arg(a, "--mode", "ml_gsc");
    const bool v3p = mode == "v3_gsc" || mode == "v3" || mode == "v1pv2_gsc";   // a classical primary (vision_node's FrameDriver)
    const bool has_gsc = mode != "v3" && mode != "ml";
    const std::string prim = mode == "v1pv2_gsc" ? "v1pv2" : v3p ? "v3" : "main";   // the primary's name in the reasons
    const std::string prim_det = mode == "v1pv2_gsc" ? "V1pV2" : "V3";            // a classical mode's --gate-detector
    const int gsc_green_sms = std::atoi(arg(a, "--gsc-green-sms", "0").c_str());   // diagnostics: each child's work in a green context of N SMs
    const std::string fast_solve1 = arg(a, "--gsc-fast-solve1", "0") != "0" ? "1" : "0";   // the GSC solver's opt-ins, passed to the child
    const int fast_ncand = std::max(0, std::atoi(arg(a, "--gsc-fast-ncand", "0").c_str()));
    const std::string cuda_graph = arg(a, "--cuda-graph", "1") != "0" ? "1" : "0";   // both nets' CUDA graph, passed to the children
    const double frame_deadline_ms = argd(a, "--frame-deadline-ms", 33.3);          // the nodes' frame_deadline_ms, passed to the children
    const long online = sysconf(_SC_NPROCESSORS_ONLN);
    const std::string stamp = stamp_local() + "-" + std::to_string(getpid());

    std::vector<std::string> errors;            // anything that is not a measurement (the run is not cached)
    Kv inputs, meas;
    Decide dd;
    dd.online_cores = static_cast<double>(online);
    Thresholds th{argd(a, "--margin", 0.85), argd(a, "--min-main-frac", 0.98), argd(a, "--min-gsc-hz", 0.0), argd(a, "--gsc-p99-ms", 0.0),
                  argd(a, "--cpu-frac", 0.75), argd(a, "--min-att-frac", 0.9)};
    std::string camera_hz_src = "arg", out_dir = arg(a, "--out-dir"), cache_dir = arg(a, "--cache-dir"), main_engine, gsc_engine, gsc_onnx,
                gsc_cam, key_text, key, cached_from, measurements_json = "null", for60 = "null";
    bool cached = false;
    double cached_age_s = -1.0;                 // the cache entry's age, from its stamp file's mtime
    std::string pmode = power_mode(), gfreq = gpu_freq_text();
    std::string trt = gnet::trt_version();       // the library loaded (no CUDA context in the parent)
    std::string j_main, j_main_json, j_gsc, j_onnx, j_clip, j_pose;
    std::string scratch, ctl_path, frames_path, log_main, log_gsc;
    Ctl* ctl = nullptr;
    pid_t kids[2] = {-1, -1};
    std::string dev_name;
    double t_ready_s = NAN;

    auto key_of = [&]() {
        std::ostringstream k;
        k << kProbeVersion << "|main " << fnv_file(main_engine) << " " << fnv_file(main_engine + ".json") << "|gsc " << fnv_file(gsc_engine)
          << "|clip " << fnv_file(clip) << " " << fnv_file(pose_path) << "|hz " << dd.camera_hz << "|pm " << pmode << "|cores " << online
          << "|gpu " << gpu_freq_cap_text() << "|trt " << trt << "|warm " << warmup_s << " meas " << measure_s << " topk " << net_topk << " gthr " << gsc_threads << " ghz "
          << gsc_max_hz << " fp16 " << gsc_fp16 << " clipmax " << clip_max << (one ? " form one" : "")
          << (gsc_green_sms > 0 ? " green " + std::to_string(gsc_green_sms) : std::string()) << " deadline " << frame_deadline_ms
          << " graph " << cuda_graph << " mode " << mode << " v3cuda " << arg(a, "--v3-cuda", "1") << " v3ct " << arg(a, "--v3-classical-thread", "1")
          << " solve1 " << fast_solve1 << " ncand " << fast_ncand << " cam " << arg(a, "--gsc-cam") << " gonnx "
          << fnv_file(gsc_onnx) << " th " << th.margin << " " << th.min_main_frac << " " << th.min_gsc_hz << " " << th.gsc_p99_ms << " " << th.cpu_frac << " "
          << th.min_att_frac;
        try {
            const YAML::Node b = YAML::LoadFile(bundle);
            YAML::Emitter e;
            if (v3p) e << b["vision"]["detector"] << b["vision"]["tap_width"];        // V3: its whole configuration
            else e << b["vision"]["detector"]["net"] << b["vision"]["tap_width"] << b["vision"]["detector"]["upright"];
            k << "|net " << fnv_text(e.c_str());
        } catch (const std::exception&) {
        }
        key_text = k.str();
        return fnv_text(key_text);
    };

    try {
        for (const char* k : {"--bundle", "--repo", "--clip"})
            if (arg(a, k).empty()) throw std::runtime_error(std::string("usage: ") + k + " is required");
        if (form != "one" && form != "two") throw std::runtime_error("usage: --form " + form + ": two | one");
        const YAML::Node b = YAML::LoadFile(bundle);
        const YAML::Node v = b["vision"];
        if (mode != "ml_gsc" && mode != "v3_gsc" && mode != "v3" && mode != "ml" && mode != "v1pv2_gsc")
            throw std::runtime_error("usage: --mode " + mode + ": ml_gsc | v3_gsc | v3 | ml | v1pv2_gsc");
        if (one && mode != "ml_gsc")
            throw std::runtime_error("usage: --form one is ml_gsc_node's (ml_gsc only); " + mode + " runs " + (v3p ? "vision_node" : "ml_vision_node") +
                                     (has_gsc ? " + gsc_node" : ""));
        if (!v || !v["detector"]) throw std::runtime_error("the bundle " + bundle + " has no vision.detector");
        if (!v3p && v["detector"]["mode"].as<std::string>() != "learned")
            throw std::runtime_error("the bundle " + bundle + " is not an " + mode + " bundle (its detector is not learned)");
        if (v3p && v["detector"]["mode"].as<std::string>() == "learned")
            throw std::runtime_error("the bundle " + bundle + " is not a " + mode + " bundle (its detector is learned, not " + prim_det + ")");
        if (v3p && b["argv"] && b["argv"].IsSequence()) {   // V3 and V1pV2 are one driver (V3 = V1pV2 + the arms): the bundle's option says which
            std::string gd;
            for (std::size_t i = 0; i + 1 < b["argv"].size(); ++i)
                if (b["argv"][i].as<std::string>() == "--gate-detector") gd = b["argv"][i + 1].as<std::string>();
            if (!gd.empty() && gd != prim_det)
                throw std::runtime_error("the bundle " + bundle + " is not a " + mode + " bundle (it was made with --gate-detector " + gd + ", not " + prim_det + ")");
        }
        if (!v["map_mode"] || !v["map_mode"].as<bool>()) throw std::runtime_error("the bundle has no camera in map mode (--gate-source camera --gate-map)");
        // the camera rate: --camera-hz, else the bundle's camera fps, else 30
        dd.camera_hz = argd(a, "--camera-hz", 0.0);
        if (!(dd.camera_hz > 0)) {
            if (v["camera"] && v["camera"]["fps"] && v["camera"]["fps"].as<double>() > 0) {
                dd.camera_hz = v["camera"]["fps"].as<double>();
                camera_hz_src = "bundle vision.camera.fps";
            } else {
                dd.camera_hz = 30.0;
                camera_hz_src = "default";
            }
        }
        if (th.min_gsc_hz <= 0) th.min_gsc_hz = 0.95 * std::min(gsc_max_hz > 0 ? gsc_max_hz : dd.camera_hz, dd.camera_hz);
        if (th.gsc_p99_ms <= 0) {      // the rows must reach the fusion fresh: the estimator's out-of-sequence window less 50 ms for the camera
            const YAML::Node st = b["est"]["settings"];
            const double oosm = (st && st["oosm_s"] && !st["oosm_s"].IsNull()) ? st["oosm_s"].as<double>() : 0.0;
            th.gsc_p99_ms = oosm > 0 ? oosm * 1e3 - 50.0 : 40.0 + 1e3 / 30.0;   // gsc_node's max_age 40 ms + the primary's slack
        }
        if (out_dir.empty()) {
            const std::string rd = b["log"] && b["log"]["runs_dir"] ? b["log"]["runs_dir"].as<std::string>() : std::string();
            out_dir = rd.empty() ? std::string("/tmp/aigp_mode_probe") : rd + "/mode_probe";
        }
        if (cache_dir.empty()) {
            const std::string h = home_dir();
            cache_dir = (h.empty() ? std::string("/tmp") : h) + "/.cache/aigp/mode_probe";
        }
        // the engines, as the nodes resolve them
        if (!v3p) main_engine = ml::engine_path(v["detector"]["net"], arg(a, "--net-engine"), repo, net_topk);   // throws when missing (the node refuses)
        auto in_repo = [&](const std::string& p) { return (p.empty() || p[0] == '/') ? p : repo + "/" + p; };
        if (has_gsc) {   // GSC's engine (--mode v3: no GSC)
        const std::string onnx = in_repo(arg(a, "--gsc-onnx").empty() ? std::string("models/learned/gsc_e2l_640x384.qb_int8.onnx") : arg(a, "--gsc-onnx"));
        gsc_engine = in_repo(arg(a, "--gsc-engine"));
        const bool fp16 = gsc_fp16 == "1";
        if (ends_with(onnx, ".engine") || ends_with(onnx, ".plan")) {
            if (gsc_engine.empty()) gsc_engine = onnx;
        } else {
            if (gsc_engine.empty()) gsc_engine = onnx.substr(0, onnx.size() - (ends_with(onnx, ".onnx") ? 5 : 0)) + (ends_with(onnx, ".qb_int8.onnx") ? ".int8.engine" : fp16 ? ".fp16.engine" : ".fp32.engine");
            gsc_onnx = onnx;
        }
        if (!file_exists(gsc_engine) && (gsc_onnx.empty() || !file_exists(gsc_onnx)))
            throw std::runtime_error("gsc: no E2 L engine at " + gsc_engine + " and no ONNX to build it from (gsc_onnx:=PATH)");
        }
        // GSC's camera, as gsc_node resolves it (gsc_cam: "", a name or a file)
        if (has_gsc) {
            const std::string cam = arg(a, "--gsc-cam");
            const YAML::Node wp = v["detector"]["worker_params"];
            auto wp_get = [&](const std::string& name) -> std::string {
                if (!wp || !wp.IsSequence()) return "";
                for (const auto& e : wp)
                    if (e.IsSequence() && e.size() >= 2 && e[0].as<std::string>() == name) return e[1].IsNull() ? "" : e[1].as<std::string>();
                return "";
            };
            const std::string cal = repo + "/calibration/";
            if (cam.empty()) {
                if (wp_get("DET_CALIB") == "0" || wp_get("DET_CALIB") == "false") throw std::runtime_error("gsc: the detector runs the sim pinhole (DET_CALIB=0): give gsc_cam:=NAME|FILE");
                gsc_cam = in_repo(wp_get("DET_CALIB_JSON"));
                if (gsc_cam.empty()) {
                    std::string drone = wp_get("AIGP_DRONE");
                    if (drone.empty()) {
                        std::ifstream f(home_dir() + "/.drone_name");
                        std::getline(f, drone);
                        while (!drone.empty() && (drone.back() == '\r' || drone.back() == ' ' || drone.back() == '\t')) drone.pop_back();
                    }
                    if (drone.empty())
                        throw std::runtime_error("gsc: no drone is named: neither the AIGP_DRONE parameter (the bundle's detector worker_params) "
                                                 "nor " + home_dir() + "/.drone_name says which drone's calibration to use (or give gsc_cam:=NAME|FILE)");
                    gsc_cam = cal + drone + "/camera_intrinsics.json";
                }
            } else {
                const std::string named = cal + cam + "/camera_intrinsics.json";
                gsc_cam = cam == "gollum_old" ? cal + "gollum/archive/2026-09-21_before_recal/camera_intrinsics.json" : file_exists(named) ? named : in_repo(cam);
            }
            if (!file_exists(gsc_cam)) throw std::runtime_error("gsc: no calibration file " + gsc_cam + " (gsc_cam:=NAME|FILE)");
        }
        if (!file_exists(clip)) throw std::runtime_error("no clip " + clip + " (probe_clip:=FILE; tools/ros2/probe_clip.py makes one)");
        if (!file_exists(pose_path)) throw std::runtime_error("no pose file " + pose_path + " beside the clip: GSC would abstain and its cost be understated");

        // ---- the cache
        key = key_of();
        const std::string cfile = cache_dir + "/" + key;
        if (!force && file_exists(cfile + ".decide.txt") && file_exists(cfile + ".measurements.json") && file_exists(cfile + ".pass.txt")) {
            Decide c;
            if (c.from(read_text(cfile + ".decide.txt"))) {
                dd = c;
                measurements_json = read_text(cfile + ".measurements.json");
                while (!measurements_json.empty() && (measurements_json.back() == '\n' || measurements_json.back() == ' ')) measurements_json.pop_back();
                for60 = read_text(cfile + ".for60.json");
                if (for60.empty()) for60 = "null";
                cached = true;
                std::istringstream st(read_text(cfile + ".stamp.txt"));
                std::getline(st, cached_from);
                std::getline(st, dev_name);
                struct stat sb;
                if (stat((cfile + ".stamp.txt").c_str(), &sb) == 0) cached_age_s = std::difftime(std::time(nullptr), sb.st_mtime);
            }
        }

        if (!cached) {
            // ---- the scratch directory (ours alone; removed at the end), the control block, the children
            sweep_stale("/dev/shm");
            std::string root = access("/dev/shm", W_OK) == 0 ? "/dev/shm" : "/tmp";
            std::string tmpl = root + "/aigp_mode_probe." + std::to_string(getpid()) + ".XXXXXX";
            std::vector<char> tb(tmpl.begin(), tmpl.end());
            tb.push_back(0);
            if (!mkdtemp(tb.data())) throw std::runtime_error("cannot make a scratch directory in " + root);
            scratch = tb.data();
            ctl_path = scratch + "/ctl";
            frames_path = scratch + "/frames";
            std::snprintf(g_scratch[0], sizeof g_scratch[0], "%s", ctl_path.c_str());
            std::snprintf(g_scratch[1], sizeof g_scratch[1], "%s", frames_path.c_str());
            std::snprintf(g_scratch[2], sizeof g_scratch[2], "%s", scratch.c_str());
            ctl = map_ctl(ctl_path, true);
            ctl->magic = kMagic;
            ctl->seq.store(-1);
            ctl->stop.store(0);
            ctl->frames_ready.store(0);
            for (int i = 0; i < 2; ++i) ctl->ready[i].store(0), ctl->failed[i].store(0);
            try {
                fs::create_directories(out_dir);
            } catch (const std::exception&) {
            }
            const std::string logs = access(out_dir.c_str(), W_OK) == 0 ? out_dir : scratch;
            log_main = logs + "/probe_" + stamp + ".main.log";
            log_gsc = one ? log_main : logs + "/probe_" + stamp + ".gsc.log";
            if (!has_gsc) ctl->ready[1].store(1);      // --mode v3 / ml: no GSC child to wait for
            for (int r = 0; r < (one || !has_gsc ? 1 : 2); ++r) {    // --form one: one child, both roles; --mode v3 / ml: the primary alone (kids[1] stays -1)
                std::vector<std::string> av = {self, "--role", one ? "both" : (r == 0 ? (v3p ? "v3" : "main") : "gsc"), "--ctl", ctl_path, "--frames", frames_path, "--result",
                                               scratch + (r == 0 ? "/main.res" : "/gsc.res"), "--bundle", bundle, "--repo", repo, "--pose", pose_path,
                                               "--net-engine", main_engine, "--gsc-engine", gsc_engine, "--gsc-onnx", gsc_onnx, "--gsc-fp16", gsc_fp16,
                                               "--gsc-threads", std::to_string(gsc_threads), "--gsc-max-hz", std::to_string(gsc_max_hz), "--gsc-cam", gsc_cam};
                if (one) av.insert(av.end(), {"--result-gsc", scratch + "/gsc.res"});
                av.insert(av.end(), {"--gsc-green-sms", std::to_string(gsc_green_sms), "--gsc-fast-solve1", fast_solve1, "--gsc-fast-ncand", std::to_string(fast_ncand),
                                     "--cuda-graph", cuda_graph, "--frame-deadline-ms", std::to_string(frame_deadline_ms),
                                     "--net-refine", arg(a, "--net-refine", "0") != "0" ? "1" : "0", "--net-refine-foreign-bar", arg(a, "--net-refine-foreign-bar", "0.1"),
                                     "--net-refine-max-range-m", arg(a, "--net-refine-max-range-m", "14"),
                                     "--net-dcc-threads", arg(a, "--net-dcc-threads", std::to_string(ml::kDefaultDccThreads)),
                                     "--frame-period-s", std::to_string(1.0 / std::max(1.0, dd.camera_hz)),
                                     "--v3-cuda", arg(a, "--v3-cuda", "1") != "0" ? "1" : "0",
                                     "--v3-classical-thread", arg(a, "--v3-classical-thread", "1") != "0" ? "1" : "0"});
                const std::string lg = r == 0 ? log_main : log_gsc;
                const pid_t pid = fork();
                if (pid < 0) throw std::runtime_error("fork failed");
                if (pid == 0) {
                    prctl(PR_SET_PDEATHSIG, SIGKILL);              // the child dies with the probe, whatever kills it
                    const int fd = open(lg.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
                    if (fd >= 0) dup2(fd, 1), dup2(fd, 2);
                    std::vector<char*> cav;
                    for (auto& s : av) cav.push_back(const_cast<char*>(s.c_str()));
                    cav.push_back(nullptr);
                    execv(self.c_str(), cav.data());
                    _exit(127);
                }
                kids[r] = g_kids[r] = pid;
            }

            // ---- the clip, decoded once (meanwhile the children load their engines): raw BGR tap frames
            int tap_w = 960;
            try {
                tap_w = v["tap_width"].as<int>();
            } catch (const std::exception&) {
            }
            if (tap_w <= 0) tap_w = 960;
            const int tap_h = tap_w * 9 / 16;
            {
                cv::VideoCapture cap(clip);
                if (!cap.isOpened()) throw std::runtime_error("cannot open the clip " + clip);
                const int fd = open(frames_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
                if (fd < 0) throw std::runtime_error("cannot write " + frames_path);
                cv::Mat img, tap;
                int n = 0;
                while (n < clip_max && cap.read(img)) {
                    if (now_ns() > deadline || g_sig) {
                        close(fd);
                        throw std::runtime_error(g_sig ? "interrupted" : "timeout while decoding the clip");
                    }
                    if (img.cols != tap_w || img.rows != tap_h) cv::resize(img, tap, cv::Size(tap_w, tap_h), 0, 0, cv::INTER_LINEAR);
                    else tap = img;
                    if (!tap.isContinuous()) tap = tap.clone();
                    const size_t nb = static_cast<size_t>(tap_w) * static_cast<size_t>(tap_h) * 3;
                    size_t off = 0;
                    while (off < nb) {
                        const ssize_t w = write(fd, tap.data + off, nb - off);
                        if (w <= 0) {
                            close(fd);
                            throw std::runtime_error("cannot write the frames (" + frames_path + "): " + std::strerror(errno));
                        }
                        off += static_cast<size_t>(w);
                    }
                    ++n;
                }
                close(fd);
                if (n < 10) throw std::runtime_error("the clip " + clip + " has " + std::to_string(n) + " frames (need >= 10)");
                ctl->n_frames = n, ctl->w = tap_w, ctl->h = tap_h, ctl->step = tap_w * 3;
                meas.push_back({"clip_frames", jint(n)});
                meas.push_back({"tap", jstr(std::to_string(tap_w) + "x" + std::to_string(tap_h))});
            }
            ctl->frames_ready.store(1);

            // ---- both children ready (engines loaded or built, warm), else their error
            const int64_t ready_by = deadline - static_cast<int64_t>((warmup_s + measure_s + 8.0) * 1e9);
            int st;
            while (!(ctl->ready[0].load() && ctl->ready[1].load())) {
                for (int r = 0; r < 2; ++r)
                    if (ctl->failed[r].load() || (kids[r] > 0 && waitpid(kids[r], &st, WNOHANG) == kids[r])) {
                        if (!ctl->failed[r].load()) kids[r] = g_kids[r] = -1;     // reaped
                        const ChildResult cr = read_result(scratch + (r == 0 ? "/main.res" : "/gsc.res"));
                        throw std::runtime_error(std::string(r == 0 ? "main" : "gsc") + " process failed before measuring: " +
                                                 (cr.s.count("error") ? cr.s.at("error") : tail_of(r == 0 ? log_main : log_gsc)));
                    }
                if (g_sig) throw std::runtime_error("interrupted");
                if (now_ns() > ready_by)
                    throw std::runtime_error("timeout: the processes were not ready (engines loaded/built) " + jnum(static_cast<double>(now_ns() - T0) * 1e-9) +
                                             " s into the probe's " + jnum(timeout_s) + " s, which must leave " + jnum(warmup_s + measure_s + 8.0) +
                                             " s for the warm-up, the measurement and the stop (main " + (ctl->ready[0].load() ? "ready" : "loading") +
                                             ", gsc " + (ctl->ready[1].load() ? "ready" : "loading") + ")");
                usleep(10000);
            }
            t_ready_s = static_cast<double>(now_ns() - T0) * 1e-9;

            // ---- present at the camera rate: warm-up, the window, a short tail (so the window's last frames can be taken)
            const int64_t period = static_cast<int64_t>(std::llround(1e9 / dd.camera_hz));
            const int64_t tp0 = now_ns() + 20000000LL;
            const int64_t tw0 = tp0 + static_cast<int64_t>(warmup_s * 1e9), tw1 = tw0 + static_cast<int64_t>(measure_s * 1e9);
            const int64_t t_end = tw1 + 500000000LL;
            int32_t s0 = -1, s1 = -1;
            long long k0[2] = {0, 0}, k1[2] = {0, 0};
            std::pair<long long, long long> sy0{0, 0}, sy1{0, 0};
            std::vector<std::pair<int64_t, long long>> samples;     // (t, both children's ticks) in the window
            std::vector<double> gload;
            const std::vector<std::string> gfiles = gpu_load_files();
            int64_t t_next_sample = 0;
            int64_t tw0_real = 0, tw1_real = 0;
            for (int32_t i = 0;; ++i) {
                const int64_t target = tp0 + static_cast<int64_t>(i) * period;
                sleep_until_ns(target);
                const int64_t tp = now_ns();
                ctl->t_present_ns[i % kRing] = tp;
                ctl->seq.store(i, std::memory_order_release);
                fwake(&ctl->seq);
                if (s0 < 0 && tp >= tw0) {
                    s0 = i, tw0_real = tp;
                    for (int r = 0; r < 2; ++r) k0[r] = kids[r] > 0 ? proc_ticks(kids[r]) : 0;
                    sy0 = sys_ticks();
                }
                if (s0 >= 0 && s1 < 0 && tp >= tw1) {
                    s1 = i, tw1_real = tp;
                    for (int r = 0; r < 2; ++r) k1[r] = kids[r] > 0 ? proc_ticks(kids[r]) : 0;
                    sy1 = sys_ticks();
                }
                if (tp >= t_end) break;
                if (tp >= t_next_sample) {
                    t_next_sample = tp + 100000000LL;
                    for (int r = 0; r < 2; ++r)
                        if (kids[r] > 0 && waitpid(kids[r], &st, WNOHANG) == kids[r]) {
                            kids[r] = g_kids[r] = -1;
                            throw std::runtime_error(std::string(r == 0 ? "main" : "gsc") + " process died while measuring (" +
                                                     (WIFSIGNALED(st) ? "signal " + std::to_string(WTERMSIG(st)) : "exit " + std::to_string(WEXITSTATUS(st))) +
                                                     "): " + tail_of(r == 0 ? log_main : log_gsc));
                        }
                    if (s0 >= 0 && s1 < 0) {
                        samples.push_back({tp, proc_ticks(kids[0]) + (kids[1] > 0 ? proc_ticks(kids[1]) : 0)});
                        for (const auto& g : gfiles) {
                            const std::string t = read_first_line(g);
                            if (!t.empty()) gload.push_back(std::atof(t.c_str()) / 10.0);   // 0..1000 -> %
                        }
                    }
                    if (g_sig) throw std::runtime_error("interrupted");
                    if (tp > deadline) throw std::runtime_error("timeout while measuring");
                }
            }
            ctl->stop.store(1);
            fwake(&ctl->seq);
            // ---- the children's results
            const int64_t wait_by = std::min<int64_t>(deadline, now_ns() + static_cast<int64_t>(15000000000LL));
            for (int r = 0; r < 2; ++r) {
                while (kids[r] > 0) {
                    const pid_t w = waitpid(kids[r], &st, WNOHANG);
                    if (w == kids[r]) {
                        kids[r] = g_kids[r] = -1;
                        if (!WIFEXITED(st) || WEXITSTATUS(st) != 0)
                            errors.push_back(std::string(r == 0 ? "main" : "gsc") + " process ended badly (" +
                                             (WIFSIGNALED(st) ? "signal " + std::to_string(WTERMSIG(st)) : "exit " + std::to_string(WEXITSTATUS(st))) + ")");
                        break;
                    }
                    if (now_ns() > wait_by) {
                        kill(kids[r], SIGKILL);
                        waitpid(kids[r], &st, 0);
                        kids[r] = g_kids[r] = -1;
                        errors.push_back(std::string(r == 0 ? "main" : "gsc") + " process did not finish after the stop: killed (timeout)");
                        break;
                    }
                    usleep(5000);
                }
            }
            const ChildResult cm = read_result(scratch + "/main.res"), cg = read_result(scratch + "/gsc.res");
            for (const auto* cr : {&cm, &cg})
                if ((cr == &cm || has_gsc) && !cr->s.count("ok")) errors.push_back(std::string(cr == &cm ? "main" : "gsc") + ": no result" + (cr->s.count("error") ? ": " + cr->s.at("error") : ""));
            const double win_s = static_cast<double>(tw1_real - tw0_real) * 1e-9;
            auto tpres = [&](double seq) { return ctl->t_present_ns[static_cast<int32_t>(seq) % kRing]; };
            auto in_win = [&](double seq) { return seq >= s0 && seq < s1; };
            // main: M seq t0 t1 cpu pre inf dec stg n_inst n_sight err
            std::vector<double> m_proc, m_lat, m_wait, m_cpu, m_pre, m_inf, m_dec, m_stg, m_inst;
            long m_err = 0;
            for (const auto& r : cm.m) {
                if (r.size() < 11 || !in_win(r[0])) continue;
                if (r[10] != 0) {
                    ++m_err;
                    continue;
                }
                m_proc.push_back((r[2] - r[1]) * 1e-6);
                m_lat.push_back((r[2] - static_cast<double>(tpres(r[0]))) * 1e-6);
                m_wait.push_back((r[1] - static_cast<double>(tpres(r[0]))) * 1e-6);
                m_cpu.push_back(r[3] * 1e-6);
                m_pre.push_back(r[4]), m_inf.push_back(r[5]), m_dec.push_back(r[6]), m_stg.push_back(r[7]), m_inst.push_back(r[8]);
            }
            dd.main_presented = s1 - s0;
            dd.main_processed = static_cast<double>(m_proc.size()) + static_cast<double>(m_err);
            dd.main_p99 = pct(m_proc, 99);
            dd.main_errors = static_cast<double>(m_err);
            dev_name = cm.s.count("device") ? cm.s.at("device") : "";
            // gsc: N seq t_take t0 t1 cpu total gpu stage h2d prep infer decode d2h err ; C seq t0 t1 cpu total prep s1 e2f r0p e2h decide ng ne2h gi gs gr gp rounds att ninst err
            std::vector<double> n_wall, n_gpu, n_inf, n_cpu, c_wall, c_cpu, c_lat, c_s1, c_e2f, c_e2h, c_dec, c_gpu, c_gi, c_gs, c_gr, c_gp, c_inst, c_groups;
            long g_err = 0, c_in = 0, c_att = 0, n_in = 0;
            for (const auto& r : cg.n) {
                if (r.size() < 14 || !in_win(r[0])) continue;
                ++n_in;
                if (r[13] != 0) {
                    ++g_err;
                    continue;
                }
                n_wall.push_back((r[3] - r[2]) * 1e-6), n_cpu.push_back(r[4] * 1e-6), n_gpu.push_back(r[9] + r[10] + r[11] + r[12] + r[8]);
                n_inf.push_back(r[11]);
            }
            for (const auto& r : cg.c) {
                if (r.size() < 21) continue;
                if (r[2] >= static_cast<double>(tw0_real) && r[2] < static_cast<double>(tw1_real)) {     // solved inside the window: the rate
                    ++c_in;
                    c_att += r[18] != 0 ? 1 : 0;
                    if (r[20] != 0) ++g_err;
                }
                if (!in_win(r[0]) || r[20] != 0) continue;
                c_wall.push_back((r[2] - r[1]) * 1e-6), c_cpu.push_back(r[3] * 1e-6), c_lat.push_back((r[2] - static_cast<double>(tpres(r[0]))) * 1e-6);
                c_s1.push_back(r[6]), c_e2f.push_back(r[7]), c_e2h.push_back(r[9]), c_dec.push_back(r[10]), c_groups.push_back(r[11]);
                c_gi.push_back(r[13]), c_gs.push_back(r[14]), c_gr.push_back(r[15]), c_gp.push_back(r[16]), c_gpu.push_back(r[13] + r[14] + r[15] + r[16]);
                c_inst.push_back(r[19]);
            }
            dd.gsc_solved = static_cast<double>(c_in);
            dd.gsc_rate = win_s > 0 ? static_cast<double>(c_in) / win_s : NAN;
            dd.gsc_p99_lat = pct(c_lat, 99);
            dd.gsc_errors = static_cast<double>(g_err);
            dd.att_frac = c_in > 0 ? static_cast<double>(c_att) / static_cast<double>(c_in) : NAN;
            // CPU: the children's process time over the window (from /proc), the system's, the peak 1 s
            const double hz_tick = static_cast<double>(sysconf(_SC_CLK_TCK));
            const double cpu_main = win_s > 0 ? static_cast<double>(k1[0] - k0[0]) / hz_tick / win_s : NAN;
            const double cpu_gsc = win_s > 0 ? static_cast<double>(k1[1] - k0[1]) / hz_tick / win_s : NAN;
            dd.cpu_cores = cpu_main + cpu_gsc;
            const double sys_cores = (sy1.second - sy0.second) > 0 ? static_cast<double>(sy1.first - sy0.first) / static_cast<double>(sy1.second - sy0.second) * static_cast<double>(online) : NAN;
            double peak = NAN;
            for (size_t i = 0; i < samples.size(); ++i)
                for (size_t j = i + 1; j < samples.size(); ++j)
                    if (samples[j].first - samples[i].first >= 1000000000LL) {
                        const double c = static_cast<double>(samples[j].second - samples[i].second) / hz_tick /
                                         (static_cast<double>(samples[j].first - samples[i].first) * 1e-9);
                        peak = std::isfinite(peak) ? std::max(peak, c) : c;
                        break;
                    }
            const double B = 1000.0 / dd.camera_hz;
            // late: a processed frame whose result came more than one frame period (B) after the frame was presented (2026-12-06,
            // tools/time_detector.py); over budget: its processing alone took longer than B. Counts over the window, never a check.
            auto n_over_b = [B](const std::vector<double>& v) {
                long long n = 0;
                for (double x : v) n += x > B ? 1 : 0;
                return n;
            };
            meas.push_back({"camera_hz", jnum(dd.camera_hz)});
            meas.push_back({"budget_ms", jnum(B)});
            meas.push_back({"warmup_s", jnum(warmup_s)});
            meas.push_back({"window_s", jnum(win_s)});
            meas.push_back({"ready_after_s", jnum(t_ready_s)});
            meas.push_back({"main", jobj({{"primary", jstr(mode == "v1pv2_gsc" ? "V1pV2 (vision_node)" : v3p ? "V3 (vision_node)" : "the main net (" + mode + ")")},
                                          {"presented", jint(static_cast<long long>(dd.main_presented))},
                                          {"processed", jint(static_cast<long long>(dd.main_processed))},
                                          {"processed_frac", jnum(dd.main_presented > 0 ? dd.main_processed / dd.main_presented : NAN)},
                                          {"late_frames", jint(n_over_b(m_lat))},
                                          {"over_budget_processing", jint(n_over_b(m_proc))},
                                          {"errors", jint(m_err)},
                                          {"processing_ms", jstats(m_proc, 4)},
                                          {"latency_ms", jstats(m_lat, 4)},
                                          {"pickup_wait_ms", jstats(m_wait, 4)},
                                          {"thread_cpu_ms", jstats(m_cpu, 4)},
                                          {"letterbox_ms", jstats(m_pre, 4)},
                                          {"tensorrt_ms", jstats(m_inf, 4)},
                                          {"decode_ms", jstats(m_dec, 4)},
                                          {"pose_stage_ms", jstats(m_stg, 4)},
                                          {"instances", jstats(m_inst, 4)},
                                          {"process_cpu_cores", jnum(cpu_main)},
                                          {"device", jstr(dev_name)},
                                          {"engine_rows", jstr(cm.s.count("rows") ? cm.s.at("rows") : "")},
                                          {"v3_cuda", jstr(cm.s.count("v3_cuda") ? cm.s.at("v3_cuda") : "")},
                                          {"v3_classical_thread", jstr(cm.s.count("v3_classical_thread") ? cm.s.at("v3_classical_thread") : "")},
                                          {"v3_threads", jstr(cm.s.count("v3_threads") ? cm.s.at("v3_threads") : "")},
                                          {"v3_gpu_error_frames", jstr(cm.s.count("gpu_error_frames") ? cm.s.at("gpu_error_frames") : "")},
                                          {"note", jstr("tensorrt_ms is the synchronous call's wall (H2D, enqueueV3, D2H, sync): the net's GPU-bound time; "
                                                        "LearnedFrameDriver exposes no CUDA events")}}, 3)});
            if (!has_gsc) meas.push_back({"gsc", "null"});     // --mode v3: no GSC
            else meas.push_back({"gsc", jobj({{"presented", jint(static_cast<long long>(dd.main_presented))},
                                         {"netted_in_window", jint(n_in)},
                                         {"solved_in_window", jint(c_in)},
                                         {"solved_hz", jnum(dd.gsc_rate)},
                                         {"errors", jint(g_err)},
                                         {"replaced_netted", jstr(cg.s.count("replaced") ? cg.s.at("replaced") : "")},
                                         {"frames_skipped_total", jstr(cg.s.count("skipped") ? cg.s.at("skipped") : "")},
                                         {"att_frac", jnum(dd.att_frac)},
                                         {"late_frames", jint(n_over_b(c_lat))},
                                         {"latency_ms", jstats(c_lat, 4)},
                                         {"net_wall_ms", jstats(n_wall, 4)},
                                         {"net_gpu_events_ms", jstats(n_gpu, 4)},
                                         {"net_tensorrt_event_ms", jstats(n_inf, 4)},
                                         {"net_thread_cpu_ms", jstats(n_cpu, 4)},
                                         {"chain_wall_ms", jstats(c_wall, 4)},
                                         {"chain_thread_cpu_ms", jstats(c_cpu, 4)},
                                         {"chain_s1_ms", jstats(c_s1, 4)},
                                         {"chain_e2f_e2g_ms", jstats(c_e2f, 4)},
                                         {"chain_e2h_ms", jstats(c_e2h, 4)},
                                         {"chain_decide_ms", jstats(c_dec, 4)},
                                         {"chain_groups", jstats(c_groups, 4)},
                                         {"fast_gpu_ms", jstats(c_gpu, 4)},
                                         {"fast_gpu_ippe_ms", jstats(c_gi, 4)},
                                         {"fast_gpu_support_ms", jstats(c_gs, 4)},
                                         {"fast_gpu_refine_ms", jstats(c_gr, 4)},
                                         {"fast_gpu_print_ms", jstats(c_gp, 4)},
                                         {"instances", jstats(c_inst, 4)},
                                         {"process_cpu_cores", jnum(cpu_gsc)},
                                         {"net", jstr(cg.s.count("net_info") ? cg.s.at("net_info") : "")},
                                         {"engine_load_s", jstr(cg.s.count("load_s") ? cg.s.at("load_s") : "")},
                                         {"engine_built_here", jbool(cg.s.count("engine_built_here") && cg.s.at("engine_built_here") == "1")}}, 3)});
            meas.push_back({"cpu", jobj({{"online_cores", jint(online)},
                                         {"children_cores", jnum(dd.cpu_cores)},
                                         {"children_cores_peak_1s", jnum(peak)},
                                         {"system_busy_cores", jnum(sys_cores)}}, 3)});
            meas.push_back({"gpu_load_pct", gload.empty() ? std::string("null") : jstats(gload, 3)});
            measurements_json = jobj(meas, 1);
            // what a 60 fps choice would be judged on (the main net's frame against 16.7 ms; GSC's capacity)
            const double b60 = 1000.0 / 60.0;
            const double gsc_cap = 1000.0 / std::max(pct(n_wall, 50), pct(c_wall, 50));
            for60 = jobj({{"measured_at_hz", jnum(dd.camera_hz)},
                          {"budget_ms_60", jnum(b60)},
                          {"main_p50_ms", jnum(pct(m_proc, 50))},
                          {"main_p99_ms", jnum(dd.main_p99)},
                          {"main_p99_within_60_budget_x_margin", jbool(std::isfinite(dd.main_p99) && dd.main_p99 <= b60 * th.margin)},
                          {"main_tensorrt_p99_ms", jnum(pct(m_inf, 99))},
                          {"gsc_capacity_hz_p50", jnum(gsc_cap)},
                          {"gsc_solved_hz", jnum(dd.gsc_rate)},
                          {"children_cores", jnum(dd.cpu_cores)},
                          {"note", jstr(dd.camera_hz >= 59.0 ? "measured at the 60 Hz rate itself: the verdict above is the 60 fps verdict"
                                                             : "measured below 60 Hz: run the probe with probe_camera_hz:=60 for the 60 fps verdict")}}, 1);
        }
    } catch (const std::exception& e) {
        errors.push_back(e.what());
    }
    // ---- teardown: the children (if any left), our scratch
    if (ctl) {
        ctl->stop.store(1);
        fwake(&ctl->seq);
    }
    for (int r = 0; r < 2; ++r)
        if (kids[r] > 0) {
            int st;
            const int64_t until = now_ns() + 2000000000LL;
            while (waitpid(kids[r], &st, WNOHANG) == 0 && now_ns() < until) usleep(10000);
            if (waitpid(kids[r], &st, WNOHANG) == 0) {
                kill(kids[r], SIGKILL);
                waitpid(kids[r], &st, 0);
            }
            kids[r] = g_kids[r] = -1;
        }
    if (ctl) munmap(ctl, sizeof(Ctl));
    if (!scratch.empty()) {
        for (const char* f : {"/ctl", "/frames", "/main.res", "/gsc.res", "/main.res.tmp", "/gsc.res.tmp"}) unlink((scratch + f).c_str());
        rmdir(scratch.c_str());
        g_scratch[0][0] = g_scratch[1][0] = g_scratch[2][0] = 0;
    }

    // ---- the decision
    std::vector<std::string> reasons, passed;
    if (errors.empty()) decide(dd, th, reasons, passed, prim, has_gsc);
    for (const auto& e : errors) reasons.insert(reasons.begin(), "error: " + e);
    // `pass` is the outcome of the mode timed (`mode`). `choice` keeps its old words for ml_gsc (the launch reads it as pass / fail: ml_gsc
    // passed, v3_gsc failed); for the V3 modes it is the mode itself on a pass and "fail" on a fail (nothing reads it as a mode to run)
    const bool pass = reasons.empty();
    const std::string choice = mode == "ml_gsc" ? (pass ? "ml_gsc" : "v3_gsc") : (pass ? mode : "fail");
    // the cache: complete measurements only, under the key of the engines as they are now (a GSC engine built here included)
    std::string cache_file;
    if (errors.empty() && reasons.empty() && !cached && (v3p || !main_engine.empty())) {   // a PASS only: a FAIL is never cached
        key = key_of();
        cache_file = cache_dir + "/" + key;
        write_text(cache_file + ".decide.txt", dd.text());
        write_text(cache_file + ".measurements.json", measurements_json + "\n");
        write_text(cache_file + ".for60.json", for60 + "\n");
        write_text(cache_file + ".stamp.txt", iso_utc() + " " + stamp + "\n" + dev_name + "\n");
        write_text(cache_file + ".key.txt", key_text + "\n");
        write_text(cache_file + ".pass.txt", "pass\n");               // last: the marker that makes the entry readable
    } else if (cached) {
        cache_file = cache_dir + "/" + key;
    }
    if (!main_engine.empty()) j_main = jfile(main_engine, 2), j_main_json = jfile(main_engine + ".json", 2);
    j_gsc = jfile(gsc_engine, 2), j_onnx = gsc_onnx.empty() ? "null" : jfile(gsc_onnx, 2);
    j_clip = jfile(clip, 2), j_pose = jfile(pose_path, 2);
    std::vector<std::string> jr, jp;
    for (const auto& r : reasons) jr.push_back(jstr(r));
    for (const auto& p : passed) jp.push_back(jstr(p));
    std::vector<std::string> argl;
    for (const auto& kv : a) argl.push_back(jstr(kv.first + " " + kv.second));
    char host[256] = {0};
    gethostname(host, sizeof host - 1);
    const std::string verdict = jobj({
        {"probe", jstr(kProbeVersion)},
        {"timestamp_utc", jstr(iso_utc())},
        {"clock_note", jstr("no RTC on the board: the wall clock may restart at every boot")},
        {"mode", jstr(mode)},
        {"pass", jbool(pass)},
        {"choice", jstr(choice)},
        {"v3_gpu_built", jbool(gv2::gpu::built())},   // this build's V3 GPU stages (not the -DAIGP_CORE_CUDA=OFF stub); no device touched
        {"reasons", jarr(jr)},
        {"passed", jarr(jp)},
        {"verdict_file", out_dir.empty() ? "null" : jstr(out_dir + "/verdict_" + stamp + ".json")},
        {"cached", jbool(cached)},
        {"cached_from", cached ? jstr(cached_from) : "null"},
        {"cached_age_s", cached && cached_age_s >= 0 ? jnum(cached_age_s) : "null"},   // null: fresh, or the clock stepped back (no RTC on the board)
        {"cache_key", jstr(key)},
        {"cache_file", cache_file.empty() ? "null" : jstr(cache_file)},
        {"thresholds", jobj({{"budget_ms", jnum(1000.0 / dd.camera_hz)}, {"margin", jnum(th.margin)}, {"min_main_frac", jnum(th.min_main_frac)},
                             {"min_gsc_hz", jnum(th.min_gsc_hz)}, {"gsc_p99_ms", jnum(th.gsc_p99_ms)}, {"cpu_frac", jnum(th.cpu_frac)},
                             {"min_att_frac", jnum(th.min_att_frac)}, {"timeout_s", jnum(timeout_s)}}, 1)},
        {"inputs", jobj({{"bundle", jstr(bundle)}, {"repo", jstr(repo)}, {"clip", j_clip.empty() ? "null" : j_clip}, {"pose", j_pose.empty() ? "null" : j_pose},
                         {"camera_hz", jnum(dd.camera_hz)}, {"camera_hz_source", jstr(camera_hz_src)},
                         {"main_engine", j_main.empty() ? "null" : j_main}, {"main_engine_json", j_main_json.empty() ? "null" : j_main_json},
                         {"gsc_engine", j_gsc}, {"gsc_onnx", j_onnx}, {"gsc_cam", jstr(gsc_cam)},
                         {"gsc_threads", jint(gsc_threads)}, {"gsc_max_hz", jnum(gsc_max_hz)}, {"net_topk", jint(net_topk)},
                         {"net_dcc_threads", jint(std::atoi(arg(a, "--net-dcc-threads", std::to_string(ml::kDefaultDccThreads)).c_str()))},
                         {"power_mode", jstr(pmode)}, {"gpu_freq", jstr(gfreq)}, {"tensorrt", jstr(trt)}, {"device", jstr(dev_name)},
                         {"online_cores", jint(online)}, {"host", jstr(host)}, {"args", jarr(argl)},
                         {"gsc_green_sms", jint(gsc_green_sms)}, {"gsc_fast_solve1", jint(fast_solve1 == "1" ? 1 : 0)}, {"gsc_fast_ncand", jint(fast_ncand)},
                         {"cuda_graph", jint(cuda_graph == "1" ? 1 : 0)}, {"frame_deadline_ms", jnum(frame_deadline_ms)},
                         {"v3_cuda", jint(arg(a, "--v3-cuda", "1") != "0" ? 1 : 0)},
                         {"v3_classical_thread", jint(arg(a, "--v3-classical-thread", "1") != "0" ? 1 : 0)},
                         {"form", jstr(v3p ? (has_gsc ? "two processes (vision_node + gsc_node)" : "one process (vision_node)")
                                       : !has_gsc ? "one process (ml_vision_node: the main net alone)"
                                       : one ? "one process (ml_gsc_node: the main net and GSC in one CUDA context, two streams)"
                                           : "two processes (ml_vision_node + gsc_node)")},
                         {"logs", jarr({jstr(log_main), jstr(log_gsc)})}}, 1)},
        {"measurements", measurements_json},
        {"for_60fps", for60},
        {"elapsed_s", jnum(static_cast<double>(now_ns() - T0) * 1e-9)},
        {"changes_system_state", jbool(false)},
    });
    std::fputs((verdict + "\n").c_str(), stdout);
    std::fflush(stdout);
    if (!out_dir.empty()) {
        write_text(out_dir + "/verdict_" + stamp + ".json", verdict + "\n");
        write_text(out_dir + "/latest.json", verdict + "\n");
    }
    if (!arg(a, "--verdict").empty()) write_text(arg(a, "--verdict"), verdict + "\n");
    std::fprintf(stderr, "mode_probe: %s%s%s\n", choice.c_str(),
                 cached ? (" (cached, age " + (cached_age_s >= 0 ? std::to_string(static_cast<long>(cached_age_s)) + " s" : std::string("unknown")) + ")").c_str() : "",
                 reasons.empty() ? "" : (" -- " + reasons.front()).c_str());
    alarm(0);
    return 0;
}

}  // namespace

// The flying configuration, from the bundle (2026-11-20): the self-check times what the nodes will run, so the parameters that shape the
// timing (gsc_max_hz, gsc_threads, gsc_fp16, frame_deadline_ms, cuda_graph, the solver switches, green SMs, topk, the cameras) are the
// bundle's node_params, exactly the values the nodes read. A parameter given on the command line wins (the launch passes the same values).
// A bundle WITH node_params but without one of these is an error (the nodes refuse it too); a bundle without node_params (a dev bundle)
// keeps the code defaults unless --require-node-params 1 (the drone launch), which refuses it.
void fill_from_bundle(Args& a) {
    if (arg(a, "--bundle").empty()) return;
    YAML::Node b;
    try {
        b = YAML::LoadFile(arg(a, "--bundle"));
    } catch (const std::exception&) {
        return;                                    // the run reports the unreadable bundle itself
    }
    const YAML::Node np = b["node_params"];
    const bool req = arg(a, "--require-node-params", "0") != "0";
    if (!np || !np.IsMap()) {
        if (req) throw std::runtime_error("the bundle " + arg(a, "--bundle") + " has no node_params: refusing to time a configuration the nodes would not run (make it with tools/ros2/bundle.py)");
        return;
    }
    struct M { const char* opt; const char* node; const char* key; };
    static const M kMap[] = {{"--gsc-max-hz", "gsc", "gsc_max_hz"},       {"--gsc-threads", "gsc", "gsc_threads"},
                             {"--gsc-fp16", "gsc", "gsc_fp16"},           {"--frame-deadline-ms", "gsc", "frame_deadline_ms"},
                             {"--cuda-graph", "gsc", "cuda_graph"},       {"--gsc-fast-solve1", "gsc", "gsc_fast_solve1"},
                             {"--gsc-fast-ncand", "gsc", "gsc_fast_ncand"}, {"--gsc-green-sms", "gsc", "gsc_green_sms"},
                             {"--gsc-cam", "gsc", "gsc_cam"},             {"--net-topk", "gate_detector", "net_topk"},
                             {"--net-engine", "gate_detector", "net_engine"}, {"--net-refine", "gate_detector", "net_refine"},
                             {"--net-refine-foreign-bar", "gate_detector", "net_refine_foreign_bar"},
                             {"--net-refine-max-range-m", "gate_detector", "net_refine_max_range_m"},
                             {"--net-dcc-threads", "gate_detector", "net_dcc_threads"},
                             {"--v3-cuda", "gate_detector", "v3_cuda"}, {"--v3-classical-thread", "gate_detector", "v3_classical_thread"}};
    for (const M& m : kMap) {
        const YAML::Node v = np[m.node] ? np[m.node][m.key] : YAML::Node();
        if (!v) throw std::runtime_error(std::string("the bundle has no node_params.") + m.node + "." + m.key + ": refusing to time (every output-affecting parameter is in the bundle)");
        if (a.count(m.opt)) continue;
        std::string t = v.IsNull() ? std::string() : v.as<std::string>();
        if (t == "true") t = "1";
        if (t == "false") t = "0";
        a[m.opt] = t;
    }
}

int main(int argc, char** argv) {
    Args a;
    for (int i = 1; i + 1 < argc; i += 2) a[argv[i]] = argv[i + 1];
    if ((argc - 1) % 2 != 0) {
        std::fprintf(stderr, "usage: mode_probe --bundle B.json --repo REPO --clip CLIP.mkv [--key value ...] (src/mode_probe.cpp has the list)\n");
        return 2;
    }
    // --v3-gpu-info 1 [--v3-cuda 0|1]: the V3 GPU facts of this build and machine as one JSON line on stdout (gv2::v3_gpu_info_json),
    // for the launch (aigp_launch_common.py v3_gpu_check), which refuses v3_cuda:=true when they say V3 would run on the CPU. Exit 0;
    // 3 when --v3-cuda 1 and the GPU stages cannot run. Touches the device (cudaGetDeviceCount), nothing else.
    if (arg(a, "--v3-gpu-info") == "1") {
        const bool want = arg(a, "--v3-cuda") == "1";
        std::printf("%s\n", gv2::v3_gpu_info_json(want).c_str());
        return want && !gv2::v3_cuda_startup_error(true).empty() ? 3 : 0;
    }
    const std::string role = arg(a, "--role");
    if (role.empty()) {
        try {
            fill_from_bundle(a);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "mode_probe: %s\n", e.what());
            return 2;
        }
    }
    if (role == "main" || role == "gsc" || role == "v3") {
        signal(SIGTERM, [](int) { g_child_term = 1; });
        return role == "main" ? run_main(a) : role == "v3" ? run_v3(a) : run_gsc(a);
    }
    if (role == "both") {          // --form one: ml_gsc_node's form, the two loops as threads of this one process (one CUDA context)
        signal(SIGTERM, [](int) { g_child_term = 1; });
        Args ag = a;
        ag["--result"] = arg(a, "--result-gsc");
        int rc_gsc = 0;
        std::thread g([&] { rc_gsc = run_gsc(ag); });
        const int rc_main = run_main(a);
        g.join();
        return std::max(rc_main, rc_gsc);
    }
    if (!role.empty()) {
        std::fprintf(stderr, "mode_probe: --role %s: main | v3 | gsc | both\n", role.c_str());
        return 2;
    }
    char self[4096];
    const ssize_t n = readlink("/proc/self/exe", self, sizeof self - 1);
    if (n <= 0) {
        std::fprintf(stderr, "mode_probe: cannot read /proc/self/exe\n");
        return 2;
    }
    self[n] = 0;
    return run_parent(a, self);
}
