// The small shared pieces of the v2 port: the slot names, the verdict labels, the profiling
// counters, the struct constructors, and the handful of helpers that more than one module
// needs (gate_verdict_v2._quad_area / _shrink_quad, np.isfinite over the 8 slots, and a
// printf wrapper -- the reason strings are compared byte for byte with the Python's, so
// every one of them is built with the Python's own format string).
#include <algorithm>
#include <cmath>
#include <ctime>
#include <cstdarg>
#include <cstddef>
#include <cstdio>
#include <chrono>
#include <limits>

#include <opencv2/imgproc.hpp>   // cv::moments (candidate_centre)

#include "../detector/npcompat.hpp"
#include "gate_v2_core.hpp"

namespace gv2 {

// py gate_corners_v2.SLOT_NAMES
const char* const kSlotNames[8] = {"inner TL", "inner TR", "inner BR", "inner BL",
                                   "outer TL", "outer TR", "outer BR", "outer BL"};

// py gate_verdict_v2.GATE / UNCERTAIN / REJECT
const char* const kGATE = "gate";
const char* const kUNCERTAIN = "uncertain";
const char* const kREJECT = "reject";

// SpeedConfig::far_bearing_only's tag (gate_v2_core.hpp). A literal, never fmt()ed: an emit
// must cost nothing beyond its centroid, and PC_FMT must not move because of it.
const char* const kFAR_BEARING = "far_bearing_only";

const char* const kProfNames[PV_N] = {
    "mask", "segment", "corners", "verdict", "filter",
    "seg.hyst", "seg.contours", "seg.comps", "seg.openings",
    "cor.ctx", "cor.quads", "cor.refq", "cor.lines", "cor.derive",
    "cor.refall", "cor.subset", "cor.corner", "cor.solvesq",
    "cor.prep", "cor.rank", "cor.sqloop",
    "ver.dom", "ver.feat", "fil.dom", "fil.static", "fil.hole",
    "mask.hyst", "hyst.pix", "hyst.cc", "chr.gate", "chr.new", "chr.cc",
    "sq.ippe", "sq.polish", "sq.mksol", "sq.fallback",
    "ref.remap", "ref.fit", "ref.xing",
    "sc.total", "sc.own", "sc.nest", "sc.stack", "sc.kill", "sc.split", "sc.junk", "sc.make", "sc.mkcont",
    "sc.mkmask", "sc.mkseam", "sc.restore", "sc.rstcont", "sc.post", "sc.wall", "hyst.wait",
    "w.mask", "w.hyst", "w.chroma", "w.corners", "w.cref", "w.union",
    "w.sctrace", "w.sccomps", "w.scmaxc", "w.screst", "w.cormax", "w.ovlwait",
    "cor.plan", "w.corgpu"};
// thread_local since the parallel pass (gate_v2_core.hpp): each thread's own, merged into
// the caller's by WorkPool::run. prof_on is read by every thread and written only between
// frames; an atomic keeps that a defined operation.
std::atomic<bool> prof_on{false};
thread_local double prof[PV_N] = {0};

thread_local double pcount[PC_N] = {0};
const char* const kCountNames[PC_N] = {
    "n.cands", "n.extracted", "n.solvepnp", "n.ippe", "n.refcorner",
    "n.refmemo", "n.ccpass", "n.maskpx", "n.dompx", "n.fmt", "n.pruned", "n.farbear",
    "n.stacksplit", "n.stackrows",
    "n.solvesq", "n.sq_polishpass", "n.sq_fallback", "n.sq_rank", "n.sq_late", "n.sq_complete", "n.sq_line",
    "n.sc.calls", "n.sc.contours", "n.sc.comps", "n.sc.make", "n.sc.restore", "n.gpu_edges", "n.gpu_used"};

// This thread's own CPU time. POSIX only; the boards and WSL are Linux, and the MSVC
// path (build_msvc.bat) keeps the steady clock.
#if defined(_WIN32)
double prof_clock() {
    return std::chrono::duration<double>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}
#else
double prof_clock() {
    struct timespec ts;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return static_cast<double>(ts.tv_sec) + 1e-9 * static_cast<double>(ts.tv_nsec);
}
#endif

ProfTimer::ProfTimer(int s) : stage(s), t0(0.0) {
    if (prof_on) t0 = prof_clock();
}
ProfTimer::~ProfTimer() {
    if (prof_on) prof[stage] += prof_clock() - t0;
}
static double wall_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
ProfWall::ProfWall(int s) : stage(s), t0(0.0) {
    if (prof_on) t0 = wall_s();
}
ProfWall::~ProfWall() {
    if (prof_on) prof[stage] += wall_s() - t0;
}

static const double kNaN = std::numeric_limits<double>::quiet_NaN();

GateCorners::GateCorners() {
    const float nan_f = std::numeric_limits<float>::quiet_NaN();
    for (int i = 0; i < 8; i++) {
        uv8[i] = cv::Point2f(nan_f, nan_f);   // py: np.full((8,2), np.nan, np.float32)
        vis8[i] = 0;
        src8[i] = "none";
    }
    pose_trusted = false;
    centre_uv = cv::Point2f(nan_f, nan_f);    // C++-only; set only by a far_bearing_only emit
}

// gate_v2_core.hpp candidate_centre: the gate centre of a candidate whose corners were never
// extracted. Three sources, cheapest-and-best first; nothing here allocates a full-frame Mat.
cv::Point2f candidate_centre(const GateCandidate& c) {
    // 1. the admitted opening's contour centroid. cv::moments on a point list treats it as a
    //    closed polygon, so this is the opening's AREA centroid, not the mean of however many
    //    contour points the tracer happened to emit on each side.
    if (c.hole_pts.has_value() && c.hole_pts->size() >= 3) {
        const cv::Moments m = cv::moments(*c.hole_pts, false);
        if (std::fabs(m.m00) > 1e-9)
            return cv::Point2f(static_cast<float>(m.m10 / m.m00),
                               static_cast<float>(m.m01 / m.m00));
    }
    // 2. the candidate's own mask pixels, read over its BBOX ONLY. c.mask is full-frame, but
    //    a candidate's pixels are inside its bbox by construction (gate_segment_v2 builds the
    //    mask from the component), so the bbox is the whole of the sum -- and for a far gate
    //    it is a few thousand pixels rather than the frame's ~700 k.
    const int x1 = std::max(0, c.bbox[0]), y1 = std::max(0, c.bbox[1]);
    const int x2 = c.mask.empty() ? x1 : std::min(c.mask.cols, c.bbox[2]);
    const int y2 = c.mask.empty() ? y1 : std::min(c.mask.rows, c.bbox[3]);
    if (!c.mask.empty() && x2 > x1 && y2 > y1) {
        double sx = 0.0, sy = 0.0;
        std::ptrdiff_t n = 0;
        for (int y = y1; y < y2; y++) {
            const unsigned char* p = c.mask.ptr<unsigned char>(y);
            for (int x = x1; x < x2; x++) {
                if (p[x] == 0) continue;
                sx += x;
                sy += y;
                n++;
            }
        }
        if (n > 0)
            return cv::Point2f(static_cast<float>(sx / static_cast<double>(n)),
                               static_cast<float>(sy / static_cast<double>(n)));
    }
    // 3. the bbox centre. x2/y2 are EXCLUSIVE (gate_v2_core.hpp), so the centre of the pixel
    //    extent [x1, x2) is (x1 + x2 - 1) / 2.
    return cv::Point2f(0.5f * static_cast<float>(c.bbox[0] + c.bbox[2] - 1),
                       0.5f * static_cast<float>(c.bbox[1] + c.bbox[3] - 1));
}

Features::Features()
    : area_px(kNaN), hole_area_px(0.0), has_hole(false), hole_frac(0.0), has_bbox(false),
      aspect(kNaN), clipped(false), merged_junk(false), touches_bottom(false),
      est_side_px(kNaN), has_pose(false), range_m(kNaN), reproj_px(kNaN), n_pts(0), facing(kNaN),
      pose_trusted(false), size_range_m(kNaN), range_rel(kNaN), ring_fill(kNaN), red_ring(kNaN),
      red_hole(kNaN), red_margin(kNaN), ring_red_bar(kNaN), ring_red_frac(kNaN) {
    bbox[0] = bbox[1] = bbox[2] = bbox[3] = kNaN;
}

bool is_finite(const cv::Point2f& p) { return std::isfinite(p.x) && std::isfinite(p.y); }
bool is_finite(const cv::Point2d& p) { return std::isfinite(p.x) && std::isfinite(p.y); }

std::array<bool, 8> finite8(const std::array<cv::Point2f, 8>& uv8) {
    std::array<bool, 8> ok{};
    for (int i = 0; i < 8; i++) ok[static_cast<size_t>(i)] = is_finite(uv8[static_cast<size_t>(i)]);
    return ok;
}

// py gate_verdict_v2._quad_area (:223):
//     abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2.0
// np.dot of two 4-element float64 arrays is BLAS ddot (n < 5: the sequential tail loop).
// The caller checks the shape and finiteness, as the Python does before the dot.
double quad_area(const cv::Point2d q[4]) {
    double x[4], y[4], xr[4], yr[4];
    for (int i = 0; i < 4; i++) {
        x[i] = q[i].x;
        y[i] = q[i].y;
    }
    for (int i = 0; i < 4; i++) {           // np.roll(a, 1): a[i-1]
        xr[i] = x[(i + 3) % 4];
        yr[i] = y[(i + 3) % 4];
    }
    const double a = npc::ddot(x, yr, 4);
    const double b = npc::ddot(y, xr, 4);
    return std::fabs(a - b) / 2.0;
}

// py gate_verdict_v2._shrink_quad (:231): c = q.mean(axis=0); c + k * (q - c).
// ndarray.mean(axis=0) of a (4,2) array reduces 4 elements per column: numpy's pairwise
// sum is sequential below 8 elements, so this is the plain left-to-right sum / 4.
void shrink_quad(const cv::Point2d q[4], double k, cv::Point2d out[4]) {
    double cx = 0.0, cy = 0.0;
    for (int i = 0; i < 4; i++) {
        cx += q[i].x;
        cy += q[i].y;
    }
    cx /= 4.0;
    cy /= 4.0;
    for (int i = 0; i < 4; i++) {
        out[i].x = cx + k * (q[i].x - cx);
        out[i].y = cy + k * (q[i].y - cy);
    }
}

std::string fmt(const char* f, ...) {
    pc_add(PC_FMT, 1);
    char buf[512];
    va_list ap;
    va_start(ap, f);
    const int n = vsnprintf(buf, sizeof(buf), f, ap);
    va_end(ap);
    if (n < 0) return std::string();
    if (static_cast<size_t>(n) < sizeof(buf)) return std::string(buf, static_cast<size_t>(n));
    std::string big(static_cast<size_t>(n) + 1, '\0');
    va_start(ap, f);
    vsnprintf(&big[0], big.size(), f, ap);
    va_end(ap);
    big.resize(static_cast<size_t>(n));
    return big;
}

}  // namespace gv2
