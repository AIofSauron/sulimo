// Private header of the corner extractor: the module-level constants of
// flight_client/gate_corners_v2.py, the small value types the three .cpp files share, and the
// declarations tying corners_extract.cpp / corners_lines.cpp / corners_refine.cpp together.
//
// NOTHING here is public: gate_v2_core.hpp is the contract and this file never widens it.
// Everything lives in gv2::cx so it cannot collide with the other v2 modules' symbols.
//
// The constants keep the PYTHON'S NAMES and defaults verbatim (py :76-101); a threshold is
// never written inline anywhere in this port.
#pragma once
#include <array>
#include <cmath>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>

#include "cuda/mask_cuda.hpp"
#include "gate_v2_core.hpp"

namespace gv2 {
namespace cx {

// py :70-74. `inline` so the two arrays are ONE entity across the three .cpp files, since
// their addresses are passed around as `const int*`.
inline constexpr int INNER_IDX[4] = {0, 1, 2, 3};
inline constexpr int OUTER_IDX[4] = {4, 5, 6, 7};
constexpr int _TL = 0, _TR = 1, _BR = 2, _BL = 3;

// --- refiner constants: CornerConfig::ref_* since 2026-10-10 (the same values, verbatim from
// cotracker_runner.py:608-616, py :76-87; gate_v2_core.hpp) -------------------------------
constexpr double _MIN_SIN = 0.15;              // near-parallel lines do not intersect

// --- line-method constants (py :89-101) ---------------------------------------------------
constexpr double _GAP_PX = 2.0;                // a bigger step means points were removed
constexpr int _LINE_MIN_PTS = 6;               // points needed to trust one TLS segment
constexpr double _MERGE_ANG_DEG = 8.0;         // collinear-merge tolerance
constexpr double _MERGE_OFF_PX = 2.0;
constexpr double _EDGE_INLIER_PX = 2.5;        // a segment this far off the edge's longest run
constexpr double _EDGE_INLIER_DEG = 12.0;      // is not on that edge
constexpr double _LINE_MIN_RUN_ABS = 24.0;     // a shorter border contact is a graze, not a cut
constexpr double _CONCENTRIC_K = 1.4986 / 2.69875;           // config/gate.yaml:concentric_k
constexpr double _RING_FRAC = 0.5 * (1.0 - _CONCENTRIC_K);   // ring thickness / outer side

// py: _COS_ALONG = math.cos(math.radians(25.0)). CPython's math.radians multiplies by a
// PRECOMPUTED pi/180, so the same two operations in the same order give the same double;
// std::cos is not constexpr in C++17, hence an inline variable rather than a literal.
inline double _deg2rad(double deg) {
    static const double k = 3.141592653589793115997963468544185161590576171875 / 180.0;
    return deg * k;
}
inline const double _COS_ALONG = std::cos(_deg2rad(25.0));   // 'parallel to the frame edge'

// ==========================================================================================
// Small value types
// ==========================================================================================
struct Line2 {                       // py (point, unit_dir)
    cv::Point2d p{0.0, 0.0};
    cv::Point2d d{0.0, 0.0};
};

struct Seg {                         // py [pts, line]
    Pts2d pts;
    Line2 ln;
};

// py _line_corners's `info` dict. corners/corners_inner are keyed 0..3 (TL,TR,BR,BL); a dict
// membership test becomes a has[] flag because the Python only ever tests `k in`.
struct LineInfo {
    int n_runs = 0;
    int n_segs = 0;
    std::vector<int> edges;             // sorted keys of `lines`
    std::vector<int> edges_inner;       // sorted keys of `lines_in`
    bool has_corner[4];
    cv::Point2d corner[4];
    bool has_corner_inner[4];
    cv::Point2d corner_inner[4];
    std::vector<std::string> why;
    int two_rails = 0;
    cv::Point2d dirs[4];                // NaN where no edge was fitted
    LineInfo();
};

// ==========================================================================================
// numpy / CPython primitives the port needs bit-exactly
// ==========================================================================================
// ndarray.mean(axis=0) of an (N,2) array: sequential, row by row (npcompat.hpp).
cv::Point2d mean_axis0(const Pts2d& p);
// np.median of a 1-D float64 array (NaN propagates; an even count averages the two middles).
double np_median(std::vector<double>& v);
// np.linspace(start, stop, num) with endpoint=True.
void np_linspace(double start, double stop, int num, std::vector<double>& out);
// np.arange(start, stop, step) for float64: out[0]=start, out[1]=start+step,
// out[i]=start+i*(out[1]-out[0]).
void np_arange(double start, double stop, double step, std::vector<double>& out);
// int(round(x)) with CPython's round-half-to-even.
int py_round_int(double x);
// repr() of a list of str: "['a', 'b']"; "[]" when empty.
std::string py_list_repr(const std::vector<std::string>& v);
// round(x, ndigits) rendered as the decimal string CPython would round to (the memo key).
std::string py_round_key(double x, int ndigits);

// ==========================================================================================
// corners_lines.cpp -- the free-boundary line method and the two primitives it shares
// ==========================================================================================
// py _fit_line_tls (:548): centroid + the principal direction of the 2x2 SCATTER matrix via
// np.linalg.eigh. false == the Python's None.
bool fit_line_tls(const Pts2d& pts, Line2& out);
// py _line_intersect (:577)
bool line_intersect(const Line2& l1, const Line2& l2, double min_sin, cv::Point2d& out);
// py _split_runs (:588)
void split_runs(const Pts2d& p, double gap_px, std::vector<Pts2d>& out);
// py _polyline_segments (:616) -- appends to `out`
void polyline_segments(const Pts2d& run, double eps_px, double min_len_px,
                       std::vector<Seg>& out);
// py _merge_collinear (:650) -- folds `segs` in place, in the Python's order
void merge_collinear(std::vector<Seg>& segs);
// py _dominant_angle (:668)
double dominant_angle(const std::vector<Seg*>& segs);
// py _assign_edge (:681)
int assign_edge(const Seg& seg, const cv::Point2d& centre, double phi);
// py _border_dist (:700)
double border_dist(const Seg& seg, int e, double w_img, double h_img);
// py _cut_sides (:707)
void cut_sides(const Pts2d& pts_all, double w_img, double h_img, double margin, double side_px,
               bool out[4]);
// py _fit_edge_from_segments (:759). false == the Python's `line is None`.
bool fit_edge_from_segments(const std::vector<Seg*>& group, const Cam& cam, Line2& out,
                            int& n_dropped);
// py _line_corners (:822)
void line_corners(const Pts2d& pts_free, const cv::Point2d& centre, const Cam& cam,
                  const CornerConfig& cfg, double half_side_px, double w_img, double h_img,
                  const bool cut[4], LineInfo& info);

// ==========================================================================================
// corners_refine.cpp -- the per-corner edge refiner
// ==========================================================================================
// py _edge_crossings (:1047). false == None.
// `n_samples` is the number of profiles per edge: 0 = cfg.ref_samples = the Python's 32.
bool edge_crossings(const cv::Mat& dom, const cv::Point2d& origin, const cv::Point2d& lo,
                    const cv::Point2d& hi, const cv::Point2d& corner, const cv::Point2d& d,
                    const cv::Point2d& n_red, double arm_px, const CornerConfig& cfg,
                    Pts2d& out, int n_samples = 0);
// (2026-11-21) edge_crossings in three parts, so its two passes can run elsewhere (the GPU, v3_gpu_refine): the set-up before
// the passes (edge_geom: false = one of its early `return false`s), and the points it returns from the second pass's shifts and
// valid flags (edge_points). edge_crossings itself is edge_geom, the passes, edge_points.
struct EdgeGeom {
    std::vector<double> base;   // 2 nt: the profiles' centres on the coarse edge, x y
    std::vector<double> offs;   // no: the sample offsets along n_out
    cv::Point2d n_out;
    int nt = 0, no = 0, n_in = 0;
    double half_w = 0.0, step = 0.0;
    bool chroma = false;
};
bool edge_geom(bool chroma, const cv::Point2d& lo, const cv::Point2d& hi, const cv::Point2d& corner, const cv::Point2d& d,
               const cv::Point2d& n_red, double arm_px, const CornerConfig& cfg, int n_samples, EdgeGeom& g);
void edge_points(const EdgeGeom& g, const double* shift, const char* valid, Pts2d& out);
// refine_corner_edges' argument checks and normalisation (false = its first `return false`), and its end: the two edge lines
// intersected and put back in the observed image (false = no corner)
bool corner_edges_prep(const cv::Point2d& corner_xy, const cv::Point2d edge_dirs[2], const cv::Point2d red_normals[2],
                       const double arm_px[2], cv::Point2d dirs[2], cv::Point2d nrm[2]);
bool corner_edges_join(const Line2 lines[2], const Cam& cam, cv::Point2d& out_xy);
// remap_point's bilinear table (cv::remap's INTER_LINEAR, float): 32 x 32 rows of 4 weights, for the GPU's copy
const float* remap_bilin_table();
// one edge's GPU job (gpu::refine_edges) from its set-up, on the crop RefineCtx takes; false: not one the kernel takes
bool edge_job(const EdgeGeom& g, const cv::Point2d& corner, const cv::Rect& crop, const CornerConfig& cfg, gpu::EdgeJob& J);
// cv::remap(src, dst, mapx, mapy, cv::INTER_LINEAR, cv::BORDER_REPLICATE) for a CV_32F / CV_32FC3 `src` and CV_32F maps, the
// same floats, without cv::remap's per-call set-up (edge_crossings samples its profiles with its point form)
void remap_points(const cv::Mat& src, const cv::Mat& mapx, const cv::Mat& mapy, cv::Mat& dst);
// py _fit_edge_line (:1146)
bool fit_edge_line(const Pts2d& edge_pts, const Cam& cam, const CornerConfig& cfg, Line2& out);
// DET_V3_REFINE_LINEAR: R - max(G, B) of the tone-linearised pixels (CornerConfig::refine_linear)
void red_dominance_linear_f32(const cv::Mat& img_bgr, cv::Mat& out);
void chroma_planes_f32(const cv::Mat& img_bgr, const CornerConfig& cfg, cv::Mat& out);   // DET_V3_CREF
// py _refine_corner_edges (:1163)
bool refine_corner_edges(const cv::Point2d& corner_xy, const cv::Point2d edge_dirs[2],
                         const cv::Point2d red_normals[2], const double arm_px[2],
                         const Cam& cam, const CornerConfig& cfg, const cv::Mat& dom,
                         const cv::Point2d& origin, const cv::Point2d& lo, const cv::Point2d& hi,
                         cv::Point2d& out_xy, Line2 out_lines[2], int n_samples = 0,
                         const cv::Mat* cplanes = nullptr);   // DET_V3_CREF: the per-edge fallback crop
// py _square_edges (:1205): unit directions and lengths of edges i -> i+1, NaN where absent.
void square_edges(const cv::Point2d quad[4], cv::Point2d dirs[4], double lens[4]);
// py _fill_edges (:1219): in/out, the Python returns copies and so does the caller here.
void fill_edges(cv::Point2d dirs[4], double lens[4], const cv::Point2d other_dirs[4],
                const double other_lens[4], double scale, double fallback_len);
// py _orient_normal (:1237)
cv::Point2d orient_normal(const cv::Mat& mask, const cv::Point2d& p, const cv::Point2d& n,
                          double step = 3.0);

// py _RefineCtx (:1267): one red-dominance crop per candidate plus the corner memo.
class RefineCtx {
public:
    // `dom_frame`: the frame's red_dominance_f32 when the caller has it (the crop is then
    // copied out of it instead of recomputed from the pixels: the same float32 values).
    // `lazy_dom` (2026-11-21, the net's refiner, net_refine.cpp): the crop's dominance is made the first time a corner is
    // measured here (never, when every corner comes from a GPU plan); false: in the constructor, as before.
    RefineCtx(const cv::Mat& img_bgr, const Cam& cam, const CornerConfig& cfg,
              const cv::Mat& mask, const double bbox[4], double side_outer,
              const cv::Mat& dom_frame = cv::Mat(), bool lazy_dom = false);
    RefineCtx(const RefineCtx&) = delete;
    RefineCtx& operator=(const RefineCtx&) = delete;
    // py _RefineCtx.corner(...). false == None; never throws.
    bool corner(const cv::Point2d& c, const cv::Point2d& d_next, const cv::Point2d& d_prev,
                double arm_next, double arm_prev, bool red_inside, cv::Point2d& out_xy,
                Line2 out_lines[2]) const;
    // (2026-11-21) the corners a caller is about to ask corner() for, in the order it will ask: each one not yet in the
    // memo (the first of any that share a memo key, as the calls in order would measure it) measured on `pool`, at once,
    // and memoised -- so the calls then return what they would have measured one by one. Nothing without a pool of two
    // threads or more, or with fewer than two corners to measure.
    struct Req {
        cv::Point2d c, d_next, d_prev;
        double arm_next, arm_prev;
        bool red_inside;
    };
    void prefetch(const std::vector<Req>& reqs) const;
    // the crop the constructor takes (bbox and side_outer as it is given them): false = too small (ok stays false)
    static bool crop_of(int w_img, int h_img, const CornerConfig& cfg, const double bbox[4], double side_outer,
                        cv::Rect& crop);
    // the corner measurement measure() makes, from its request: the two edges' unit directions and red-side normals and the
    // arms refine_corner_edges takes (false: it would return false before measuring an edge)
    static bool measure_in(const cv::Mat& mask, const Req& r, cv::Point2d dirs[2], cv::Point2d nrm[2], double arms[2]);
    // (2026-11-21, v3_gpu_refine) the candidate's corners already measured on the GPU (RefinePlan, corners_of): a request
    // found there (the same request, bit for bit) is finished from its edges' results instead of measured -- the same Memo.
    // null: none. Only on a context whose measurement the GPU reproduces (the 8-bit dominance: no chroma planes)
    const struct RefinePlan* plan = nullptr;
    bool gpu_able() const { return cpl_.empty() && !cfg_.refine_linear; }

    // APPROXIMATION knob, set by the caller from CornerExtractor::speed() so that the
    // constructor's signature stays out of it. 0 = the Python's 32 profiles per edge.
    int refine_samples = 0;
    // (2026-11-21) the pool prefetch() measures on (CornerExtractor's, i.e. the pipeline's: a nested batch); null: none
    WorkPool* pool = nullptr;

    bool ok = false;
    int w = 0, h = 0;

private:
    struct Memo {
        bool ok = false;
        cv::Point2d xy;
        Line2 lines[2];
        bool pre = false;   // measured by prefetch() and not yet asked for (the work counters count it a measurement)
    };
    bool valid_req(const cv::Point2d& c, const cv::Point2d& d_next, const cv::Point2d& d_prev, double arm_next,
                   double arm_prev) const;
    static std::string memo_key(const cv::Point2d& c, const cv::Point2d& d_next, const cv::Point2d& d_prev,
                                double arm_next, double arm_prev, bool red_inside);
    Memo measure(const cv::Point2d& c, const cv::Point2d& d_next, const cv::Point2d& d_prev, double arm_next,
                 double arm_prev, bool red_inside) const;
    // measure(), or its plan's result for the same request
    Memo measure_or_plan(const Req& r) const;
    const Cam& cam_;
    const CornerConfig& cfg_;
    cv::Mat mask_;                      // a header copy; the Python holds the same array
    mutable cv::Mat dom_;               // (lazy_dom: made by the first measure(), from img_crop_)
    cv::Mat img_crop_;                  // lazy_dom: the crop's pixels (a header), else empty
    mutable bool dom_ready_ = true;
    cv::Mat cpl_;                       // DET_V3_CREF: chroma_planes_f32 of the crop, else empty
    cv::Point2d origin_, lo_, hi_;
    // A hash map, not a tree: the key is only ever looked up whole, never ordered. Two (2026-11-21), by red_inside, which
    // is in the key, so no entry moves -- and a candidate's two squares, which never share one, may be refined on two
    // threads (extract_corners' square loop).
    mutable std::unordered_map<std::string, Memo> memo_[2];
};

// ==========================================================================================
// corners_extract.cpp -- the coarse quads and the orchestration
// ==========================================================================================
// py _pick_tl_tr_br_bl (:461). false == None.
bool pick_tl_tr_br_bl(const Pts2d& p, cv::Point2d out[4]);
// py _quad_candidates (:502) -> (tag, quad), best guess first.
struct QuadCand {
    const char* tag;
    cv::Point2d q[4];
};
void quad_candidates(const Pts2d& pts, double min_area, std::vector<QuadCand>& out);

// (2026-11-21, v3_gpu_refine) One candidate's corner measurements made ahead of its extraction, on the GPU, for the whole
// frame in one call (PipelineV2::corners_of: CornerExtractor::plan_refine on the pool, then gpu::refine_edges, then the
// extractions). What is planned is every corner the quad ranking of either square may ask for (all its coarse quads, each
// quad's four corners), and the quads themselves, which the extraction then takes instead of making them again. A request the
// extraction makes that is in the plan bit for bit is finished from the GPU's two edge passes (RefineCtx::measure_or_plan): the
// same Memo the CPU measures, because the set-up before the passes and everything after them are the CPU's own code, and the
// passes reproduce edge_crossings' arithmetic exactly (test_v3_cuda RefineEdgesOnGpu). Anything else is measured on the CPU.
struct RefinePlan {
    bool has_quads[2] = {false, false};     // by extract_corners' square index (0 outer, 1 inner)
    std::vector<QuadCand> quads[2];
    struct Item {
        RefineCtx::Req r;
        bool prep_ok = false;               // corner_edges_prep
        bool geom_ok[2] = {false, false};   // edge_geom, per edge
        EdgeGeom g[2];
        int job[2] = {-1, -1};              // its edges' rows of `jobs` / `res`
    };
    std::vector<Item> items;                // in the order planned, distinct requests
    std::vector<gpu::EdgeJob> jobs;
    std::vector<gpu::EdgeRes> res;
    bool measured = false;                  // the GPU filled `res`
    // the item holding exactly this request, or -1
    int find(const RefineCtx::Req& r) const;
};
// py _near_border (:1422) / _inside_frame (:1430)
bool near_border(const Pts2d& p, double w, double h, double margin);
bool inside_frame(const cv::Point2d& p, double w, double h, double margin);
// py _refine_quad (:1335)
void refine_quad(const RefineCtx* ctx, const cv::Point2d quad[4], bool red_inside,
                 const CornerConfig& cfg, cv::Point2d out[4], bool mask[4], double& max_shift);
// py _rank_quad_candidates (:1371). false == None.
struct QuadPick {
    const char* name = "";
    cv::Point2d q[4];
    bool rmask[4];
    std::vector<SubsetSolution> sols;
    double reproj = 0.0;
    QuadPick();
};
bool rank_quad_candidates(const std::vector<QuadCand>& cands, double size_m, const Cam& cam,
                          const RefineCtx* ctx, bool red_inside, const CornerConfig& cfg,
                          const SpeedConfig& speed, QuadPick& out);
// py _refine_all (:1871). line_dirs[0] is "inner", line_dirs[1] is "outer".
// `skip_outer`: leave slots 4-7 alone (the complete-blob path owns them and its IPPE pair
// was solved from exactly those four corners).
void refine_all(const RefineCtx& ctx, std::array<cv::Point2f, 8>& uv8, std::array<int, 8>& vis8,
                std::array<std::string, 8>& src8, std::vector<std::string>& reasons,
                const CornerConfig& cfg, double side_outer, const cv::Point2d line_dirs[2][4],
                bool skip_outer = false);

// ==========================================================================================
// corners_complete.cpp -- THE COMPLETE-BLOB PATH (v1's regime 1, by construction)
// ==========================================================================================
// v1's quad_corners_from_contour on the blob's outer boundary: hull, the 0.02..0.18 epsilon
// ladder, a convex 4-gon, TL,TR,BR,BL. The classical function itself (gn::Core), linked in.
bool v1_outer_quad(const Pts2d& outer_all, const Cam& cam, const CornerConfig& cfg,
                   cv::Point2d out[4]);
// v1's DET_EDGE_REFINE (gn::Core::refine_quad_edges, red_inside=true): four whole-side TLS
// line fits, intersected. false = the image does not support it, keep the coarse quad.
bool v1_refine_quad_edges(const cv::Mat& img_bgr, const Cam& cam, const cv::Point2d coarse[4],
                          cv::Point2d out[4]);
// The two measured squares must be in the gate's own size ratio; when they are not, the
// worse one is demoted (never deleted) so the concentric derivation can replace it.
// -1 nothing, 0 inner demoted, 1 outer demoted.
int demote_inconsistent_square(std::array<cv::Point2f, 8>& uv8, std::array<int, 8>& vis8,
                               std::array<std::string, 8>& src8,
                               const std::vector<SubsetSolution>& sols_inner,
                               const std::vector<SubsetSolution>& sols_outer,
                               const CornerConfig& cfg, bool keep_outer, std::string& why);
// ---- the mask's erosion, measured and applied -------------------------------------------
// The per-side outward offset the edge refiner just measured on this blob: refined side line
// minus contour side line, along the side's outward normal, side 0 = TL-TR and round. Also
// hands back the quad's mean side in px, which is what the fraction form is over.
// false when the quad is degenerate.
bool measure_edge_bias(const cv::Point2d coarse[4], const cv::Point2d refined[4], double d[4],
                       double& mean_side_px);
// Push each side of `in` outward by d[k] px and re-intersect: the quad the mask WOULD have
// had without the erosion. false when two consecutive sides are parallel.
bool offset_quad(const cv::Point2d in[4], const double d[4], cv::Point2d out[4]);
// Re-solve the ORIENTATION of a complete-blob pose over both squares at once -- the second
// depth cue that breaks IPPE's twofold normal ambiguity -- keeping the 4-point outer fit's
// translation, range and residual. false = not available (a corner is not independent, the
// solve failed, or its range disagrees), and then the caller must not publish a normal.
bool orient_from_two_depths(const std::array<cv::Point2f, 8>& uv8m,
                            const std::array<bool, 8>& independent, const CornerConfig& cfg,
                            const Cam& cam, SubsetSolution& pose,
                            std::vector<std::string>& reasons);
// Move `q` outward by the session's measured erosion, in place. false = there is no
// meaningful correction to make (and then v1's raw mask quad is NOT used, as measured).
bool debias_quad(cv::Point2d q[4], const EdgeBias& bias, const CornerConfig& cfg,
                 std::vector<std::string>& reasons);
// Is this blob a whole single gate frame? Geometry only; `why` is the reason either way.
bool complete_blob(const GateCandidate& cand, const Pts2d& outer_all, const Pts2d& outer_free,
                   const cv::Point2d quad[4], const CornerConfig& cfg, double w_img,
                   double h_img, std::string& why);

}  // namespace cx
}  // namespace gv2
