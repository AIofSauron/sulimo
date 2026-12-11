// gsc.hpp -- the GSC fallback's geometry core in C++ (gsc-port S2): the camera and its undistorted cell grid, the kept cells and their
// centre-vote groups, the stratified subsample, the 4-point IPPE RANSAC with MSAC support, the Cauchy IRLS/LM refine, the solve (best
// hypothesis + up to 12 distinct alternatives, lowest cost wins), the stack-group evidence (ring cover, vote filter, joint re-refine) and the
// JSON rounding of the stage-1 record.
//
// A port of tools/amodal_corners/gsc (E2 L's frozen stage 1, run with E2C_VOTE_FILTER=1):
//   gsc_geom.py      Camera (K at 1/3 scale, pixel-centre convention; grid_n by undistortPointsIter, 50 iterations, 1e-12), point_from,
//                    tangent basis, in_ring
//   gsc_eval.py      cov_from_L :49, group_votes :194 (16-px bins, np.unique key order, first argmax, np.median), ser :220
//   gsc_eval_e2c.py  keep :143-149 (pgate >= 0.5 on the float16 values, the 4-neighbour erosion of the seg's gate mask), net :152-153,
//                    edge_counts :47, ring_cover :57, other_votes :72, _do :164-268 (the stack hypotheses 9t / 9b)
//   gsc_solver.py    Problem._core :115 (Mahalanobis residuals), refine :155, ransac :229, subsample :323, solve :608 (no seeds, no
//                    search, no mixture, no H-corr: the frozen chain's settings)
// The flag-gated (gsc_eval_e2c.py) E2C_PICK / GSC_SEARCH / E2H_SEEDS / R3C mixture / HC_* / RF_GROUPS paths are off in the validated chain and not ported.
// resid_corr_inflation is not called by stage 1 (solve gets no net), so it is S3's (E2g evidence).
// The evidence stages after stage 1 (E2f print, E2g, E2h seeded basins, NN naming, R0') are gsc_ev.hpp (gsc-port S3).
//
// Random draws: numpy's default_rng(md5(...)) cannot be reproduced here, so every solve takes its draws (the subsample, the RANSAC
// 4-tuples, the joint subsamples) either injected (the parity harness records Python's: gsc_eval_e2c.py --draws record:<dir>) or from its own RNG
// (Rng, std::mt19937_64; flight).
#pragma once

#include <Eigen/Dense>

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "gsc_par.hpp"
#include "np_random.hpp"

namespace gsc {

using Mat3 = Eigen::Matrix3d;
using Vec3 = Eigen::Vector3d;
using Mat6 = Eigen::Matrix<double, 6, 6>;
using Vec6 = Eigen::Matrix<double, 6, 1>;

// ------------------------------------------------------------------------------------------------ gsc_geom constants
constexpr double HO = 2.69875 / 2, HI = 1.4986 / 2, HD = 0.05;
constexpr int W = 640, H = 360, STRIDE = 4, GW = W / STRIDE, GH = H / STRIDE;
constexpr int SINGLE = 0, UPPER = 1, LOWER = 2;
constexpr double CHI2_2_99 = 9.2103, MED_CHI2_2 = 1.3863;
constexpr double P_GATE = 0.5;
constexpr int MIN_CELLS = 40;
constexpr double JOINT_MIN = 40.0, SEAM_BAND = 0.3;
// gsc_geom.FPX: the module's canonical gollum K at 1/3 scale (NOT the picture's camera); Problem.floor uses it
extern const double FPX_GOLLUM;

// the gsc_geom.K_at(1/3) of a 1920 K
void k_at_third(const double K1920[9], double K[9]);

struct Camera {
    double K[9];          // 640 x 360, pixel-centre convention
    double dist[5];       // k1 k2 p1 p2 k3
    double f;             // K[0]
    std::vector<double> grid_n;   // GH * GW * 2: the undistorted normalized ray of every stride-4 cell centre
    mutable std::shared_ptr<const std::vector<double>> px_rays;   // S3: every pixel centre's ray, 640 x 360 x 2 (gsc_ev.hpp pixel_rays)
    Camera(const double K1920[9], const double dist5[5]);
    void project(const double X[3], double uv[2]) const;    // gsc_geom.Camera.project of one point
    const double* n(int j, int i) const { return &grid_n[2 * (j * GW + i)]; }
};

// ------------------------------------------------------------------------------------------------ counters (deterministic work)
struct Counters {
    long long resid = 0;      // cell x pose residual evaluations (Problem::eval)
    long long ippe = 0;       // solvePnPGeneric IPPE calls
    long long refine = 0;     // refine() calls
    long long lm_iter = 0;    // refine outer iterations (one weighted eval + normal equations each)
    long long lm_try = 0;     // damped steps tried (one cost eval each)
    long long ns_hyp = 0, ns_sup = 0, ns_refine = 0;   // thread CPU split of solve(): IPPE hypotheses, MSAC support, the refines
    void add(const Counters& o) {
        resid += o.resid; ippe += o.ippe; refine += o.refine; lm_iter += o.lm_iter; lm_try += o.lm_try;
        ns_hyp += o.ns_hyp; ns_sup += o.ns_sup; ns_refine += o.ns_refine;
    }
};

// ------------------------------------------------------------------------------------------------ the kept cells of one picture
struct Net {
    int n = 0;
    std::vector<int> js, is;          // cell row / column
    std::vector<double> m;            // 2n normalized ray (cam.grid_n[j, i])
    std::vector<int> surf, bar, bars; // surface id (gsc_geom.surf_of_bar), the network bar class, the solver's stratum
    std::vector<int> mem;             // pmem argmax (first max) -- statistics only, never read by the solve
    std::vector<double> s;            // 2n surface coords (xy)
    std::vector<double> Ss;           // 4n coordinate covariance (cov_from_L), row-major 2x2
    std::vector<double> ctr;          // 3n centre vote (px offset / 64, log depth)
};

// one solve problem: cells (indices into Net) placed on the object with a per-cell member offset
struct Problem {
    int n = 0, n_all = 0;
    std::vector<int> idx;
    std::vector<double> P;            // 3n object points
    std::vector<uint8_t> c0, c1;      // the two columns of R the cell's tangent basis picks (R @ T)
    std::vector<double> Ss;           // 4n
    std::vector<double> m;            // 2n
    std::vector<uint8_t> face;
    std::vector<int> bars;
    double floor = 0.0;
    Counters* cnt = nullptr;

    Problem(const Net& net, const std::vector<int>& cells, const std::vector<std::array<double, 3>>& off_per_cell,
            double sig_floor_px = 0.3);
    // d2 per cell; with r/Wi/Xc non-null also the residual (2n), the 2x2 information (4n) and the camera point (3n)
    void eval(const Mat3& R, const Vec3& t, double* d2, double* r = nullptr, double* Wi = nullptr, double* Xc = nullptr) const;
    double support_of(const Mat3& R, const Vec3& t) const;
};

struct Sol {
    Mat3 R;
    Vec3 t;
    std::vector<double> d2;
    Mat6 H;
    double cost = 0, support = 0;
    int n_in = 0;
    int iters = 0;
};

// throws std::runtime_error("LinAlgError") where numpy.linalg.solve would raise (an exactly singular pivot)
Sol refine(const Problem& pb, const Mat3& R0, const Vec3& t0, int iters = 25, double c2 = 9.0);

// ------------------------------------------------------------------------------------------------ draws
struct Rng {                       // numpy's np.random.default_rng(seed), draw for draw (np_random.hpp)
    npr::Generator g;
    explicit Rng(uint64_t seed) : g(seed) {}
    int below(int n) { return static_cast<int>(g.below(n)); }                          // Generator.choice(a) of a length-n array
    std::vector<int> permutation(const std::vector<int>& a) { return g.permutation(a); } // Generator.permutation(a)
    std::vector<int> choice(const std::vector<int>& pool, int k) { return g.choice(pool, k); }   // choice(pool, k, replace=False)
};

std::vector<int> subsample(const std::vector<int>& bars, Rng& rng, int nmax = 1500);

struct Draws {                     // a group's draws: injected (the parity harness) or numpy's from the chain's seeds
    bool have = false;             // sub / picks / jsub injected
    std::vector<int> sub;
    std::vector<std::array<int, 4>> picks;
    std::map<std::string, std::vector<int>> jsub;   // "9t" / "9b"
    bool seeded = false;           // numpy default_rng(seed_e2c) for the subsample + RANSAC, default_rng(seed_joint[H]) for the joint
    uint64_t seed_e2c = 0;         // subsample (stage1.py: gsc_eval.seed(key, "e2c", idx0), "e2c-joint", H, idx0)
    uint64_t seed_j9t = 0, seed_j9b = 0;
};

// ------------------------------------------------------------------------------------------------ solve
struct RefineRec {
    int k;           // hypothesis index (-1 for a joint refine)
    bool kept;
    Sol sol;
};

struct SolveOut {
    bool ok = false;
    std::vector<Mat3> Rs;              // every IPPE hypothesis, in draw order
    std::vector<Vec3> ts;
    std::vector<double> sup;
    std::vector<int> order;
    std::vector<RefineRec> refines;    // every refine in call order
    std::vector<int> sols;             // indices into refines of the distinct solutions, in order
    int ibest = -1, irunner = -1;      // indices into sols
    double s2 = 1.0, margin = 0.0;
    int n_hyp = 0, n_all = 0;
};

// the RANSAC hypotheses: picks injected (draws non-null) or drawn from rng (n_draw draws)
void ransac(const Problem& pb, const std::vector<std::array<int, 4>>* picks, Rng* rng, int n_draw, std::vector<Mat3>& Rs,
            std::vector<Vec3>& ts);
SolveOut solve(const Problem& pb, const std::vector<std::array<int, 4>>* picks, Rng* rng, int n_draw = 256, int n_refine = 6);

// np.argsort(key) (kind quicksort): numpy's introsort replicated, so ties come out in numpy's order
std::vector<int> np_argsort(const std::vector<double>& key);

// numpy round(x, d): rint(x * 10^d) / 10^d
double np_round(double x, int d);
Mat3 round_R(const Mat3& R);
Vec3 round_t(const Vec3& t);

// ------------------------------------------------------------------------------------------------ one picture (stage 1)
struct Hyp {                 // a serialized hypothesis (gsc_eval.ser + the stack's joint update)
    bool ok = false;
    Mat3 R;                  // rounded to 7
    Vec3 t;                  // rounded to 6
    Mat6 H;
    double s2 = 1, support = 0, margin = 0, cost = 0;
    int n_in = 0, n_all = 0, n_hyp = 0;
    struct Alt { Mat3 R; Vec3 t; double support, cost; };
    std::vector<Alt> alts;
    bool joint = false;      // stack: the joint re-refine replaced R, t, H, s2, n_in, n_all
    double joint_support = 0;
    int joint_n = 0;
};

struct OcRec { std::string H; int rnd; int n_raw; std::vector<int> oc; double sup_o; };

struct StackScore {
    double sup_own = 0, sup_other = 0;
    int n_absent = 0, n_pred = 0, n_other_cells = 0, n_other_raw = 0;
    bool joint = false;
    double score = 0;
};

struct GroupOut {
    int group = -1;
    bool stack = false;
    int n_cells = 0, n_sub = 0, n_face = 0;
    std::vector<int> sub;                      // the subsample (positions in the group)
    std::map<std::string, std::vector<int>> edges;
    double ray[3] = {0, 0, 1};
    bool has_cell_m = false;
    double cell_m = 0;
    Hyp h0;
    SolveOut trace;
    // stack only
    std::map<std::string, Hyp> hyps;           // "9t" / "9b"
    std::map<std::string, StackScore> scores;
    std::map<std::string, RefineRec> joints;
    std::map<std::string, std::vector<int>> jsubs;
    std::vector<OcRec> ocs;
    int v9t = 0, v9b = 0, n_seam_bot = 0, n_seam_top = 0;
    std::map<int, int> n_mem_net;
    double T9[3] = {0, 0, 0};
    // cost
    Counters cnt;
    long long cpu_ns = 0;      // thread CPU time of the group (min over repeats)
    std::string error;
};

struct CellsIn {             // a picture's decoded cells (gsc_infer / gsc_decode: p >= 0.3), as float64 (float16 / float32 exact)
    int n = 0;
    const int* j = nullptr;
    const int* i = nullptr;
    const double* pgate = nullptr;
    const int* bar = nullptr;
    const double* pmem = nullptr;   // 3n
    const double* xy = nullptr;     // 2n
    const double* L = nullptr;      // 3n
    const double* ctr = nullptr;    // 3n
    const uint8_t* seg = nullptr;   // GH x GW argmax (0 bg, 1 face, 2 side, ...)
};

class Picture {
public:
    Picture(const Camera& cam, const CellsIn& c);
    const std::vector<int>& keep() const { return keep_; }
    const std::vector<std::vector<int>>& groups() const { return groups_; }
    const Net& net() const { return net_; }
    const Camera& cam() const { return cam_; }
    const std::vector<uint8_t>& seg() const { return seg_; }       // GH x GW network seg argmax
    long long prep_cpu_ns() const { return prep_ns_; }
    // stack: the group's kind (map association in flight, the label majority offline); T9: the 9t member's offset from 9b
    GroupOut solve_group(int g, bool stack, const double T9[3], const Draws* draws, uint64_t seed, int reps = 1) const;

private:
    void solve_group_once(int g, bool stack, const double T9[3], const Draws* draws, uint64_t seed, GroupOut& out) const;
    const Camera& cam_;
    Net net_;
    std::vector<int> keep_;
    std::vector<std::vector<int>> groups_;
    std::vector<int> cellmap_;     // GH*GW -> kept index or -1
    std::vector<uint8_t> bg_;      // GH*GW seg == 0
    std::vector<uint8_t> seg_;     // GH*GW seg argmax
    long long prep_ns_ = 0;
};

std::vector<std::vector<int>> group_votes(const Net& net, const Camera& cam, int min_cells = MIN_CELLS);
// picture cells whose ray hits the face ring (z = -HD) of a member at (R, t_o), lam > 0.2
std::vector<uint8_t> ring_cover(const Camera& cam, const Mat3& R, const Vec3& t_o);

long long thread_cpu_ns();

// shared numerics (gsc_solver.cpp)
double pairwise_sum(const double* a, long n);        // numpy's pairwise add.reduce of a contiguous float64 axis
Mat3 so3_exp(const Vec3& w);                         // gsc_solver.so3_exp
double median_of(std::vector<double> v);             // np.median (NaN-free input)

}  // namespace gsc
