// gsc_decide.hpp -- the GSC decision layer in C++ (gsc_chain.hpp's internals): gsc_report_e2c.decide_e2d in the flight form the A3 chain
// runs it (port/s1/ff.py: export forced on, the estimator's attitude for up_cam / stack_axis_map, borrow = "the picture has an estimator
// attitude"; gate=False, a4, exact=True, the print / E2g / E2h / NN checks as gsc_frame / gsc_native_chain pass them), its Ev2 (pinv,
// eigh, svd, restrict, alias_map, exact_alias, rule_restrict, _finish), net_class, e2d_name, nn_name, print_check, print_open_sub,
// e2g_check, e2h_check, Cal, and bd_inst's per-row body (gsc_frame._one) on the stage records.
//
// Numerics. numpy here runs on netlib reference BLAS / LAPACK (Ubuntu's libblas.so.3 / liblapack.so.3): every product numpy makes
// (matmul -> dgemm / dgemv, 1-D dot -> ddot, small add.reduce, np.trace) is a SEQUENTIAL sum from +0 in index order, so the products below
// are written as such loops (not Eigen's tree-shaped reductions); the decompositions call the same LAPACK routines numpy calls (dgesdd
// jobz 'A' / 'S' for svd / pinv, dsyevd 'V' 'L' for eigh) with numpy's workspace queries, so even the signs of the published basis are
// numpy's. Python's round(x, n) (correctly rounded decimal) and np.round (rint(x 10^n) / 10^n) are kept apart.
#pragma once

#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "gsc.hpp"

namespace gsc {
namespace dec {

using V = std::vector<double>;

// ------------------------------------------------------------------------------------------------ small dense matrices (row-major)
struct M {
    int r = 0, c = 0;
    std::vector<double> a;
    M() = default;
    M(int r_, int c_) : r(r_), c(c_), a(static_cast<size_t>(r_) * c_, 0.0) {}
    double& operator()(int i, int j) { return a[static_cast<size_t>(i) * c + j]; }
    double operator()(int i, int j) const { return a[static_cast<size_t>(i) * c + j]; }
    static M eye(int n);
    static M of(const Mat3& R);
    static M of(const Mat6& H);
    M T() const;
    M cols(const std::vector<int>& idx) const;     // A[:, idx]
    M col_range(int c0, int c1) const;              // A[:, c0:c1]
    V col(int j) const;
};
M mm(const M& A, const M& B);                       // A @ B
V mv(const M& A, const V& x);                       // A @ x
V vm(const V& x, const M& A);                       // x @ A
double dot(const V& x, const V& y);
double norm(const V& x);                            // np.linalg.norm (sqrt of the ddot)
// numpy.linalg.svd(A, full_matrices=full): U, s, VT (LAPACK dgesdd); throws std::runtime_error("LinAlgError ...") on no convergence
void svd(const M& A, bool full, M& U, V& s, M& VT);
// numpy.linalg.eigh(A) (UPLO 'L'): ascending w, eigenvectors as columns (LAPACK dsyevd)
void eigh(const M& A, V& w, M& Vv);
M pinv(const M& A, double rcond = 1e-15);           // numpy.linalg.pinv

double py_round(double x, int nd);                  // Python's round(float, nd)
double py_degrees(double x);
double py_radians(double x);
// math.sin / math.cos: libm's sin and cos, never fused into one sincos call (glibc's sincos can differ from sin by an ulp)
double py_sin(double x);
double py_cos(double x);

// gsc_eval.seed(*a): int(md5("|".join(map(str, a))).hexdigest()[:8], 16)
uint32_t md5_seed(const std::vector<std::string>& parts);
std::string md5_hex(const std::string& s);

// ------------------------------------------------------------------------------------------------ one stage-1 group's record + evidence
struct HypD {                                       // a stage-1 hypothesis as the decision layer reads it (gsc_eval.ser / the stack joint)
    bool ok = false;
    Mat3 R = Mat3::Identity();                      // rounded 7
    Vec3 t = Vec3::Zero();                          // rounded 6
    Mat6 H = Mat6::Zero();
    double s2 = 1, support = 0;
    int n_in = 0, n_all = 0;
    struct Alt { Mat3 R; Vec3 t; double support = 0; };
    std::vector<Alt> alts;
};
struct ScoreD { double sup_own = 0, sup_other = 0; bool joint = false; };
struct PrintAltD { std::string name; double score = NAN, score_H_same = NAN; };
struct PrintD {                                     // gsc_print.score's dict (as NativeChain._print_one keeps it)
    int n_px = 0;
    double score = NAN, margin = NAN;
    std::vector<std::string> open;
    std::vector<PrintAltD> alts;
    const PrintAltD* alt(const std::string& n) const;
};
struct AmbAltD { Mat3 R; Vec3 t; double dcost = 0; bool distinct = true; };   // R np.round 6 (of the 7), t np.round 5 (of the 6)
struct AmbHypD {
    std::string same_as;                            // non-empty: {"same_as": H}
    int ring[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};   // "0.0" / "0.1" / "0.2": [n, n_bg, n_gate]
    int n = 0;
    bool has_ref = false;
    double ref_s2 = 1, ref_c_frame = NAN;
    std::vector<AmbAltD> alts;
};
struct AmbD {                                       // e2g_amb's record (NativeChain._e2g_one): None when the stage wrote an error
    bool have = false;
    int n_face = 0, n_open = 0;
    std::vector<std::pair<std::string, AmbHypD>> hyp;
    const AmbHypD* get(const std::string& H) const;
};
struct SeedD { Mat3 R; Vec3 t; double dcost = 0; };   // R np.round 6, t np.round 5, dcost round(., 3)
struct E2hD {                                       // e2h_amb*'s record (no error)
    bool have = false;
    std::string H;
    bool has_ref = false;
    double ref_s2 = 1, ref_c_frame = NAN;
    std::vector<SeedD> seeded;
};
struct NnD { bool have = false; std::array<int, 3> r9t{}, r9b{}; };   // e2h_nn_um at psi = 0 (NN yaw0 reads only it)

struct Rec {
    long long key = 0;
    int group = 0;
    bool stack = false;
    int n_cells = 0;
    std::map<std::string, std::vector<int>> edges;
    bool has_cell_m = false;
    double cell_m = 0;
    bool real = true;
    std::vector<std::pair<std::string, HypD>> hyps;     // "0" (single) or "9t", "9b" (stack), in the record's order
    std::map<std::string, ScoreD> scores;
    Vec3 T9 = Vec3::Zero();                             // hmembers: 9t's "2" = -T9, 9b's "1" = +T9
    // attitude (ff ATT=est): borrowed = the picture has an estimator record
    bool borrowed = false;
    bool has_up = false, has_stack_axis = false;
    Vec3 up_cam = Vec3::Zero(), stack_cam = Vec3::Zero();   // the record's (rounded 8), not yet normalized
    bool has_print = false;
    std::vector<std::pair<std::string, PrintD>> print;
    AmbD amb;
    E2hD e2h;
    NnD nn;
    const HypD* hyp(const std::string& H) const;        // null: absent or None
    const PrintD* pr(const std::string& H) const;
};

struct Cal {                                            // gsc_report_e2c.Cal from native/gsc/calib/gsc_e2l_calib.json (sim = real = the file's)
    std::map<std::string, double> C, K;
    double alpha = 0.0;
    // the picture's camera (Chain::publish sets it for the frame): the amodal registration term of Ev (REG_K, gsc_decide.cpp);
    // null: no registration term (the decision layer as before 2026-11-20)
    const Camera* cam = nullptr;
    void get(const std::string& band, double& c, double& k, double& a) const;
};

// ------------------------------------------------------------------------------------------------ the estimate (gsc_report_e2c.Ev2)
struct Ev {
    M R;
    V t, cl, ce, rhat;
    M S6, Sc0, Sc, B, U;
    V lam;
    int k = 0, n_in = 0;
    double margin = std::numeric_limits<double>::infinity();
    bool subspace = false, alias = false, print_sub = false;
    bool reject = true, full = false, partial = false, pub = false;
    std::string rule, cls_net, band, H;                 // H "" = None (single)
    bool has_axis = false;
    V alias_axis;
    double c_used = 1, kap_used = 1;

    double f_out = 0, sig_reg = 0;                       // the registration term's inputs (outline out of frame, sigma m)

    Ev(const HypD& h, double c, double kap, double alpha, bool rterm, const Camera* cam = nullptr);
    void eig(const M& Bm);
    void restrict(const M& Bnew, double tol = 0.95);
    void finish();
    void alias_map(const V& a);
    void exact_alias();
    void rule_restrict(const std::string& cls, const std::vector<std::string>& side);
};

struct NetClass { std::string cls; std::vector<std::string> side; bool has_side = false; };
NetClass net_class(const Rec& r, double delta0 = 0.15, int ne = 8);

// decide_e2d(rec, cal, 'primary', gate=False, exact=True, export=True (ff), pcheck=True if pcheck, gcheck=True if gcheck,
// hcheck=dict(E2H) if hcheck, ncheck=dict(NN) if ncheck) with gsc_report_e2c.POS_SUB = {'along_bar': True} if pos_sub else None.
// ev null: nothing published (how says why).
struct Decision { std::unique_ptr<Ev> ev; std::string how; };
Decision decide_e2d(const Rec& r, const Cal& cal, bool pcheck, bool gcheck, bool hcheck, bool ncheck, bool pos_sub);

// gsc_frame._one's layer (bd_inst): pub False -> only how
struct Layer {
    bool pub = false;
    std::string how;
    int k = 0;
    double rng_est = 0;
    bool psub = false, alias = false;
    std::string H, cls, member;
    double s2 = 0;
    int n_in = 0, n_all = 0;
    bool has_p = false;                                 // print[H] present (popen / pscore / pmargin otherwise None)
    std::vector<std::string> popen;
    double pscore = NAN, pmargin = NAN;
    V sig, c_cam, lam, t_cam;                           // c_cam np.round 5, t_cam np.round 5, sig np.round(sqrt(lam), 4)
    M Sc, U_cam, R_cam;                                 // Sc np.round 7, U_cam (k x 3) np.round 6, R_cam np.round 6
};
struct RowOut {
    bool error = false;
    std::string err;
    bool no_att = false;
    Layer base, sub;
};
RowOut bd_one(const Rec& r, const Cal& cal);

// E2g ring-bg: the largest share of the hypothesis' face ring (cells >= 0.1 m inside its edges) the net's seg may call background
// before the row abstains (G_BG_MAX: 0.25 unless set, the reference's value; gsc_node sets its gsc_e2g_bg_max). For the whole process:
// set once, before any chain runs
void set_e2g_bg_max(double bg_max);

}  // namespace dec
}  // namespace gsc
