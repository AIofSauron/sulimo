// eskf15_core.hpp -- the numerics of flight_client/eskf15.py's ESKF15, in C++.
//
// A line-for-line port of the Python reference (Sola 2017 ESKF, 15 error states,
// rewind buffer). The Python module stays the single source of truth: every
// configuration value is handed in by flight_client/eskf15_native.py, which also
// keeps the orchestration that is not hot (apply_at, rewind_scope, the UpdateResult
// log, seeding) as the reference's own Python code.
//
// NUMERICS CONTRACT. Every expression is evaluated in the order numpy evaluates the
// reference's, so the result is bit-identical to the reference running on numpy with
// the reference BLAS/LAPACK (Ubuntu's numpy 1.21.5, the boards' version):
//   * matrix products: each element summed over k ascending from +0.0, no FMA
//     (what reference dgemm/dgemv/ddot do; -ffp-contract=off in native/build.sh);
//   * elementwise expressions in the reference's left-to-right order;
//   * np.linalg.solve: LAPACK dgesv as reference LAPACK 3.10 computes it (dgetrf2's
//     recursive LU, dlaswp, dtrsm), reproduced in lapack_solve();
//   * a Python float or numpy scalar `x ** 2` is libm pow(x, 2) (it differs from x*x
//     in ~0.1 % of cases); a numpy ARRAY `a ** 2` is a*a. pow/sin/cos go through
//     opaque function pointers so the compiler can neither fold pow(x, 2) into x*x
//     nor merge sin and cos into sincos.
// Against numpy linked to OpenBLAS (pip numpy 2.x: FMA kernels, other summation
// orders) the agreement is to rounding, not to the bit.
#pragma once

#include <Eigen/Core>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace eskf {

constexpr int NX = 15;
constexpr int IP = 0, IV = 3, ITH = 6, IAB = 9, IWB = 12;

using V3 = Eigen::Matrix<double, 3, 1>;
using V4 = Eigen::Matrix<double, 4, 1>;
using V15 = Eigen::Matrix<double, 15, 1>;
using M3 = Eigen::Matrix<double, 3, 3, Eigen::RowMajor>;
using M15 = Eigen::Matrix<double, 15, 15, Eigen::RowMajor>;
using MatX = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using VecX = Eigen::Matrix<double, Eigen::Dynamic, 1>;

// libm, never folded or merged by the compiler (see NUMERICS CONTRACT).
double lpow(double x, double y);
double lsin(double x);
double lcos(double x);

// ------------------------------------------------------------------ helpers --
// Products in the reference-BLAS order: out(i,j) = sum_k a(i,k) b(k,j), k ascending from +0.
template <class A, class B>
MatX mm(const A& a, const B& b) {
    const Eigen::Index n = a.rows(), K = a.cols(), m = b.cols();
    if (b.rows() != K) throw std::invalid_argument("mm: shape mismatch");
    MatX c(n, m);
    for (Eigen::Index i = 0; i < n; ++i)
        for (Eigen::Index j = 0; j < m; ++j) {
            double s = 0.0;
            for (Eigen::Index k = 0; k < K; ++k) s = s + a(i, k) * b(k, j);
            c(i, j) = s;
        }
    return c;
}
// a @ b.T
template <class A, class B>
MatX mm_bt(const A& a, const B& b) {
    const Eigen::Index n = a.rows(), K = a.cols(), m = b.rows();
    if (b.cols() != K) throw std::invalid_argument("mm_bt: shape mismatch");
    MatX c(n, m);
    for (Eigen::Index i = 0; i < n; ++i)
        for (Eigen::Index j = 0; j < m; ++j) {
            double s = 0.0;
            for (Eigen::Index k = 0; k < K; ++k) s = s + a(i, k) * b(j, k);
            c(i, j) = s;
        }
    return c;
}
// Fixed-size 3x3 product (same order), and 15x15 ones for the hot path.
M3 mm3(const M3& a, const M3& b);
V3 mv3(const M3& a, const V3& x);    // a @ x
V3 mtv3(const M3& a, const V3& x);   // a.T @ x
void mm15(const M15& a, const M15& b, M15& c);     // c = a @ b
void mm15_bt(const M15& a, const M15& b, M15& c);  // c = a @ b.T
double norm3(const V3& x);           // np.linalg.norm: sqrt(dot(x, x))

M3 skew(const V3& v);
M3 quat_to_rot(const V4& q);
V4 quat_normalize(const V4& q);
V4 quat_mul(const V4& a, const V4& b);
V4 quat_from_rotvec(const V3& rv);
M3 right_jacobian(const V3& phi);

// np.linalg.solve(A, B) as LAPACK dgesv (reference 3.10). B is n x nrhs; overwritten
// with the solution. Returns false when A is exactly singular (LinAlgError).
bool lapack_solve(const MatX& A, MatX& B);

// ----------------------------------------------------------------- the state --
// Copy-on-write storage for every array the Python side can see. A numpy view keeps a
// reference; when the filter writes while a view is alive it moves to a fresh buffer
// and the view keeps the old values -- exactly what the reference's rebinding
// (`self.P = ...`) does to an array a caller is holding. Writes made THROUGH a view
// (`e.P[3:6, 3:6] = 0`) land in the live buffer, as they do on the reference's array.
class Cow {
   public:
    explicit Cow(size_t n) : n_(n), d_(alloc(n)) { std::memset(d_.get(), 0, n * sizeof(double)); }
    size_t size() const { return n_; }
    const double* r() const { return d_.get(); }
    double* w() {                                  // partial write: keep the contents
        if (d_.use_count() > 1) {
            auto nd = alloc(n_);
            std::memcpy(nd.get(), d_.get(), n_ * sizeof(double));
            d_ = nd;
        }
        return d_.get();
    }
    double* fresh() {                              // full overwrite follows
        if (d_.use_count() > 1) d_ = alloc(n_);
        return d_.get();
    }
    std::shared_ptr<double> share() const { return d_; }

   private:
    static std::shared_ptr<double> alloc(size_t n) {
        return std::shared_ptr<double>(new double[n], std::default_delete<double[]>());
    }
    size_t n_;
    std::shared_ptr<double> d_;
};

// A Python `t_us`: None, an int, or a float (the reference stores what it is given).
struct TUs {
    enum Kind : uint8_t { NONE, INT, FLT } k = NONE;
    int64_t i = 0;
    double f = 0.0;
    static TUs none() { return TUs(); }
    static TUs of_int(int64_t v) { TUs t; t.k = INT; t.i = v; return t; }
    static TUs of_float(double v) { TUs t; t.k = FLT; t.f = v; return t; }
    bool has() const { return k != NONE; }
    double as_double() const { return k == INT ? static_cast<double>(i) : f; }
    // Python `int == self` (exact for |values| < 2^53, which microsecond stamps are)
    bool eq_int(int64_t x) const {
        if (k == INT) return i == x;
        if (k == FLT) return static_cast<double>(x) == f;
        return false;
    }
    int64_t to_int() const;   // Python int(): truncation; ValueError/OverflowError as Python's
};

struct Pad {                      // an update noted in the buffer (_mark_pad)
    int kind = 0;                 // 1 'rest' (a, w), 2 'zupt' (s), 3 'level_fc' (y in a, sigma in s)
    V3 a = V3::Zero(), w = V3::Zero();
    double s = 0.0;
};

// eskf15.ColoredBias (gsc-corrfus): per-track unit Ornstein-Uhlenbeck bias states held next to P --
// u (3m), X = cov(dx, u) (15 x 3m), B = cov(u) (3m x 3m). Slot bookkeeping (which track, when last used)
// is the Python side's (it maps its track keys to the integer ids kept here); the numerics are here, so the
// predict, the rewind buffer and every correction carry them. `on` false: every path is the 15-state one.
struct CB {
    bool on = false;
    double tau = 0.0, drop_tau = 5.0;
    long max_slots = 4;
    bool consider = false;
    std::vector<int64_t> keys;        // track ids, one per slot
    std::vector<uint8_t> has_last;    // last use: None or a Python number
    std::vector<double> last;
    std::vector<uint8_t> konst;       // gsc-corrsig: 1 = a random-constant slot (rho 1; ColoredBias.const)
    VecX u;
    MatX X;
    MatX B;
    int m() const { return static_cast<int>(keys.size()); }
    void clear() {
        keys.clear();
        has_last.clear();
        last.clear();
        konst.clear();
        u.resize(0);
        X.resize(15, 0);
        B.resize(0, 0);
    }
};

// landmark_partial's bias argument (eskf15.ESKF15Base.landmark_partial): none, one OU track's (key, Hb), or a list of
// (key, Hb, const) -- Hb k x 3
enum PBiasMode { PB_NONE = 0, PB_TUPLE = 1, PB_LIST = 2 };
struct PBias {
    int64_t key = 0;
    MatX Hb;
    bool konst = false;
};
struct LmPartial {                // landmark_partial's (H_k, r, S, V, Hu)
    MatX Hk, S, V, Hu;
    VecX r;
    bool has_hu = false;
};

struct Snap {                     // one _push_snapshot entry
    int64_t t_us = 0;
    double dt = 0.0;
    V3 a, w, p, v;
    V3 a_rest;                    // the at-rest test's sample (predict's a_rest; a when none), replayed with a
    V4 q;
    V3 ab, wb;
    M15 P;
    bool has_pa = false, has_pw = false;
    V3 pa = V3::Zero(), pw = V3::Zero();
    bool has_rs = false;
    double rs = 0.0;
    bool ar = false;
    std::vector<Pad> pads;        // in the order they were made
    CB cb;                        // ColoredBias states at this epoch (on false: none)
};

struct Rec {                      // the fields of one eskf15.UpdateResult
    std::string name;
    bool accepted = false;
    bool has_nis = false;
    double nis = 0.0;
    int dof = 0;
    double inflated = 1.0, dp = 0.0, dv = 0.0, dth = 0.0;
    bool has_innov = false;
    VecX innov;
    double rewound_ms = 0.0;      // UpdateResult.rewound_ms (the orchestration's apply_at sets it)
};

struct Config {                   // module globals the C++ paths read (eskf15_native._configure)
    double dt_max = 0.10, ab_sanity = 1.0;
    double rest_w = 0.02, rest_a = 0.15, rest_hold_s = 0.5;
    double rewind_buf_s = 1.2;
    double sigma_zupt = 0.01, sigma_lvl = 0.05, sigma_gb = 0.002, sigma_ab0 = 0.10;
    std::map<long, double> chi2_95{{1, 3.841}, {2, 5.991}, {3, 7.815}};
    std::map<long, double> chi2_999{{1, 10.828}, {2, 13.816}, {3, 16.266}};
    double chi2_95_get(long dof) const {
        auto it = chi2_95.find(dof);
        return it == chi2_95.end() ? 7.815 : it->second;
    }
    double chi2_999_get(long dof) const {
        auto it = chi2_999.find(dof);
        return it == chi2_999.end() ? 16.266 : it->second;
    }
};

// Module globals the orchestration reads (eskf15_orch.cpp; handed in by eskf15_native.py).
struct OrchConfig {
    bool capts_batch = true;          // VIS_CAP_BATCH
    bool g_from_seed = true;          // G_FROM_SEED
    double g_seed_tol = 0.3;          // G_SEED_TOL
    double level_fc_min_dt = 0.0;     // LEVEL_FC_MIN_DT
    double level_fc_sigma_deg = 2.0;  // LEVEL_FC_SIGMA_DEG
    bool level_fc_in_flight = true;   // LEVEL_FC_IN_FLIGHT (false: update_level_fc skips once armed)
    double lm_att_couple = 0.0;       // LM_ATT_COUPLE
    bool r5_honest = false;           // R5_HONEST_ALONG_GATE
    double r5_chi2 = 0.0;             // R5_ALONG_GATE_CHI2
    V3 g_ned0 = V3(0.0, 0.0, 9.81);   // G_NED
};

// CPython 3.10's math.hypot(x, y) (Modules/mathmodule.c vector_norm), not libm's hypot.
double py_hypot(double x, double y);
// aigp.rotations.quat_to_euler / euler_to_quat, numpy scalar order
V3 quat_to_euler(const V4& q);
V4 euler_to_quat(double roll, double pitch, double yaw);

class Core {
   public:
    Core();

    // ---- arrays visible to Python (copy-on-write) ----
    Cow p{3}, v{3}, q{4}, ab{3}, wb{3}, P{225};
    Cow accel_scale{3}, gyro_scale{3}, g_ned{3}, w_body{3}, a_body{3}, last_a_world{3};

    // ---- scalars ----
    Config cfg;
    double sigma_a = 0, sigma_w = 0, sigma_aw = 0, sigma_ww = 0, sigma_prw = 0;
    double sigma_prw_z_scale = 1, sigma_aw_z_scale = 1, sigma_ab0_z_scale = 1;
    bool euler_integration = false;
    bool second_order = true;
    bool gyro_map_is_eye = true;
    M3 gyro_map = M3::Identity();
    bool dsa_valid = false;
    M3 dsa = M3::Identity();          // diag(accel_scale), rebuilt when accel_scale is rebound
    bool has_prev_a = false, has_prev_w = false;
    V3 prev_a = V3::Zero(), prev_w = V3::Zero();
    V3 last_k = V3::Ones();
    bool has_last_F = false;
    M15 last_F;
    TUs t_us, abz_inflate_us, arm_us;
    std::deque<Snap> buf;
    bool armed = false, at_rest = false;
    bool has_rest_since = false;
    double rest_since = 0.0;
    bool has_arm_p = false;
    V3 arm_p = V3::Zero();
    int launch_relief_done = -1;      // -1: attribute unset (getattr default True), 0/1
    long n_predict = 0, n_dt_reject = 0, ab_sanity_hits = 0;

    // Records made since the last take_records() (the Python side logs them).
    std::vector<Rec> recs;

    // Hooks into Python for the one path that reads the environment at call time.
    std::function<double(const std::string&, double)> envf;
    std::function<void(const std::string&)> print;

    // ---- state access ----
    V3 get3(const Cow& c) const { return Eigen::Map<const V3>(c.r()); }
    V4 getq() const { return Eigen::Map<const V4>(q.r()); }
    void set3(Cow& c, const V3& x) { Eigen::Map<V3>(c.fresh()) = x; }
    void setq(const V4& x) { Eigen::Map<V4>(q.fresh()) = x; }
    Eigen::Map<const M15> Pm() const { return Eigen::Map<const M15>(P.r()); }
    void setP(const M15& x) { Eigen::Map<M15>(P.fresh()) = x; }

    // ---- the reference's methods ----
    // a_rest: the sample the at-rest test reads (the raw specific force when a_m is the estimator's
    // lead-compensated one, ESKF15_ACC_LAG_S); nullptr: a_m itself
    bool predict(const V3& a_m, const V3& w_m, double dt, const TUs& t, const V3* a_rest = nullptr);
    M15 transition_matrix(const M3& R_eff, const V3& a_eff, const V3& dtheta, double dt,
                          bool half_step, const V3* k);
    void propagate_cov(const M3& R_eff, const V3& a_eff, const V3& dtheta, double dt,
                       bool half_step, const V3* k);
    void inflate_for_gap(double gap_s);
    void update_rest_state(const V3& a_m, const V3& w_m, double dt);
    void push_snapshot(const TUs& t, double dt, const V3& a_m, const V3& w_m, const V3* a_rest = nullptr);
    void restore(const Snap& e);
    void mark_pad(const Pad& rec);
    // _rewind_begin with an int cap and a buffer of >= 2 (the Python side checks those)
    bool rewind_begin(int64_t cap, std::vector<Snap>& tail, double& rewound_ms);
    void rewind_end(std::vector<Snap>& tail);
    void inflate_abz();
    void apply_rest(const V3& a_m, const V3& w_m);
    void apply_zupt(double s);
    Rec& apply_level_fc(const V3& y, double sig);
    // consider (eskf15 _correct's consider; nullptr = off): a 15 x c orthonormal basis of Schmidt consider directions,
    // K <- K - C (C^T K) after the gain scaling
    Rec& correct(const MatX& H, const VecX& r, const MatX& V, const std::string& name, long dof,
                 bool gate, double att_gain_scale, double bias_gain_scale, const MatX* Hu = nullptr,
                 const MatX* consider = nullptr);
    // ColoredBias (gsc-corrfus): eskf15.ColoredBias.decay, the augmented _correct_aug, a row of X zeroed
    CB cb;
    void cb_decay(double dt, const M15* F);
    Rec& correct_aug(const MatX& H, const VecX& r, const MatX& V0, const std::string& name, long dof,
                     bool gate, double att_gain_scale, double bias_gain_scale, const MatX* Hu,
                     const MatX* consider = nullptr);
    // ---- the RANK-k PARTIAL landmark measurement (eskf15.ESKF15Base.landmark_partial / update_landmark_body_partial /
    //      stack_consider_basis; aligned-fallback M1, gsc-corrfus bias, round-3 consider). Every expression in numpy's order.
    // landmark_partial: (Hk, r, S, V[, Hu]) at the current state. p_L the landmark, or alias (n x 3 rows) a moment-matched
    // mixture of n landmarks (then p_L is ignored). bias: PB_NONE; PB_TUPLE one OU track (key, Hb) (bias[0]); PB_LIST
    // several (key, Hb, const). Hu (k x 3m) is set when the bias states are on and a bias is given (has_hu).
    LmPartial landmark_partial(const V3& pos_body, const MatX& U, const MatX& R_sub, const V3& p_L, const std::vector<V3>* alias,
                               PBiasMode mode, const std::vector<PBias>& bias) const;
    MatX stack_consider_basis(const V3& axis_world) const;
    // update_landmark_body_partial's _do (inside apply_at): admit the bias slots, score, gate at chi2_k 99 %, correct
    Rec& landmark_partial_do(const V3& pos_body, const MatX& U, const MatX& R_sub, const V3& p_L, const std::vector<V3>* alias,
                             double ags, const V3* consider_axis, PBiasMode mode, const std::vector<PBias>& bias);
    void cb_zero_row(int row);
    void inject(const V15& dx);
    void landmark_H(const V3& p_L, MatX& H, V3& h0) const;
    MatX along_gate_V(const MatX& H, const VecX& r, const MatX& V, const V3& pos_body,
                      double chi2, const MatX* Hu = nullptr) const;
    // gsc-fbgate map states: ColoredBias.prune / add / drop and ESKF15Base._cb_admit (the slot bookkeeping the Python wrapper
    // otherwise runs on a read-out copy), at the core's t_us; the C++ map fusion's key ids are its own (negative) integers
    int cb_slot(int64_t key) const;
    void cb_drop(int i);
    void cb_prune();
    void cb_add(int64_t key, bool konst);
    void cb_admit(int64_t key, bool konst);
    // update_landmark_body's _do with ColoredBias slots seen through Hu (3 x 3m): r - Hu u, the augmented along-ray gate
    Rec& landmark_do_hu(const V3& pb, const V3& p_L, const MatX& V, const MatX& Hu, double ags, bool honest,
                        double chi2);
    Rec& landmark_do(const V3& pb, const V3& p_L, const MatX& V, double ags, bool honest,
                     double chi2);
    Rec& normal_do(const V3& n_b, const V3& n_L, double sigma);
    // (nis, dof); nis = inf when S is singular
    std::pair<double, long> joint_landmark_nis(const std::vector<V3>& pbs, const std::vector<V3>& pLs,
                                               const std::vector<MatX>& Vs) const;
    void inject_collision_burst(double sig_v, double sig_theta, double sig_wb);
    void reset_core(const V3& p0, const V3& v0, const V4& q0, const M15& P0);

    // ---- stage 2a of the C++ port: the orchestration the flown class kept in Python
    //      (eskf15_orch.cpp; eskf15_native.make_full_class binds it). Each is the
    //      reference's method of the same name, eskf15.ESKF15Base. ----
    OrchConfig ocfg;
    struct Scope {                    // rewind_scope's _rw_scope
        bool open = false, drop = false;
        int64_t cap = 0;
        double rewound_ms = 0.0;
        long n = 0;
        std::vector<Snap> tail;
    };
    Scope scope;
    TUs t_reset_us;                   // _t_reset_us
    long n_stale = 0;
    TUs last_lvl_us;                  // _last_lvl_us (NONE: never set; survives reset, as the attribute does)
    bool has_g_seed = false;
    double g_seed = 0.0;
    double spawn_yaw = 3.141592653589793;

    bool is_stale(const TUs& cap) const;
    // rewind_scope: 0 nothing opened (yield False), 1 rewound (yield True), 2 a dropping scope (yield False)
    int scope_begin(const TUs& cap);
    void scope_end();
    // apply_at, in pieces a Python fn can run between: mode 0 dropped by the scope, 1 inside
    // the scope, 2 stale, 3 at now, 4 rewound (its tail waits on `pending`)
    int apply_begin(const TUs& cap);
    double apply_scope_ms(const TUs& cap);    // mode 1, after fn: the scope's depth, or nan
    double apply_end();                       // mode 4, after fn (even on an exception): replay
    Rec stale_rec();
    template <class F>
    Rec apply_at(const TUs& cap, F&& fn);
    void mark_reset();
    void reanchor(const V3* p0, const V3* v0, const V4* q0, const double* sigma_p, const double* sigma_v,
                  const double* sigma_yaw);
    bool yaw_H(V3& j) const;
    Rec update_yaw(double psi_meas, double sigma, const TUs& cap);
    bool update_level_fc(double roll, double pitch, const double* sigma, const TUs& cap, Rec& out);
    bool update_at_rest(const V3& a_m, const V3& w_m, const double* throttle);
    bool update_zupt(const double* sigma);
    void set_armed(bool armed);
    void seed_from_rest(const V3& a_m, const MatX* w_samples, const double* yaw);
    double at_rest_residual(const V3& a_m) const;
    Rec update_landmark_body(const V3& pb, const V3& p_L, const MatX& V, const TUs& cap, const double* ags);
    // update_landmark_body(bias=[(key, Hb, const), ...]) (gsc-fbgate map states): each slot admitted inside the rewind, then
    // landmark_do_hu with the slots' Hb in their columns
    Rec update_landmark_body_bias(const V3& pb, const V3& p_L, const MatX& V, const TUs& cap, const double* ags,
                                  const std::vector<int64_t>& keys, const std::vector<uint8_t>& konst,
                                  const std::vector<MatX>& Hbs);
    Rec update_normal_body(const V3& n_b, const V3& n_L, double sigma, const TUs& cap);
    // eskf15.update_landmark_body_partial (ags nullptr: LM_ATT_COUPLE; gate chi2_k 99 %, CHI2_99)
    Rec update_landmark_body_partial(const V3& pos_body, const MatX& U, const MatX& R_sub, const V3& p_L,
                                     const std::vector<V3>* alias, const TUs& cap, const double* ags, const V3* consider_axis,
                                     PBiasMode mode, const std::vector<PBias>& bias);

   private:
    struct Pending {
        std::vector<Snap> tail;
        double ms = 0.0;
    };
    std::vector<Pending> pending_;    // apply_begin mode 4 -> apply_end, innermost last

   public:

   private:
    Rec& record(Rec&& r) {
        recs.push_back(std::move(r));
        return recs.back();
    }
    Rec& reject(const std::string& name, long dof, const double* nis, const VecX* innov);
};

// Core::apply_at for a C++ update: `fn` returns the Rec it made (a copy).
template <class F>
Rec Core::apply_at(const TUs& cap, F&& fn) {
    const int mode = apply_begin(cap);
    if (mode == 0 || mode == 2) return stale_rec();
    if (mode == 1) {
        Rec r = fn();
        r.rewound_ms = apply_scope_ms(cap);
        return r;
    }
    if (mode == 3) {
        Rec r = fn();
        if (cap.has() && buf.size() >= 2) r.rewound_ms = std::nan("");
        return r;
    }
    Rec r;
    try {
        r = fn();
    } catch (...) {
        apply_end();
        throw;
    }
    r.rewound_ms = apply_end();
    return r;
}

}  // namespace eskf
