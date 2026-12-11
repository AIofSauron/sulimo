// gsc_decide.cpp -- the GSC decision layer (gsc_decide.hpp): gsc_report_e2c.decide_e2d and what it reaches in the A3 flight form, and
// gsc_frame._one (bd_inst's row), on the stage records the chain (gsc_chain.cpp) assembles.
#include "gsc_decide.hpp"
#include "gsc_reg.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

extern "C" {
void dgesdd_(const char* jobz, const int* m, const int* n, double* a, const int* lda, double* s, double* u, const int* ldu, double* vt,
             const int* ldvt, double* work, const int* lwork, int* iwork, int* info);
void dsyevd_(const char* jobz, const char* uplo, const int* n, double* a, const int* lda, double* w, double* work, const int* lwork,
             int* iwork, const int* liwork, int* info);
}

namespace gsc {
namespace dec {

// ================================================================================================ small dense algebra (numpy on netlib)
M M::eye(int n) {
    M I(n, n);
    for (int q = 0; q < n; ++q) I(q, q) = 1.0;
    return I;
}
M M::of(const Mat3& R) {
    M A(3, 3);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) A(i, j) = R(i, j);
    return A;
}
M M::of(const Mat6& H) {
    M A(6, 6);
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j) A(i, j) = H(i, j);
    return A;
}
M M::T() const {
    M B(c, r);
    for (int i = 0; i < r; ++i)
        for (int j = 0; j < c; ++j) B(j, i) = (*this)(i, j);
    return B;
}
M M::cols(const std::vector<int>& idx) const {
    M B(r, static_cast<int>(idx.size()));
    for (int i = 0; i < r; ++i)
        for (size_t j = 0; j < idx.size(); ++j) B(i, static_cast<int>(j)) = (*this)(i, idx[j]);
    return B;
}
M M::col_range(int c0, int c1) const {
    c0 = std::max(0, std::min(c0, c));
    c1 = std::max(c0, std::min(c1, c));
    M B(r, c1 - c0);
    for (int i = 0; i < r; ++i)
        for (int j = c0; j < c1; ++j) B(i, j - c0) = (*this)(i, j);
    return B;
}
V M::col(int j) const {
    V v(r);
    for (int i = 0; i < r; ++i) v[i] = (*this)(i, j);
    return v;
}

// dgemm / dgemv / ddot of netlib: each output a sum from +0, the terms added in index order (no FMA: -ffp-contract=off)
M mm(const M& A, const M& B) {
    if (A.c != B.r) throw std::invalid_argument("mm: shapes");
    M C(A.r, B.c);
    for (int i = 0; i < A.r; ++i)
        for (int j = 0; j < B.c; ++j) {
            double s = 0.0;
            for (int l = 0; l < A.c; ++l) s += A(i, l) * B(l, j);
            C(i, j) = s;
        }
    return C;
}
V mv(const M& A, const V& x) {
    if (A.c != static_cast<int>(x.size())) throw std::invalid_argument("mv: shapes");
    V y(A.r);
    for (int i = 0; i < A.r; ++i) {
        double s = 0.0;
        for (int l = 0; l < A.c; ++l) s += A(i, l) * x[l];
        y[i] = s;
    }
    return y;
}
V vm(const V& x, const M& A) {
    if (A.r != static_cast<int>(x.size())) throw std::invalid_argument("vm: shapes");
    V y(A.c);
    for (int j = 0; j < A.c; ++j) {
        double s = 0.0;
        for (int l = 0; l < A.r; ++l) s += x[l] * A(l, j);
        y[j] = s;
    }
    return y;
}
double dot(const V& x, const V& y) {
    double s = 0.0;
    for (size_t q = 0; q < x.size(); ++q) s += x[q] * y[q];
    return s;
}
double norm(const V& x) { return std::sqrt(dot(x, x)); }

void svd(const M& A, bool full, M& U, V& s, M& VT) {
    const int m = A.r, n = A.c, k = std::min(m, n);
    if (m == 0 || n == 0) throw std::invalid_argument("svd: empty matrix");
    const char jobz = full ? 'A' : 'S';
    const int lda = std::max(m, 1), ldu = std::max(m, 1);
    const int ucols = full ? m : k, vtrows = full ? n : k;
    const int ldvt = std::max(vtrows, 1);
    std::vector<double> Af(static_cast<size_t>(m) * n), Uf(static_cast<size_t>(ldu) * ucols), VTf(static_cast<size_t>(ldvt) * n);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j) Af[i + static_cast<size_t>(m) * j] = A(i, j);
    s.assign(k, 0.0);
    std::vector<int> iw(8 * static_cast<size_t>(k));
    int info = 0, lw = -1;
    double wq = 0;
    dgesdd_(&jobz, &m, &n, Af.data(), &lda, s.data(), Uf.data(), &ldu, VTf.data(), &ldvt, &wq, &lw, iw.data(), &info);
    if (info != 0) throw std::runtime_error("LinAlgError: SVD did not converge");
    lw = static_cast<int>(wq);
    if (lw == 0) lw = 1;
    std::vector<double> W(lw);
    dgesdd_(&jobz, &m, &n, Af.data(), &lda, s.data(), Uf.data(), &ldu, VTf.data(), &ldvt, W.data(), &lw, iw.data(), &info);
    if (info != 0) throw std::runtime_error("LinAlgError: SVD did not converge");
    U = M(m, ucols);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < ucols; ++j) U(i, j) = Uf[i + static_cast<size_t>(ldu) * j];
    VT = M(vtrows, n);
    for (int i = 0; i < vtrows; ++i)
        for (int j = 0; j < n; ++j) VT(i, j) = VTf[i + static_cast<size_t>(ldvt) * j];
}

void eigh(const M& A, V& w, M& Vv) {
    const int n = A.r;
    if (A.c != n || n == 0) throw std::invalid_argument("eigh: square, non-empty");
    const char jobz = 'V', uplo = 'L';
    const int lda = std::max(n, 1);
    std::vector<double> Af(static_cast<size_t>(n) * n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) Af[i + static_cast<size_t>(n) * j] = A(i, j);
    w.assign(n, 0.0);
    int info = 0, lw = -1, liw = -1, iwq = 0;
    double wq = 0;
    dsyevd_(&jobz, &uplo, &n, Af.data(), &lda, w.data(), &wq, &lw, &iwq, &liw, &info);
    if (info != 0) throw std::runtime_error("LinAlgError: Eigenvalues did not converge");
    lw = static_cast<int>(wq);
    liw = iwq;
    if (lw < 1) lw = 1;
    if (liw < 1) liw = 1;
    std::vector<double> W(lw);
    std::vector<int> IW(liw);
    dsyevd_(&jobz, &uplo, &n, Af.data(), &lda, w.data(), W.data(), &lw, IW.data(), &liw, &info);
    if (info != 0) throw std::runtime_error("LinAlgError: Eigenvalues did not converge");
    Vv = M(n, n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) Vv(i, j) = Af[i + static_cast<size_t>(n) * j];
}

static inline double np_maximum(double a, double b) { return (a >= b || std::isnan(a)) ? a : b; }

M pinv(const M& A, double rcond) {
    M U, VT;
    V s;
    svd(A, false, U, s, VT);
    const int k = static_cast<int>(s.size());
    double mx = s[0];
    for (int q = 1; q < k; ++q) mx = np_maximum(mx, s[q]);
    const double cutoff = rcond * mx;
    for (int q = 0; q < k; ++q) s[q] = (s[q] > cutoff) ? 1.0 / s[q] : 0.0;
    M S(k, U.r);                                   // multiply(s[..., newaxis], transpose(u))
    for (int l = 0; l < k; ++l)
        for (int j = 0; j < U.r; ++j) S(l, j) = s[l] * U(j, l);
    return mm(VT.T(), S);                          // matmul(transpose(vt), .)
}

double py_round(double x, int nd) {
    if (!std::isfinite(x)) return x;
    char buf[400];
    std::snprintf(buf, sizeof buf, "%.*f", nd, x);
    return std::strtod(buf, nullptr);
}
static const double PI_ = 3.141592653589793;
double py_degrees(double x) { return x * (180.0 / PI_); }
double py_radians(double x) { return x * (PI_ / 180.0); }
__attribute__((noinline)) double py_sin(double x) { return std::sin(x); }
__attribute__((noinline)) double py_cos(double x) { return std::cos(x); }

// ------------------------------------------------------------------------------------------------ md5 (RFC 1321)
namespace {
struct Md5 {
    uint32_t a0 = 0x67452301, b0 = 0xefcdab89, c0 = 0x98badcfe, d0 = 0x10325476;
    void block(const uint8_t* p) {
        static const uint32_t K[64] = {
            0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501, 0x698098d8, 0x8b44f7af, 0xffff5bb1,
            0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821, 0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453,
            0xd8a1e681, 0xe7d3fbc8, 0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a, 0xfffa3942,
            0x8771f681, 0x6d9d6122, 0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70, 0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05,
            0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665, 0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d,
            0x85845dd1, 0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391};
        static const int S[64] = {7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9,  14, 20, 5, 9,  14, 20, 5, 9,  14, 20,
                                  5, 9,  14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10, 15, 21, 6, 10, 15, 21,
                                  6, 10, 15, 21, 6, 10, 15, 21};
        uint32_t Mw[16];
        for (int q = 0; q < 16; ++q)
            Mw[q] = uint32_t(p[4 * q]) | (uint32_t(p[4 * q + 1]) << 8) | (uint32_t(p[4 * q + 2]) << 16) | (uint32_t(p[4 * q + 3]) << 24);
        uint32_t A = a0, B = b0, C = c0, D = d0;
        for (int i = 0; i < 64; ++i) {
            uint32_t F;
            int g;
            if (i < 16) { F = (B & C) | (~B & D); g = i; }
            else if (i < 32) { F = (D & B) | (~D & C); g = (5 * i + 1) % 16; }
            else if (i < 48) { F = B ^ C ^ D; g = (3 * i + 5) % 16; }
            else { F = C ^ (B | ~D); g = (7 * i) % 16; }
            F = F + A + K[i] + Mw[g];
            A = D;
            D = C;
            C = B;
            B = B + ((F << S[i]) | (F >> (32 - S[i])));
        }
        a0 += A; b0 += B; c0 += C; d0 += D;
    }
};
}  // namespace

std::string md5_hex(const std::string& s) {
    Md5 h;
    std::vector<uint8_t> msg(s.begin(), s.end());
    const uint64_t bits = static_cast<uint64_t>(msg.size()) * 8;
    msg.push_back(0x80);
    while (msg.size() % 64 != 56) msg.push_back(0);
    for (int q = 0; q < 8; ++q) msg.push_back(static_cast<uint8_t>(bits >> (8 * q)));
    for (size_t q = 0; q < msg.size(); q += 64) h.block(&msg[q]);
    char out[33];
    const uint32_t w[4] = {h.a0, h.b0, h.c0, h.d0};
    for (int q = 0; q < 16; ++q) std::snprintf(out + 2 * q, 3, "%02x", static_cast<unsigned>((w[q / 4] >> (8 * (q % 4))) & 0xff));
    return std::string(out, 32);
}

uint32_t md5_seed(const std::vector<std::string>& parts) {
    std::string s;
    for (size_t q = 0; q < parts.size(); ++q) {
        if (q) s += '|';
        s += parts[q];
    }
    return static_cast<uint32_t>(std::strtoul(md5_hex(s).substr(0, 8).c_str(), nullptr, 16));
}

// ================================================================================================ records
const PrintAltD* PrintD::alt(const std::string& n) const {
    for (const auto& a : alts)
        if (a.name == n) return &a;
    return nullptr;
}
const AmbHypD* AmbD::get(const std::string& H) const {
    for (const auto& kv : hyp)
        if (kv.first == H) return &kv.second;
    return nullptr;
}
const HypD* Rec::hyp(const std::string& H) const {
    for (const auto& kv : hyps)
        if (kv.first == H) return kv.second.ok ? &kv.second : nullptr;
    return nullptr;
}
const PrintD* Rec::pr(const std::string& H) const {
    if (!has_print) return nullptr;
    for (const auto& kv : print)
        if (kv.first == H) return &kv.second;
    return nullptr;
}
void Cal::get(const std::string& b, double& c, double& k, double& a) const {
    auto ic = C.find(b), ik = K.find(b);
    c = ic == C.end() ? 1.0 : ic->second;
    k = ik == K.end() ? 1.0 : ik->second;
    a = alpha;
}

// ================================================================================================ gsc_report helpers
namespace {

const double SIG_T = 0.5, SV_ = 0.6;
const double CHI2_99_6 = 16.812;
const double DBINS[8] = {0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50};
const int E2D_NMIN = 100;
const double E2D_MARGIN = 1.3, E2D_JOINT_MIN = 40;
const double PRINT_S_MIN = 0.30, PRINT_M_MIN = 0.30;
const double PRINT_SHIFT = 2 * 1.049;
// E2G (gsc_report_e2c.E2G)
const double G_OPEN_MAX = 0.10, G_OPEN_NMIN = 20, G_BG_NMIN = 20, G_LR_OPEN = 4.0, G_LR_DOM = 4.0, G_D_MIN = 0.3,
             G_PX_MIN = 512, G_FACE_MIN = 0.5, G_SIG_MAX = 0.35;
const int G_BG_TOL = 1;                    // "0.1"
// E2g ring-bg: the largest share of the hypothesis' face ring the net's seg may call background. 0.25 here is the reference
// (gsc_report_e2c.E2G bg_max, the parity tests); gsc_node sets its gsc_e2g_bg_max (0.50 since 2026-12-08) through set_e2g_bg_max
double G_BG_MAX = 0.25;
// E2H
const double H_LR_DOM = 4.0, H_LR_OPEN = 4.0, H_D_MIN = 0.3, H_LEVER = 1.35;
// NN
const int NN_NMIN = 300, NN_NOUT = 50;
const double NN_FBG = 0.90, NN_FH = 0.30;

std::string band_of(double r) {
    static const double lo[4] = {0, 3.0, 4.8, 6.5}, hi[4] = {3.0, 4.8, 6.5, 99};
    static const char* nm[4] = {"<3", "3-4.8", "4.8-6.5", ">6.5"};
    for (int q = 0; q < 4; ++q)
        if (lo[q] <= r && r < hi[q]) return nm[q];
    return nm[3];
}

V v3(const Vec3& x) { return V{x[0], x[1], x[2]}; }
V vadd(const V& a, const V& b) {
    V c(a.size());
    for (size_t q = 0; q < a.size(); ++q) c[q] = a[q] + b[q];
    return c;
}
V vsub(const V& a, const V& b) {
    V c(a.size());
    for (size_t q = 0; q < a.size(); ++q) c[q] = a[q] - b[q];
    return c;
}
M outer(const V& a, const V& b) {
    M C(static_cast<int>(a.size()), static_cast<int>(b.size()));
    for (size_t i = 0; i < a.size(); ++i)
        for (size_t j = 0; j < b.size(); ++j) C(static_cast<int>(i), static_cast<int>(j)) = a[i] * b[j];
    return C;
}
M i_minus_outer(const V& a) {                 // np.eye(3) - np.outer(a, a)
    M I = M::eye(3), O = outer(a, a), C(3, 3);
    for (int q = 0; q < 9; ++q) C.a[q] = I.a[q] - O.a[q];
    return C;
}
M neg_skew_I(const V& v) {                    // np.hstack([-skew(v), np.eye(3)])
    const double S[9] = {0.0, -v[2], v[1], v[2], 0.0, -v[0], -v[1], v[0], 0.0};
    M J(3, 6);
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) J(i, j) = -S[3 * i + j];
        J(i, 3 + i) = 1.0;
    }
    return J;
}
double trace(const M& A) {
    double s = 0.0;
    for (int q = 0; q < std::min(A.r, A.c); ++q) s += A(q, q);
    return s;
}
V rotvec(const M& R) {                        // gsc_report.rotvec
    const double x = (trace(R) - 1) / 2;
    const double mn = (x < 1.0) ? x : 1.0;    // min(1.0, x)
    const double c = (mn > -1.0) ? mn : -1.0; // max(-1.0, .)
    const double th = std::acos(c);
    if (th < 1e-9) return V{0.0, 0.0, 0.0};
    const double d = 2 * std::sin(th);
    return V{(R(2, 1) - R(1, 2)) / d * th, (R(0, 2) - R(2, 0)) / d * th, (R(1, 0) - R(0, 1)) / d * th};
}
V cross(const V& a, const V& b) {
    return V{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
int count_gt(const V& s, double th) {
    int n = 0;
    for (double x : s) n += x > th;
    return n;
}
// np.linalg.svd(np.array(D).T, full_matrices=True): Q, sv
void svd_DT(const std::vector<V>& D, M& Q, V& sv) {
    M DT(3, static_cast<int>(D.size()));
    for (size_t j = 0; j < D.size(); ++j)
        for (int i = 0; i < 3; ++i) DT(i, static_cast<int>(j)) = D[j][i];
    M VT;
    svd(DT, true, Q, sv, VT);
}
V UTd(const Ev& ev, const V& d) { return mv(ev.U.T(), d); }   // ev.U.T @ d

std::unique_ptr<Ev> make_ev(const Rec& r, const std::string& H, const Cal& cal) {
    const HypD* h = r.hyp(H.empty() ? "0" : H);
    if (!h) return nullptr;
    // range_of(export): norm(R @ zeros(3) + t)
    const V rc = vadd(mv(M::of(h->R), V{0.0, 0.0, 0.0}), v3(h->t));
    const std::string b = band_of(norm(rc));
    double c, kap, alpha;
    cal.get(b, c, kap, alpha);                // dom "real" / "sim": the same calibration (gsc_frame.load_cal)
    std::unique_ptr<Ev> ev(new Ev(*h, c, kap, alpha, b == ">6.5", cal.cam));
    ev->band = b;
    ev->c_used = c;
    ev->kap_used = kap;
    ev->H = H;
    return ev;
}

V axis_unit(const Vec3& a) {                  // a / np.linalg.norm(a)
    const V x = v3(a);
    const double n = norm(x);
    return V{x[0] / n, x[1] / n, x[2] / n};
}

V stack_axis_map(const Rec& r) {
    if (!r.has_stack_axis) throw std::runtime_error("KeyError: 'stack_cam'");
    return axis_unit(r.stack_cam);
}

std::pair<std::string, std::string> e2d_name(const Rec& r) {
    if (r.n_cells < E2D_NMIN) return {"", "alias:n<100"};
    const ScoreD& t = r.scores.at("9t");
    const ScoreD& b = r.scores.at("9b");
    const double P9t = t.sup_own + t.sup_other, P9b = b.sup_own + b.sup_other;
    std::string nj;
    if (t.joint && t.sup_other >= E2D_JOINT_MIN && P9t >= E2D_MARGIN * std::max(P9b, 1e-9)) nj = "9t";
    if (b.joint && b.sup_other >= E2D_JOINT_MIN && P9b >= E2D_MARGIN * std::max(P9t, 1e-9)) nj = "9b";
    if (!nj.empty()) return {nj, "solver:joint"};
    return {"", "alias:no-evidence"};
}

std::string nn_name(const Rec& r) {
    if (!r.nn.have || r.n_cells < E2D_NMIN) return "";
    std::vector<std::string> ok;
    for (int q = 0; q < 2; ++q) {
        const std::string H = q == 0 ? "9t" : "9b";
        const std::array<int, 3>& eo = q == 0 ? r.nn.r9b : r.nn.r9t;   // o.get(O)
        const std::array<int, 3>& eh = q == 0 ? r.nn.r9t : r.nn.r9b;   // o.get(H)
        const bool o_ok = eo[0] >= NN_NMIN && static_cast<double>(eo[1]) / std::max(eo[0], 1) >= NN_FBG;
        const bool seen = eh[0] >= NN_NOUT;
        const bool h_ok = !seen || static_cast<double>(eh[1]) / eh[0] <= NN_FH;
        if (o_ok && h_ok) ok.push_back(H);
    }
    return ok.size() == 1 ? ok[0] : "";
}

std::pair<bool, std::string> print_check(const Rec& r, const std::string& H) {
    const PrintD* pr = r.pr(H);
    if (!pr) return {false, "print:missing"};
    if (!std::isfinite(pr->score)) return {false, "print:unreadable"};
    if (pr->open.empty()) return {true, "print:geometry-closed"};
    double m = 0;
    bool first = true;
    for (const std::string& a : pr->open) {
        const PrintAltD* q = pr->alt(a);
        if (!q) throw std::runtime_error("KeyError: print alt " + a);
        const double x = q->score_H_same - q->score;
        if (first || x < m) m = x;            // Python min(): replaced only when strictly smaller
        first = false;
    }
    if (pr->score >= PRINT_S_MIN && m >= PRINT_M_MIN) return {true, "print:confirmed"};
    return {false, "print:open"};
}

std::pair<bool, std::string> print_open_sub(const Rec& r, Ev& ev, const std::string& H) {
    const PrintD* pr = r.pr(H);
    if (!pr || pr->open.empty()) return {false, "print:open"};
    std::vector<V> D;
    for (const std::string& a : pr->open) {
        const size_t cm = a.find(',');
        const double sx = std::strtod(a.substr(0, cm).c_str(), nullptr), sy = std::strtod(a.substr(cm + 1).c_str(), nullptr);
        D.push_back(mv(ev.R, V{sx * PRINT_SHIFT, sy * PRINT_SHIFT, 0.0}));
    }
    const NetClass nc = net_class(r, 0.15, 8);     // along_bar
    if ((nc.cls == "one-edge" || nc.cls == "bar-both") && !nc.side.empty())
        D.push_back(nc.side[0] == "top" || nc.side[0] == "bottom" ? ev.R.col(0) : ev.R.col(1));
    M Q;
    V sv;
    svd_DT(D, Q, sv);
    ev.restrict(Q.col_range(count_gt(sv, 1e-6), 3));
    ev.subspace = true;
    ev.print_sub = true;
    ev.finish();
    if (!ev.pub) return {false, "print:open-k0"};
    return {true, "print:open-sub"};
}

// a.get(H) or {}, through same_as
const AmbHypD* amb_entry(const AmbD& a, const std::string& H) {
    const AmbHypD* e = a.get(H);
    if (e && !e->same_as.empty()) e = a.get(e->same_as);
    return e;
}

std::pair<bool, std::string> e2g_check(const Rec& r, Ev& ev, const std::string& H, const std::string& pwhy) {
    if (!r.amb.have) return {false, "e2g:missing"};
    const AmbD& a = r.amb;
    const AmbHypD* e = amb_entry(a, H);
    if (!e) return {false, "e2g:missing"};
    const int no = a.n_open;
    if (a.n_face && no >= G_OPEN_NMIN && static_cast<double>(no) / a.n_face > G_OPEN_MAX) return {false, "e2g:xy-open"};
    const int* rg = e->ring[G_BG_TOL];
    if (rg[1] >= G_BG_NMIN && static_cast<double>(rg[1]) / std::max(rg[0], 1) > G_BG_MAX) return {false, "e2g:ring-bg"};
    if (!e->has_ref) return {false, "e2g:no-ref"};
    const double cf = e->ref_c_frame;
    const double sc = e->ref_s2 * (std::isfinite(cf) ? cf : 1.0);
    const PrintD* pr = r.pr(H);
    const int npx = pr ? pr->n_px : 0;
    const bool evid = npx >= G_PX_MIN && a.n_face >= G_FACE_MIN * std::max(r.n_cells, 1);
    if (pwhy == "print:confirmed" && !evid) return {false, "e2g:print-no-evidence"};
    std::vector<V> D;
    for (const AmbAltD& q : e->alts) {
        if (!q.distinct) continue;
        const double lr = q.dcost / sc;
        if (lr < -G_LR_DOM) return {false, "e2g:dominated"};
        if (lr <= G_LR_OPEN) {
            const V d = vsub(vadd(mv(M::of(q.R), ev.cl), v3(q.t)), ev.ce);
            if (ev.k && norm(UTd(ev, d)) > G_D_MIN) D.push_back(d);
        }
    }
    std::string tag = "e2g:ok";
    if (!D.empty()) {
        if (!evid) return {false, "e2g:second-open"};
        M Q;
        V sv;
        svd_DT(D, Q, sv);
        ev.restrict(Q.col_range(count_gt(sv, 1e-6), 3));
        ev.subspace = true;
        ev.finish();
        if (!ev.pub) return {false, "e2g:second-open-k0"};
        tag = "e2g:second-restricted";
    }
    if (ev.k) {                               // sig_max
        V lam;
        M Uq;
        eigh(mm(mm(ev.U.T(), ev.Sc), ev.U), lam, Uq);
        std::vector<int> keep;
        for (int q = 0; q < static_cast<int>(lam.size()); ++q)
            if (std::sqrt(np_maximum(lam[q], 0.0)) <= G_SIG_MAX) keep.push_back(q);
        if (static_cast<int>(keep.size()) != static_cast<int>(lam.size())) {
            ev.U = mm(ev.U, Uq).cols(keep);
            V l2;
            for (int q : keep) l2.push_back(np_maximum(lam[q], 1e-12));
            ev.lam = l2;
            ev.k = static_cast<int>(keep.size());
            ev.B = ev.U;
            ev.finish();
            if (!ev.pub) return {false, "e2g:loose"};
            tag += ":tight";
        }
    }
    return {true, tag};
}

bool allclose(const Mat3* a, const Mat3& b, double atol) {
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            const double x = a ? (*a)(i, j) : 0.0, y = b(i, j);
            if (!(std::fabs(x - y) <= atol + 1e-5 * std::fabs(y))) return false;
        }
    return true;
}
bool allclose(const Vec3* a, const Vec3& b, double atol) {
    for (int i = 0; i < 3; ++i) {
        const double x = a ? (*a)[i] : 0.0, y = b[i];
        if (!(std::fabs(x - y) <= atol + 1e-5 * std::fabs(y))) return false;
    }
    return true;
}

std::pair<bool, std::string> e2h_check(const Rec& r, Ev& ev, const std::string& H) {
    const bool stack = r.stack;
    const AmbHypD* e = r.amb.have ? amb_entry(r.amb, H) : nullptr;
    const HypD* h = r.hyp(H);
    if (!h) throw std::runtime_error("e2h_check: no hypothesis " + H);
    bool have_x = r.e2h.have;
    if (have_x && r.e2h.H != H) {
        const HypD* ho = r.hyp(r.e2h.H);
        if (!(allclose(ho ? &ho->R : nullptr, h->R, 1e-6) && allclose(ho ? &ho->t : nullptr, h->t, 1e-5))) have_x = false;
    }
    if (!have_x) return {false, "e2h:missing"};
    if (!r.e2h.has_ref) return {true, "e2h:no-ref"};
    const E2hD& x = r.e2h;
    const M Rp = M::of(h->R);
    const V tp = v3(h->t);
    std::vector<V> cs{V{0.0, 0.0, 0.0}};
    if (stack && ev.alias) cs.push_back(H == "9t" ? V{-r.T9[0], -r.T9[1], -r.T9[2]} : V{r.T9[0], r.T9[1], r.T9[2]});
    double s2, cf;
    if (e && e->has_ref) { s2 = e->ref_s2; cf = e->ref_c_frame; }
    else { s2 = x.ref_s2; cf = x.ref_c_frame; }
    const double sc = s2 * (std::isfinite(cf) ? cf : 1.0);
    struct Q { const Mat3* R; const Vec3* t; double dcost; };
    std::vector<Q> alts;
    if (e)
        for (const AmbAltD& q : e->alts)
            if (q.distinct) alts.push_back({&q.R, &q.t, q.dcost});
    for (const SeedD& q : x.seeded) alts.push_back({&q.R, &q.t, q.dcost});
    std::vector<V> D;
    for (const Q& q : alts) {
        const double lr = q.dcost / sc;
        if (lr < -H_LR_DOM) return {false, "e2h:dominated"};
        if (lr <= H_LR_OPEN && ev.k) {
            const M Ra = M::of(*q.R);
            const V ta = v3(*q.t);
            std::vector<V> dd;
            for (const V& c : cs) dd.push_back(vsub(vadd(mv(Ra, c), ta), vadd(mv(Rp, c), tp)));
            int j = 0;                                    // np.argmax: the first max; the first NaN wins
            double best = norm(UTd(ev, dd[0]));
            for (size_t i = 1; i < dd.size() && !std::isnan(best); ++i) {
                const double nv = norm(UTd(ev, dd[i]));
                if (std::isnan(nv) || nv > best) {
                    best = nv;
                    j = static_cast<int>(i);
                }
            }
            if (norm(UTd(ev, dd[j])) > H_D_MIN) D.push_back(dd[j]);
        }
    }
    std::string tag = "e2h:ok";
    if (stack && ev.alias && ev.k) {          // lever
        const V up = mv(Rp, V{0.0, -1.0, 0.0});
        if (ev.has_axis) {
            const double s = H == "9b" ? 1.0 : -1.0;
            const double f = 2.699 * s;
            const V dm = vsub(ev.alias_axis, up);
            const V w{f * dm[0], f * dm[1], f * dm[2]};
            if (norm(UTd(ev, w)) > H_LEVER) return {false, "e2h:lever"};
        }
    }
    if (!D.empty()) {
        const PrintD* pr = r.pr(H);
        const int npx = pr ? pr->n_px : 0;
        const int nface = r.amb.have ? r.amb.n_face : 0;
        const bool evid = npx >= G_PX_MIN && nface >= G_FACE_MIN * std::max(r.n_cells, 1);
        if (!evid) return {false, "e2h:open"};
        M Qm;
        V sv;
        svd_DT(D, Qm, sv);
        ev.restrict(Qm.col_range(count_gt(sv, 1e-6), 3));
        ev.subspace = true;
        ev.finish();
        if (!ev.pub) return {false, "e2h:open-k0"};
        tag = "e2h:restricted";
    }
    return {true, tag};
}

}  // namespace

// ================================================================================================ Ev2
Ev::Ev(const HypD& h, double c, double kap, double alpha, bool rterm, const Camera* cam) {
    R = M::of(h.R);
    t = v3(h.t);
    cl = V{0.0, 0.0, 0.0};                    // the export shim: the hypothesis' own member at its origin
    ce = vadd(mv(R, cl), t);
    const M Hm = M::of(h.H);
    const double tr = trace(Hm);
    const double mx = (1.0 > tr) ? 1.0 : tr;  // max(np.trace(Hm), 1)
    const M I6 = M::eye(6);
    M Ad(6, 6);
    for (int q = 0; q < 36; ++q) Ad.a[q] = Hm.a[q] + (I6.a[q] * 1e-12) * mx;
    const M P = pinv(Ad);
    const double sc = c * kap * h.s2;
    S6 = M(6, 6);
    for (int q = 0; q < 36; ++q) S6.a[q] = sc * P.a[q];
    const M Jc = neg_skew_I(ce);
    const M Sc_ = mm(mm(Jc, S6), Jc.T());
    Sc0 = M(3, 3);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) Sc0(i, j) = 0.5 * (Sc_(i, j) + Sc_(j, i));
    const double nce = norm(ce);
    const double den = (1e-9 > nce) ? 1e-9 : nce;
    rhat = V{ce[0] / den, ce[1] / den, ce[2] / den};
    Sc = M(3, 3);
    if (rterm) {
        const double f = alpha * nce, f2 = f * f;
        const M O = outer(rhat, rhat);
        for (int q = 0; q < 9; ++q) Sc.a[q] = Sc0.a[q] + O.a[q] * f2;
    } else {
        for (int q = 0; q < 9; ++q) Sc.a[q] = Sc0.a[q] + 0.0;
    }
    if (cam) {                                // the amodal registration term (gsc_reg.hpp); Sc0 keeps the cells' part alone
        f_out = reg::outline_out_fraction([cam](const double X[3], double uv[2]) { cam->project(X, uv); }, h.R, h.t);
        sig_reg = reg::sigma(f_out, nce, cam->f);
        const Mat3 Sr = reg::cov(sig_reg, h.R);
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) Sc(i, j) += Sr(i, j);
    }
    n_in = h.n_in;
    B = M::eye(3);
    // pose margin (amendment 3)
    bool have_best = false;
    double best = 0;
    const M S6i = pinv(S6);
    const M RT = R.T();
    for (const HypD::Alt& a : h.alts) {
        const M Ra = M::of(a.R);
        const V ta = v3(a.t);
        const double dc = norm(vsub(vadd(mv(Ra, cl), ta), ce));
        const double da = py_degrees(norm(rotvec(mm(Ra, RT))));
        if (dc <= 0.10 && da <= 3.0) continue;
        const M RR = mm(Ra, RT);
        const V rv = rotvec(RR);
        const V tt = vsub(ta, mv(RR, t));
        const V dxi{rv[0], rv[1], rv[2], tt[0], tt[1], tt[2]};
        if (dot(vm(dxi, S6i), dxi) > CHI2_99_6 && (!have_best || a.support > best)) {
            best = a.support;
            have_best = true;
        }
    }
    if (have_best) margin = h.support / ((1e-9 > best) ? 1e-9 : best);
    if (n_in >= 40 && margin < 1.3) {
        std::vector<V> D;
        for (const HypD::Alt& a : h.alts)
            if (a.support * 1.3 >= h.support) {
                const V ca = vadd(mv(M::of(a.R), cl), v3(a.t));
                if (norm(vsub(ca, ce)) > 0.05) D.push_back(vsub(ca, ce));
            }
        if (!D.empty()) {
            M Q;
            V sv;
            svd_DT(D, Q, sv);
            restrict(Q.col_range(count_gt(sv, 0.05), 3));
        } else {
            eig(M::eye(3));
        }
        subspace = true;
    } else {
        eig(M::eye(3));
    }
    finish();
}

void Ev::eig(const M& Bm) {
    if (Bm.c == 0) {
        k = 0;
        U = M(3, 0);
        lam.clear();
        return;
    }
    V w;
    M Vv;
    eigh(mm(mm(Bm.T(), Sc), Bm), w, Vv);
    const M BU = mm(Bm, Vv);
    std::vector<int> keep;
    for (int q = 0; q < static_cast<int>(w.size()); ++q)
        if (std::sqrt(np_maximum(w[q], 0.0)) <= SIG_T) keep.push_back(q);
    U = BU.cols(keep);
    lam.clear();
    for (int q : keep) lam.push_back(np_maximum(w[q], 1e-12));
    k = static_cast<int>(keep.size());
}

void Ev::restrict(const M& Bnew, double tol) {
    const M A = B;
    if (A.c == 0 || Bnew.c == 0) {
        B = M(3, 0);
    } else {
        M Us, VT;
        V s;
        svd(mm(A.T(), Bnew), true, Us, s, VT);
        std::vector<int> sel;
        for (int q = 0; q < static_cast<int>(s.size()); ++q)
            if (s[q] >= tol) sel.push_back(q);
        B = mm(A, Us.cols(sel));
    }
    eig(B);
}

void Ev::finish() {
    reject = n_in < 40 || k == 0;
    full = !reject && k == 3;
    partial = !reject && k > 0 && k < 3;
    pub = full || partial;
}

void Ev::alias_map(const V& a) {
    const double leak = 2.7 * std::sin(py_radians(3.0));
    const double l2 = std::pow(leak, 2.0);
    const M I = M::eye(3);
    for (int q = 0; q < 9; ++q) Sc.a[q] = Sc.a[q] + I.a[q] * l2;
    M Us, VT;
    V s;
    svd(i_minus_outer(a), true, Us, s, VT);
    restrict(Us.col_range(0, 2));
    alias = subspace = true;
    alias_axis = a;
    has_axis = true;
    finish();
}

void Ev::exact_alias() {
    if (!has_axis) throw std::runtime_error("AttributeError: alias_axis");
    if (B.c == 0) return;
    M Us, VT;
    V s;
    svd(mm(i_minus_outer(alias_axis), B), false, Us, s, VT);
    std::vector<int> sel;
    for (int q = 0; q < static_cast<int>(s.size()); ++q)
        if (s[q] > 1e-6) sel.push_back(q);
    B = Us.cols(sel);
    eig(B);
    finish();
}

void Ev::rule_restrict(const std::string& cls, const std::vector<std::string>& side) {
    const V& rh = rhat;
    M Bn;
    if (cls == "corner-only") {
        M Us, VT;
        V s;
        svd(i_minus_outer(rh), true, Us, s, VT);
        Bn = Us.col_range(0, 2);
    } else {
        const V ax = (!side.empty() && (side[0] == "top" || side[0] == "bottom")) ? R.col(0) : R.col(1);
        const double p = dot(ax, rh);
        const V ap{ax[0] - p * rh[0], ax[1] - p * rh[1], ax[2] - p * rh[2]};
        const double na = norm(ap), da = (1e-9 > na) ? 1e-9 : na;
        const V u = cross(rh, V{ap[0] / da, ap[1] / da, ap[2] / da});
        const double nu = norm(u), du = (1e-9 > nu) ? 1e-9 : nu;
        Bn = M(3, 1);
        for (int i = 0; i < 3; ++i) Bn(i, 0) = u[i] / du;
    }
    restrict(Bn);
    rule = cls;
    subspace = true;
    finish();
}

// ================================================================================================ the view class
NetClass net_class(const Rec& r, double delta0, int ne) {
    NetClass o;
    if (r.edges.empty()) {
        o.cls = "no-edge";
        return o;
    }
    const double cm = r.has_cell_m ? r.cell_m : 0.0;
    const double d2 = 2.5 * cm;
    const double delta = (d2 > delta0) ? d2 : delta0;     // max(delta0, 2.5 cm)
    int bi = 7;
    for (int q = 0; q < 8; ++q)
        if (DBINS[q] >= delta - 1e-9) { bi = q; break; }
    auto seen = [&](const char* e) {
        auto it = r.edges.find(e);
        if (it == r.edges.end()) throw std::runtime_error(std::string("KeyError: edge ") + e);
        return it->second.at(bi) >= ne;
    };
    static const char* SN[4] = {"top", "bottom", "left", "right"};
    static const char* SO[4] = {"top-o", "bottom-o", "left-o", "right-o"};
    static const char* SI[4] = {"top-i", "bottom-i", "left-i", "right-i"};
    bool dh = false, dv = false, pairs = false;
    o.has_side = true;
    for (int q = 0; q < 4; ++q) {
        const bool so = seen(SO[q]), si = seen(SI[q]);
        if (so || si) {
            (q < 2 ? dh : dv) = true;
            o.side.push_back(SN[q]);
        }
        if (so && si) pairs = true;
    }
    const int nd = int(dh) + int(dv);
    if (nd == 2) o.cls = pairs ? "two-dir" : "corner-only";
    else if (nd == 1) o.cls = pairs ? "bar-both" : "one-edge";
    else o.cls = "no-edge";
    return o;
}

// ================================================================================================ decide_e2d
Decision decide_e2d(const Rec& r, const Cal& cal, bool pcheck, bool gcheck, bool hcheck, bool ncheck, bool pos_sub) {
    Decision d;
    std::unique_ptr<Ev> ev;
    std::string how;
    if (!r.stack) {
        ev = make_ev(r, "", cal);
        if (!ev) {
            d.how = "no-solve";
            return d;
        }
        how = "single";
    } else {
        if (!r.hyp("9t") || !r.hyp("9b")) {
            d.how = "no-solve";
            return d;
        }
        if (r.n_cells < E2D_NMIN) {
            d.how = "abstain:n<100";
            return d;
        }
        std::pair<std::string, std::string> nm = e2d_name(r);
        std::string H = nm.first;
        how = nm.second;
        if (H.empty() && ncheck) {
            H = nn_name(r);
            if (!H.empty()) how = "solver:neg";
        }
        if (!H.empty()) {
            ev = make_ev(r, H, cal);
        } else {
            const ScoreD& t = r.scores.at("9t");
            const ScoreD& b = r.scores.at("9b");
            const std::string hb = (b.sup_own + b.sup_other > t.sup_own + t.sup_other) ? "9b" : "9t";
            ev = make_ev(r, hb, cal);
            ev->alias_map(stack_axis_map(r));
        }
    }
    const NetClass nc = net_class(r, 0.15, 8);
    ev->cls_net = nc.cls;
    if (nc.cls == "no-edge") {
        ev->k = 0;
        ev->U = M(3, 0);
        ev->lam.clear();
        ev->B = M(3, 0);
        ev->finish();
        how += ":rule-no-edge";
    } else if (nc.cls == "corner-only") {
        ev->rule_restrict(nc.cls, nc.side);
        how += ":rule-corner-only";
    }
    if (ev->alias && ev->k) ev->exact_alias();
    if (pcheck && ev->pub) {
        const std::string Hs = r.stack ? ev->H : "0";
        std::pair<bool, std::string> pc = print_check(r, Hs);
        if (!pc.first && pc.second == "print:open" && pos_sub) pc = print_open_sub(r, *ev, Hs);
        if (!pc.first) {
            d.how = how + ":" + pc.second;
            return d;
        }
        how += ":" + pc.second;
        if (gcheck) {
            const std::pair<bool, std::string> gc = e2g_check(r, *ev, Hs, pc.second);
            if (!gc.first) {
                d.how = how + ":" + gc.second;
                return d;
            }
            how += ":" + gc.second;
            if (hcheck) {
                const std::pair<bool, std::string> hc = e2h_check(r, *ev, Hs);
                if (!hc.first) {
                    d.how = how + ":" + hc.second;
                    return d;
                }
                how += ":" + hc.second;
            }
        }
    }
    d.ev = std::move(ev);
    d.how = how;
    return d;
}

// ================================================================================================ bd_inst's row (gsc_frame._one)
static Layer layer_of(const Rec& r, const Decision& dd) {
    Layer L;
    L.how = dd.how;
    if (!dd.ev || !dd.ev->pub) return L;
    const Ev& ev = *dd.ev;
    const bool stack = r.stack;
    const std::string H = stack ? ev.H : "0";
    const HypD* h = r.hyp(H);
    if (!h) throw std::runtime_error("bd_one: no hypothesis " + H);
    const PrintD* p = r.pr(H);
    const V c_own = v3(h->t);
    M Sc_own(3, 3);
    if (stack) {
        const M Jc = neg_skew_I(c_own);
        const M X = mm(mm(Jc, ev.S6), Jc.T());
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) Sc_own(i, j) = 0.5 * (X(i, j) + X(j, i)) + (ev.Sc(i, j) - ev.Sc0(i, j));
    } else {
        for (int q = 0; q < 3; ++q)
            if (!(std::fabs(c_own[q] - ev.ce[q]) <= 1e-9 + 1e-5 * std::fabs(ev.ce[q]))) throw std::runtime_error("AssertionError: c_own != ce");
        Sc_own = ev.Sc;
    }
    L.pub = true;
    L.k = ev.k;
    L.rng_est = py_round(norm(c_own), 3);
    L.psub = ev.print_sub;
    L.H = H;
    L.s2 = h->s2;
    L.n_in = h->n_in;
    L.n_all = h->n_all;
    L.alias = ev.alias;
    L.cls = ev.cls_net;
    L.member = stack ? ev.H : "single";
    if (p) {
        L.has_p = true;
        L.popen = p->open;
        L.pscore = p->score;
        L.pmargin = p->margin;
    }
    for (double l : ev.lam) L.sig.push_back(np_round(std::sqrt(l), 4));
    for (int q = 0; q < 3; ++q) L.c_cam.push_back(np_round(c_own[q], 5));
    L.Sc = M(3, 3);
    for (int q = 0; q < 9; ++q) L.Sc.a[q] = np_round(Sc_own.a[q], 7);
    L.U_cam = M(ev.k, 3);
    for (int i = 0; i < ev.k; ++i)
        for (int j = 0; j < 3; ++j) L.U_cam(i, j) = np_round(ev.U(j, i), 6);
    L.lam = ev.lam;
    L.R_cam = M(3, 3);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) L.R_cam(i, j) = np_round(h->R(i, j), 6);
    for (int q = 0; q < 3; ++q) L.t_cam.push_back(np_round(h->t[q], 5));
    return L;
}

RowOut bd_one(const Rec& r, const Cal& cal) {
    RowOut o;
    if (!r.borrowed) {
        o.no_att = true;
        o.base.how = o.sub.how = "no-attitude";
        return o;
    }
    try {
        for (int lay = 0; lay < 2; ++lay) {
            const Decision dd = decide_e2d(r, cal, true, true, true, true, lay == 1);
            (lay == 0 ? o.base : o.sub) = layer_of(r, dd);
        }
    } catch (const std::exception& e) {
        o.error = true;
        o.err = e.what();
    }
    return o;
}

void set_e2g_bg_max(double bg_max) { G_BG_MAX = bg_max; }

}  // namespace dec
}  // namespace gsc
