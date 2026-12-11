// map_fusion.cpp -- see map_fusion.hpp. Each function is the one of the same name in
// flight_client/map_fusion.py; the comments that explain WHY live there and are not repeated.
#include "map_fusion.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

// LAPACK (the reference LAPACK numpy links; -l:liblapack.so.3): numpy.linalg.eigh / eigvalsh's routine
extern "C" void dsyevd_(const char* jobz, const char* uplo, const int* n, double* a, const int* lda, double* w,
                        double* work, const int* lwork, int* iwork, const int* liwork, int* info);

namespace eskf {
namespace mf {

namespace {
constexpr double INF = std::numeric_limits<double>::infinity();
const double NaN = std::nan("");
constexpr double PI = 3.141592653589793;
constexpr double DEG_TO_RAD = PI / 180.0;   // CPython degToRad
constexpr double RAD_TO_DEG = 180.0 / PI;   // CPython radToDeg

// Python's max(a, b) / min(a, b): the first unless the second is strictly past it
double pmax(double a, double b) { return b > a ? b : a; }
double pmax3(double a, double b, double c) { return pmax(pmax(a, b), c); }
double pmin(double a, double b) { return b < a ? b : a; }

double dot3(const V3& a, const V3& b) {      // v @ w (BLAS ddot, from 0)
    double t = 0.0;
    t = t + a(0) * b(0);
    t = t + a(1) * b(1);
    t = t + a(2) * b(2);
    return t;
}
V3 sub3(const V3& a, const V3& b) { return V3(a(0) - b(0), a(1) - b(1), a(2) - b(2)); }
V3 add3(const V3& a, const V3& b) { return V3(a(0) + b(0), a(1) + b(1), a(2) + b(2)); }
V3 scale3(const V3& a, double s) { return V3(a(0) * s, a(1) * s, a(2) * s); }     // a * s
V3 div3(const V3& a, double s) { return V3(a(0) / s, a(1) / s, a(2) / s); }       // a / s

// numpy's DOUBLE_LT: NaN sorts last
bool np_lt(double a, double b) { return a < b || (b != b && a == a); }

// np.argsort of a short (<= 16) array: numpy's insertion sort, stable
std::vector<int> argsort(const std::vector<double>& v) {
    std::vector<int> idx(v.size());
    for (size_t i = 0; i < v.size(); ++i) idx[i] = static_cast<int>(i);
    for (size_t i = 1; i < idx.size(); ++i) {
        const int vi = idx[i];
        const double vp = v[vi];
        size_t j = i;
        while (j > 0 && np_lt(vp, v[idx[j - 1]])) {
            idx[j] = idx[j - 1];
            --j;
        }
        idx[j] = vi;
    }
    return idx;
}

// np.sqrt(np.diag(P)[:2]) through math.hypot
double sig_h_of(const Core& e) {
    const auto P = e.Pm();
    return py_hypot(std::sqrt(P(0, 0)), std::sqrt(P(1, 1)));
}

// MapFusion._gate_m: the distance from p to an opening's centre, the squares as products in
// the Python's order
double gate_m(const V3& p, const V3& q) {
    const double dx = q(0) - p(0), dy = q(1) - p(1), dz = q(2) - p(2);
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

// np.trace(P[3:6, 3:6]): 0.0 + numpy's pairwise_sum of three (npcompat.hpp np_sum)
double trace_v(const Core& e) {
    const auto P = e.Pm();
    double res = 0.0;
    res += P(3, 3);
    res += P(4, 4);
    res += P(5, 5);
    double acc = 0.0;
    acc += res;
    return acc;
}

bool all_finite(const V3& v) { return std::isfinite(v(0)) && std::isfinite(v(1)) && std::isfinite(v(2)); }

bool starts_v2(const std::string& m) { return m.rfind("v2", 0) == 0; }
}  // namespace

// ------------------------------------------------------------------ helpers -------
double py_mod(double vx, double wx) {        // CPython float_rem
    double mod = std::fmod(vx, wx);
    if (mod != 0.0) {
        if ((wx < 0) != (mod < 0)) mod += wx;
    } else {
        mod = std::copysign(0.0, wx);
    }
    return mod;
}

double wrap(double a) { return py_mod(a + PI, 2.0 * PI) - PI; }

M3 rot_level(double roll, double pitch) {
    const double cr = lcos(roll), sr = lsin(roll), cp = lcos(pitch), sp = lsin(pitch);
    M3 rx, ry;
    rx << 1.0, 0.0, 0.0, 0.0, cr, -sr, 0.0, sr, cr;
    ry << cp, 0.0, sp, 0.0, 1.0, 0.0, -sp, 0.0, cp;
    return mm3(ry, rx);
}

M3 rot_z(double yaw) {
    const double c = lcos(yaw), s = lsin(yaw);
    M3 r;
    r << c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0;
    return r;
}

M3 map_cov_hv(const M3& R, double h, double v) {
    const double h2 = h * h, v2 = v * v;
    M3 out;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) out(i, j) = h2 * (R(0, i) * R(0, j) + R(1, i) * R(1, j)) + v2 * (R(2, i) * R(2, j));
    return out;
}

M3 map_sqrt_hv(const M3& R, double h, double v) {
    const double s[3] = {h, h, v};
    M3 out;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) out(i, j) = R(j, i) * s[j];
    return out;
}

void implied_pose(const V3& pos_body, const V3& normal_body, const Gate& g, int side, double roll, double pitch,
                  const double* yaw_filter, V3& p_out, double& yaw_out) {
    const V3 n = div3(normal_body, pmax(norm3(normal_body), 1e-9));
    const V3 n_lvl = mv3(rot_level(roll, pitch), n);
    const double ms = static_cast<double>(-side);
    const V3 ax(ms * g.axis(0), ms * g.axis(1), ms * g.axis(2));
    const double yaw = wrap(std::atan2(ax(1), ax(0)) - std::atan2(n_lvl(1), n_lvl(0)));
    const M3 R = mm3(rot_z(yaw_filter ? *yaw_filter : yaw), rot_level(roll, pitch));
    p_out = sub3(g.p, mv3(R, pos_body));
    yaw_out = yaw;
}

double pad_reproj_bar(const std::string& method, double max_reproj_px) {
    if (starts_v2(method)) return pmax(max_reproj_px, 2.0);          // PAD_MAX_REPROJ_PX_V2
    return max_reproj_px;
}

const Sighting* pad_candidate(const std::vector<Sighting>& ss, double max_range_m, double max_reproj_px) {
    const Sighting* best = nullptr;
    for (const Sighting& s : ss) {
        const double bar = pad_reproj_bar(s.method, max_reproj_px);
        if (s.range_trusted && s.has_normal && s.range_m() <= max_range_m &&
            (!std::isfinite(s.reproj_px) || s.reproj_px <= bar) && (best == nullptr || s.area_px > best->area_px))
            best = &s;
    }
    return best;
}

bool solves_mid_plane(const std::string& method, bool partial) {
    return partial || method == "v2+amodal+pnp+own" || method == "v2+amodal+pnp+head" || method.rfind("amodal+gsc", 0) == 0;
}

// numpy.linalg.eigh(A) (want Q) / eigvalsh(A): dsyevd with jobz V / N and UPLO 'L' on the column-major copy of A (numpy's
// linearize), the workspace by the same query numpy makes
bool np_eigh(const MatX& A, VecX& w, MatX* Q) {
    const int n = static_cast<int>(A.rows());
    if (A.cols() != n) throw std::invalid_argument("np_eigh: square");
    std::vector<double> a(static_cast<size_t>(n) * n);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) a[static_cast<size_t>(i + j * n)] = A(i, j);
    const char jobz = Q ? 'V' : 'N', uplo = 'L';
    std::vector<double> wv(static_cast<size_t>(n));
    int info = 0, lwork = -1, liwork = -1, iwq = 0;
    double wq = 0.0;
    const int lda = n > 1 ? n : 1;
    dsyevd_(&jobz, &uplo, &n, a.data(), &lda, wv.data(), &wq, &lwork, &iwq, &liwork, &info);
    if (info != 0) return false;
    lwork = static_cast<int>(wq);
    liwork = iwq;
    if (lwork < 1) lwork = 1;
    if (liwork < 1) liwork = 1;
    std::vector<double> work(static_cast<size_t>(lwork));
    std::vector<int> iwork(static_cast<size_t>(liwork));
    dsyevd_(&jobz, &uplo, &n, a.data(), &lda, wv.data(), work.data(), &lwork, iwork.data(), &liwork, &info);
    if (info != 0) return false;
    w.resize(n);
    for (int i = 0; i < n; ++i) w(i) = wv[static_cast<size_t>(i)];
    if (Q) {
        Q->resize(n, n);
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) (*Q)(i, j) = a[static_cast<size_t>(i + j * n)];
    }
    return true;
}

bool row_cov_sigmas(const double* Cin, const V3& u_in, double& along, double& across) {
    bool fin = true;
    for (int i = 0; i < 9; ++i) fin = fin && std::isfinite(Cin[i]);
    const double n = norm3(u_in);
    if (!(fin && std::isfinite(n) && n > 1e-9)) return false;
    const V3 u = div3(u_in, n);
    M3 C;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) C(i, j) = 0.5 * (Cin[3 * i + j] + Cin[3 * j + i]);
    V3 uC;                                                // u @ C
    for (int j = 0; j < 3; ++j) {
        double s = 0.0;
        for (int i = 0; i < 3; ++i) s = s + u(i) * C(i, j);
        uC(j) = s;
    }
    const double a = dot3(uC, u);
    MatX P(3, 3);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) P(i, j) = (i == j ? 1.0 : 0.0) - u(i) * u(j);
    MatX Cm(3, 3);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) Cm(i, j) = C(i, j);
    const MatX PCP = mm(mm(P, Cm), P);
    VecX w;
    if (!np_eigh(PCP, w, nullptr)) throw std::runtime_error("row_cov_sigmas: eigvalsh did not converge");
    along = std::sqrt(pmax(a, 0.0));
    across = std::sqrt(pmax(w(2), 0.0));
    return true;
}

void to_mid_plane(Sighting& s, const V3& cam_offset) {
    if (s.mid) return;
    const V3 pc = sub3(s.pos_body, cam_offset);
    bool have = false;
    V3 n = V3::Zero();
    if (s.has_normal && all_finite(s.normal_body) && norm3(s.normal_body) > 1e-9) {
        n = div3(s.normal_body, norm3(s.normal_body));
        if (dot3(n, pc) < 0.0) n = V3(-n(0), -n(1), -n(2));
        have = true;
    } else {
        const double r = norm3(pc);
        if (std::isfinite(r) && r > 1e-9) {
            n = div3(pc, r);
            have = true;
        }
    }
    if (have) {
        s.pos_body = add3(s.pos_body, scale3(n, GATE_DEPTH_HALF_M));
        s.pos_written = true;
    }
    s.mid = true;
}

double chi2(double conf, long dof) {
    static const double c95[] = {3.841, 5.991, 7.815, 9.488, 11.070, 12.592, 14.067, 15.507, 16.919,
                                 18.307, 19.675, 21.026, 22.362, 23.685, 24.996, 26.296};
    static const double c99[] = {6.635, 9.210, 11.345, 13.277, 15.086, 16.812, 18.475, 20.090, 21.666,
                                 23.209, 24.725, 26.217, 27.688, 29.141, 30.578, 32.000};
    static const double c999[] = {10.828, 13.816, 16.266, 18.467, 20.515, 22.458, 24.322, 26.124, 27.877,
                                  29.588, 31.264, 32.909, 34.528, 36.123, 37.697, 39.252};
    const long d = std::min(dof, 16L);
    if (d < 1) throw std::out_of_range("chi2: dof");
    if (conf == 0.95) return c95[d - 1];
    if (conf == 0.99) return c99[d - 1];
    if (conf == 0.999) return c999[d - 1];
    throw std::out_of_range("chi2: confidence not in the table");
}

// ------------------------------------------------------------------ Noise ---------
double NoiseCfg::normal_sigma() const { return lsin(normal_sigma_deg * DEG_TO_RAD); }

void NoiseCfg::normal_sigma_of(const Sighting& s, bool& valid, double& unit, double& ang) const {
    if (pose_cov && s.has_normal_sigma) {
        ang = pmax(lpow(cov_scale, 0.5) * s.normal_sigma, cov_normal_floor_deg * DEG_TO_RAD);
        unit = lsin(ang);
        valid = true;
        return;
    }
    valid = has_normal_sigma();
    unit = valid ? normal_sigma() : 0.0;
    ang = normal_sigma_deg * DEG_TO_RAD;
}

M3 NoiseCfg::V(const Sighting& s, double r, const V3& u, const M3* map_cov_body) const {
    const M3* mcb = (map_cov_body != nullptr && has_map_hv) ? map_cov_body : nullptr;
    if (mcb && pose_cov && s.has_cov) {
        // Noise.V with map_hv: cov_scale x the covariance + floor^2 I + the body-frame map term
        const double d = lpow(cov_floor_m, 2.0);
        M3 out;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                out(i, j) = (cov_scale * s.cov[3 * i + j] + (i == j ? 1.0 : 0.0) * d) + (*mcb)(i, j);
        return out;
    }
    if (pose_cov && s.has_cov) {
        // the measured model (Noise.V): cov_scale x the fix's covariance + (floor^2 + map^2) I
        const double d = lpow(cov_floor_m, 2.0) + lpow(cov_map_sigma, 2.0);
        M3 out;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) out(i, j) = cov_scale * s.cov[3 * i + j] + (i == j ? 1.0 : 0.0) * d;
        return out;
    }
    double rf = r_floor, tf = t_floor;
    if (!floors_by_method.empty()) {                     // Noise.floors_by_method
        auto it = floors_by_method.find(s.method);
        if (it != floors_by_method.end()) {
            rf = it->second.first;
            tf = it->second.second;
        }
    }
    for (const auto& pf : floors_by_prefix)              // Noise.floors_by_prefix: the longest matching prefix
        if (s.method.rfind(pf.first, 0) == 0) {
            rf = pf.second.first;
            tf = pf.second.second;
            break;
        }
    double s_t = pmax(k_t * r, tf);
    bool has_rc = false;
    double rc_along = 0.0, rc_across = 0.0;
    if (row_cov && s.range_trusted && s.has_cov) {       // Noise.row_cov: the row's own covariance as a lower bound
        has_rc = row_cov_sigmas(s.cov, u, rc_along, rc_across);
        if (has_rc) s_t = pmax(s_t, rc_across);
    }
    double s_r;
    if (s.range_trusted) {
        if (s.has_range_sigma) {
            s_r = pmax(s.range_sigma_m, rf);
        } else if (fit_sigma) {
            const double px = std::sqrt(pmax(s.area_px, 1.0));
            const double e = std::isfinite(s.reproj_px) ? s.reproj_px : 2.0;
            s_r = pmax3(k_r * r, px_safety * r * pmax(e, 0.5) / px, rf);
        } else {
            s_r = pmax(k_r * r, rf);
        }
        if (has_rc) s_r = pmax(s_r, rc_along);
    } else {
        s_r = bearing_sigma_r;
        if (bearing_t_floor >= 0.0) s_t = pmax(k_t * r, bearing_t_floor);   // Noise.bearing_t_floor
        s_t = bearing_t_scale * s_t;
    }
    if (mcb) {
        const double c = lpow(s_t, 2.0);
        const double d = lpow(s_r, 2.0) - lpow(s_t, 2.0);
        M3 out;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) out(i, j) = ((i == j ? 1.0 : 0.0) * c + (u(i) * u(j)) * d) + (*mcb)(i, j);
        return out;
    }
    const double c = lpow(s_t, 2.0) + lpow(map_sigma, 2.0);
    const double d = lpow(s_r, 2.0) - lpow(s_t, 2.0);
    M3 out;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) out(i, j) = (i == j ? 1.0 : 0.0) * c + (u(i) * u(j)) * d;
    return out;
}

// ------------------------------------------------------------------ Reloc ---------
std::optional<Snap> Reloc::update(const std::vector<const Sighting*>& ranged, const Core& e, double t,
                                  const std::vector<Gate>& gates, double roll, double pitch) {
    const V3 p_f = e.get3(e.p);
    const double yaw_f = quat_to_euler(e.getq())(2);
    const double sig_h = sig_h_of(e);
    const double sig_v = std::sqrt(trace_v(e) / 3.0);
    {
        std::vector<Hyp> keep;
        for (Hyp& h : hyps)
            if (t - h.t <= cfg.window_s && h.strikes < 2) keep.push_back(std::move(h));
        hyps = std::move(keep);
    }
    struct Cand {
        std::string label;
        int side;
        V3 p_h;
        double yaw_h;
    };
    for (const Sighting* s : ranged) {
        std::vector<Cand> cands;
        for (const Gate& g : gates) {
            for (int side : {1, -1}) {
                V3 p_h;
                double yaw_h;
                implied_pose(s->pos_body, s->normal_body, g, side, roll, pitch,
                             cfg.yaw_from_filter ? &yaw_f : nullptr, p_h, yaw_h);
                if (std::fabs(wrap(yaw_h - yaw_f)) > cfg.heading) continue;
                if (cfg.prior_k > 0 && norm3(sub3(p_h, p_f)) > cfg.prior_k * sig_h) continue;
                cands.push_back({g.label, side, p_h, yaw_h});
            }
        }
        std::set<size_t> supported;
        for (const Cand& c : cands) {
            long best = -1;
            double d_best = INF;
            for (size_t i = 0; i < hyps.size(); ++i) {
                const Hyp& h = hyps[i];
                const double age = t - h.t;
                if (age > 0 && sig_v * age > cfg.tol_m) continue;
                const double d = norm3(sub3(c.p_h, add3(h.p, sub3(p_f, h.p_f))));
                if (d <= cfg.tol_m + cfg.drift_mps * age && d < d_best) {
                    best = static_cast<long>(i);
                    d_best = d;
                }
            }
            if (best < 0) {
                Hyp h;
                h.gate = c.label;
                h.side = c.side;
                h.yaw = c.yaw_h;
                h.p = c.p_h;
                h.p_f = p_f;
                h.t = t;
                h.n = 1;
                h.gates = {c.label};
                h.strikes = 0;
                hyps.push_back(std::move(h));
                supported.insert(hyps.size() - 1);
            } else {
                Hyp& h = hyps[best];
                h.p = c.p_h;
                h.p_f = p_f;
                h.t = t;
                h.yaw = c.yaw_h;
                h.n = h.n + 1;
                if (std::find(h.gates.begin(), h.gates.end(), c.label) == h.gates.end()) h.gates.push_back(c.label);
                supported.insert(static_cast<size_t>(best));
            }
        }
        for (size_t i = 0; i < hyps.size(); ++i)
            if (!supported.count(i)) hyps[i].strikes += 1;
    }
    std::vector<const Hyp*> alive, multi;
    for (const Hyp& h : hyps)
        if (h.strikes < 2) alive.push_back(&h);
    for (const Hyp* h : alive)
        if (h->gates.size() >= 2) multi.push_back(h);
    const Hyp* h = nullptr;
    if (multi.size() == 1)
        h = multi[0];
    else if (multi.empty() && alive.size() == 1 && cfg.n_snap > 0 && alive[0]->n >= cfg.n_snap)
        h = alive[0];
    if (h == nullptr) return std::nullopt;
    Snap sn;
    sn.p = h->p;
    sn.gates = h->gates;
    std::sort(sn.gates.begin(), sn.gates.end());              // sorted(key=str)
    sn.yaw = h->yaw;
    sn.n = h->n;
    return sn;
}

// ------------------------------------------------------------------ MapFusion -----
Record::Record()
    : nis(NaN), nis2(NaN), nis_normal(NaN), nis_joint(NaN), nis_f(NaN), inflate(NaN), deweight(NaN), dp(NaN),
      dth_deg(NaN), r_n(NaN), r_e(NaN), r_d(NaN), v_nn(NaN), v_ne(NaN), v_nd(NaN), v_ee(NaN), v_ed(NaN), v_dd(NaN) {}

MapFusion::MapFusion(std::vector<Gate> gates_, NoiseCfg noise_, RelocCfg reloc_, Settings st_, V3 cam_offset_)
    : gates(std::move(gates_)), noise(noise_), st(st_), cam_offset(cam_offset_) {
    for (const Gate& g : gates) labels.push_back(g.label);
    reloc.cfg = reloc_;
    assoc_n = st.assoc_normal_deg * DEG_TO_RAD;
    tilt_max = lsin(st.normal_tilt_max_deg * DEG_TO_RAD);
    // map_states: map_fusion.py stacks_of / _track / _map_key -- a stack's openings share the key of its first
    const size_t ng = gates.size();
    for (size_t i = 0; i < ng; ++i)
        for (size_t j = i + 1; j < ng; ++j) {
            const double dx = gates[i].p(0) - gates[j].p(0), dy = gates[i].p(1) - gates[j].p(1), dz = gates[i].p(2) - gates[j].p(2);
            if (py_hypot(dx, dy) <= 0.1 && std::fabs(dz) > 1.0) stacks.emplace_back(static_cast<long>(i), static_cast<long>(j));
        }
    map_key.assign(ng, 0);
    for (size_t g = 0; g < ng; ++g) map_key[g] = -1 - static_cast<int64_t>(track_id({static_cast<long>(g)}));
    // map_fusion.py MapFusion.__init__'s refusals, in its order
    if (st.has_map_sigma_hv && !st.partial) throw std::invalid_argument("map_sigma_hv needs partial=True");
    if (st.alias_consider && !st.partial) throw std::invalid_argument("alias_consider needs partial=True");
    if (st.stack_kind_assoc && !st.partial) throw std::invalid_argument("stack_kind_assoc needs partial=True");
    if (st.partial_tau_s < 0.0 || (st.partial_tau_s > 0.0 && !st.partial))
        throw std::invalid_argument("partial_tau_s: >= 0, and > 0 needs partial=True");
    if (st.partial_corr_tau_s < 0.0 || (st.partial_corr_tau_s > 0.0 && !st.partial))
        throw std::invalid_argument("partial_corr_tau_s: >= 0, and > 0 needs partial=True");
    if (st.partial_corr_tau_s > 0.0) {
        if (!(0.0 <= st.partial_corr_eta && st.partial_corr_eta < 1.0)) throw std::invalid_argument("partial_corr_eta: in [0, 1)");
        if (st.partial_tau_s > 0.0) throw std::invalid_argument("partial_corr_tau_s: not with partial_tau_s or stack_mh");
    }
    if (st.partial_corr_map < 0 || st.partial_corr_map > 2) throw std::invalid_argument("partial_corr_map: iso, white or bias");
    if (st.partial_corr_map != 0 && !(st.partial_corr_tau_s > 0.0))
        throw std::invalid_argument("partial_corr_map needs the bias states (partial_corr_tau_s > 0)");
    if (!(st.view_rho_peak >= 0.0 && st.view_rho_peak <= 1.0)) throw std::invalid_argument("view_rho_peak: in [0, 1]");
    if (!(st.view_rho_floor >= 0.0 && st.view_rho_floor <= st.view_rho_peak))
        throw std::invalid_argument("view_rho_floor: in [0, view_rho_peak]");
    if (!(st.view_rho_deg > 0.0 && st.view_rho_lnr > 0.0)) throw std::invalid_argument("view_rho_deg / view_rho_lnr: > 0");
    if (!(st.view_rho_cross >= 0.0 && st.view_rho_cross <= 1.0)) throw std::invalid_argument("view_rho_cross: in [0, 1]");
    if (!(st.view_rho_pp >= 0.0 && st.view_rho_pp <= 1.0)) throw std::invalid_argument("view_rho_pp: in [0, 1]");
    if (!(st.view_rho_partial < 0.0 || st.view_rho_partial <= 1.0))
        throw std::invalid_argument("view_rho_partial: in [0, 1], or < 0 for the view model");
    if (st.map_states) {
        if (!noise.has_map_hv)
            throw std::invalid_argument("map_states needs the noise's measured map term (Noise(map_hv=...), --gate-map-main-sigma-hv)");
        if (st.partial && !(st.partial_corr_tau_s > 0.0))
            throw std::invalid_argument("map_states with partial needs the bias states (partial_corr_tau_s > 0)");
        if (st.partial_corr_consider)
            throw std::invalid_argument("map_states: not with partial_corr_consider (the map states would never be corrected)");
        cb_slots = std::max<long>(4, static_cast<long>(ng) - static_cast<long>(stacks.size()));
        if (st.partial) st.partial_corr_map = 2;
    }
    reset();
}

// map_fusion.py MapFusion._cb_enable (tau: the partial rows', else MAP_STATE_TAU) through the filter's enable_colored_bias
void MapFusion::cb_enable(Core& e) const {
    const double tau = st.partial_corr_tau_s > 0.0 ? st.partial_corr_tau_s : 1.0;   // map_fusion.MAP_STATE_TAU
    const bool consider = st.partial_corr_consider;
    if (e.cb.on) {
        if (e.cb.tau != tau || e.cb.max_slots != cb_slots || e.cb.drop_tau != 5.0 || e.cb.consider != consider)
            throw std::invalid_argument("enable_colored_bias: already on with other settings");
        return;
    }
    e.cb.on = true;
    e.cb.tau = tau;
    e.cb.max_slots = cb_slots;
    e.cb.drop_tau = 5.0;
    e.cb.consider = consider;
    e.cb.clear();
}

// map_fusion.py MapFusion._map_rec
void MapFusion::map_rec(Record& rec, const Core& e, long g) const {
    const int i = e.cb_slot(map_key[static_cast<size_t>(g)]);
    if (i < 0) return;
    rec.has_mo = true;
    rec.mo_n = noise.map_h * e.cb.u(3 * i);
    rec.mo_e = noise.map_h * e.cb.u(3 * i + 1);
    rec.mo_d = noise.map_v * e.cb.u(3 * i + 2);
}

void MapFusion::reset() {
    hist.clear();
    views.clear();
    n_offered = n_accepted = n_bearing = n_reloc = n_frames = 0;
    has_last_accepted = false;
    relocs.clear();
    reloc.reset();
    has_fused = false;
    t_fused_us = 0;
    n_late = 0;
    part_last.clear();
    oosm_log.clear();
    n_oosm = n_redo = 0;
    exit_run = ExitRun();
    n_lost_exit = 0;
    lost_exits.clear();
}

MapFusion::FusState MapFusion::state() const {
    FusState s;
    s.hist = hist;
    s.views = views;
    s.n_offered = n_offered;
    s.n_accepted = n_accepted;
    s.n_bearing = n_bearing;
    s.n_reloc = n_reloc;
    s.has_last_accepted = has_last_accepted;
    s.t_last_accepted = t_last_accepted;
    s.relocs = relocs;
    s.hyps = reloc.hyps;
    s.has_fused = has_fused;
    s.t_fused_us = t_fused_us;
    s.n_late = n_late;
    s.n_partial = n_partial;
    s.n_partial_accepted = n_partial_accepted;
    s.part_last = part_last;
    s.exit_run = exit_run;
    s.n_lost_exit = n_lost_exit;
    s.lost_exits = lost_exits;
    return s;
}

void MapFusion::restore(const FusState& s) {
    hist = s.hist;
    views = s.views;
    n_offered = s.n_offered;
    n_accepted = s.n_accepted;
    n_bearing = s.n_bearing;
    n_reloc = s.n_reloc;
    has_last_accepted = s.has_last_accepted;
    t_last_accepted = s.t_last_accepted;
    relocs = s.relocs;
    reloc.hyps = s.hyps;
    has_fused = s.has_fused;
    t_fused_us = s.t_fused_us;
    n_late = s.n_late;
    n_partial = s.n_partial;
    n_partial_accepted = s.n_partial_accepted;
    part_last = s.part_last;
    exit_run = s.exit_run;
    n_lost_exit = s.n_lost_exit;
    lost_exits = s.lost_exits;
}

static int64_t oosm_us_of(double s) { return static_cast<int64_t>(std::nearbyint(s * 1e6)); }

// map_fusion.py _oosm_ok: inside the window, every group offered after it still logged, the filter still holding its epoch
bool MapFusion::oosm_ok(const Core& e, int64_t cap_us) const {
    const int64_t w = oosm_us_of(st.oosm_s);
    const int64_t t_f = has_fused ? t_fused_us : cap_us;
    if (w <= 0 || t_f - cap_us > w || e.is_stale(TUs::of_int(cap_us))) return false;
    const OosmEntry* last = nullptr;
    for (const OosmEntry& x : oosm_log)
        if (x.cap_us > cap_us) last = &x;
    return last != nullptr && last->cap_us >= t_f;
}

// map_fusion.py _oosm: the late group fused where it was captured, then every later group offered again, oldest first
FrameResult MapFusion::oosm(std::vector<Sighting>& ss, Core& e, int64_t cap_us, const double* level_rp) {
    std::vector<OosmEntry> later, keep;
    for (OosmEntry& x : oosm_log) (x.cap_us > cap_us ? later : keep).push_back(std::move(x));
    oosm_log = std::move(keep);                              // a group of the same epoch stays before it
    const long n_oosm1 = n_oosm + 1, n_redo1 = n_redo + static_cast<long>(later.size());
    restore(later.front().st);
    FrameResult res = offer_group(ss, e, cap_us, level_rp);
    std::vector<std::pair<std::vector<Sighting>, std::vector<Record>>> redo = std::move(res.redo);
    for (OosmEntry& x : later) {
        std::vector<Sighting> sub = x.ss;                    // offer_group writes its normalised copy back
        FrameResult r = offer_group(sub, e, x.cap_us, x.has_lrp ? x.lrp : nullptr);
        for (auto& q : r.redo) redo.push_back(std::move(q));
        redo.emplace_back(std::move(sub), std::move(r.records));   // as offered (normalised), as map_fusion.py logs it
        res.lost = res.lost || r.lost;
        if (r.reloc) res.reloc = r.reloc;
    }
    n_oosm = n_oosm1;
    n_redo = n_redo1;
    res.redo = std::move(redo);
    return res;
}

void MapFusion::map_points(std::vector<Sighting>& ss) const {
    if (!st.point_mid) return;
    for (Sighting& s : ss) to_mid_plane(s, cam_offset);
}

double MapFusion::lost_s(double t_now) const { return has_last_accepted ? t_now - t_last_accepted : INF; }

std::optional<InitResult> MapFusion::init_from_gate(const std::vector<Sighting>& ss_in, Core& e, const std::string& label,
                                                    double roll, double pitch, double max_range_m,
                                                    double max_reproj_px) {
    std::vector<Sighting> ss(ss_in);
    map_points(ss);                    // the PnP's point is the map's (point_mid: the mid-plane, as offer)
    const Sighting* best = pad_candidate(ss, max_range_m, max_reproj_px);
    if (best == nullptr) return std::nullopt;
    auto it = std::find(labels.begin(), labels.end(), label);
    if (it == labels.end()) throw ValueError("'" + label + "' is not in list");
    const Gate& g = gates[static_cast<size_t>(it - labels.begin())];
    V3 nb = best->normal_body;
    if (dot3(nb, best->pos_body) > 0) nb = V3(-nb(0), -nb(1), -nb(2));
    V3 p;
    double yaw;
    implied_pose(best->pos_body, nb, g, 1, roll, pitch, nullptr, p, yaw);
    const V4 q = euler_to_quat(roll, pitch, yaw);
    const V3 v0 = V3::Zero();
    e.reanchor(&p, &v0, &q, &st.sigma_p0, &st.sigma_v0, &st.sigma_y0);
    InitResult r;
    r.t = best->t_cap;
    r.frame = best->frame;
    r.gate = g.label;
    r.p0 = e.get3(e.p);
    r.yaw0_deg = yaw * RAD_TO_DEG;
    r.range_m = best->range_m();
    return r;
}

void MapFusion::start_lost(Core& e) {
    const double sp = 50.0, sy = PI;
    e.reanchor(nullptr, nullptr, nullptr, &sp, nullptr, &sy);
    reloc.cfg.heading = PI;
}

void MapFusion::reset_pose(Core& e, const V3& p_new) {
    const V3 v0 = V3::Zero();
    e.reanchor(&p_new, &v0, nullptr, &st.sigma_p0, &st.sigma_v0, nullptr);
}

void MapFusion::ray(const Sighting& s, double& r, V3& u) const {
    const V3 pc = sub3(s.pos_body, cam_offset);
    r = pmax(norm3(pc), 1e-9);
    u = div3(pc, r);
}

// map_fusion.py MapFusion._lost_exit, step for step (the docstring there says why)
bool MapFusion::lost_exit(const std::vector<Sighting>& ss, const std::vector<std::pair<size_t, size_t>>& usable,
                          const Core& e, double cap_s, std::vector<std::pair<size_t, size_t>>& keep, std::string& label, double& scale_n) {
    const M3 R = quat_to_rot(e.getq());
    const auto P = e.Pm();
    const size_t n_g = gates.size();
    double pyy = 0.0;                                 // the world-yaw variance, r2 P_thth r2^T
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) pyy = pyy + R(2, i) * P(ITH + i, ITH + j) * R(2, j);
    const double s_n2 = assoc_n * assoc_n + pyy;
    const double gate_nis = chi2(st.assoc_conf, 4);
    struct Row {
        size_t si;
        std::vector<double> score, nn;
        MatX V;
    };
    std::vector<Row> rows;
    for (const auto& u_ : usable) {
        const Sighting& s = ss[u_.first];
        if (!s.range_trusted || !s.has_normal) continue;
        double r_cam;
        V3 u;
        ray(s, r_cam, u);
        const V3 n_w = mv3(R, s.normal_body);
        const M3 V = noise.V(s, r_cam, u, mcb_ptr());
        Row row;
        row.si = u_.first;
        row.score.assign(n_g, INF);
        row.nn.assign(n_g, 0.0);
        row.V = MatX(3, 3);
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) row.V(a, b) = V(a, b);
        for (size_t g = 0; g < n_g; ++g) {
            MatX H;
            V3 h0;
            e.landmark_H(gates[g].p, H, h0);
            const MatX HP = mm(H, e.Pm());
            const MatX HPHt = mm_bt(HP, H);
            MatX S(3, 3);
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) S(i, j) = HPHt(i, j) + V(i, j);
            const V3 rr = sub3(s.pos_body, h0);
            MatX B(3, 1);
            B << rr(0), rr(1), rr(2);
            if (!lapack_solve(S, B)) continue;            // LinAlgError
            const double nis = dot3(rr, V3(B(0, 0), B(1, 0), B(2, 0)));
            const double ang = std::acos(pmin(1.0, std::fabs(dot3(n_w, gates[g].axis))));
            row.nn[g] = ang * ang / s_n2;
            row.score[g] = nis + row.nn[g];
        }
        bool fits = false;
        for (size_t g = 0; g < n_g; ++g) fits = fits || row.score[g] <= gate_nis;
        if (!fits) continue;                              // fits no opening: neither evidence nor veto
        rows.push_back(std::move(row));
    }
    if (rows.empty()) return false;
    std::stable_sort(rows.begin(), rows.end(),
                     [&](const Row& a, const Row& b) { return -ss[a.si].area_px < -ss[b.si].area_px; });
    if (static_cast<long>(rows.size()) > st.max_joint) rows.resize(static_cast<size_t>(st.max_joint));
    struct Asg {
        double nis;
        std::vector<int> g;
    };
    // every assignment of the rows to distinct openings each row scores within `bound` of, in itertools.product order
    auto assignments = [&](double bound) {
        std::vector<Asg> out;
        std::vector<std::vector<int>> opts;
        for (const Row& r : rows) {
            std::vector<int> o;
            for (size_t g = 0; g < n_g; ++g)
                if (r.score[g] <= bound) o.push_back(static_cast<int>(g));
            if (o.empty()) return out;
            opts.push_back(std::move(o));
        }
        std::vector<size_t> pos(rows.size(), 0);
        while (true) {
            std::vector<int> asg(rows.size());
            for (size_t i = 0; i < rows.size(); ++i) asg[i] = opts[i][pos[i]];
            std::vector<int> uq = asg;
            std::sort(uq.begin(), uq.end());
            if (std::adjacent_find(uq.begin(), uq.end()) == uq.end()) {
                std::vector<V3> pbs, pLs;
                std::vector<MatX> Vs;
                double extra = 0.0;
                for (size_t i = 0; i < rows.size(); ++i) {
                    pbs.push_back(ss[rows[i].si].pos_body);
                    pLs.push_back(gates[static_cast<size_t>(asg[i])].p);
                    Vs.push_back(rows[i].V);
                    extra += rows[i].nn[static_cast<size_t>(asg[i])];
                }
                const double nis_j = e.joint_landmark_nis(pbs, pLs, Vs).first;
                out.push_back({nis_j + extra, asg});
            }
            size_t i = rows.size();
            while (true) {                                // the odometer: the last row fastest
                if (i == 0) return out;
                --i;
                if (++pos[i] < opts[i].size()) break;
                pos[i] = 0;
            }
        }
    };
    auto best_of = [](const std::vector<Asg>& cs, const std::vector<int>* skip) -> const Asg* {
        const Asg* b = nullptr;
        for (const Asg& c : cs)
            if ((skip == nullptr || c.g != *skip) && (b == nullptr || c.nis < b->nis)) b = &c;
        return b;
    };
    // an abstaining frame (no joint fit, or a rival) neither extends the run nor ends it
    const std::vector<Asg> a1 = assignments(gate_nis);
    const Asg* first = best_of(a1, nullptr);
    if (first == nullptr || !(first->nis <= chi2(st.assoc_conf, 4 * static_cast<long>(rows.size())))) return false;
    const std::vector<Asg> a2 = assignments(first->nis + st.lost_exit_margin);
    const Asg* rival = best_of(a2, &first->g);
    if (rival != nullptr && rival->nis - first->nis < st.lost_exit_margin) return false;
    // the run's anchor: the opening it started on while this frame still sees it, else the largest row's
    size_t k = 0;
    if (exit_run.on)
        for (size_t i = 0; i < first->g.size(); ++i)
            if (first->g[i] == exit_run.gate) {
                k = i;
                break;
            }
    const int b = first->g[k];
    const Sighting& s = ss[rows[k].si];
    const V3 d = sub3(sub3(gates[static_cast<size_t>(b)].p, mv3(R, s.pos_body)), e.get3(e.p));
    long n = 1;
    if (exit_run.on && exit_run.gate == b) {
        const double age = cap_s - exit_run.t;
        if (age <= reloc.cfg.window_s && norm3(sub3(d, exit_run.d)) <= reloc.cfg.tol_m + reloc.cfg.drift_mps * age)
            n = exit_run.n + 1;
    }
    if (n < st.lost_exit_frames) {
        exit_run.on = true;
        exit_run.gate = b;
        exit_run.n = n;
        exit_run.t = cap_s;
        exit_run.d = d;
        return false;
    }
    exit_run = ExitRun();
    keep.clear();
    for (const auto& u_ : usable)
        for (const Row& r : rows)
            if (r.si == u_.first) {
                keep.push_back(u_);
                break;
            }
    label = gates[static_cast<size_t>(b)].label;
    scale_n = std::sqrt(s_n2);
    return true;
}

// How far a fix's error is shared with an earlier one of the same gate, by the change of view: rho = floor + (peak - floor)
// exp(-0.5 ((dtheta / deg)^2 + (dln r / lnr)^2)). The defaults (0.7, 3.5 deg, 0.5) are V3's ranged fixes of 0062-0071 against the truth (17,667,
// 2026-11-05): 0.65-0.81 from the same view at any time apart (another lap included), falling over 3.5 deg of the direction from
// the gate and 0.5 of ln(range), floor 0. The settings carry the values the run uses (Settings view_rho_*; 2026-12-06 measured for
// the main net and GSC: diagnostics/2026-12-06_fusion_ab).
static double view_rho(const V3& a, const V3& b, const Settings& st) {
    const double ra = pmax(norm3(a), 1e-9), rb = pmax(norm3(b), 1e-9);      // the estimate exactly on a gate's centre: not 0 / 0
    const double th = std::acos(std::clamp(dot3(a, b) / (ra * rb), -1.0, 1.0)) / (st.view_rho_deg * DEG_TO_RAD);
    const double lr = std::log(ra / rb) / st.view_rho_lnr;
    return st.view_rho_floor + (st.view_rho_peak - st.view_rho_floor) * std::exp(-0.5 * (th * th + lr * lr));
}

// The factor on a fix's covariance for the fixes of gate g accepted within tau_c before it. Count rule (view_corr off): 1 + their
// number. view_corr: 1 + sum over them of w rho(view_i, view), w = the share of THIS row's measured directions the earlier one
// measured, |Uw^T Uw_i|_F^2 / k (a full fix after anything: 1 if the earlier was full, k_i/3 if it was a rank-k_i partial row; a
// partial row after a full fix: 1), times view_rho_cross when one is a partial row and the other is not (different detectors),
// times view_rho_pp when both are partial rows. A pair that involves a partial row takes rho = view_rho_partial (>= 0) instead of
// the view model.
double MapFusion::deweight(long g, double t_cap, const V3& view, const M3& Uw, int k, bool partial) {
    if (st.tau_c <= 0.0) return 1.0;
    std::deque<double>& h = hist[g];
    std::deque<ViewHist>& vs = views[g];
    while (!h.empty() && t_cap - h.front() > st.tau_c) {
        h.pop_front();
        if (!vs.empty()) vs.pop_front();
    }
    if (!st.view_corr) return 1.0 + static_cast<double>(h.size());
    double f = 1.0;
    for (const ViewHist& v : vs) {
        double w = 1.0;
        if (partial || v.partial) w = (Uw.transpose() * v.Uw).squaredNorm() / static_cast<double>(k);
        if (partial != v.partial) w *= st.view_rho_cross;
        if (partial && v.partial) w *= st.view_rho_pp;
        const bool fixed = (partial || v.partial) && st.view_rho_partial >= 0.0;
        f += w * (fixed ? st.view_rho_partial : view_rho(v.view, view, st));
    }
    return f;
}

// map_fusion.py offer: each sighting at its own t_cap (one rewind per capture epoch, oldest first), no late row
// erasing a newer fix (status "late"), the records in the order of `ss`, cap_us the newest group's
FrameResult MapFusion::offer(std::vector<Sighting>& ss, Core& e, const double* level_rp) {
    ++n_frames;
    if (ss.empty()) return FrameResult();
    map_points(ss);
    if (!st.capture_epochs)                                  // as flown: the call at its first sighting's epoch
        return offer_group(ss, e, static_cast<int64_t>(std::nearbyint(ss[0].t_cap * 1e6)), level_rp);
    std::map<int64_t, std::vector<size_t>> groups;          // int(round(t_cap * 1e6)) -> indices, ascending epochs
    for (size_t i = 0; i < ss.size(); ++i)
        groups[static_cast<int64_t>(std::nearbyint(ss[i].t_cap * 1e6))].push_back(i);
    if (groups.size() == 1) return offer_group(ss, e, groups.begin()->first, level_rp);
    FrameResult out;
    out.records.resize(ss.size());
    out.has_cap = true;
    for (const auto& kv : groups) {
        std::vector<Sighting> sub;
        sub.reserve(kv.second.size());
        for (size_t i : kv.second) sub.push_back(ss[i]);
        FrameResult r = offer_group(sub, e, kv.first, level_rp);
        for (auto& q : r.redo) out.redo.push_back(std::move(q));
        for (size_t j = 0; j < kv.second.size(); ++j) {
            out.records[kv.second[j]] = r.records[j];
            ss[kv.second[j]] = sub[j];                       // the normalised normals and moved points, for write-back
        }
        out.lost = out.lost || r.lost;
        if (r.reloc) out.reloc = r.reloc;
        out.cap_us = kv.first;
    }
    return out;
}

Record MapFusion::new_record(const Sighting& s, double sig_h) const {
    Record rec;
    rec.t_cap = s.t_cap;
    rec.frame = s.frame;
    rec.det = s.det;
    rec.method = s.method;
    rec.range_m = s.range_m();
    rec.reproj_px = s.reproj_px;
    rec.bearing = !s.range_trusted;
    rec.sig_h = sig_h;
    rec.n_hyp = static_cast<long>(reloc.hyps.size());
    return rec;
}

FrameResult MapFusion::offer_group(std::vector<Sighting>& ss, Core& e, int64_t cap_us, const double* level_rp) {
    const double cap_s = ss[0].t_cap;
    const bool late = st.capture_epochs && has_fused && cap_us < t_fused_us;
    // oosm: also a group behind one offered but not fused (none of its rows accepted): that group's decisions were made without
    // this one, so it is offered again too (map_fusion.py _offer_group)
    if (st.oosm_s > 0.0 && (late || std::any_of(oosm_log.begin(), oosm_log.end(), [&](const OosmEntry& x) { return x.cap_us > cap_us; }))
        && oosm_ok(e, cap_us))
        return oosm(ss, e, cap_us, level_rp);
    if (late) {
        const double sig_h = sig_h_of(e);
        FrameResult out;
        out.has_cap = true;
        out.cap_us = cap_us;
        for (const Sighting& s : ss) {
            ++n_offered;
            ++n_late;
            Record r = new_record(s, sig_h);
            r.status = "late";
            out.records.push_back(r);
        }
        return out;
    }
    if (st.oosm_s > 0.0) {                                   // the group as offered and this module's state before it (oosm)
        OosmEntry x;
        x.cap_us = cap_us;
        x.ss = ss;
        x.has_lrp = level_rp != nullptr;
        if (level_rp) {
            x.lrp[0] = level_rp[0];
            x.lrp[1] = level_rp[1];
        }
        x.st = state();
        oosm_log.push_back(std::move(x));
    }
    const TUs cap = TUs::of_int(cap_us);
    const int k = e.scope_begin(cap);
    FrameResult res;
    try {
        res = offer_at(ss, e, cap_s, cap_us, level_rp, e.is_stale(cap));
    } catch (...) {
        if (k != 0) e.scope_end();
        throw;
    }
    if (k != 0) e.scope_end();
    bool any = res.reloc.has_value();
    for (const Record& r : res.records) any = any || r.accepted;
    if (any) {
        t_fused_us = has_fused ? std::max(t_fused_us, cap_us) : cap_us;
        has_fused = true;
    }
    if (st.oosm_s > 0.0 && has_fused) {                      // nothing older can be fused out of sequence any more
        const int64_t lo = t_fused_us - oosm_us_of(st.oosm_s);
        size_t n = 0;
        while (n < oosm_log.size() && oosm_log[n].cap_us < lo) ++n;
        if (n) oosm_log.erase(oosm_log.begin(), oosm_log.begin() + static_cast<long>(n));
    }
    return res;
}

namespace {
struct Scored {
    size_t si;                           // into the frame's sightings
    size_t ri;                           // into the records
    std::vector<double> score, nis_n;
    std::vector<V3> pbs;
    std::vector<M3> Vs;
    std::vector<int> cands;
    long dof;
};
}  // namespace

FrameResult MapFusion::offer_at(std::vector<Sighting>& ss, Core& e, double cap_s, int64_t cap_us,
                                const double* level_rp, bool stale) {
    const TUs cap = TUs::of_int(cap_us);
    double roll, pitch;
    bool near_gimbal = false;
    if (level_rp) {
        roll = level_rp[0];
        pitch = level_rp[1];
    } else {
        const V3 eu = quat_to_euler(e.getq());
        roll = eu(0);
        pitch = eu(1);
        near_gimbal = std::fabs(pitch) > 1.48;               // > ~84.8 deg: avoid Euler->rot_level gimbal lock (R's row 2 is identical)
    }
    const M3 lvl = near_gimbal ? quat_to_rot(e.getq()) : rot_level(roll, pitch);
    const double sig_h = sig_h_of(e);
    // map_fusion.py _offer_at: the map's measured error in the body at this epoch (off: the isotropic term, as always)
    has_mcb = noise.has_map_hv;
    if (has_mcb) mcb = map_cov_hv(quat_to_rot(e.getq()), noise.map_h, noise.map_v);
    if (st.map_states) msq = map_sqrt_hv(quat_to_rot(e.getq()), noise.map_h, noise.map_v);
    has_mcb_part = st.has_map_sigma_hv;
    if (has_mcb_part) mcb_part = map_cov_hv(quat_to_rot(e.getq()), st.map_sigma_h, st.map_sigma_v);
    if (st.partial_corr_map == 2) {                        // the map error's own state: its body-frame map at this epoch
        if (st.map_states)
            msq_part = msq;
        else if (st.has_map_sigma_hv)
            msq_part = map_sqrt_hv(quat_to_rot(e.getq()), st.map_sigma_h, st.map_sigma_v);
        else
            msq_part = map_sqrt_hv(quat_to_rot(e.getq()), st.partial_map_sigma, st.partial_map_sigma);
    }
    FrameResult out;
    out.has_cap = true;
    out.cap_us = cap_us;
    std::vector<Record>& records = out.records;
    std::vector<std::pair<size_t, size_t>> usable;   // (sighting, record)
    records.reserve(ss.size());
    for (size_t i = 0; i < ss.size(); ++i) {
        Sighting& s = ss[i];
        ++n_offered;
        Record rec;
        rec.t_cap = s.t_cap;
        rec.frame = s.frame;
        rec.det = s.det;
        rec.method = s.method;
        rec.range_m = s.range_m();
        rec.reproj_px = s.reproj_px;
        rec.bearing = !s.range_trusted;
        rec.sig_h = sig_h;
        rec.n_hyp = static_cast<long>(reloc.hyps.size());
        records.push_back(rec);
        Record& r = records.back();
        if (stale) {
            r.status = "stale";
            continue;
        }
        if (!all_finite(s.pos_body) || s.range_m() < 1e-3) {
            r.status = "unused";
            continue;
        }
        if (!s.range_trusted && !st.bearing_only) {
            r.status = "unused";
            continue;
        }
        if (s.has_normal) {
            const V3 n = div3(s.normal_body, pmax(norm3(s.normal_body), 1e-9));
            if (std::fabs(mv3(lvl, n)(2)) > tilt_max) {
                r.status = "normal_tilted";
                continue;
            }
            s.normal_body = n;
            s.normal_written = true;
        }
        usable.emplace_back(i, records.size() - 1);
    }
    std::vector<std::pair<size_t, size_t>> partials;      // MapFusion(partial=True): the rank-k rows, apart
    if (st.partial) {
        std::vector<std::pair<size_t, size_t>> rest;
        for (const auto& u : usable) (ss[u.first].has_partial ? partials : rest).push_back(u);
        usable = std::move(rest);
    }

    const bool lost = sig_h > st.lost_sigma_m;
    std::optional<Snap> hit;
    double scale_n = assoc_n;                             // the normal's scale: an exit frame's is the one that let it out
    if (lost) {
        std::vector<const Sighting*> ranged;
        for (const auto& u : usable)
            if (ss[u.first].range_trusted && ss[u.first].has_normal) ranged.push_back(&ss[u.first]);
        hit = reloc.update(ranged, e, cap_s, gates, roll, pitch);
        for (Record& r : records) {
            r.n_hyp = static_cast<long>(reloc.hyps.size());
            r.lost = true;
            r.reloc = hit.has_value();
        }
        if (hit && st.snap) {
            exit_run = ExitRun();
            ++n_reloc;
            RelocEvent ev;
            ev.t = cap_s;
            ev.gates = hit->gates;
            ev.p = hit->p;
            ev.jump = norm3(sub3(hit->p, e.get3(e.p)));
            ev.sig_h_before = sig_h;
            relocs.push_back(ev);
            reset_pose(e, hit->p);
            reloc.reset();
        } else {
            std::vector<std::pair<size_t, size_t>> keep;
            std::string label;
            if (st.lost_exit_frames <= 0 || !lost_exit(ss, usable, e, cap_s, keep, label, scale_n)) {
                for (const auto& u : usable) records[u.second].status = "lost";
                for (const auto& u : partials) records[u.second].status = "lost";
                out.lost = true;
                out.reloc = hit;
                return out;
            }
            // the exit: this frame's unique rows go on through the normal path below; the rest of the frame waits
            for (const auto& u : usable) {
                bool kept = false;
                for (const auto& k : keep) kept = kept || k.first == u.first;
                if (!kept) records[u.second].status = "lost";
            }
            for (const auto& u : partials) records[u.second].status = "lost";
            usable = std::move(keep);
            partials.clear();
            ++n_lost_exit;
            lost_exits.push_back(LostExit{cap_s, label, sig_h});
        }
    } else if (exit_run.on) {
        exit_run = ExitRun();
    }

    // ---- score every sighting against every opening
    const M3 R = quat_to_rot(e.getq());
    const size_t n_g = gates.size();
    std::vector<Scored> scored;
    const V3 off = cam_offset;
    for (const auto& u_ : usable) {
        const Sighting& s = ss[u_.first];
        Record& rec = records[u_.second];
        double r_cam;
        V3 u;
        ray(s, r_cam, u);
        const bool has_nw = s.has_normal;
        const V3 n_w = has_nw ? mv3(R, s.normal_body) : V3::Zero();
        Scored d;
        d.si = u_.first;
        d.ri = u_.second;
        d.score.assign(n_g, INF);
        d.nis_n.assign(n_g, 0.0);
        d.pbs.assign(n_g, V3::Zero());
        d.Vs.assign(n_g, M3::Zero());
        for (size_t g = 0; g < n_g; ++g) {
            MatX H;
            V3 h0;
            e.landmark_H(gates[g].p, H, h0);
            V3 pb;
            M3 V;
            if (s.range_trusted) {
                pb = s.pos_body;
                V = noise.V(s, r_cam, u, mcb_ptr());
            } else {
                const V3 hc = sub3(h0, off);
                const double d_along = dot3(u, hc);
                if (d_along <= 0.5 * norm3(hc)) continue;
                // its own range says another gate (MapFusion bearing_range_ratio)
                if (st.bearing_range_ratio > 0.0 && pnp_length(s) &&
                    std::fabs(std::log(r_cam / d_along)) > std::log(st.bearing_range_ratio))
                    continue;
                pb = add3(off, scale3(u, d_along));
                V = noise.V(s, d_along, u, mcb_ptr());
            }
            const MatX HP = mm(H, e.Pm());
            const MatX HPHt = mm_bt(HP, H);
            MatX S(3, 3);
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) S(i, j) = HPHt(i, j) + V(i, j);
            const V3 rr = sub3(pb, h0);
            MatX B(3, 1);
            B << rr(0), rr(1), rr(2);
            if (!lapack_solve(S, B)) continue;            // LinAlgError
            const double nis = dot3(rr, V3(B(0, 0), B(1, 0), B(2, 0)));
            if (has_nw) {
                const double ang = std::acos(pmin(1.0, std::fabs(dot3(n_w, gates[g].axis))));
                d.nis_n[g] = lpow(ang / scale_n, 2.0);
            }
            d.score[g] = nis + d.nis_n[g];
            d.pbs[g] = pb;
            d.Vs[g] = V;
        }
        d.dof = has_nw ? 4 : 3;
        const double gate_nis = chi2(st.assoc_conf, d.dof);
        const std::vector<int> order = argsort(d.score);
        const int best = order[0];
        rec.nis = d.score[best];
        // a map of one opening (the cage, 2026-12-08) has no runner-up: order[1] read past the end, and its value indexed
        // d.score (Gimli 0040_auto: four rows "ambiguous" on one gate, then estimator_node SIGSEGV). As the partial path's nis2
        rec.nis2 = order.size() > 1 ? d.score[order[1]] : NaN;
        rec.nis_normal = d.nis_n[best];
        rec.gate = gates[best].label;
        rec.gate_id = best;
        for (long i = 0; i < st.max_cands && i < static_cast<long>(order.size()); ++i)
            if (d.score[order[i]] <= gate_nis) d.cands.push_back(order[i]);
        if (d.cands.empty()) {
            rec.status = "no_match";
            continue;
        }
        scored.push_back(std::move(d));
    }

    // ---- twins: the tightest fit of a gate is the frame's sighting of it
    {
        std::vector<int> keys;                          // insertion-ordered, as the Python dict
        std::map<int, std::vector<size_t>> by_gate;
        for (size_t i = 0; i < scored.size(); ++i) {
            const int g = scored[i].cands[0];
            if (!by_gate.count(g)) keys.push_back(g);
            by_gate[g].push_back(i);
        }
        for (int g : keys) {
            std::vector<size_t>& ds = by_gate[g];
            if (ds.size() < 2) continue;
            std::stable_sort(ds.begin(), ds.end(), [&](size_t a, size_t b) {
                const Sighting& sa = ss[scored[a].si];
                const Sighting& sb = ss[scored[b].si];
                const bool ka = !sa.range_trusted, kb = !sb.range_trusted;
                if (ka != kb) return ka < kb;
                const double ra = std::isfinite(sa.reproj_px) ? sa.reproj_px : INF;
                const double rb = std::isfinite(sb.reproj_px) ? sb.reproj_px : INF;
                if (ra < rb) return true;
                if (rb < ra) return false;
                return records[scored[a].ri].nis < records[scored[b].ri].nis;
            });
            for (size_t k = 1; k < ds.size(); ++k) {
                Record& r = records[scored[ds[k]].ri];
                r.gate = gates[g].label;
                r.gate_id = g;
                r.nis = scored[ds[k]].score[g];
                r.status = "duplicate";
            }
        }
        std::vector<Scored> kept;
        for (Scored& d : scored)
            if (records[d.ri].status != "duplicate") kept.push_back(std::move(d));
        scored = std::move(kept);
    }

    // ---- joint compatibility over the frame's candidates
    std::vector<bool> decided(scored.size(), false);
    if (st.joint && scored.size() >= 2) {
        std::vector<size_t> sub(scored.size());
        for (size_t i = 0; i < sub.size(); ++i) sub[i] = i;
        std::stable_sort(sub.begin(), sub.end(),
                         [&](size_t a, size_t b) { return -ss[scored[a].si].area_px < -ss[scored[b].si].area_px; });
        if (static_cast<long>(sub.size()) > st.max_joint) sub.resize(static_cast<size_t>(st.max_joint));
        struct Kept {
            long card;
            double nis_j;
            std::vector<int> assign;           // -1: None
            long n_rng;
        };
        std::vector<Kept> kept;
        // itertools.product(*[d["cands"] + [None] for d in sub]): the last varies fastest
        std::vector<std::vector<int>> opts;
        for (size_t i : sub) {
            std::vector<int> o = scored[i].cands;
            o.push_back(-1);
            opts.push_back(std::move(o));
        }
        std::vector<size_t> pos(sub.size(), 0);
        bool done = false;
        while (!done) {
            std::vector<int> assign(sub.size());
            for (size_t i = 0; i < sub.size(); ++i) assign[i] = opts[i][pos[i]];
            std::vector<int> used;
            for (int g : assign)
                if (g >= 0) used.push_back(g);
            std::vector<int> uniq = used;
            std::sort(uniq.begin(), uniq.end());
            const bool distinct = std::adjacent_find(uniq.begin(), uniq.end()) == uniq.end();
            if (!used.empty() && distinct) {
                std::vector<V3> pbs, pLs;
                std::vector<MatX> Vs;
                double extra = 0.0;
                long dof = 0;
                for (size_t i = 0; i < sub.size(); ++i) {
                    const int g = assign[i];
                    if (g < 0) continue;
                    const Scored& d = scored[sub[i]];
                    pbs.push_back(d.pbs[g]);
                    pLs.push_back(gates[g].p);
                    MatX Vm(3, 3);
                    for (int a = 0; a < 3; ++a)
                        for (int b = 0; b < 3; ++b) Vm(a, b) = d.Vs[g](a, b);
                    Vs.push_back(std::move(Vm));
                    extra += d.nis_n[g];
                    dof += d.dof;
                }
                double nis_j = e.joint_landmark_nis(pbs, pLs, Vs).first;
                nis_j += extra;
                if (nis_j <= chi2(st.assoc_conf, dof)) {
                    long n_rng = 0;
                    for (size_t i = 0; i < sub.size(); ++i)
                        if (assign[i] >= 0 && ss[scored[sub[i]].si].range_trusted) ++n_rng;   // RANGED_BEATS_BEARING
                    kept.push_back({static_cast<long>(used.size()), nis_j, assign, n_rng});
                }
            }
            // advance the odometer
            size_t i = sub.size();
            while (true) {
                if (i == 0) {
                    done = true;
                    break;
                }
                --i;
                if (++pos[i] < opts[i].size()) break;
                pos[i] = 0;
            }
        }
        if (!kept.empty()) {
            std::stable_sort(kept.begin(), kept.end(), [](const Kept& a, const Kept& b) {
                if (a.card != b.card) return -a.card < -b.card;
                if (a.n_rng != b.n_rng) return -a.n_rng < -b.n_rng;
                return a.nis_j < b.nis_j;
            });
            const Kept& best = kept[0];
            const Kept* runner = nullptr;
            for (size_t k = 1; k < kept.size(); ++k)
                if (kept[k].card == best.card && kept[k].n_rng == best.n_rng) {
                    runner = &kept[k];
                    break;
                }
            const bool close = runner != nullptr && runner->nis_j - best.nis_j < st.assoc_margin;
            for (size_t i = 0; i < sub.size(); ++i) {
                const Scored& d = scored[sub[i]];
                Record& r = records[d.ri];
                const int g = best.assign[i];
                r.nis_joint = best.nis_j;
                decided[sub[i]] = true;
                if (g < 0 || (close && runner->assign[i] != g)) {
                    r.status = "ambiguous";
                    continue;
                }
                r.gate = gates[g].label;
                r.gate_id = g;
                r.nis = d.score[g];
                r.nis_normal = d.nis_n[g];
                r.status = !ss[d.si].range_trusted ? "bearing" : "matched";
            }
        }
    }
    for (size_t i = 0; i < scored.size(); ++i) {
        if (decided[i]) continue;
        const Scored& d = scored[i];
        Record& r = records[d.ri];
        const int g = d.cands[0];
        const std::vector<int> order = argsort(d.score);
        const double margin = !ss[d.si].range_trusted ? st.bearing_margin : st.assoc_margin;
        if (order.size() > 1 && d.score[order[1]] - d.score[order[0]] < margin) {   // no rival on a one-opening map: never ambiguous
            r.status = "ambiguous";
        } else {
            r.gate = gates[g].label;
            r.gate_id = g;
            r.status = !ss[d.si].range_trusted ? "bearing" : "matched";
        }
    }

    // ---- one sighting per gate: the ranged one, then the lower score
    std::vector<size_t> matched;
    for (size_t i = 0; i < scored.size(); ++i) {
        const std::string& stt = records[scored[i].ri].status;
        if (stt == "matched" || stt == "bearing") matched.push_back(i);
    }
    std::stable_sort(matched.begin(), matched.end(), [&](size_t a, size_t b) {
        const bool ka = !ss[scored[a].si].range_trusted, kb = !ss[scored[b].si].range_trusted;
        if (ka != kb) return ka < kb;
        return records[scored[a].ri].nis < records[scored[b].ri].nis;
    });
    {
        std::set<long> seen;
        for (size_t i : matched) {
            Record& r = records[scored[i].ri];
            if (seen.count(r.gate_id)) {
                r.status = "duplicate";
                continue;
            }
            seen.insert(r.gate_id);
        }
    }

    // ---- partial sightings: scored here, on the same pre-fusion state as the rest of the frame
    std::vector<PScored> pscored;
    if (!partials.empty()) pscored = score_partials(ss, records, partials, e);

    // ---- fuse (the filter is at the capture epoch: offer's scope)
    long n_ranged = 0;
    for (size_t i : matched)
        if (records[scored[i].ri].status == "matched") ++n_ranged;
    const V3 p_cap = e.get3(e.p);                    // the estimate before this frame's fixes
    for (size_t i : matched) {
        const Scored& d = scored[i];
        Sighting& s = ss[d.si];
        Record& rec = records[d.ri];
        const long g = rec.gate_id;
        if (rec.status == "duplicate") continue;
        // a bearing on the gate being flown through (MapFusion near_field_m)
        if (!s.range_trusted && st.near_field_m > 0.0 && gate_m(p_cap, gates[static_cast<size_t>(g)].p) < st.near_field_m) {
            rec.status = "near_field";
            continue;
        }
        V3 pb;
        M3 V;
        const M3 zero3 = M3::Zero();                 // map_states: the white part, the map's error being the opening's state
        if (s.range_trusted) {
            pb = s.pos_body;
            V = d.Vs[g];
            if (st.map_states) {
                double r_cam;
                V3 u;
                ray(s, r_cam, u);
                V = noise.V(s, r_cam, u, &zero3);
            }
        } else {
            MatX H_;
            V3 h0;
            e.landmark_H(gates[g].p, H_, h0);
            double r_;
            V3 u;
            ray(s, r_, u);
            const double d_along = pmax(dot3(u, sub3(h0, off)), 0.1);
            pb = add3(off, scale3(u, d_along));
            V = noise.V(s, d_along, u, st.map_states ? &zero3 : mcb_ptr());
        }
        const V3 view = sub3(add3(e.get3(e.p), mv3(quat_to_rot(e.getq()), cam_offset)), gates[g].p);
        const double f = deweight(g, cap_s, view, M3::Identity(), 3, false);
        rec.deweight = f;
        MatX fV(3, 3);
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) fV(a, b) = f * V(a, b);
        {
            const M3 Rn = quat_to_rot(e.getq());
            const MatX Vw = mm_bt(mm(Rn, fV), Rn);
            rec.v_nn = Vw(0, 0);
            rec.v_ne = Vw(0, 1);
            rec.v_nd = Vw(0, 2);
            rec.v_ee = Vw(1, 1);
            rec.v_ed = Vw(1, 2);
            rec.v_dd = Vw(2, 2);
        }
        const double ags = st.att_couple;
        Rec res;
        if (st.map_states) {
            cb_enable(e);
            MatX hb(3, 3);
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) hb(a, b) = msq(a, b);
            res = e.update_landmark_body_bias(pb, gates[g].p, fV, cap, &ags, {map_key[static_cast<size_t>(g)]}, {1}, {hb});
            map_rec(rec, e, g);
        } else {
            res = e.update_landmark_body(pb, gates[g].p, fV, cap, &ags);
        }
        rec.accepted = res.accepted;
        rec.nis_f = res.has_nis ? res.nis : NaN;
        if (res.has_innov && res.innov.size() == 3) {
            const V3 rw = mv3(quat_to_rot(e.getq()), V3(res.innov(0), res.innov(1), res.innov(2)));
            rec.r_n = rw(0);
            rec.r_e = rw(1);
            rec.r_d = rw(2);
        }
        if (!res.accepted) continue;
        rec.inflate = res.inflated;
        rec.dp = res.dp;
        rec.dth_deg = res.dth * RAD_TO_DEG;
        hist[g].push_back(cap_s);
        views[g].push_back(ViewHist{view, M3::Identity(), 3, false});
        ++n_accepted;
        n_bearing += s.range_trusted ? 0 : 1;
        has_last_accepted = true;
        t_last_accepted = cap_s;
        bool sig_valid;
        double sig_unit, sig_ang;
        noise.normal_sigma_of(s, sig_valid, sig_unit, sig_ang);
        if (s.has_normal && sig_valid && s.range_trusted) {
            const bool far_v2 = st.normal_max_range_m > 0.0 && s.range_m() > st.normal_max_range_m && starts_v2(s.method);
            Rec rn;
            bool have_rn = true;
            if (!far_v2 && (st.normal_max_range_m <= 0.0 || s.range_m() <= st.normal_max_range_m || n_ranged >= 2)) {
                rn = e.update_normal_body(s.normal_body, gates[g].axis, std::sqrt(f) * sig_unit, cap);
            } else {
                const V3 n_w = mv3(quat_to_rot(e.getq()), s.normal_body);
                const double sgn = dot3(n_w, gates[g].axis) >= 0.0 ? 1.0 : -1.0;
                const V3 ax = scale3(gates[g].axis, sgn);
                const double dpsi = wrap(std::atan2(ax(1), ax(0)) - std::atan2(n_w(1), n_w(0)));
                rn = e.update_yaw(quat_to_euler(e.getq())(2) + dpsi,
                                  std::sqrt(f) * sig_ang, cap);
            }
            rec.normal_ok = (have_rn && rn.accepted) ? 1 : 0;
        }
    }
    if (!pscored.empty()) {
        std::set<long> full_gates;
        for (size_t i : matched)
            if (records[scored[i].ri].status == "matched") full_gates.insert(records[scored[i].ri].gate_id);
        fuse_partials(pscored, ss, records, e, cap_s, cap_us, full_gates);
    }
    out.lost = false;
    out.reloc = hit;
    return out;
}

// ------------------------------------------------------------------ partial sightings ---------
// Each function is map_fusion.py MapFusion's of the same name (partial=True); the numerics in numpy's order.

long MapFusion::stack_partner(long g) const {
    for (const auto& s : stacks)
        if (s.first == g || s.second == g) return s.first == g ? s.second : s.first;
    return -1;
}

long MapFusion::track_id(const std::vector<long>& gs) const {
    for (const auto& s : stacks)
        for (long g : gs)
            if (g == s.first || g == s.second) return s.first;
    return gs.at(0);
}

namespace {
MatX m3x(const M3& a) {
    MatX o(3, 3);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) o(i, j) = a(i, j);
    return o;
}
}  // namespace

// _partial_R: R + floor^2 I + (U^T M U with map_sigma_hv, else map_sigma^2 I)
MatX MapFusion::partial_R(const Sighting& s) const {
    const int k = s.part_k();
    MatX out(k, k);
    if (has_mcb_part) {
        const double f2 = lpow(st.partial_floor_m, 2.0);
        const MatX UMU = mm(mm(s.part_U.transpose(), m3x(mcb_part)), s.part_U);
        for (int i = 0; i < k; ++i)
            for (int j = 0; j < k; ++j) out(i, j) = (s.part_R(i, j) + (i == j ? f2 : 0.0)) + UMU(i, j);
        return out;
    }
    const double c = lpow(st.partial_floor_m, 2.0) + lpow(st.partial_map_sigma, 2.0);
    for (int i = 0; i < k; ++i)
        for (int j = 0; j < k; ++j) out(i, j) = s.part_R(i, j) + (i == j ? c : 0.0);
    return out;
}

// _partial_Rw_Hb: the white part, Hb = sqrtm((1 - eta) Rn) U^T, and Hm (partial_corr_map "bias")
void MapFusion::partial_Rw_Hb(const Sighting& s, MatX& Rw, MatX& Hb, MatX& Hm, bool& has_hm) const {
    const int k = s.part_k();
    const double f2 = lpow(st.partial_floor_m, 2.0);
    MatX Rn(k, k);
    for (int i = 0; i < k; ++i)
        for (int j = 0; j < k; ++j) Rn(i, j) = 0.5 * (s.part_R(i, j) + s.part_R(j, i)) + (i == j ? f2 : 0.0);
    VecX w;
    MatX Q;
    if (!np_eigh(Rn, w, &Q)) throw std::runtime_error("partial_Rw_Hb: eigh did not converge");
    const double c = 1.0 - st.partial_corr_eta;
    MatX Qs(k, k);
    for (int j = 0; j < k; ++j) {
        const double sj = std::sqrt(pmax(w(j), 0.0) * c);        // np.maximum(w, 0.0): w unless 0.0 is larger
        for (int i = 0; i < k; ++i) Qs(i, j) = Q(i, j) * sj;
    }
    Hb = mm(mm_bt(Qs, Q), s.part_U.transpose());
    const double eta = st.partial_corr_eta;
    Rw.resize(k, k);
    has_hm = false;
    if (st.partial_corr_map == 2) {
        for (int i = 0; i < k; ++i)
            for (int j = 0; j < k; ++j) Rw(i, j) = eta * Rn(i, j);
        Hm = mm(s.part_U.transpose(), m3x(msq_part));
        has_hm = true;
        return;
    }
    if (st.partial_corr_map == 1 && has_mcb_part) {
        const MatX UMU = mm(mm(s.part_U.transpose(), m3x(mcb_part)), s.part_U);
        for (int i = 0; i < k; ++i)
            for (int j = 0; j < k; ++j) Rw(i, j) = eta * Rn(i, j) + UMU(i, j);
        return;
    }
    const double m2 = lpow(st.partial_map_sigma, 2.0);
    for (int i = 0; i < k; ++i)
        for (int j = 0; j < k; ++j) Rw(i, j) = eta * Rn(i, j) + (i == j ? m2 : 0.0);
}

// _row_bias: the track's OU slot (the (key, Hb) tuple), and with Hm its opening's constant map slot (a list)
std::vector<PBias> MapFusion::row_bias(const std::vector<long>& gs, const MatX& Hb, const MatX* Hm, PBiasMode& mode) const {
    const long t = track_id(gs);
    std::vector<PBias> out;
    PBias a;
    a.key = -1000000 - t;                                 // an OU track: eskf15_native.NATIVE_TRACK_ID0 - track
    a.Hb = Hb;
    a.konst = false;
    out.push_back(a);
    if (!Hm) {
        mode = PB_TUPLE;
        return out;
    }
    PBias b;
    b.key = -1 - t;                                       // ("map",) + track: map_key's id
    b.Hb = *Hm;
    b.konst = true;
    out.push_back(b);
    mode = PB_LIST;
    return out;
}

double MapFusion::partial_nis(const Sighting& s, const Core& e, const MatX& R_in, long g, const std::vector<long>* alias_gs,
                              const std::vector<long>& gs, const MatX* Hb, const MatX* Hm) const {
    PBiasMode mode = PB_NONE;
    std::vector<PBias> bias;
    MatX R = R_in;
    if (Hb && e.cb.on) {
        bias = row_bias(gs, *Hb, Hm, mode);
    } else if (Hb) {                                      // no bias states yet: every track at its prior
        const int k = static_cast<int>(R.rows());
        MatX prior = mm_bt(*Hb, *Hb);
        if (Hm) {
            const MatX pm = mm_bt(*Hm, *Hm);
            for (int i = 0; i < k; ++i)
                for (int j = 0; j < k; ++j) prior(i, j) = prior(i, j) + pm(i, j);
        }
        for (int i = 0; i < k; ++i)
            for (int j = 0; j < k; ++j) R(i, j) = R(i, j) + prior(i, j);
    }
    std::vector<V3> alias;
    if (alias_gs)
        for (long a : *alias_gs) alias.push_back(gates[static_cast<size_t>(a)].p);
    const V3 pL = alias_gs ? V3::Zero() : gates[static_cast<size_t>(g)].p;
    const LmPartial lp = e.landmark_partial(s.pos_body, s.part_U, R, pL, alias_gs ? &alias : nullptr, mode, bias);
    MatX x = lp.r;
    if (!lapack_solve(lp.S, x)) return INF;
    double t = 0.0;
    for (int i = 0; i < static_cast<int>(lp.r.size()); ++i) t = t + lp.r(i) * x(i, 0);
    return t;
}

double MapFusion::partial_ou(const std::vector<long>& gs, double t_cap) const {
    if (st.partial_tau_s <= 0.0) return 1.0;
    auto it = part_last.find(gs);
    if (it == part_last.end()) return 1.0;
    const double rho = std::exp(-pmax(std::fabs(t_cap - it->second), 1e-3) / st.partial_tau_s);
    return rho > 1e-6 ? (1.0 + rho) / (1.0 - rho) : 1.0;
}

// _score_partials
std::vector<MapFusion::PScored> MapFusion::score_partials(std::vector<Sighting>& ss, std::vector<Record>& records,
                                                           const std::vector<std::pair<size_t, size_t>>& partials,
                                                           const Core& e) {
    std::vector<PScored> out;
    std::set<long> in_stack;
    for (const auto& s : stacks) {
        in_stack.insert(s.first);
        in_stack.insert(s.second);
    }
    const long n_g = static_cast<long>(gates.size());
    auto label_index = [&](const std::string& m) -> long {
        if (m.empty()) return -1;
        auto it = std::find(labels.begin(), labels.end(), m);
        return it == labels.end() ? -1 : static_cast<long>(it - labels.begin());
    };
    struct Cand {
        double nis;
        std::vector<long> gs;
    };
    for (const auto& pr : partials) {
        const Sighting& s = ss[pr.first];
        Record& rec = records[pr.second];
        const int k = s.part_k();
        MatX R = partial_R(s), Hb, Hm;
        bool has_hb = false, has_hm = false;
        if (st.partial_corr_tau_s > 0.0) {
            partial_Rw_Hb(s, R, Hb, Hm, has_hm);
            has_hb = true;
        }
        const MatX* hbp = has_hb ? &Hb : nullptr;
        const MatX* hmp = has_hm ? &Hm : nullptr;
        const long gm = label_index(s.part_member);       // an image-named member (stack_mh is not in this fusion)
        std::set<long> excl;
        if (gm >= 0)
            for (const auto& st_ : stacks)
                if (st_.first == gm || st_.second == gm) {
                    if (st_.first != gm) excl.insert(st_.first);
                    if (st_.second != gm) excl.insert(st_.second);
                }
        std::vector<Cand> cands;
        for (long g = 0; g < n_g; ++g) {
            if ((s.part_alias && in_stack.count(g)) || excl.count(g)) continue;
            cands.push_back({partial_nis(s, e, R, g, nullptr, {g}, hbp, hmp), {g}});
        }
        if (st.stack_kind_assoc) {
            const long gn = gm;
            if (s.part_alias) {
                cands.clear();                            // the stack mixtures only (below)
            } else if (gn >= 0 && stack_partner(gn) >= 0) {
                std::vector<Cand> keep;
                for (const Cand& c : cands)
                    if (c.gs[0] == gn) keep.push_back(c);
                cands = std::move(keep);
            }
        }
        std::vector<std::pair<std::vector<long>, double>> mix;     // {stack: its mixture NIS}, in stacks' order
        for (const auto& st_ : stacks) {
            const std::vector<long> gs = {st_.first, st_.second};
            mix.emplace_back(gs, partial_nis(s, e, R, -1, &gs, gs, hbp, hmp));
        }
        if (s.part_alias)
            for (const auto& m : mix) cands.push_back({m.second, m.first});
        std::vector<Cand> fin;
        for (const Cand& c : cands)
            if (std::isfinite(c.nis)) fin.push_back(c);
        std::stable_sort(fin.begin(), fin.end(), [](const Cand& a, const Cand& b) { return a.nis < b.nis; });
        if (fin.empty()) {
            rec.status = "no_match";
            continue;
        }
        Cand best = fin[0];
        std::vector<Cand> rest(fin.begin() + 1, fin.end());
        const long partner = (!s.part_alias && best.gs.size() == 1) ? stack_partner(best.gs[0]) : -1;
        if (partner >= 0 && st.stack_margin <= 0.0) {     // association by state: the nearer member, no tie-break
            std::vector<Cand> keep;
            for (const Cand& c : rest)
                if (!(c.gs.size() == 1 && c.gs[0] == partner)) keep.push_back(c);
            rest = std::move(keep);
        }
        if (!s.part_alias && gm < 0 && !rest.empty() && best.gs.size() == 1 && rest[0].gs.size() == 1) {
            std::vector<long> pair = {std::min(best.gs[0], rest[0].gs[0]), std::max(best.gs[0], rest[0].gs[0])};
            const std::pair<std::vector<long>, double>* mx = nullptr;
            for (const auto& m : mix)
                if (m.first == pair) mx = &m;
            if (mx && rest[0].nis - best.nis < st.stack_margin) {
                best = {mx->second, pair};
                std::vector<Cand> keep;
                for (const Cand& c : rest)
                    if (c.gs[0] != pair[0] && c.gs[0] != pair[1]) keep.push_back(c);
                rest = std::move(keep);
            }
        }
        long g0 = best.gs[0];
        if (best.gs.size() > 1) {                         // min(best, key=its member's own NIS): the first smallest
            double bn = 0.0;
            for (size_t i = 0; i < best.gs.size(); ++i) {
                const long g = best.gs[i];
                const double v = partial_nis(s, e, R, g, nullptr, {g}, hbp, hmp);
                if (i == 0 || v < bn) {
                    bn = v;
                    g0 = g;
                }
            }
        }
        rec.nis = best.nis;
        rec.nis2 = rest.empty() ? NaN : rest[0].nis;
        rec.gate = labels[static_cast<size_t>(g0)];
        rec.gate_id = g0;
        if (best.nis > chi2(st.assoc_conf, k)) {
            rec.status = "no_match";
            continue;
        }
        if (!rest.empty() && rest[0].nis - best.nis < st.assoc_margin) {
            rec.status = "ambiguous";
            continue;
        }
        rec.status = "matched";
        PScored d;
        d.si = pr.first;
        d.ri = pr.second;
        d.gs = best.gs;
        d.nis = best.nis;
        d.k = k;
        d.R = R;
        d.has_hb = has_hb;
        d.has_hm = has_hm;
        if (has_hb) d.Hb = Hb;
        if (has_hm) d.Hm = Hm;
        out.push_back(std::move(d));
    }
    return out;
}

// _fuse_partials: one sighting per opening (a full ranged one of it this frame wins, then the larger k, then the lower NIS
// per dof), each fused by update_landmark_body_partial, tau_c de-weighted as the full fixes
void MapFusion::fuse_partials(std::vector<PScored>& ps, std::vector<Sighting>& ss, std::vector<Record>& records, Core& e,
                              double cap_s, int64_t cap_us, const std::set<long>& full_gates) {
    std::stable_sort(ps.begin(), ps.end(), [](const PScored& a, const PScored& b) {
        if (a.k != b.k) return -a.k < -b.k;
        return a.nis / a.k < b.nis / b.k;
    });
    std::set<long> seen(full_gates);
    const TUs cap = TUs::of_int(cap_us);
    for (PScored& d : ps) {
        const Sighting& s = ss[d.si];
        Record& rec = records[d.ri];
        const std::vector<long>& gs = d.gs;
        bool dup = false;
        for (long g : gs) dup = dup || seen.count(g) > 0;
        if (dup) {
            rec.status = "duplicate";
            continue;
        }
        for (long g : gs) seen.insert(g);
        ++n_partial;
        // the row's view of each opening it is offered for (a 9t/9b stack: each member's) and its measured directions in the world
        const M3 Rq = quat_to_rot(e.getq());
        const V3 cam_w = add3(e.get3(e.p), mv3(Rq, cam_offset));
        M3 Uw = M3::Zero();
        for (int c = 0; c < s.part_k(); ++c) {
            const V3 ub(s.part_U(0, c), s.part_U(1, c), s.part_U(2, c));
            const V3 uw = mv3(Rq, ub);
            for (int r = 0; r < 3; ++r) Uw(r, c) = uw(r);
        }
        std::vector<V3> pviews;
        double fmax = 0.0;
        for (size_t i = 0; i < gs.size(); ++i) {          // max(generator): the first largest
            pviews.push_back(sub3(cam_w, gates[static_cast<size_t>(gs[i])].p));
            const double v = deweight(gs[i], cap_s, pviews.back(), Uw, s.part_k(), true);
            if (i == 0 || v > fmax) fmax = v;
        }
        const double f = fmax * partial_ou(gs, cap_s);
        rec.deweight = f;
        const int k = d.k;
        const MatX& U = s.part_U;
        PBiasMode mode = PB_NONE;
        std::vector<PBias> bias;
        MatX fR(k, k);
        for (int i = 0; i < k; ++i)
            for (int j = 0; j < k; ++j) fR(i, j) = f * d.R(i, j);
        MatX Rm = fR;
        if (d.has_hb) {
            cb_enable(e);
            bias = row_bias(gs, d.Hb, d.has_hm ? &d.Hm : nullptr, mode);
            MatX prior = mm_bt(d.Hb, d.Hb);
            if (d.has_hm) {
                const MatX pm = mm_bt(d.Hm, d.Hm);
                for (int i = 0; i < k; ++i)
                    for (int j = 0; j < k; ++j) prior(i, j) = prior(i, j) + pm(i, j);
            }
            for (int i = 0; i < k; ++i)
                for (int j = 0; j < k; ++j) Rm(i, j) = fR(i, j) + prior(i, j);
        }
        {
            const MatX Re = m3x(quat_to_rot(e.getq()));
            const MatX Vw = mm_bt(mm(Re, mm_bt(mm(U, Rm), U)), Re);
            rec.v_nn = Vw(0, 0);
            rec.v_ne = Vw(0, 1);
            rec.v_nd = Vw(0, 2);
            rec.v_ee = Vw(1, 1);
            rec.v_ed = Vw(1, 2);
            rec.v_dd = Vw(2, 2);
        }
        std::vector<V3> alias;
        if (gs.size() > 1)
            for (long g : gs) alias.push_back(gates[static_cast<size_t>(g)].p);
        const double ags = st.att_couple;
        Rec res;
        if (gs.size() > 1 && st.alias_consider) {
            const V3 a = sub3(gates[static_cast<size_t>(gs.front())].p, gates[static_cast<size_t>(gs.back())].p);
            const V3 axis = div3(a, pmax(norm3(a), 1e-12));                      // _stack_axis
            res = e.update_landmark_body_partial(s.pos_body, U, fR, V3::Zero(), &alias, cap, &ags, &axis, mode, bias);
        } else {
            res = e.update_landmark_body_partial(s.pos_body, U, fR, gs.size() > 1 ? V3::Zero() : gates[static_cast<size_t>(gs[0])].p,
                                                 gs.size() > 1 ? &alias : nullptr, cap, &ags, nullptr, mode, bias);
        }
        if (st.map_states) map_rec(rec, e, gs[0]);
        rec.accepted = res.accepted;
        rec.nis_f = res.has_nis ? res.nis : NaN;
        if (res.has_innov) {                               // R @ (U @ innov)
            const VecX& in = res.innov;
            V3 ui;
            for (int i = 0; i < 3; ++i) {
                double t = 0.0;
                for (int j = 0; j < k; ++j) t = t + U(i, j) * in(j);
                ui(i) = t;
            }
            const V3 rw = mv3(quat_to_rot(e.getq()), ui);
            rec.r_n = rw(0);
            rec.r_e = rw(1);
            rec.r_d = rw(2);
        }
        if (!res.accepted) continue;
        rec.inflate = res.inflated;
        rec.dp = res.dp;
        rec.dth_deg = res.dth * RAD_TO_DEG;
        if (st.partial_tau_s > 0.0) part_last[gs] = cap_s;
        for (size_t i = 0; i < gs.size(); ++i) {
            hist[gs[i]].push_back(cap_s);
            views[gs[i]].push_back(ViewHist{pviews[i], Uw, s.part_k(), true});
        }
        ++n_accepted;
        ++n_partial_accepted;
        has_last_accepted = true;
        t_last_accepted = cap_s;
    }
}

}  // namespace mf
}  // namespace eskf
