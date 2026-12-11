// The PnP layer of flight_client/gate_corners_v2.py, operation for operation:
//   py :195-211   _project, _residuals
//   py :213-230   _obj_square, _obj_gate8          (INNER square first, D-01)
//   py :232-262   _polish                          (LM restarted until it stops improving)
//   py :263-285   _make_solution
//   py :286-328   _solve_square                    (IPPE_SQUARE twins + the DLT rescue, D-38)
//   py :329-351   _triangle_area2, _has_general_position_quad
//   py :352-388   _solve_points                    (SQPNP + seeded ITERATIVE + ITERATIVE)
//   py :389-452   _leave_one_out                   (leave-one-out demotion, D-48/D-97)
//   py :1435-1464 _pick_twin
//   py :1855-1869 _relabel
//
// Conventions as native/detector/gate_core.hpp: C++17, no Python, single-threaded,
// deterministic. numpy's reduction orders come from ../detector/npcompat.hpp (npc::); a
// cv2.error the Python catches is a cv::Exception caught in exactly the same place and
// nowhere else. An empty cam.dist is the Python's `df is None` -- OpenCV reads an empty
// distCoeffs as "no distortion", which is what cv2 does with None.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

#include <opencv2/calib3d.hpp>

#include "corners_pose.hpp"
#include "corners_pose_fast.hpp"

#include <mutex>

#include "../detector/npcompat.hpp"

namespace gv2 {
namespace pose {

namespace {

const double kNaN = std::numeric_limits<double>::quiet_NaN();
const double kInf = std::numeric_limits<double>::infinity();

// np.max of a 1-D float64 array: np.maximum.reduce, sequential, NaN propagates.
inline double np_max(const double* a, std::ptrdiff_t n) {
    if (n <= 0) return kNaN;                        // py np.max of an empty array raises
    double acc = a[0];
    for (std::ptrdiff_t i = 1; i < n; i++) {
        const double v = a[i];
        if (std::isnan(acc) || std::isnan(v)) acc = kNaN;
        else if (v > acc) acc = v;
    }
    return acc;
}
inline double np_max(const std::vector<double>& v) {
    return np_max(v.data(), static_cast<std::ptrdiff_t>(v.size()));
}

// np.sign of a float64 (numpy's loop: >0 -> 1, <0 -> -1, ==0 -> 0, NaN -> NaN).
// np.sign(0.0) == 0.0 and np.sign(-0.0) == 0.0, which _make_solution's `facing` can return.
inline double np_sign(double x) {
    if (x > 0.0) return 1.0;
    if (x < 0.0) return -1.0;
    if (x == 0.0) return 0.0;
    return kNaN;
}

// py np.asarray(v, np.float64).reshape(3, 1) -- what cv2 is handed for rvec/tvec.
inline cv::Mat mat31(const cv::Vec3d& v) {
    cv::Mat m(3, 1, CV_64F);
    m.at<double>(0, 0) = v[0];
    m.at<double>(1, 0) = v[1];
    m.at<double>(2, 0) = v[2];
    return m;
}

// cv2's (3,1) output back to a Vec3d. convertTo always yields a fresh continuous copy.
inline cv::Vec3d as_vec3(const cv::Mat& m) {
    if (m.empty() || m.total() * static_cast<size_t>(m.channels()) < 3)
        return cv::Vec3d(kNaN, kNaN, kNaN);
    cv::Mat d;
    m.convertTo(d, CV_64F);
    d = d.reshape(1, 1);
    return cv::Vec3d(d.at<double>(0, 0), d.at<double>(0, 1), d.at<double>(0, 2));
}

inline bool finite3(const cv::Vec3d& v) {
    return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
}

// Per-call buffers, so the eight-point inner loops do not re-allocate.
struct Scratch {
    Pts2d proj;
    std::vector<double> res;
    std::vector<double> sq;
};

// py _project(obj, rvec, tvec, K, dist)
void project_into(const std::vector<cv::Point3d>& obj, const cv::Vec3d& rvec,
                  const cv::Vec3d& tvec, const Cam& cam, Pts2d& proj) {
    cv::projectPoints(obj, mat31(rvec), mat31(tvec), cam.K, cam.dist, proj);
}

// py _residuals(obj, uv, rvec, tvec, K, dist)
void residuals_into(const std::vector<cv::Point3d>& obj, const Pts2d& uv, const cv::Vec3d& rvec,
                    const cv::Vec3d& tvec, const Cam& cam, Pts2d& proj,
                    std::vector<double>& out) {
    project_into(obj, rvec, tvec, cam, proj);
    // py: np.linalg.norm(_project(...) - uv, axis=1) -- sqrt of a two-term add.reduce
    const size_t n = std::min(proj.size(), uv.size());
    out.resize(n);
    for (size_t i = 0; i < n; i++)
        out[i] = npc::norm2(proj[i].x - uv[i].x, proj[i].y - uv[i].y);
}

// py _polish(obj, uv, rvec, tvec, K, dist, max_passes=4)
void polish_impl(const std::vector<cv::Point3d>& obj, const Pts2d& uv, cv::Vec3d& rvec,
                 cv::Vec3d& tvec, const Cam& cam, int max_passes, Scratch& S) {
    residuals_into(obj, uv, rvec, tvec, cam, S.proj, S.res);
    double err = np_max(S.res);                     // py: err = float(np.max(_residuals(...)))
    for (int pass = 0; pass < max_passes; pass++) {
        const double before = err;
        // py: rvec=rvec.copy(), tvec=tvec.copy() -- cv2 writes into the copy, not ours
        cv::Mat rk = mat31(rvec), tk = mat31(tvec);
        bool ok = false;
        try {
            pc_add(PC_SOLVEPNP, 1);
            ok = cv::solvePnP(obj, uv, cam.K, cam.dist, rk, tk, true, cv::SOLVEPNP_ITERATIVE);
        } catch (const cv::Exception&) {
            break;                                  // py: except cv2.error: break
        }
        if (!ok) break;
        const cv::Vec3d rv = as_vec3(rk), tv = as_vec3(tk);
        residuals_into(obj, uv, rv, tv, cam, S.proj, S.res);
        const double after = np_max(S.res);
        // py: if not (np.isfinite(after) and after < before): break
        if (!(std::isfinite(after) && after < before)) break;
        rvec = rv;
        tvec = tv;
        err = after;
        if (!(after < before * 0.9)) break;         // py: not enough gain left, stop
    }
}

// py _make_solution(obj, uv, rvec, tvec, K, dist, mask8=None)
SubsetSolution make_solution_impl(const std::vector<cv::Point3d>& obj, const Pts2d& uv,
                                  const cv::Vec3d& rvec, const cv::Vec3d& tvec, const Cam& cam,
                                  const std::array<bool, 8>* mask8, Scratch& S) {
    SubsetSolution s;
    s.rvec = rvec;
    s.tvec = tvec;
    cv::Mat Rm;
    cv::Rodrigues(mat31(rvec), Rm);                 // py: R, _ = cv2.Rodrigues(rvec)
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++) s.R(r, c) = Rm.at<double>(r, c);
    const cv::Vec3d normal(s.R(0, 2), s.R(1, 2), s.R(2, 2));   // py: R[:, 2].copy()
    s.normal_cam = normal;
    residuals_into(obj, uv, rvec, tvec, cam, S.proj, S.res);
    const std::vector<double>& r = S.res;
    const double t[3] = {tvec[0], tvec[1], tvec[2]};           // py: t = tvec.reshape(3)

    std::array<bool, 8> m{};                        // py: mask8=None -> np.zeros(8, bool)
    if (mask8 != nullptr) m = *mask8;
    int cnt = 0;
    for (int i = 0; i < 8; i++)
        if (m[i]) cnt++;
    s.residuals_px.fill(kNaN);                      // py: np.full(8, np.nan)
    // py: if mask8.any() and int(mask8.sum()) == len(r): res8[mask8] = r
    if (cnt > 0 && cnt == static_cast<int>(r.size())) {
        int j = 0;
        for (int i = 0; i < 8; i++)
            if (m[i]) s.residuals_px[i] = r[j++];
    }

    s.range_m = npc::norm3(t);                      // py: float(np.linalg.norm(t)), NOT t[2]
    s.reproj_max_px = np_max(r);                    // py: float(np.max(r)), the MAX (D-23)
    // py: float(np.sqrt(np.mean(r ** 2))) -- squared first, then numpy's pairwise mean
    S.sq.resize(r.size());
    for (size_t i = 0; i < r.size(); i++) S.sq[i] = r[i] * r[i];
    s.rms_px = std::sqrt(npc::np_mean(S.sq.data(), static_cast<std::ptrdiff_t>(S.sq.size())));
    s.n_pts = static_cast<int>(r.size());           // py: the points IN THE FIT, not 8
    s.used_mask = m;
    // py: float(np.sign(-float(normal @ t))) -- a 1-D dot in numpy's order, then the sign
    s.facing = np_sign(-npc::dot3(normal.val, t));
    return s;
}

// py _triangle_area2(a, b, c)
inline double tri_area2(const cv::Point3d& a, const cv::Point3d& b, const cv::Point3d& c) {
    return std::fabs((b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y));
}

// py: for quad in itertools.combinations(range(n), 4):
//         if all(_triangle_area2(p[a], p[b], p[c]) > eps for a, b, c in combinations(quad, 3))
// Both combinations() walks are lexicographic and ascending, so a < b < c throughout.
template <class Area>
bool scan_quads(int n, double eps, Area area) {
    for (int a = 0; a + 3 < n; a++)
        for (int b = a + 1; b + 2 < n; b++)
            for (int c = b + 1; c + 1 < n; c++)
                for (int d = c + 1; d < n; d++) {
                    const int tri[4][3] = {{a, b, c}, {a, b, d}, {a, c, d}, {b, c, d}};
                    bool all_ok = true;
                    for (int t = 0; t < 4; t++) {
                        if (!(area(tri[t][0], tri[t][1], tri[t][2]) > eps)) {
                            all_ok = false;
                            break;                  // py: all() short-circuits
                        }
                    }
                    if (all_ok) return true;
                }
    return false;
}

// py _solve_points(obj, pts, K, dist, init=None), on caller-owned buffers.
std::optional<PointsFit> solve_points_impl(const std::vector<cv::Point3d>& obj, const Pts2d& pts,
                                           const Cam& cam, const SubsetSolution* init,
                                           Scratch& S) {
    // py: for flag, seed in ((SQPNP, None), (ITERATIVE, init), (ITERATIVE, None))
    // With init None the last two are the SAME deterministic call, run twice. The second copy
    // can never change the answer: it yields the identical (rvec, tvec), hence the identical
    // polish and the identical mx, and the pick below is STRICT (`mx < best->mx`), so the
    // first copy always keeps it. It is therefore dropped -- 2 solve+polish instead of 3.
    const int flags[3] = {cv::SOLVEPNP_SQPNP, cv::SOLVEPNP_ITERATIVE, cv::SOLVEPNP_ITERATIVE};
    const SubsetSolution* seeds[3] = {nullptr, init, nullptr};
    const int n_try = (init != nullptr) ? 3 : 2;
    struct Cand {
        cv::Vec3d rv, tv;
    };
    Cand cands[3];
    int nc = 0;
    for (int i = 0; i < n_try; i++) {
        cv::Mat rvm, tvm;
        bool ok = false;
        try {
            if (seeds[i] != nullptr) {
                // py: rvec=seed.rvec.copy(), tvec=seed.tvec.copy(), useExtrinsicGuess=True
                rvm = mat31(seeds[i]->rvec);
                tvm = mat31(seeds[i]->tvec);
                pc_add(PC_SOLVEPNP, 1);
                ok = cv::solvePnP(obj, pts, cam.K, cam.dist, rvm, tvm, true, flags[i]);
            } else {
                pc_add(PC_SOLVEPNP, 1);
                ok = cv::solvePnP(obj, pts, cam.K, cam.dist, rvm, tvm, false, flags[i]);
            }
        } catch (const cv::Exception&) {
            continue;                               // py: except cv2.error: continue
        }
        if (ok) {
            cands[nc].rv = as_vec3(rvm);
            cands[nc].tv = as_vec3(tvm);
            nc++;
        }
    }

    std::optional<PointsFit> best;
    for (int i = 0; i < nc; i++) {
        cv::Vec3d rv = cands[i].rv, tv = cands[i].tv;
        if (!(finite3(rv) && finite3(tv))) continue;
        polish_impl(obj, pts, rv, tv, cam, 4, S);
        residuals_into(obj, pts, rv, tv, cam, S.proj, S.res);   // py recomputes after _polish
        const double mx = np_max(S.res);
        if (!std::isfinite(mx)) continue;
        // py: if best is None or mx < best[0] -- strict, so the FIRST minimum wins
        if (!best || mx < best->mx) {
            PointsFit f;
            f.mx = mx;
            f.rvec = rv;
            f.tvec = tv;
            f.resid = S.res;                        // a copy: the next candidate overwrites S
            best = f;
        }
    }
    return best;
}

// APPROXIMATION (SpeedConfig::demote_cheap_trials), used ONLY by the leave-one-out trial
// loop. The Python tries SQPNP + seeded ITERATIVE + ITERATIVE-from-scratch and polishes each
// up to 4 passes -- up to 15 solvePnP per trial, and a round runs one trial per active point.
// A trial only has to RANK the point it drops, and the seed (the current full-set solution)
// is already close, so one seeded ITERATIVE solve with a single polish pass is enough to
// order them. The winning trial's pose then becomes the next round's `rv`/`tv`, and the final
// solution is still built by _make_solution over the surviving set, so the reported pose is
// as polished as the Python's only through that last step -- this is NOT exact.
std::optional<PointsFit> solve_points_cheap(const std::vector<cv::Point3d>& obj, const Pts2d& pts,
                                            const Cam& cam, const SubsetSolution* init,
                                            Scratch& S) {
    if (init == nullptr) return solve_points_impl(obj, pts, cam, init, S);
    cv::Mat rvm = mat31(init->rvec), tvm = mat31(init->tvec);
    bool ok = false;
    try {
        pc_add(PC_SOLVEPNP, 1);
        ok = cv::solvePnP(obj, pts, cam.K, cam.dist, rvm, tvm, true, cv::SOLVEPNP_ITERATIVE);
    } catch (const cv::Exception&) {
        return std::nullopt;                        // py: except cv2.error: continue
    }
    if (!ok) return std::nullopt;
    cv::Vec3d rv = as_vec3(rvm), tv = as_vec3(tvm);
    if (!(finite3(rv) && finite3(tv))) return std::nullopt;
    polish_impl(obj, pts, rv, tv, cam, 1, S);       // ONE pass, not up to four
    residuals_into(obj, pts, rv, tv, cam, S.proj, S.res);
    const double mx = np_max(S.res);
    if (!std::isfinite(mx)) return std::nullopt;
    PointsFit f;
    f.mx = mx;
    f.rvec = rv;
    f.tvec = tv;
    f.resid = S.res;
    return f;
}

// ---- the v3_fast() versions of the three above (corners_pose_fast.hpp): the same candidates in the same order, the
// same strict pick. SQPNP and the from-scratch ITERATIVE are still OpenCV's own calls -- the latter because its
// initialisation (findHomography on PCA-aligned object points) decides which minimum a far or junk subset ends in: a
// fixed-size DLT seed there moved the leave-one-out pose to another minimum on 7 of 3432 fits of 0127/0135/0200 (better
// on 3, worse on 4), OpenCV's seed on none. The seeded ITERATIVE and every polish pass are the fixed-size LM.
struct FastPts {
    double obj[8][3], uv[8][2];
    int n = 0;
};
inline bool fast_pts(const std::vector<cv::Point3d>& obj, const Pts2d& pts, FastPts& F) {
    if (obj.size() != pts.size() || obj.size() < 4 || obj.size() > 8) return false;
    F.n = static_cast<int>(obj.size());
    for (int i = 0; i < F.n; i++) {
        F.obj[i][0] = obj[static_cast<size_t>(i)].x;
        F.obj[i][1] = obj[static_cast<size_t>(i)].y;
        F.obj[i][2] = obj[static_cast<size_t>(i)].z;
        F.uv[i][0] = pts[static_cast<size_t>(i)].x;
        F.uv[i][1] = pts[static_cast<size_t>(i)].y;
    }
    return true;
}

inline PointsFit fast_fit(const fastsq::CamModel& m, const FastPts& F, const double rv[3], const double tv[3]) {
    double pr[8][2];
    fastsq::project(m, F.obj, F.n, rv, tv, pr);
    PointsFit f;
    f.rvec = cv::Vec3d(rv[0], rv[1], rv[2]);
    f.tvec = cv::Vec3d(tv[0], tv[1], tv[2]);
    f.resid.resize(static_cast<size_t>(F.n));
    for (int i = 0; i < F.n; i++) f.resid[static_cast<size_t>(i)] = npc::norm2(pr[i][0] - F.uv[i][0], pr[i][1] - F.uv[i][1]);
    f.mx = np_max(f.resid);
    return f;
}

std::optional<PointsFit> solve_points_fast(const fastsq::CamModel& m, const std::vector<cv::Point3d>& obj,
                                           const Pts2d& pts, const Cam& cam, const SubsetSolution* init, Scratch& S) {
    FastPts F;
    if (!fast_pts(obj, pts, F)) return solve_points_impl(obj, pts, cam, init, S);
    // py: (SQPNP, None), (ITERATIVE, init), (ITERATIVE, None) -- the last only once (solve_points_impl)
    double cr[3][3], ct[3][3];
    int nc = 0;
    {
        cv::Mat rvm, tvm;
        bool ok = false;
        try {
            pc_add(PC_SOLVEPNP, 1);
            ok = cv::solvePnP(obj, pts, cam.K, cam.dist, rvm, tvm, false, cv::SOLVEPNP_SQPNP);
        } catch (const cv::Exception&) {
            ok = false;
        }
        if (ok) {
            const cv::Vec3d rv = as_vec3(rvm), tv = as_vec3(tvm);
            for (int i = 0; i < 3; i++) {
                cr[nc][i] = rv[i];
                ct[nc][i] = tv[i];
            }
            nc++;
        }
    }
    if (init != nullptr) {
        double r[3] = {init->rvec[0], init->rvec[1], init->rvec[2]}, t[3] = {init->tvec[0], init->tvec[1], init->tvec[2]};
        pc_add(PC_SOLVEPNP, 1);
        if (fastsq::lm_refine(m, F.obj, F.uv, F.n, r, t)) {
            for (int i = 0; i < 3; i++) {
                cr[nc][i] = r[i];
                ct[nc][i] = t[i];
            }
            nc++;
        }
    }
    {
        double r[3], t[3];
        cv::Mat rvm, tvm;
        bool ok = false;
        try {
            pc_add(PC_SOLVEPNP, 1);
            ok = cv::solvePnP(obj, pts, cam.K, cam.dist, rvm, tvm, false, cv::SOLVEPNP_ITERATIVE);
        } catch (const cv::Exception&) {
            ok = false;
        }
        if (ok) {
            const cv::Vec3d rv = as_vec3(rvm), tv = as_vec3(tvm);
            for (int i = 0; i < 3; i++) {
                r[i] = rv[i];
                t[i] = tv[i];
            }
        }
        if (ok) {
            for (int i = 0; i < 3; i++) {
                cr[nc][i] = r[i];
                ct[nc][i] = t[i];
            }
            nc++;
        }
    }
    std::optional<PointsFit> best;
    for (int c = 0; c < nc; c++) {
        double* rv = cr[c];
        double* tv = ct[c];
        if (!(std::isfinite(rv[0]) && std::isfinite(rv[1]) && std::isfinite(rv[2]) && std::isfinite(tv[0]) &&
              std::isfinite(tv[1]) && std::isfinite(tv[2])))
            continue;
        pc_add(PC_SOLVEPNP, fastsq::polish(m, F.obj, F.uv, F.n, rv, tv, 4));
        PointsFit f = fast_fit(m, F, rv, tv);
        if (!std::isfinite(f.mx)) continue;
        if (!best || f.mx < best->mx) best = std::move(f);
    }
    return best;
}

std::optional<PointsFit> solve_points_cheap_fast(const fastsq::CamModel& m, const std::vector<cv::Point3d>& obj,
                                                 const Pts2d& pts, const Cam& cam, const SubsetSolution* init,
                                                 Scratch& S) {
    if (init == nullptr) return solve_points_fast(m, obj, pts, cam, init, S);
    FastPts F;
    if (!fast_pts(obj, pts, F)) return solve_points_cheap(obj, pts, cam, init, S);
    double r[3] = {init->rvec[0], init->rvec[1], init->rvec[2]}, t[3] = {init->tvec[0], init->tvec[1], init->tvec[2]};
    pc_add(PC_SOLVEPNP, 1);
    if (!fastsq::lm_refine(m, F.obj, F.uv, F.n, r, t)) return std::nullopt;
    if (!(std::isfinite(r[0]) && std::isfinite(r[1]) && std::isfinite(r[2]) && std::isfinite(t[0]) &&
          std::isfinite(t[1]) && std::isfinite(t[2])))
        return std::nullopt;
    pc_add(PC_SOLVEPNP, fastsq::polish(m, F.obj, F.uv, F.n, r, t, 1));   // ONE pass, not up to four
    PointsFit f = fast_fit(m, F, r, t);
    if (!std::isfinite(f.mx)) return std::nullopt;
    return f;
}

// _make_solution on the fast path: fastsq::make_solution plus the mask8 handling of make_solution_impl
SubsetSolution make_solution_fast(const fastsq::CamModel& m, const std::vector<cv::Point3d>& obj, const Pts2d& uv,
                                  const cv::Vec3d& rvec, const cv::Vec3d& tvec, const Cam& cam,
                                  const std::array<bool, 8>* mask8, Scratch& S) {
    FastPts F;
    if (!fast_pts(obj, uv, F)) return make_solution_impl(obj, uv, rvec, tvec, cam, mask8, S);
    const double r[3] = {rvec[0], rvec[1], rvec[2]}, t[3] = {tvec[0], tvec[1], tvec[2]};
    SubsetSolution s = fastsq::make_solution(m, F.obj, F.uv, F.n, r, t);
    std::array<bool, 8> msk{};
    if (mask8 != nullptr) msk = *mask8;
    int cnt = 0;
    for (int i = 0; i < 8; i++)
        if (msk[i]) cnt++;
    if (cnt > 0 && cnt == F.n) {
        double pr[8][2];
        fastsq::project(m, F.obj, F.n, r, t, pr);
        int j = 0;
        for (int i = 0; i < 8; i++)
            if (msk[i]) {
                s.residuals_px[i] = npc::norm2(pr[j][0] - F.uv[j][0], pr[j][1] - F.uv[j][1]);
                j++;
            }
    }
    s.used_mask = msk;
    return s;
}

}  // namespace

// ==========================================================================
// Object models (py :213-230; geometry.py:112 and :135)
// ==========================================================================

std::vector<cv::Point3d> obj_square(double size_m) {
    const double h = size_m / 2.0;                  // py: float(size_m) / 2.0
    // py: TL, TR, BR, BL, +Y up, +Z toward the camera -- SOLVEPNP_IPPE_SQUARE's order
    return std::vector<cv::Point3d>{cv::Point3d(-h, +h, 0.0), cv::Point3d(+h, +h, 0.0),
                                    cv::Point3d(+h, -h, 0.0), cv::Point3d(-h, -h, 0.0)};
}

std::vector<cv::Point3d> obj_gate8(double inner_m, double outer_m) {
    // py: np.vstack([_obj_square(inner_m), _obj_square(outer_m)]) -- INNER FIRST (D-01)
    const std::vector<cv::Point3d> a = obj_square(inner_m), b = obj_square(outer_m);
    std::vector<cv::Point3d> out;
    out.reserve(8);
    out.insert(out.end(), a.begin(), a.end());
    out.insert(out.end(), b.begin(), b.end());
    return out;
}

// ==========================================================================
// Projection, residuals, polish, solution (py :195-285)
// ==========================================================================

void project(const std::vector<cv::Point3d>& obj, const cv::Vec3d& rvec, const cv::Vec3d& tvec,
             const Cam& cam, Pts2d& out) {
    project_into(obj, rvec, tvec, cam, out);
}

void residuals(const std::vector<cv::Point3d>& obj, const Pts2d& uv, const cv::Vec3d& rvec,
               const cv::Vec3d& tvec, const Cam& cam, std::vector<double>& out) {
    Pts2d proj;
    residuals_into(obj, uv, rvec, tvec, cam, proj, out);
}

void polish(const std::vector<cv::Point3d>& obj, const Pts2d& uv, cv::Vec3d& rvec,
            cv::Vec3d& tvec, const Cam& cam, int max_passes) {
    Scratch S;
    polish_impl(obj, uv, rvec, tvec, cam, max_passes, S);
}

SubsetSolution make_solution(const std::vector<cv::Point3d>& obj, const Pts2d& uv,
                             const cv::Vec3d& rvec, const cv::Vec3d& tvec, const Cam& cam,
                             const std::array<bool, 8>* mask8) {
    Scratch S;
    return make_solution_impl(obj, uv, rvec, tvec, cam, mask8, S);
}

// ==========================================================================
// py _solve_square (py :286-328)
// ==========================================================================

namespace {

// the OpenCV reference: py _solve_square operation for operation
std::vector<SubsetSolution> solve_square_ref(const cv::Point2d uv4[4], double size_m, const Cam& cam,
                                             double fallback_px) {
    std::vector<SubsetSolution> sols;
    const std::vector<cv::Point3d> obj = obj_square(size_m);
    Pts2d uv(4);
    for (int i = 0; i < 4; i++) uv[i] = uv4[i];
    for (int i = 0; i < 4; i++)                     // py: if not np.all(np.isfinite(uv)): return []
        if (!(std::isfinite(uv[i].x) && std::isfinite(uv[i].y))) return sols;

    Scratch S;
    std::vector<cv::Mat> rvecs, tvecs;
    cv::Mat errs;                                   // the py's `_e`, requested and unused
    int ok = 0;                                     // the number of solutions: the py's `ok`
    try {
        ProfTimer _pt(PV_SQ_IPPE);
        pc_add(PC_IPPE, 1);
        ok = cv::solvePnPGeneric(obj, uv, cam.K, cam.dist, rvecs, tvecs, false,
                                 cv::SOLVEPNP_IPPE_SQUARE, cv::noArray(), cv::noArray(), errs);
    } catch (const cv::Exception&) {
        return sols;                                // py: except cv2.error: return []
    }
    if (ok && !rvecs.empty()) {
        const size_t n = std::min(rvecs.size(), tvecs.size());   // py: zip(rvecs, tvecs)
        sols.reserve(n + 1);
        for (size_t k = 0; k < n; k++) {
            cv::Vec3d rv = as_vec3(rvecs[k]), tv = as_vec3(tvecs[k]);
            {
                ProfTimer _pp(PV_SQ_POLISH);
                const double c0 = pcount[PC_SOLVEPNP];
                polish_impl(obj, uv, rv, tv, cam, 4, S);
                pc_add(PC_SQ_POLISHPASS, pcount[PC_SOLVEPNP] - c0);
            }
            ProfTimer _pm(PV_SQ_MKSOL);
            const SubsetSolution s = make_solution_impl(obj, uv, rv, tv, cam, nullptr, S);
            if (std::isfinite(s.reproj_max_px)) sols.push_back(s);   // BOTH twins kept (D-22)
        }
    }
    // py: sols.sort(key=lambda s: s.reproj_max_px) -- list.sort is STABLE
    std::stable_sort(sols.begin(), sols.end(),
                     [](const SubsetSolution& a, const SubsetSolution& b) {
                         return a.reproj_max_px < b.reproj_max_px;
                     });

    // D-38: at EXACTLY fronto-parallel the IPPE rotation extraction is singular. One
    // from-scratch DLT-seeded ITERATIVE solve is ADDED (never substituted) as a third
    // candidate when the twins did not come back under fallback_px.
    if (sols.empty() || sols[0].reproj_max_px > fallback_px) {
        ProfTimer _pf(PV_SQ_FALLBACK);
        pc_add(PC_SQ_FALLBACK, 1);
        cv::Mat rvm, tvm;
        bool ok2 = false;
        try {
            pc_add(PC_SOLVEPNP, 1);
            ok2 = cv::solvePnP(obj, uv, cam.K, cam.dist, rvm, tvm, false, cv::SOLVEPNP_ITERATIVE);
        } catch (const cv::Exception&) {
            ok2 = false;                            // py: except cv2.error: ok = False
        }
        if (ok2) {
            cv::Vec3d rv = as_vec3(rvm), tv = as_vec3(tvm);
            polish_impl(obj, uv, rv, tv, cam, 4, S);
            const SubsetSolution s = make_solution_impl(obj, uv, rv, tv, cam, nullptr, S);
            if (std::isfinite(s.reproj_max_px) &&
                (sols.empty() || s.reproj_max_px < sols[0].reproj_max_px)) {
                sols.push_back(s);
                std::stable_sort(sols.begin(), sols.end(),
                                 [](const SubsetSolution& a, const SubsetSolution& b) {
                                     return a.reproj_max_px < b.reproj_max_px;
                                 });
            }
        }
    }
    return sols;
}

// --sq-check (set_square_check): the reference beside every v3_fast() solve
std::atomic<bool> g_sq_check{false};
std::mutex g_sq_mu;
std::vector<SolveCheck> g_sq_recs;

}  // namespace

void set_square_check(bool on) { g_sq_check.store(on); }
bool square_check() { return g_sq_check.load(std::memory_order_relaxed); }
void add_solve_check(SolveCheck&& c) {
    std::lock_guard<std::mutex> lk(g_sq_mu);
    g_sq_recs.push_back(std::move(c));
}
std::vector<SolveCheck> take_square_checks() {
    std::lock_guard<std::mutex> lk(g_sq_mu);
    std::vector<SolveCheck> out;
    out.swap(g_sq_recs);
    return out;
}

std::vector<SubsetSolution> solve_square(const cv::Point2d uv4[4], double size_m, const Cam& cam,
                                         double fallback_px) {
    pc_add(PC_SOLVESQ, 1);
    if (!v3_fast_solve()) return solve_square_ref(uv4, size_m, cam, fallback_px);
    // v3_fast(): the fixed-size solve (corners_pose_fast.hpp), not bit-identical
    std::vector<SubsetSolution> sols;
    if (!fastsq::solve_square(uv4, size_m, cam, fallback_px, sols))
        return solve_square_ref(uv4, size_m, cam, fallback_px);
    if (square_check()) {
        SolveCheck c;
        c.kind = 0;
        c.ref = solve_square_ref(uv4, size_m, cam, fallback_px);
        c.fast = sols;
        add_solve_check(std::move(c));
    }
    return sols;
}

// ==========================================================================
// py _has_general_position_quad (py :329-351)
// ==========================================================================

bool has_general_position_quad(const std::vector<cv::Point3d>& obj, double tol) {
    const int n = static_cast<int>(obj.size());
    if (n < 4) return false;                        // py: if p.shape[0] < 4: return False

    // py: scale = max(1e-12, float(np.max(np.abs(p)))) over the (n, 2) xy block.
    // np.max propagates NaN, and Python's max(1e-12, nan) then returns 1e-12.
    double amax = std::fabs(obj[0].x);
    for (int i = 0; i < n; i++) {
        const double c[2] = {std::fabs(obj[i].x), std::fabs(obj[i].y)};
        for (int j = 0; j < 2; j++) {
            if (std::isnan(amax) || std::isnan(c[j])) amax = kNaN;
            else if (c[j] > amax) amax = c[j];
        }
    }
    const double scale = (amax > 1e-12) ? amax : 1e-12;
    const double eps = tol * scale * scale;

    if (n <= 8) {
        // The eight-corner object and its subsets: cache the <=56 triangle areas, which the
        // <=70 quads read many times over. The expression is the py one, term for term.
        double cache[8][8][8];
        for (int a = 0; a < n; a++)
            for (int b = a + 1; b < n; b++)
                for (int c = b + 1; c < n; c++)
                    cache[a][b][c] = tri_area2(obj[a], obj[b], obj[c]);
        return scan_quads(n, eps, [&cache](int a, int b, int c) { return cache[a][b][c]; });
    }
    return scan_quads(n, eps,
                      [&obj](int a, int b, int c) { return tri_area2(obj[a], obj[b], obj[c]); });
}

// ==========================================================================
// py _solve_points (py :352-388)
// ==========================================================================

std::optional<PointsFit> solve_points(const std::vector<cv::Point3d>& obj, const Pts2d& pts,
                                      const Cam& cam, const SubsetSolution* init) {
    Scratch S;
    fastsq::CamModel fm;
    if (v3_fast_solve() && fastsq::cam_model(cam, fm)) return solve_points_fast(fm, obj, pts, cam, init, S);
    return solve_points_impl(obj, pts, cam, init, S);
}

// ==========================================================================
// py _leave_one_out (py :389-452, D-48/D-97)
// ==========================================================================

namespace {

// `fm` null: the OpenCV reference; else the v3_fast() solves (corners_pose_fast.hpp) on that camera model
std::pair<std::optional<SubsetSolution>, std::vector<int>>
leave_one_out_impl(const std::array<cv::Point2f, 8>& uv8, const std::array<bool, 8>& mask8,
                   const CornerConfig& cfg, const Cam& cam, const SpeedConfig& speed,
                   const SubsetSolution* init, int min_points, const fastsq::CamModel* fm) {
    std::vector<int> demoted;

    // py: uv = np.asarray(uv8, np.float64); m = mask8 & np.all(np.isfinite(uv), axis=1)
    cv::Point2d uv[8];
    std::vector<int> active;
    active.reserve(8);
    for (int i = 0; i < 8; i++) {
        uv[i] = cv::Point2d(static_cast<double>(uv8[i].x), static_cast<double>(uv8[i].y));
        if (mask8[i] && std::isfinite(uv[i].x) && std::isfinite(uv[i].y)) active.push_back(i);
    }
    if (static_cast<int>(active.size()) < min_points) return {std::nullopt, demoted};

    const std::vector<cv::Point3d> obj8 = obj_gate8(cfg.inner_m, cfg.outer_m);

    // Gathered once and refilled in place: the loop below never re-allocates these.
    std::vector<cv::Point3d> obj_a, obj_t;
    Pts2d uv_a, uv_t;
    obj_a.reserve(8);
    obj_t.reserve(8);
    uv_a.reserve(8);
    uv_t.reserve(8);
    auto gather = [&obj8, &uv](const std::vector<int>& idx, std::vector<cv::Point3d>& o,
                               Pts2d& u) {
        o.clear();
        u.clear();
        for (size_t q = 0; q < idx.size(); q++) {
            o.push_back(obj8[static_cast<size_t>(idx[q])]);
            u.push_back(uv[idx[q]]);
        }
    };

    gather(active, obj_a, uv_a);
    // py: a set with no four points in general position is refused, never guessed at
    if (!has_general_position_quad(obj_a)) return {std::nullopt, demoted};

    Scratch S;
    const std::optional<PointsFit> first = fm ? solve_points_fast(*fm, obj_a, uv_a, cam, init, S)
                                              : solve_points_impl(obj_a, uv_a, cam, init, S);
    if (!first) return {std::nullopt, demoted};
    cv::Vec3d rv = first->rvec, tv = first->tvec;
    std::vector<double> resid;
    resid.reserve(8);
    resid = first->resid;

    const double thr = cfg.demote_reproj_px;        // py: float(cfg.demote_reproj_px)
    std::vector<int> trial;
    trial.reserve(8);

    // py: while float(resid.max()) > thr and len(active) > int(min_points)
    // APPROXIMATION (SpeedConfig::demote_max_rounds > 0): stop after that many rounds. The
    // Python's own bound is |active| - min_points <= 4; a lower cap leaves the worst point
    // of a junk blob in the fit (and undemoted) instead of paying another |active| trials.
    int rounds = 0;
    while (np_max(resid) > thr && static_cast<int>(active.size()) > min_points) {
        if (speed.demote_max_rounds > 0 && rounds >= speed.demote_max_rounds) break;
        rounds++;
        bool have_pick = false;
        double pick_mx = 0.0;
        int pick_j = -1;
        PointsFit pick_fit;
        gather(active, obj_a, uv_a);
        // py: seed = _make_solution(obj8[active], uv[active], rv, tv, K, dist)  (mask8=None)
        const SubsetSolution seed = fm ? make_solution_fast(*fm, obj_a, uv_a, rv, tv, cam, nullptr, S)
                                       : make_solution_impl(obj_a, uv_a, rv, tv, cam, nullptr, S);
        for (size_t j = 0; j < active.size(); j++) {
            // py: trial = active[:j] + active[j + 1:]
            trial.clear();
            for (size_t q = 0; q < active.size(); q++)
                if (q != j) trial.push_back(active[q]);
            gather(trial, obj_t, uv_t);
            if (!has_general_position_quad(obj_t)) continue;
            const std::optional<PointsFit> r =
                fm ? (speed.demote_cheap_trials ? solve_points_cheap_fast(*fm, obj_t, uv_t, cam, &seed, S)
                                                : solve_points_fast(*fm, obj_t, uv_t, cam, &seed, S))
                   : (speed.demote_cheap_trials ? solve_points_cheap(obj_t, uv_t, cam, &seed, S)
                                                : solve_points_impl(obj_t, uv_t, cam, &seed, S));
            if (!r) continue;
            // py: if pick is None or r[0] < pick[0] -- strict, so the FIRST minimum wins
            if (!have_pick || r->mx < pick_mx) {
                have_pick = true;
                pick_mx = r->mx;
                pick_j = static_cast<int>(j);
                pick_fit = *r;
            }
        }
        if (!have_pick) break;
        rv = pick_fit.rvec;
        tv = pick_fit.tvec;
        resid = pick_fit.resid;                     // indexed by the POPPED active list below
        demoted.push_back(active[static_cast<size_t>(pick_j)]);
        active.erase(active.begin() + pick_j);      // py: active.pop(j)
    }

    // py: for j, k in enumerate(active): if resid[j] > thr: demoted.append(k)
    for (size_t j = 0; j < active.size() && j < resid.size(); j++)
        if (resid[j] > thr) demoted.push_back(active[j]);

    std::array<bool, 8> m2{};                       // py: m2 = np.zeros(8, bool); m2[active] = True
    for (size_t q = 0; q < active.size(); q++) m2[static_cast<size_t>(active[q])] = true;
    gather(active, obj_a, uv_a);
    const SubsetSolution sol = fm ? make_solution_fast(*fm, obj_a, uv_a, rv, tv, cam, &m2, S)
                                  : make_solution_impl(obj_a, uv_a, rv, tv, cam, &m2, S);

    // py: sorted(set(demoted)) -- dedup, then ascending
    std::sort(demoted.begin(), demoted.end());
    demoted.erase(std::unique(demoted.begin(), demoted.end()), demoted.end());
    return {sol, demoted};
}

}  // namespace

std::pair<std::optional<SubsetSolution>, std::vector<int>>
leave_one_out(const std::array<cv::Point2f, 8>& uv8, const std::array<bool, 8>& mask8,
              const CornerConfig& cfg, const Cam& cam, const SpeedConfig& speed,
              const SubsetSolution* init, int min_points) {
    if (!v3_fast_solve()) return leave_one_out_impl(uv8, mask8, cfg, cam, speed, init, min_points, nullptr);
    // v3_fast(): the fixed-size LM (corners_pose_fast.hpp), not bit-identical
    fastsq::CamModel fm;
    if (!fastsq::cam_model(cam, fm)) return leave_one_out_impl(uv8, mask8, cfg, cam, speed, init, min_points, nullptr);
    std::pair<std::optional<SubsetSolution>, std::vector<int>> out =
        leave_one_out_impl(uv8, mask8, cfg, cam, speed, init, min_points, &fm);
    if (square_check()) {
        std::pair<std::optional<SubsetSolution>, std::vector<int>> ref =
            leave_one_out_impl(uv8, mask8, cfg, cam, speed, init, min_points, nullptr);
        SolveCheck c;
        c.kind = 1;
        if (ref.first) c.ref.push_back(*ref.first);
        if (out.first) c.fast.push_back(*out.first);
        c.dem_ref = ref.second;
        c.dem_fast = out.second;
        add_solve_check(std::move(c));
    }
    return out;
}

// ==========================================================================
// py _pick_twin (py :1435-1464)
// ==========================================================================

std::pair<std::optional<SubsetSolution>, std::string>
pick_twin(const std::vector<SubsetSolution>& sols, const std::array<cv::Point2f, 8>& other_uv,
          const int other_slots[4], const std::vector<cv::Point3d>& obj_other, const Cam& cam) {
    if (sols.empty()) return {std::nullopt, std::string("none")};

    // py: have = [(s, k) for k, s in enumerate(other_slots) if np.all(np.isfinite(other_uv[s]))]
    int have_s[4] = {0, 0, 0, 0}, have_k[4] = {0, 0, 0, 0};
    int nh = 0;
    for (int k = 0; k < 4; k++) {
        const int s = other_slots[k];
        if (s < 0 || s > 7) continue;
        if (std::isfinite(other_uv[s].x) && std::isfinite(other_uv[s].y)) {
            have_s[nh] = s;
            have_k[nh] = k;
            nh++;
        }
    }

    if (nh > 0) {
        // The other square's measured corners settle the two-fold ambiguity (D-22).
        const SubsetSolution* best = nullptr;
        double berr = kInf;
        Pts2d proj;
        proj.reserve(obj_other.size());
        double errs[4] = {0.0, 0.0, 0.0, 0.0};
        for (size_t i = 0; i < sols.size(); i++) {
            const SubsetSolution& sol = sols[i];
            project_into(obj_other, sol.rvec, sol.tvec, cam, proj);
            int used = 0;
            for (int q = 0; q < nh; q++) {
                if (static_cast<size_t>(have_k[q]) >= proj.size()) continue;
                const cv::Point2d& p = proj[static_cast<size_t>(have_k[q])];
                // py: np.linalg.norm(proj[k] - other_uv[s]) -- the float32 uv upcast to float64
                errs[used++] = npc::norm2(p.x - static_cast<double>(other_uv[have_s[q]].x),
                                          p.y - static_cast<double>(other_uv[have_s[q]].y));
            }
            // py: err = float(np.mean([...])) -- numpy's pairwise mean
            const double err = npc::np_mean(errs, static_cast<std::ptrdiff_t>(used));
            if (err < berr) {                       // a NaN never wins, as in the py
                best = &sol;
                berr = err;
            }
        }
        const std::string why = fmt("agrees with %d measured corner(s) at %.2f px", nh, berr);
        if (best == nullptr) return {std::nullopt, why};
        return {*best, why};
    }

    // py: otherwise the lower-residual pose wins, with facing > 0 breaking a near-tie
    const SubsetSolution* best = &sols[0];
    const double lim = 1.5 * std::max(1e-6, sols[0].reproj_max_px);
    for (size_t i = 0; i < sols.size(); i++) {
        if (sols[i].facing > 0 && sols[i].reproj_max_px < lim) {
            best = &sols[i];
            break;
        }
    }
    return {*best, fmt("lowest residual %.2f px", best->reproj_max_px)};
}

// ==========================================================================
// py _relabel (py :1855-1869)
// ==========================================================================

std::optional<SubsetSolution> relabel(const std::optional<SubsetSolution>& sol,
                                      const std::array<bool, 8>& present) {
    if (!sol) return std::nullopt;                  // py: if sol is None: return None
    SubsetSolution out = *sol;                      // rvec/tvec/R/normal/range/reproj/rms/facing
    const std::array<bool, 8> m = present;          // py: np.asarray(present, bool).reshape(8).copy()
    int cnt = 0;
    for (int i = 0; i < 8; i++)
        if (m[i]) cnt++;
    // py: finite = sol.residuals_px[np.isfinite(sol.residuals_px)] -- the source order kept
    double fin_vals[8] = {0};
    int nf = 0;
    for (int i = 0; i < 8; i++)
        if (std::isfinite(sol->residuals_px[i])) fin_vals[nf++] = sol->residuals_px[i];
    out.residuals_px.fill(kNaN);                    // py: res8 = np.full(8, np.nan)
    if (nf == cnt) {                                // py: if len(finite) == int(m.sum())
        int j = 0;
        for (int i = 0; i < 8; i++)
            if (m[i]) out.residuals_px[i] = fin_vals[j++];
    }
    out.n_pts = cnt;
    out.used_mask = m;
    return out;
}


// ==========================================================================
// DET_V3_GRAVITY_POSE: py gate_gravity_pose.gravity_solution, the same sums in the same order.
// ==========================================================================

namespace {

constexpr int G_N_SCAN = 180;
constexpr int G_GOLDEN_ITERS = 40;
constexpr double G_AMBIG_RATIO = 2.0;
constexpr double G_COLLINEAR_TOL = 1e-3;
const double G_PI = 3.141592653589793;     // py math.pi

struct V3 {
    double x, y, z;
};

inline double g_norm3(const V3& v) { return std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z); }
inline V3 g_cross(const V3& a, const V3& b) {
    return V3{a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

// py _solve3: Cramer rule in a fixed order
bool g_solve3(const double A[3][3], const double b[3], double x[3]) {
    const double det = A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1])
                       - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0])
                       + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
    if (!(std::fabs(det) > 1e-18)) return false;
    x[0] = (b[0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1])
            - A[0][1] * (b[1] * A[2][2] - A[1][2] * b[2])
            + A[0][2] * (b[1] * A[2][1] - A[1][1] * b[2])) / det;
    x[1] = (A[0][0] * (b[1] * A[2][2] - A[1][2] * b[2])
            - b[0] * (A[1][0] * A[2][2] - A[1][2] * A[2][0])
            + A[0][2] * (A[1][0] * b[2] - b[1] * A[2][0])) / det;
    x[2] = (A[0][0] * (A[1][1] * b[2] - b[1] * A[2][1])
            - A[0][1] * (A[1][0] * b[2] - b[1] * A[2][0])
            + b[0] * (A[1][0] * A[2][1] - A[1][1] * A[2][0])) / det;
    return true;
}

void g_basis(const V3& u, V3& e1, V3& e2) {
    V3 ref{0.0, 0.0, 1.0};
    V3 c = g_cross(u, ref);
    double n = g_norm3(c);
    if (n < 1e-6) {
        ref = V3{1.0, 0.0, 0.0};
        c = g_cross(u, ref);
        n = g_norm3(c);
    }
    e1 = V3{c.x / n, c.y / n, c.z / n};
    e2 = g_cross(u, e1);
}

void g_rotation(double psi, const V3& up, const V3& e1, const V3& e2, V3& X, V3& Y, V3& Z) {
    const double c = std::cos(psi), s = std::sin(psi);
    X = V3{c * e1.x + s * e2.x, c * e1.y + s * e2.y, c * e1.z + s * e2.z};
    Y = up;
    Z = g_cross(X, up);
}

// py _objective: f (inf, ok = false when a corner would be behind the camera), t
double g_objective(double psi, const V3& up, const V3& e1, const V3& e2, const std::vector<std::array<double, 2>>& P,
                   const std::vector<V3>& rays, double t[3], bool& ok) {
    V3 X, Y, Z;
    g_rotation(psi, up, e1, e2, X, Y, Z);
    const size_t n = P.size();
    double A[3][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
    double b[3] = {0.0, 0.0, 0.0};
    std::vector<V3> RP(n);
    for (size_t k = 0; k < n; k++) {
        const double px = P[k][0], py = P[k][1];
        const V3 q{px * X.x + py * Y.x, px * X.y + py * Y.y, px * X.z + py * Y.z};
        RP[k] = q;
        const double r[3] = {rays[k].x, rays[k].y, rays[k].z};
        const double qq[3] = {q.x, q.y, q.z};
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) {
                const double m = (i == j ? 1.0 : 0.0) - r[i] * r[j];
                A[i][j] += m;
                b[i] -= m * qq[j];
            }
    }
    ok = g_solve3(A, b, t);
    if (!ok) return std::numeric_limits<double>::infinity();
    double f = 0.0;
    for (size_t k = 0; k < n; k++) {
        const V3& r = rays[k];
        const double wx = RP[k].x + t[0], wy = RP[k].y + t[1], wz = RP[k].z + t[2];
        const double d = wx * r.x + wy * r.y + wz * r.z;
        if (!(d > 0.0)) {
            ok = false;
            return std::numeric_limits<double>::infinity();
        }
        const double ww = wx * wx + wy * wy + wz * wz;
        f += (ww - d * d) / ww;
    }
    return f;
}

// py `a % b` for floats (the result takes the divisor's sign)
inline double py_fmod(double a, double b) {
    double r = std::fmod(a, b);
    if (r != 0.0 && ((r < 0.0) != (b < 0.0))) r += b;
    return r;
}

bool g_collinear(const std::vector<std::array<double, 2>>& P) {
    const double n = static_cast<double>(P.size());
    double sx = 0.0, sy = 0.0;
    for (const auto& p : P) sx += p[0];
    for (const auto& p : P) sy += p[1];
    const double mx = sx / n, my = sy / n;
    double sxx = 0.0, syy = 0.0, sxy = 0.0;
    for (const auto& p : P) sxx += (p[0] - mx) * (p[0] - mx);
    for (const auto& p : P) syy += (p[1] - my) * (p[1] - my);
    for (const auto& p : P) sxy += (p[0] - mx) * (p[1] - my);
    const double tr = sxx + syy, det = sxx * syy - sxy * sxy;
    const double disc = std::max(0.0, tr * tr / 4.0 - det);
    const double lam_min = tr / 2.0 - std::sqrt(disc);
    const double mt = tr > 1e-12 ? tr : 1e-12;
    return !(lam_min > G_COLLINEAR_TOL * G_COLLINEAR_TOL * mt);
}

}  // namespace

std::optional<SubsetSolution> gravity_pose(const std::array<cv::Point2f, 8>& uv8, const std::array<bool, 8>& mask8,
                                           double inner_m, double outer_m, const Cam& cam, const double down_cv[3]) {
    std::vector<int> idx;
    for (int k = 0; k < 8; k++)
        if (mask8[static_cast<size_t>(k)] && std::isfinite(uv8[static_cast<size_t>(k)].x) &&
            std::isfinite(uv8[static_cast<size_t>(k)].y))
            idx.push_back(k);
    if (idx.size() < 3) return std::nullopt;
    const double hi = 0.5 * inner_m, ho = 0.5 * outer_m;
    static const double sq[4][2] = {{-1.0, 1.0}, {1.0, 1.0}, {1.0, -1.0}, {-1.0, -1.0}};
    std::vector<std::array<double, 2>> P;
    for (int k : idx) {
        const double h = k < 4 ? hi : ho;
        P.push_back({sq[k % 4][0] * h, sq[k % 4][1] * h});
    }
    if (P.size() < 3 || g_collinear(P)) return std::nullopt;
    std::vector<cv::Point2d> uvd;
    for (int k : idx)
        uvd.emplace_back(static_cast<double>(uv8[static_cast<size_t>(k)].x), static_cast<double>(uv8[static_cast<size_t>(k)].y));
    std::vector<cv::Point2d> nrm;
    cv::undistortPoints(uvd, nrm, cam.K, cam.dist);
    std::vector<V3> rays;
    for (const auto& p : nrm) {
        V3 r{p.x, p.y, 1.0};
        const double m = g_norm3(r);
        rays.push_back(V3{r.x / m, r.y / m, r.z / m});
    }
    V3 up{-down_cv[0], -down_cv[1], -down_cv[2]};
    {
        const double m = g_norm3(up);
        up = V3{up.x / m, up.y / m, up.z / m};
    }
    V3 e1, e2;
    g_basis(up, e1, e2);
    const double step = 2.0 * G_PI / G_N_SCAN;
    std::vector<double> fs(G_N_SCAN);
    double tt[3];
    bool ok = false;
    for (int i = 0; i < G_N_SCAN; i++) fs[static_cast<size_t>(i)] = g_objective(i * step, up, e1, e2, P, rays, tt, ok);
    std::vector<std::pair<double, int>> mins;
    for (int i = 0; i < G_N_SCAN; i++) {
        const double a = fs[static_cast<size_t>((i + G_N_SCAN - 1) % G_N_SCAN)], b = fs[static_cast<size_t>(i)],
                     c = fs[static_cast<size_t>((i + 1) % G_N_SCAN)];
        if (std::isfinite(b) && b <= a && b <= c) mins.emplace_back(b, i);
    }
    if (mins.empty()) return std::nullopt;
    std::sort(mins.begin(), mins.end());
    const int best_i = mins[0].second;

    auto refine = [&](int i, double& psi_out, double t_out[3], double& f_out) {
        double lo = (i - 1) * step, hi2 = (i + 1) * step;
        const double gr = (std::sqrt(5.0) - 1.0) / 2.0;
        double x1 = hi2 - gr * (hi2 - lo), x2 = lo + gr * (hi2 - lo);
        double t1[3], t2[3];
        bool o1 = false, o2 = false;
        double f1 = g_objective(x1, up, e1, e2, P, rays, t1, o1);
        double f2 = g_objective(x2, up, e1, e2, P, rays, t2, o2);
        for (int it = 0; it < G_GOLDEN_ITERS; it++) {
            if (f1 <= f2) {
                hi2 = x2;
                x2 = x1;
                f2 = f1;
                x1 = hi2 - gr * (hi2 - lo);
                f1 = g_objective(x1, up, e1, e2, P, rays, t1, o1);
            } else {
                lo = x1;
                x1 = x2;
                f1 = f2;
                x2 = lo + gr * (hi2 - lo);
                f2 = g_objective(x2, up, e1, e2, P, rays, t2, o2);
            }
        }
        psi_out = 0.5 * (lo + hi2);
        bool o = false;
        f_out = g_objective(psi_out, up, e1, e2, P, rays, t_out, o);
        return o;
    };

    double psi = 0.0, t[3] = {0.0, 0.0, 0.0}, f = 0.0;
    if (!refine(best_i, psi, t, f) || !std::isfinite(f)) return std::nullopt;
    const double ambig_sep = 10.0 * G_PI / 180.0;       // py math.radians(10.0)
    for (size_t m = 1; m < mins.size(); m++) {
        const int im = mins[m].second;
        const double d = std::fabs(py_fmod((im - best_i + G_N_SCAN / 2.0), static_cast<double>(G_N_SCAN)) - G_N_SCAN / 2.0) * step;
        if (d >= ambig_sep) {
            double p2 = 0.0, t2[3] = {0.0, 0.0, 0.0}, f2 = 0.0;
            refine(im, p2, t2, f2);
            if (std::isfinite(f2) && f2 <= G_AMBIG_RATIO * std::max(f, 1e-12)) return std::nullopt;
        }
    }
    V3 X, Y, Z;
    g_rotation(psi, up, e1, e2, X, Y, Z);
    cv::Matx33d R(X.x, Y.x, Z.x, X.y, Y.y, Z.y, X.z, Y.z, Z.z);
    cv::Mat rv;
    cv::Rodrigues(cv::Mat(R), rv);
    const cv::Vec3d rvec(rv.at<double>(0, 0), rv.at<double>(1, 0), rv.at<double>(2, 0));
    const cv::Vec3d tvec(t[0], t[1], t[2]);
    std::vector<cv::Point3d> obj;
    for (const auto& p : P) obj.emplace_back(p[0], p[1], 0.0);
    std::array<bool, 8> mk{};
    for (int k : idx) mk[static_cast<size_t>(k)] = true;
    SubsetSolution s = make_solution(obj, uvd, rvec, tvec, cam, &mk);
    s.gravity = true;
    return s;
}

DropOne gravity_drop_one(const std::array<cv::Point2f, 8>& uv8, const std::array<bool, 8>& mask8, double inner_m,
                         double outer_m, const Cam& cam, const double down_cv[3], double bar_px, double factor) {
    DropOne out;
    std::vector<int> idx;
    for (int k = 0; k < 8; k++)
        if (mask8[static_cast<size_t>(k)] && std::isfinite(uv8[static_cast<size_t>(k)].x) &&
            std::isfinite(uv8[static_cast<size_t>(k)].y))
            idx.push_back(k);
    if (idx.size() < 4) return out;
    std::vector<std::pair<int, SubsetSolution>> passed;
    for (int k : idx) {
        std::array<bool, 8> m = mask8;
        m[static_cast<size_t>(k)] = false;
        std::optional<SubsetSolution> gp = gravity_pose(uv8, m, inner_m, outer_m, cam, down_cv);
        if (gp.has_value() && gp->reproj_max_px <= bar_px && gp->facing > 0) passed.emplace_back(k, *gp);
    }
    out.n_pass = static_cast<int>(passed.size());
    if (passed.size() != 1) return out;
    const int k = passed[0].first;
    const SubsetSolution& gp = passed[0].second;
    const std::vector<cv::Point3d> obj8 = obj_gate8(inner_m, outer_m);
    std::vector<cv::Point3d> one{obj8[static_cast<size_t>(k)]};
    Pts2d pr;
    project(one, gp.rvec, gp.tvec, cam, pr);
    const double dx = static_cast<double>(pr[0].x) - static_cast<double>(uv8[static_cast<size_t>(k)].x);
    const double dy = static_cast<double>(pr[0].y) - static_cast<double>(uv8[static_cast<size_t>(k)].y);
    out.k = k;
    out.off_px = std::sqrt(dx * dx + dy * dy);
    if (!(out.off_px > factor * bar_px)) return out;
    out.sol = gp;
    return out;
}

}  // namespace pose
}  // namespace gv2
