// The PnP layer of gate_corners_v2.py (py :195-465, :1435-1465, :1855-1869), implemented in
// corners_pose.cpp and called by the image-side code in corners_extract.cpp.
//
// Everything here is the Python's arithmetic in the Python's order: the same cv2 calls with
// the same flags, np.linalg.norm as npc::norm*, np.mean/np.sum as npc::np_mean/np_sum.
#pragma once
#include <array>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "gate_v2_core.hpp"

namespace gv2 {
namespace pose {

// py _obj_square(size_m): TL, TR, BR, BL, +Y up, +Z toward the camera (SOLVEPNP_IPPE_SQUARE's
// required order).
std::vector<cv::Point3d> obj_square(double size_m);
// py _obj_gate8(inner_m, outer_m): the INNER square first, then the OUTER (D-01).
std::vector<cv::Point3d> obj_gate8(double inner_m, double outer_m);

// py _project(obj, rvec, tvec, K, dist) -- cv::projectPoints with cam.K, cam.dist.
void project(const std::vector<cv::Point3d>& obj, const cv::Vec3d& rvec, const cv::Vec3d& tvec,
             const Cam& cam, Pts2d& out);
// py _residuals(obj, uv, rvec, tvec, K, dist) -- per-point |proj - uv|.
void residuals(const std::vector<cv::Point3d>& obj, const Pts2d& uv, const cv::Vec3d& rvec,
               const cv::Vec3d& tvec, const Cam& cam, std::vector<double>& out);

// py _polish(obj, uv, rvec, tvec, K, dist, max_passes=4): SOLVEPNP_ITERATIVE restarted from
// its own output until it stops improving. Updates rvec/tvec in place.
void polish(const std::vector<cv::Point3d>& obj, const Pts2d& uv, cv::Vec3d& rvec,
            cv::Vec3d& tvec, const Cam& cam, int max_passes = 4);

// py _make_solution(obj, uv, rvec, tvec, K, dist, mask8=None). `mask8 == nullptr` is the
// Python's `mask8=None` (an all-false mask, so residuals_px stays all-NaN).
SubsetSolution make_solution(const std::vector<cv::Point3d>& obj, const Pts2d& uv,
                             const cv::Vec3d& rvec, const cv::Vec3d& tvec, const Cam& cam,
                             const std::array<bool, 8>* mask8 = nullptr);

// py _solve_square(uv4, size_m, K, dist, fallback_px=1.0): BOTH IPPE_SQUARE poses, polished,
// sorted by reproj ascending, plus the DLT rescue (D-38). Empty on failure.
std::vector<SubsetSolution> solve_square(const cv::Point2d uv4[4], double size_m, const Cam& cam,
                                         double fallback_px = 1.0);

// Diagnostics (v3_gsc_bench --sq-check): with it on, every v3_fast() solve_square also runs the OpenCV reference and
// records the two side by side (process-wide, mutex-held; never on in flight). Index k: the k-th solution of each list.
// kind 0: solve_square (the solution lists); kind 1: leave_one_out (the pose, if any, and the demoted slots).
struct SolveCheck {
    int kind = 0;
    std::vector<SubsetSolution> ref, fast;
    std::vector<int> dem_ref, dem_fast;
};
void set_square_check(bool on);
bool square_check();
void add_solve_check(SolveCheck&& c);
std::vector<SolveCheck> take_square_checks();

// py _has_general_position_quad(obj, tol=1e-9)
bool has_general_position_quad(const std::vector<cv::Point3d>& obj, double tol = 1e-9);

// py _solve_points(...)'s return: (max residual, rvec, tvec, per-point residuals).
struct PointsFit {
    double mx = 0.0;
    cv::Vec3d rvec{0, 0, 0}, tvec{0, 0, 0};
    std::vector<double> resid;
};
// py _solve_points(obj, pts, K, dist, init=None): SQPNP + seeded ITERATIVE + ITERATIVE, each
// polished, lowest max wins. `init == nullptr` is the Python's `init=None`.
std::optional<PointsFit> solve_points(const std::vector<cv::Point3d>& obj, const Pts2d& pts,
                                      const Cam& cam, const SubsetSolution* init = nullptr);

// py _leave_one_out(uv8, mask8, cfg, K, dist, init=None, min_points=4) -> (pose, demoted).
// `demoted` is sorted and unique, and holds SLOT indices (0..7).
std::pair<std::optional<SubsetSolution>, std::vector<int>>
leave_one_out(const std::array<cv::Point2f, 8>& uv8, const std::array<bool, 8>& mask8,
              const CornerConfig& cfg, const Cam& cam, const SpeedConfig& speed,
              const SubsetSolution* init = nullptr, int min_points = 4);

// py _pick_twin(sols, other_uv, other_slots, obj_other, K, dist) -> (solution, why).
// `other_slots` is the 4 slots of the OTHER square, in TL,TR,BR,BL order.
std::pair<std::optional<SubsetSolution>, std::string>
pick_twin(const std::vector<SubsetSolution>& sols, const std::array<cv::Point2f, 8>& other_uv,
          const int other_slots[4], const std::vector<cv::Point3d>& obj_other, const Cam& cam);

// py _relabel(sol, present): a 4-point square solution re-expressed over the 8-slot mask.
std::optional<SubsetSolution> relabel(const std::optional<SubsetSolution>& sol,
                                      const std::array<bool, 8>& present);

// DET_V3_GRAVITY_POSE: py gate_gravity_pose.gravity_solution -- the pose of the gate from the corners `mask8` selects
// and the world's down vector in the OpenCV camera frame (`down_cv`, unit): a PnP with four unknowns. nullopt for
// fewer than three corners, three corners on one line of the model, a corner behind the camera or the two-fold
// ambiguity; the caller applies its reprojection and facing bars.
std::optional<SubsetSolution> gravity_pose(const std::array<cv::Point2f, 8>& uv8, const std::array<bool, 8>& mask8,
                                           double inner_m, double outer_m, const Cam& cam, const double down_cv[3]);

// DET_V3_GRAVITY_DROP_ONE: py gate_gravity_pose.drop_one_solution -- the gravity pose of the ONE one-corner-fewer subset of
// `mask8`'s corners (four or more) that fits `bar_px` and faces the camera, with the corner it leaves out more than
// factor * bar_px from where the pose puts it. `sol` empty = refused; `k` the left-out corner (-1: none), `off_px` its
// distance from the projection (NaN if n_pass != 1), `n_pass` the subsets that fitted.
struct DropOne {
    std::optional<SubsetSolution> sol;
    int k = -1;
    double off_px = std::numeric_limits<double>::quiet_NaN();
    int n_pass = 0;
};
DropOne gravity_drop_one(const std::array<cv::Point2f, 8>& uv8, const std::array<bool, 8>& mask8, double inner_m,
                         double outer_m, const Cam& cam, const double down_cv[3], double bar_px, double factor);

}  // namespace pose
}  // namespace gv2
