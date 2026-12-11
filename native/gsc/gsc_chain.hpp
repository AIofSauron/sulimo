// gsc_chain.hpp -- the frozen A3 flight-form chain of one picture entirely in C++ (no Python on the per-frame path): the evidence
// stages of the core (gsc.hpp / gsc_ev.hpp) and the decision layer that gsc_native_chain.py / gsc_frame.py ran in Python
// (decide_e2d with the print / E2g / E2h / NN checks, borrow, kind from the map, bd_inst, bd_pub A3), plus the frame-level helpers of
// bd_arms (near-owner, the sighting fields) and att_est (the estimator-pose record). The reference it is checked against is
// gsc_native_chain.NativeChain (tools/amodal_corners/gsc/rt/check_chain_cpp.py).
//
// CONTRACT (2026-11-09): the node (ros2 gsc_node.cpp) and the offline runner use only what is declared here. The implementation may add
// members and internal headers, but keep these signatures.
#pragma once

#include <array>
#include <string>
#include <utility>
#include <vector>

#include "../common/frame_deadline.hpp"
#include "gsc.hpp"

namespace gsc {

// the estimator's pose at the capture (gsc_frame.att_record / port/s1/att_est.py's record); ok = false: no estimator pose (every group
// abstains "no-attitude")
struct Att {
    bool ok = false;
    Mat3 R_cn = Mat3::Identity();          // camera (OpenCV) from NED
    Vec3 p_cam = Vec3::Zero();             // camera position, NED
    Vec3 up_cam = Vec3::Zero();            // R_cn (0, 0, -1)
    bool has_stack = false;                // the map has 9t and 9b
    Vec3 stack_cam = Vec3::Zero();         // R_cn (9t - 9b) / |.|
    std::vector<std::pair<std::string, Vec3>> map;   // label, opening centre (NED)
    double tilt_deg = 0;
    Vec3 lever = Vec3::Zero();
};
// R_nb: body FRD -> NED; tilt_deg: the camera's pitch-up in the body; lever: camera offset in the body; gates: the map
Att att_record(const Mat3& R_nb, const Vec3& p_nb, double tilt_deg, const Vec3& lever, const std::vector<std::pair<std::string, Vec3>>& gates);
Mat3 R_cam_from_body(double tilt_deg);     // OpenCV camera from body (FRD)
Mat3 cv_to_body(double tilt_deg);          // body (FRD) from OpenCV camera (bd_arms.cv_to_body)
Mat3 R_nb_from_rpy(double roll, double pitch, double yaw);

// the chain's camera from a calibration file (camera_matrix 3x3 at 1920 x 1080, distortion_coefficients, as gsc_real.CAMS /
// gsc_native_chain._cam_params read it), its cell grid and pixel rays as gsc_eval.camera(name) builds them
Camera load_camera(const std::string& calib_json);

// one published GSC instance (gsc_frame.publish_a3's dict)
struct Inst {
    std::string how, kind, member;         // kind "single" / "stack"; member "single" / "9t" / "9b"
    int k = 0;                             // published rank 1..3
    bool full = false, alias = false;
    Vec3 c_cam = Vec3::Zero();             // mid-plane centre, camera frame (rounded as the Python rounds)
    std::vector<Vec3> U_cam;               // k unit directions (camera)
    std::vector<double> lam;               // k variances
    Mat3 Sc = Mat3::Zero();                // centre covariance (camera)
    int n_in = 0;
    double range = 0;
    int group = -1;
};

// the frame's rows to the fusion (bd_arms.py): the near-owner rule and the FPM row of one instance
std::vector<Inst> owned(const std::vector<Inst>& insts, const Mat3& B, const Vec3& lever, const std::vector<Vec3>& ranged_pos_body,
                         bool nearer_only = true);   // false: only the same-gate drop (bd_arms --policy frame, a frame whose ranged rows were all freed)
struct SightingFields {
    Vec3 pos_body = Vec3::Zero();
    double range_m = 0, range_sigma_m = 0, area_px = 0;
    std::string method;                    // "amodal+gsc+k<k>[+alias]"
    int part_k = 0;
    bool part_alias = false;
    std::array<double, 9> part_u{}, part_r{};
    std::string part_member;
};
SightingFields sighting_fields(const Inst& g, const Mat3& B, const Vec3& lever);

struct ChainConfig {
    std::string calib_json;                // native/gsc/calib/gsc_e2l_calib.json (the decision layer's c / kappa per band)
    std::string print_png;                 // the venue's gate_face.png (E2f print template)
    int threads = 4;                       // groups of a picture in parallel (never changes a result)
    int inner = 1;                         // the core's own parallel loops (set_par_threads)
    bool numpy_draws = true;               // the draws of the Python chain (md5 seeds + np_random.hpp) -- the reference; false: own RNG
    bool real = true;                      // a real picture (gsc_real.T9_REAL, domain "real"); false: a sim picture (gsc_eval.T9_SIM)
    std::string set_name = "gsc";          // bd_inst's src (rows_json only)
};

struct ChainTiming {                       // ms, wall, one picture
    double prep = 0, s1 = 0, e2f_e2g = 0, r0p = 0, e2h = 0, decide = 0, total = 0;
    int n_groups = 0, n_e2h = 0;
    long long gpu_rounds = 0, gpu_jobs = 0;
    // frame_deadline_ms (set_deadline): groups not started because the frame's predicted time would pass the cut (admission), and
    // groups dropped whole because the cut passed before their next stage began (late); the first group is never cut
    int n_cut_admit = 0, n_cut_late = 0;
    // with a deadline: every group as {rank, the range its pixel extent implies m, pixel extent, cells, depth vote m, 0 ran /
    // 1 not admitted / 2 late / 3 ran protected / 4 ran after being dropped on the last frame, its published range m (-1 none),
    // its stage-1 ms}
    std::vector<std::array<float, 8>> cut_groups;
};

class Chain {
public:
    explicit Chain(const ChainConfig& cfg);
    ~Chain();
    // one picture: cam (the camera, its grid set), cells (the net's decoded cells + seg), bgr640 (the 640 x 360 BGR picture, row-major,
    // 3 bytes a pixel), att (null or !ok: no estimator pose), key (seeds every draw: the reference uses the batch's key). Returns the
    // published instances (bd_pub A3); rows_json, when non-null, gets bd_inst's rows as JSON lines (the reference's format).
    std::vector<Inst> publish(const Camera& cam, const CellsIn& cells, const uint8_t* bgr640, const Att* att, long long key,
                              ChainTiming* tm = nullptr, std::vector<std::string>* rows_json = nullptr);
    // rows_json only: the item fields a row copies (flight, exp, frame, t, set) as raw JSON values, for the next publish calls
    void set_row_meta(const std::vector<std::pair<std::string, std::string>>& kv);
    void set_set_name(const std::string& s);
    // frame_deadline_ms (native/common/frame_deadline.hpp; the node: its pick-up time + frame_deadline_ms less its reserve): the
    // NEXT publish() call's cut time, then cleared. With it the groups run nearest first (the median of their cells' log-depth
    // votes, then the larger group) and only as many start as the frame's predicted time allows (a running estimate of the time a
    // wave of `threads` groups takes); a stage item that would start after the cut drops its group whole -- a group is never
    // published on part of its evidence. The nearest group always runs to the end (minimum one). The published instances keep the
    // group order. Off (never set): every group, the result exactly as without it.
    void set_deadline(const aigp::dl::Deadline& d);

    Chain(const Chain&) = delete;
    Chain& operator=(const Chain&) = delete;

private:
    struct Impl;
    Impl* impl_;
};

}  // namespace gsc
