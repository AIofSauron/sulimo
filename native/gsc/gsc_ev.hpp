// gsc_ev.hpp -- the GSC fallback's EVIDENCE stages in C++ (gsc-port S3), on S2's geometry core (gsc.hpp): everything the frozen E2 L
// chain computes between stage 1 and the decision layer (tools/amodal_corners/gsc/eppnp/runners/chain.sh, chain/*.py), as the validated
// chain runs it:
//   E2h seeded basins   gsc_ambig.seeded_alternatives (+ t_for_R, _align): chain e2h_amb.py / e2h_amb_pos.py and board/chain *_um.py
//   E2f print scorer    gsc_print.score: chain e2f_print.py
//   E2g evidence        e2g_amb.py ring_ev + gsc_ambig.planar_alternatives (subsample tag "e2g", the reference refine, c_frame =
//                       gsc_solver.resid_corr_inflation by FFT autocorrelation, the two IPPE twins of the face inliers)
//   NN naming           e2h_nn.py, the psi = 0 ring only (gsc_report_e2c.nn_name with NN['yaw0'] reads only the middle of the sweep)
//   R0'                 rootcause/r0p.py absorbed / host, with every group's stage-1 h0 as an INPUT (no stack re-solve)
// Not ported: chain e2g_open.py (attach_amb merges it as 'open3', read only when E2G['open_depth'] is set; A3's gcheck=True uses E2G,
// which has no open_depth); gsc_ambig.multistart_alternatives (multistart=False in the chain); the scoring-only truth columns of r0p.
//
// Attitude inputs (up_cam for E2h, the stack axis for NN naming) and the decision layer's choices (which group / H gets E2h basins)
// are PARAMETERS: in flight they come from the filter and the C++ decision layer (S4); for parity the harness feeds the Python's own.
//
// Random draws: the E2g / E2h subsample (numpy default_rng(md5(key, 'e2g', idx0))) and the print scorer's pixel subsample
// (default_rng(len(sel)).choice(len(sel), 4000)) are injected by the parity harness, or drawn from gsc::Rng in flight.
#pragma once

#include <array>
#include <memory>
#include <string>
#include <vector>

#include "gsc.hpp"

namespace gsc {

// ------------------------------------------------------------------------------------------------ E2g / E2h: planar + seeded alternatives
struct EvAlt {
    std::string src;           // "ippe0" / "ippe1" / "s:<seed name>"
    Mat3 R;                    // rounded to 7 (gsc_ambig's np.round(rr['R'], 7))
    Vec3 t;                    // rounded to 6
    Mat3 R_raw;                // unrounded (the seeded search's 'found' list holds the unrounded seeded poses)
    Vec3 t_raw;
    double cost = 0, support = 0, dcost = 0, dc = 0, da = 0;
    int n_in = 0;
    bool distinct = true;
};

struct Seed {                  // an E2h seed: a rotation, with a translation or (has_t = false) t by least squares (t_for_R)
    std::string name;
    Mat3 R;
    bool has_t = false;
    Vec3 t = Vec3::Zero();
};

struct SeedCfg {
    bool has_up = false;       // the attitude's gate-up axis in the camera (up_cam); false = no up:psi seeds
    Vec3 up_cam = Vec3::Zero();
    std::vector<Seed> extra;   // (name, R, t): the other stack member's hypothesis, the RANSAC's refined alternatives
};

struct PlanarOut {
    int n = 0;                 // cells in the problem (the subsample)
    bool has_ref = false;      // n >= 8
    Sol ref;                   // the input pose re-refined on the group's own problem (unrounded)
    double ref_s2 = 1, c_frame = 0, moved_dc = 0, moved_da = 0;
    int n_inl = 0;             // face cells the IPPE twins were solved on (0: fewer than 6)
    std::vector<EvAlt> alts;   // the IPPE twins (refined)
    bool has_seeded = false;
    std::vector<EvAlt> seeded; // E2h
    int n_seeds = 0, n_seed_refines = 0, n_seed_linalg = 0;
    std::shared_ptr<Problem> pb;
    std::shared_ptr<Counters> cntp;   // the problem's counters (pb->cnt points here)
    Counters cnt;                     // a copy of *cntp when the call returns
    long long ns_ref = 0, ns_cframe = 0, ns_twin = 0, ns_seed = 0;   // thread CPU per part
};

// gsc_ambig.t_for_R: the least-squares translation for a fixed rotation on all of the problem's cells (+ the behind-camera push)
Vec3 t_for_R(const Problem& pb, const Mat3& R);
// gsc_ambig._align: the minimal rotation taking unit a onto unit b
Mat3 align_rot(const Vec3& a, const Vec3& b);
// gsc_ambig._dist: centre distance (m) and rotation angle (deg, |Rodrigues(R1 R2^T)|)
void ev_dist(const Mat3& R1, const Vec3& t1, const Mat3& R2, const Vec3& t2, double& dc, double& da);

// gsc_ambig.planar_alternatives on the group's subsampled cells gidx (= idx[sub]); cfg non-null also runs seeded_alternatives (E2h).
// Throws std::runtime_error where the Python raises (a singular refine of the reference or of a twin: the chain writes an error record).
PlanarOut planar_alternatives(const Net& net, const std::vector<int>& gidx, const Mat3& R, const Vec3& t, const SeedCfg* cfg);
// gsc_ambig.seeded_alternatives on a planar_alternatives result (its problem, reference and twins): E2h reusing E2g's work
void seeded_alternatives(PlanarOut& o, const SeedCfg& cfg);
// gsc_solver.resid_corr_inflation(net, pb, sol) at the pose (R, t) (the refine's final evaluation), lags <= max_lag cells; NaN below 20 inliers
double resid_corr_inflation(const Net& net, const Problem& pb, const Mat3& R, const Vec3& t, int max_lag = 16);

// ------------------------------------------------------------------------------------------------ rings (E2g ring_ev, NN naming)
struct RingCount { int n = 0, n_bg = 0, n_gate = 0; };
// picture cells (2-cell margin) whose ray meets the face ring (z = -HD) of pose (R, t) >= tol m inside its edges, lam > 0.2;
// n_bg: seg == 0, n_gate: seg in {1, 2}
RingCount ring_count(const Camera& cam, const uint8_t* seg, const Mat3& R, const Vec3& t, double tol);

// e2h_nn.py at psi = 0: for H, the OTHER member's face ring placed by the map axis a (9b -> 9t, unit): centre t_H + s 2.699 a
// (s = +1 for 9b, -1 for 9t), rotation align(R_H up -> a) R_H; TOL 0.1
RingCount nn_ring0(const Camera& cam, const uint8_t* seg, const Mat3& R_H, const Vec3& t_H, bool H_is_9b, const Vec3& a_map);

// ------------------------------------------------------------------------------------------------ E2g: one group (chain e2g_amb.py do())
struct E2gHyp {
    std::string H;
    std::string same_as;                        // non-empty: the same rounded pose as an earlier hypothesis (no evidence computed)
    RingCount ring[3];                          // tol 0, 0.1, 0.2 m
    PlanarOut amb;                              // planar_alternatives (no seeds)
    std::vector<std::array<RingCount, 3>> alt_ring;   // ring of every IPPE twin (rounded pose)
};
struct E2gGroup {
    int n_face = 0, n_open = 0;                 // face cells (surf 0) of the group; those with |panel xy| < HI - 0.05 m
    std::vector<E2gHyp> hyps;
    long long cpu_ns = 0;
};
struct HypIn { std::string H; Mat3 R; Vec3 t; };   // a stage-1 hypothesis as serialized (R rounded 7, t rounded 6)
// sub: the subsample positions in the group (S.subsample with default_rng(md5(key, 'e2g', idx0)) offline; Rng in flight)
E2gGroup e2g_group(const Picture& pic, int g, const std::vector<HypIn>& hyps, const std::vector<int>& sub);

// ------------------------------------------------------------------------------------------------ E2f print scorer
struct PrintTemplate {         // gsc_print.texture(): the gate_face.png print mask blurred by SIG_M
    int w = 0, h = 0;
    double mpp = 0;
    std::vector<float> tex;    // h x w
    uint64_t id = 0;           // unique per template made (the CUDA path's device copy is keyed by it)
    bool ok() const { return !tex.empty(); }
};
PrintTemplate load_print_template(const std::string& png_path);                     // gsc_geom._load_print + the blur
PrintTemplate print_template_from_mask(const uint8_t* mask, int h, int w);          // mask: (S < 138) & (V > 60) of the png

struct PrintPicture {          // gsc_print.print_channel of one 640 x 360 BGR picture (blur sigma 0.7; the log ratio at the pixels asked)
    std::vector<float> f;      // H x W x 3 blurred float32
    long long cpu_ns = 0;
    float channel(int u, int v) const;   // log((G + B) / 2 + 8) - log(R + 8), numpy's float32 log (AVX2 kernel) emulated bit for bit
};
PrintPicture print_picture(const uint8_t* bgr, int h, int w);

struct PrintAlias { double cover = 0, score = 0, score_H_same = 0, reg[2] = {0, 0}; };
struct PrintScore {
    int n_px = 0;
    double cover = 0, score = 0, margin = 0, contrast = 0, pred_print_share = 0, score0 = 0;
    double reg[2] = {0, 0};
    bool early = false;        // n_px < 64 or < 64 covered pixels: only cover / nan fields (as the Python)
    bool has_share = false;
    std::vector<std::pair<std::string, PrintAlias>> alts;   // sorted by name ('open' = the names)
    int n_ok = 0, n_sel = 0, n_reg = 0;  // work: covered pixels, pixels registered (<= 4000), registrations evaluated
    long long cpu_ns = 0;
};
// gsc_print.score on the face cells (js, is) of a group for pose (R, t). sel_pos: injected positions (sorted) of the >4000-pixel subsample
// (numpy default_rng(len(sel)).choice(len(sel), 4000, replace=False), sorted); null = own draw from rng (or none needed).
PrintScore print_score(const PrintTemplate& T, const Camera& cam, const PrintPicture& P, const std::vector<int>& js, const std::vector<int>& is,
                       const Mat3& R, const Vec3& t, const std::vector<int>* sel_pos, Rng* rng);

// the undistorted ray of every picture pixel centre (u + 0.5, v + 0.5), 640 x 360 (gsc_geom.Camera.undistort_px): computed once per camera
const std::vector<double>& pixel_rays(const Camera& cam);

// ------------------------------------------------------------------------------------------------ R0'
struct R0pGroup { bool solved = false; Mat3 R; Vec3 t; };
struct R0pOut { std::vector<int> absorbed_by; long long cpu_ns = 0; };     // per group: host group index or -1
// rootcause/r0p.py's decision: groups visited in descending cell count (stable), absorbed into the first kept larger group B with a pose
// whose vote lies within VOTE_K x B's vote radius and that explains >= FIT_MIN of the group's cells (d2 < chi2_2(0.99)). h: every group's
// stage-1 single-panel pose (the stored hyps['0'] for singles; the stack groups' h0 -- the Python re-solves it, here it is an input).
R0pOut r0p(const Picture& pic, const std::vector<R0pGroup>& h, double fit_min = 0.80, double vote_k = 2.0);

}  // namespace gsc
