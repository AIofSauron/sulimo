// map_fusion.hpp -- flight_client/map_fusion.py's fusion in C++: stage 2b of the C++ port
// (docs/architecture/cpp-port-and-ros2.md). MapFusion, Reloc, Noise.V, implied_pose, the pad
// candidate rule, operation for operation over the C++ filter (eskf15_core.hpp's Core, with
// the stage-2a orchestration). The Python face is flight_client/map_fusion_native.py; the
// Sighting, the map loader, pad_pitch and retilt_sighting stay Python (the pad's, not the
// fusion loop's).
//
// Numerics: eskf15_core.hpp's contract, plus what map_fusion.py itself does in Python --
// Python's max/min (the first argument unless the second is strictly past it), float `%`
// (fmod with the sign of the divisor), math.hypot (py_hypot), math.degrees (x * 180/pi),
// np.argsort of 11 scores (numpy insertion-sorts that few: stable, NaN last), np.trace
// (0.0 plus numpy's pairwise sum: native/detector/npcompat.hpp).
#pragma once

#include <deque>
#include <map>
#include <optional>
#include <stdexcept>
#include <set>
#include <string>
#include <vector>

#include "eskf15_core.hpp"

namespace eskf {
namespace mf {

struct ValueError : std::runtime_error {     // Python's ValueError (list.index)
    using std::runtime_error::runtime_error;
};

// half the gate frame's depth: its mid-plane is this far behind the printed face (flight_client/aux_heads.py
// GATE_DEPTH_HALF_M, native/gate_net/aux_post.cpp kDepthHalf). map_fusion.py's one point convention (to_mid_plane).
constexpr double GATE_DEPTH_HALF_M = 0.05;

struct Gate {
    int gate_id = 0;
    std::string label;
    V3 p, axis;                        // NED; axis unit
};

struct Sighting {                      // map_fusion.Sighting's fields
    double t_cap = 0.0;
    long frame = -1, det = 0;
    V3 pos_body = V3::Zero();
    bool has_normal = false;
    V3 normal_body = V3::Zero();
    bool range_trusted = true;
    bool has_range_sigma = false;
    double range_sigma_m = 0.0;
    double reproj_px = std::nan(""), area_px = 0.0;
    std::string method;
    bool opening_center = false;
    bool normal_written = false;       // offer normalised normal_body (the Python writes it back)
    bool has_cov = false;              // a measured covariance (pose_uncertainty.py): the body-frame 3 x 3, row-major
    double cov[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    bool has_normal_sigma = false;     // and the normal's 1-sigma tilt (rad)
    double normal_sigma = 0.0;
    bool mid = false;                  // Sighting.point: pos_body is the gate's mid-plane centre (else the face the camera sees)
    bool pos_written = false;          // to_mid_plane moved pos_body (the Python writes it back, with point "mid")
    // map_fusion.Partial (a RANK-k partial measurement, read only by Settings.partial): U (3 x k, orthonormal, body frame),
    // R (k x k, m^2), the 9t/9b alias flag and the image-named stack member ("" none; always "" with the alias)
    bool has_partial = false;
    MatX part_U, part_R;
    bool part_alias = false;
    std::string part_member;
    int part_k() const { return has_partial ? static_cast<int>(part_U.cols()) : 0; }
    double range_m() const { return norm3(pos_body); }
};

struct NoiseCfg {                      // map_fusion.Noise
    double k_r = 0.03, r_floor = 0.3, k_t = 0.02, t_floor = 0.2, map_sigma = 0.5;
    double bearing_sigma_r = 50.0, bearing_t_scale = 3.0, normal_sigma_deg = 5.0;
    double bearing_t_floor = -1.0;      // Noise.bearing_t_floor (det-closemodes3); < 0: None, a bearing row keeps t_floor
    bool fit_sigma = true;
    double px_safety = 3.5;
    bool pose_cov = false;             // Noise.pose_cov: V from the fix's measured covariance (default off)
    double cov_scale = 1.0, cov_floor_m = 0.05, cov_map_sigma = 0.15, cov_normal_floor_deg = 3.0;  // map_fusion.py Noise: the measured floor (2026-10-22)
    bool has_normal_sigma() const { return normal_sigma_deg > 0; }
    double normal_sigma() const;       // sin(radians(normal_sigma_deg))
    // Noise.normal_sigma_of: the unit-vector sigma (valid: false when there is none) and the heading sigma in rad
    void normal_sigma_of(const Sighting& s, bool& valid, double& unit, double& ang) const;
    // Noise.map_hv (--gate-map-main-sigma-hv; default off): the map term of both models as the map's measured world (h, h, v)
    // error, rotated into the body per frame (MapFusion::offer_at, map_cov_hv) and handed to V as map_cov_body
    bool has_map_hv = false;
    double map_h = 0.0, map_v = 0.0;
    // Noise.floors_by_method (--gate-map-floors method; empty: off): {method: (r_floor, t_floor)}; a method not in it keeps
    // r_floor / t_floor
    std::map<std::string, std::pair<double, double>> floors_by_method;
    // Noise.floors_by_prefix (--gate-map-v3-floors; empty: off): (prefix, (r_floor, t_floor)), longest prefix first (the
    // Python's stable sort by -len); the first that a method starts with wins
    std::vector<std::pair<std::string, std::pair<double, double>>> floors_by_prefix;
    // Noise.row_cov (--gate-map-row-cov; default off): a ranged row's own covariance bounds the fixed model's sigmas from below
    bool row_cov = false;
    // map_cov_body (with has_map_hv): the body-frame map covariance in place of the isotropic map_sigma / cov_map_sigma
    M3 V(const Sighting& s, double r, const V3& u, const M3* map_cov_body = nullptr) const;
};

struct Hyp {                           // one Reloc hypothesis
    std::string gate;
    int side = 1;
    double yaw = 0.0;
    V3 p, p_f;
    double t = 0.0;
    long n = 1;
    std::vector<std::string> gates;    // a set, in insertion order (sorted when reported)
    long strikes = 0;
};

struct Snap {                          // Reloc.update's return
    V3 p;
    std::vector<std::string> gates;    // sorted
    double yaw = 0.0;
    long n = 0;
};

struct RelocCfg {
    double tol_m = 1.5, heading = 0.2617993877991494, window_s = 3.0, drift_mps = 0.35;
    long n_snap = 0;
    double prior_k = 0.0;
    bool yaw_from_filter = false;
};

class Reloc {
   public:
    RelocCfg cfg;
    std::vector<Hyp> hyps;
    void reset() { hyps.clear(); }
    std::optional<Snap> update(const std::vector<const Sighting*>& ranged, const Core& e, double t,
                               const std::vector<Gate>& gates, double roll, double pitch);
};

struct Record {                        // the dict _offer_at builds per sighting, key for key
    double t_cap = 0.0;
    long frame = -1, det = 0;
    std::string method;
    double range_m = 0.0, reproj_px = 0.0;
    bool bearing = false;
    std::string gate;
    long gate_id = -1;
    double nis, nis2, nis_normal, nis_joint, nis_f;
    std::string status;
    bool accepted = false;
    double inflate, deweight, dp, dth_deg, r_n, r_e, r_d;
    int normal_ok = -1;                // -1 None, 0 False, 1 True
    double sig_h = 0.0;
    bool lost = false;
    long n_hyp = 0;
    bool reloc = false;
    double v_nn, v_ne, v_nd, v_ee, v_ed, v_dd;
    bool has_mo = false;               // map_states: the opening's map-error offset after this fix (map_fusion.py mo_n/e/d)
    double mo_n = 0.0, mo_e = 0.0, mo_d = 0.0;
    Record();
};

struct RelocEvent {                    // MapFusion.relocs' entries
    double t;
    std::vector<std::string> gates;
    V3 p;
    double jump, sig_h_before;
};

struct LostExit {                      // MapFusion.lost_exits' entries (map_fusion.py dict(t, gate, sig_h_before))
    double t;
    std::string gate;
    double sig_h_before;
};

struct ExitRun {                       // map_fusion.py exit_run: the run of unique lost frames so far
    bool on = false;
    long gate = -1, n = 0;
    double t = 0.0;
    V3 d = V3::Zero();
};

struct FrameResult {
    std::vector<Record> records;
    bool lost = false;
    std::optional<Snap> reloc;
    bool has_cap = false;
    int64_t cap_us = 0;
    // oosm (map_fusion.py FrameResult.redo): the groups an out-of-sequence fusion offered again, oldest first, each record
    // superseding the one logged for that sighting before
    std::vector<std::pair<std::vector<Sighting>, std::vector<Record>>> redo;
};

struct Settings {                      // MapFusion.__init__'s keyword arguments
    double att_couple = 1.0, tau_c = 1.0, assoc_conf = 0.99, assoc_margin = 5.0, assoc_normal_deg = 8.0;
    double bearing_margin = 10.0, normal_tilt_max_deg = 20.0, lost_sigma_m = 3.5;
    bool joint = true, bearing_only = true, snap = true;
    double sigma_p0 = 1.0, sigma_v0 = 1.0;
    long max_cands = 3, max_joint = 4;
    double normal_max_range_m = 0.0;
    double sigma_y0 = 0.0;             // eskf15.SIGMA_Y0, init_from_gate's heading sigma
    double near_field_m = 0.0;         // > 0: a bearing on a gate this close to the estimate is not fused
    double bearing_range_ratio = 0.0;  // > 1: a PnP-length bearing is not matched to an opening its range
                                       // disagrees with by more than this factor (map_fusion.py)
    bool view_corr = false;            // within tau_c, an earlier fix counts by its view's correlation, not as 1 (deweight)
    // view_corr's correlation model (map_fusion.cpp view_rho): rho = floor + (peak - floor) exp(-0.5 ((dtheta / deg)^2 + (dln r /
    // lnr)^2)) between two views of a gate (floor: the share of the error every view of the gate has in common, a detector bias).
    // The defaults are the 2026-11-05 fit on V3's ranged fixes of 0062-0071, floor 0 (unchanged behaviour); view_rho_cross
    // scales a pair from different detector families (a main-net fix and a GSC partial row); view_rho_pp a pair of two partial
    // rows (1: counted like any pair, as the count rule does, though the ColoredBias states model part of that shared error too;
    // 0: left to those states). view_rho_partial: the rho of any pair that involves a partial row, in place of the view model
    // (1, the default: GSC's errors were measured ~0.95 correlated at every view within a gate on 0135 / 0200, and its rows' own
    // covariance is too tight, so a partial row is counted as the count rule counts it, by the share of its directions); < 0:
    // the view model for those pairs too.
    double view_rho_peak = 0.7, view_rho_deg = 3.5, view_rho_lnr = 0.5, view_rho_floor = 0.0, view_rho_cross = 1.0;
    double view_rho_pp = 1.0, view_rho_partial = 1.0;
    bool point_mid = false;            // map_fusion.py point "mid": every face fix moved to the mid-plane (to_mid_plane)
    bool map_states = false;           // map_fusion.py map_states (gsc-fbgate): each opening's map error a constant state
    // capture_epochs (map_fusion.py capture_epochs, gsc-integrate; default off: one rewind at the first sighting's t_cap, as
    // flown): each capture epoch of a call scored and fused in its own rewind, oldest first, and an epoch older than one
    // already fused refused whole, status "late"
    bool capture_epochs = false;
    // oosm_s (map_fusion.py oosm_s; default 0, off; needs capture_epochs): a group captured at most this long before an epoch
    // already fused is fused out of sequence -- this module back to its state before the first group offered after it, the
    // group offered, every later group offered again at its own epoch -- instead of refused late
    double oosm_s = 0.0;
    // PARTIAL MEASUREMENTS (map_fusion.py partial and its switches; default off: a sighting's partial is never read)
    bool partial = false;
    double partial_floor_m = 0.05, partial_map_sigma = 0.15, stack_margin = 13.8;
    bool alias_consider = false, stack_kind_assoc = false;
    double partial_tau_s = 0.0;                         // > 0: the OU covariance factor (1 + rho) / (1 - rho) per track
    double partial_corr_tau_s = 0.0, partial_corr_eta = 0.25;   // > 0: the ColoredBias OU states (gsc-corrfus)
    bool partial_corr_consider = false;
    bool has_map_sigma_hv = false;                      // map_sigma_hv: the partial rows' map term (h, h, v), world
    double map_sigma_h = 0.0, map_sigma_v = 0.0;
    int partial_corr_map = 0;                           // 0 "iso", 1 "white", 2 "bias" (map_fusion.PARTIAL_CORR_MAPS)
    // LOST EXIT (map_fusion.py lost_exit_frames / lost_exit_margin, _lost_exit; default 0: off, lost is a latch without a
    // snap): a lost frame whose ranged rows with a normal match one opening uniquely under the filter's own covariance, on
    // lost_exit_frames frames in a row implying the same pose, sends those rows through the normal path
    long lost_exit_frames = 0;
    double lost_exit_margin = 13.8;
};

// map_fusion.solves_mid_plane: a fix of this method (or any rank-k partial: GSC is the only publisher of those) measures
// the gate's mid-plane centre (the amodal fallback's own PnP and pose head, GSC); every other method the face the camera sees
bool solves_mid_plane(const std::string& method, bool partial = false);
// map_fusion.row_cov_sigmas: (along, across) 1-sigma of a 3 x 3 covariance (row-major) about the ray u; false when not finite
bool row_cov_sigmas(const double* C, const V3& u, double& along, double& across);
// numpy.linalg.eigh / eigvalsh (LAPACK dsyevd, UPLO 'L', the reference LAPACK numpy links): eigenvalues ascending in w,
// eigenvectors the columns of Q (want_q). False: no convergence (numpy's LinAlgError).
bool np_eigh(const MatX& A, VecX& w, MatX* Q);
// map_fusion.to_mid_plane: a face fix moved GATE_DEPTH_HALF_M along its normal away from the camera (along the ray
// from the camera without a normal), in place; a mid-plane fix untouched. Sets mid (and pos_written when it moved).
void to_mid_plane(Sighting& s, const V3& cam_offset);

// map_fusion.pnp_length: the sighting's length is a PnP fit's range (*solvepnp, v2+pnp*)
inline bool pnp_length(const Sighting& s) {
    return s.method.find("solvepnp") != std::string::npos || s.method.find("+pnp") != std::string::npos;
}

struct InitResult {                    // init_from_gate's dict
    double t;
    long frame;
    std::string gate;
    V3 p0;
    double yaw0_deg, range_m;
};

class MapFusion {
   public:
    MapFusion(std::vector<Gate> gates, NoiseCfg noise, RelocCfg reloc, Settings st, V3 cam_offset);

    std::vector<Gate> gates;
    std::vector<std::string> labels;
    NoiseCfg noise;
    Reloc reloc;
    Settings st;
    V3 cam_offset;
    double assoc_n, tilt_max;

    std::map<long, std::deque<double>> hist;
    // with hist: each accepted fix's view (the camera's position from the gate), the directions it measured (world, columns;
    // a full fix the identity, a rank-k partial row its k directions, the rest zero) and whether it was a partial row
    struct ViewHist {
        V3 view;
        M3 Uw;
        int k;
        bool partial;
    };
    std::map<long, std::deque<ViewHist>> views;
    long n_offered = 0, n_accepted = 0, n_bearing = 0, n_reloc = 0, n_frames = 0;
    bool has_last_accepted = false;
    double t_last_accepted = 0.0;
    std::vector<RelocEvent> relocs;
    bool has_fused = false;            // map_fusion.py t_fused_us: the newest capture epoch a fix was fused at
    int64_t t_fused_us = 0;
    long n_late = 0;                   // sightings refused "late" (captured before an epoch already fused)
    long n_partial = 0, n_partial_accepted = 0;   // partial rows fused (not refused as duplicates) / accepted
    std::map<std::vector<long>, double> part_last; // partial_tau_s: track (opening ids) -> t_cap of its last fused row
    long n_oosm = 0, n_redo = 0;       // oosm: late groups fused out of sequence; later groups offered again for them
    ExitRun exit_run;                  // lost exit (map_fusion.py exit_run, n_lost_exit, lost_exits)
    long n_lost_exit = 0;
    std::vector<LostExit> lost_exits;

    // oosm: the state offer_group changes besides the filter's (map_fusion.py MapFusion._STATE), and the log of the groups
    // offered inside the window, oldest first: the group as offered and the state before it
    struct FusState {
        std::map<long, std::deque<double>> hist;
        std::map<long, std::deque<ViewHist>> views;
        long n_offered = 0, n_accepted = 0, n_bearing = 0, n_reloc = 0;
        bool has_last_accepted = false;
        double t_last_accepted = 0.0;
        std::vector<RelocEvent> relocs;
        std::vector<Hyp> hyps;
        bool has_fused = false;
        int64_t t_fused_us = 0;
        long n_late = 0, n_partial = 0, n_partial_accepted = 0;
        std::map<std::vector<long>, double> part_last;
        ExitRun exit_run;
        long n_lost_exit = 0;
        std::vector<LostExit> lost_exits;
    };
    struct OosmEntry {
        int64_t cap_us = 0;
        std::vector<Sighting> ss;
        bool has_lrp = false;
        double lrp[2] = {0.0, 0.0};
        FusState st;
    };
    std::vector<OosmEntry> oosm_log;
    FusState state() const;
    void restore(const FusState& s);
    bool oosm_ok(const Core& e, int64_t cap_us) const;
    FrameResult oosm(std::vector<Sighting>& ss, Core& e, int64_t cap_us, const double* level_rp);

    void reset();
    // map_fusion.py map_point over a frame: point_mid -> to_mid_plane on each, in place
    void map_points(std::vector<Sighting>& ss) const;
    double lost_s(double t_now) const;
    // `label` not a gate: throws ValueError("'x' is not in list"), as list.index
    std::optional<InitResult> init_from_gate(const std::vector<Sighting>& ss, Core& e, const std::string& label,
                                             double roll, double pitch, double max_range_m, double max_reproj_px);
    void start_lost(Core& e);
    void reset_pose(Core& e, const V3& p_new);
    FrameResult offer(std::vector<Sighting>& ss, Core& e, const double* level_rp);

   private:
    FrameResult offer_group(std::vector<Sighting>& ss, Core& e, int64_t cap_us, const double* level_rp);
    Record new_record(const Sighting& s, double sig_h) const;
    FrameResult offer_at(std::vector<Sighting>& ss, Core& e, double cap_s, int64_t cap_us, const double* level_rp,
                         bool stale);
    void ray(const Sighting& s, double& r, V3& u) const;
    // map_fusion.py _lost_exit: true when this lost frame leaves the latch, `keep` the usable entries (in their order) to
    // offer to the normal path, `label` the run's opening, `scale_n` the normal's scale they are scored on there
    bool lost_exit(const std::vector<Sighting>& ss, const std::vector<std::pair<size_t, size_t>>& usable, const Core& e,
                   double cap_s, std::vector<std::pair<size_t, size_t>>& keep, std::string& label, double& scale_n);
    double deweight(long g, double t_cap, const V3& view, const M3& Uw, int k, bool partial);
    // map_states (map_fusion.py, gsc-fbgate): each opening's ColoredBias key (negative: the C++ fusion's own ids; a 9t/9b stack
    // one key), the constant pool's size, the frame's map_sqrt_hv
    std::vector<int64_t> map_key;
    long cb_slots = 4;
    M3 msq = M3::Zero();
    void cb_enable(Core& e) const;
    void map_rec(Record& rec, const Core& e, long g) const;
    bool has_mcb = false;              // map_fusion.py _mcb_noise: this frame's body-frame map term (noise.has_map_hv)
    M3 mcb = M3::Zero();
    const M3* mcb_ptr() const { return has_mcb ? &mcb : nullptr; }

    // ---- partial sightings (map_fusion.py MapFusion(partial=True))
    std::vector<std::pair<long, long>> stacks;    // stacks_of: (i, j), i < j
    bool has_mcb_part = false;         // _mcb_part: map_cov_hv(R, map_sigma_hv) this frame
    M3 mcb_part = M3::Zero();
    M3 msq_part = M3::Zero();          // _msq_part (partial_corr_map "bias")
    struct PScored {                   // one matched partial row (_score_partials' dict)
        size_t si = 0, ri = 0;
        std::vector<long> gs;
        double nis = 0.0;
        int k = 0;
        MatX R, Hb, Hm;
        bool has_hb = false, has_hm = false;
    };
    long stack_partner(long g) const;
    long track_id(const std::vector<long>& gs) const;    // _track: a stack's first member, else the opening
    MatX partial_R(const Sighting& s) const;
    void partial_Rw_Hb(const Sighting& s, MatX& Rw, MatX& Hb, MatX& Hm, bool& has_hm) const;
    std::vector<PBias> row_bias(const std::vector<long>& gs, const MatX& Hb, const MatX* Hm, PBiasMode& mode) const;
    double partial_nis(const Sighting& s, const Core& e, const MatX& R, long g, const std::vector<long>* alias_gs,
                       const std::vector<long>& gs, const MatX* Hb, const MatX* Hm) const;
    double partial_ou(const std::vector<long>& gs, double t_cap) const;
    std::vector<PScored> score_partials(std::vector<Sighting>& ss, std::vector<Record>& records,
                                        const std::vector<std::pair<size_t, size_t>>& partials, const Core& e);
    void fuse_partials(std::vector<PScored>& ps, std::vector<Sighting>& ss, std::vector<Record>& records, Core& e,
                       double cap_s, int64_t cap_us, const std::set<long>& full_gates);
};

// map_fusion's module-level helpers
double py_mod(double a, double b);    // Python float a % b
double wrap(double a);
M3 rot_level(double roll, double pitch);
M3 rot_z(double yaw);
// map_fusion.map_cov_hv: R^T diag(h^2, h^2, v^2) R, R body -> world, element by element in the Python's order
M3 map_cov_hv(const M3& R, double h, double v);
// map_fusion.map_sqrt_hv (gsc-corrsig): R^T diag(h, h, v), one product per element; the body map of a unit world map error
M3 map_sqrt_hv(const M3& R, double h, double v);
void implied_pose(const V3& pos_body, const V3& normal_body, const Gate& g, int side, double roll, double pitch,
                  const double* yaw_filter, V3& p_out, double& yaw_out);
double pad_reproj_bar(const std::string& method, double max_reproj_px);
const Sighting* pad_candidate(const std::vector<Sighting>& ss, double max_range_m, double max_reproj_px);
double chi2(double conf, long dof);

}  // namespace mf
}  // namespace eskf
