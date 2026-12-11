// fusion_host.hpp -- the vision fusion's glue in C++: what onboard/start_sequence.py's
// StartSequence did around the map fusion each control tick, as one class an estimator node can
// own without Python (docs/architecture/cpp-port-and-ros2.md, module 4 and stage R1).
//
// Stage 2 ported the filter and MapFusion (map_fusion.hpp). Around them the sequence kept:
//
//   start_map          the fusion's state for a flight: nothing fused before the camera's pitch
//                      is known (--camera-pitch pad), the start pose still to come from gate 1
//   _poll_map          per frame of sightings: the pad's pitch measurement, the re-tilt, the
//                      start pose from the gate the drone is placed facing (and its check
//                      against --start-max-*), the offer, the `mapgate` record of every
//                      sighting, the `reloc`, `lost_exit` and `map_fixes` events; then the lost-fix landing
//                      rule and, every tenth tick, the `assoc` record
//   pad_pitch_frame    METHOD 5.4: the tilt correction from the frames of the start gate seen
//                      from the pad (map_fusion.pad_pitch's bisection, the median and the IQR)
//   start_pose_check   the start pose against the limits; out of them, the takeoff is refused
//
// The single gate's anchor (gate_hold.GateAnchor, _poll_gate's other branch) is not here: it is
// Python, and the map is what 0185 flew.
//
// Held to the Python by onboard/test_fusion_native.py: a second filter and map fusion driven
// through this class beside the flying sequence's own, every record, event and decision and
// the filter's state compared bit for bit.
#pragma once

#include <algorithm>
#include <array>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "../logging/topic_log.hpp"
#include "map_fusion.hpp"

namespace eskf {
namespace mf {

struct HostCfg {
    std::string init_gate;                   // str(--gate-map-init-gate); empty: none
    bool camera_pitch_pad = false;           // --camera-pitch pad
    bool no_start_pose_check = false;
    bool reloc_snap = true;                  // --gate-map-reloc snap
    long pad_pitch_frames = 0, gate_latch_k = 0;
    double pad_pitch_max_deg = 0.0, pad_pitch_iqr_deg = 0.0, pad_camera_height = 0.0;
    double pad_pitch_mount_deg = 0.0;        // --pad-pitch-mount-deg: the tilt the max is measured from
    double camera_tilt_rad = 0.0;            // camera_model.CAMERA_TILT_RAD: the file's tilt
    // --camera-tilt-planned-deg (se3's heading table is planned for this camera tilt): the takeoff is refused when the pad's
    // measured tilt is further than pad_tilt_tol_deg from it. The pattern names the table to fly (printf, one int: the tilt)
    bool has_planned_tilt = false;
    double pad_tilt_planned_deg = 0.0, pad_tilt_tol_deg = 2.5;
    double pad_tilt_step_deg = 5.0, pad_tilt_lo_deg = 0.0, pad_tilt_hi_deg = 45.0;
    std::string pad_tilt_pattern;
    double start_max_back_m = 0.0, start_max_ne_m = 0.0, start_max_d_m = 0.0, start_max_heading_deg = 0.0;
    double gate_lost_s = 0.0;
    double pad_max_range_m = 12.0;           // --pad-max-range-m: the furthest start gate the pad pitch and the start pose use
    double pad_max_reproj_px = 1.0;          // the pad rule's classical reprojection bar (map_fusion.PAD_MAX_REPROJ_PX); a SIMULATOR bundle may raise it
};

struct Frame {                               // one detector frame as the gate source hands it over
    double t_cap = 0.0;
    std::vector<Sighting> ss;
    double det_ms = 0.0;
    std::optional<std::array<double, 2>> level_rp;      // the FC's roll, pitch at the capture (rad)
};

struct LogRecord {
    std::string topic;
    std::vector<aigplog::Value> values;
};
using Event = std::pair<std::string, std::string>;

struct Fix {                                 // an accepted ranged fix: the course's handoff and crossing count
    std::string gate;
    double range_m;
};

struct PadPitch {                            // meta.json's camera_pitch
    double delta_deg, tilt_deg, file_deg, iqr_deg, range_m;
    long n;
    std::string gate;
    bool ok;
};

struct PollOut {
    std::vector<LogRecord> records;
    std::vector<Event> events;
    std::vector<Fix> fixes;
    std::optional<std::string> land;         // the landing the lost-fix rule asks for
};

// map_fusion.pad_pitch and retilt_sighting. The pad's bisection searches +-PAD_PITCH_SPAN_DEG about the file's tilt (the tilt the
// detectors are told); a frame whose correction is further off has no root and is dropped, so when the camera is further off than
// that, the frames that pass sit at the edge of the span and their median is not the camera's tilt: within PAD_PITCH_EDGE_DEG of the
// span the refusal says so instead of naming a table (audit 2026-12-05: 0185, camera +1.3, told +25, read +10.14 = 25 - 14.86)
constexpr double PAD_PITCH_SPAN_DEG = 15.0;
constexpr double PAD_PITCH_EDGE_DEG = 1.0;
std::optional<double> pad_pitch(const Sighting& s, double h_gate, double h_cam, const V3& cam_offset, double roll,
                                double pitch);
void retilt_sighting(Sighting& s, double d, const V3& cam_offset);
// StartSequence.banner's lines: upper-case but for what is in `backticks`, between rows of #
std::vector<std::string> banner_lines(const std::vector<std::string>& lines);

class FusionHost {
   public:
    FusionHost(HostCfg cfg, MapFusion* fusion, Core* filter);

    HostCfg cfg;
    // the wall-clock reading for `offer_ms` (the virtual clock's under the replay)
    std::function<double()> clock;

    // ---- the flight's state (StartSequence.start_map) --------------------------------------
    void start(double now);
    bool started = false;
    std::optional<double> pitch;             // nullopt: not measured yet; 0: the file's tilt
    std::vector<std::pair<double, double>> pitch_ds;     // (deg, range) of each pad frame
    double pitch_t0 = 0.0, map_t0 = 0.0;
    std::string pitch_gate, start_refused;
    std::optional<PadPitch> pad_pitch_rec;
    bool map_init_set = false;               // the start pose is in (or the fusion started lost)
    std::optional<InitResult> map_init;
    bool land_asked = false;

    // _poll_map: the frames since the last tick, then the tick's own rules
    PollOut poll(std::vector<Frame>& frames, double now, const std::string& phase, long loop_n, long det_frames,
                 double det_ms_last);
    // TAKEOFF's liftoff without a start pose: the relocaliser places it
    std::optional<Event> start_lost();
    void pitch_from_file() { pitch = 0.0; }

   private:
    void pad_pitch_frame(const Sighting* s, double h_gate, const std::optional<std::array<double, 2>>& level_rp,
                         PollOut& out);
    void start_pose_check(const InitResult& ii, PollOut& out);
    void banner(const std::string& kind, const std::vector<std::string>& lines, PollOut& out) const;
    MapFusion* mf_;
    Core* e_;
};

// The frames of one poll in capture order (stable: one producer's frames keep their order). Two producers (the primary detector and
// GSC) arrive interleaved; each frame is fused at its OWN capture time either way (the rewind), and offering them oldest first spares
// the out-of-sequence redo, or the "late" refusal once the window has moved on. The estimator node sorts every poll's frames with it.
inline void sort_by_capture(std::vector<Frame>& frames) {
    std::stable_sort(frames.begin(), frames.end(), [](const Frame& a, const Frame& b) { return a.t_cap < b.t_cap; });
}

}  // namespace mf
}  // namespace eskf
