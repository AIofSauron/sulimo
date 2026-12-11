// net_refine.hpp -- the main net's corners moved onto the image's own red edges (2026-11-21): V3's per-corner edge refiner
// (corners_refine.cpp, RefineCtx) run on the net's corners on the 960 tap, all of a frame's edges measured on the GPU in one call
// (gpu::refine_edges, the kernel V3's corner stage uses), the tap's half-pixel term added, V3's shift bar kept, and a corner whose
// refinement strips hold red that is not this detection's own ring (another gate's bar, a post, the stacked gate 9) abstains: it
// keeps the net's value. Offline go/no-go: tools/fullres_refine_study.py (branch work/fullres-refine-2026-11-21), on gollum 0135 and
// frodo 0200: the net's corners 2.77 -> 1.36 px median (1920 px), PnP normal 0.64 -> 0.28 deg, range 0.19 -> 0.05 %.
//
// The pieces, each the study's:
//   * which corner is attempted: present, with both of its square's neighbours present (the edge directions come from them); the
//     square needs three present corners. A corner without both neighbours keeps the net's value ('r').
//   * the refiner: RefineCtx on the square's own bbox (no mask: the red side is the ring side of each edge), refine_quad's per-corner
//     call and its shift bar, max(8 px, refine_max_shift_frac x the mean edge): past it, or no crossing line, the net's value stays.
//   * the half pixel: the tap's INTER_LINEAR resize puts tap pixel u's content at 2u + 0.5 of the 1920 frame, while the detector's
//     intrinsics are the 1920 ones x frame_scale (camera_model.py, no half-pixel term), i.e. read u as 2u. A corner measured on the
//     tap's pixels is therefore 0.5 (1 - frame_scale) tap px short of where the model puts it: added to every refined corner.
//   * the foreign-edge abstain: in the two strips the refiner reads along a corner's edges (20-80 % of the edge, +-0.6 ring
//     thicknesses across), the share of red pixels (R - max(G, B) above half the ring's own median) OUTSIDE the detection's own ring
//     (its two squares, dilated by max(2 px, 1.5 % of the side)). At or above `foreign_bar` (0.10) the corner keeps the net's value.
//     One generic rule, no gate-9 case: another gate's bar, a post and a second near-parallel edge are all red outside the ring.
//   * the range cap: a detection whose apparent range (the depth from its outer square's side -- the larger mean of its two pairs
//     of opposite edges -- by similar triangles, along the ray through the square's centre; the opening's when the outer square is
//     short of three corners) is past `max_range_m` keeps the net's corners.
//     Measured (2026-11-21): the labels (<= 6.6 m) give refined 0.91 px against raw 2.35 (1920 px, per axis), and the ml_gsc bar's
//     single-frame PnP gains hold to ~14 m on frodo 0200 and gollum 0135; past it, on oblique far gates (the gate's white side
//     bar, the board's bottom at the floor, logo text in the strips), a corner's two edge lines can be the wrong edges and the
//     range moves by 1-2 % (frodo 0200 gates 7 and 8, 15-18 m: 8 new wrong fixes). Unmeasured there, so not refined.
//
// Per corner the outcome is a flag (net_corner_code): '-' absent, 'r' not attempted (a neighbour missing), 'R' refined, 'n' the
// refiner found no edge line, 's' past the shift bar, 'f' the foreign-edge abstain, 'd' past the range cap. NetStage records them on every sighting.
#pragma once

#include <array>
#include <limits>
#include <vector>

#include <opencv2/core.hpp>

#include "gate_v2_core.hpp"

namespace gv2 {

enum class NetCorner : char { Absent = '-', Raw = 'r', Refined = 'R', NoEdge = 'n', Shift = 's', Foreign = 'f', Far = 'd' };

struct NetRefineConfig {
    bool on = false;                  // the struct's default: off (the node's net_refine, run_file.NODE_PARAMS, is the flying value)
    bool gpu = true;                  // the edges on the GPU (gpu::refine_edges); false: the CPU (offline A/B, tests). The same corners
    double foreign_bar = 0.10;        // net_refine_foreign_bar: the foreign share at which a corner abstains
    double tap_offset_px = 0.25;      // 0.5 (1 - frame_scale), tap px: the net section's frame_scale (ml::stage_config)
    double max_range_m = 14.0;        // net_refine_max_range_m: past this apparent range the net's corners stay ('d'); 0 = no cap
    // the per-corner noise, native (1920) px, measured on non-0185 real logs: the PnP weights (1 / sigma^2) of a fit that mixes
    // refined and unrefined corners, and the pose covariance's per-corner scale (refined / raw)
    double sigma_raw_px = 2.3;        // net_refine_sigma_raw_px
    double sigma_refined_px = 0.9;    // net_refine_sigma_refined_px
};

// one instance's corners, tap px, NaN absent; frame() writes the refined ones in place
struct NetRefineCorners {
    std::array<cv::Point2d, 8> uv;
    std::array<cv::Point2d, 8> raw;   // the corners as given (frame() copies uv here first)
    std::array<NetCorner, 8> flag;
    std::array<float, 8> foreign;     // the foreign share (NaN: untestable, or not asked)
    std::array<float, 8> shift;       // tap px the refiner moved the corner (NaN: not measured)
    NetRefineCorners();
};

struct NetRefineStats {
    int attempted = 0, refined = 0, no_edge = 0, shift = 0, foreign = 0, far = 0;
    int gpu_edges = 0;                // edges sent to the GPU this frame
    bool gpu_failed = false;          // the GPU call returned false: the CPU measured (the node reports it as an error)
    double ms_foreign = 0.0, ms_plan = 0.0, ms_gpu = 0.0, ms_finish = 0.0, ms_total = 0.0;
};

class NetRefiner {
public:
    NetRefiner(const Cam& cam, const CornerConfig& cfg, const NetRefineConfig& rc);
    // every instance of the frame: the foreign shares, then all the attempted corners' edges in ONE GPU call, then each corner's
    // two line fits and join (RefineCtx, from the GPU's passes), the shift bar, the half-pixel term
    void frame(const cv::Mat& img_bgr, std::vector<NetRefineCorners>& inst, NetRefineStats& st) const;
    const NetRefineConfig& config() const { return rc_; }

    // the foreign-edge measure of the eight corners of one detection (tap px, NaN absent): the share of foreign red in the worse
    // of each corner's two refinement strips; NaN where untestable (no complete square to build the ring from, no red plateau,
    // or the corner absent). `k` = inner / outer side.
    static std::array<float, 8> foreign_shares(const cv::Mat& img_bgr, const std::array<cv::Point2d, 8>& uv8, double k);

    // the pose of `sol`'s corners re-fitted with per-corner weights w8 (1 / sigma^2): Levenberg-Marquardt from sol's own pose over
    // the corners sol.used_mask holds. false: not done (fewer than 4 corners, no improvement, a singular step)
    static bool weighted_refit(const std::array<cv::Point2f, 8>& uv8, const std::array<double, 8>& w8, double inner_m, double outer_m,
                               const Cam& cam, SubsetSolution& sol);

private:
    Cam cam_;
    CornerConfig cfg_;
    NetRefineConfig rc_;
};

}  // namespace gv2
