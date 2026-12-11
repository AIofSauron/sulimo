// The hardened ("v2") gate path in C++, with no Python in it: gate_v2_native.cpp binds it.
//
//   flight_client/gate_segment_v2.py        -> Segmenter          (segment_v2.cpp)
//   flight_client/gate_corners_v2.py        -> CornerExtractor    (corners_v2.cpp, ...)
//   flight_client/gate_verdict_v2.py        -> Judge              (verdict_v2.cpp)
//   flight_client/gate_localize_filter_v2.py-> LocalizeFilter     (filter_v2.cpp)
//
// The Python stays the reference and the default; this reproduces it operation for operation.
// Every threshold is a struct field with the SAME NAME and the same default as the Python
// dataclass, and flight_client/gate_v2_native.py overwrites each one from the Python config
// object it was handed, so Python remains the one source of truth. Where a comment says
// "py:" it quotes the line being reproduced.
//
// Conventions (as native/detector/gate_core.hpp):
//   * OpenCV types, C++17, no Python, single-threaded, deterministic.
//   * numpy's reduction orders come from ../detector/npcompat.hpp (npc::).
//   * a Python `None` is std::optional, or an empty cv::Mat / vector where the Python
//     itself tests emptiness.
//   * bbox is (x1, y1, x2, y2) with x2/y2 EXCLUSIVE everywhere (py gate_segment_v2:685).
//   * SLOT ORDER IS INNER FIRST: 0..3 inner TL,TR,BR,BL; 4..7 outer TL,TR,BR,BL (D-01).
#pragma once
#include <array>
#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>

#include "upright.hpp"

namespace gv2 {

class WorkPool;   // threads_v2.hpp: the per-candidate / row-band thread pool (0 threads = serial)

using Pts2f = std::vector<cv::Point2f>;   // what GateCandidate carries (py float32)
using Pts2d = std::vector<cv::Point2d>;   // what the corner code computes in (py float64)

constexpr int kTL = 0, kTR = 1, kBR = 2, kBL = 3;
extern const char* const kSlotNames[8];   // "inner TL" ... "outer BL"

// ==========================================================================
// Camera -- undistort/redistort bound to the CALLER's K and dist
// (py gate_corners_v2._Cam; K/dist come from flight_client/camera_model.py on the
// Python side and are passed in at construction. Nothing here reads a JSON file.)
// ==========================================================================
struct Cam {
    cv::Matx33d K = cv::Matx33d::eye();
    cv::Mat dist;        // 1xN CV_64F. EMPTY means the Python's `self.dist is None`,
                         // which is `dist is None or not np.any(dist)`.
    int w = 0, h = 0;

    Cam() = default;
    Cam(const cv::Matx33d& K_, const cv::Mat& dist_, int w_, int h_);
    bool has_dist() const { return !dist.empty(); }

    // Observed pixels -> ideal-pinhole pixels, same K. Identity with no distortion.
    // Points far outside the frame are returned unchanged (py _Cam.undistort).
    void undistort(const Pts2d& in, Pts2d& out) const;
    void redistort(const Pts2d& in, Pts2d& out) const;
    Pts2d undistort(const Pts2d& in) const;
    Pts2d redistort(const Pts2d& in) const;
    cv::Point2d undistort1(const cv::Point2d& p) const;
    cv::Point2d redistort1(const cv::Point2d& p) const;
};

// ==========================================================================
// The strong mask: gate_detector._red_gate_mask.
// Implemented by REUSING the classical port (native/detector/detect.cpp,
// gn::Core::red_gate_mask), so the two paths cannot drift; mask_v2.cpp is the adapter.
// ==========================================================================
struct HsvRange6 {   // one (lo, hi) pair of gate_detector._BRIGHT_RED_RANGES
    int lo[3], hi[3];
};

struct MaskConfig {                       // py gate_detector's module globals
    int red_dom_margin = 30;              // _RED_DOM_MARGIN
    int red_dom_min_r = 45;               // _RED_DOM_MIN_R
    std::vector<HsvRange6> bright_ranges; // _BRIGHT_RED_RANGES
    bool c2seg = true;                    // DET_C2SEG
    bool c2hyst = true;                   // DET_C2HYST
    bool c2bloom = false;                 // DET_C2BLOOM
    double chroma_min = 0.35;             // _RED_CHROMA_MIN
    int blown_min = 200;                  // _BLOWN_MIN
    cv::Mat k5;                           // _K5, CV_8U
};

class RedMask {
public:
    explicit RedMask(const MaskConfig& c);
    ~RedMask();
    RedMask(const RedMask&) = delete;
    RedMask& operator=(const RedMask&) = delete;
    cv::Mat compute(const cv::Mat& img_bgr) const;            // 0/255 CV_8U
    void compute(const cv::Mat& img_bgr, cv::Mat& out) const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// The GPU dense stage (native/detector_v2/cuda/mask_cuda.hpp; item 3 of the parallelism
// pass): the strong mask's pixel pass + k5 closes and the hysteresis head + its close run
// as CUDA kernels when the module was built with GATE_V2_CUDA=1 and a device is present,
// integer-exact ports of the CPU law (the self-test proves pixel identity). The CPU is the
// default without the build flag and the fallback at run time; this switch turns the GPU
// path off even when it is available (DET_V2_GPU=0 from Python). Process-wide; read at
// every frame, so it can be flipped between frames.
void set_dense_gpu(bool on);
bool dense_gpu();                 // requested AND available
const char* dense_gpu_status();   // gpu::status(), e.g. "cuda: not built"
// One line for a report / the run bundle: which of V3's stages run on the GPU this frame (the switch and the build), e.g.
// "v3_cuda on: strong mask, hysteresis, chroma and dominance passes on cuda: NVIDIA ... (sm_89) ..." or "v3_cuda off (CPU); ...".
std::string v3_cuda_status();
// v3_cuda's NON-exact stages (2026-11-16, Neel: "move as much as you can to the GPU, its ok if its not bit perfect as long as it
// works"): GPU connected components, batched FP32 solves and the like, judged on the works bar (docs/runbooks/fly-v3.md) instead of
// byte identity. On with v3_cuda (FrameDriver), off on the exact CPU reference and by default (pybind / Python tools). Unlike
// dense_gpu() it does not require a device, so a CPU stand-in of a GPU stage follows the same switch. Process-wide, per frame.
void set_v3_fast(bool on);
bool v3_fast();
// vision_node's startup rule (Neel 2026-11-17: "fail if it can't find the cuda ... it's going to silently pass over a core
// feature"): with v3_cuda on, V3 needs the CUDA build (gpu::built(): not the stub of -DAIGP_CORE_CUDA=OFF) and a device that came
// up (gpu::available() and the classical lane's gpu::lane_available()); else the node refuses to start with this reason instead of
// running on the CPU. "" when V3 may start (always, with v3_cuda off). The first form is the rule alone (tests), the second this
// process's build and device.
std::string v3_cuda_startup_error(bool v3_cuda, bool built, bool available, const std::string& status);
std::string v3_cuda_startup_error(bool v3_cuda);
// The same facts as one JSON object for the bundle and the self-check (mode_probe --v3-gpu-info): {"v3_gpu_built": true|false,
// "cuda_device": true|false, "v3_cuda": .., "v3_cuda_active": .., "status": "..", "error": ".."}
std::string v3_gpu_info_json(bool v3_cuda);
// Under v3_fast(): the corner stage's fixed-size solves and camera model (detector_v2/corners_pose_fast.hpp) instead of
// OpenCV's. On by default; v3_gsc_bench --v3-fast-solve 0 turns them off (with v3_fast() still on) for an A/B on one
// binary. v3_fast_solve() is v3_fast() AND this switch.
void set_v3_fast_solve(bool on);
bool v3_fast_solve();
// Under v3_fast() and with the GPU present: the segmentation's connected components on the GPU (cuda/mask_cuda.hpp hyst_seg) --
// hysteresis_mask's grow (its components, keep / drop, low-fill closes) and the components of the mask it makes and of the strong
// mask in the hysteresis' one launch, and segment_from_mask's contours traced per component in its own crop (on the pool) from them
// instead of two full-frame cv::findContours. The same contours, so the same candidates (test_v3_gpu_comps). v3_gsc_bench
// --v3-gpu-comps 0|1 for an A/B on one binary. v3_gpu_comps() is v3_fast() AND this switch AND dense_gpu().
void set_v3_gpu_comps(bool on);
bool v3_gpu_comps();
// Under v3_fast() and with the GPU present (2026-11-21): the corner stage's edge refiner measures the quad ranking's corners of
// every candidate of a frame on the GPU in one call before the extractions (CornerExtractor::plan_refine, gpu::refine_edges),
// instead of on the CPU one corner at a time. The same corners bit for bit (test_v3_cuda RefineEdgesOnGpu). v3_gsc_bench
// --v3-gpu-refine 0|1 for an A/B on one binary. v3_gpu_refine() is v3_fast() AND this switch AND dense_gpu().
void set_v3_gpu_refine(bool on);
bool v3_gpu_refine();
// Under v3_fast() and with the GPU present (2026-11-18): the strong mask's chroma hysteresis (gn::Core::hysteresis, the envelope
// flood) on the GPU, in the strong mask's own launch (cuda/mask_cuda.hpp red_gate_mask_hyst) -- the same set, so the same bytes
// (test_v3_cuda StrongHysteresisOnGpu). v3_gsc_bench --v3-gpu-mask-hyst 0|1 for an A/B on one binary. v3_gpu_mask_hyst() is
// v3_fast() AND this switch AND dense_gpu().
void set_v3_gpu_mask_hyst(bool on);
bool v3_gpu_mask_hyst();

// gate_verdict_v2.red_dominance_f32 / gate_corners_v2.red_dominance_f32: R - max(G, B) as
// float32 (the two are the same function; both are ported once, here).
void red_dominance_f32(const cv::Mat& img_bgr, cv::Mat& out);
cv::Mat red_dominance_f32(const cv::Mat& img_bgr);
// The same, its rows split over `pool` (threads_v2.hpp) when it has more than one thread;
// per-pixel, so the result is identical. Null pool = the serial pass.
void red_dominance_f32(const cv::Mat& img_bgr, cv::Mat& out, WorkPool* pool);

// ==========================================================================
// 1. Segmentation -- flight_client/gate_segment_v2.py
// ==========================================================================
struct SegmentConfig {   // py gate_segment_v2.SegmentConfig, field for field
    int border_margin_px = 2;
    double min_area_px = 100.0;
    int hyst_dom_margin = 10;
    int hyst_min_r = 80;
    double hyst_chroma_min = 0.10;
    int lowfill_close_px = 9;
    double opening_min_frac = 0.05;
    double secondary_opening_min_frac = 0.02;
    double opening_centre_tol = 0.15;
    double opening_resolvable_side_px = 70.0;
    double concentric_k = 1.4986 / 2.69875;
    double band_tol = 0.25;
    double signage_aspect_no_hole = 2.5;
    double signage_min_solidity = 0.65;
    double max_aspect_with_hole = 8.0;
    // --- ported knobs (seeder MULTIGATE_DEFAULTS)
    double hyst_low_fill = 0.6;
    double min_aspect = 0.25;
    double opening_annulus_min_fill = 0.5;
    double opening_halo_max_red = 0.5;
    double opening_halo_start = 0.10;
    double opening_halo_width = 0.15;
    // --- a gate seen THROUGH another gate's opening (D-79)
    double nested_gap_start = 1.15;
    double nested_gap_end = 1.45;
    double nested_gap_max_red = 0.78;
    double clipped_centre_tol_mult = 2.0;
    double junk_keep_dilate_frac = 0.08;
    double junk_min_excess_px = 8.0;
    // --- C++-ONLY from here down: the upgrades of xsession_report.md, which the frozen
    //     Python does not have. gate_v2_native.py's _SEG_FIELDS does not carry them, so a
    //     core built from the Python config keeps these defaults (that is deliberate: the
    //     field-set check pairs the Python's dataclass with the fields above, only).
    //
    //
    // --- proposal 4: printing on a gate's own panel, killed at emission instead of after
    //     extract_corners and its PnP. The white checker dots bloom through the bright-red
    //     ranges of the mask as small hole-less blobs (0077/1839: six of them, 40-54 px,
    //     solidity 0.94-0.98, each fitted as an 8-corner gate at 99 m). A gate standing in
    //     the world has background around it; a dot has the panel it is printed on.
    //     Applied only to a hole-less, UNCLIPPED candidate: a candidate with an admitted
    //     opening is exempt, and outside a clipped candidate there is no image to measure.
    bool panel_print_kill = true;
    // Two bands, as multiples of the candidate's own fitted quad about its centroid. The
    // first band outside the blob is NOT red even for a dot -- the bloom that separates the
    // dot from the panel in the mask sits there -- and one band is not enough because the
    // checker's neighbours are themselves holes, so the panel is only found further out.
    double panel_print_band1_start = 2.0;
    double panel_print_band1_end = 3.0;
    double panel_print_band2_start = 3.0;
    double panel_print_band2_end = 4.5;
    // Every one of the four sides, in BOTH bands. MEASURED (2026-09-19) on 2,656 hole-less
    // unclipped candidates over 0044/0077/0078/archer/walkabout: a candidate that covers a
    // labelled gate reads <= 0.10 on its worst side in both bands (n=1,109 label-covering
    // and larger-than-80-px candidates, none above 0.10), printing reads 0.31-0.52. 0.25
    // sits between them and killed 22-51 % of the hole-less population per session with
    // zero label-covering candidates lost.
    double panel_print_min_side_red = 0.25;

    // ------------------------------------------------------------------ round 2 (2026-09-20)
    // A GATE HAS EXACTLY ONE OPENING, and it is a square of side `concentric_k` x its outer
    // side, concentric with it. Everything below follows from that sentence plus "the frame
    // is opaque"; no pixel constant and no per-session number is involved.
    //
    // (1) ONE-OPENING MERGE. When a gate standing behind this one is joined to it in the
    //     mask, the bridge cuts this gate's opening into pieces. Each piece can still be big
    //     enough and centred enough to be admitted as an opening of its own, and
    //     split_component then divides THIS gate's ring between them and fits each half as a
    //     whole gate (0125 f486/f521: 10-41 px reprojection, 6.2 / 9.9 m). Pieces of one
    //     opening are recognised without any new number: their bbox union is square (aspect
    //     within band_tol of 1) and matches concentric_k x the component's own outer size
    //     within band_tol, while no piece is square on its own. Two genuinely separate gates
    //     merged side by side (D-81a) each have a square opening, so they never merge here.
    bool one_opening_merge = true;
    // ROUND 8a. The round-2 merge only joined openings that were NOT square, which misses the
    // commonest bridge of all: a far gate's bar crossing this gate's opening leaves TWO SQUARE
    // halves (0125 f614: two ~46 px squares of a 128 px opening). The condition the geometry
    // actually states is "neither alone IS the opening": an opening is complete on its own when
    // it is square AND its side is the one this component's outer size predicts. Two genuinely
    // merged gates each have a complete opening and still split. Off = the round-2 behaviour.
    bool one_opening_merge_partial = true;
    // (2) A CENTRED HOLE THAT IS TOO SMALL TO BE THIS GATE'S OPENING is something seen
    //     THROUGH the opening, and must face the nested witnesses (D-113) like any other.
    //     classify_holes only reaches them `if (!centred)`, so a far gate sitting near the
    //     middle of the near gate's opening was admitted as a second opening of it. "Too
    //     small" is again the gate's own geometry: below (1 - band_tol) x the predicted
    //     opening side it cannot be this component's opening.
    bool nested_test_centred = true;
    // (3) OCCLUSION. A far gate's opening that comes closer to the enclosing opening's
    //     boundary than the far gate's OWN BAR WIDTH is being cut by the near, opaque frame:
    //     a 2.69875 m frame around a 1.4986 m opening has a (2.69875-1.4986)/2 = 0.600075 m
    //     bar, i.e. (1 - concentric_k)/2 = 0.2224 of the outer side at every range, viewpoint
    //     and tap. A square fitted to a quad with one side unobserved has an UNOBSERVABLE
    //     yaw: measured on 0123 the normal wanders -43..+34 deg while the truth is near
    //     frontal. Such a candidate is therefore published BEARING-ONLY (its centre is a true
    //     bearing on a correctly identified far gate, which the map can use) instead of with
    //     a trusted pose, and instead of being deleted.
    bool nested_occlusion_bearing_only = true;
    double nested_cut_tol_frac = (1.0 - 1.4986 / 2.69875) / 2.0;   // the far gate's own bar
    // ROUND 6: a NON-SQUARE opening may not band-limit a SQUARE component (segment_v2.cpp).
    // The gate's opening is a 1.4986 m square; a non-square admitted opening is a partial view
    // of it, so predicted_outer underestimates and the merged_junk cut would saw one gate in
    // half. Off = the behaviour before round 6.
    bool partial_opening_no_cut = true;
    // --- the hysteresis grow is MONOTONE in candidates (segment_v2.cpp, "strong restore")
    //
    // GEOMETRY. A gate is one opaque square frame, so the pixels of ONE gate are one
    // connected red region with nothing else attached to it. `hysteresis_mask` exists to
    // close BREAKS in that region: it seeds on the shipping red mask (the very mask the
    // classical detector segments) and adds the weaker-red pixels 8-connected to it, so a
    // ring the shipping mask only half found comes back whole. Adding pixels can only make
    // the evidence about a gate better -- but it can make the OBJECT worse: two red things
    // the shipping mask keeps apart become one grown component, and every stage after it
    // (the opening test, the nested-gate carve-out, the merged-junk band limit, the
    // two-opening split) then works on something that is not a gate. The gate leaves the
    // segmenter either SWALLOWED (one hole-less slab that spans it) or SHREDDED (a fragment
    // of itself), and in both cases v2 has no candidate at the gate's own extent while v1,
    // segmenting the shipping mask alone, has one.
    //
    // So: the grow may ADD a candidate, it may never REMOVE one. Every connected component
    // of the shipping mask big enough to be a gate must still be represented by a candidate
    // AT ITS OWN EXTENT; where it is not, it is entered as a candidate exactly as the
    // shipping mask has it -- deliberately untouched by the grow's splits, since it is the
    // grow's splits that lost it.
    //
    // "Represented" is intersection-over-union above `strong_restore_iou` with some
    // candidate's bbox: one blob at one extent. It is a pure ratio -- no pixels, no metres,
    // no range -- so it holds at any apparent size, and 0.5 is the same bar the comparison
    // harness uses for "the same blob".
    bool strong_restore = true;
    double strong_restore_iou = 0.5;
    // Only a WHOLE candidate can represent a shipping-mask component. A candidate the grow
    // own splits produced -- band-limited off a merged blob (`merged_junk`), split off a
    // multi-opening component (`split_from`), or carved out as a gate seen through another
    // gate opening (`carved`) -- is a PART by construction, and a part does not measure the
    // whole it was cut from: every range v2 emits is fx * outer_m / side read off the
    // candidate own outer side, so a candidate spanning four fifths of a blob reads a range
    // a quarter too far and the blob is lost exactly as if it had never been segmented.
    // Clipping is deliberately NOT part of this test: it is a fact about the image border,
    // not about being carved, and a clipped component restores to an equally clipped
    // candidate, which would only duplicate it.
    // ------------------------------------------------------- STACKED DOUBLE GATE (2026-09-20)
    // Some course positions stand one gate directly above another (the double gate of
    // Drone_Race_Track_Gate_Coordinates_with_doublegate_5800.pdf). Their two red frames touch,
    // so the mask hands the segmenter ONE component spanning both, and every stage after it
    // measures a thing that is not a gate: the range law is fx * outer_m / the candidate own
    // outer side, so a blob two gates tall reads a range half of what it is.
    //
    // THE FIRST VERSION OF THIS RULE CUT BY ASPECT -- a component about twice as tall as it is
    // wide was replaced by the two halves of its BBOX -- and it was measured NET SUBTRACTIVE
    // (tools/replay/reports/v1v2_stack20 against _nosplit) for two reasons that are the same
    // reason twice: the bbox midpoint is not where the gates part, so neither half carries a
    // whole opening, and with no opening of its own each half faces the concentric-ring
    // evidence with nothing to offer and is refused downstream. A single gate seen nearly
    // edge-on has the same aspect as a stacked pair, so the aspect band also fired on gates
    // that were not stacked at all.
    //
    // THE RULE IS NOW READ OFF THE OPENINGS, which is where the geometry actually is. A gate
    // is an opaque square frame with exactly ONE square opening concentric with it, of side
    // `concentric_k` x its outer side; two such frames stacked directly therefore put two
    // square openings one above the other, in the same columns, with their centres exactly ONE
    // OUTER SIDE apart (1.4986 m opening in a 2.69875 m frame: the centre spacing IS the frame
    // side), and the rows between the two openings are the two frames' shared bars -- solid
    // red, with no background anywhere in them. So, for a component taller than it is wide
    // with at least two admitted openings (`classify_holes`), two openings are one stacked
    // pair when
    //   (a) their horizontal centres overlap (each centre inside the other's x range),
    //   (b) each is square within `band_tol` -- the repo's own `square_ish`,
    //   (c) their vertical centre separation agrees, within `band_tol` (the same
    //       `within_band` the one-opening merge and the band limit use), with the outer side
    //       EACH opening implies on its own: opening side / concentric_k, and
    //   (d) the rows between them are at least `stacked_band_red_min` mask-red -- the annulus
    //       fraction law of VerdictConfig::ring_red_frac_min, the same 0.60, which is what
    //       separates two frames that TOUCH from two separate gates at different depths that
    //       merely overlap in the image (background shows between those).
    // The cut is then the MIDDLE OF THAT RED BAND, not the bbox midpoint, and each half is
    // handed its OWN opening explicitly, so the ring test, the corner stage and the PnP run on
    // each half exactly as they run on any other candidate, and the range each half reports is
    // opening side / concentric_k -- its own gate's outer side, not the pair's.
    //
    // Every quantity above is a RATIO of the openings' own sizes: no pixel constant, no metre,
    // no per-session number, so it holds at every apparent size. Both halves are marked WHOLE
    // (not `carved`, no `split_from`), because each IS a whole gate: a part would be discounted
    // by the strong restore and by the verdict, and would be asked to measure something it is
    // not. Height only -- w/h ~ 2 is the SIDE-BY-SIDE merge (D-81a), which has its own
    // machinery and is deliberately left alone here.
    bool stacked_pair_split = true;
    // The share of the rows between the two openings that must be mask-red for them to be two
    // frames that touch. NOT a fresh threshold: it is VerdictConfig::ring_red_frac_min, the
    // annulus fraction law measured flat at 0.87 +/- 0.03 over a 4.5x range of scales with
    // fragments at 0.21-0.45 (round 9). A fraction, so it is scale-free like the rest.
    // It is also the BAND/VALLEY line of the row-profile reading below, for the same reason:
    // a shared bar spans the component's whole width, an opening leaves only the two side
    // bars, (1 - concentric_k) = 0.44 of it, and less when one of them is missing.
    double stacked_band_red_min = 0.60;

    // THE SECOND READING OF THE SAME PAIR: THE RED ROW PROFILE.
    //
    // The rule above needs the mask to ENCLOSE both openings, and the mask does not always
    // do it. MEASURED, 0134_auto f1530 (t = 51.0 s, the pair at ~22 m): the grown mask holds
    // both gates in ONE 62x144 component, but the LEFT BAR of each gate is missing from it,
    // so neither opening is a closed hole and `classify_holes` admits a single 12x10 scrap.
    // The opening rule cannot fire, and the component goes on to be measured as one gate --
    // the exact failure the split exists to prevent. Inside 20 m (past which nothing is
    // published at all) a gate of this pair is >= 86 px, so its STRUCTURE is there to be
    // read even when a bar is not.
    //
    // Read it off the ROW PROFILE of the component's own pixels inside its bbox: the share
    // of each row that is this component. Two frames one on the other put THREE red bands --
    // the top bar, the two shared bars in the middle, the bottom bar -- separated by TWO low
    // valleys, the two openings. A single gate, however foreshortened, puts TWO bands and
    // ONE valley, and that is what tells them apart. A component is a stacked pair when
    //   (0) it is taller than wide and at least two gates tall for its width -- a yaw only
    //       ever foreshortens the width, so the outer side is at least the width and a pair
    //       is at least 2 x it, with `band_tol` the slack;
    //   (1) exactly TWO valley runs are as long as the opening ONE GATE OF THE PAIR
    //       implies -- concentric_k x HALF THE HEIGHT, less band_tol; a single gate gives
    //       one, and three or more is not this geometry.
    //       THE SCALE IS THE HEIGHT. A pair is two outer sides tall, so one gate's outer
    //       side is H/2, and a yaw foreshortens the width but never the height: H/2 is the
    //       one length of this object that does not move with the viewpoint. Sizing the run
    //       from the WIDTH lost 0044_manual_fuck_wifi f1770, where the 70x129 component's
    //       two valleys measure 30 and 28 rows against the 29.2 px a 70 px width calls for
    //       -- the second opening one pixel short, one run left, no pair. Against H/2 the
    //       same rule asks for 26.9 px and both valleys clear it;
    //   (2) the two valleys agree with each other within `band_tol` (`within_band`);
    //   (3) each valley, read as one gate's opening, makes the component exactly TWO GATES
    //       tall: 2 x valley / concentric_k agrees with the component's own height within
    //       `band_tol`. This is what the WIDTH cannot do on its own -- at f1530 the valleys
    //       measure 42 and 38-39 px against the 33-34 px the 60-62 px width implies, because
    //       the width is foreshortened by the yaw and the height is not;
    //   (4) every row between the two valleys is a band row, and that middle band is the two
    //       frames' shared bars: (1 - concentric_k) x HALF THE HEIGHT, within `band_tol`
    //       (f1530: 31-32 px measured against 32.0; f1770: 34 against 28.7). Predicted from
    //       H/2 and not from the valleys for the reason (1) gives and one more: the mask's
    //       hysteresis grow FATTENS every red band and eats into the openings from both
    //       sides, so the valleys UNDER-measure and the band OVER-measures, and the two
    //       errors compound. At f1770 the valleys imply 23.2 px for a band that measures 34
    //       -- 1.47x, refused -- while the height implies 28.7, which is 1.19x and is what
    //       the object is;
    //   (5) there is at least one band row above the first valley and one below the second,
    //       so there are three bands and not two. Only EXISTENCE: at f1530 the top bar
    //       survives in the mask over 8 rows of the 15 px it should be, and demanding its
    //       full height is the brittleness this reading is here to remove.
    // The cut is the middle of the middle band, as above. NO OPENING IS CLAIMED for either
    // half -- not having one is the premise -- so each is built exactly as any other
    // opening-less candidate is, and its outer side is the one its OWN valley measures
    // (valley / concentric_k), which is a measurement of the gate rather than of the bbox.
    //
    // The openings win when they can: this reading is only consulted when the rule above
    // cannot fire. It is decided EARLY in the component loop -- before the no-opening,
    // signage and panel-print kills and before the aspect kill -- because a blob two gates
    // tall is exactly what those stages are least able to judge.
    //
    // AND BEFORE THE NESTED CARVE, when there is one to make. At 0044 f1770 both of the
    // pair's openings are refused by the HALO test (ring fill 0.98, background gap 0.37 and
    // 0.53) and admitted as NESTED gates instead; the carve then removes each one's
    // predicted outer square from the component, leaving 1190 of its 8002 ring pixels, and
    // the row profile of what is left is one long valley. The reading is therefore taken on
    // the component's OWN UNCARVED pixels whenever holes of it are about to be carved --
    // and only then, so a component with no nested hole meets it exactly as before. Nothing
    // is relaxed: a near gate with a far one seen through its opening is roughly square, and
    // (0) refuses it before anything else is measured.
    // ---- DET_V3_SEG_CHROMA (docs/V3_XRAY.md 5f): the SHADED ring in hysteresis_mask --------
    // C++-only, OFF by default. The weak test the strong mask grows into needs R >= hyst_min_r
    // (80), an absolute level; in sun the ring's shaded side falls under it (and under the strong
    // mask's R >= 45) while its chromaticity is unchanged. With this on, a pixel ALSO joins the
    // weak test when, on tone-linearised channels (corners_refine.cpp tone_lut_v3):
    //   r = R / (R + G + B) >= chroma_r_min, |hue| <= chroma_hue_deg (red = 0), and
    //   R - max(G, B) >= chroma_noise_k * sqrt(a R + a max(G, B) + 2 b)   (the noise model).
    // It only ADDS weak pixels, and hysteresis keeps a weak component only when it holds a strong
    // pixel, so the output is a SUPERSET of the flown mask's on every frame, by construction.
    // a / b: tools/learned/augment/sensor.py's fitted 0185 noise (learned-detector-blur 31428d0),
    // sigma^2 = a I + b in linear DN.
    bool chroma_shade = false;
    double chroma_r_min = 0.55;
    double chroma_hue_deg = 25.0;
    double chroma_noise_k = 4.0;
    double chroma_noise_a = 1.82e-2;
    double chroma_noise_b = 0.0;
    // The cheap gate (PipelineV2::segment): the second segmentation runs on a frame only when,
    // around some strong-mask component (its bbox grown by half its size), the chroma test adds
    // at least chroma_gain_min x that component's own pixel count; and of its candidates only
    // those with no flown candidate on the same blob (IoU > 0.5), or chroma_grow_min x the area
    // of the flown one they overlap most, are kept (default 1 = off). 0 / 1 = no gate (every frame, every candidate
    // not pixel-identical -- the measured first version).
    double chroma_gain_min = 0.60;
    double chroma_grow_min = 1.0;
    // ...and the chroma segmentation runs only on what the chroma test CHANGED: its hysteresis
    // mask's components that hold a pixel the flown mask lacks (the rest are the flown mask's
    // own components, whose candidates are the flown ones again). false = the whole mask.
    bool chroma_changed_only = true;
    // ...and at most this many of its candidates are extracted per frame, largest first (the
    // segmenter's order; PipelineV2::corners_of). 0 = no cap.
    int chroma_max_candidates = 3;
    // ---- DET_V3_UNION_ARMS (docs/V3_CANDIDATE.md section 7): C++-only, empty = off ----------------
    // Each entry is a WHOLE SegmentConfig, the flown one with one or more fields moved (a stage-1
    // sweep config that paid as an ADDITION). Each runs a second segmentation on the flown strong
    // mask; its candidates that are not pixel-identical to one already in the list are APPENDED,
    // tagged kV3UNION, after every flown (and chroma) candidate, so no flown decision can see them.
    // They are extracted outside the candidate cap and the CPU budget, at most
    // union_max_candidates per frame over all arms (largest first), go through their OWN localize
    // filter (publish_v2.cpp), and are published only where no published flown v2 sighting is
    // the same blob (IoU > merge_iou); gate_detector.observe_all then applies the stricter dedup
    // against every V1pV2 row (IoU > 0.3 or the centre inside one) and the same per-frame cap.
    std::vector<SegmentConfig> union_arms;
    int union_max_candidates = 3;
    // The union arms' FRAME GATE (PipelineV2::union_stage). The arms run in the corner stage, after
    // the flown candidates' corners: on a frame whose median gate-edge width (the outer square's side
    // midpoints, red dominance, plateau difference / peak gradient, in FULL-RESOLUTION px, over the
    // flown candidates with a pose of rms <= 3 px and an outer square of >= 30000 px, both at 1920)
    // exceeds union_gate_w_px -- a blurred frame -- and on every union_gate_nocand_every-th frame with
    // no flown candidate at all (where nothing can be measured; 0 = never). union_gate_w_px <= 0:
    // ungated, the arms run on every frame.
    double union_gate_w_px = 0.0;
    int union_gate_nocand_every = 2;
    // ---- DET_V3_CREF (docs/V3_CANDIDATE.md section 9): C++-only, both off by default -------------
    // cref_chroma_cands: DET_V3_SEG_CHROMA's own candidates (segmented on chromaticity) are refined
    // on chromaticity (CornerConfig::refine_chroma). cref_fallback: a FLOWN v2 candidate whose
    // refined pose's normal is more than cref_tilt_deg off the image's vertical plane (|normal_cam
    // .y| > sin) is extracted again with the chromaticity refiner; when that pose's normal is within
    // cref_tilt_deg the result is APPENDED as a copy of the candidate tagged kV3CREF (the flown one is
    // untouched), which goes through every later check (verdict, its own localize filter, the publish
    // gate) like any candidate (PipelineV2::cref_stage).
    bool cref_chroma_cands = false;
    bool cref_fallback = false;
    double cref_tilt_deg = 15.0;
};

// Would the CLASSICAL detector fit this blob? Its regime 1 takes any unclipped blob with a
// contour, so the question is whether this candidate's outline is one whole blob's own edge:
// not clipped, nothing merged onto it, not carved out of a bigger component (a seam), not
// seen through another gate. `free_min` is CornerConfig::complete_free_boundary_min.
// Implemented in corners_complete.cpp; declared here because pipeline_v2.cpp must ask it
// BEFORE the corner extractor runs, to keep such a blob out of the range prune and the
// candidate cap. Cheap: two sizes and four flags, no pixels.
struct GateCandidate;
bool blob_is_whole(const GateCandidate& cand, double free_min);

struct Touches {   // py GateCandidate.touches, a dict of four bools
    bool left = false, right = false, top = false, bottom = false;
    bool any() const { return left || right || top || bottom; }
};

// py gate_segment_v2.GateCandidate. `outer_pts`/`outer_all_pts`/`hole_pts` are float32
// pixel lists exactly as the Python builds them (contour points + the bbox origin).
struct GateCandidate {
    int cid = -1;
    Pts2f outer_pts;                    // free (non-border, non-seam) outer boundary points
    Pts2f outer_all_pts;                // everything
    std::optional<Pts2f> hole_pts;      // None when there is no admitted opening
    int bbox[4] = {0, 0, 0, 0};         // x1, y1, x2, y2 (x2/y2 EXCLUSIVE)
    double area_px = 0.0;
    double hole_area_px = 0.0;
    Touches touches;
    bool clipped = false;
    std::optional<bool> opening_ok;     // tri-state (None = unresolvable)
    double est_outer_side_px = 0.0;
    std::optional<int> split_from;
    bool merged_junk = false;
    cv::Mat mask;                       // FULL-FRAME CV_8U 0/255, this candidate's pixels
    std::vector<std::string> trace;
    std::optional<int> nested_in;
    // C++-ONLY (not in the pybind tuple, as the panel-print knobs are not in _SEG_FIELDS):
    // which sides of this nested candidate's opening lie on the enclosing opening's boundary,
    // i.e. are OCCLUSION CONTACTS rather than gate edges. 1 left, 2 top, 4 right, 8 bottom.
    // Non-zero => a whole side of the far gate is hidden behind the near frame, its yaw is
    // unobservable, and PipelineV2 publishes it bearing-only.
    int occluded_sides = 0;
    // C++-ONLY, and not in the tuple the Python binding exchanges: this candidate is a PART
    // cut out of a bigger component -- some of its outline is a split SEAM rather than the
    // blob own edge (set by make_candidate when the sibling seam it was handed actually
    // withheld boundary points). Distinct from `clipped`, which is about the image border:
    // a whole blob standing at the edge of the frame is still one object, a carved one is
    // not. Read by the strong-restore (SegmentConfig::strong_restore), which asks whether a
    // shipping-mask component is already represented by a WHOLE candidate.
    bool carved = false;
    // C++-ONLY, and not in the pybind tuple: one of the two halves of a STACKED DOUBLE GATE
    // (SegmentConfig::stacked_pair_split). Read by pipeline_v2.cpp, which does NOT apply the
    // candidate cap to it: the cap bounds how many unidentified blobs a frame pays corners
    // for, largest first, and these two are not unidentified -- the segmenter has measured
    // both openings and proved they are two frames on one stand. Splitting ONE object into
    // two candidates must not cost the frame two of its four slots, or the rule would push
    // other gates out of the budget it did not spend.
    bool stacked_half = false;
};

struct SegmentDebug {                   // py `debug` dict; filled only when asked for
    cv::Mat strong_mask, mask, labels;
    std::vector<std::pair<std::array<int, 4>, std::string>> rejected;
};

class Segmenter {
public:
    Segmenter(const MaskConfig& mc, const SegmentConfig& sc);
    const SegmentConfig& cfg() const { return cfg_; }
    // py segment_gates(img_bgr, cfg, debug) -> list of GateCandidate, LARGEST AREA FIRST.
    // `strong_in`, when given, is used AS the strong mask instead of computing it: the board
    // runs the classical detector on the same frame and its gn::Core::red_gate_mask IS this
    // mask (mask_v2.cpp reuses that code with the same MaskConfig), so handing it over saves
    // one full-frame mask per frame, exactly. Empty = compute it here, as the Python does.
    // `strong_out`, when given, receives the strong mask this call used (computed or
    // `strong_in`), so the caller can hand it to the classical detector running on the same
    // frame (SPEED.md row 15: ONE mask per frame). A header copy, no pixels copied.
    std::vector<GateCandidate> segment_gates(const cv::Mat& img_bgr,
                                             SegmentDebug* debug = nullptr,
                                             const cv::Mat& strong_in = cv::Mat(),
                                             cv::Mat* strong_out = nullptr,
                                             cv::Mat* mask_out = nullptr) const;
    // segment_gates from its hysteresis mask on (the part after hysteresis_mask): the same
    // components, holes, splits and restores, on a mask the caller made. `mask_out` above
    // receives the one segment_gates used, so the two compose to exactly segment_gates.
    std::vector<GateCandidate> segment_from_mask(const cv::Mat& img_bgr, SegmentDebug* debug,
                                                 const cv::Mat& strong, const cv::Mat& mask) const;
    // The per-component loop's work, handed out (2026-11-21): `n` jobs, each independent of every other (it writes only its
    // own component's output), `size(k)` its bbox area (the order to hand them out in: biggest first) and `run(k)` the job.
    struct CompJobs {
        int n = 0;
        std::function<long(int)> size;
        std::function<void(int)> run;
    };
    // `hook` non-null: the loop's jobs go to (*hook) instead of the pool, which must have run every one of them when it
    // returns. PipelineV2::segment uses it to run the chroma arm's components on the pool in the SAME batch as the flown
    // pass's (WorkPool::run_with): the same jobs and the same merges, so the same candidates, with the two passes' longest
    // components side by side instead of one after the other.
    std::vector<GateCandidate> segment_from_mask(const cv::Mat& img_bgr, SegmentDebug* debug, const cv::Mat& strong,
                                                 const cv::Mat& mask, const std::function<void(const CompJobs&)>* hook) const;
    // the jobs' indices biggest first (stable: run_components' order)
    static std::vector<int> comp_jobs_order(const CompJobs& jobs);
    // py hysteresis_mask(strong, img_bgr, cfg)
    // `chroma_new` (DET_V3_SEG_CHROMA): v3_chroma_new of this frame and strong mask, used for the
    // chroma pixels instead of computing them again (the same bytes); empty = computed here.
    cv::Mat hysteresis_mask(const cv::Mat& strong, const cv::Mat& img_bgr,
                            const cv::Mat& chroma_new = cv::Mat()) const;
    // PipelineV2::add_chroma_'s full pass under chroma_changed_only, on the GPU in one launch (cuda/mask_cuda.hpp chroma_seg):
    // v3_chroma_new at step 1, hysteresis_mask with it, and the changed-only filter against `mask0` (the flown mask). True: done --
    // `same` (the masks are equal: nothing to add) or `keep` (mask1's components holding a pixel mask0 lacks), which
    // segment_from_mask then segments. False: not done (no GPU components, not this config, or chroma_seg declined);
    // the caller runs the separate steps. The same bytes either way.
    bool chroma_changed_gpu(const cv::Mat& strong, const cv::Mat& img_bgr, const cv::Mat& mask0, cv::Mat& keep,
                            bool& same) const;
    // chroma_changed_gpu in two halves (2026-11-18, cuda/mask_cuda.hpp chroma_seg_launch / _collect): the launch returns at once
    // (false: nothing launched, run chroma_changed_gpu), the collect waits and gives chroma_changed_gpu's results (false: run the
    // separate steps). PipelineV2::segment launches before the flown segmentation and collects after it, so the GPU's work runs
    // beside the CPU's. The same bytes.
    bool chroma_changed_gpu_launch(const cv::Mat& strong, const cv::Mat& img_bgr, const cv::Mat& mask0) const;
    bool chroma_changed_gpu_collect(const cv::Mat& strong, cv::Mat& keep, bool& same) const;
    const RedMask& red_mask() const { return red_; }
    // The pool the per-row pixel passes (fused hysteresis head, strong-count tally) are split
    // over, by row bands (threads_v2.hpp). Null / 1 thread = the serial loops. Set by
    // PipelineV2; a Segmenter built on its own stays serial.
    void set_pool(std::shared_ptr<WorkPool> p) { pool_ = std::move(p); }
    WorkPool* pool() const { return pool_.get(); }
    // The strong restore's per-component results shared between Segmenters (2026-11-21): Segmenters given the same id > 0
    // reuse, within one frame's SegFrameScope, each other's restore of a shipping-mask component instead of building it
    // again. Only for Segmenters whose configs are equal in everything the restore reads (restore_strong_components): set
    // by PipelineV2 on its flown and chroma passes, whose configs differ only in chroma_shade and union_arms (flown_segment),
    // which only the hysteresis reads. 0 (the default): nothing shared.
    void set_restore_share(int id) { restore_share_ = id; }
private:
    RedMask red_;
    SegmentConfig cfg_;
    std::shared_ptr<WorkPool> pool_;
    int restore_share_ = 0;
};

// One frame's segmentation, for the strong restore (segment_v2.cpp StrongContours): while one
// of these is alive on a thread, every Segmenter::segment_from_mask call on that thread that
// restores against the SAME strong mask (the flown pass, the chroma arm's, the union's)
// reuses one findContours of it instead of tracing it again. Exact: the same contours of the
// same pixels. Open one per frame around everything that segments it, and never across
// frames (PipelineV2::detect_gates_v2_from does). Nests; not copyable.
struct StrongContours;
class SegFrameScope {
public:
    SegFrameScope();
    ~SegFrameScope();
    SegFrameScope(const SegFrameScope&) = delete;
    SegFrameScope& operator=(const SegFrameScope&) = delete;
private:
    std::unique_ptr<StrongContours> sc_;
    StrongContours* prev_;
};

// Test support (ros2_ws/src/aigp_core/test/test_seg_comps.cpp): `n` random quads on random masks
// through segment_v2.cpp's counting rasters and through the fill_poly / bitwise_and /
// countNonZero passes they replaced; the number of cases whose counts differ, or that left the
// shared canvas dirty. 0 = the same integers.
int seg_raster_selfcheck(int n, unsigned seed);
// test_v3_gpu_comps: cv::findContours(m, RETR_CCOMP, CHAIN_APPROX_NONE)'s contours and hierarchy as v3_gpu_comps makes them from the
// GPU's components of m (segment_v2.cpp contours_from_comps): the same entries, except that a component too small to trace keeps
// EMPTY contours (its box in small_rect at its index). False: a crop's trace disagreed with the GPU's record.
namespace gpu { struct MaskComps; }
// v3_gpu_comps: the GPU's records of the components of `strong` (area, box: cuda/mask_cuda.hpp CompRec) when this thread's last
// hysteresis_mask made them for exactly that mask (the flown pass, asked for the strong restore), else null. Kept until the next
// strong records replace them; PipelineV2::add_chroma_'s gate reads them instead of labelling the strong mask again.
const gpu::MaskComps* strong_comps_of(const cv::Mat& strong);
bool contours_from_gpu_comps(const gpu::MaskComps& mc, WorkPool* pool, std::vector<std::vector<cv::Point> >& contours,
                             std::vector<cv::Vec4i>& hier, std::vector<cv::Rect>& small_rect);

// ==========================================================================
// 2. Corners -- flight_client/gate_corners_v2.py
// ==========================================================================
struct CornerConfig {   // py gate_corners_v2.CornerConfig
    double inner_m = 1.4986;
    double outer_m = 2.69875;
    double border_margin_px = 3.0;
    double min_quad_area_px = 100.0;
    double line_min_run_px = 12.0;
    double line_eps_px = 3.0;
    bool refine = true;
    double refine_arm_frac[2] = {0.20, 0.80};
    double refine_max_shift_frac = 0.04;
    double trusted_reproj_px = 4.0;   // gate_corners_v2.CornerConfig (3.0 from 2026-09-19, measured on 0077; 4.0 since 2026-09-20 pm)
    double demote_reproj_px = 3.0;
    double max_normal_tilt_z = 0.45;
    bool derive_missing_square = true;
    // DET_V3_GRAVITY_POSE (gate_corners_v2.CornerConfig.gravity_pose / gravity_reproj_px): off; sent by config() only when on
    bool gravity_pose = false;
    double gravity_reproj_px = 2.5;
    // DET_V3_GRAVITY_DROP_ONE (CornerConfig.gravity_drop_one / gravity_drop_factor): off; sent by config() only when on
    bool gravity_drop_one = false;
    double gravity_drop_factor = 3.0;
    // C++-ONLY, net stage (NetStage::frame): OCCLUSION-AWARE CORNER ADMISSION + THE UPRIGHT FIT. A net corner that lies on, or
    // within the ext_bg_lo_bar edge band of, the ring of a NEARER instance is the nearer gate's post hiding it: the net's value
    // there is an amodal guess, so it is held out of the fit and the independent count (vis 0). An instance with a corner so held
    // out is fitted by gravity_pose on the corners that remain (a vertical gate plane, yaw only; needs the level attitude), and
    // that fit's reprojection residual at gravity_reproj_px is the consistency test: over the bar = no pose, bearing only.
    // Off = the flown behaviour. Sent as corners.occlusion_fit (DET_V3_OCCLUSION_FIT).
    bool occlusion_fit = false;
    // --- C++-ONLY from here down: THE COMPLETE-BLOB PATH (corners_complete.cpp). The frozen
    //     Python has none of these, and gate_v2_native.py's _CORNER_FIELDS does not carry
    //     them, so a core built from the Python config keeps these defaults -- the same
    //     arrangement SegmentConfig's C++-only block uses.
    //
    // On a blob that is a WHOLE SINGLE GATE FRAME -- not cut by the frame edge, not merged
    // with anything, one concentric opening, the ring full -- v2's corner stage produces the
    // classical detector's regime-1 result by construction: v1's outer quad, v1's
    // DET_EDGE_REFINE, and the 4-point IPPE fit on those outer corners. The inner square is
    // still measured (it resolves the IPPE twin through pick_twin) but is held out of the
    // fit, because its 6-12 px mask bias is what pushes an 8-point fit past the 3 px trust
    // bar on a gate whose range is RIGHT. Every other blob -- clipped, merged, occluded,
    // nested -- goes down v2's own paths, unchanged.
    bool complete_blob_path = true;
    // The least fraction of the outer boundary that must be this blob's OWN edge -- neither
    // the frame border nor a SEAM where the segmenter carved this candidate out of a bigger
    // component (`outer_pts` over `outer_all_pts`). Measured: the pad's gate 1 is 13 % seam
    // and v1's quad on that contour is 17.4 px / 7.76 m against the whole blob's 8.20 m.
    double complete_free_boundary_min = 0.98;
    // |A_pixels / ((1 - k^2) * A_quad) - 1| bar, k = concentric_k: the blob's pixels must be
    // a gate ring's share of its own quad. Scale- and pose-invariant (a homography scales
    // both), 1 for a whole gate, far under 1 for two gates bridged into one blob, far over 1
    // for a solid panel with a hole in it.
    double complete_ring_fill_tol = 0.25;
    // The fitted quad's longest side over its shortest -- v1's _GATE_MAX_ASPECT question,
    // asked of the quad instead of the axis-aligned bbox.
    double complete_max_aspect = 3.0;
    // |mean_side(inner) / (mean_side(outer) * k) - 1| bar for a pair of MEASURED squares,
    // k = inner_m / outer_m. One homography maps both squares of one gate, so the ratio is 1
    // at any range and any angle; past this the two quads are not one gate's two squares and
    // the worse one is demoted to vis 1 (never deleted) for the concentric model to replace.
    // 0 = off. See corners_complete.cpp for the frames this was measured on.
    double square_pair_tol = 0.20;
    // ---- the normal: a 4-point square cannot publish one on its own --------------------
    // IPPE on ONE planar square returns TWO poses that project to the same four points and
    // differ by a reflection through the viewing ray: the normal is twofold-ambiguous and no
    // residual can break it. The gate carries a SECOND square at a different depth in the
    // same plane, and that is what breaks it. So on the complete-blob path the outer four
    // give the RANGE (v1's refined quad, the 4-point fit that cannot fail the residual bar)
    // and the two squares together give the ORIENTATION -- and the path is only taken at all
    // when the inner square is independently measured, because without it there is no second
    // depth cue and the normal would be a coin toss. Measured: POISON-N (the pad-window
    // normal test) 22 -> 74 of ~2060 when the outer-four normal was published unchecked.
    bool complete_two_depth_normal = true;
    // The 8-point fit's own range must agree with the 4-point fit's this closely, or the two
    // are not measuring the same gate and its orientation is not adopted. Relative, so it is
    // a geometric bar at any range; 0.25 is gate_verdict_v2's own range_rel_gate.
    double complete_normal_range_tol = 0.25;
    // ---- the mask's own erosion, MEASURED in the same session -------------------------
    // DET_EDGE_REFINE exists because the segmentation threshold eats the ring's outline:
    // the contour quad sits INSIDE the gate's true outline, so the apparent side is short
    // and the PnP range is short with it ("PnP range was biased short by the mask, -2.5 px
    // per edge"). The refiner measures that offset every time it succeeds -- it IS refined
    // edge minus contour edge. On a blob too small or too dim for the refiner to measure
    // (four sides, 24 profiles each, >= 25 units of contrast over the middle 60 %), the
    // erosion is still there and unmeasurable ON THAT BLOB; the running estimate from the
    // blobs that did refine is the physical correction for it. No constant: if nothing in
    // the session has refined yet, the correction is not applied.
    // MEASURED AND OFF. The meter below says the erosion the refiner actually sees is
    // +0.41 +- 1.40 px OUTWARD (848 side-fits, per side 0.31/0.33/0.49/0.51), not the -2.5 px
    // the far residue would need: at a 60 px side 0.4 px is 0.7 % of the side and 1.4 % of
    // range, an order of magnitude short of the 6-8 %. Scored with it on (variant J, 11
    // sessions, step 2, 960) it LOSES: v2 fix-frames 4836 -> 4771, FLOOR 3866 -> 3895,
    // POISON rate 27.7 % -> 27.5 %, because a ~0.4 px correction leaves v1's RAW mask quad,
    // which is the +213-FLOOR variant F all over again. The machinery stays because it is
    // the METER -- turn it on to re-measure the erosion on a new camera or a new mask -- but
    // the correction is not applied. stage1_contour_quad.md section 9.
    bool complete_debias_path = false;
    // Samples (side-fits) needed per side before the estimate is used.
    int complete_debias_min_n = 12;
    // EMA weight per sample; 0.10 is ~20 fits of memory, under a second of flight at 30 Hz.
    double complete_debias_alpha = 0.10;
    // Sanity bar on a single measurement AND on the applied correction, as a fraction of the
    // ring's own width ((1 - k) / 2 of the outer side). Geometry, not a pixel constant: an
    // erosion bigger than a quarter of the bar it ate is not an erosion.
    double complete_debias_max_ring_frac = 0.25;
    // ---- the per-corner edge refiner's constants (corners_refine.cpp edge_crossings /
    //      fit_edge_line), promoted from corners_internal.hpp's constexprs for the V3 sweep
    //      (docs/V3_XRAY.md "Sweep harness"). C++-only like the block above; the defaults ARE
    //      the old constants, verbatim from cotracker_runner.py:608-616 (py :76-87), so a core
    //      built without these keys is bit-identical to before. ref_step_px also scales the
    //      sub-sample interpolation (the Python's `f * _REF_STEP_PX`, kept as it is).
    double ref_half_w_px = 8.0;         // profile half-width across the edge, at least
    double ref_half_w_frac = 0.02;      // ... and this much of the edge, up to
    double ref_half_w_max = 24.0;       // ... this, so a near gate's coarse line is caught
    double ref_step_px = 0.5;           // sample spacing along the profile
    int ref_samples = 32;               // profiles per edge (SpeedConfig::refine_samples > 0 wins)
    double ref_min_contrast = 25.0;     // red-dominance units between the two plateaus
    int ref_min_pts = 8;                // edge crossings needed for a line
    double ref_resid_px = 1.5;          // outlier bar on the line fit
    double ref_min_arm_px = 10.0;       // an edge shorter than this has no plateaus
    double ref_arm_fallback_lo = 0.06;  // the clipped-edge lower bound
    // DET_V3_REFINE_LINEAR (docs/V3_XRAY.md 5b): take the crossing on R - max(G, B) of the
    // LINEARISED pixels, lin = 255 (beta + (1 - beta) (y / 255)^gamma) per channel with the
    // tone curve kTONE_GAMMA / kTONE_BETA (corners_refine.cpp). Blur and the optics act in
    // linear light; the 8-bit image's half-contrast point sits toward the darker side. OFF:
    // the crossing on the 8-bit dominance, as before. ref_min_contrast is then in linear units.
    bool refine_linear = false;
    // DET_V3_CREF (docs/V3_CANDIDATE.md section 9): every edge is ALSO measured on chromaticity, and
    // that measurement is taken when the red dominance R - max(G, B) finds no edge, or finds one more
    // than refine_chroma_prefer_px further toward the red side (corners_refine.cpp
    // refine_corner_edges). In shadow R - max(G, B) falls with the brightness while r = R / (R + G + B)
    // does not: on outD the shaded bottom bar reads dom 21 against the warm ground's 18, r 0.90
    // against 0.50. The chroma profile (edge_crossings on chroma_planes_f32's R, max(G, B), R + G + B,
    // tone-linearised and box-averaged over refine_chroma_box px): plateaus judged in r (contrast =
    // 255 dr >= ref_min_contrast), the red plateau must clear the chroma test's noise floor
    // ((R - M)^2 >= k^2 (a R + a M + 2 b) / box^2, SegmentConfig::chroma_noise_*), and the crossing is
    // where R - t S = 0 with t the r of the plateaus' 50/50 mix (linear in the mix: a blurred edge
    // crosses at its middle). The window is max(ref_half_w_px, min(refine_chroma_half_w_max,
    // refine_chroma_arm_frac x the edge)), sampled at its own spacing, and the crop is padded by
    // refine_chroma_half_w_max for it. Never set on the flown extractor: PipelineV2 builds a second
    // CornerExtractor with it for DET_V3_CREF_CHROMA_CANDS / DET_V3_CREF_FALLBACK.
    bool refine_chroma = false;
    double refine_chroma_half_w_max = 40.0;
    double refine_chroma_arm_frac = 0.25;
    double refine_chroma_prefer_px = 1.0;   // chromaticity's edge wins when this much further out
    int refine_chroma_box = 5;           // the channels are box-averaged over this many px first
    double refine_chroma_noise_k = 4.0;     // set from SegmentConfig::chroma_noise_* by PipelineV2
    double refine_chroma_noise_a = 1.82e-2;
    double refine_chroma_noise_b = 0.0;
};

// The mask's erosion as the edge refiner measures it, per side of the TL,TR,BR,BL quad
// (0 = top TL-TR, 1 = right, 2 = bottom, 3 = left), outward positive. Two forms are kept
// because two mechanisms produce it and they scale differently: a threshold on a blurred
// channel moves the boundary a fixed number of PIXELS, while approxPolyDP's chord truncation
// of a convex outline is a fixed fraction of the SIDE. Whichever the data shows, the same
// accumulator holds it.
struct EdgeBias {
    double px[4] = {0.0, 0.0, 0.0, 0.0};      // EMA of the offset in pixels
    double frac[4] = {0.0, 0.0, 0.0, 0.0};    // EMA of the offset over the side length
    int n[4] = {0, 0, 0, 0};
    void add(int k, double d_px, double side_px, double alpha) {
        if (k < 0 || k > 3 || !(side_px > 1.0)) return;
        const double f = d_px / side_px;
        if (n[k] == 0) { px[k] = d_px; frac[k] = f; }
        else { px[k] += alpha * (d_px - px[k]); frac[k] += alpha * (f - frac[k]); }
        n[k]++;
    }
    bool ready(int min_n) const {
        for (int k = 0; k < 4; k++) if (n[k] < min_n) return false;
        return true;
    }
};

// py gate_corners_v2.SubsetSolution
struct SubsetSolution {
    cv::Vec3d rvec{0, 0, 0};
    cv::Vec3d tvec{0, 0, 0};
    cv::Matx33d R = cv::Matx33d::eye();
    cv::Vec3d normal_cam{0, 0, 1};          // R[:, 2]
    double range_m = 0.0;                   // |tvec|, NOT tvec[2]
    double reproj_max_px = 0.0;             // the MAX residual (D-23)
    double rms_px = 0.0;
    int n_pts = 0;
    std::array<bool, 8> used_mask{};
    std::array<double, 8> residuals_px{};   // NaN where the corner was not in the fit
    double facing = 0.0;                    // +1 when the gate's face points at the camera
    bool gravity = false;                   // DET_V3_GRAVITY_POSE: solved from three or more corners and the vertical
};

// py gate_corners_v2.GateCorners. `cand` is the candidate this was extracted from; it is
// held by value so a GateCorners outlives the segmenter's vector (the Python holds a ref).
struct GateCorners {
    std::array<cv::Point2f, 8> uv8;         // DISTORTED pixels, NaN absent
    std::array<int, 8> vis8{};              // 0 absent / 1 unconfirmed / 2 confirmed
    std::array<std::string, 8> src8;        // 'quad'|'line'|'derived'|'none' (+'+refined')
    std::optional<SubsetSolution> pose;
    bool pose_trusted = false;
    std::vector<int> demoted;               // slot indices, sorted
    std::vector<std::string> reasons;
    GateCandidate cand;

    // C++-ONLY (the frozen Python dataclass has no such field; gate_v2_native.py attaches it
    // to the GateCorners it builds as an ordinary attribute). The gate CENTRE in distorted
    // pixels of a `far_bearing_only` emit -- the candidate's hole centroid when it has an
    // admitted opening, else its mask centroid, else its bbox centre (helpers_v2.cpp
    // candidate_centre). NaN on every ordinary detection: those carry their centre in uv8,
    // and nothing may start reading this instead of the corners.
    cv::Point2f centre_uv;

    // C++-ONLY, never exported by the flown path: the inputs extract_corners handed its step 4
    // (CornerExtractor::pose_stage) -- each square's IPPE pair ([0] inner, [1] outer), the corners
    // before the concentric derivation, the complete-blob flag. Kept so a test can replay that
    // step on exactly what it got (NativeV2.last_pose_inputs / pose_stage,
    // tools/learned/eval/pose_stage.py --v2-from repose).
    std::vector<SubsetSolution> pose_in_sq[2];
    std::array<cv::Point2f, 8> pose_in_measured{};
    bool pose_in_complete = false;

    GateCorners();                          // uv8 = NaN, src8 = "none", centre_uv = NaN
};

// The reason tag a `far_bearing_only` emit carries as its FIRST reason ("far_bearing_only"),
// which is how every stage after the extractor recognises one: the localize filter
// (filter_v2.cpp), gate_v2_native.py and gate_detector._v2_observation all test for it, so
// the string lives here rather than being spelled out four times.
extern const char* const kFAR_BEARING;
// The FIRST reason of an XR candidate's result (XrConfig below): "xray_bearing_only".
extern const char* const kXRAY;
// The FIRST reason of a verdict VerdictConfig::ext_bg_behind freed from printed_on_red: "ext_bg_behind".
extern const char* const kEXT_BG_BEHIND;
// DET_V3_SEG_CHROMA: the trace line on a candidate the chroma segmentation added (pipeline_v2.cpp)
extern const char* const kV3CHROMA;
// DET_V3_UNION_ARMS: the trace line on a candidate a union arm's segmentation added.
extern const char* const kV3UNION;
// DET_V3_CREF: the trace line on the copy cref_stage appends (a flown candidate re-refined on chromaticity).
extern const char* const kV3CREF;
// The fitted tone curve as a 256-entry LUT, 0..255 linear DN (corners_refine.cpp: gamma 1.241,
// beta 0.0153 from tools/learned/augment/sensor.py @31428d0). DET_V3_REFINE_LINEAR, DET_V3_SEG_CHROMA.
const float* tone_lut_v3();
// DET_V3_SEG_CHROMA's pixel test (segment_v2.cpp), full frame: 255 where a pixel passes the
// chroma test and is NEW -- not in `strong` and not passing the flown weak test -- so that the
// flown weak mask OR this is exactly what add_shaded_chroma makes. Row bands over `pool`.
// `step` > 1: every step-th pixel of every step-th row only (a (rows/step) x (cols/step) mask,
// for the gate's estimate).
cv::Mat v3_chroma_new(const cv::Mat& img_bgr, const cv::Mat& strong, const SegmentConfig& cfg,
                      WorkPool* pool = nullptr, int step = 1);
namespace gpu {
struct ChromaParams;
}
// v3_chroma_new's law for the GPU (cuda/mask_cuda.hpp ChromaParams): the same floats ChromaLaw makes
void v3_chroma_params(const SegmentConfig& cfg, gpu::ChromaParams& cp);

// ==========================================================================
// V3 "x-ray" arm (DET_V3_XR_*; docs/V3_XRAY.md). C++-ONLY: the frozen gate_*_v2.py has none of
// the occlusion machinery or the speed skips it rescues, so there is no Python reference to
// keep beside it. OFF by default, and with it off nothing below is read: the output is
// bit-identical to the build before it existed (run.py check gollum_0185 SAME).
//
// What it changes: a gate seen THROUGH another gate's opening (GateCandidate::nested_in, or
// occluded_sides from either of segment_v2.cpp's two occlusion call sites) is today either a
// bare bearing-only placeholder (occluded) or skipped by the range prune / the area cap, and
// with DET_V2_FAR_BEARING off neither is ever published. With `enable` on, such a candidate (an
// "XR candidate") is corner-extracted WITHOUT counting against max_candidates and inside or
// outside prune_max_range_m alike, tagged kXRAY as its FIRST reason, and published BEARING-ONLY
// (V2Publisher: no pose, no normal, no corners, range untrusted), outside DET_V2_MAX_BEARING /
// DET_V2_MAX_SIGHTINGS and capped at `max_per_frame` of its own. The localize filter is handed
// it pose-less, so its tracks see what they saw before. A nested candidate that is extracted
// today (not occluded, not skipped) is NOT an XR candidate and is untouched.
//
// `gates` adds the first two acceptance gates (xray_v3.cpp xr_evaluate):
//   (1) the far gate's predicted ring must be accounted for over at least `explained_min` of
//       it: seen as its own ring, or hidden by the near gate (red outside the enclosing
//       opening), or off the image -- the missing ring left unexplained is at most
//       1 - explained_min of the ring;
//   (2) at least `min_confirmed` refiner-confirmed measured corners, own-ring fill at least
//       `fill_min`, and the centre stable under 2-of-N re-derivation: every pair of measured
//       corners (N >= 3) implies a centre through the concentric model, and all of them lie
//       within `centre_tol_frac` x the predicted outer side of each other (the diameter).
// A candidate that fails is not published; one that passes is published with the median
// centre as its bearing.
// ==========================================================================
struct XrConfig {
    bool enable = false;
    int max_per_frame = 4;
    bool gates = false;
    double explained_min = 0.85;
    int min_confirmed = 2;
    double fill_min = 0.35;
    double centre_tol_frac = 0.10;
};

// ==========================================================================
// Speed knobs of the C++ path (native/detector_v2/SPEED.md rows 11-14). These are NOT fields
// of any Python dataclass: the frozen Python has none of them, and every one of them changes
// the output when it fires (fewer candidates extracted, fewer quads solved, a bounded
// leave-one-out), so they are kept apart from the ported thresholds. 0 / false = off = the
// Python's behaviour. The defaults here are the DEPLOYED ones (SPEED.md "Results"): the
// board's C++ stack gets them by default-constructing this struct, and
// flight_client/gate_v2_native.py starts from them too (_gate_v2_native.speed_defaults()),
// each overridable by its DET_V2_* variable; DET_V2_SPEED=0 turns every one off, which is
// what tools/native/check_gate_v2.py (parity with the frozen Python) runs under.
// Measured on the five recall anchors (xsession frames, 960): demote_cheap_trials and
// rank_early_accept keep instance and corner recall within 0.1 point; max_candidates 4 and
// prune_max_range_m 25 keep every gate the localize filter ever used (402 of 402) and drop
// only labelled gates beyond the 20 m localize window (instance recall -0.1..-11 points on
// those far gates, recorded per session in SPEED.md).
// ==========================================================================
struct SpeedConfig {
    // Skip corner extraction for a candidate whose est_outer_side_px is below this: the
    // verdict rejects it as a sliver whatever its corners (VerdictConfig::min_est_side_px,
    // 12 px), so the label is unchanged and only the (unused) corners are absent.
    double prune_min_est_side_px = 12.0;
    // Skip when the size-implied range fx * outer_m / est_side exceeds this (m). 0 = off.
    // 25: the largest size-implied range of a gate the localize filter (LOC_MAX_RANGE_M 20)
    // ever passed on the anchors is 17.8 m; the gates this removes are labelled instances the
    // estimator can never use.
    //
    // MEASURED 2026-09-20 (tools/replay/reports/v2_flights_2026-09-19/stage1_contour_quad.md
    // §4), because this cut IS the single biggest FLOOR cause -- `no v2 candidate on the
    // blob`, 2862 of 3413 pooled FLOOR frames -- and raising it to v1's own publish range
    // looks like the obvious fix. It is not, yet: over the 9 sessions at step 2,
    //   35 m / cap 6:  FLOOR -104, v2 fix-frames +127, GAIN +24, corner jitter p90 -3.9 px,
    //                  but POISON v2 +531 and POISON-N (pad) +152, range jumps +48
    //   80 m / no cap: FLOOR -113, v2 fix-frames +305, GAIN +62, jitter p90 -6.4 px,
    //                  but POISON v2 +2079, POISON-N +325, range jumps +538, v2/classical
    //                  ms p50 2.88 -> 3.23
    // The far blobs v2 then fits are fitted BADLY (nested-hole and truncated-opening fits,
    // nested_candidate_mechanism.md), so lifting this cut trades FLOOR for POISON at about
    // 5:1 and 18:1. It stays at 25 until the far-gate fit itself is fixed; the number to
    // move is the fit, not the gate.
    double prune_max_range_m = 25.0;
    // Extract at most this many candidates per frame, LARGEST FIRST (the segmenter's order).
    // 4: on the anchors every filter-usable gate is at area rank <= 3 (209/152/40/1).
    int max_candidates = 4;
    // ... but NEITHER cut applies to a WHOLE blob (gv2::blob_is_whole) inside this range:
    // 80 m = gate_detector.RELIABLE_RANGE_M, the classical detector's own publish range. The
    // two cuts above exist for the far/clutter candidates v2 fits badly, and half of v2's
    // FLOOR is a whole, far gate (side 55-72 px, v1 ranges it at 25-32 m) that v2 never even
    // looks at. A whole blob is exactly the case the corner stage now answers with v1's own
    // contour quad and v1's own 4-point fit (corners_complete.cpp), so admitting it imports
    // v1's answer, not v2's far-gate fit -- which is what made lifting prune_max_range_m for
    // EVERY candidate a 5:1 trade of POISON for FLOOR (stage1_contour_quad.md section 4).
    // 0 = no exemption (the cuts apply to everything, as before).
    //
    // MEASURED AND OFF (2026-09-20). At 80 m this exemption bought +33 v2 fix-frames, +5
    // GAIN and 0.22/s of flicker, and it cost POISON-N 22 -> 73 of ~2060: every one of the
    // extra pad-window emissions is a FAR gate (60-120 px: 409 -> 465, under 60 px: 5 -> 21,
    // while the 120-250 px population that is actually gate 1 does not move at all), and
    // 51 of them fail the harness's frame-to-frame normal-swing test. That is the exact
    // failure class that matched gate 3 while the drone sat in front of gate 1 on 09-19, so
    // it may not ship. The physics is the harness's own: a square's yaw rides on the depth
    // difference between its two vertical edges, sigma_yaw ~ sqrt(2 sigma_corner / side), and
    // at a 70 px side that is tens of degrees -- a gate that far away has no measurable
    // normal, whoever fits it. With the exemption off, POISON-N is 22, exactly origin/main's,
    // on the same example frame. The far FLOOR bucket this was built for was separately shown
    // not to be v2's defect at all (section 9.3: against the labels' own outer square, v2 is
    // CLOSER than v1 out there), so the exemption was buying a metric, not a measurement.
    // Whether a far whole blob should still be published bearing-only is DET_V2_FAR_BEARING,
    // a flight-path flag, not a corner-stage knob. stage1_contour_quad.md section 11.
    double whole_blob_max_range_m = 0.0;
    // Per-frame CPU budget (this thread's CLOCK_THREAD_CPUTIME_ID, ms) counted from the start
    // of detect_gates_v2 (segmentation included): once spent, the remaining candidates are
    // not extracted and carry a `budget:` reason. Deterministic ORDER, time-dependent cut, as
    // the classical VIS_OBSERVE_BUDGET_MS is. 0 = off (the default: a replay then reproduces
    // the flight); the board may set ~30 ms for the Orin NX at 960 as a safety net.
    double detect_budget_ms = 0.0;
    // Quad ranking (corners_extract.cpp rank_quad_candidates): when the rank-0 quad comes back
    // with all four corners refiner-confirmed and an IPPE residual <= trusted_reproj_px, the
    // other coarse quads are neither refined nor solved. Off = the Python's full ranking.
    bool rank_early_accept = true;
    // Leave-one-out (corners_pose.cpp): at most this many demotion rounds. 0 = the Python's
    // implicit bound (8 - 4 = 4 rounds).
    int demote_max_rounds = 0;
    // Leave-one-out trials: the Python runs SQPNP + seeded ITERATIVE + ITERATIVE from
    // scratch, each polished up to 4 passes, for EVERY trial of every round (up to 15
    // solvePnP a trial, 120 a round). With this on, a trial is the seeded ITERATIVE solve
    // (the seed is the current full-set solution) with one polish pass; the first, full-set
    // fit and the final solution are unchanged. Off = the Python.
    bool demote_cheap_trials = true;
    // Refiner profiles per edge (cotracker_runner's _REF_SAMPLES = 32). 0 = 32 = the Python;
    // 16 halves the remap and sort work of every corner body.
    int refine_samples = 0;
    // --- NOT an approximation: the thread count (threads_v2.hpp WorkPool). The candidates
    // of a frame are extracted on the pool and merged in candidate order, and the
    // segmenter's per-row pixel passes are split by row bands, so the OUTPUT IS BIT-IDENTICAL
    // at every thread count (the digest bench proves it: threads 0 / 2 / 4 agree on every
    // frame). Counted INCLUDING the calling thread: 0 or 1 = the single-threaded path
    // (no worker thread exists); -1 = WorkPool::auto_threads() = min(4, hardware_concurrency
    // - 2) -- 4 on the Orin NX (8 cores), leaving the classical detector, the ESKF and the
    // camera their cores. DET_V2_THREADS overrides it from Python; unlike the knobs above it
    // is NOT turned off by DET_V2_SPEED=0 (it changes nothing in the output).
    // Note detect_budget_ms under threads > 1: the budget is checked once, on the calling
    // thread, before the candidates are dispatched (i.e. against the segmentation's CPU time
    // only); a budget that is already spent then skips every candidate of the frame.
    int threads = -1;
    // --- far gates as BEARING-ONLY sightings (opt-in; DET_V2_FAR_BEARING=1) ---------------
    // OFF by default, and with it off nothing below runs: the output is bit-identical to the
    // build before this knob existed (tools/native/bench_gate_v2.py --against).
    //
    // What it changes: a candidate the RANGE PRUNE (prune_max_range_m) or the AREA CAP
    // (max_candidates) keeps out of the corner extractor is today a detection with no
    // output at all -- no corners, no pose, and so nothing an estimator can consume. Its
    // BEARING, however, was never in doubt: the segmenter admitted a gate-shaped red blob
    // and we know where it sits in the image. With this on, such a candidate gets a cheap
    // bearing-only result instead of an empty one -- its bbox, a centre (candidate_centre:
    // the hole centroid when the opening was admitted, else the mask centroid over the
    // bbox ROI, else the bbox centre), and the `far_bearing_only` reason tag. NO corner
    // extraction, NO PnP, NO refiner: the cost is one small centroid per emit, counted in
    // PC_FARBEAR, and PV_CORNERS carries the time.
    //
    // Deliberately NOT extended to the other two skips. prune_min_est_side_px is the sliver
    // cut: the verdict rejects those whatever their corners, and a sub-12 px blob's centroid
    // is a bearing to nothing. detect_budget_ms is the real-time safety net: spending more
    // work on a frame whose budget is already gone is exactly what it exists to prevent.
    bool far_bearing_only = false;
    // At most this many bearing-only emits per frame, LARGEST FIRST (the segmenter's order,
    // which corners_of walks in): a frame of printed checker dots or distant clutter cannot
    // turn into an unbounded pile of centroids. 0 = no emits.
    int far_bearing_max = 4;
    // The V3 x-ray arm (XrConfig above). Default-constructed = off.
    XrConfig xr;
};

namespace cx { struct RefinePlan; }   // corners_internal.hpp
// (2026-11-21) a plan's owner (CornerExtractor::plan_refine); the type is complete only in the corner extractor's files
struct RefinePlanFree {
    void operator()(cx::RefinePlan* p) const;
};
using RefinePlanPtr = std::unique_ptr<cx::RefinePlan, RefinePlanFree>;

class CornerExtractor {
public:
    CornerExtractor(const Cam& cam, const CornerConfig& cfg);
    const CornerConfig& cfg() const { return cfg_; }
    const Cam& cam() const { return cam_; }
    const SpeedConfig& speed() const { return speed_; }
    void set_speed(const SpeedConfig& s) { speed_ = s; }
    // (2026-11-21) the pool the edge refiner measures a candidate's quad corners on (RefineCtx::prefetch: a nested batch when
    // extract_corners itself runs on it); null: one by one. The same values either way.
    void set_pool(std::shared_ptr<WorkPool> p) { pool_ = std::move(p); }
    // py extract_corners(img_bgr, cand, K, dist, cfg). `dom_frame`, when given, is the frame's
    // red_dominance_f32 (PipelineV2 computes it once a frame); the refiner then takes its crop
    // from it instead of recomputing the crop from the pixels -- the same float32 values.
    // `up` (--gate-upright level, upright.hpp): the trust test's vertical; nullptr = the camera's y
    // `plan` (v3_gpu_refine, PipelineV2::corners_of): this candidate's corners measured ahead on the GPU
    // (corners_internal.hpp RefinePlan); null, or a plan the GPU did not measure: every corner measured here. The same corners.
    GateCorners extract_corners(const cv::Mat& img_bgr, const GateCandidate& cand,
                                const cv::Mat& dom_frame = cv::Mat(),
                                const aigp::Upright* up = nullptr, const cx::RefinePlan* plan = nullptr) const;
    // (2026-11-21, v3_gpu_refine) the corners extract_corners' quad ranking may ask its refiner for on this candidate (every
    // coarse quad of either square), each with its two edges' GPU jobs; null when there is nothing to plan (no refinement,
    // the crop too small, a refiner the GPU does not reproduce: DET_V3_CREF's chroma planes, DET_V3_REFINE_LINEAR)
    RefinePlanPtr plan_refine(const cv::Mat& img_bgr, const GateCandidate& cand) const;
    // every plan's GPU jobs in one call (gpu::refine_edges); true: each plan measured. false: none (the CPU measures)
    static bool measure_plans(const cv::Mat& img_bgr, const std::vector<cx::RefinePlan*>& plans);
    // Step 4 of extract_corners -- subset PnP as QA, leave-one-out, the trust test -- on any
    // corners (tools/learned/eval/pose_stage.py, through NativeV2.pose_stage). sq_sols[0] is the
    // inner square's IPPE pair, sq_sols[1] the outer's. Lowers a demoted corner's vis 2 -> 1 and
    // appends to `reasons`, as extract_corners does.
    void pose_stage(std::array<cv::Point2f, 8>& uv8, std::array<int, 8>& vis8,
                    const std::array<std::string, 8>& src8, std::vector<std::string>& reasons,
                    const std::vector<SubsetSolution>* sq_sols,
                    const std::array<cv::Point2f, 8>& uv8_measured, bool complete,
                    std::optional<SubsetSolution>& pose_out, bool& trusted,
                    std::vector<int>& demoted, const aigp::Upright* up = nullptr,
                    bool occluded = false, const aigp::Upright* up_fit = nullptr) const;
    // occluded (CornerConfig::occlusion_fit): a corner of this instance was held out as hidden behind a nearer ring (vis 0
    // already); with up_fit (the LEVEL attitude's Upright, whatever `up` is) the pose is gravity_pose on the corners that
    // remain, accepted at gravity_reproj_px and facing, else none. Without up_fit the flown fit runs on what remains.
private:
    Cam cam_;
    CornerConfig cfg_;
    SpeedConfig speed_;   // rank_early_accept / demote_max_rounds are read here; the rest by PipelineV2
    std::shared_ptr<WorkPool> pool_;
    // Measured state, not configuration: the erosion the edge refiner has seen so far in this
    // session. `mutable` because extract_corners() is const and this is an observation it
    // makes, like a running noise estimate -- it changes no decision about the blob it was
    // measured on, only the correction offered to a later blob the refiner cannot measure.
    mutable EdgeBias bias_;
public:
    const EdgeBias& edge_bias() const { return bias_; }
    void reset_edge_bias() const { bias_ = EdgeBias(); }
};

// ==========================================================================
// 3. Verdict -- flight_client/gate_verdict_v2.py
// ==========================================================================
extern const char* const kGATE;        // "gate"
extern const char* const kUNCERTAIN;   // "uncertain"
extern const char* const kREJECT;      // "reject"

struct VerdictConfig {   // py gate_verdict_v2.VerdictConfig
    double min_range_m = 0.3;
    double max_range_m = 200.0;
    bool require_facing = true;
    double pose_credible_reproj_px = 6.0;
    double hole_frac_lo = 0.10;
    double hole_frac_hi = 0.55;
    double hole_frac_good_lo = 0.15;
    double hole_frac_good_hi = 0.50;
    double ring_fill_lo = 0.70;
    double ring_fill_hi = 1.60;
    double ring_fill_absurd = 2.20;
    double range_rel_gate = 0.25;
    double range_rel_absurd = 0.30;
    double range_rel_reject = 0.50;
    double reproj_trusted_px = 4.0;   // gate_verdict_v2.VerdictConfig, = trusted_reproj_px (4.0 since 2026-09-20 pm)
    double reproj_reject_px = 6.0;
    int n_pts_trusted = 4;
    double aspect_no_hole = 2.2;
    double aspect_evidence = 3.5;
    double aspect_with_hole_max = 8.0;
    double red_hole_max = 30.0;
    double red_hole_junk = 40.0;
    double red_hole_good = 15.0;
    // (round 2 put a `hole_clear_min` here, for a judge() rescue that clamped `red_hole` when
    //  the opening's non-red regions were rim-disconnected. Round 5 deleted that rescue -- a
    //  candidate with a segmentation hole is hollow by construction and no colour share inside
    //  the opening is asked of it at all -- so the knob had no reader and is gone with it. The
    //  LIVE hole_clear_min is LocalizeConfig's, in the localize filter, which is off the
    //  board's publication path.)
    double red_ring_min = 30.0;
    // ---- C++-ONLY (round 10): IS THE RING A RING, ASKED AS A COVERAGE ---------------------
    // `red_ring_min` is a MEAN red dominance over the annulus compared against 30, which is the
    // MASK's PER-PIXEL admission margin (gate_detector._RED_DOM_MARGIN). Those are different
    // quantities: a mean over a band that straddles two edges, and a per-pixel decision. The
    // mean also falls with illumination, so the constant is a constant LIGHTING bar and it
    // rejected real far gates in shadow (0128 f790 missed by half a count).
    //
    // The scale-invariant question is the one the mask has already answered per pixel: WHAT
    // FRACTION OF THE ANNULUS IS MASK-RED. Measured on gate 1 at 8 m with the frame shrunk by
    // area until its bar matched the far gates' (round 9, nested_candidate_mechanism.md 9.2):
    //
    //     bar px   48.4  36.3  26.6  21.8  18.4  15.5  13.6  12.1  (and 10.7 on a second frame)
    //     fraction 0.88  0.88  0.87  0.88  0.87  0.86  0.85  0.84  (0.88)
    //
    // FLAT: 0.87 +/- 0.03 over a 4.5x range of scales. (The erosion model (bar-2e)/bar with the
    // documented 2.5 px per edge predicts 0.59 at bar 12 and is refuted by this measurement:
    // area downsampling averages the ring instead of eroding it.) So a whole gate's annulus is
    // ~0.87 mask-red at every size this detector resolves, at any range and any light level,
    // and the fragments that must be rejected -- a far gate of which the mask holds only the top
    // bar -- measure 0.21..0.45.
    //
    // 0.60 is about NINE SIGMA below the measured whole-gate law and above the fragment ceiling
    // of 0.45. It changes no verdict on any frame of the investigation; it reaches the same
    // answers for a reason that holds everywhere instead of by a number that happens to work at
    // 8 m. Off = the mean-level test.
    bool ring_red_frac_test = true;
    double ring_red_frac_min = 0.60;
    double red_ring_good = 40.0;
    double red_margin_gate = 40.0;
    int red_sample_min_px = 20;
    // UNUSED, both of them, and kept only so the field set still matches the frozen Python
    // dataclass (gate_v2_native.py's _fields check is exact). The airframe reject they fed is
    // not ported: the drone's own airframe is never in the image -- see verdict_v2.cpp.
    double airframe_min_area_px = 40000.0;
    int airframe_border_px = 3;
    double big_no_hole_uncertain_area_px = 20000.0;
    double min_est_side_px = 12.0;
    double clipped_gate_min_area_px = 8000.0;
    int clipped_gate_min_corners = 2;
    double score_gate = 0.75;
    double score_reject = 0.25;
    // ---- C++-ONLY (round 6): EXTERIOR BACKGROUND ADJACENCY ------------------------------
    // NOT a colour share of the candidate, and nothing to do with what is behind its opening
    // (round 5 removed that): a statement about the SPACE OUTSIDE ITS OUTER EDGE.
    //
    // A gate is a free-standing ring: 0.60 m of ring, then nothing. Along every side that is
    // neither clipped nor abutted by another red object, the space immediately outside its
    // outer edge images the venue -- floor, wall, sky, crowd -- which is not red-dominant. A
    // printed placard, checker block or panel on the red AI-GP banner is the opposite: it is
    // EMBEDDED in a red field, so the red continues outward on the sides that point into the
    // banner -- necessarily at least two, because an interior feature has red on both sides of
    // at least one axis. That is the whole discriminator, and it is structural: it survives any
    // range, viewpoint, venue and tap because the band it samples is defined in the gate's own
    // units (see ext_bg_lo_bar) and its verdict is a count of sides, not a level.
    //
    // ONE blocked side is allowed and expected: the surface the gate stands on. The take-off
    // pad is red and touches the bottom bar, and gate 1 on the pad measures 0.48..0.58 non-red
    // below and 0.98..1.00 on the other three. Two blocked sides is the print.
    bool ext_bg_test = true;
    // The band runs from ext_bg_lo_bar to ext_bg_hi_bar BAR WIDTHS outward along each side's
    // own outward normal, the bar width being the gate's own (1-kCONCENTRIC_K)/2 = 0.22235 of
    // its outer side = 0.600075 m. So the band is the same half-metre of real space at 3 m and
    // at 30 m, at 960 and at 1920 -- there is no pixel constant anywhere in this test. It
    // starts 0.3 bar widths out so that the mask's own edge transition (antialiasing, JPEG and
    // the resize) falls inside the frame, not inside the band.
    double ext_bg_bar_frac = (1.0 - 1.4986 / 2.69875) / 2.0;   // 0.222353, D-14 geometry
    double ext_bg_lo_bar = 0.30;
    double ext_bg_hi_bar = 1.00;
    // A side is FREE when at least this share of its in-frame samples is NOT red-dominant.
    // 0.90 leaves a tenth of the band to edge bleed and motion blur; measured free sides of
    // true gates read 0.98-1.00, measured print sides 0.00-0.83.
    double ext_bg_free_frac = 0.90;
    double ext_bg_red_dom = 30.0;              // the mask's own dominance margin (R - max(G,B))
    // The ring law's own per-pixel margin (ring_red_frac counts annulus pixels with dominance >= this). -1: ext_bg_red_dom, as
    // flown (one margin for both tests). Split 2026-12-07 so a dim venue (gate rings at dominance ~24-27) can lower the ring's
    // margin alone and leave the exterior-band printed_on_red test as flown.
    double ring_red_dom = -1.0;
    // The ring law's per-pixel margin RELATIVE to the ring's own brightness (2026-12-08):
    // native/detector_v2 verdict_v2.cpp / gate_v2_core.hpp (keys
    // verdict_ring_red_rel 0.26 / verdict_ring_red_floor 8). ring_red_rel > 0: a ring pixel is red when its
    // dominance >= max(ring_red_rel * L, ring_red_rel_floor), L = the mean of max(B,G,R) over the same annulus pixels; this
    // replaces ring_red_dom / ext_bg_red_dom for the ring law only (the exterior band keeps ext_bg_red_dom). His numbers: 0.26 =
    // 30 / 117, the absolute bar at gollum 0185's ring brightness; the bar is ~12 at the venue (frodo 0204, L ~45). The floor
    // keeps the bar off sensor noise in a dark ring. 0 = off, as flown.
    double ring_red_rel = 0.0;
    double ring_red_rel_floor = 8.0;
    // At most this many OBSERVABLE sides may be blocked. A side whose band is more than half
    // out of frame is not observable and is not counted either way -- clipping is missing
    // evidence, not evidence of a print -- and the test is skipped entirely below three
    // observable sides.
    int ext_bg_max_blocked = 1;
    int ext_bg_min_observable = 3;
    // RED THROUGH THE BAND (gsc-realgap, opt-in: DET_V3_EXT_BG_RAY_FRAC; 0 = off = the rule above alone).
    // The rule above counts red SAMPLES, so it cannot tell a red FIELD the candidate is printed on
    // from OTHER GATES that merely abut it in the image -- gates behind it, seen beside its ring.
    // MEASURED on 0185 (step3/progress.md 2026-11-03 [realgap]): gate 5 frontal at 9-10 m, net score 0.95-0.98,
    // 8-corner trusted PnP, rejected `printed_on_red:red_outside_2_of_4_sides` on 0.27, 0.47 and 0.93 s
    // runs of frames because gates 6-8 behind it border its left and right sides (free 0.64-0.90).
    // The difference is structural. A print is EMBEDDED: the field it sits on continues outward
    // past the whole band (0.7 of the candidate's own bar widths = 0.42 m in its own scale), so on
    // a print's blocked side the outward rays are red all the way through. A gate standing in
    // front of other gates is bordered by their RINGS, 0.6 m bars seen at depth ratio rho >= 1:
    // a bar crossing the band fills at most 0.6/rho of it, and a bar running outward along a ray
    // covers at most 0.6/(rho 2.69875) = 0.22/rho of the side's length, so even two such bars of
    // one gate at the same depth red-through under half of a side. With this on, a side is
    // blocked only if, besides the sample rule, at least this share of its in-frame rays is red
    // over every in-frame sample of the ray. A nearer red object (rho < 1: a closer ring, a red
    // banner or panel) still fills the band and still blocks: the rule only ever un-blocks.
    // NOT ADOPTED (step3/progress.md 2026-11-03 08:20): at 0.5 the newly published far (9.5-30 m)
    // gates raised 0200's fusion median/p90 (.0440/.0765 -> .0480/.0986) and suppressed the near
    // gate's per-frame fallbacks (amodal, GSC). Kept opt-in.
    double ext_bg_ray_frac = 0.0;
    // RED OF A GATE BEHIND IS BACKGROUND (det-fargate, opt-in: DET_V3_EXT_BG_BEHIND; false = off =
    // the flown rule; step3/report_fargate.md). The question the exterior band asks is "is the
    // space just outside this ring something it is NOT attached to?" -- venue, sky, or anything
    // farther away. Another gate's ring that the candidate stands IN FRONT of is exactly that:
    // the candidate's opaque frame occludes it, and its red says nothing about the candidate
    // being printed on anything. What the rule must keep refusing is red at the candidate's own
    // depth or nearer: the banner field a print is embedded in (and the red a print's own gate-
    // like square sits on), a gate's own ring around its inner cutout fitted as a gate, and a
    // NEARER ring overlapping the candidate's side (fbgate's F1 failures on 0200: the outer quad
    // bleeds onto that foreground red, 5-7 % too large, 0.5-1.1 m range error).
    // With this on, judge_all gives a candidate refused `printed_on_red` a second look: a red
    // band sample counts as background iff it lies on the RING (between the outer and inner
    // quads, each widened / narrowed by ext_bg_lo_bar of that ring's own bar width: the same
    // edge allowance the band starts at) of ANOTHER instance of the same frame that has a pose
    // and all eight corners, and whose range exceeds the candidate's by at least
    // ext_bg_behind_dz_m. Nothing else changes: unexplained red still blocks, the same
    // free share and side count decide, and every later test of the verdict still runs. The
    // depth margin is one outer width of the gate (D-14 geometry, 2.69875 m): two free-standing
    // rings cannot be nearer than that centre to centre, so a ring that clears it is behind the
    // candidate and not a part of it, whatever the PnP noise of the two at the ranges this
    // detector resolves (a few % of range). Rings at about the candidate's depth (the 9t/9b
    // stack, side-by-side gates) and every nearer one are left exactly as the flown rule
    // treats them. An instance without a pose, with a corner missing, or the candidate itself
    // without a pose, explains nothing: the rule only ever un-blocks, and only on evidence.
    bool ext_bg_behind = false;
    double ext_bg_behind_dz_m = 2.69875;
    // ...AND THE SIDE IT STILL ALLOWS IS NOT AN OCCLUDER (det-fargate D', opt-in: DET_V3_EXT_BG_BEHIND_THROUGH,
    // read only with ext_bg_behind). Once the rings behind are discounted, the flown rule's one allowed
    // blocked side -- meant for the surface a gate stands on -- can be spent on a NEARER ring abutting the
    // candidate's edge (0200 f1430-1437, 0134 f1474-1480: the far gate beside a near gate's bar), the
    // geometry of fbgate's F1 failures. Such a side is red THROUGH the band: on a freed candidate, a side
    // still blocked whose unexplained red fills every in-frame sample of at least this share of its rays
    // keeps the refusal. 0.5 is realgap F1's bound, fixed by geometry before any of this data: a ring at the
    // candidate's depth or behind it reds-through at most 0.44 of a side, so only a red field or a nearer
    // object reaches it.
    bool ext_bg_behind_through = false;
    double ext_bg_behind_through_frac = 0.5;
};

// det-fargate (VerdictConfig::ext_bg_behind): the ring of an instance standing behind the
// candidate, in DISTORTED pixels -- its outer and inner quads and the edge allowance in px.
struct ExtBgRing {
    std::array<cv::Point2f, 4> outer;
    std::array<cv::Point2f, 4> inner;
    double tol_px = 0.0;
    bool contains(float x, float y) const;   // on the ring, edges widened / narrowed by tol_px
};
// The ring of a gate whose eight corners (inner TL TR BR BL, outer TL TR BR BL; DISTORTED px) are `uv8`: tol_px = lo_bar * bar_frac
// * the mean outer side (VerdictConfig::ext_bg_bar_frac / ext_bg_lo_bar). False when a corner is not finite. ext_bg_behind and
// NetStage's occlusion-aware corner admission share it.
bool ext_bg_ring_of(const std::array<cv::Point2f, 8>& uv8, double bar_frac, double lo_bar, ExtBgRing& r);

struct Verdict {   // py gate_verdict_v2.Verdict
    std::string label;      // kGATE | kUNCERTAIN | kREJECT
    double score = 0.0;
    std::vector<std::string> reasons;
};

// py gate_verdict_v2.features() as a struct: one field per dict key, same name, NaN where
// the Python writes float("nan"). `bbox` is (x, y, w, h) -- _bbox() converts the xyxy.
struct Features {
    double area_px, hole_area_px;
    bool has_hole;
    double hole_frac;
    bool has_bbox;
    double bbox[4];                  // x, y, w, h
    double aspect;
    bool clipped;
    std::optional<bool> opening_ok;
    bool merged_junk;
    bool touches_bottom;
    double est_side_px;
    bool has_pose;
    double range_m, reproj_px;
    int n_pts;
    double facing;
    bool pose_trusted;
    double size_range_m, range_rel;
    double ring_fill, red_ring, red_hole, red_margin;
    double ring_red_bar;        // the per-pixel bar ring_red_frac was counted against (VerdictConfig::ring_red_rel); NaN when unmeasured
    double ring_red_frac;       // C++-ONLY (round 10): share of the annulus the MASK admits
                                // (dom >= ext_bg_red_dom). NaN when the annulus is not
                                // measurable. See VerdictConfig::ring_red_frac_test.
    // (round 2's `hole_clear` stood here and was never assigned by features_(); its reader in
    //  judge() went in round 5. Removed with VerdictConfig::hole_clear_min. The coverage
    //  itself still exists where it is used: gv2::hole_clear_coverage, filter_v2.cpp.)
    Features();
};

class Judge {
public:
    // `K` is used only for fx (py _fx_of); it is the caller's K, never re-read from JSON.
    Judge(const cv::Matx33d& K, const VerdictConfig& cfg);
    const VerdictConfig& cfg() const { return cfg_; }
    const cv::Matx33d& K() const { return K_; }   // py _fx_of(K)'s K, so a features() call
                                                  // made with a DEFAULT VerdictConfig (which
                                                  // is what passes_static does) keeps this fx
    // py features(gc, img_bgr, K, cfg, dom). `dom` empty => computed when img is given.
    Features features(const GateCorners& gc, const cv::Mat& img_bgr, const cv::Mat& dom) const;
    Features features_(const GateCorners& gc, const cv::Mat& img_bgr, const cv::Mat& dom) const;
    // py judge(gc, img_bgr, K, cfg, _dom)
    Verdict judge(const GateCorners& gc, const cv::Mat& img_bgr, const cv::Mat& dom) const;
    // judge() with the rings of instances BEHIND the candidate (VerdictConfig::ext_bg_behind):
    // red band samples on one of them count as background in the printed_on_red side test.
    // nullptr = judge() exactly.
    Verdict judge_behind(const GateCorners& gc, const cv::Mat& img_bgr, const cv::Mat& dom,
                         const std::vector<ExtBgRing>* behind) const;
    // py judge_all(gcs, img_bgr, K, cfg) -- one frame, with the frame-level airframe context.
    // `dom_in` empty = compute the frame's red dominance here (the Python); given = use it.
    // `pool` (2026-11-21): the candidates judged on it (each verdict reads its own candidate and the frame alone, kept by
    // index: the same verdicts); nullptr: one by one.
    std::vector<Verdict> judge_all(const std::vector<GateCorners>& gcs, const cv::Mat& img_bgr,
                                   const cv::Mat& dom_in = cv::Mat(), WorkPool* pool = nullptr) const;
private:
    // judge_all's second look under VerdictConfig::ext_bg_behind (verdict_v2.cpp)
    void ext_bg_behind_pass(const std::vector<GateCorners>& gcs, const cv::Mat& img_bgr,
                            const cv::Mat& dom, std::vector<Verdict>& out) const;
    cv::Matx33d K_;
    VerdictConfig cfg_;
};

// ==========================================================================
// 4. Localization filter -- flight_client/gate_localize_filter_v2.py
// ==========================================================================
struct LocalizeConfig {   // py gate_localize_filter_v2.LocalizeConfig
    double range_min_m = 2.0;
    double range_max_m = 18.0;        // env LOC_MAX_RANGE_M, read on the PYTHON side (20 until 2026-09-21)
    double max_reproj_px = 2.0;
    int multi_fit_pts = 6;
    double multi_fit_px = 3.0;
    double reproj_side_frac = 0.005;
    double max_normal_tilt = 0.45;
    int min_confirmed = 4;
    int strong_fit_pts = 6;
    double strong_fit_px = 1.5;
    double size_agree_frac = 0.25;
    double outer_m = 2.69875;
    double inner_m = 1.4986;
    int min_hits = 3;
    int window = 10;
    bool dedup = true;
    double match_frac = 0.5;
    double range_ratio = 1.25;
    bool require_verdict_gate = true;
    double hole_red_max = 60.0;
    double ring_red_min = 40.0;
    // C++-ONLY (round 10), the same substitution as VerdictConfig::ring_red_frac_test and for
    // the same reason: `ring_red_min` is a MEAN red dominance over the annulus, i.e. a level,
    // and a level is an illumination bar. The scale-free question is the one the mask already
    // answered per pixel -- what FRACTION of the annulus is mask-red -- which measures
    // 0.87 +/- 0.03 on a whole gate from a 48 px bar down to an 11 px one (round 9,
    // nested_candidate_mechanism.md 9.2) and 0.21-0.45 on a fragment of one. 0.60 is the same
    // bound the verdict uses, ~9 sigma below the whole-gate law and above the fragment ceiling.
    // CONSISTENCY ONLY: this file is the localize filter, which the board does not run
    // (board_vs_checkout.md 1.6); it changes replays and the quick-look, not a flight. Off =
    // the mean-level test. Not read from the Python dict, as the other C++-only knobs are not.
    bool ring_red_frac_test = true;
    double ring_red_frac_min = 0.60;
    double red_margin_min = 20.0;
    double hole_clear_min = 0.60;
    double red_px_dom = 30.0;
    double hole_shrink = 0.85;
    // DET_V3_FILTER_COLOUR_GUARD_FIX (docs/V3_XRAY.md 5d), C++-only, OFF by default. The
    // Python filter skips its whole colour block when every colour threshold is neutralised
    // (gate_localize_filter_v2.colour_tests_active), which is what gate_detector.localize_config
    // does on the flight path; this filter never did, so `no_colour_stats` and the C++-only
    // `ring_not_red` (ring_red_frac_test) still refused rows the console calls colour-off. On:
    // the same skip, by the same sentinels (hole_red_max < 1e5, ring_red_min > -1e5,
    // red_margin_min > -1e5, hole_clear_min > 0 -- any one keeps the block).
    bool colour_guard_fix = false;
};

// The gate centre of a candidate whose corners were never extracted, in distorted pixels
// (helpers_v2.cpp). NOT a port of anything: the Python reference never needs it, because it
// extracts every candidate. In order of preference:
//   1. the centroid of the ADMITTED OPENING's contour (cv::moments over hole_pts) -- the
//      opening's centre is the gate's centre by construction, and it is the point the
//      classical detector's bearing-only observations also carry;
//   2. the centroid of the candidate's own mask pixels, read over its BBOX ONLY (a far
//      candidate's bbox is a few thousand pixels; the mask itself is full-frame) -- for a
//      complete, unoccluded red ring this IS the ring's centre;
//   3. the bbox centre, when the mask is empty or absent.
// Cost is O(hole contour) or O(bbox area); nothing else is touched.
cv::Point2f candidate_centre(const GateCandidate& c);

// The V3 x-ray arm's measurements on one XR candidate (xray_v3.cpp; XrConfig). `encl` is the
// opening rect of the gate it is seen through (width 0: none found), `parent_mask` that gate's
// own full-frame mask (may be empty). A pure function of its arguments.
struct XrEval {
    bool has_opening = false;
    double accounted = 0.0;      // gate (1): (own ring + hidden by the near frame or the border) / ring
    double explained = 0.0;      // explained / missing ring pixels (1 when none missing), reported
    double fill = 0.0;           // own-ring pixels / predicted ring pixels
    int confirmed = 0;           // measured corners the refiner confirmed (vis8 == 2)
    int n_meas = 0;              // measured corners: present and not 'derived'
    double spread_frac = 0.0;    // max |pair centre i - pair centre j| / predicted outer side
    double side_px = 0.0;        // predicted outer side, px
    cv::Point2f centre;          // median pair centre (NaN when n_meas < 2)
    bool gate1 = false, gate2 = false;
    std::string why;             // the first failure, or "pass"
};
XrEval xr_evaluate(const GateCorners& gc, const GateCandidate& cand, const cv::Rect& encl,
                   const cv::Mat& parent_mask, const XrConfig& cfg);
// The candidate whose admitted opening holds at least half of cands[i]'s bbox (largest overlap
// first), among candidates of larger area -- the nearer gate; -1 when none. `encl` gets that
// opening's bounding rect. The same reading as segment_v2.cpp's geometric occlusion pass.
int xr_enclosing(const std::vector<GateCandidate>& cands, size_t i, cv::Rect& encl);

// py corner_bbox(gc) -> (x1, y1, x2, y2)
std::array<double, 4> corner_bbox(const GateCorners& gc);
// py _side_px(gc); NaN when neither square is complete
double side_px(const GateCorners& gc);
// py _hole_clear_coverage(gc, dom, shrink, red_dom); NaN when the inner quad is absent
double hole_clear_coverage(const GateCorners& gc, const cv::Mat& dom, double shrink,
                           double red_dom);

// py passes_static(gc, verdict_label, fx, cfg, img_bgr, dom, K). `img_bgr` empty skips the
// colour tests exactly as `img_bgr is None` does; `judge` supplies features().
std::pair<bool, std::string> passes_static(const GateCorners& gc, const std::string& label,
                                           double fx, const LocalizeConfig& cfg,
                                           const cv::Mat& img_bgr, const cv::Mat& dom,
                                           const Judge& judge, const aigp::Upright* up = nullptr,
                                           const Cam* size_angular = nullptr);
// anygap DET_V2_SIZE_ANGULAR (py gate_localize_filter_v2._size_range_angular): the range the
// longest outer edge (else the inner, scaled to outer) implies from the ANGLE its two corners
// subtend (undistorted rays through K^-1), instead of fx * outer_m / side_px. The pixel form
// reads short by up to 1/cos^2 of the off-axis angle at the image border (pinhole radial
// stretch), which refuses correct PnPs there. NaN when neither square is complete.
double size_range_angular(const GateCorners& gc, const Cam& cam, double outer_m);

class LocalizeFilter {
public:
    explicit LocalizeFilter(const LocalizeConfig& cfg);
    const LocalizeConfig& cfg() const { return cfg_; }
    // py LocalizeFilter.update(k, gcs, verdicts, fx, img_bgr, K) -> [(usable, reason)]
    // `dom_in` empty = compute the frame's red dominance here (the Python); given = use it.
    std::vector<std::pair<bool, std::string>> update(int k, const std::vector<GateCorners>& gcs,
                                                     const std::vector<std::string>& labels,
                                                     double fx, const cv::Mat& img_bgr,
                                                     const Judge& judge,
                                                     const cv::Mat& dom_in = cv::Mat(),
                                                     const aigp::Upright* up = nullptr);
    void reset() { tracks_.clear(); }
    // SpeedConfig::far_bearing_only, handed down by PipelineV2 (it is not a LocalizeConfig
    // field -- that struct's field set is checked against the frozen Python dataclass).
    // With it on, a detection whose range is the ONLY thing wrong with it -- a
    // `far_bearing_only` emit, or a pose past range_max_m -- comes back as
    // (false, "bearing_only") instead of (false, "range=..."): still not localizable, but
    // refused for a different reason, which is what tools/replay/v2_quicklook.py draws
    // distinctly. Nothing else about the filter changes, and with the flag off the pairs are
    // byte for byte the Python's.
    void set_far_bearing_only(bool on) { far_bearing_ = on; }
    bool far_bearing_only() const { return far_bearing_; }
    // anygap DET_V2_SIZE_ANGULAR, handed down the same way (not a LocalizeConfig field): with a
    // camera set, passes_static size-checks with size_range_angular; nullptr = the pixel form.
    void set_size_angular(const Cam* cam) { ang_on_ = cam != nullptr; if (cam) ang_cam_ = *cam; }
    bool size_angular() const { return ang_on_; }
private:
    struct Track {
        double cx, cy, size, range_m;
        std::vector<int> hits;
    };
    std::vector<std::pair<bool, std::string>> dedup(const std::vector<GateCorners>& gcs,
                                                    std::vector<std::pair<bool, std::string>> out) const;
    LocalizeConfig cfg_;
    std::vector<Track> tracks_;
    bool far_bearing_ = false;
    bool ang_on_ = false;
    Cam ang_cam_;
};

// ==========================================================================
// The whole v2 path, for the drone's pure-C++ stack (no Python anywhere below this).
// ==========================================================================
class PipelineV2 {
public:
    PipelineV2(const Cam& cam, const MaskConfig& mc, const SegmentConfig& sc,
               const CornerConfig& cc, const VerdictConfig& vc, const LocalizeConfig& lc,
               const SpeedConfig& sp = SpeedConfig());
    const SpeedConfig& speed() const { return speed_; }
    // Also (re)sizes the pool when `threads` changed (pipeline_v2.cpp).
    void set_speed(const SpeedConfig& s);
    // The pool this pipeline runs its candidates and row bands on; never null (a 1-thread
    // pool runs everything inline). Shared with the Segmenter.
    WorkPool& pool() const { return *pool_; }
    int threads() const;                        // the pool's thread count (>= 1)
    // py gate_corners_v2.detect_gates_v2(img, K, dist, seg_cfg, cfg), with the SpeedConfig's
    // pre-extraction prune, candidate cap and per-frame budget applied between the segmenter
    // and the corner extractor (a skipped candidate comes back as an empty GateCorners whose
    // `reasons` say why). With every knob at 0 this is the Python, candidate for candidate.
    // `strong_in`: the classical detector's red_gate_mask of this frame, when the caller has
    // it (Segmenter::segment_gates); empty = computed here. `strong_out`: receives the strong
    // mask that was used (Segmenter::segment_gates), for the classical detector's turn.
    // The candidates that pass the prune / cap run on pool() and come back in candidate
    // order, bit-identical to the serial path (SpeedConfig::threads).
    // `up` (--gate-upright level, upright.hpp): the frame's vertical for every normal test of the
    // corner and cref stages; nullptr = the flown camera-frame tests
    std::vector<GateCorners> detect_gates_v2(const cv::Mat& img_bgr,
                                             SegmentDebug* debug = nullptr,
                                             const cv::Mat& strong_in = cv::Mat(),
                                             cv::Mat* strong_out = nullptr,
                                             const aigp::Upright* up = nullptr) const;
    // The same, with the CPU budget's clock started at `t_frame_cpu` (prof_clock() seconds) instead of at the call: FrameDriver
    // computes the strong mask first (strong_mask(), to start the classical stage on its own thread) and starts the clock
    // before it, so SpeedConfig::detect_budget_ms charges the mask to the frame exactly as when the segmenter computed it.
    std::vector<GateCorners> detect_gates_v2_from(const cv::Mat& img_bgr, const cv::Mat& strong_in, cv::Mat* strong_out,
                                                  const aigp::Upright* up, double t_frame_cpu,
                                                  SegmentDebug* debug = nullptr) const;
    // This frame's strong mask exactly as segment() computes it when it is given none (the segmenter's RedMask)
    cv::Mat strong_mask(const cv::Mat& img_bgr) const;
    // detect_gates_v2 in its two halves, for the frame pipeline (pipeline_async_v2.cpp),
    // which runs them on two threads one frame apart: detect_gates_v2 IS segment() then
    // corners_of() with the same arguments (pipeline_v2.cpp), so both paths run the same
    // code in the same order on a frame and produce the same output.
    std::vector<GateCandidate> segment(const cv::Mat& img_bgr,
                                       const cv::Mat& strong_in = cv::Mat(),
                                       cv::Mat* strong_out = nullptr,
                                       SegmentDebug* debug = nullptr) const;
    // The prune / cap / budget decisions, the extractions on pool(), in candidate order.
    // `dom_in`: the frame's red_dominance_f32 when the caller has it (PipelineV2Async, whose
    // stages must not share frame_dom's one-frame cache); empty = frame_dom(img_bgr) here,
    // which is what detect_gates_v2 passes. `t_frame_cpu` = prof_clock() at the start of the
    // frame's work, the clock SpeedConfig::detect_budget_ms is measured against.
    // `first` / `prior` (DET_V3_UNION_ARMS, union_stage): slots [0, first) are `prior`'s, already
    // extracted, and only the candidates from `first` on are decided and extracted.
    std::vector<GateCorners> corners_of(const cv::Mat& img_bgr,
                                        const std::vector<GateCandidate>& cands,
                                        const cv::Mat& dom_in, double t_frame_cpu,
                                        size_t first = 0,
                                        const std::vector<GateCorners>* prior = nullptr,
                                        const aigp::Upright* up = nullptr) const;
    // DET_V3_UNION_ARMS, after corners_of on the same frame (detect_gates_v2, and stage B of
    // PipelineV2Async): the frame gate (SegmentConfig::union_gate_w_px), then each arm's
    // segmentation on the flown strong mask, its new candidates appended to `cands` and extracted
    // into `gcs`. A no-op with no arm.
    void union_stage(const cv::Mat& img_bgr, const cv::Mat& strong, std::vector<GateCandidate>& cands,
                     std::vector<GateCorners>& gcs, const cv::Mat& dom_in, double t_frame_cpu,
                     const aigp::Upright* up = nullptr) const;
    // DET_V3_CREF's fallback (SegmentConfig::cref_fallback), after corners_of and before union_stage
    // on the same frame. A no-op with it off.
    void cref_stage(const cv::Mat& img_bgr, std::vector<GateCandidate>& cands, std::vector<GateCorners>& gcs,
                    const cv::Mat& dom_in, const aigp::Upright* up = nullptr) const;
    // One record per frame union_stage saw, in order: the measured median edge width (full-res px,
    // NaN = none measurable), whether the frame had no flown candidate, and why the arms ran
    // (0 no, 1 blur, 2 no-candidate cadence, 3 ungated). Read and cleared by the caller.
    struct UnionGateRec { double w_px; bool nocand; int fired; };
    std::vector<UnionGateRec> take_union_gate_hist() const {
        std::vector<UnionGateRec> r;
        r.swap(union_hist_);
        return r;
    }
    std::vector<Verdict> judge_all(const std::vector<GateCorners>& gcs, const cv::Mat& img) const {
        return judge_.judge_all(gcs, img, frame_dom(img), pool_.get());
    }
    std::vector<std::pair<bool, std::string>> localize(int frame_idx,
                                                       const std::vector<GateCorners>& gcs,
                                                       const std::vector<Verdict>& verdicts,
                                                       const cv::Mat& img_bgr);
    // The frame's red_dominance_f32, computed ONCE per frame and shared by the corner
    // refiner's crops, the verdict and the filter (the Python computes it three times; the
    // values are the same float32s). The three calls arrive separately with the same image,
    // so the cache is keyed on the image's CONTENT: a copy of the last frame is kept and
    // compared byte for byte (a buffer the caller reuses for the next frame cannot alias a
    // stale dom). An empty image gives an empty Mat.
    const cv::Mat& frame_dom(const cv::Mat& img_bgr) const;
    // Per-candidate work of the last detect_gates_v2 call, in output order, when prof_on:
    // the cv::solvePnP calls each candidate's extraction made (0 for a skipped one). For the
    // bench's rank / budget analysis; not part of the output.
    const std::vector<int>& last_work() const { return last_work_; }
    Segmenter& segmenter() { return seg_; }
    Segmenter* segmenter_chroma() { return seg_chroma_.get(); }   // DET_V3_SEG_CHROMA, else null
    std::vector<std::shared_ptr<Segmenter>>& segmenters_union() { return seg_union_; }   // DET_V3_UNION_ARMS
    CornerExtractor& corners() { return corners_; }
    Judge& judge() { return judge_; }
    LocalizeFilter& filter() { return filter_; }
private:
    Cam cam_;
    Segmenter seg_;                     // always the FLOWN segmentation (chroma_shade off)
    // DET_V3_SEG_CHROMA: a second segmenter with SegmentConfig::chroma_shade on, whose
    // candidates are ADDED only where no flown candidate's bbox overlaps (PipelineV2::segment).
    std::shared_ptr<Segmenter> seg_chroma_;
    int chroma_max_ = 0;                // SegmentConfig::chroma_max_candidates, with seg_chroma_
    // DET_V3_UNION_ARMS: one segmenter per arm (empty = off), and the per-frame extraction cap
    std::vector<std::shared_ptr<Segmenter>> seg_union_;
    int union_max_ = 0;
    std::unique_ptr<CornerExtractor> corners_chroma_;   // DET_V3_CREF: the chromaticity refiner, else null
    bool cref_chroma_cands_ = false, cref_fallback_ = false;
    double cref_tilt_sin_ = 0.0;
    double union_gate_w_ = 0.0;           // SegmentConfig::union_gate_w_px
    int union_nocand_every_ = 2;          // SegmentConfig::union_gate_nocand_every
    mutable long union_nocand_n_ = 0;     // frames with no flown candidate seen so far
    mutable std::vector<UnionGateRec> union_hist_;
    // the chroma arm's second pass, appended to `out` (PipelineV2::segment). `gated` (chroma_gate_ already asked, and said yes)
    // and `launched` (its GPU call queued by chroma_launch_, to collect): PipelineV2::segment's split; both false: all of it here
    void add_chroma_(const cv::Mat& img_bgr, const cv::Mat& strong, const cv::Mat& mask0, SegmentDebug* debug,
                     std::vector<GateCandidate>& out, bool gated = false, bool launched = false) const;
    // add_chroma_ in its two halves (2026-11-21): the chroma segmentation's candidates (`extra`; false: it adds nothing, as
    // add_chroma_'s early returns), its per-component loop handed to `hook` when non-null (Segmenter::CompJobs); then the
    // dedup against the flown candidates and the append
    bool chroma_extra_(const cv::Mat& img_bgr, const cv::Mat& strong, const cv::Mat& mask0, SegmentDebug* debug, bool gated,
                       bool launched, const std::function<void(const Segmenter::CompJobs&)>* hook,
                       std::vector<GateCandidate>& extra) const;
    void chroma_merge_(std::vector<GateCandidate>& out, const std::vector<GateCandidate>& extra) const;
    // add_chroma_'s cheap gate (SegmentConfig::chroma_gain_min): true when the chroma arm must run
    bool chroma_gate_(const cv::Mat& img_bgr, const cv::Mat& strong) const;
    CornerExtractor corners_;
    Judge judge_;
    LocalizeFilter filter_;
    SpeedConfig speed_;
    std::shared_ptr<WorkPool> pool_;
    mutable cv::Mat frame_copy_;   // the image frame_dom_ was computed from
    mutable cv::Mat frame_dom_;
    mutable unsigned long long frame_dom_id_ = 0;   // ... or its binding (gpu::bound_id) when it was the bound frame
    mutable std::vector<int> last_work_;
};

// ==========================================================================
// Frame pipelining (opt-in; pipeline_async_v2.cpp): the segmentation of frame k+1 overlaps
// the corners + verdict of frame k on two stage threads. submit() copies the frame and
// returns at once; poll() hands the finished frames back IN SUBMISSION ORDER, each with the
// capture time it was submitted with (so the ESKF rewinds to the right epoch), its own copy
// of the image, the corners, the verdicts and the strong mask. Per frame the output is
// identical to detect_gates_v2 + judge_all on the same PipelineV2 (the same code runs, one
// frame at a time per stage); what changes is that a result arrives one frame later than
// the synchronous call would return it. The persistence filter (localize) is NOT run here:
// the caller feeds it in poll() order, which is frame order. Single producer.
// ==========================================================================
struct AsyncResult {
    long seq = -1;                 // 0, 1, 2, ... in submission order
    double t_cap = 0.0;            // as submitted
    cv::Mat img;                   // the pipeline's own copy of the frame
    cv::Mat strong;                // the strong mask used (for the classical detector)
    std::vector<GateCorners> gcs;
    std::vector<Verdict> verdicts;
    double seg_ms = 0.0, cor_ms = 0.0;   // wall ms each stage spent on this frame
};

class PipelineV2Async {
public:
    // `pipe` must outlive this object and must not be used synchronously while frames are
    // in flight (frame_dom's cache and the profiling counters are per pipeline).
    explicit PipelineV2Async(PipelineV2& pipe);
    ~PipelineV2Async();                        // stop()s
    PipelineV2Async(const PipelineV2Async&) = delete;
    PipelineV2Async& operator=(const PipelineV2Async&) = delete;
    // Queue a frame (copied). `strong_in` as detect_gates_v2's. Returns its seq.
    // `up`: the frame's Upright (--gate-upright level), carried with the frame to its corner stage
    long submit(const cv::Mat& img_bgr, double t_cap, const cv::Mat& strong_in = cv::Mat(),
                const aigp::Upright* up = nullptr);
    // The next finished frame in order; with wait = false, nullopt when none is finished.
    std::optional<AsyncResult> poll(bool wait);
    int pending() const;                       // submitted and not yet polled
    void stop();                               // finish nothing more; joins the stage threads
    // Frames completed per second over the object's life (poll()ed results / elapsed wall).
    double throughput_hz() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// --- per-stage CPU time (s) and work counters, for the timing table ----------------------
// The clock is CLOCK_THREAD_CPUTIME_ID, not the wall clock: the bench machine runs other
// jobs while the bench does, and only this thread's own CPU time is comparable between
// runs. A no-op unless prof_on.
// THREAD-LOCAL since the parallel pass: every thread accumulates into its own arrays, and
// WorkPool::run adds what its workers accumulated into the caller's before returning, so a
// caller reading prof[] / pcount[] after detect_gates_v2 sees the whole frame's work (the
// counts are integers: the sum is exact in any order; the times are the CPU time summed
// over the threads, i.e. work, not wall). PipelineV2Async's stage threads are merged into
// the poll()ing thread's arrays in the same way.
enum ProfStage {
    PV_MASK, PV_SEGMENT, PV_CORNERS, PV_VERDICT, PV_FILTER,
    // sub-stages: nested inside the five above, so they do NOT sum to the total.
    PV_SEG_HYST, PV_SEG_CONTOURS, PV_SEG_COMPS, PV_SEG_OPENINGS,
    PV_COR_CTX, PV_COR_QUADS, PV_COR_REFQ, PV_COR_LINES, PV_COR_DERIVE,
    PV_COR_REFALL, PV_COR_SUBSET, PV_COR_CORNER, PV_COR_SOLVESQ,
    PV_COR_PREP, PV_COR_RANK, PV_COR_SQLOOP,
    PV_VER_DOM, PV_VER_FEAT, PV_FIL_DOM, PV_FIL_STATIC, PV_FIL_HOLE,
    // (2026-11-14, v3_gsc_bench) inside PV_MASK: the classical chroma hysteresis (labels + fill); inside PV_SEG_HYST: the
    // pixel passes + 5x5 close, and the components + keep / erase + low-fill closes; DET_V3_SEG_CHROMA's cheap gate, its
    // full-resolution chroma pass, and the changed-components restriction
    PV_MASK_HYST, PV_HYST_PIX, PV_HYST_CC, PV_CHR_GATE, PV_CHR_NEW, PV_CHR_CC,
    // (2026-11-16) inside PV_COR_SOLVESQ / every pose::solve_square: the IPPE_SQUARE twins, their polish, their
    // _make_solution, and the DLT-seeded ITERATIVE rescue (corners_pose.cpp; the v3_fast() path, corners_pose_fast.cpp,
    // charges the same four)
    PV_SQ_IPPE, PV_SQ_POLISH, PV_SQ_MKSOL, PV_SQ_FALLBACK,
    // inside PV_COR_CORNER (one measured corner, corners_refine.cpp): the profiles' cv::remap, the edge-line fits (their
    // undistort and TLS), and the rest of edge_crossings (the plateaus, the crossings)
    PV_REF_REMAP, PV_REF_FIT, PV_REF_XING,
    // (2026-11-16) Segmenter::segment_from_mask broken down: the whole call; inside PV_SEG_COMPS the ring build (fill +
    // holes + and), the nested tests and carve, the stacked readings, the signage / panel-print kills, the split, the
    // band limit and its remainders; make_candidate (all its calls, wherever they are made: it is ALSO inside the stages
    // that call it) and, inside that, its findContours, its full-frame mask and its seam dilate; after the loop the
    // strong restore (and its own findContours) and the links / sort / occlusion pass
    PV_SC_TOTAL, PV_SC_OWN, PV_SC_NEST, PV_SC_STACK, PV_SC_KILL, PV_SC_SPLIT, PV_SC_JUNK, PV_SC_MAKE, PV_SC_MKCONT,
    PV_SC_MKMASK, PV_SC_MKSEAM, PV_SC_RESTORE, PV_SC_RSTCONT, PV_SC_POST,
    // segment_from_mask's WALL time (steady clock, not this thread's CPU): part of it may run on the pool
    PV_SC_WALL,
    // (2026-11-17) inside PV_SEG_HYST: the wall time the hysteresis waited for the GPU (hyst_weakc / hyst_seg). ProfTimer is the
    // thread's CPU time, and a wait may spin (WSL's does): PV_SEG_HYST - PV_HYST_WAIT is the hysteresis' own CPU work
    PV_HYST_WAIT,
    // (2026-11-17, v3-orin-cost) WALL time (steady clock) on the calling thread of the frame's serial stages, for the critical
    // path: the strong mask (its GPU wait included), the flown hysteresis (hysteresis_mask), the chroma arm (add_chroma_), the
    // corner stage (corners_of: its pool's wall), the cref and union stages
    PV_W_MASK, PV_W_HYST, PV_W_CHROMA, PV_W_CORNERS, PV_W_CREF, PV_W_UNION,
    // (2026-11-21) WALL time inside segment_from_mask on the calling thread: the contour trace (GPU crops or findContours), the
    // per-component loop (run_components) and, of it, its longest single component; the strong restore; and inside corners_of
    // the longest single candidate's extraction (the pool's critical path); and the wall time PipelineV2::segment's chroma
    // arm waited for its GPU call while the flown pass's components ran on the pool's workers (not idle time: a wait the
    // workers' CPU work may hide, which the Orin prediction must not subtract as GPU wait)
    PV_W_SCTRACE, PV_W_SCCOMPS, PV_W_SCMAXC, PV_W_SCREST, PV_W_CORMAX, PV_W_OVLWAIT,
    // (2026-11-21, v3_gpu_refine) inside the corner stage: the plans' CPU (CornerExtractor::plan_refine, all threads) and the
    // WALL time of their one GPU call (gpu::refine_edges, its wait included)
    PV_COR_PLAN, PV_W_CORGPU,
    PV_N };
extern const char* const kProfNames[PV_N];
extern std::atomic<bool> prof_on;
extern thread_local double prof[PV_N];
double prof_clock();   // this thread's CPU seconds, for hand-placed accumulation
struct ProfTimer {
    int stage;
    double t0;
    explicit ProfTimer(int s);
    ~ProfTimer();
};
// the same, on the steady (wall) clock: the PV_W_* stages
struct ProfWall {
    int stage;
    double t0;
    explicit ProfWall(int s);
    ~ProfWall();
};

// --- deterministic work counters ---------------------------------------------------------
// The same inputs give the same numbers whatever else the machine is doing, so a commit's
// effect is read off these as well as off the clock.
enum ProfCount {
    PC_CANDS,        // candidates segmentation produced
    PC_EXTRACTED,    // candidates that entered the corner extractor
    PC_SOLVEPNP,     // cv::solvePnP calls (all of them)
    PC_IPPE,         // cv::solvePnPGeneric(IPPE_SQUARE) calls
    PC_REFCORNER,    // _RefineCtx.corner bodies actually measured (memo misses)
    PC_REFMEMO,      // memo hits
    PC_CCPASS,       // connectedComponents* calls
    PC_MASKPX,       // pixels the full-frame mask / hysteresis passes touched
    PC_DOMPX,        // pixels red_dominance_f32 produced
    PC_FMT,          // reason strings formatted
    PC_PRUNED,       // candidates the SpeedConfig prune / cap / budget kept out of the extractor
    PC_FARBEAR,      // of those, the ones SpeedConfig::far_bearing_only gave a cheap
                     // bearing-only result to (a centroid each; always <= PC_PRUNED)
    PC_STACKSPLIT,   // stacked double gates the segmenter replaced by their two halves
                     // (SegmentConfig::stacked_pair_split); the SPLITS, so the candidate
                     // count rises by one per unit
    PC_STACKROWS,    // of those splits, the ones decided by the RED ROW PROFILE because the
                     // mask did not enclose both openings. Disjoint from PC_STACKSPLIT: the
                     // openings are always tried first and this is only their fallback
    // (2026-11-16) pose::solve_square: its calls, the LM passes its polish ran, the DLT-seeded rescues it entered, and the
    // calls by site (the quad ranking; of those, the ones at a level reached only because every quad of the level above failed;
    // the complete-blob outer quad; the line method / the opening off the outer contour). The remainder of n.solvesq is the
    // classical lane's rolling-shutter re-pose (frame_driver.cpp) and the pose_stage entry points.
    PC_SOLVESQ, PC_SQ_POLISHPASS, PC_SQ_FALLBACK, PC_SQ_RANK, PC_SQ_LATE, PC_SQ_COMPLETE, PC_SQ_LINE,
    PC_SC_CALLS,     // Segmenter::segment_from_mask calls (the flown pass, the chroma arm's, the union's)
    PC_SC_CONTOURS,  // contours its findContours returned (components and holes)
    PC_SC_COMPS,     // top-level components that passed the filled-area gate and had their ring built
    PC_SC_MAKE,      // make_candidate calls
    PC_SC_RESTORE,   // strong-restore components not represented, i.e. that had their ring built
    // (2026-11-21, v3_gpu_refine) the corner stage's GPU plans: the edges sent to the GPU, and the planned corners an extraction
    // finished from them (each also counted in PC_REFCORNER)
    PC_GPU_EDGES, PC_GPU_USED,
    PC_N };
extern const char* const kCountNames[PC_N];
extern thread_local double pcount[PC_N];
inline void pc_add(int i, double n) {
    if (prof_on) pcount[i] += n;
}

// --- small shared helpers (helpers_v2.cpp) ------------------------------------------------
bool is_finite(const cv::Point2f& p);
bool is_finite(const cv::Point2d& p);
// py np.isfinite(uv8).all(axis=1)
std::array<bool, 8> finite8(const std::array<cv::Point2f, 8>& uv8);
// py cv2.contourArea / boundingRect on a float point list
double quad_area(const cv::Point2d q[4]);                    // py _quad_area (shoelace / 2)
void shrink_quad(const cv::Point2d q[4], double k, cv::Point2d out[4]);   // py _shrink_quad
// py "%.2f"-style formatting is done with snprintf in the reason strings; this wraps it.
std::string fmt(const char* f, ...);

}  // namespace gv2
