// net_stage.hpp -- the learned detector's frame after the network, in C++ (flight_client/gate_net.py LearnedStage.observe with
// DET_NET_FALLBACK off): the net's instances -> GateCorners (corner_slots, cand_for) -> v2's own pose stage -> judge ->
// V2Publisher (localize filter, DET_VERIFIED_ONLY, the caps) -> the far bound -> the 'v2+net+' tag -> the publish rule -> the
// pose covariance (with the net's corner scores) -> the frame's sightings. No TensorRT here: the instances come in as numbers
// (the node's gnet::LearnedFrameDriver makes them), so this part builds in aigp_core and is tested without a GPU.
//
// What is NOT ported, and refused with a message (NetStage::unsupported): DET_NET_TRUST_SIDE_FRAC > 0, DET_NET_STACKED_RIGID,
// the classical fallbacks (DET_NET_FALLBACK other than off), the onboard amodal fallback (DET_NET_AUX_ONBOARD). The mode the
// graph flies (ml_gsc: runs/detector/ml_main_net.yaml) uses none of them.
//
// NOT in the Python (2026-11-21): with NetStageConfig::refine on (the node's net_refine, default on), the net's corners go through
// NetRefiner (net_refine.hpp) before the pose stage -- V3's edge refiner on the tap, the half-pixel term, the shift bar, the
// foreign-edge abstain -- and a fit that mixes refined and unrefined corners is re-solved with each corner's measured weight.
// Every sighting carries its corners' outcomes (SightingOut::corner_flags).
#pragma once

#include <array>
#include <memory>
#include <string>
#include <vector>

#include "frame_driver.hpp"
#include "net_refine.hpp"

namespace gv2 {

struct NetInstance {                  // gate_net.NetFrame's i-th row, in the picture's (tap) pixels
    float score = 0.0f;
    double box[4] = {0, 0, 0, 0};     // xyxy
    double kpts[16] = {0};            // 8 x (x, y), inner TL TR BR BL then outer (slot order)
    double kconf[8] = {0};            // the keypoint scores
};

struct NetStageConfig {               // gate_net.NetConfig's fields this stage reads
    double corner_conf = 0.3;         // DET_NET_CORNER_CONF
    // DET_NET_BORDER_PX: a corner closer than this to the picture's border (tap px) is not admitted -- the picture cannot show
    // it, and the net parks its guess for a corner the border cuts on the border (gate_net.corner_slots). 0: as flown.
    double border_px = 0.0;
    double trust_side_frac = 0.0;     // DET_NET_TRUST_SIDE_FRAC (> 0 is refused)
    bool require_gate = false;        // DET_NET_REQUIRE_GATE
    double bearing_min_score = 0.0;   // DET_NET_BEARING_MIN_SCORE
    std::string fallback = "off";     // DET_NET_FALLBACK (only off)
    bool stacked_rigid = false;       // DET_NET_STACKED_RIGID (refused)
    bool aux_onboard = false;         // DET_NET_AUX_ONBOARD (refused)
    bool gap_fill_v2 = false;
    // (2026-11-21) the net's corners refined on the image's red edges (net_refine.hpp): the node's net_refine and its
    // net_refine_* parameters (run_file.NODE_PARAMS); off in the struct (the reference the tests hold the stage to)
    NetRefineConfig refine;
};

struct NetStageResult {
    std::vector<SightingOut> sightings;     // the frame's published list, in the publish chain's order
    std::vector<double> scores;             // each sighting's net instance score
    size_t n_inst = 0, n_corners = 0, n_pose = 0, n_candidates = 0;
    double pose_ms = 0.0, judge_ms = 0.0, publish_ms = 0.0, total_ms = 0.0;
    PublishResult publish;                  // everything behind it
    NetRefineStats refine;                  // the corner refiner's counts and times this frame (all zero with it off)
    size_t n_refit = 0;
    std::vector<NetRefineCorners> corners;  // per net instance: its admitted corners, as given and as refined, with the outcomes
    std::vector<int> inst_of;               // per sighting: the net instance it came from                     // fits re-solved with the per-corner weights (refined and unrefined corners mixed)
};

class NetStage {
public:
    // dc: the bundle's detector section (its detect / judge / filter cores, publish, frame, classical, pose_cov); the V1pV2 half
    // of it (the classical stage, the partial fit) is never run here.
    NetStage(DriverConfig dc, NetStageConfig nc);
    ~NetStage();
    // "" when this configuration is ported, else why not (the node refuses to start with it)
    static std::string unsupported(const NetStageConfig& nc);
    // up: the --gate-upright frame (null = body, as flown). up_level: the LEVEL attitude's Upright whatever `up` is (the node's
    // /est/state interpolated to the capture time), read only by CornerConfig::occlusion_fit's upright fit; null = that fit is
    // skipped and the occlusion-aware corner admission alone applies.
    NetStageResult frame(const cv::Mat& img_bgr, const std::vector<NetInstance>& inst, const aigp::Upright* up = nullptr,
                         const aigp::Upright* up_level = nullptr);
    const DriverConfig& config() const { return dc_; }
    int filter_k() const;
    // frame_deadline_ms (native/common/frame_deadline.hpp): the next frame() call's cut time, capping DET_V2_OBSERVE_BUDGET_MS in
    // the publish chain (the largest candidate always emitted); off: the budget as flown
    void set_deadline(const aigp::dl::Deadline& d) { deadline_ = d; }

private:
    struct Cores;
    void build(int w, int h);
    DriverConfig dc_;
    NetStageConfig nc_;
    std::unique_ptr<Cores> c_;
    std::unique_ptr<pc::Annotator> annot_;
    std::unique_ptr<NetRefiner> refiner_;
    aigp::dl::Deadline deadline_;
};

}  // namespace gv2
