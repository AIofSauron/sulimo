// config_load_v2.hpp -- the v2 detector's configuration from a dictionary of resolved values:
// flight_client/gate_v2_native.py's config dict (mask, segment, corners, verdict, localize, the
// speed knobs, the thread count), the publish and frame dicts of stage 4, and the camera fields
// of the classical dict. Templates over the accessor (native/detector/config_load.hpp says what
// one is), so the pybind binding and the ROS detector node read the one dict the one way.
#pragma once

#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "../detector/config_load.hpp"
#include "frame_v2.hpp"
#include "gate_v2_core.hpp"
#include "publish_v2.hpp"

namespace gv2_load {

using namespace gv2;

template <class A>
MaskConfig mask_config_from(const A& a) {
    MaskConfig c;
    c.red_dom_margin = a.integer("red_dom_margin");
    c.red_dom_min_r = a.integer("red_dom_min_r");
    for (const std::vector<int>& t : a.ivecs("bright_ranges")) {
        HsvRange6 h;
        for (int i = 0; i < 3; i++) {
            h.lo[i] = t[static_cast<size_t>(i)];
            h.hi[i] = t[static_cast<size_t>(3 + i)];
        }
        c.bright_ranges.push_back(h);
    }
    c.c2seg = a.flag("c2seg");
    c.c2hyst = a.flag("c2hyst");
    c.c2bloom = a.flag("c2bloom");
    c.chroma_min = a.num("chroma_min");
    c.blown_min = a.integer("blown_min");
    gn_load::U8Mat k5 = a.u8mat("k5");
    c.k5 = cv::Mat(k5.rows, k5.cols, CV_8U, k5.data.data()).clone();
    return c;
}

template <class A>
SegmentConfig segment_config_from(const A& a) {
    SegmentConfig c;
    c.border_margin_px = a.integer("border_margin_px");
    c.min_area_px = a.num("min_area_px");
    c.hyst_dom_margin = a.integer("hyst_dom_margin");
    c.hyst_min_r = a.integer("hyst_min_r");
    c.hyst_chroma_min = a.num("hyst_chroma_min");
    c.lowfill_close_px = a.integer("lowfill_close_px");
    c.opening_min_frac = a.num("opening_min_frac");
    c.secondary_opening_min_frac = a.num("secondary_opening_min_frac");
    c.opening_centre_tol = a.num("opening_centre_tol");
    c.opening_resolvable_side_px = a.num("opening_resolvable_side_px");
    c.concentric_k = a.num("concentric_k");
    c.band_tol = a.num("band_tol");
    c.signage_aspect_no_hole = a.num("signage_aspect_no_hole");
    c.signage_min_solidity = a.num("signage_min_solidity");
    c.max_aspect_with_hole = a.num("max_aspect_with_hole");
    c.hyst_low_fill = a.num("hyst_low_fill");
    c.min_aspect = a.num("min_aspect");
    c.opening_annulus_min_fill = a.num("opening_annulus_min_fill");
    c.opening_halo_max_red = a.num("opening_halo_max_red");
    c.opening_halo_start = a.num("opening_halo_start");
    c.opening_halo_width = a.num("opening_halo_width");
    c.nested_gap_start = a.num("nested_gap_start");
    c.nested_gap_end = a.num("nested_gap_end");
    c.nested_gap_max_red = a.num("nested_gap_max_red");
    c.clipped_centre_tol_mult = a.num("clipped_centre_tol_mult");
    c.junk_keep_dilate_frac = a.num("junk_keep_dilate_frac");
    c.junk_min_excess_px = a.num("junk_min_excess_px");
    // C++-ONLY (not in gate_v2_native._SEG_FIELDS, as the panel-print and round-2 knobs are
    // not): present only when the Python was asked to price the rule (DET_V2_STACK_SPLIT),
    // absent in flight, where the C++ default ON stands.
    if (a.has("stacked_pair_split")) c.stacked_pair_split = a.flag("stacked_pair_split");
    // C++-ONLY, DET_V3_SEG_CHROMA (gate_v2_core.hpp SegmentConfig::chroma_*): present only when set
    if (a.has("chroma_shade")) c.chroma_shade = a.flag("chroma_shade");
    if (a.has("chroma_r_min")) c.chroma_r_min = a.num("chroma_r_min");
    if (a.has("chroma_hue_deg")) c.chroma_hue_deg = a.num("chroma_hue_deg");
    if (a.has("chroma_noise_k")) c.chroma_noise_k = a.num("chroma_noise_k");
    if (a.has("chroma_noise_a")) c.chroma_noise_a = a.num("chroma_noise_a");
    if (a.has("chroma_noise_b")) c.chroma_noise_b = a.num("chroma_noise_b");
    if (a.has("chroma_gain_min")) c.chroma_gain_min = a.num("chroma_gain_min");
    if (a.has("chroma_grow_min")) c.chroma_grow_min = a.num("chroma_grow_min");
    if (a.has("chroma_changed_only")) c.chroma_changed_only = a.num("chroma_changed_only") != 0.0;
    if (a.has("chroma_max_candidates")) c.chroma_max_candidates = static_cast<int>(a.num("chroma_max_candidates"));
    // C++-ONLY, DET_V3_UNION_ARMS: union_n whole segment dicts union_0 .. union_<n-1>
    if (a.has("union_n")) {
        const int n = a.integer("union_n");
        for (int i = 0; i < n; i++) {
            const std::string k = "union_" + std::to_string(i);
            c.union_arms.push_back(segment_config_from(a.sub(k.c_str())));
        }
    }
    if (a.has("union_max_candidates")) c.union_max_candidates = a.integer("union_max_candidates");
    if (a.has("union_gate_w_px")) c.union_gate_w_px = a.num("union_gate_w_px");
    if (a.has("cref_chroma_cands")) c.cref_chroma_cands = a.num("cref_chroma_cands") != 0.0;
    if (a.has("cref_fallback")) c.cref_fallback = a.num("cref_fallback") != 0.0;
    if (a.has("cref_tilt_deg")) c.cref_tilt_deg = a.num("cref_tilt_deg");
    if (a.has("union_gate_nocand_every")) c.union_gate_nocand_every = a.integer("union_gate_nocand_every");
    return c;
}

template <class A>
CornerConfig corner_config_from(const A& a) {
    CornerConfig c;
    c.inner_m = a.num("inner_m");
    c.outer_m = a.num("outer_m");
    c.border_margin_px = a.num("border_margin_px");
    c.min_quad_area_px = a.num("min_quad_area_px");
    c.line_min_run_px = a.num("line_min_run_px");
    c.line_eps_px = a.num("line_eps_px");
    c.refine = a.flag("refine");
    std::vector<double> af = a.vec("refine_arm_frac");
    c.refine_arm_frac[0] = af[0];
    c.refine_arm_frac[1] = af[1];
    c.refine_max_shift_frac = a.num("refine_max_shift_frac");
    c.trusted_reproj_px = a.num("trusted_reproj_px");
    c.demote_reproj_px = a.num("demote_reproj_px");
    c.max_normal_tilt_z = a.num("max_normal_tilt_z");
    c.derive_missing_square = a.flag("derive_missing_square");
    if (a.has("gravity_pose")) c.gravity_pose = a.flag("gravity_pose");
    if (a.has("gravity_reproj_px")) c.gravity_reproj_px = a.num("gravity_reproj_px");
    if (a.has("gravity_drop_one")) c.gravity_drop_one = a.flag("gravity_drop_one");
    if (a.has("gravity_drop_factor")) c.gravity_drop_factor = a.num("gravity_drop_factor");
    // C++-only, sent only when DET_V3_OCCLUSION_FIT is on (gate_v2_native._gravity_corners)
    if (a.has("occlusion_fit")) c.occlusion_fit = a.flag("occlusion_fit");
    // C++-ONLY (gate_v2_core.hpp CornerConfig ref_* / refine_linear): present only when a
    // V3 tunable or DET_V3_REFINE_LINEAR is set (flight_client/v3_tune.py); absent = the defaults.
    if (a.has("ref_half_w_px")) c.ref_half_w_px = a.num("ref_half_w_px");
    if (a.has("ref_half_w_frac")) c.ref_half_w_frac = a.num("ref_half_w_frac");
    if (a.has("ref_half_w_max")) c.ref_half_w_max = a.num("ref_half_w_max");
    if (a.has("ref_step_px")) c.ref_step_px = a.num("ref_step_px");
    if (a.has("ref_samples")) c.ref_samples = a.integer("ref_samples");
    if (a.has("ref_min_contrast")) c.ref_min_contrast = a.num("ref_min_contrast");
    if (a.has("ref_min_pts")) c.ref_min_pts = a.integer("ref_min_pts");
    if (a.has("ref_resid_px")) c.ref_resid_px = a.num("ref_resid_px");
    if (a.has("ref_min_arm_px")) c.ref_min_arm_px = a.num("ref_min_arm_px");
    if (a.has("ref_arm_fallback_lo")) c.ref_arm_fallback_lo = a.num("ref_arm_fallback_lo");
    if (a.has("refine_linear")) c.refine_linear = a.flag("refine_linear");
    if (a.has("refine_chroma_half_w_max")) c.refine_chroma_half_w_max = a.num("refine_chroma_half_w_max");
    if (a.has("refine_chroma_arm_frac")) c.refine_chroma_arm_frac = a.num("refine_chroma_arm_frac");
    return c;
}

template <class A>
VerdictConfig verdict_config_from(const A& a) {
    VerdictConfig c;
    c.min_range_m = a.num("min_range_m");
    c.max_range_m = a.num("max_range_m");
    c.require_facing = a.flag("require_facing");
    c.pose_credible_reproj_px = a.num("pose_credible_reproj_px");
    c.hole_frac_lo = a.num("hole_frac_lo");
    c.hole_frac_hi = a.num("hole_frac_hi");
    c.hole_frac_good_lo = a.num("hole_frac_good_lo");
    c.hole_frac_good_hi = a.num("hole_frac_good_hi");
    c.ring_fill_lo = a.num("ring_fill_lo");
    c.ring_fill_hi = a.num("ring_fill_hi");
    c.ring_fill_absurd = a.num("ring_fill_absurd");
    c.range_rel_gate = a.num("range_rel_gate");
    c.range_rel_absurd = a.num("range_rel_absurd");
    c.range_rel_reject = a.num("range_rel_reject");
    c.reproj_trusted_px = a.num("reproj_trusted_px");
    c.reproj_reject_px = a.num("reproj_reject_px");
    c.n_pts_trusted = a.integer("n_pts_trusted");
    c.aspect_no_hole = a.num("aspect_no_hole");
    c.aspect_evidence = a.num("aspect_evidence");
    c.aspect_with_hole_max = a.num("aspect_with_hole_max");
    c.red_hole_max = a.num("red_hole_max");
    c.red_hole_junk = a.num("red_hole_junk");
    c.red_hole_good = a.num("red_hole_good");
    c.red_ring_min = a.num("red_ring_min");
    c.red_ring_good = a.num("red_ring_good");
    c.red_margin_gate = a.num("red_margin_gate");
    c.red_sample_min_px = a.integer("red_sample_min_px");
    c.airframe_min_area_px = a.num("airframe_min_area_px");
    c.airframe_border_px = a.integer("airframe_border_px");
    c.big_no_hole_uncertain_area_px = a.num("big_no_hole_uncertain_area_px");
    c.min_est_side_px = a.num("min_est_side_px");
    c.clipped_gate_min_area_px = a.num("clipped_gate_min_area_px");
    c.clipped_gate_min_corners = a.integer("clipped_gate_min_corners");
    c.score_gate = a.num("score_gate");
    c.score_reject = a.num("score_reject");
    // C++-only, sent only when DET_V3_EXT_BG_RAY_FRAC > 0 (gate_v2_native.config)
    if (a.has("ext_bg_ray_frac")) c.ext_bg_ray_frac = a.num("ext_bg_ray_frac");
    // C++-only, sent only when DET_V3_EXT_BG_BEHIND is on (gate_v2_native.config)
    if (a.has("ext_bg_behind")) c.ext_bg_behind = a.flag("ext_bg_behind");
    if (a.has("ext_bg_behind_through")) c.ext_bg_behind_through = a.flag("ext_bg_behind_through");
    // optional (absent = the struct's defaults, as flown): the ring law's bound and the red-dominance margin it and the exterior
    // band test count a pixel red by
    if (a.has("ring_red_frac_test")) c.ring_red_frac_test = a.flag("ring_red_frac_test");
    if (a.has("ring_red_frac_min")) c.ring_red_frac_min = a.num("ring_red_frac_min");
    if (a.has("ext_bg_test")) c.ext_bg_test = a.flag("ext_bg_test");
    if (a.has("ext_bg_red_dom")) c.ext_bg_red_dom = a.num("ext_bg_red_dom");
    if (a.has("ext_bg_free_frac")) c.ext_bg_free_frac = a.num("ext_bg_free_frac");
    if (a.has("ring_red_dom")) c.ring_red_dom = a.num("ring_red_dom");
    if (a.has("ring_red_rel")) c.ring_red_rel = a.num("ring_red_rel");
    if (a.has("ring_red_rel_floor")) c.ring_red_rel_floor = a.num("ring_red_rel_floor");
    return c;
}

template <class A>
LocalizeConfig localize_config_from(const A& a) {
    LocalizeConfig c;
    c.range_min_m = a.num("range_min_m");
    c.range_max_m = a.num("range_max_m");
    c.max_reproj_px = a.num("max_reproj_px");
    c.multi_fit_pts = a.integer("multi_fit_pts");
    c.multi_fit_px = a.num("multi_fit_px");
    c.reproj_side_frac = a.num("reproj_side_frac");
    c.max_normal_tilt = a.num("max_normal_tilt");
    c.min_confirmed = a.integer("min_confirmed");
    c.strong_fit_pts = a.integer("strong_fit_pts");
    c.strong_fit_px = a.num("strong_fit_px");
    c.size_agree_frac = a.num("size_agree_frac");
    c.outer_m = a.num("outer_m");
    c.inner_m = a.num("inner_m");
    c.min_hits = a.integer("min_hits");
    c.window = a.integer("window");
    c.dedup = a.flag("dedup");
    c.match_frac = a.num("match_frac");
    c.range_ratio = a.num("range_ratio");
    c.require_verdict_gate = a.flag("require_verdict_gate");
    c.hole_red_max = a.num("hole_red_max");
    c.ring_red_min = a.num("ring_red_min");
    c.red_margin_min = a.num("red_margin_min");
    c.hole_clear_min = a.num("hole_clear_min");
    c.red_px_dom = a.num("red_px_dom");
    c.hole_shrink = a.num("hole_shrink");
    if (a.has("colour_guard_fix")) c.colour_guard_fix = a.flag("colour_guard_fix");   // C++-only
    return c;
}

template <class A>
SpeedConfig speed_config_from(const A& a) {
    SpeedConfig s;
    s.prune_min_est_side_px = 0.0;
    s.prune_max_range_m = 0.0;
    s.max_candidates = 0;
    s.detect_budget_ms = 0.0;
    s.rank_early_accept = false;
    s.demote_max_rounds = 0;
    s.demote_cheap_trials = false;
    s.refine_samples = 0;
    s.far_bearing_only = false;
    s.far_bearing_max = 0;
    if (!a.has("speed")) return s;
    const A d = a.sub("speed");
    if (d.has("prune_min_est_side_px")) s.prune_min_est_side_px = d.num("prune_min_est_side_px");
    if (d.has("prune_max_range_m")) s.prune_max_range_m = d.num("prune_max_range_m");
    if (d.has("max_candidates")) s.max_candidates = d.integer("max_candidates");
    if (d.has("detect_budget_ms")) s.detect_budget_ms = d.num("detect_budget_ms");
    if (d.has("rank_early_accept")) s.rank_early_accept = d.flag("rank_early_accept");
    if (d.has("demote_max_rounds")) s.demote_max_rounds = d.integer("demote_max_rounds");
    if (d.has("demote_cheap_trials")) s.demote_cheap_trials = d.flag("demote_cheap_trials");
    if (d.has("refine_samples")) s.refine_samples = d.integer("refine_samples");
    if (d.has("far_bearing_only")) s.far_bearing_only = d.flag("far_bearing_only");
    if (d.has("far_bearing_max")) s.far_bearing_max = d.integer("far_bearing_max");
    // the V3 x-ray arm (XrConfig): an absent key keeps the struct default, which is OFF
    if (d.has("xr_enable")) s.xr.enable = d.flag("xr_enable");
    if (d.has("xr_max_per_frame")) s.xr.max_per_frame = d.integer("xr_max_per_frame");
    if (d.has("xr_gates")) s.xr.gates = d.flag("xr_gates");
    if (d.has("xr_explained_min")) s.xr.explained_min = d.num("xr_explained_min");
    if (d.has("xr_min_confirmed")) s.xr.min_confirmed = d.integer("xr_min_confirmed");
    if (d.has("xr_fill_min")) s.xr.fill_min = d.num("xr_fill_min");
    if (d.has("xr_centre_tol_frac")) s.xr.centre_tol_frac = d.num("xr_centre_tol_frac");
    return s;
}

template <class A>
SpeedConfig with_threads(SpeedConfig s, const A& a) {
    s.threads = -1;
    if (a.has("threads")) s.threads = a.integer("threads");
    return s;
}

template <class A>
gn::Config cam_from(const A& a) {
    gn::Config c;
    c.FX = a.num("FX");
    c.FY = a.num("FY");
    c.CX = a.num("CX");
    c.CY = a.num("CY");
    c.IMG_W = a.integer("IMG_W");
    c.IMG_H = a.integer("IMG_H");
    c.FRAME_SCALE = a.num("FRAME_SCALE");
    c.dist_active = a.flag("dist_active");
    {
        std::vector<double> dist = a.vec("dist");
        if (c.dist_active) c.dist = cv::Mat(1, static_cast<int>(dist.size()), CV_64F, dist.data()).clone();
        std::vector<double> K = a.vec("K");
        c.K = cv::Mat(3, 3, CV_64F, K.data()).clone();
    }
    c.tilt_ct = a.num("tilt_ct");
    c.tilt_st = a.num("tilt_st");
    c.cam_offset_active = a.flag("cam_offset_active");
    {
        std::vector<double> o = a.vec("cam_off");
        for (int i = 0; i < 3; i++) c.cam_off[i] = o[static_cast<size_t>(i)];
    }
    c.outer_size = a.num("outer_size");
    return c;
}

template <class A>
PublishConfig publish_config_from(const A& a) {
    PublishConfig c;
    c.FX = a.num("FX");
    c.outer_size_m = a.num("outer_size_m");
    c.apparent_px_floor = a.num("apparent_px_floor");
    c.apparent_px_sigma = a.num("apparent_px_sigma");
    c.max_normal_tilt_z = a.num("max_normal_tilt_z");
    c.reliable_range_m = a.num("reliable_range_m");
    c.far_bearing = a.flag("far_bearing");
    c.far_bearing_window_m = a.num("far_bearing_window_m");
    c.localize_filter = a.flag("localize_filter");
    c.verified_only = a.flag("verified_only");
    c.max_bearing = a.lng("max_bearing");
    c.max_sightings = a.lng("max_sightings");
    c.merge_iou = a.num("merge_iou");
    if (a.has("chroma_same_blob_iou")) c.chroma_same_blob_iou = a.num("chroma_same_blob_iou");
    if (a.has("cref_tilt_sin")) c.cref_tilt_sin = a.num("cref_tilt_sin");
    if (a.has("chroma_bypass_tilted")) c.chroma_bypass_tilted = a.num("chroma_bypass_tilted") != 0.0;
    if (a.has("subset_centre")) c.subset_centre = a.flag("subset_centre");
    if (a.has("inner_half_m")) c.inner_half_m = a.num("inner_half_m");
    if (a.has("subset_centre_max_shear")) c.subset_centre_max_shear = a.num("subset_centre_max_shear");
    if (a.has("subset_centre_max_stretch")) c.subset_centre_max_stretch = a.num("subset_centre_max_stretch");
    if (a.has("ring_span")) c.ring_span = a.flag("ring_span");
    if (a.has("bearing_no_normal")) c.bearing_no_normal = a.flag("bearing_no_normal");
    if (c.subset_centre && !(c.inner_half_m > 0.0))      // refused at construction (PREFLIGHT), never a 0 m square
        throw std::invalid_argument("publish config: subset_centre on without inner_half_m (GATE_INNER_HALF_M)");
    return c;
}

template <class A>
FrameConfig frame_config_from(const A& a) {
    FrameConfig c;
    c.vis_budget_ms = a.num("vis_budget_ms");
    c.publish_partial = a.flag("publish_partial");
    c.near_clip_min_area_px = a.num("near_clip_min_area_px");
    c.max_range_m = a.num("max_range_m");
    c.pl_min_area = a.num("pl_min_area");
    c.pl_line_min = a.num("pl_line_min");
    c.pl_line_inlier = a.num("pl_line_inlier");
    c.pl_region_min_frac = a.num("pl_region_min_frac");
    c.stacked_tall_min_hw = a.num("stacked_tall_min_hw");
    c.far_publish_max_range_m = a.num("far_publish_max_range_m");
    c.merge_iou = a.num("merge_iou");
    if (a.has("chroma_same_blob_iou")) c.chroma_same_blob_iou = a.num("chroma_same_blob_iou");
    if (a.has("partial_dim")) c.partial_dim = a.flag("partial_dim");
    if (a.has("partial_dim_r_min")) c.partial_dim_r_min = a.num("partial_dim_r_min");
    if (a.has("partial_dim_dom_min")) c.partial_dim_dom_min = a.num("partial_dim_dom_min");
    if (a.has("partial_dim_frac")) c.partial_dim_frac = a.num("partial_dim_frac");
    if (a.has("partial_dim_grow")) c.partial_dim_grow = a.num("partial_dim_grow");
    if (a.has("partial_dim_cos_max_off")) c.partial_dim_cos_max_off = a.num("partial_dim_cos_max_off");
    if (a.has("partial_upright")) c.partial_upright = a.flag("partial_upright");
    if (a.has("partial_level_max_tilt_deg")) c.partial_level_max_tilt_deg = a.num("partial_level_max_tilt_deg");
    if (a.has("partial_edge_ends")) c.partial_edge_ends = a.flag("partial_edge_ends");
    if (a.has("partial_edge_ends_max")) c.partial_edge_ends_max = a.num("partial_edge_ends_max");
    if (a.has("partial_range_conditioning")) c.partial_range_conditioning = a.flag("partial_range_conditioning");
    if (a.has("partial_range_line_end_px")) c.partial_range_line_end_px = a.num("partial_range_line_end_px");
    if (a.has("partial_range_sigma_max")) c.partial_range_sigma_max = a.num("partial_range_sigma_max");
    if (a.has("loose_fit_yields")) c.loose_fit_yields = a.flag("loose_fit_yields");
    if (a.has("loose_fit_px")) c.loose_fit_px = a.num("loose_fit_px");
    if (a.has("expo_norm")) c.expo_norm = a.flag("expo_norm");
    if (a.has("expo_norm_local")) c.expo_norm_local = a.flag("expo_norm_local");
    if (a.has("expo_norm_ref")) c.expo_norm_ref = a.num("expo_norm_ref");
    if (a.has("expo_norm_sigma_px")) c.expo_norm_sigma_px = a.num("expo_norm_sigma_px");
    if (a.has("expo_norm_above")) c.expo_norm_above = a.num("expo_norm_above");
    if (a.has("warm_fallback")) c.warm_fallback = a.flag("warm_fallback");
    if (a.has("warm_above")) c.warm_above = a.num("warm_above");
    if (a.has("warm_r_min")) c.warm_r_min = static_cast<int>(a.num("warm_r_min"));
    if (a.has("warm_g_min")) c.warm_g_min = static_cast<int>(a.num("warm_g_min"));
    if (a.has("warm_gb_min")) c.warm_gb_min = static_cast<int>(a.num("warm_gb_min"));
    if (a.has("expo_norm_stride")) c.expo_norm_stride = static_cast<int>(a.num("expo_norm_stride"));
    if (a.has("expo_norm_below")) c.expo_norm_below = a.num("expo_norm_below");
    if (a.has("nf_corner_outer_withhold")) c.nf_corner_outer_withhold = a.flag("nf_corner_outer_withhold");
    if (a.has("far_red_hole_max")) c.far_red_hole_max = a.num("far_red_hole_max");
    if (a.has("unrefined_withhold")) c.unrefined_withhold = a.flag("unrefined_withhold");
    return c;
}

}  // namespace gv2_load
