// config_load.hpp -- the classical detector's configuration from a dictionary of resolved values:
// gate_native.config(gd)'s dict -> gn::Config. A template over the accessor, so the pybind
// binding (config_bind.hpp, a py::dict) and the ROS detector node (the YAML bundle) read the one
// dict the one way.
// The accessor `A` a loader reads through (one per source: PyAcc for a py::dict, pyacc.hpp; the
// YAML bundle's in ros2_ws). Every field is read BY NAME, and a missing one throws: a threshold
// renamed in the Python fails loudly instead of silently keeping the C++ default.
//
//   double num(key)   int integer(key)   long lng(key)   bool flag(key)
//   std::vector<double> vec(key)                 a 1-d or flattened n-d array
//   std::vector<std::vector<int>> ivecs(key)     a list of int lists
//   U8Mat u8mat(key)                             a 2-d uint8 array
//   bool has(key)                                present and not None
//   A sub(key)                                   a nested dict
#pragma once

#include <cstdint>
#include <stdexcept>
#include <vector>

#include <opencv2/core.hpp>

#include "gate_core.hpp"

namespace gn_load {

using namespace gn;

struct U8Mat {
    int rows = 0, cols = 0;
    std::vector<uint8_t> data;
};

template <class A>
Config config_from(const A& a) {
    Config c;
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
        std::vector<double> d8 = a.vec("dist8");
        for (int i = 0; i < 8; i++) c.dist8[i] = d8[i];
        std::vector<double> K = a.vec("K");
        c.K = cv::Mat(3, 3, CV_64F, K.data()).clone();
    }
    c.tilt_ct = a.num("tilt_ct");
    c.tilt_st = a.num("tilt_st");
    c.cam_offset_active = a.flag("cam_offset_active");
    {
        std::vector<double> o = a.vec("cam_off");
        for (int i = 0; i < 3; i++) c.cam_off[i] = o[i];
    }
    c.outer_size = a.num("outer_size");
    c.half = a.num("half");
    c.inner_size = a.num("inner_size");
    c.inner_half = a.num("inner_half");
    c.red_dom_margin = a.integer("red_dom_margin");
    c.red_dom_min_r = a.integer("red_dom_min_r");
    for (const std::vector<int>& t : a.ivecs("bright_ranges")) {
        HsvRange h;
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
    {
        U8Mat k5 = a.u8mat("k5");
        c.k5 = cv::Mat(k5.rows, k5.cols, CV_8U, k5.data.data()).clone();
    }
    c.min_contour_area = a.num("min_contour_area");
    c.ring_test_min_area = a.num("ring_test_min_area");
    c.hole_min_frac = a.num("hole_min_frac");
    c.solid_aspect_limit = a.num("solid_aspect_limit");
    c.close_min_area = a.num("close_min_area");
    c.nf_min_area = a.num("nf_min_area");
    c.border_margin = a.integer("border_margin");
    c.min_quad_area = a.num("min_quad_area");
    c.opening = a.flag("opening");
    c.opening_min_frac = a.num("opening_min_frac");
    c.opening_min_area = a.num("opening_min_area");
    c.mergeguard = a.flag("mergeguard");
    c.merge_max_aspect = a.num("merge_max_aspect");
    c.verified_only = a.flag("verified_only");
    c.publish_inner = a.flag("publish_inner");
    c.publish_bearing = a.flag("publish_bearing");
    c.publish_partial = a.flag("publish_partial");
    c.inner_max_range = a.num("inner_max_range");
    c.inner_min_hole_frac = a.num("inner_min_hole_frac");
    c.bearing_min_area = a.num("bearing_min_area");
    c.pnp_polish = a.flag("pnp_polish");
    c.edge_refine = a.flag("edge_refine");
    c.prior = a.flag("prior");
    c.prior_min_range = a.num("prior_min_range");
    c.max_gate_normal_tilt_z = a.num("max_gate_normal_tilt_z");
    c.det8_cov_safety = a.num("det8_cov_safety");
    c.apparent_px_floor = a.num("apparent_px_floor");
    c.er_half_w = a.num("er_half_w");
    c.er_step = a.num("er_step");
    c.er_min_contrast = a.num("er_min_contrast");
    c.er_resid = a.num("er_resid");
    c.er_max_shift = a.num("er_max_shift");
    c.er_max_shift_frac = a.num("er_max_shift_frac");
    c.er_min_pts = a.integer("er_min_pts");
    c.er_n_in = a.integer("er_n_in");
    c.er_ts = a.vec("er_ts");
    c.er_offs = a.vec("er_offs");
    c.nf_member_w = a.num("nf_member_w");
    c.nf_area_range_k = a.num("nf_area_range_k");
    c.nf_min_range = a.num("nf_min_range");
    c.nf_max_range = a.num("nf_max_range");
    c.nf_min_edge = a.num("nf_min_edge");
    c.nf_corner_ang_lo = a.num("nf_corner_ang_lo");
    c.nf_corner_ang_hi = a.num("nf_corner_ang_hi");
    c.nf_cos_corner_lo = a.num("nf_cos_corner_lo");
    c.nf_parallel_cos = a.num("nf_parallel_cos");
    c.nf_beam_min_px = a.integer("nf_beam_min_px");
    c.line_border_margin = a.integer("line_border_margin");
    c.lin_7 = a.vec("lin_7");
    c.lin_15 = a.vec("lin_15");
    c.model_pts = a.vec("model_pts");
    c.blur_schedule = a.vec("blur_schedule");
    c.max_step_m = a.num("max_step_m");
    c.huber_delta = a.num("huber_delta");
    c.out_penalty = a.num("out_penalty");
    c.accept_median_dt = a.num("accept_median_dt");
    c.accept_min_inlier = a.num("accept_min_inlier");
    c.accept_min_inframe = a.integer("accept_min_inframe");
    c.partial_cos30 = a.num("partial_cos30");
    c.partial_cx = a.integer("partial_cx");
    c.partial_cy = a.integer("partial_cy");
    if (static_cast<int>(c.er_offs.size()) < c.er_n_in || c.er_ts.empty())
        throw std::invalid_argument("bad edge-refine sampling");
    return c;
}

// GateDetector._inst()'s nine numbers
inline Inst inst_from(const std::vector<double>& t) {
    if (t.size() != 9) throw std::invalid_argument("inst: nine numbers");
    Inst i;
    i.min_gate_area = t[0];
    i.min_gate_dim = t[1];
    i.max_gate_aspect = t[2];
    i.max_range_m = t[3];
    i.max_reproj_err_px = t[4];
    i.reliable_range_m = t[5];
    i.range_trusted_min_px = t[6];
    i.near_clip_min_area_px = t[7];
    i.max_area_frac = t[8];
    return i;
}

}  // namespace gn_load
