// aux_post.hpp -- see aux_post.cpp: the out-of-frame head's canvas and planar PnP (flight_client/aux_heads.py).
#pragma once

#include <opencv2/core.hpp>

namespace gnet {

struct AmodalCamera {
    double K[9];        // the training camera at 1920 x 1080, row-major
    double dist[5];     // k1 k2 p1 p2 k3
    double r_lim;       // ideal normalised radius up to which the polynomial is used (GateCamera.r_lim)
    double scale;       // picture width / 1920
};

struct AmodalPose {
    double R[9], t[3], cov_t[9];
    double cov_n_deg = 0, rms_norm = 0;
    int n = 0;
};

// uv: 8 x 2 picture px (row-major), use: 8, sigma_px: 8 or nullptr. false: fewer than 4 corners, no solution, t behind.
bool amodal_solve_pose(const AmodalCamera& cam, const double* uv, const bool* use, const double* sigma_px, AmodalPose& out);

// tap BGR -> out (3 x canvas_h x canvas_w floats, RGB / 255), the picture at row y0, pad elsewhere
void amodal_prep(const cv::Mat& tap, int pic_w, int pic_h, int canvas_w, int canvas_h, int y0, int pad, float* out);

}  // namespace gnet
