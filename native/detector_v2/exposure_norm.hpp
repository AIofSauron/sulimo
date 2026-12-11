// exposure_norm.hpp -- DET_V3_EXPOSURE_NORM: the frame scaled down where it is brighter than a reference, before
// every stage of the V1pV2 frame, so that a frame (or a part of one) brighter than the flights the thresholds were
// set on is read as if it were exposed like them (docs/V3_EXPOSURE.md).
//
// Every colour threshold of the classical cascade and of v2 is ABSOLUTE in 8-bit units: the red mask's
// R - max(G, B) >= 30 and R >= 45 (gate_detector._RED_DOM_MARGIN / _RED_DOM_MIN_R), the segmenter's hysteresis
// margins, the corner refiners' minimum contrast, the verdict's colour statistics. Where the light is brighter
// than 0185's (a brighter venue at the pinned 2 ms, a spotlight's pool, a longer exposure) every reddish
// surface's R - max(G, B) grows with it, the carpet and the walls cross the margin, the mask leaks into them and
// the corner fits go with it. Dividing the picture by s, the brightness over a reference, scales every one of
// those thresholds by s at once.
//
// Two modes (DET_V3_EXPOSURE_NORM_MODE):
//   global  b = mean over a stride grid (rows and columns 0, stride, 2 stride, ...) of max(B, G, R);
//           s = max(1, b / ref) for the whole frame; out = floor(in / s + 0.5) through a 256-entry table
//   local   L = max(B, G, R) as float, resized to (W + 4) / 8 x (H + 4) / 8 (INTER_AREA), Gaussian-blurred with
//           sigma = sigma_px / 8 (so sigma_px at the frame's own scale); the gain min(1, ref / L) at that scale,
//           resized to the frame (INTER_LINEAR); out = floor(in * gain(x, y) + 0.5) in float, per channel
// A frame acts only when its statistic (global b, local the smoothed map's maximum) is above `above` too: the
// trigger sits over the brightest frame of the flights the thresholds were set on (0185: b <= 91, map max <= 175),
// so those frames come back untouched and only a brighter frame is scaled, down to ref.
// Never brightens: a frame (or a region) at or under ref is left as it is. When nothing in the frame is brighter
// than ref, `out` IS the input (shared, no copy), so every per-frame memo keyed on the frame is untouched.
// Deterministic for a given OpenCV build; the Python reference (gate_detector.exposure_normalise) is held to it
// by flight_client/test_exposure_norm.py where both use the same OpenCV.
#pragma once

#include <opencv2/core.hpp>

namespace gv2 {

struct ExposureNormConfig {
    bool on = false;          // DET_V3_EXPOSURE_NORM
    bool local = true;        // DET_V3_EXPOSURE_NORM_MODE: local (true) or global
    double ref = 80.0;        // DET_V3_EXPOSURE_NORM_REF: brightness (max(B, G, R), 8-bit) above which a pixel is scaled
    double above = 0.0;       // DET_V3_EXPOSURE_NORM_ABOVE: act only on a frame whose brightness statistic (global: b;
                              // local: the smoothed map's maximum) exceeds this as well as ref
    double sigma_px = 60.0;   // DET_V3_EXPOSURE_NORM_SIGMA_PX: the local mode's smoothing, px at the frame's scale
    int stride = 4;           // the global mode's brightness grid step, px
    double below = 0.0;       // DET_V3_EXPOSURE_NORM_BELOW: and only on a frame whose mean brightness (frame_brightness,
                              // either mode) is under this (0 = no ceiling): a frame bright all over -- the rings
                              // clipped, the carpet lit -- is left as it is (docs/V3_EXPOSURE.md section 6)
};

// DET_V3_WARM_FALLBACK: under a light bright enough to clip the red ring to yellow or orange (R at the top of the
// scale, G well above B) the red mask finds nothing of it. warm_recolour gives the frame with every such pixel's G set
// to its B, so R - max(G, B) = R - B and the clipped ring reads red again; the white print (R = G = B) and white walls
// stay white. Only on a frame whose smoothed brightness map (exposure_normalise's local map) peaks above `above`.
// gate_detector.GateDetector._warm_fallback runs V1pV2 (on a detector of its own: its own tracks) on that frame and
// takes its range-trusted rows, less the outer-edge fits, when the frame's own list has none (docs/V3_EXPOSURE.md section 7).
struct WarmConfig {
    bool on = false;          // DET_V3_WARM_FALLBACK
    double above = 185.0;     // DET_V3_WARM_ABOVE: the smoothed map's peak a frame needs
    double sigma_px = 60.0;   // the map's smoothing (DET_V3_EXPOSURE_NORM_SIGMA_PX)
    int r_min = 250;          // DET_V3_WARM_R_MIN
    int g_min = 150;          // DET_V3_WARM_G_MIN
    int gb_min = 80;          // DET_V3_WARM_GB_MIN: G - B
};

// the peak of the smoothed brightness map (exposure_normalise's local statistic)
double smoothed_peak(const cv::Mat& img_bgr, double sigma_px);

// true and `out` the recoloured frame when the frame triggers and has a warm-clipped pixel; else false, `out` = input.
// `peak` (>= 0): smoothed_peak(img_bgr, c.sigma_px) already computed for THIS picture (exposure_normalise's `peak_out`),
// used instead of computing it again; < 0: computed here. The same number either way.
bool warm_recolour(const cv::Mat& img_bgr, const WarmConfig& c, cv::Mat& out, double peak = -1.0);

// the global mode's b (mean of max(B, G, R) over the stride grid); 0 for an empty frame
double frame_brightness(const cv::Mat& img_bgr, int stride);

// The smallest gain any pixel got (1 when the arm is off or nothing is brighter than ref) and the picture: `out`
// is `img_bgr` itself when that gain is 1, else a new CV_8UC3 image.
// `peak_out`: set to the local map's maximum (smoothed_peak(img_bgr, c.sigma_px)) when the local mode computed the map, else
// left as it is.
double exposure_normalise(const cv::Mat& img_bgr, const ExposureNormConfig& c, cv::Mat& out, double* peak_out = nullptr);

}  // namespace gv2
