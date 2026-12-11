// camera_stage -- the drone camera between a simulator's render and the detector (2026-10-14).
//
// The renderer (Gazebo) draws an IDEAL GLOBAL-SHUTTER PINHOLE wider than the real picture, with a
// depth image from the same pose (planar depth along the optical axis). This stage makes the
// picture the drone's camera would have produced at that instant:
//
//   1. the lens: Gollum's OpenCV model (k1 k2 p1 p2 k3) at 1920 x 1080. With no motion the source
//      map is exactly the relay's static distort map (tools/ros2/sim_camera.py distort_map, Newton's
//      inverse of cv2.projectPoints' model);
//   2. the rolling shutter: row v is exposed at  t_v = t_mid + ((v + 0.5) / H - 0.5) * readout
//      (flight_client/rolling_shutter.py row_dt; top row first, t_mid the middle row's time, which is
//      the frame's capture stamp). A static point P of the render's camera (coordinates at tau = 0)
//      is at R(omega tau)^T (P - v tau) at tau (the convention of tools/learned/augment/blur.py and
//      rolling_shutter.py): every RENDERED pixel, lifted to 3-D by its depth, is moved to the row
//      whose own time sees it there (a fixed point on the row: the image's vertical speed times the
//      row time is a contraction), so translation's parallax is exact and not only rotation;
//   3. the inverse map by Z-BUFFERED MESH WARPING: the render's pixel grid as triangles, each
//      rasterized into the output with the source coordinates interpolated across it, the nearest
//      surface winning (the same z-buffer rule as blur.py RS_ZBUFFER, on a dense depth instead of a
//      table of gate planes). A triangle across a depth step (depths differing by more than
//      `depth_ratio`) is an EDGE: drawn behind every surface when no output side is longer than
//      `stretch_px` (an antialiased edge, kept exactly as the static map would sample it), else
//      dropped. A pixel nothing covers is a DISOCCLUSION -- background the render never saw, hidden
//      behind a nearer surface at the render instant -- and takes the source of the nearest covered
//      pixel on the FARTHER side, along its own row first (the same row time): a stretched
//      background, never a second copy of the occluder;
//   4. the exposure: `exposure_s` around each row's time, sampled at N instants no more than
//      `step_px` of image travel apart, averaged in LINEAR light (the sensor's tone curve);
//   5. the sensor (`SensorModel`): [opt-in, default off: the signal's gain against the fit (an exposure or analogue
//      gain change) and a radial vignette, camera_stage.py exposure_gain] then tools/ros2/sensor_sim.py Sensor.apply_linear's model, ported --
//      the PSF, Poisson-Gaussian noise a lin + b, the tone curve T, the clip, the chroma blur, the
//      chroma noise and the per-channel noise when given -- then the ISP's 4:2:0 (NV12) chroma and
//      the board's tap: the 1920 x 1080 picture halved by cv::resize INTER_LINEAR.
//
// The H.264 recording is NOT in this stage: on the board the detector's tap branches off before the
// encoder (native/camera/gst_camera.cpp with_tap), so a detector never sees the codec. A sim run
// packaged as a recorded run gets it from tools/ros2/sim_run.py encode, as every recorded run does.
//
// Units: pixels are OpenCV's (integer coordinates at pixel centres); the motion is the camera's, in
// the OpenCV camera frame of the render instant (x right, y down, z along the optical axis); omega in
// rad/s, v in m/s (the camera CENTRE's velocity: the body's plus omega x the lever arm).
//
// Python: _sim_camera_native (camera_stage_native.cpp); its wrapper and tests are
// tools/ros2/camera_stage.py and tools/ros2/test_camera_stage.py. The ROS relay:
// ros2_ws/src/aigp_nodes/src/image_source_node.cpp (`stage:=true`).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace simcam {

// The real camera: OpenCV's pinhole with radial-tangential distortion, at the sensor's size.
struct Lens {
    int w = 0, h = 0;
    double fx = 0, fy = 0, cx = 0, cy = 0;
    double k1 = 0, k2 = 0, p1 = 0, p2 = 0, k3 = 0;
    // normalized r^2 past which a point is outside the model's field (the polynomial can fold
    // back): sim_camera.Camera.project's rule, 1.2 x the picture corner's r^2
    double r2_max = 0;
};

// What the renderer draws: an undistorted pinhole, square pixels.
struct Pinhole {
    int w = 0, h = 0;
    double f = 0, cx = 0, cy = 0;
};

// The camera's motion over the frame (OpenCV camera frame of the render instant), to second order:
// at tau the camera has turned by the rotation vector omega tau + alpha tau^2 / 2 and its centre
// moved by v tau + accel tau^2 / 2. alpha and accel zero: constant over the frame. Without them a
// racing line's attitude changes (3000 deg/s^2 on Alex's line) leave 1.5 px at the picture's top and
// bottom rows against the exact row-by-row render (camera_stage_check.py shutter, 2026-10-14).
struct Motion {
    double omega[3] = {0, 0, 0};    // rad/s
    double v[3] = {0, 0, 0};        // m/s, the camera centre's
    double alpha[3] = {0, 0, 0};    // rad/s^2
    double accel[3] = {0, 0, 0};    // m/s^2, the camera centre's
};

struct Shutter {
    double readout_s = 9.8e-3;   // the first row's time to the last's (0: a global shutter)
    double exposure_s = 2e-3;    // each row's exposure, centred on its row time: the camera's 2 ms pin (3.5e-3 for part of
                                 // 2026-12-06, withdrawn: the flight frames' extra edge spread is not exposure-shaped, and is
                                 // matched by match flight sharpness instead, SensorModel extra_var_x / _y and FlightSharpness below;
                                 // 2e-3 from 2026-10-18, 1e-4 before; tools/ros2/camera_stage.py EXPOSURE_MS says why).
                                 // A fallback only: the stage file and camera_stage.shutter() always set it
    double t_offset_s = 0.0;     // the output's middle-row time less the render's instant
    double step_px = 0.5;        // the exposure's instants: no farther apart than this in the image
    int max_sub = 64;
    double depth_ratio = 1.03;   // a source triangle whose depths differ by more is an edge
    double stretch_px = 2.0;     // an edge triangle no output side of which is longer is drawn behind
    int hole_search_px = 160;    // how far a disocclusion looks for a covered pixel
    double far_m = 200.0;        // a depth that is not a positive finite number (the sky) reads this
    bool force_raster = false;   // warp even with no motion and no readout (the identity check)
};

struct Stats {
    int n_sub = 0;            // the exposure's instants
    double L_px = 0;          // the largest image travel over the exposure, on a grid of the render
    double max_shift_px = 0;  // the largest |source - static map| over the frame, first instant
    long holes = 0;           // output pixels no surface covered (disocclusions), over every instant
    long unrecorded = 0;      // ... of them with no covered pixel within the search: outside the render
    long stretched = 0;       // output pixels an edge triangle drew
    long invalid_src = 0;     // render pixels with no image (behind the camera, outside the lens's field)
    int max_row_iters = 0;    // the row fixed point's iterations, the most any pixel took
    double ms_warp = 0, ms_sample = 0, ms_sensor = 0;
    double ms_fwd = 0, ms_chunks = 0, ms_raster = 0, ms_fill = 0;     // the warp's passes, summed over the instants
};

// The sensor: tools/ros2/sensor_sim.py's model and fit file (venue/sensor_fit.json).
struct SensorModel {
    double gamma = 1.2411892385014884, beta = 0.0153126705853613;   // T: lin = beta + (1 - beta) y^gamma
    double psf_sigma = 0;            // px, in linear light
    double a = 0, b = 0;             // noise variance a lin + b, linear DN (before T)
    double chroma_sigma = 0;         // px: Cr/Cb Gaussian of the 8-bit YCrCb picture
    double cn_sigma = 0;             // chroma noise: grain px, levels (8-bit luma), std of Cr and Cb
    std::vector<double> cn_levels, cn_cr, cn_cb;
    double rn_sigma = 0;             // per-channel noise in linear light: grain px, levels, var B G R
    std::vector<double> rn_levels, rn_var_b, rn_var_g, rn_var_r;
    bool yuv420 = true;              // the ISP's NV12: chroma at half resolution both ways
    uint64_t seed = 0;
    // OPTIONS (2026-10-23, camera-robustness; both off by default, and off means the code path is skipped, so every
    // earlier picture is reproduced bit for bit). Applied to the linear picture BEFORE the PSF and the noise, to the signal
    // above the black level (255 beta):  lin' = 255 beta + (lin - 255 beta) * gain * (1 - vignette * rho^2)
    double gain = 1.0;               // the signal's scale against the fit's: exposure x analogue gain relative to the
                                     // reference (camera_stage.py exposure_gain); > 1 brightens and clips at T's white
    double vignette = 0.0;           // the fall-off at the picture's corner (0.3: the corner at 70 %); rho = the distance
                                     // from the picture's centre over the corner's, 1 at the corners
    // MATCH FLIGHT SHARPNESS (2026-12-06; FlightSharpness below): this frame's extra edge-spread variance, px^2 at the lens,
    // along x and along y, on top of the PSF's: the PSF is then an anisotropic Gaussian of sigma sqrt(psf_sigma^2 + extra_var)
    // per axis, in linear light. Per frame, drawn by flight_sharpness_draw from the FlightSharpness fit; 0, 0 (the default)
    // is the PSF alone, the same call as before, bit for bit.
    double extra_var_x = 0.0, extra_var_y = 0.0;
};

// MATCH FLIGHT SHARPNESS (2026-12-06; one setting for every drone since 2026-12-07). Real flight frames lose sharpness beyond
// what motion blur explains, cause unknown; this setting makes the sim's frames as sharp as real flight frames (fitted on
// flight 0135). It is separate from motion blur, which the stage models from the camera's motion during the exposure.
// The fit: tools/ros2/plant/flight_sharpness_fit.json (camera_stage.py flight_sharpness_load), the same for every drone.
// Real flight frames carry edge spread beyond the 2 ms exposure that hover and the pad do not, with no rotation and not
// growing as speed^2; its mechanism is not pinned, so this is the MEASURED distribution, not a physical model. Per frame
// u ~ U(0, 1) from (seed, frame); the extra variance is level(|v|) * var_x(u), level(|v|) * var_y(u) (one u for both axes:
// comonotone), level and the quantile functions linear between their knots and flat outside (numpy.interp).
struct FlightSharpness {
    std::vector<double> speed_mps, level;      // the drone's speed (m/s) -> the fraction of the fitted spread, 0..1
    std::vector<double> u, var_x, var_y;       // the quantile functions at full level, px^2 at the lens (1920 wide)
    bool on() const { return !u.empty(); }
};
// throws std::invalid_argument on knots out of order, lengths that differ, negative levels or variances
void check_flight_sharpness(const FlightSharpness& f);
// this frame's u (camera_stage.py flight_sharpness_u: splitmix64 of seed and frame, the top 53 bits, centred in (0, 1))
double flight_sharpness_u(uint64_t seed, uint64_t frame);
// this frame's extra variance (vx, vy) at the drone's speed; 0, 0 when the fit is off
void flight_sharpness_draw(const FlightSharpness& f, double speed_mps, uint64_t seed, uint64_t frame, double& vx, double& vy);
// the gain / vignette option is on (apply_sensor's and the GPU sensor's extra step)
inline bool sensor_scales(const SensorModel& s) { return s.gain != 1.0 || s.vignette != 0.0; }
// the gain / vignette step on a linear picture in place (CV_32FC3); the CPU reference of the GPU's k_gain_vignette
void scale_signal(cv::Mat& lin, const SensorModel& s, int threads = 0);

// The 8-bit display value -> linear DN table of T^-1 (sensor_sim._LUT).
std::vector<float> linear_lut(double gamma, double beta);
// Linear (CV_32FC3) -> 8-bit through T, rounded half to even and clipped (sensor_sim.to_uint8).
cv::Mat to_uint8(const cv::Mat& lin, double gamma, double beta, int threads = 0);
// The sensor on a linear picture -> 8-bit BGR. `frame` keys the noise (the same frame, the same noise).
cv::Mat apply_sensor(const cv::Mat& lin, const SensorModel& s, uint64_t frame, int threads = 0, double* ms = nullptr);
// the exposure's instant count for a travel of L px (Stage::instants)
inline int instant_count(double L, const Shutter& sh) {
    if (!(sh.exposure_s > 0) || !(L >= sh.step_px)) return 1;
    const double n = std::ceil(L / sh.step_px) + 1;
    return n >= sh.max_sub ? sh.max_sub : static_cast<int>(n);
}
// The ISP's 4:2:0: Cr/Cb 2 x 2 mean and bilinear back (8-bit BGR in and out, even size).
cv::Mat chroma_420(const cv::Mat& bgr);
// The board's tap: cv::resize INTER_LINEAR to `width` (height in proportion, rounded).
cv::Mat tap(const cv::Mat& bgr, int width);
// Unit white noise, N(0, 1) per pixel, float, deterministic in (seed, frame, stream) and not in the thread count.
cv::Mat gauss_noise(int h, int w, uint64_t seed, uint64_t frame, uint64_t stream, int threads = 0);

class Stage {
   public:
    // map_x / map_y: the static distort map (CV_32FC1, lens h x w): for each output pixel, the
    // render's pixel its ray lands on with no motion (sim_camera.Camera.distort_map)
    Stage(const Lens& lens, const Pinhole& pin, const cv::Mat& map_x, const cv::Mat& map_y, int threads = 0);

    const Lens& lens() const { return lens_; }
    const Pinhole& pinhole() const { return pin_; }
    int threads() const { return threads_; }

    // The source map of one exposure instant `e` (s, added to every row's time): for each output
    // pixel, the render's coordinates (cv::remap's convention). `kind` (optional, CV_8UC1): 0 a
    // surface, 1 an edge triangle drawn behind, 2 a disocclusion filled from the far side, 3 nothing
    // rendered near (the rotation alone from the static ray)
    void source_map(const cv::Mat& depth, const Motion& m, const Shutter& sh, double e, cv::Mat& mx, cv::Mat& my,
                    Stats* st = nullptr, cv::Mat* kind = nullptr) const;
    // Where render pixels are seen in the output at their own row time: (u, v, z) per point, NaN
    // where unseen. The forward half of source_map, for the tests and the labels.
    void forward_points(const std::vector<double>& src_uv, const std::vector<double>& depth, const Motion& m, const Shutter& sh,
                        double e, std::vector<double>& out_uvz, int* max_iters = nullptr) const;
    // The image's travel over the exposure (px): the largest over a grid of the render
    double exposure_travel_px(const cv::Mat& depth, const Motion& m, const Shutter& sh) const;
    // The exposure's instants (s): one at 0 when the travel L is under step_px, else N evenly over
    // [-T/2, T/2] inclusive, no farther apart than step_px: N = ceil(L / step_px) + 1, at most max_sub.
    // (Until 2026-10-14 N was ceil(L / step_px), up to twice step_px apart. Measured against 48 renders
    // over the exposure (camera_stage_check.py exposure): 0.1 ms frames 1.44 -> 1.35 and 0.60 -> 0.59
    // levels at the edges, the comparison's own floor being 0.5: a small change.)
    std::vector<double> instants(const cv::Mat& depth, const Motion& m, const Shutter& sh, double* L_px = nullptr) const;
    // The picture in linear light (CV_32FC3, the lens's size): the render through the lens, the
    // shutter and the exposure. `render_bgr` CV_8UC3 (display values), `depth` CV_32FC1, both the pinhole's size.
    cv::Mat expose(const cv::Mat& render_bgr, const cv::Mat& depth, const Motion& m, const Shutter& sh, double gamma, double beta,
                   Stats* st = nullptr) const;

   private:
    bool project(double X, double Y, double Z, double& u, double& v) const;
    Lens lens_;
    Pinhole pin_;
    cv::Mat map_x_, map_y_;
    std::vector<float> su_, sv_;     // each render pixel's place in the picture with no motion (NaN: outside the lens's field)
    int threads_ = 1;
};

// ------------------------------------------------------------------------------ the depth ---
// The world the renderer draws, as geometry: Gazebo's depth_camera costs ~70 ms a frame at the
// stage's render size (2026-10-14: colour alone 30.5 frames a second at 1.0x real time, colour +
// depth 9.6 at 0.31x), so the closed loop ray-casts the depth of the KNOWN scene instead
// (tools/ros2/gazebo_world.py writes it next to the world: the gates' and the signs' triangles, the
// floor, the backdrop's sphere), checked against Gazebo's own depth offline
// (tools/ros2/camera_stage_check.py depth). NED world, metres.
struct Scene {
    std::vector<float> tri;          // 9 floats a triangle: three vertices
    std::vector<int> mesh_first, mesh_count;   // the triangles of each mesh (a gate, a sign)
    std::vector<float> mesh_box;     // 6 floats a mesh: its bounding box (min xyz, max xyz)
    bool floor = true;               // the plane d = 0 (NED down), seen from above
    double floor_half = 45.0;        // ... within this of the sphere's centre (n, e), as gazebo_world's square
    bool sphere = true;              // the backdrop, seen from inside
    double sphere_c[3] = {0, 0, 0}, sphere_r = 45.0;
    double far_m = 200.0;            // a ray that meets nothing
};

// The planar depth (along the optical axis) of the scene for every pixel of the pinhole render,
// from a camera whose OpenCV axes in the world are the columns of R_wc (row-major) at centre c.
cv::Mat scene_depth(const Scene& s, const Pinhole& pin, const double R_wc[9], const double c[3], int threads = 0);

// ---------------------------------------------------------------------------- on the GPU ----
// The same stage on CUDA (camera_stage_cuda.cu, built when nvcc is found; else every call says it
// is not there): the scene's depth, the warp (the forward map, the z-buffer by 64-bit atomicMin of
// (depth, triangle), the disocclusions), the exposure and the sensor (the PSF, the noise, T, the
// chroma blur, 4:2:0) in single precision, checked against the CPU Stage above, which stays the
// reference (tools/ros2/test_camera_stage.py). What the GPU does not do -- the chroma noise and the
// per-channel noise of the 9009/9010 fits -- goes back to the CPU sensor on the downloaded picture.
bool gpu_available(std::string* why = nullptr);

class GpuStage {
   public:
    GpuStage(const Lens& lens, const Pinhole& pin, const cv::Mat& map_x, const cv::Mat& map_y);
    ~GpuStage();
    GpuStage(const GpuStage&) = delete;
    GpuStage& operator=(const GpuStage&) = delete;
    void set_scene(const Scene& s);
    // the depth from the scene (set_scene) or given (CV_32FC1, the pinhole's size)
    void scene_depth(const double R_wc[9], const double c[3]);
    void set_depth(const cv::Mat& depth);
    cv::Mat depth() const;
    // the picture: the render through the lens, the shutter, the exposure and (sensor not null) the
    // sensor -> CV_8UC3 at the lens's size; sensor null: T straight back, rounded
    cv::Mat frame(const cv::Mat& render_bgr, const Motion& m, const Shutter& sh, const SensorModel* sensor, uint64_t frame,
                  Stats* st = nullptr);
    // the linear picture alone (tests)
    cv::Mat expose(const cv::Mat& render_bgr, const Motion& m, const Shutter& sh, double gamma, double beta, Stats* st = nullptr);
    // the sensor alone on a linear picture (tests)
    cv::Mat sensor(const cv::Mat& lin, const SensorModel& s, uint64_t frame);
    void source_map(const Motion& m, const Shutter& sh, double e, cv::Mat& mx, cv::Mat& my, cv::Mat* kind = nullptr, Stats* st = nullptr);

    struct Impl;     // public for the .cu's helpers; its definition is the .cu's alone

   private:
    Impl* d_ = nullptr;
};

}  // namespace simcam
