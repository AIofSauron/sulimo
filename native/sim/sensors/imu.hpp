// The IMU as Betaflight samples it (docs/architecture/simulator.md §5.1-5.2): the plant's true
// specific force and body rates, then what the sensor adds before the FC sees a sample.
//
//   scale and misalignment   T (identity unless calibrated)
//   white noise              per axis, N / sqrt(dt) a sample (N the noise density: Allan's
//                            angle / velocity random walk, sigma(tau) = N / sqrt(tau))
//   bias random walk         per axis, K sqrt(dt) a step (sigma(tau) = K sqrt(tau / 3))
//   vibration                per rotor, a sinusoid at its speed (imbalance) and at three times it
//                            (the 3-blade pass), each scaled by (omega / omega_ref)^2 (an
//                            imbalance's force goes with the speed squared), the phases random
//                            per rotor and axis. Its shape is physics; its amplitudes are fitted
//                            (Phase 5: the FC's level drift), zero by default
//   anti-alias filter        the chip's own, ahead of Betaflight: the ICM-42688-P (Gollum's) at
//                            258 Hz, Betaflight's gyro_hardware_lpf NORMAL (accgyro_spi_icm426xx.c),
//                            a second-order low-pass on both
//
// Betaflight then quantises it (2048 counts a g, 16.4 a deg/s), filters it and estimates its
// attitude from it, as on the drone. Deterministic for a seed (its own normal draws, not the
// standard library's, which differ between implementations).
#pragma once

#include <array>
#include <cstdint>

#include <Eigen/Dense>

namespace aigp {
namespace sim {

struct ImuParams {
    // the ICM-42688-P's datasheet (TDK DS-000347): gyro 0.0028 deg/s/sqrt(Hz), accel 70 ug/sqrt(Hz)
    Eigen::Vector3d gyro_noise_dps = Eigen::Vector3d::Constant(0.0028);     // deg/s / sqrt(Hz)
    Eigen::Vector3d acc_noise_mss = Eigen::Vector3d::Constant(6.9e-4);      // m/s^2 / sqrt(Hz)
    // bias random walk: an estimate below what the 175 s static Allan curve resolves (0175)
    Eigen::Vector3d gyro_bias_walk_dps = Eigen::Vector3d::Constant(1e-4);   // deg/s / sqrt(s)
    Eigen::Vector3d acc_bias_walk_mss = Eigen::Vector3d::Constant(1e-4);    // m/s^2 / sqrt(s)
    Eigen::Vector3d gyro_bias0_dps = Eigen::Vector3d::Zero(), acc_bias0_mss = Eigen::Vector3d::Zero();
    Eigen::Matrix3d gyro_T = Eigen::Matrix3d::Identity(), acc_T = Eigen::Matrix3d::Identity();
    // vibration amplitudes at omega_ref, per axis (body FRD), for the 1x and 3x families
    Eigen::Vector3d vib_acc_1x_mss = Eigen::Vector3d::Zero(), vib_acc_3x_mss = Eigen::Vector3d::Zero();
    Eigen::Vector3d vib_gyro_1x_dps = Eigen::Vector3d::Zero(), vib_gyro_3x_dps = Eigen::Vector3d::Zero();
    double vib_omega_ref = 800.0;                                          // rad/s: about the hover's
    double aaf_hz = 258.0;
    uint64_t seed = 1;
};

struct ImuSample {
    Eigen::Vector3d acc_mss, gyro_rads;      // body FRD
};

// The gyro the way the real drone's flights show it, on top of the chip's datasheet noise (Imu above): the in-flight gyro is 5-10x
// noisier than the pad's, and carries a scale error, a turn-on bias and a bias that walks. Applied to the gyro Betaflight is given
// (before its filters), so the FC's own attitude and /fc/imu (its gyro as MSP reports it) carry them as on the drone.
// Every term is OFF at zero, so a plant file without the keys gives the gyro exactly as before.
//   scale error       per axis, drawn once a run, uniform in +-scale_err_max (a fraction of the rate)
//   turn-on bias      per axis, drawn once a run, N(0, bias0_sigma_dps): what the gyro's zero is after the FC's own calibration
//                     (the fusion seeds its bias from the pad window, so it is mostly absorbed)
//   bias random walk  per axis, (bias_walk_dps + a x bias_walk_flight_dps) sqrt(dt) a step: the Allan floor at rest
//                     plus what the motors' activity adds in flight
//   vibration noise   white, flight_noise_dps a x sqrt(1 / dt) a sample, with a = (mean omega / omega_ref)^2 (an imbalance's force
//                     goes with the speed squared): nothing while the rotors are off, the fitted density at the hover. The density is the
//                     white one AT THE CHIP (8 kHz); what MSP reports is after the FC's filters, which pass about 170 Hz of it
//   pad noise         the armed drone still on the ground: (floor + slope a) per axis, gyro AND accelerometer (above). Without it the
//                     simulated armed pad's gyro is 4-10x quieter than the real one. White at the chip, so the accelerometer's passes the
//                     FC's acc_lpf_hz: fit it to MSP data flown at the same acc_lpf_hz (a 100 Hz target through the 10 Hz filter put
//                     4-9x the real noise under 10 Hz, which tilted Betaflight and the ESKF on a rigid pad; gollum_plant.yaml)
// The seed is the run's; the stream is its own, so the chip model's draws are untouched.
struct MspGyroParams {
    Eigen::Vector3d flight_noise_dps = Eigen::Vector3d::Zero();         // added white density at a = 1, deg/s / sqrt(Hz); 0 = off
    Eigen::Vector3d scale_err_max = Eigen::Vector3d::Zero();            // fraction
    Eigen::Vector3d bias0_sigma_dps = Eigen::Vector3d::Zero();          // deg/s
    Eigen::Vector3d bias_walk_dps = Eigen::Vector3d::Zero();            // deg/s / sqrt(s), at rest
    Eigen::Vector3d bias_walk_flight_dps = Eigen::Vector3d::Zero();     // deg/s / sqrt(s) more at a = 1
    // the armed drone ON THE GROUND (rotors spinning, still on the pad): the real pad is far noisier than the hover, in the gyro and
    // MUCH more in the accelerometer (props in the ground effect, the frame on its mat). White noise AT THE CHIP, per axis, of density
    // floor + slope x a (a as above), only while `pad` is set; 0 = off. The accelerometer's lands on the specific force.
    Eigen::Vector3d pad_gyro_floor_dps = Eigen::Vector3d::Zero(), pad_gyro_slope_dps = Eigen::Vector3d::Zero();   // deg/s / sqrt(Hz)
    Eigen::Vector3d pad_acc_floor_mss = Eigen::Vector3d::Zero(), pad_acc_slope_mss = Eigen::Vector3d::Zero();     // m/s^2 / sqrt(Hz)
    double omega_ref = 800.0;          // rad/s: the hover's rotor speed
    uint64_t seed = 1;
    bool on() const {
        return flight_noise_dps.any() || scale_err_max.any() || bias0_sigma_dps.any() || bias_walk_dps.any() || bias_walk_flight_dps.any() ||
               pad_gyro_floor_dps.any() || pad_gyro_slope_dps.any() || pad_acc_floor_mss.any() || pad_acc_slope_mss.any();
    }
};

class MspGyro {
   public:
    explicit MspGyro(const MspGyroParams& p);
    void reset();
    // the rates (rad/s, body FRD) the gyro reports for `w` (the chip's own output), one sample `dt` s after the last, with the
    // rotors' mean speed `omega` (rad/s); `pad`: armed and still on the ground (the pad terms)
    Eigen::Vector3d step(double dt, const Eigen::Vector3d& w, double omega, bool pad = false);
    // the pad's accelerometer noise (m/s^2, body FRD) for the same sample; zero off the pad. Call it after step() of the same sample
    Eigen::Vector3d pad_acc(double dt, double omega, bool pad);
    const Eigen::Vector3d& scale() const { return scale_; }        // 1 + the drawn error, per axis
    const Eigen::Vector3d& bias_rads() const { return bias_; }     // the turn-on bias plus the walk so far
    const MspGyroParams& params() const { return p_; }

   private:
    double normal();
    MspGyroParams p_;
    uint64_t rng_ = 0;
    bool have_spare_ = false;
    double spare_ = 0.0;
    Eigen::Vector3d scale_, bias_;
};

class Imu {
   public:
    explicit Imu(const ImuParams& p);
    void reset();
    // one sample after `dt` s: the true specific force (m/s^2) and body rates (rad/s), FRD, and the
    // rotors' speeds (rad/s) for the vibration
    ImuSample step(double dt, const Eigen::Vector3d& specific_force, const Eigen::Vector3d& body_rates,
                   const std::array<double, 4>& omega);
    const ImuParams& params() const { return p_; }

   private:
    double normal();
    struct Biquad {
        double b0 = 1, b1 = 0, b2 = 0, a1 = 0, a2 = 0;
        Eigen::Vector3d x1 = Eigen::Vector3d::Zero(), x2 = Eigen::Vector3d::Zero(), y1 = Eigen::Vector3d::Zero(),
                        y2 = Eigen::Vector3d::Zero();
        bool primed = false;
        Eigen::Vector3d apply(const Eigen::Vector3d& x);
    };
    void design(double dt);

    ImuParams p_;
    uint64_t rng_ = 0;
    bool have_spare_ = false;
    double spare_ = 0.0;
    Eigen::Vector3d gyro_bias_, acc_bias_;
    std::array<double, 4> phase_{};                       // each rotor's angle, rad
    std::array<Eigen::Vector3d, 4> axis_phase_1x_, axis_phase_3x_;
    Biquad aaf_gyro_, aaf_acc_;
    double designed_dt_ = 0.0;
};

}  // namespace sim
}  // namespace aigp
