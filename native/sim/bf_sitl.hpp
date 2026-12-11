// The link to a real Betaflight: the firmware's SITL build (make TARGET=SITL, 4.4.3 as Gollum
// flies; tools/betaflight/build_sitl.sh), a Linux process that runs Betaflight's own code with
// fake sensors and motors. Three sockets, all on this machine:
//
//   state   UDP to the SITL's port 9003: the plant's IMU, attitude, velocity and position each
//           physics step (target/SITL/target.h fdm_packet, the gazebo ArduCopter plugin's layout).
//           The SITL's time follows the packets' timestamps (target.c updateState: simRate).
//   motors  UDP from the SITL to port 9002: four motor outputs, 0..1 (servo_packet), in the
//           ArduCopter plugin's order; motors() gives them in the plant's order (FR RR RL FL).
//   radio   TCP to the SITL's serial port of the receiver (UART n listens on 5760 + n): CRSF
//           RC frames, as the drone's receiver sends them, so the pilot's switches (ARM, MSP
//           OVERRIDE) reach Betaflight as they do on the drone. The stack's own MSP link is the
//           real fc_link on another of the SITL's serial ports; this file does not speak MSP.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "sim/plant.hpp"
#include "sim/sensors/imu.hpp"
#include "sim/quad_plant.hpp"

namespace aigp {
namespace sim {

// target/SITL/target.h, byte for byte (doubles, no padding), with the field build_sitl.sh adds
struct FdmPacket {
    double timestamp;                         // s
    double imu_angular_velocity_rpy[3];       // rad/s, body
    double imu_linear_acceleration_xyz[3];    // m/s^2, body: the specific force
    double imu_orientation_quat[4];           // w, x, y, z
    double velocity_xyz[3];                   // m/s, NED
    double position_xyz[3];                   // m, NED
    double battery_voltage;                   // V: build_sitl.sh's addition, the SITL's voltage meter (it has no ADC)
    double battery_current;                   // A: build_sitl.sh's addition, as the drone FC's current meter reads it
    double motor_rpm[4];                      // rpm, Betaflight's motors 1..4: dshot.patch's, its ESCs' telemetry
};
static_assert(sizeof(FdmPacket) == 23 * sizeof(double), "fdm_packet is 23 doubles (17 + battery, current, 4 rpm)");

// the lockstep build's packet (tools/betaflight/lockstep.patch): the state, then the bytes the simulator
// has sent on each of the SITL's UART1..8 so far (the tick waits for them before it runs)
struct LockstepPacket {
    FdmPacket fdm;
    double serial_bytes[8];
};
static_assert(sizeof(LockstepPacket) == 31 * sizeof(double), "the lockstep packet is fdm_packet and 8 byte counts");

struct ServoPacket {
    float motor_speed[4];                     // 0..1 (3D: -1..1)
};
static_assert(sizeof(ServoPacket) == 16, "servo_packet is four floats");

// ...and the lockstep build's answer: the motors, then the bytes the SITL has sent on each UART so far,
// which the simulator reads up to before its next tick
struct LockstepServo {
    float motor_speed[4];
    double serial_bytes[8];
};
static_assert(sizeof(LockstepServo) == 80, "the lockstep answer is servo_packet and 8 byte counts");

// The fdm packet for the plant's state at `t` (s). The axes are the ones target.c's updateState
// expects: body rates and specific force in FRD (it negates what it must for its own frame), the
// attitude FRD to NED.
// `current_scale`: the drone FC's current meter against the truth (its calibration error;
// docs/architecture/simulator.md §6), applied to what the packet carries
FdmPacket fdm_of(const QuadPlant& q, double t, double current_scale = 1.0);
FdmPacket fdm_of(const Plant& q, double t, double current_scale = 1.0);
// the same with the IMU's sample (native/sim/sensors/imu.hpp) in place of the plant's truth. The
// plant's rotor speeds go as the ESCs' telemetry (the quadcopter of quad_plant.hpp has none: 0)
FdmPacket fdm_of(const Plant& q, double t, const ImuSample& imu, double current_scale = 1.0);

// A CRSF RC_CHANNELS_PACKED frame (sync 0xC8, 16 channels of 11 bits, CRC-8 poly 0xD5) for
// channels in microseconds, receiver order; Betaflight reads us = 0.62477120195241 ticks + 881
// (rx/crsf.c), inverted here
std::vector<uint8_t> crsf_rc_frame(const std::vector<int>& us);

class BetaflightSitl {
   public:
    // host: the SITL's address; rx_port 0: no radio (MSP only)
    BetaflightSitl(const std::string& host = "127.0.0.1", int state_port = 9003, int motor_port = 9002, int rx_port = 0);
    ~BetaflightSitl();
    BetaflightSitl(const BetaflightSitl&) = delete;
    BetaflightSitl& operator=(const BetaflightSitl&) = delete;

    void send_state(const QuadPlant& q, double t);
    void send_fdm(const FdmPacket& p);              // the real-time build: a packet made by fdm_of
    // the lockstep build (tools/betaflight/build_sitl.sh --lockstep): one state packet is one tick of
    // Betaflight's gyro, and its answer is that tick's motors. Sends `p` with `serial_bytes`, the bytes
    // sent so far on each UART (UART n: index n - 1; this link's radio counted in, see rx_bytes()), and
    // waits up to `timeout_s` for the answer (motors in the plant's order, and in `sent_by_sitl` the
    // bytes the SITL has sent on each UART so far: read up to those before the next tick); false
    // when none came
    bool exchange(const FdmPacket& p, std::array<double, 8> serial_bytes, std::array<double, 4>& out,
                  std::array<double, 8>& sent_by_sitl, double timeout_s = 1.0);
    // the bytes sent to the receiver's port so far
    long rx_bytes() const { return rx_bytes_; }
    // the newest motor packet since the last call, in the plant's order (FR RR RL FL): true when
    // one came; `out` keeps the last otherwise
    bool motors(std::array<double, 4>& out);
    // one CRSF frame of these channels to the receiver's port (connected on first use, and again
    // after the SITL closes it); false while not connected
    bool send_rc(const std::vector<int>& us);

    // connect to the receiver's port without sending (true once connected)
    bool connect_radio() { return connect_rx(); }
    long packets_in() const { return packets_in_; }
    long packets_out() const { return packets_out_; }
    bool radio_connected() const { return rx_fd_ >= 0; }

   private:
    bool connect_rx();
    std::string host_;
    int state_port_, rx_port_;
    int state_fd_ = -1, motor_fd_ = -1, rx_fd_ = -1;
    long packets_in_ = 0, packets_out_ = 0, rx_bytes_ = 0;
    double next_connect_ = 0.0;
};

// Another of the SITL's UARTs over TCP (UART n listens on 5760 + n), its bytes counted both ways for the lockstep
// tick: what was sent goes in the state packet, and the SITL's own count says how far to read. MSP's framing is
// the caller's (sim_node: fc_link's codec)
class SitlSerial {
   public:
    SitlSerial(const std::string& host, int port) : host_(host), port_(port) {}
    ~SitlSerial();
    SitlSerial(const SitlSerial&) = delete;
    SitlSerial& operator=(const SitlSerial&) = delete;
    bool connect();                                  // true once connected
    bool send(const std::vector<uint8_t>& b);        // false: not connected
    long sent() const { return sent_; }
    // the bytes that came in, reading until `total` have come in all, or `timeout_s` (real time) has passed
    std::vector<uint8_t> read(long total, double timeout_s = 1.0);

   private:
    std::string host_;
    int port_, fd_ = -1;
    long sent_ = 0, received_ = 0;
};

}  // namespace sim
}  // namespace aigp
