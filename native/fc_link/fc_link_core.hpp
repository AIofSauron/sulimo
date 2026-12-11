// fc_link: the FC link's logic in C++ -- stage 1 of the C++ port
// (docs/architecture/cpp-port-and-ros2.md, "1. fc_link").
//
// Everything here is a port of what flew Gollum 0185, operation for operation:
//
//   codec      onboard/msp/msp.py: crc8_dvb_s2, encode_v1, encode_v2, _Decoder
//   decode     onboard/seqlib/link.py: Poller._handle's reply formats, _parse_status,
//              _parse_analog; msp.py MSPLink.status (the probe's fuller status)
//   PollSched  onboard/seqlib/link.py: Poller._pick and its per-stream rates
//   TxCore     onboard/msp/msp_rc.py: RCTransmitter's frame (set_control, arm, disarm,
//              the stale-command neutralise, the throttle clamp) -- and the stall guard,
//              which on the board was start_sequence.StartSequence.stall_guard, a second
//              thread writing the setpoint. Here it belongs to the transmitter (one writer):
//              the sequencer tells it the control loop's tick time and whether the phase is
//              airborne, and its 50 ms check is the transmitter's own.
//
// None of it reads a clock: every call that needs the time is handed it (the session's
// monotonic seconds), so the same core runs on the board's clock (serial_link.hpp's threads)
// and on the replay's virtual clock (tools/replay/harness.py) and computes the same thing.
//
// Numerics: the Python rounds with round() (half to even) and truncates with int(); the port
// uses std::nearbyint under the default rounding mode (half to even) and a cast. A NaN
// stick raises what Python raised ("cannot convert float NaN to integer", ValueError).
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace aigp {
namespace fc_link {

using Bytes = std::vector<uint8_t>;

// ------------------------------------------------------------------- errors ---------
// Each maps to the Python exception the original raised (fc_link_native.cpp translates).
struct StructError : std::runtime_error {        // struct.error
    using std::runtime_error::runtime_error;
};
struct ValueError : std::runtime_error {         // ValueError
    using std::runtime_error::runtime_error;
};
struct ArmRefused : std::runtime_error {         // RuntimeError
    using std::runtime_error::runtime_error;
};

// ------------------------------------------------------------------- MSP ids --------
enum : int {
    MSP_BOXIDS = 119,
    MSP_STATUS = 101,
    MSP_RAW_IMU = 102,
    MSP_RC = 105,
    MSP_ATTITUDE = 108,
    MSP_ALTITUDE = 109,
    MSP_ANALOG = 110,
    MSP_RC_TUNING = 111,
    MSP_RX_MAP = 64,
    MSP_SET_RAW_RC = 200,
};

// ------------------------------------------------------------------- codec ----------
uint8_t crc8_dvb_s2(const uint8_t *data, size_t n, uint8_t crc = 0);
Bytes encode_v1(int cmd, const Bytes &payload);                   // ValueError over 255 bytes
Bytes encode_v2(int cmd, const Bytes &payload, int flag = 0);

struct Frame {
    int cmd;
    Bytes payload;
    bool ok;                                     // false: '!' (the FC rejected the command)
};

// msp._Decoder: feed bytes, get frames. Never blocks, never throws on junk. What turns out not
// to be a frame (a false header, a bad checksum) costs one byte, and the decoding goes on behind
// it; onboard/msp/test_fc_link_native.py holds it to the Python's output on random streams.
constexpr size_t kMaxV2Size = 512;               // a longer MSPv2 payload is not one of ours: junk

class Decoder {
public:
    std::vector<Frame> feed(const uint8_t *data, size_t n);
    void clear() { buf_.clear(); }               // the port the waiting bytes came from is closed
    long crc_errors = 0;
    size_t buffered() const { return buf_.size(); }

private:
    bool try_one(Frame &out);                    // false: more bytes are needed
    Bytes buf_;
};

// ------------------------------------------------------------------- decode ---------
// The seam's structs (the design page's `fc_link` table; the stamps are the caller's).
struct ImuSample {
    std::array<int16_t, 3> acc, gyro;            // raw counts, FC board axes
};
struct FcAttitude {
    double roll_deg, pitch_deg, yaw_deg;
};
struct FcAltitude {
    double alt_m, vario_mps;
};
struct FcStatus {
    uint16_t cycle_time_us, i2c_errors, sensor_flags;
    uint32_t flight_mode_flags;
    uint8_t pid_profile;
    bool has_system_load;
    uint16_t system_load_pct;
    bool has_arming_disable;                     // Python: None when the reply is too short
    uint32_t arming_disable_flags;
    bool armed;
};
struct FcBattery {
    double voltage_v, amps;
    uint16_t mah;
};

// Each throws StructError with CPython 3.10's own message where struct.unpack(_from) did.
ImuSample decode_imu(const Bytes &p);
FcAttitude decode_attitude(const Bytes &p);
FcAltitude decode_altitude(const Bytes &p);
FcStatus decode_status(const Bytes &p, int arm_bit);
FcBattery decode_battery(const Bytes &p);
std::vector<uint16_t> decode_rc(const Bytes &p);
std::vector<std::string> decode_arming_flags(uint32_t flags);   // msp.decode_arming_flags

// ------------------------------------------------------------------- the poller -----
// Poller._pick: the most overdue stream; nothing due -> "imu" when it fills the free
// requests, else none and the time the next one falls due.
class PollSched {
public:
    struct Stream {
        std::string name;
        int cmd;
        double period;
    };
    // `streams` in Poller.CMDS order, those with a rate > 0 only; periods are 1.0 / hz
    PollSched(std::vector<std::pair<std::string, int>> streams, std::vector<double> hz, bool imu_fill);

    struct Pick {
        int index;                               // into streams(); -1: the imu fill; -2: none
        double next_due;                         // index -2 only
    };
    Pick pick(double now);

    const std::vector<Stream> &streams() const { return streams_; }
    const std::vector<double> &next_due() const { return next_due_; }
    bool imu_fill() const { return imu_fill_; }

private:
    std::vector<Stream> streams_;
    std::vector<double> next_due_;
    bool imu_fill_;
};

// ------------------------------------------------------------------- the transmitter
constexpr int RC_MIN = 1000, RC_MID = 1500, RC_MAX = 2000;
constexpr int AUX_LOW = 1000, AUX_HIGH = 1800;
constexpr int IDX_ROLL = 0, IDX_PITCH = 1, IDX_THROTTLE = 2, IDX_YAW = 3, IDX_AUX1 = 4;

class TxCore {
public:
    TxCore(double rate_hz, int channels, double max_throttle, double max_angle_cmd,
           double command_timeout_s, int arm_channel);

    // RCTransmitter.set_control at `now`; `aux` is the dict's items in order (1-based AUX
    // index, microseconds). Throws ValueError on a NaN, leaving the setpoint as it was.
    void set_control(double now, double roll, double pitch, double yaw, double throttle,
                     const std::vector<std::pair<long, double>> &aux = {});
    // set_control with every non-finite stick replaced by the last valid value of that stick
    // (2026-11-18: a NaN never reaches the FC, never throws, never lets the command go stale).
    // Returns how many values were replaced; they are counted in nan_replaced.
    int set_control_sane(double now, double roll, double pitch, double yaw, double throttle,
                         const std::vector<std::pair<long, double>> &aux = {});
    void arm(double now);                        // ArmRefused unless the throttle is at minimum
    void disarm();
    std::vector<int> snapshot() const { return rc_; }
    bool arm_requested() const { return armed_request_; }

    struct Out {
        bool stale;
        std::vector<int> rc;
    };
    // One frame of RCTransmitter._loop at `now`: the neutralise on a stale command, then the
    // frame with AUX1 from the arm state. The caller sends it and then calls note_sent().
    Out frame(double now);
    void note_sent() { ++frames_sent; }

    // --- the stall guard (StartSequence.stall_guard, now the transmitter's own) ---
    // guard_start: a new generation (the previous one ends), its check every 50 ms from the
    // caller's clock; returns the generation. Started in a closed phase it has ended already
    // (StartSequence.stall_guard's thread tested its `while` before the first sleep). guard_state: the sequencer's phase, as the
    // guard read it -- airborne (AIRBORNE) and open (not DONE, WAIT_CLOSE, HANDBACK; a
    // closed guard ends for good, as the thread returned). beat: the control loop's tick.
    long guard_start(double stall_s, double throttle);
    // RATE: roll, pitch, yaw and throttle for a drone nobody commands, in place of the guard's centred sticks and of the repeated
    // frame, which there hold a bank or a turn. Unset (ANGLE, the Python sequence) both stay as described here.
    std::function<std::array<double, 4>(double now)> level;
    void guard_state(bool airborne, bool open);
    void beat(double t) { tick_t_ = t; }
    // One check of generation `gen` at `now`: -1 the guard has ended (stop scheduling it),
    // 0 nothing to do, 1 the loop has stalled and the level setpoint at the last commanded
    // throttle was applied (set_control(0, 0, 0, last_throttle()) at `now`; guard_throttle() only
    // if none was ever commanded).
    int guard_tick(long gen, double now);
    double guard_throttle() const { return guard_throttle_; }
    long guard_gen() const { return guard_gen_; }
    static constexpr double GUARD_PERIOD_S = 0.05;

    const double rate_hz, period;
    const int channels;
    const double max_throttle, max_angle_cmd, command_timeout_s;
    const int arm_channel;
    long frames_sent = 0, timeouts = 0, guard_stalls = 0, air_holds = 0, nan_replaced = 0;   // air_holds: stale frames repeated in the air
    // the sequencer says the vehicle is in the air and the guard open: a stale command repeats the last frame
    bool engaged() const { return guard_airborne_ && guard_open_; }
    double last_throttle() const { return last_throttle_; }
    double last_command_at() const { return last_command_at_; }

private:
    std::vector<int> idle_frame() const;
    std::vector<int> rc_;
    bool armed_request_ = false;
    double last_command_at_ = 0.0, last_throttle_ = 0.0;
    double last_stick_[4] = {0.0, 0.0, 0.0, 0.0};     // roll, pitch, yaw, throttle as last given (finite)
    long guard_gen_ = 0;
    bool guard_airborne_ = false, guard_open_ = false;
    bool guard_live_ = false;           // this generation started in an open phase and has not ended
    double guard_stall_s_ = 0.0, guard_throttle_ = 0.0, tick_t_ = 0.0;
};

}  // namespace fc_link
}  // namespace aigp
