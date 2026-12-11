// fc_link_core.hpp's implementation: see the header for what each piece ports.
#include "fc_link_core.hpp"

#include <cmath>
#include <cstring>

namespace aigp {
namespace fc_link {

// =================================================================== codec ==========
uint8_t crc8_dvb_s2(const uint8_t *data, size_t n, uint8_t crc) {
    for (size_t i = 0; i < n; ++i) {
        crc ^= data[i];
        for (int k = 0; k < 8; ++k)
            crc = (crc & 0x80) ? static_cast<uint8_t>((crc << 1) ^ 0xD5) : static_cast<uint8_t>(crc << 1);
    }
    return crc;
}

Bytes encode_v1(int cmd, const Bytes &payload) {
    if (payload.size() > 255)
        throw ValueError("MSPv1 payload limited to 255 bytes; use MSPv2");
    Bytes out = {'$', 'M', '<', static_cast<uint8_t>(payload.size()), static_cast<uint8_t>(cmd)};
    out.insert(out.end(), payload.begin(), payload.end());
    uint8_t crc = 0;
    for (size_t i = 3; i < out.size(); ++i)
        crc ^= out[i];
    out.push_back(crc);
    return out;
}

Bytes encode_v2(int cmd, const Bytes &payload, int flag) {
    // struct.pack("<BHH", flag, cmd, len): the same ranges struct enforces
    if (flag < 0 || flag > 0xFF || cmd < 0 || cmd > 0xFFFF || payload.size() > 0xFFFF)
        throw StructError("argument out of range");
    Bytes out = {'$', 'X', '<', static_cast<uint8_t>(flag), static_cast<uint8_t>(cmd & 0xFF),
                 static_cast<uint8_t>(cmd >> 8), static_cast<uint8_t>(payload.size() & 0xFF),
                 static_cast<uint8_t>(payload.size() >> 8)};
    out.insert(out.end(), payload.begin(), payload.end());
    out.push_back(crc8_dvb_s2(out.data() + 3, out.size() - 3));
    return out;
}

std::vector<Frame> Decoder::feed(const uint8_t *data, size_t n) {
    buf_.insert(buf_.end(), data, data + n);
    std::vector<Frame> out;
    Frame f;
    while (try_one(f))
        out.push_back(std::move(f));
    return out;
}

bool Decoder::try_one(Frame &out) {
    Bytes &buf = buf_;
    for (;;) {
        // Resync: drop everything before the next '$'.
        size_t start = 0;
        while (start < buf.size() && buf[start] != 0x24)
            ++start;
        if (start == buf.size()) {
            buf.clear();
            return false;
        }
        if (start)
            buf.erase(buf.begin(), buf.begin() + static_cast<long>(start));
        if (buf.size() < 3)
            return false;

        const uint8_t proto = buf[1], direction = buf[2];
        if ((direction != 0x3E && direction != 0x21) || (proto != 0x4D && proto != 0x58)) {   // '>' '!', 'M' 'X'
            buf.erase(buf.begin());
            continue;
        }
        size_t total, size, head;
        int cmd;
        uint8_t crc;
        if (proto == 0x4D) {                             // 'M' -> v1
            if (buf.size() < 5)
                return false;
            size = buf[3];
            cmd = buf[4];
            head = 5;
            total = 6 + size;
            if (buf.size() < total)
                return false;
            crc = 0;
            for (size_t i = 3; i < 5 + size; ++i)
                crc ^= buf[i];
        } else {                                         // 'X' -> v2
            if (buf.size() < 8)
                return false;
            cmd = buf[4] | (buf[5] << 8);
            size = static_cast<size_t>(buf[6] | (buf[7] << 8));
            if (size > kMaxV2Size) {
                buf.erase(buf.begin());
                continue;
            }
            head = 8;
            total = 9 + size;
            if (buf.size() < total)
                return false;
            crc = crc8_dvb_s2(buf.data() + 3, 5 + size);
        }
        if (crc != buf[total - 1]) {
            ++crc_errors;
            buf.erase(buf.begin());
            continue;
        }
        out.payload.assign(buf.begin() + static_cast<long>(head), buf.begin() + static_cast<long>(head + size));
        out.cmd = cmd;
        out.ok = direction == 0x3E;
        buf.erase(buf.begin(), buf.begin() + static_cast<long>(total));
        return true;
    }
}

// =================================================================== decode =========
namespace {

// CPython 3.10's messages (Modules/_struct.c)
[[noreturn]] void unpack_short(size_t need) {
    throw StructError("unpack requires a buffer of " + std::to_string(need) + " bytes");
}
[[noreturn]] void unpack_from_short(size_t need, size_t offset, size_t have) {
    throw StructError("unpack_from requires a buffer of at least " + std::to_string(need + offset) +
                      " bytes for unpacking " + std::to_string(need) + " bytes at offset " +
                      std::to_string(offset) + " (actual buffer size is " + std::to_string(have) + ")");
}

// struct.unpack(fmt, p[:need]): the slice is exactly `need` bytes or the unpack fails
void need_exact(const Bytes &p, size_t need) {
    if (p.size() < need)
        unpack_short(need);
}

int16_t i16(const Bytes &p, size_t i) { return static_cast<int16_t>(p[i] | (p[i + 1] << 8)); }
uint16_t u16(const Bytes &p, size_t i) { return static_cast<uint16_t>(p[i] | (p[i + 1] << 8)); }
uint32_t u32(const Bytes &p, size_t i) {
    return static_cast<uint32_t>(p[i]) | (static_cast<uint32_t>(p[i + 1]) << 8) |
           (static_cast<uint32_t>(p[i + 2]) << 16) | (static_cast<uint32_t>(p[i + 3]) << 24);
}
int32_t i32(const Bytes &p, size_t i) { return static_cast<int32_t>(u32(p, i)); }

const char *const ARMING_DISABLE_FLAGS[] = {
    "NO_GYRO", "FAILSAFE", "RX_FAILSAFE", "BAD_RX_RECOVERY", "BOXFAILSAFE",
    "RUNAWAY_TAKEOFF", "CRASH_DETECTED", "THROTTLE", "ANGLE", "BOOT_GRACE_TIME",
    "NOPREARM", "LOAD", "CALIBRATING", "CLI", "CMS_MENU", "BST", "MSP", "PARALYZE",
    "GPS", "RESC", "RPMFILTER", "REBOOT_REQUIRED", "DSHOT_BITBANG", "ACC_CALIBRATION",
    "MOTOR_PROTOCOL", "ARM_SWITCH",
};
constexpr int N_ARMING_FLAGS = sizeof(ARMING_DISABLE_FLAGS) / sizeof(ARMING_DISABLE_FLAGS[0]);

}  // namespace

ImuSample decode_imu(const Bytes &p) {
    need_exact(p, 18);                           // struct.unpack("<9h", p[:18])
    ImuSample s;
    for (int k = 0; k < 3; ++k) {
        s.acc[k] = i16(p, 2 * k);
        s.gyro[k] = i16(p, 6 + 2 * k);
    }
    return s;
}

FcAttitude decode_attitude(const Bytes &p) {
    need_exact(p, 6);                            // struct.unpack("<3h", p[:6])
    return {i16(p, 0) / 10.0, i16(p, 2) / 10.0, static_cast<double>(i16(p, 4))};
}

FcAltitude decode_altitude(const Bytes &p) {
    need_exact(p, 6);                            // struct.unpack("<ih", p[:6])
    return {i32(p, 0) / 100.0, i16(p, 4) / 100.0};
}

FcStatus decode_status(const Bytes &p, int arm_bit) {
    // seqlib.link._parse_status (and msp.MSPLink.status, which also keeps the system load)
    if (p.size() < 11)
        unpack_from_short(11, 0, p.size());      // struct.unpack_from("<HHHIB", p, 0)
    FcStatus s{};
    s.cycle_time_us = u16(p, 0);
    s.i2c_errors = u16(p, 2);
    s.sensor_flags = u16(p, 4);
    s.flight_mode_flags = u32(p, 6);
    s.pid_profile = p[10];
    size_t i = 11;
    if (p.size() >= i + 2) {
        s.has_system_load = true;
        s.system_load_pct = u16(p, i);
        i += 2;
    }
    i += 2;                                      // gyro cycle time (u16), unused
    if (p.size() > i)
        i += 1 + p[i];                           // extended flight mode flags: count + bytes
    if (p.size() > i)
        i += 1;                                  // arming disable flag count
    if (p.size() >= i + 4) {
        s.has_arming_disable = true;
        s.arming_disable_flags = u32(p, i);
    }
    // Python: bool(mode_flags & (1 << arm_bit)), arbitrary-precision; bits past 31 are clear
    s.armed = arm_bit >= 0 && arm_bit < 32 && ((s.flight_mode_flags >> arm_bit) & 1u);
    return s;
}

FcBattery decode_battery(const Bytes &p) {
    // seqlib.link._parse_analog
    if (p.size() < 7)
        unpack_from_short(7, 0, p.size());       // struct.unpack_from("<BHHh", p, 0)
    FcBattery b;
    b.voltage_v = p[0] / 10.0;
    b.mah = u16(p, 1);
    b.amps = i16(p, 5) / 100.0;
    if (p.size() >= 9)
        b.voltage_v = u16(p, 7) / 100.0;
    return b;
}

std::vector<uint16_t> decode_rc(const Bytes &p) {
    std::vector<uint16_t> ch(p.size() / 2);
    for (size_t k = 0; k < ch.size(); ++k)
        ch[k] = u16(p, 2 * k);
    return ch;
}

std::vector<std::string> decode_arming_flags(uint32_t flags) {
    std::vector<std::string> out;
    for (int bit = 0; bit < 32; ++bit)
        if (flags & (1u << bit))
            out.push_back(bit < N_ARMING_FLAGS ? ARMING_DISABLE_FLAGS[bit] : "BIT_" + std::to_string(bit));
    return out;
}

// =================================================================== the poller =====
PollSched::PollSched(std::vector<std::pair<std::string, int>> streams, std::vector<double> hz, bool imu_fill)
    : imu_fill_(imu_fill) {
    if (streams.size() != hz.size())
        throw ValueError("PollSched: one rate per stream");
    for (size_t k = 0; k < streams.size(); ++k) {
        if (!(hz[k] > 0))
            throw ValueError("PollSched: only streams with a rate > 0 (Poller.STREAMS)");
        streams_.push_back({streams[k].first, streams[k].second, 1.0 / hz[k]});
    }
    next_due_.assign(streams_.size(), 0.0);
}

PollSched::Pick PollSched::pick(double now) {
    int best = -1;
    double best_due = 0.0;
    for (size_t k = 0; k < streams_.size(); ++k) {
        const double due = next_due_[k];
        if (due <= now && (best < 0 || due < best_due)) {
            best = static_cast<int>(k);
            best_due = due;
        }
    }
    if (best >= 0) {
        const double nd = best_due + streams_[best].period;
        next_due_[best] = (now > nd) ? now : nd;           // max(best_due + period, now)
        return {best, 0.0};
    }
    if (imu_fill_)
        return {-1, 0.0};
    if (next_due_.empty())
        return {-2, now + 0.01};                           // min(..., default=now + 0.01)
    double m = next_due_[0];
    for (size_t k = 1; k < next_due_.size(); ++k)
        if (next_due_[k] < m)
            m = next_due_[k];
    return {-2, m};
}

// =================================================================== the transmitter
namespace {

double clamp(double v, double lo, double hi) { return v < lo ? lo : (v > hi ? hi : v); }

// int(round(x)) for the finite values the clamps leave; NaN raises as Python did
int round_half_even(double x) {
    if (std::isnan(x))
        throw ValueError("cannot convert float NaN to integer");
    return static_cast<int>(std::nearbyint(x));
}

int norm_to_us(double value, int span) {           // msp_rc.norm_to_us
    return round_half_even(RC_MID + clamp(value, -1.0, 1.0) * span);
}

int throttle_to_us(double value) {                 // msp_rc.throttle_to_us(value, 1000, 2000)
    return round_half_even(RC_MIN + clamp(value, 0.0, 1.0) * (RC_MAX - RC_MIN));
}

}  // namespace

TxCore::TxCore(double rate_hz_, int channels_, double max_throttle_, double max_angle_cmd_,
               double command_timeout_s_, int arm_channel_)
    : rate_hz(rate_hz_), period(1.0 / rate_hz_), channels(channels_),
      max_throttle(clamp(max_throttle_, 0.0, 1.0)), max_angle_cmd(clamp(max_angle_cmd_, 0.0, 1.0)),
      command_timeout_s(command_timeout_s_), arm_channel(arm_channel_) {
    if (channels < 5)
        throw ValueError("need at least 5 channels so AUX1 can carry ARM");
    if (arm_channel < 0 || arm_channel >= channels)
        throw ValueError("arm_channel outside the frame");
    rc_ = idle_frame();
}

std::vector<int> TxCore::idle_frame() const {
    std::vector<int> rc(channels, RC_MID);
    rc[IDX_THROTTLE] = RC_MIN;
    for (int i = IDX_AUX1; i < channels; ++i)
        rc[i] = AUX_LOW;
    return rc;
}

void TxCore::set_control(double now, double roll, double pitch, double yaw, double throttle,
                         const std::vector<std::pair<long, double>> &aux) {
    const int span = static_cast<int>(500 * max_angle_cmd);   // int(): toward zero
    std::vector<int> rc = rc_;
    rc[IDX_ROLL] = norm_to_us(roll, span);
    rc[IDX_PITCH] = norm_to_us(pitch, span);
    rc[IDX_YAW] = norm_to_us(yaw, span);
    rc[IDX_THROTTLE] = throttle_to_us(clamp(throttle, 0.0, max_throttle));
    const double thr_cmd = clamp(throttle, 0.0, max_throttle);
    for (const auto &kv : aux) {
        const long ch = IDX_AUX1 + kv.first - 1;
        if (ch == arm_channel)
            continue;                                          // AUX1 belongs to arm()/disarm()
        if (IDX_AUX1 <= ch && ch < channels) {
            const double v = clamp(kv.second, RC_MIN, RC_MAX);
            if (std::isnan(v))
                throw ValueError("cannot convert float NaN to integer");
            rc[ch] = static_cast<int>(v);                      // int(): toward zero
        }
    }
    rc_ = std::move(rc);
    last_stick_[0] = roll;
    last_stick_[1] = pitch;
    last_stick_[2] = yaw;
    last_stick_[3] = throttle;
    last_throttle_ = thr_cmd;
    last_command_at_ = now;
}

int TxCore::set_control_sane(double now, double roll, double pitch, double yaw, double throttle,
                             const std::vector<std::pair<long, double>> &aux) {
    double v[4] = {roll, pitch, yaw, throttle};
    int n = 0;
    for (int i = 0; i < 4; ++i)
        if (!std::isfinite(v[i])) {
            v[i] = last_stick_[i];
            ++n;
        }
    std::vector<std::pair<long, double>> ax;
    for (const auto &kv : aux)
        if (std::isfinite(kv.second))
            ax.push_back(kv);
        else
            ++n;                                               // a NaN aux channel keeps its last value
    nan_replaced += n;
    set_control(now, v[0], v[1], v[2], v[3], ax);
    return n;
}

void TxCore::arm(double now) {
    if (rc_[IDX_THROTTLE] > RC_MIN + 20)
        throw ArmRefused("refusing to arm: throttle is not at minimum");
    armed_request_ = true;
    last_command_at_ = now;
}

void TxCore::disarm() {
    armed_request_ = false;
    rc_[IDX_THROTTLE] = RC_MIN;
}

TxCore::Out TxCore::frame(double now) {
    // `self._last_command_at and now - self._last_command_at > self.command_timeout_s`
    const bool stale = last_command_at_ != 0.0 && now - last_command_at_ > command_timeout_s;
    if (stale && engaged()) {
        // 2026-11-18 (owner: nothing stops a flight): airborne, a silent controller repeats the
        // last valid frame -- sticks, throttle and ARM as they were. Never the idle frame, never
        // ARM low. The stall guard (below) is what levels the sticks; the pilot's switches and
        // the FC's own RX-loss failsafe are what stop a flight.
        ++timeouts;
        ++air_holds;
        if (level) {
            const double at = last_command_at_;                // still stale: every frame is levelled anew
            const std::array<double, 4> s = level(now);
            set_control(now, s[0], s[1], s[2], s[3]);
            last_command_at_ = at;
        }
    } else if (stale) {
        // Lost the controller on the ground. Neutralise but keep the link alive so the FC stays
        // disarmed under our command instead of failsafing.
        rc_ = idle_frame();
        armed_request_ = false;
        ++timeouts;
    }
    Out out{stale, rc_};
    out.rc[arm_channel] = armed_request_ ? AUX_HIGH : AUX_LOW;
    return out;
}

long TxCore::guard_start(double stall_s, double throttle) {
    guard_stall_s_ = stall_s;
    guard_throttle_ = throttle;
    guard_live_ = guard_open_;
    return ++guard_gen_;
}

void TxCore::guard_state(bool airborne, bool open) {
    guard_airborne_ = airborne;
    guard_open_ = open;
}

int TxCore::guard_tick(long gen, double now) {
    if (gen != guard_gen_ || !guard_live_ || !guard_open_) {
        if (gen == guard_gen_) guard_live_ = false;           // ended for good, as the thread returned
        return -1;
    }
    if (guard_airborne_ && now - tick_t_ > guard_stall_s_) {
        // the last commanded throttle (2026-11-18: not a descent); the configured one only when none was ever sent
        const std::array<double, 4> s =
            level ? level(now) : std::array<double, 4>{0.0, 0.0, 0.0, last_throttle_ > 0.0 ? last_throttle_ : guard_throttle_};
        set_control(now, s[0], s[1], s[2], s[3]);
        ++guard_stalls;
        return 1;
    }
    return 0;
}

}  // namespace fc_link
}  // namespace aigp
