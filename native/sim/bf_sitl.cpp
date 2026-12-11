// The link to a real Betaflight (SITL): see bf_sitl.hpp.
#include "sim/bf_sitl.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace aigp {
namespace sim {

namespace {

double mono() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

sockaddr_in addr_of(const std::string& host, int port) {
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(static_cast<uint16_t>(port));
    if (inet_pton(AF_INET, host.c_str(), &a.sin_addr) != 1) throw std::runtime_error("bf_sitl: bad address " + host);
    return a;
}

void nonblocking(int fd) { fcntl(fd, F_SETFL, fcntl(fd, F_GETFL, 0) | O_NONBLOCK); }

uint8_t crc8_d5(const uint8_t* p, size_t n) {
    uint8_t crc = 0;
    for (size_t i = 0; i < n; ++i) {
        crc ^= p[i];
        for (int b = 0; b < 8; ++b) crc = static_cast<uint8_t>((crc & 0x80) ? (crc << 1) ^ 0xD5 : crc << 1);
    }
    return crc;
}

}  // namespace

namespace {

// rotor_rpm in the plant's order (FR RR RL FL); the packet takes Betaflight's (1 RR, 2 FR, 3 RL, 4 FL)
FdmPacket fdm_from(double t, const Vec3& w, const Vec3& f, const Vec3& v, const Vec3& pos, const Eigen::Quaterniond& o,
                   double volts, double amps, const std::array<double, 4>& rotor_rpm) {
    FdmPacket p{};
    p.timestamp = t;
    for (int k = 0; k < 3; ++k) {
        p.imu_angular_velocity_rpy[k] = w(k);
        p.imu_linear_acceleration_xyz[k] = f(k);
        p.velocity_xyz[k] = v(k);
        p.position_xyz[k] = pos(k);
    }
    // target.c updateState takes the gyro as (x, -y, -z) and the accelerometer as (-x, -y, -z) into
    // its own frame (x forward, y left, z up): FRD rates come out right, but an FRD specific force
    // would come out with its forward component reversed. So the forward component goes negated.
    // Measured: unnegated, a static 20 deg nose-up read +20 on MSP_ATTITUDE (nose-down +), the gyro
    // and accelerometer disagreed in flight (pitch steps read 10.3 of 12.5 deg) and a steady 1.5 deg
    // pitch bias in forward flight drifted the stack's height into gate 2's top bar.
    p.imu_linear_acceleration_xyz[0] = -f.x();
    p.imu_orientation_quat[0] = o.w(), p.imu_orientation_quat[1] = o.x();
    p.imu_orientation_quat[2] = o.y(), p.imu_orientation_quat[3] = o.z();
    p.battery_voltage = volts;
    p.battery_current = amps;
    p.motor_rpm[0] = rotor_rpm[1], p.motor_rpm[1] = rotor_rpm[0], p.motor_rpm[2] = rotor_rpm[2], p.motor_rpm[3] = rotor_rpm[3];
    return p;
}

}  // namespace

FdmPacket fdm_of(const QuadPlant& q, double t, double current_scale) {
    return fdm_from(t, q.w(), q.specific_force_body(), q.v(), q.p(), q.q(), q.voltage(), q.current() * current_scale, {0, 0, 0, 0});
}

namespace {
std::array<double, 4> rpm_of(const Plant& q) {
    std::array<double, 4> r;
    for (size_t m = 0; m < 4; ++m) r[m] = q.omega()[m] * 60.0 / (2.0 * 3.14159265358979323846);
    return r;
}
}  // namespace

FdmPacket fdm_of(const Plant& q, double t, double current_scale) {
    const BodyState& s = q.body();
    return fdm_from(t, s.w, q.specific_force_body(), s.v, s.p, s.q, q.voltage(), q.current() * current_scale, rpm_of(q));
}

FdmPacket fdm_of(const Plant& q, double t, const ImuSample& imu, double current_scale) {
    const BodyState& s = q.body();
    return fdm_from(t, imu.gyro_rads, imu.acc_mss, s.v, s.p, s.q, q.voltage(), q.current() * current_scale, rpm_of(q));
}

std::vector<uint8_t> crsf_rc_frame(const std::vector<int>& us) {
    // 16 channels x 11 bits = 22 bytes, little-endian bit packing (rx/crsf.c crsfChannelData_t)
    uint8_t payload[22] = {0};
    unsigned bit = 0;
    for (size_t ch = 0; ch < 16; ++ch) {
        const int u = ch < us.size() ? us[ch] : 1500;
        const long ticks = std::lround(std::min(std::max((u - 881) / 0.62477120195241, 0.0), 2047.0));
        for (int b = 0; b < 11; ++b, ++bit)
            if (ticks & (1L << b)) payload[bit / 8] |= static_cast<uint8_t>(1u << (bit % 8));
    }
    std::vector<uint8_t> f;
    f.reserve(26);
    f.push_back(0xC8);                          // to the flight controller
    f.push_back(24);                            // type + payload + crc
    f.push_back(0x16);                          // RC_CHANNELS_PACKED
    f.insert(f.end(), payload, payload + 22);
    f.push_back(crc8_d5(f.data() + 2, 23));
    return f;
}

BetaflightSitl::BetaflightSitl(const std::string& host, int state_port, int motor_port, int rx_port)
    : host_(host), state_port_(state_port), rx_port_(rx_port) {
    state_fd_ = socket(AF_INET, SOCK_DGRAM, 0);
    motor_fd_ = socket(AF_INET, SOCK_DGRAM, 0);
    if (state_fd_ < 0 || motor_fd_ < 0) throw std::runtime_error("bf_sitl: socket: " + std::string(std::strerror(errno)));
    const int one = 1;
    setsockopt(motor_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    sockaddr_in a = addr_of("127.0.0.1", motor_port);
    a.sin_addr.s_addr = htonl(INADDR_ANY);
    if (bind(motor_fd_, reinterpret_cast<sockaddr*>(&a), sizeof a) != 0)
        throw std::runtime_error("bf_sitl: bind UDP " + std::to_string(motor_port) + ": " + std::strerror(errno));
    nonblocking(motor_fd_);
}

BetaflightSitl::~BetaflightSitl() {
    for (int fd : {state_fd_, motor_fd_, rx_fd_})
        if (fd >= 0) close(fd);
}

void BetaflightSitl::send_state(const QuadPlant& q, double t) { send_fdm(fdm_of(q, t)); }

void BetaflightSitl::send_fdm(const FdmPacket& p) {
    const sockaddr_in a = addr_of(host_, state_port_);
    if (sendto(state_fd_, &p, sizeof p, 0, reinterpret_cast<const sockaddr*>(&a), sizeof a) == static_cast<ssize_t>(sizeof p))
        ++packets_out_;
}

namespace {
// target.c pwmCompleteMotorUpdate: motor_speed[3] = Betaflight's motor 1 (rear right), [0] = 2
// (front right), [1] = 3 (rear left), [2] = 4 (front left)
std::array<double, 4> plant_order(const ServoPacket& s) {
    return {s.motor_speed[0], s.motor_speed[3], s.motor_speed[1], s.motor_speed[2]};
}
}  // namespace

bool BetaflightSitl::motors(std::array<double, 4>& out) {
    ServoPacket s{};
    bool got = false;
    for (;;) {
        const ssize_t n = recv(motor_fd_, &s, sizeof s, 0);
        if (n != static_cast<ssize_t>(sizeof s)) break;
        ++packets_in_;
        out = plant_order(s);
        got = true;
    }
    return got;
}

bool BetaflightSitl::exchange(const FdmPacket& p, std::array<double, 8> serial_bytes, std::array<double, 4>& out,
                              std::array<double, 8>& sent_by_sitl, double timeout_s) {
    LockstepServo s{};
    while (recv(motor_fd_, &s, sizeof s, 0) > 0) {
    }   // a stale answer (a tick that timed out) is not this one's
    LockstepPacket lp{};
    lp.fdm = p;
    if (rx_port_ > 5760 && rx_port_ <= 5768) serial_bytes[rx_port_ - 5761] += rx_bytes_;   // UART n listens on 5760 + n
    for (size_t k = 0; k < 8; ++k) lp.serial_bytes[k] = serial_bytes[k];
    const sockaddr_in a = addr_of(host_, state_port_);
    if (sendto(state_fd_, &lp, sizeof lp, 0, reinterpret_cast<const sockaddr*>(&a), sizeof a) != static_cast<ssize_t>(sizeof lp))
        return false;
    ++packets_out_;
    // the answer comes in microseconds: spin for it (a wake-up from poll costs more than the tick)
    const double until = mono() + timeout_s;
    for (long k = 0; recv(motor_fd_, &s, sizeof s, 0) != static_cast<ssize_t>(sizeof s); ++k)
        if ((k & 1023) == 1023 && mono() > until) return false;
    ++packets_in_;
    out = {s.motor_speed[0], s.motor_speed[3], s.motor_speed[1], s.motor_speed[2]};   // plant_order's
    for (size_t k = 0; k < 8; ++k) sent_by_sitl[k] = s.serial_bytes[k];
    return true;
}

bool BetaflightSitl::connect_rx() {
    if (rx_port_ <= 0) return false;
    if (rx_fd_ >= 0) return true;
    const double now = mono();
    if (now < next_connect_) return false;
    next_connect_ = now + 0.5;
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return false;
    const sockaddr_in a = addr_of(host_, rx_port_);
    if (connect(fd, reinterpret_cast<const sockaddr*>(&a), sizeof a) != 0) {
        close(fd);
        return false;
    }
    const int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    nonblocking(fd);
    rx_fd_ = fd;
    return true;
}

bool BetaflightSitl::send_rc(const std::vector<int>& us) {
    if (!connect_rx()) return false;
    // the SITL echoes nothing on a receiver port; drain it anyway so its buffer never fills
    uint8_t sink[256];
    while (recv(rx_fd_, sink, sizeof sink, 0) > 0) {
    }
    const std::vector<uint8_t> f = crsf_rc_frame(us);
    const ssize_t n = send(rx_fd_, f.data(), f.size(), MSG_NOSIGNAL);
    if (n > 0) rx_bytes_ += n;
    if (n != static_cast<ssize_t>(f.size())) {
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) return true;   // a frame dropped, as on a radio
        close(rx_fd_);
        rx_fd_ = -1;
        return false;
    }
    return true;
}

SitlSerial::~SitlSerial() {
    if (fd_ >= 0) close(fd_);
}

bool SitlSerial::connect() {
    if (fd_ >= 0) return true;
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return false;
    const sockaddr_in a = addr_of(host_, port_);
    if (::connect(fd, reinterpret_cast<const sockaddr*>(&a), sizeof a) != 0) {
        close(fd);
        return false;
    }
    const int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    nonblocking(fd);
    fd_ = fd;
    return true;
}

bool SitlSerial::send(const std::vector<uint8_t>& b) {
    if (fd_ < 0) return false;
    const ssize_t n = ::send(fd_, b.data(), b.size(), MSG_NOSIGNAL);
    if (n > 0) sent_ += n;
    return n == static_cast<ssize_t>(b.size());
}

std::vector<uint8_t> SitlSerial::read(long total, double timeout_s) {
    std::vector<uint8_t> out;
    if (fd_ < 0) return out;
    uint8_t b[512];
    const double until = mono() + timeout_s;
    for (long k = 0;; ++k) {
        const ssize_t n = recv(fd_, b, sizeof b, 0);
        if (n > 0) {
            out.insert(out.end(), b, b + n);
            received_ += n;
            continue;
        }
        if (received_ >= total || ((k & 1023) == 1023 && mono() > until)) break;
    }
    return out;
}

}  // namespace sim
}  // namespace aigp
