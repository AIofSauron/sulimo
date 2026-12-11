// lockstep_fly -- the first-principles quadcopter (native/sim/plant.hpp) flown by a real Betaflight
// in lockstep (tools/betaflight/build_sitl.sh --lockstep): every plant step is one tick of
// Betaflight's 8 kHz gyro, Betaflight answers each with its motors, and the run goes as fast as the
// two can, the same every time. No ROS; a script or a recorded flight's sticks.
//
//   lockstep_fly [--script hover|steps|pad] [--replay STICKS.csv] [--out OUT.csv] [--trace TRACE.csv] [--start-alt-m H]
//                [--imu-out IMU.csv] [--seed N] [--current-scale K] [--hold] [--plant FILE] [--gyro-hz 8000]
//                [--gyro-noise X,Y,Z] [--acc-noise X,Y,Z] [--vib-acc-1x X,Y,Z] [--vib-acc-3x X,Y,Z]
//                [--vib-gyro-1x X,Y,Z] [--vib-gyro-3x X,Y,Z] [--anchors ANCHORS.csv]
//                [--crsf-hz 150] [--stick-delay-s 0] [--cell-v-rest V] [--rx-port 5767] [--msp-port 5762] [--host 127.0.0.1]
//
// Built by hand (no ROS), from the repository's root:
//
//   g++ -O2 -std=c++17 -I native -I native/common -idirafter native/third_party/eigen3 \
//       tools/betaflight/lockstep_fly.cpp native/sim/plant.cpp native/sim/rigid_body.cpp native/sim/rotor.cpp \
//       native/sim/motor.cpp native/sim/battery.cpp native/sim/aero.cpp native/sim/contact.cpp \
//       native/sim/sensors/imu.cpp native/sim/plant_file.cpp native/sim/quad_plant.cpp native/sim/bf_sitl.cpp \
//       native/control/control_core.cpp \
//       -o ~/bf_sitl/lockstep_fly
//
// The SITL runs beside it in the directory tools/betaflight/sitl_setup.py --lockstep configured. The
// timeline is the simulator's: the pilot's receiver over CRSF at --crsf-hz (sent before the tick it
// belongs to, which delivers it), MSP_ATTITUDE polled at 50 Hz and MSP_STATUS_EX at 5 Hz on another
// serial port (answered in a later tick), ARM at 6 s once the receiver has been valid a while, a
// recorded flight's sticks from 7 s (as sitl_fly; tools/betaflight/replay_sticks.py --lockstep).
// The output CSV, every 10 ms: the sticks, the plant's truth, Betaflight's MSP_ATTITUDE, the
// motor outputs, the rotor speeds, the pack, the vertical speed (NED). --trace: every tick's motor outputs and rotor speeds, to the
// last digit (two runs of one script must write the same file). Betaflight's gyro and accelerometer
// are native/sim/sensors/imu.hpp's (its defaults: the ICM-42688-P's datasheet noise, no vibration;
// --seed its draws; the plant file's sensor keys over them), its current meter reads the pack's
// current x --current-scale (the drone meter's calibration error; the plant file's by default). --imu-out: what the stack would read back, polled as its poller does
// (onboard/seqlib/link.py): MSP_RAW_IMU at 200 Hz, MSP_ANALOG at 2 Hz and MSP_RC at 5 Hz, on the simulator's clock.
// --script pad: 15 s on the pad, never armed (the IMU at rest: tools/sysid/fit_imu_noise). The IMU's
// densities (deg/s or m/s^2 per sqrt(Hz)) and vibration amplitudes (deg/s or m/s^2 at the hover's rotor
// speed) per axis, FRD, over imu.hpp's defaults. --plant: a plant file (tools/ros2/plant/gollum_plant.yaml; native/sim/plant_file.hpp) over the
// nominal parameters. --hold (with --start-alt-m): the plant held there, level and still at the hover's rotor speed,
// the whole run, so Betaflight's motor outputs are its throttle chain's for the stick (its PID has
// no attitude to correct): tools/sysid/fit_hover reads the chain off a throttle staircase.
// --stick-delay-s (with --replay): each row reaches the radio this much after its stamp, as the drone's
// FC got it after the stack logged it (its RC thread, the link; 0185: ~43 ms, cmd.csv against fc_rc.csv).
// --cell-v-rest: the pack's resting cell voltage at the start, over the plant file's (a replay starts
// from its own run's: replay_sticks.cell_v_rest).
// --anchors (with --replay): rows t, v_n, v_e, v_d, yaw_deg on the replay's clock; at each t the
// plant's velocity becomes the recorded one, turned into the plant's heading (its attitude, rates and
// rotors, and Betaflight, go on as they are): tools/sysid/score_horizon.py, threshold I.
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "sim/bf_sitl.hpp"
#include "sim/plant.hpp"
#include "sim/plant_file.hpp"
#include "sim/sensors/imu.hpp"

using aigp::sim::BetaflightSitl;
using aigp::sim::Plant;
using aigp::sim::PlantParams;
using Vec3 = Eigen::Vector3d;

namespace {

constexpr double RAD2DEG = 180.0 / 3.14159265358979323846;

class Msp {   // sitl_fly's: requests out, replies parsed as they come
   public:
    explicit Msp(int port) : port_(port) {}
    ~Msp() {
        if (fd_ >= 0) close(fd_);
    }
    bool ok() {
        if (fd_ >= 0) return true;
        fd_ = socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_port = htons(static_cast<uint16_t>(port_));
        inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
        if (connect(fd_, reinterpret_cast<sockaddr*>(&a), sizeof a) != 0) {
            close(fd_);
            fd_ = -1;
            return false;
        }
        const int one = 1;
        setsockopt(fd_, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        fcntl(fd_, F_SETFL, fcntl(fd_, F_GETFL, 0) | O_NONBLOCK);
        return true;
    }
    void request(uint8_t cmd) {
        if (!ok()) return;
        const uint8_t f[6] = {'$', 'M', '<', 0, cmd, static_cast<uint8_t>(0 ^ cmd)};
        const ssize_t n = send(fd_, f, sizeof f, MSG_NOSIGNAL);
        if (n < 0) {
            close(fd_);
            fd_ = -1;
        } else {
            sent_ += n;
        }
    }
    long sent() const { return sent_; }   // the bytes sent so far: the lockstep tick waits for them
    // every complete reply, once `total` bytes have come in all (the count the lockstep tick's answer
    // gives: what Betaflight sent on this port by then), waiting up to a second for them
    std::map<int, std::vector<uint8_t>> poll(long total) {
        std::map<int, std::vector<uint8_t>> out;
        if (fd_ < 0) return out;
        uint8_t b[512];
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(1);
        for (long k = 0;; ++k) {
            const ssize_t n = recv(fd_, b, sizeof b, 0);
            if (n > 0) {
                buf_.insert(buf_.end(), b, b + n);
                received_ += n;
            }
            if (received_ >= total || ((k & 1023) == 1023 && std::chrono::steady_clock::now() > until)) break;
        }
        for (;;) {
            size_t i = 0;
            while (i + 2 < buf_.size() && !(buf_[i] == '$' && buf_[i + 1] == 'M' && buf_[i + 2] == '>')) ++i;
            buf_.erase(buf_.begin(), buf_.begin() + static_cast<long>(i));
            if (buf_.size() < 6) break;
            const size_t len = buf_[3];
            if (buf_.size() < 6 + len) break;
            out[buf_[4]] = std::vector<uint8_t>(buf_.begin() + 5, buf_.begin() + 5 + static_cast<long>(len));
            buf_.erase(buf_.begin(), buf_.begin() + 6 + static_cast<long>(len));
        }
        return out;
    }

   private:
    int port_, fd_ = -1;
    long sent_ = 0, received_ = 0;
    std::vector<uint8_t> buf_;
};

int16_t s16(const std::vector<uint8_t>& p, size_t i) { return static_cast<int16_t>(p[i] | (p[i + 1] << 8)); }
uint32_t u32(const std::vector<uint8_t>& p, size_t i) {
    return p[i] | (p[i + 1] << 8) | (p[i + 2] << 16) | (static_cast<uint32_t>(p[i + 3]) << 24);
}

double rpm_bf(const Plant& q, size_t plant_index) { return q.omega()[plant_index] * 60.0 / (2.0 * 3.14159265358979323846); }

struct Stick {
    double t, roll, pitch, yaw, throttle;
};

// receiver order AETR + AUX: roll, pitch, throttle, yaw, AUX1 (ARM), ..., AUX5 (MSP OVERRIDE >= 1700; ANGLE all range)
std::vector<int> radio(const Stick& s, bool arm) {
    std::vector<int> r(16, 1000);
    r[0] = static_cast<int>(std::lround(1500 + 500 * s.roll));
    r[1] = static_cast<int>(std::lround(1500 + 500 * s.pitch));
    r[2] = static_cast<int>(std::lround(1000 + 1000 * s.throttle));
    r[3] = static_cast<int>(std::lround(1500 + 500 * s.yaw));
    r[4] = arm ? 1800 : 1000;
    return r;
}

}  // namespace

int main(int argc, char** argv) {
    std::map<std::string, std::string> a{{"--script", "steps"}, {"--rx-port", "5767"}, {"--msp-port", "5762"},
                                         {"--host", "127.0.0.1"}, {"--out", ""}, {"--replay", ""}, {"--start-alt-m", "0"},
                                         {"--gyro-hz", "8000"}, {"--trace", ""}, {"--imu-out", ""}, {"--seed", "1"},
                                         {"--current-scale", ""}, {"--hold", ""}, {"--plant", ""}, {"--gyro-noise", ""}, {"--acc-noise", ""},
                                         {"--vib-acc-1x", ""}, {"--vib-acc-3x", ""}, {"--vib-gyro-1x", ""}, {"--vib-gyro-3x", ""},
                                         {"--anchors", ""}, {"--crsf-hz", "150"}, {"--stick-delay-s", "0"},
                                         {"--cell-v-rest", ""}};
    for (int i = 1; i < argc; i += 2) {
        if (!a.count(argv[i])) {
            std::cerr << "lockstep_fly: unknown option " << argv[i] << "\n";
            return 2;
        }
        if (std::string(argv[i]) == "--hold") {   // a flag
            a[argv[i]] = "1";
            --i;
            continue;
        }
        if (i + 1 >= argc) {
            std::cerr << "lockstep_fly: " << argv[i] << " takes a value\n";
            return 2;
        }
        a[argv[i]] = argv[i + 1];
    }
    const bool hold = !a["--hold"].empty();
    PlantParams prm;                  // Gollum's nominal parameters (docs/architecture/simulator.md §6)
    aigp::sim::SensorParams sens;
    if (!a["--plant"].empty()) {
        std::string err;
        if (!aigp::sim::read_plant_file(a["--plant"], prm, err, &sens)) {
            std::cerr << "lockstep_fly: " << err << "\n";
            return 2;
        }
    }
    if (!a["--cell-v-rest"].empty()) prm.pack.cell_v_rest = std::stod(a["--cell-v-rest"]);
    Plant q(prm);
    aigp::sim::ImuParams ip = sens.imu;   // the plant file's sensors; the options below over them
    ip.seed = std::stoull(a["--seed"]);
    for (const auto& kv : std::vector<std::pair<const char*, Vec3*>>{{"--gyro-noise", &ip.gyro_noise_dps}, {"--acc-noise", &ip.acc_noise_mss},
                                                                    {"--vib-acc-1x", &ip.vib_acc_1x_mss}, {"--vib-acc-3x", &ip.vib_acc_3x_mss},
                                                                    {"--vib-gyro-1x", &ip.vib_gyro_1x_dps}, {"--vib-gyro-3x", &ip.vib_gyro_3x_dps}}) {
        if (a[kv.first].empty()) continue;
        std::stringstream vs(a[kv.first]);
        char c;
        Vec3& v = *kv.second;
        if (!(vs >> v.x() >> c >> v.y() >> c >> v.z())) {
            std::cerr << "lockstep_fly: " << kv.first << " takes X,Y,Z\n";
            return 2;
        }
    }
    aigp::sim::Imu imu(ip);
    const double current_scale = a["--current-scale"].empty() ? sens.current_scale : std::stod(a["--current-scale"]);
    q.reset(Vec3::Zero(), 0.0);

    // the stick that hovers this plant through Betaflight is not known in advance: the scripts climb
    // and hover on the stack's measured hover throttle, as the drone's hover law starts from
    const double hover = 0.215;
    std::vector<Stick> sticks;
    const double arm_at = 6.0;
    double end_at;
    if (!a["--replay"].empty()) {
        std::ifstream f(a["--replay"]);
        std::string line;
        std::getline(f, line);
        const double t_pre = 7.0;     // replay_sticks.py T_PRE
        while (std::getline(f, line)) {
            std::stringstream ss(line);
            Stick s{};
            char c;
            ss >> s.t >> c >> s.roll >> c >> s.pitch >> c >> s.yaw >> c >> s.throttle;
            s.t += t_pre + std::stod(a["--stick-delay-s"]);   // the stack logs a command before its RC thread sends it
            sticks.push_back(s);
        }
        if (sticks.empty()) {
            std::cerr << "lockstep_fly: " << a["--replay"] << " has no rows\n";
            return 2;
        }
        sticks.insert(sticks.begin(), Stick{0.0, 0.0, 0.0, 0.0, 0.0});
        end_at = sticks.back().t + 1.0;
    } else if (a["--script"] == "pad") {
        sticks = {{0.0, 0, 0, 0, 0}};
        end_at = 15.0;
    } else if (a["--script"] == "hover" || a["--script"] == "steps") {
        const double T = 7.0;
        sticks = {{0.0, 0, 0, 0, 0}, {T, 0, 0, 0, hover + 0.08}, {T + 1.5, 0, 0, 0, hover}};
        if (a["--script"] == "steps")
            sticks.insert(sticks.end(), {{T + 5, 0.2, 0, 0, hover}, {T + 6, 0, 0, 0, hover}, {T + 8, 0, 0.2, 0, hover},
                                         {T + 9, 0, 0, 0, hover}, {T + 11, 0, 0, 0.3, hover}, {T + 12, 0, 0, 0, hover},
                                         {T + 14, 0, 0, 0, hover - 0.05}});
        end_at = T + (a["--script"] == "steps" ? 17.0 : 8.0);
    } else {
        std::cerr << "lockstep_fly: --script hover|steps|pad\n";
        return 2;
    }

    // --anchors (with --replay): t, v_n, v_e, v_d, yaw_deg on the replay's clock; at each t the plant's
    // velocity is set to the recorded one, turned from the recorded heading into the plant's
    struct Anchor {
        double t, vn, ve, vd, yaw_deg;
    };
    std::vector<Anchor> anchors;
    if (!a["--anchors"].empty()) {
        std::ifstream f(a["--anchors"]);
        std::string line;
        std::getline(f, line);
        while (std::getline(f, line)) {
            std::stringstream ss(line);
            Anchor k{};
            char c;
            if (ss >> k.t >> c >> k.vn >> c >> k.ve >> c >> k.vd >> c >> k.yaw_deg) anchors.push_back({k.t + 7.0, k.vn, k.ve, k.vd, k.yaw_deg});
        }
        if (anchors.empty() || a["--replay"].empty()) {
            std::cerr << "lockstep_fly: --anchors takes rows t,vn,ve,vd,yaw_deg and needs --replay\n";
            return 2;
        }
    }
    size_t ai = 0;
    const double start_alt = std::stod(a["--start-alt-m"]);
    const double t_release = a["--replay"].empty() ? arm_at + 1.0 : sticks[1].t;
    const int gyro_hz = std::stoi(a["--gyro-hz"]);
    const double dt = 1.0 / gyro_hz;
    const long crsf_every = std::lround(gyro_hz / std::stod(a["--crsf-hz"])), att_every = gyro_hz / 50, status_every = gyro_hz / 5;
    BetaflightSitl sitl(a["--host"], 9003, 9002, std::stoi(a["--rx-port"]));
    const int msp_port = std::stoi(a["--msp-port"]);
    Msp msp(msp_port);
    // the SITL boots on the real clock: wait for its serial ports before the first packet, sending
    // nothing until the clock is the packets' (a byte handled in real time would make no two runs alike)
    for (int k = 0; k < 100 && !(sitl.connect_radio() && msp.ok()); ++k)
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    if (!sitl.radio_connected() || !msp.ok()) {
        std::cerr << "lockstep_fly: the SITL's serial ports did not answer (is it running, configured --lockstep?)\n";
        return 1;
    }
    // ...and for its boot to finish on that clock: the gyro calibrated (MSP_STATUS_EX's arming flags
    // without CALIBRATING). Measured: a run started while the machine was busy began lockstep
    // mid-calibration, and its first throttle step came out 3 PWM steps away from every other run's.
    // A status request changes nothing in the flight
    bool calibrated = false;
    for (int k = 0; k < 100 && !calibrated; ++k) {
        msp.request(150);
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        for (const auto& kv : msp.poll(0)) {
            const std::vector<uint8_t>& p = kv.second;
            if (kv.first != 150 || p.size() < 16 || p.size() < 16u + p[15] + 5u) continue;
            calibrated = !(u32(p, 16 + p[15] + 1) & (1u << 12));   // ARMING_DISABLED_CALIBRATING
        }
    }
    if (!calibrated) {
        std::cerr << "lockstep_fly: the SITL's gyro never finished calibrating\n";
        return 1;
    }
    std::FILE* out = a["--out"].empty() ? nullptr : std::fopen(a["--out"].c_str(), "w");
    if (out)
        std::fprintf(out, "t,roll_s,pitch_s,yaw_s,thr_s,armed,z,roll,pitch,yaw,bf_roll,bf_pitch,bf_yaw,o_fr,o_rr,o_rl,o_fl,"
                          "w_fr,w_rr,w_rl,w_fl,volts,amps,vd,p_dps,q_dps,r_dps\n");

    std::FILE* trace = a["--trace"].empty() ? nullptr : std::fopen(a["--trace"].c_str(), "w");
    std::FILE* imu_out = a["--imu-out"].empty() ? nullptr : std::fopen(a["--imu-out"].c_str(), "w");
    if (imu_out) std::fprintf(imu_out, "t,stream,v0,v1,v2,v3,v4,v5\n");
    const long imu_every = gyro_hz / 200, analog_every = gyro_hz / 2, rc_every = gyro_hz / 5;
    std::array<double, 4> motors{};
    double bf_att[3] = {NAN, NAN, NAN};
    bool bf_armed = false;
    size_t si = 0;
    long missed = 0;
    const auto wall0 = std::chrono::steady_clock::now();
    long step = 0;
    for (double t = 0.0; t < end_at; t = ++step * dt) {
        while (si + 1 < sticks.size() && sticks[si + 1].t <= t) ++si;
        const Stick& s = sticks[si];
        const bool arm = a["--script"] != "pad" && t >= arm_at && t < end_at - 0.5;
        if (start_alt > 0.0 && (hold || t < t_release)) q.reset(Vec3(0.0, 0.0, -start_alt), 0.0, true);
        if (ai < anchors.size() && t >= anchors[ai].t) {
            const Anchor& k = anchors[ai++];
            aigp::sim::BodyState b = q.body();
            const double turn = q.rpy().z() - k.yaw_deg / RAD2DEG;
            b.v = Eigen::AngleAxisd(turn, Vec3::UnitZ()) * Vec3(k.vn, k.ve, k.vd);
            q.set_state(b, q.omega(), motors, bf_armed);
        }
        // this tick's radio and requests go before its state packet: the tick delivers them
        if (step % crsf_every == 0) sitl.send_rc(radio(s, arm));
        if (step % att_every == 0) msp.request(108);
        if (step % status_every == 5) msp.request(150);
        if (step % (gyro_hz * 2) == 9) msp.request(139);   // MSP_MOTOR_TELEMETRY: the rpm Betaflight decoded
        if (imu_out && step % imu_every == 3) msp.request(102);       // MSP_RAW_IMU
        if (imu_out && step % analog_every == 11) msp.request(110);   // MSP_ANALOG
        if (imu_out && step % rc_every == 17) msp.request(105);       // MSP_RC
        std::array<double, 8> sent{};
        sent[msp_port - 5761] = msp.sent();           // UART n listens on 5760 + n; the radio's are counted by sitl
        std::array<double, 8> by_sitl{};
        const aigp::sim::ImuSample is = imu.step(dt, q.specific_force_body(), q.body().w, q.omega());
        if (!sitl.exchange(aigp::sim::fdm_of(q, t, is, current_scale), sent, motors, by_sitl)) ++missed;
        q.step(dt, motors, bf_armed);
        if (trace)
            std::fprintf(trace, "%ld %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %d\n", step, motors[0], motors[1], motors[2],
                         motors[3], q.omega()[0], q.omega()[1], q.omega()[2], q.omega()[3], bf_armed ? 1 : 0);
        for (const auto& kv : msp.poll(std::lround(by_sitl[msp_port - 5761]))) {
            if (kv.first == 108 && kv.second.size() >= 6) {
                bf_att[0] = s16(kv.second, 0) / 10.0, bf_att[1] = s16(kv.second, 2) / 10.0, bf_att[2] = s16(kv.second, 4);
            } else if (kv.first == 150 && kv.second.size() >= 10) {
                bf_armed = u32(kv.second, 6) & 1u;
            } else if (kv.first == 102 && kv.second.size() >= 12 && imu_out) {   // acc xyz, gyro xyz: counts
                const std::vector<uint8_t>& p = kv.second;
                std::fprintf(imu_out, "%.5f,imu,%d,%d,%d,%d,%d,%d\n", t, s16(p, 0), s16(p, 2), s16(p, 4), s16(p, 6), s16(p, 8),
                             s16(p, 10));
            } else if (kv.first == 110 && kv.second.size() >= 9 && imu_out) {    // vbat, mAh, rssi, amperage (0.01 A), voltage (0.01 V)
                const std::vector<uint8_t>& p = kv.second;
                std::fprintf(imu_out, "%.5f,analog,%.2f,%.2f,%d,0,0,0\n", t, (p[7] | (p[8] << 8)) / 100.0, s16(p, 5) / 100.0,
                             p[1] | (p[2] << 8));
            } else if (kv.first == 105 && kv.second.size() >= 12 && imu_out) {   // the first six channels, us
                const std::vector<uint8_t>& p = kv.second;
                std::fprintf(imu_out, "%.5f,rc,%d,%d,%d,%d,%d,%d\n", t, p[0] | (p[1] << 8), p[2] | (p[3] << 8), p[4] | (p[5] << 8),
                             p[6] | (p[7] << 8), p[8] | (p[9] << 8), p[10] | (p[11] << 8));
            } else if (kv.first == 139 && !kv.second.empty()) {
                // per motor (msp.c): rpm u32, invalid % u16, temperature u8, voltage, current, consumption u16: 13 bytes
                const std::vector<uint8_t>& p = kv.second;
                std::printf("  t %5.2f Betaflight's telemetry rpm:", t);
                for (size_t m = 0, i = 1; m < p[0] && i + 4 <= p.size(); ++m, i += 13) std::printf(" %u", u32(p, i));
                std::printf("  (the plant's, its motors 1-4: %.0f %.0f %.0f %.0f)\n", rpm_bf(q, 1), rpm_bf(q, 0), rpm_bf(q, 2),
                            rpm_bf(q, 3));
            }
        }
        if (out && step % (gyro_hz / 100) == 0) {
            const Vec3 e = q.rpy() * RAD2DEG;
            const auto& w = q.omega();
            const Eigen::Vector3d wb = q.body().w * (180.0 / M_PI);   // the body rates, FRD, deg/s
            std::fprintf(out, "%.4f,%.3f,%.3f,%.3f,%.3f,%d,%.4f,%.3f,%.3f,%.3f,%.1f,%.1f,%.0f,%.4f,%.4f,%.4f,%.4f,%.1f,%.1f,%.1f,%.1f,%.3f,%.2f,%.4f,%.2f,%.2f,%.2f\n",
                         t, s.roll, s.pitch, s.yaw, s.throttle, bf_armed ? 1 : 0, -q.body().p.z(), e.x(), e.y(), e.z(), bf_att[0],
                         bf_att[1], bf_att[2], motors[0], motors[1], motors[2], motors[3], w[0], w[1], w[2], w[3], q.voltage(),
                         q.current(), q.body().v.z(), wb.x(), wb.y(), wb.z());
        }
        if (step % (gyro_hz * 2) == 0) {
            const Vec3 e = q.rpy() * RAD2DEG;
            std::printf("t %5.1f thr %.3f %s z %6.2f rpy %6.1f %6.1f %6.1f msp %6.1f %6.1f motors %.3f %.3f %.3f %.3f %.0f rpm %.2f V %.1f A\n",
                        t, s.throttle, bf_armed ? "ARMED" : "-----", -q.body().p.z(), e.x(), e.y(), e.z(), bf_att[0], -bf_att[1],
                        motors[0], motors[1], motors[2], motors[3], q.omega()[0] * 60 / (2 * 3.14159265358979323846),
                        q.voltage(), q.current());
            std::fflush(stdout);
        }
        if (q.struck()) {
            std::printf("strike: %s\n", q.strike().c_str());
            break;
        }
    }
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
    std::printf("lockstep_fly: %.1f s simulated in %.1f s (%.1fx real time), %ld ticks at %d Hz, %ld unanswered\n",
                step * dt, wall, step * dt / wall, step, gyro_hz, missed);
    if (out) std::fclose(out);
    if (trace) std::fclose(trace);
    if (imu_out) std::fclose(imu_out);
    return missed ? 1 : 0;
}
