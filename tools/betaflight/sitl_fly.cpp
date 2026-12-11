// sitl_fly -- the simulator's quadcopter flown by a real Betaflight (its SITL build), without ROS:
// the check that the link (native/sim/bf_sitl.hpp) is right before the graph uses it, and a stick
// replay against a recorded flight.
//
//   sitl_fly --bundle B.json [--script hover|steps] [--replay STICKS.csv] [--out OUT.csv]
//            [--start-alt-m H] [--rx-port 5767] [--msp-port 5762] [--host 127.0.0.1]
//
// Built by hand (no ROS), from the repository's root:
//
//   g++ -O2 -std=c++17 -I native -I native/common -idirafter native/third_party/eigen3 \
//       tools/betaflight/sitl_fly.cpp native/sim/quad_plant.cpp native/sim/contact.cpp native/sim/bf_sitl.cpp \
//       native/sim/plant.cpp native/sim/rigid_body.cpp native/sim/rotor.cpp native/sim/motor.cpp \
//       native/sim/battery.cpp native/sim/aero.cpp native/control/control_core.cpp -lyaml-cpp -lpthread -o ~/bf_sitl/sitl_fly
//
// The SITL runs beside it, started in the directory tools/betaflight/sitl_setup.py configured
// (eeprom.bin). This program, in real time at 1 kHz: steps the plant (the bundle's sim.plant, as
// sim_node builds it) on the SITL's motor outputs, sends it the plant's IMU and pose, plays the
// pilot's receiver over CRSF (the sticks of the script, or of the replay), and polls Betaflight
// over MSP on another serial port for its arming flags and its own attitude (MSP_ATTITUDE, what
// the stack fuses). Beside it, on the same sticks, the same plant flown by the hand-written FC
// (QuadPlant::step, "model"), so the two FCs can be compared.
//
// --replay: a CSV of t,roll,pitch,yaw,throttle (s; sticks -1..1, throttle 0..1, the stack's units)
// held from each row to the next, with ARM and ANGLE on and override off. The output CSV, every
// 10 ms: the sticks, the truth of each plant, Betaflight's MSP_ATTITUDE, the motor outputs.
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

#include <yaml-cpp/yaml.h>

#include "sim/bf_sitl.hpp"
#include "sim/quad_plant.hpp"

using namespace aigp::sim;

namespace {

const double RAD2DEG = 180.0 / 3.141592653589793;

double num(const YAML::Node& n, const char* k) { return n[k].as<double>(); }

Airframe airframe_of(const YAML::Node& a) {     // sim_node.cpp's, field for field
    Airframe af;
    af.mass_kg = num(a, "mass_kg"), af.arm_m = num(a, "arm_m");
    af.ixx = num(a, "ixx"), af.iyy = num(a, "iyy"), af.izz = num(a, "izz");
    af.yaw_torque_m = num(a, "yaw_torque_m"), af.rot_damping = num(a, "rot_damping");
    af.twr = num(a, "twr"), af.radius_m = num(a, "radius_m");
    af.hover_throttle = num(a, "hover_throttle"), af.thrust_exp = num(a, "thrust_exp");
    af.v_ref = num(a, "v_ref"), af.v_exp = num(a, "v_exp"), af.motor_tau_s = num(a, "motor_tau_s");
    af.drag_kq = num(a, "drag_kq"), af.drag_dz = num(a, "drag_dz");
    af.cells = a["cells"].as<int>();
    af.cell_v_rest = num(a, "cell_v_rest"), af.cell_v_empty = num(a, "cell_v_empty");
    af.r_int = num(a, "r_int"), af.i_hover = num(a, "i_hover"), af.i_idle = num(a, "i_idle");
    af.capacity_ah = num(a, "capacity_ah");
    return af;
}

Betaflight betaflight_of(const YAML::Node& f) {
    Betaflight fc;
    fc.level_limit_deg = num(f, "level_limit_deg"), fc.level_strength = num(f, "level_strength");
    for (size_t k = 0; k < 3; ++k) {
        fc.p[k] = f["p"][k].as<double>();
        fc.i[k] = f["i"][k].as<double>();
        fc.d[k] = f["d"][k].as<double>();
    }
    fc.min_check = num(f, "min_check"), fc.idle = num(f, "idle");
    fc.yaw_rc_rate = num(f, "yaw_rc_rate"), fc.yaw_srate = num(f, "yaw_srate"), fc.yaw_expo = num(f, "yaw_expo");
    return fc;
}

// A minimal MSP v1 client on one of the SITL's serial ports (TCP)
class Msp {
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
        if (send(fd_, f, sizeof f, MSG_NOSIGNAL) < 0) {
            close(fd_);
            fd_ = -1;
        }
    }
    // every complete reply since the last call: cmd -> payload (the newest)
    std::map<int, std::vector<uint8_t>> poll() {
        std::map<int, std::vector<uint8_t>> out;
        if (fd_ < 0) return out;
        uint8_t b[512];
        ssize_t n;
        while ((n = recv(fd_, b, sizeof b, 0)) > 0) buf_.insert(buf_.end(), b, b + n);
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
    std::vector<uint8_t> buf_;
};

int16_t s16(const std::vector<uint8_t>& p, size_t i) { return static_cast<int16_t>(p[i] | (p[i + 1] << 8)); }
uint32_t u32(const std::vector<uint8_t>& p, size_t i) {
    return p[i] | (p[i + 1] << 8) | (p[i + 2] << 16) | (static_cast<uint32_t>(p[i + 3]) << 24);
}

std::string arming_flags(uint32_t f) {
    static const char* names[] = {"NO_GYRO", "FAILSAFE", "RX_FAILSAFE", "BAD_RX_RECOVERY", "BOXFAILSAFE", "RUNAWAY_TAKEOFF",
                                  "CRASH_DETECTED", "THROTTLE", "ANGLE", "BOOT_GRACE_TIME", "NOPREARM", "LOAD", "CALIBRATING",
                                  "CLI", "CMS_MENU", "BST", "MSP", "PARALYZE", "GPS", "RESC", "RPMFILTER", "REBOOT_REQUIRED",
                                  "DSHOT_BITBANG", "ACC_CALIBRATION", "MOTOR_PROTOCOL", "ARM_SWITCH"};
    std::string s;
    for (int b = 0; b < 26; ++b)
        if (f & (1u << b)) s += std::string(s.empty() ? "" : " ") + names[b];
    return s.empty() ? "none" : s;
}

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
    r[8] = 1000;
    return r;
}

}  // namespace

int main(int argc, char** argv) {
    std::map<std::string, std::string> a{{"--script", "steps"}, {"--rx-port", "5767"}, {"--msp-port", "5762"},
                                         {"--host", "127.0.0.1"}, {"--out", ""}, {"--replay", ""}, {"--bundle", ""},
                                         {"--start-alt-m", "0"}};
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!a.count(argv[i])) {
            std::cerr << "sitl_fly: unknown option " << argv[i] << "\n";
            return 2;
        }
        a[argv[i]] = argv[i + 1];
    }
    if (a["--bundle"].empty()) {
        std::cerr << "sitl_fly: --bundle B.json (tools/ros2/bundle.py --drone ...)\n";
        return 2;
    }
    const YAML::Node pl = YAML::LoadFile(a["--bundle"])["sim"]["plant"];
    const Airframe af = airframe_of(pl["airframe"]);
    const Betaflight fc = betaflight_of(pl["fc"]);
    QuadPlant bf(af, fc), model(af, fc);
    const YAML::Node ch = pl["sitl_chain"];
    bf.set_sitl_chain(num(ch, "thr_mid"), num(ch, "thr_expo"), num(ch, "thrust_linear"));
    bf.reset(Vec3::Zero(), 0.0);
    model.reset(Vec3::Zero(), 0.0);

    // the sticks: a script, or a recorded flight's
    std::vector<Stick> sticks;
    // ARM once Betaflight has had valid receiver frames for a while: it holds its failsafe values
    // for the first ~3 s of frames, and a switch already high then is refused (BAD_RX_RECOVERY,
    // ARM_SWITCH) until it is toggled -- the drone's own rule
    const double arm_at = 6.0;
    double end_at;
    const double hover = af.hover_throttle;
    if (!a["--replay"].empty()) {
        std::ifstream f(a["--replay"]);
        std::string line;
        std::getline(f, line);                       // header
        const double t_pre = 7.0;                    // boot, valid RX, arm, spool before the recording's first row
        while (std::getline(f, line)) {
            std::stringstream ss(line);
            Stick s{};
            char c;
            ss >> s.t >> c >> s.roll >> c >> s.pitch >> c >> s.yaw >> c >> s.throttle;
            s.t += t_pre;
            sticks.push_back(s);
        }
        if (sticks.empty()) {
            std::cerr << "sitl_fly: " << a["--replay"] << " has no rows\n";
            return 2;
        }
        sticks.insert(sticks.begin(), Stick{0.0, 0.0, 0.0, 0.0, 0.0});
        end_at = sticks.back().t + 1.0;
    } else if (a["--script"] == "hover" || a["--script"] == "steps") {
        const double T = 7.0;                        // the climb, a second after ARM
        sticks = {{0.0, 0, 0, 0, 0}, {T, 0, 0, 0, hover + 0.08}, {T + 1.5, 0, 0, 0, hover}};
        if (a["--script"] == "steps")
            sticks.insert(sticks.end(), {{T + 5, 0.2, 0, 0, hover}, {T + 6, 0, 0, 0, hover}, {T + 8, 0, 0.2, 0, hover},
                                         {T + 9, 0, 0, 0, hover}, {T + 11, 0, 0, 0.3, hover}, {T + 12, 0, 0, 0, hover},
                                         {T + 14, 0, 0, 0, hover - 0.05}});
        end_at = T + (a["--script"] == "steps" ? 17.0 : 8.0);
    } else {
        std::cerr << "sitl_fly: --script hover|steps\n";
        return 2;
    }

    const double start_alt = std::stod(a["--start-alt-m"]);
    const double t_release = a["--replay"].empty() ? arm_at + 1.0 : sticks[1].t;   // the replay's first row
    BetaflightSitl sitl(a["--host"], 9003, 9002, std::stoi(a["--rx-port"]));
    Msp msp(std::stoi(a["--msp-port"]));
    std::FILE* out = a["--out"].empty() ? nullptr : std::fopen(a["--out"].c_str(), "w");
    if (out)
        std::fprintf(out, "t,roll_s,pitch_s,yaw_s,thr_s,armed,z,roll,pitch,yaw,bf_roll,bf_pitch,bf_yaw,m_z,m_roll,m_pitch,m_yaw,"
                          "o_fr,o_rr,o_rl,o_fl\n");

    std::array<double, 4> motors{};
    double bf_att[3] = {NAN, NAN, NAN};
    uint32_t arm_flags = 0xFFFFFFFF;
    bool bf_armed = false;
    size_t si = 0;
    const double dt = 0.001;
    auto t0 = std::chrono::steady_clock::now();
    long step = 0;
    double late_max = 0.0;
    long in_last = 0;
    for (double t = 0.0; t < end_at; t = ++step * dt) {
        const auto due = t0 + std::chrono::microseconds(step * 1000);
        std::this_thread::sleep_until(due);
        late_max = std::max(late_max, std::chrono::duration<double>(std::chrono::steady_clock::now() - due).count());
        while (si + 1 < sticks.size() && sticks[si + 1].t <= t) ++si;
        const Stick& s = sticks[si];
        const bool arm = t >= arm_at && t < end_at - 0.5;

        if (sitl.motors(motors)) {
        }
        // --start-alt-m: both plants held still at that height, motors at the hover's thrust, until the
        // replay's first row, then let go: an open-loop replay drifts in height, and on the pad a plant
        // is held level, which would flatter whichever FC stays airborne longer
        if (start_alt > 0.0 && t < t_release) {
            bf.reset(Vec3(0.0, 0.0, -start_alt), 0.0, true);
            model.reset(Vec3(0.0, 0.0, -start_alt), 0.0, true);
        }
        bf.step_motors(dt, motors, bf_armed);
        Sticks ms;
        ms.roll = s.roll, ms.pitch = s.pitch, ms.yaw = s.yaw, ms.throttle = s.throttle, ms.armed = arm;
        model.step(dt, ms);
        sitl.send_state(bf, t);
        if (step % 7 == 0) sitl.send_rc(radio(s, arm));         // CRSF at ~143 Hz
        if (step % 20 == 0) msp.request(108);                    // MSP_ATTITUDE at 50 Hz
        if (step % 200 == 5) msp.request(150);                   // MSP_STATUS_EX at 5 Hz
        if (step % 500 == 105) msp.request(105);                 // MSP_RC at 2 Hz: the channels Betaflight sees
        for (const auto& kv : msp.poll()) {
            if (kv.first == 108 && kv.second.size() >= 6) {
                bf_att[0] = s16(kv.second, 0) / 10.0, bf_att[1] = s16(kv.second, 2) / 10.0, bf_att[2] = s16(kv.second, 4);
            } else if (kv.first == 105) {
                std::printf("  t %5.2f rc:", t);
                for (size_t i = 0; i + 1 < kv.second.size() && i < 20; i += 2) std::printf(" %d", s16(kv.second, i));
                std::printf("\n");
            } else if (kv.first == 150 && kv.second.size() >= 22) {
                const uint32_t modes = u32(kv.second, 6);
                bf_armed = modes & 1u;
                const size_t extra = kv.second[15];
                if (kv.second.size() >= 16 + extra + 5) arm_flags = u32(kv.second, 16 + extra + 1);
            }
        }
        if (step % 10 == 0 && out) {
            const Vec3 e = bf.rpy() * RAD2DEG, me = model.rpy() * RAD2DEG;
            std::fprintf(out, "%.3f,%.3f,%.3f,%.3f,%.3f,%d,%.4f,%.3f,%.3f,%.3f,%.1f,%.1f,%.0f,%.4f,%.3f,%.3f,%.3f,%.4f,%.4f,%.4f,%.4f\n",
                         t, s.roll, s.pitch, s.yaw, s.throttle, bf_armed ? 1 : 0, -bf.p().z(), e.x(), e.y(), e.z(), bf_att[0],
                         bf_att[1], bf_att[2], -model.p().z(), me.x(), me.y(), me.z(), motors[0], motors[1], motors[2], motors[3]);
        }
        if (step % 500 == 0) {
            const Vec3 e = bf.rpy() * RAD2DEG, me = model.rpy() * RAD2DEG;
            std::printf("t %5.1f thr %.3f %s | BF: z %6.2f rpy %6.1f %6.1f %6.1f msp %6.1f %6.1f | model: z %6.2f rpy %6.1f %6.1f %6.1f "
                        "| motors %.3f %.3f %.3f %.3f | motor pkts/s %ld late %.1f ms rx %d | arming: %s\n",
                        t, s.throttle, bf_armed ? "ARMED" : "-----", -bf.p().z(), e.x(), e.y(), e.z(), bf_att[0], -bf_att[1],
                        -model.p().z(), me.x(), me.y(), me.z(), motors[0], motors[1], motors[2], motors[3],
                        (sitl.packets_in() - in_last) * 2, late_max * 1e3, sitl.radio_connected() ? 1 : 0,
                        arming_flags(arm_flags).c_str());
            std::fflush(stdout);
            in_last = sitl.packets_in();
            late_max = 0.0;
        }
        if (bf.struck() || model.struck()) {
            std::printf("strike: %s / %s\n", bf.strike().c_str(), model.strike().c_str());
            break;
        }
    }
    if (out) std::fclose(out);
    return 0;
}
