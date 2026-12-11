// fc_link_node -- the FC link as a node (module 1 of the design): the one owner of the serial
// port. It wraps native/fc_link, the C++ the Python process flies under --native-fc:
// SerialLink (the MSP driver), PollThread (one request at a time, each stream at its rate),
// TxThread over TxCore (the RC stream: the clamp, the stale-command neutralise, the stall guard).
//
//   out   /fc/imu, /fc/attitude, /fc/altitude, /fc/status, /fc/rc, /fc/battery   every reply,
//                          stamped when it arrived (the session clock, CLOCK_MONOTONIC)
//         /fc/link         the link's own state: open, the fatal error, the counters, the frame
//                          being streamed, the rate profile, the receiver map and the mode names (asked until answered)
//   in    /cmd/sticks      the RC setpoint. ARM is never sent high: the pilot arms. Each command
//                          is also the stall guard's beat (its stamp is the control tick's).
//         /seq/status      the phase, for the stall guard: while it is airborne and the last
//                          command's tick is older than stall_s -- the sequencer's loop stalled,
//                          or guidance stopped answering it -- the transmitter streams a level frame
//                          instead of dropping the throttle (in RATE: rate_level.hpp)
//
// Hard spot 1 of the design: this node only publishes the IMU sample; the estimator predicts.
//
// The RC stream starts only once the FC says it is disarmed (start_up()): a node restarted in the air must not put its idle frame
// on the channels the pilot's override switch hands it.
//
// `read_only` (a launch parameter, default false; 2026-11-23, look.launch.py's no-flight look): MSP requests only. No RC stream is
// started (no TxCore, no TxThread: nothing but the poller's requests is ever written to the port), /cmd/sticks and /seq/status are
// not subscribed, and the FC is never armed or overridden from here -- as start_sequence.py --walk. The flight
// form (false) is unchanged.
#include <deque>

#include "aigp_msgs/msg/fc_link.hpp"
#include "aigp_msgs/msg/sequencer_status.hpp"
#include "aigp_msgs/msg/stick_command.hpp"
#include "aigp_nodes/common.hpp"
#include "aigp_nodes/fc_topics.hpp"
#include "aigp_nodes/rate_level.hpp"
#include "fc_link/serial_link.hpp"

using namespace aigp;
namespace fl = aigp::fc_link;
namespace msg = aigp_msgs::msg;

class FcLinkNode : public rclcpp::Node {
   public:
    std::unique_ptr<aigp::BundleParams> bp_;
    FcLinkNode() : Node("fc_link"), clock_(*this), events_(*this, clock_), fc_(*this) {
        const YAML::Node b = load_bundle(*this);
        level_ = std::make_unique<RateLevel>(b["guidance"]["law"]);
        const YAML::Node c = b["fc"];
        bp_ = std::make_unique<aigp::BundleParams>(*this, b);
        read_only_ = declare_parameter<bool>("read_only", false);
        stall_s_ = c["stall_s"].as<double>();
        level_->throttle = guard_throttle_ = c["guard_throttle"].as<double>();
        for (const auto& kv : c["box_names"]) box_names_[kv.first.as<int>()] = kv.second.as<std::string>();

        link_pub_ = create_publisher<msg::FcLink>("/fc/link", qos_latest());

        try {
            open(c);
        } catch (const std::exception& ex) {
            error_ = ex.what();
            events_("FAIL", "FC link: " + error_);
            RCLCPP_ERROR(get_logger(), "FC link: %s", ex.what());
        }
        if (read_only_) {
            // the look (look.launch.py): requests only, nothing subscribed that could reach the transmitter thread (there is none)
            events_("info", std::string("FC link READ-ONLY (read_only:=true): MSP requests only, no RC stream, /cmd/sticks not subscribed; ") +
                                "nothing here can arm or command the FC");
            reader_ = std::thread([this] { read_loop(); });
            if (poll_) starter_ = std::thread([this] { start_up(); });
            timer_ = create_wall_timer(std::chrono::milliseconds(200), [this] { publish_link(); });
            return;
        }
        cmd_sub_ = create_subscription<msg::StickCommand>("/cmd/sticks", qos_latest(), [this](msg::StickCommand::SharedPtr m) {
            if (!tx_core_) return;
            std::vector<std::pair<long, double>> aux;
            for (size_t i = 0; i + 1 < m->aux.size(); i += 2) aux.emplace_back(m->aux[i], static_cast<double>(m->aux[i + 1]));
            std::lock_guard<std::mutex> g(*tx_m_);
            // the stall guard's beat: the control loop's tick this command was computed for. No
            // command, no beat -- whether the sequencer's loop stalled or guidance died.
            tx_core_->beat(time_of(m->header.stamp));
            try {
                // 2026-11-18 (owner): a NaN stick is replaced by that stick's last valid value, never dropped
                if (tx_core_->set_control_sane(fl::mono(), m->roll, m->pitch, m->yaw, m->throttle, aux) > 0)
                    RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 1000,
                                          "set_control: non-finite stick(s) replaced by the last valid value (%ld so far)",
                                          tx_core_->nan_replaced);
            } catch (const std::exception& ex) {       // anything else: report loudly, the last frame keeps streaming
                RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 1000, "set_control: %s", ex.what());
            }
        });
        seq_sub_ = create_subscription<msg::SequencerStatus>("/seq/status", qos_command(), [this](msg::SequencerStatus::SharedPtr m) {
            if (!tx_core_) return;
            const bool open = m->phase != "DONE" && m->phase != "WAIT_CLOSE" && m->phase != "HANDBACK";
            {
                std::lock_guard<std::mutex> g(*tx_m_);
                tx_core_->guard_state(m->airborne, open);
                // landing, the throttle the landing had got to: it may be on the ground already
                level_->throttle = m->phase == "LAND" ? tx_core_->last_throttle() : m->u_hover > 0.0 ? m->u_hover : guard_throttle_;
                if (tx_core_->guard_stalls > stalls_seen_ && !stall_warned_) {       // once a guard, as the sequence's warn_once
                    stall_warned_ = true;
                    events_("warn", level_->rate ? "control loop stalled: levelling on the FC's attitude at the hover throttle"
                                                 : "control loop stalled: streaming level at the last throttle");
                }
                stalls_seen_ = tx_core_->guard_stalls;
            }
            if (open && !guard_open_) {                // a new control loop, or LAND after a handback
                tx_->guard_start(stall_s_, guard_throttle_);
                stall_warned_ = false;
            }
            guard_open_ = open;
        });
        // the replies: drained on a thread of the node's own, published as they come
        reader_ = std::thread([this] { read_loop(); });
        if (tx_) starter_ = std::thread([this] { start_up(); });
        timer_ = create_wall_timer(std::chrono::milliseconds(200), [this] { publish_link(); });
    }

    ~FcLinkNode() override {
        stop_ = true;
        if (starter_.joinable()) starter_.join();
        if (reader_.joinable()) reader_.join();
        if (tx_) {
            {
                std::lock_guard<std::mutex> g(*tx_m_);
                tx_core_->disarm();
            }
            tx_->stop();
        }
        if (poll_) poll_->stop();
        if (link_) link_->close();
    }

   private:
    void open(const YAML::Node& c) {
        // `port` (default: the bundle's --port): a launch can point the link elsewhere, e.g. a
        // Betaflight SITL's UART, tcp:127.0.0.1:5762 (sim.launch.py fc:=betaflight)
        std::string port = bp_->get<std::string>("port", "");
        events_("node_params", bp_->json());
        if (port.empty()) port = c["port"].as<std::string>();
        link_ = std::make_shared<fl::SerialLink>(port, c["baud"].as<int>());
        link_->open();
        std::vector<std::pair<std::string, int>> streams;
        std::vector<double> hz;
        bool imu_fill = false;
        for (int i = 0; i < 6; ++i) {
            const double h = c["poll_hz"][FC_STREAMS[i]].as<double>();
            if (i == 0) imu_fill = h <= 0;
            if (h > 0) {
                streams.emplace_back(FC_STREAMS[i], FC_STREAM_CMDS[i]);
                hz.push_back(h);
                names_.push_back(FC_STREAMS[i]);
            }
        }
        sched_ = std::make_shared<fl::PollSched>(streams, hz, imu_fill);
        poll_ = std::make_unique<fl::PollThread>(link_, sched_, 0.05);
        poll_->start();
        if (read_only_) {                          // the look: the poller's requests only; no transmitter is ever made
            events_("info", "FC link open on " + link_->port + " READ-ONLY: MSP requests only, no RC stream");
            return;
        }
        tx_core_ = std::make_shared<fl::TxCore>(c["rc_hz"].as<double>(), 8, c["max_throttle"].as<double>(), 1.0,
                                                c["cmd_timeout_s"].as<double>(), fl::IDX_AUX1);
        tx_m_ = std::make_shared<std::mutex>();
        if (level_->rate) tx_core_->level = [this](double now) { return (*level_)(now); };
        tx_ = std::make_unique<fl::TxThread>(link_, tx_core_, tx_m_);
    }

    // What the FC has to say, off the constructor: the mode names, the rate profile and the receiver map, each asked until it is
    // answered, then the RC stream once a status reply says disarmed (start_sequence.py's _wait_disarmed_at_start)
    void start_up() {
        const auto nap = [](int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); };
        // the poller asks MSP_BOXIDS itself before its first poll, and SerialLink hands a command's reply to one asker
        while (!stop_ && poll_->arm_bit() < 0) nap(10);
        bool done = false, said = false;
        while (!stop_ && !done) {
            done = true;
            const auto ask = [&](int cmd, bool have, auto&& keep) {
                if (have) return;
                fl::Bytes p;
                try {
                    p = link_->request(cmd, {}, 0.3, 0);
                } catch (const std::exception&) {
                }
                if (p.empty()) done = false;
                std::lock_guard<std::mutex> g(mu_);
                if (!p.empty()) keep(p);
            };
            ask(fl::MSP_BOXIDS, !fc_.boxes.empty(), [&](const fl::Bytes& p) { fc_.set_boxes(p, box_names_); });
            if (!read_only_ && !streaming_) {
                if (armed_ == 0) start_stream();
                else {
                    done = false;
                    if (armed_ == 1 && !said) {
                        said = true;
                        events_("warn", "the FC is already armed: sending nothing until the pilot disarms");
                        RCLCPP_WARN(get_logger(), "the FC is already armed: sending nothing until the pilot disarms");
                    }
                }
            }
            ask(fl::MSP_RC_TUNING, !rc_tuning_.empty(), [&](const fl::Bytes& p) {
                rc_tuning_ = p;
                if (!tx_m_) return;
                std::lock_guard<std::mutex> t(*tx_m_);
                level_->set_tuning(p);
            });
            ask(fl::MSP_RX_MAP, !rx_map_.empty(), [&](const fl::Bytes& p) { rx_map_ = p; });
            if (!done) nap(200);
        }
    }

    void start_stream() {
        {
            std::lock_guard<std::mutex> g(*tx_m_);
            tx_core_->set_control(fl::mono(), 0.0, 0.0, 0.0, 0.0);
        }
        tx_->start();
        while (!stop_ && !tx_->wait_until_streaming(0.5)) {
        }
        streaming_ = true;
        events_("info", "FC link open on " + link_->port + "; RC stream started at " + std::to_string(static_cast<int>(tx_core_->rate_hz)) +
                            " Hz (idle frame; ARM is never sent high)");
    }

    void read_loop() {
        while (!stop_ && rclcpp::ok()) {
            if (!poll_) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                continue;
            }
            const std::vector<fl::PollThread::Reply> batch = poll_->next_replies(0.2);
            for (const fl::PollThread::Reply& r : batch) {
                try {
                    handle(r);
                } catch (const std::exception& ex) {   // a decode error must not stop the poller
                    events_("warn", std::string("poller decode: ") + ex.what());
                }
            }
            if (batch.empty() && !poll_->running()) std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }

    void handle(const fl::PollThread::Reply& r) {
        const std::string name = r.index < 0 ? "imu" : names_[static_cast<size_t>(r.index)];
        std::lock_guard<std::mutex> g(mu_);
        fc_.publish(name, r.payload, r.t, r.t_sent);
        // without the mode names there is no knowing which bit is ARM's
        if (name == "status" && !fc_.boxes.empty()) armed_ = fl::decode_status(r.payload, fc_.arm_bit).armed ? 1 : 0;
        if (name == "attitude" && tx_m_) {
            const fl::FcAttitude a = fl::decode_attitude(r.payload);
            std::lock_guard<std::mutex> t(*tx_m_);
            level_->set_attitude(r.t, a.roll_deg, a.pitch_deg);
        }
        if (name == "imu") {
            rate_win_.push_back(r.t);
            while (!rate_win_.empty() && rate_win_.front() < r.t - 2.0) rate_win_.pop_front();
        }
    }

    void publish_link() {
        msg::FcLink m;
        const double now = fl::mono();
        m.header = header(now);
        // 2026-11-18 (owner): an error on the link is a condition, never an end. `open` is the port
        // being open; the error text is what is wrong now (the threads reopen the port and go on)
        m.open = link_ && link_->is_open() && (streaming_ || read_only_);     // read_only: the port open, no transmitter by design
        m.error = error_;
        if (poll_) {
            if (m.error.empty()) m.error = poll_->error();
            m.ticks = poll_->ticks();
            m.timeouts = poll_->timeouts();
        }
        if (tx_ && m.error.empty() && !tx_->last_error().empty()) m.error = "OSError: " + tx_->last_error();
        report_link_errors(now, m.error);
        {
            std::lock_guard<std::mutex> g(mu_);
            while (!rate_win_.empty() && rate_win_.front() < now - 2.0) rate_win_.pop_front();
            m.imu_hz = static_cast<double>(rate_win_.size()) / 2.0;
            m.rc_tuning = rc_tuning_;
            m.rx_map = rx_map_;
            m.boxes = fc_.boxes;
        }
        if (tx_core_) {
            std::lock_guard<std::mutex> g(*tx_m_);
            for (int v : tx_core_->snapshot()) m.rc_sent.push_back(static_cast<uint16_t>(v));
            m.frames_sent = tx_core_->frames_sent;
        }
        link_pub_->publish(m);
    }

    // the link's counters and the error in force, as a rate-limited ERROR (every 2 s while anything
    // is new or wrong): MSP rejections, serial IO errors, port reopens, frames repeated in the air
    void report_link_errors(double now, const std::string& err) {
        const long msp = poll_ ? poll_->msp_errors() : 0;
        const long io = (poll_ ? poll_->io_errors() : 0) + (tx_ ? tx_->io_errors() : 0);
        const long reopens = (poll_ ? poll_->reopens() : 0) + (tx_ ? tx_->reopens() : 0);
        long holds = 0, nans = 0;
        if (tx_core_) {
            std::lock_guard<std::mutex> g(*tx_m_);
            holds = tx_core_->air_holds;
            nans = tx_core_->nan_replaced;
        }
        const bool news = msp != rep_msp_ || io != rep_io_ || reopens != rep_reopens_ || holds != rep_holds_ || nans != rep_nans_;
        if (!news && err.empty()) return;
        if (now - rep_t_ < 2.0) return;
        rep_t_ = now;
        rep_msp_ = msp, rep_io_ = io, rep_reopens_ = reopens, rep_holds_ = holds, rep_nans_ = nans;
        events_("ERROR", "FC link: " + (err.empty() ? std::string("recovered") : err) + "; msp_errors " + std::to_string(msp) +
                             ", io_errors " + std::to_string(io) + ", port reopens " + std::to_string(reopens) +
                             ", frames repeated in the air " + std::to_string(holds) + ", non-finite sticks replaced " +
                             std::to_string(nans));
    }

    SessionClock clock_;
    EventPub events_;
    long rep_msp_ = 0, rep_io_ = 0, rep_reopens_ = 0, rep_holds_ = 0, rep_nans_ = 0;
    double rep_t_ = -1e9;
    double stall_s_ = 0.0, guard_throttle_ = 0.0;
    bool read_only_ = false;
    std::map<int, std::string> box_names_;
    std::vector<std::string> names_;
    fl::Bytes rc_tuning_, rx_map_;               // mu_, as fc_: start_up() writes them, publish_link() and handle() read
    std::string error_;
    std::atomic<int> armed_{-1};                 // the last status reply's ARM bit; -1: none read yet
    std::atomic<bool> streaming_{false};
    long stalls_seen_ = 0;
    bool guard_open_ = false, stall_warned_ = false;
    std::atomic<bool> stop_{false};
    std::mutex mu_;
    std::deque<double> rate_win_;
    FcTopics fc_;

    std::shared_ptr<fl::SerialLink> link_;
    std::shared_ptr<fl::PollSched> sched_;
    std::unique_ptr<fl::PollThread> poll_;
    std::shared_ptr<fl::TxCore> tx_core_;
    std::shared_ptr<std::mutex> tx_m_;
    std::unique_ptr<RateLevel> level_;           // tx_m_
    std::unique_ptr<fl::TxThread> tx_;
    std::thread reader_, starter_;

    rclcpp::Publisher<msg::FcLink>::SharedPtr link_pub_;
    rclcpp::Subscription<msg::StickCommand>::SharedPtr cmd_sub_;
    rclcpp::Subscription<msg::SequencerStatus>::SharedPtr seq_sub_;
    rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char** argv) {
    aigp::init(argc, argv);
    rclcpp::spin(std::make_shared<FcLinkNode>());
    rclcpp::shutdown();
    return 0;
}
