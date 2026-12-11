// fc_link's threads on the board's clock: the MSP serial driver (msp.MSPLink), the poll
// loop (seqlib.link.Poller._loop) and the RC stream (msp_rc.RCTransmitter._loop, with the
// stall guard's check in the same thread). POSIX only (termios); the logic they drive is
// fc_link_core.hpp's, which is what the replay and the differential tests check. These
// three are checked on a PTY against the fake FC of onboard/msp/test_msp_loopback.py.
//
// The clock is CLOCK_MONOTONIC, the one Python's time.monotonic() reads, so a stamp from
// here and one from the sequence are on the same session clock.
#pragma once

#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "fc_link_core.hpp"

namespace aigp {
namespace fc_link {

double mono();                                   // CLOCK_MONOTONIC, seconds

struct MspTimeout : std::runtime_error {         // msp.MSPTimeout
    using std::runtime_error::runtime_error;
};
struct MspError : std::runtime_error {           // msp.MSPError
    using std::runtime_error::runtime_error;
};
struct LinkIOError : std::runtime_error {        // OSError (pyserial's SerialException is one)
    using std::runtime_error::runtime_error;
};

// msp.MSPLink: one reader thread drains the port; request() blocks the caller until the
// matching reply; send() is fire-and-forget (the RC stream).
class SerialLink {
public:
    SerialLink(std::string port, int baudrate = 460800, double timeout = 0.5, bool use_v2 = false);
    ~SerialLink();
    void open();                                 // exclusive (flock, as pyserial's exclusive=True)
    void close();
    bool is_open() const { return fd_ >= 0; }

    void send(int cmd, const Bytes &payload);
    // timeout < 0: the link's default. Throws MspTimeout / MspError / LinkIOError.
    Bytes request(int cmd, const Bytes &payload, double timeout = -1.0, int retries = 2);
    void set_raw_rc(const std::vector<int> &channels);   // ValueError outside 4..18 channels
    int arm_bit();                               // MSP_BOXIDS' index of ARM; cached; 0 on failure
    // 2026-11-18 (owner: an IO error never ends a flight): reopen the port after a failed
    // read or write. `seen` is generation() as read before the call that failed: if another
    // thread has reopened since, nothing more is done. False: the port would not open (try
    // again after a backoff). Never throws.
    bool reopen(long seen);
    long generation() const { return gen_.load(); }
    bool rx_alive() const { return !rx_dead_.load(); }     // false once the reader thread has seen the port go
    std::atomic<long> reopens{0};

    const std::string port;
    const int baudrate;
    const double timeout;
    const bool use_v2;
    std::atomic<long> rx_frames{0}, tx_frames{0}, dropped_replies{0};
    long crc_errors() const;

private:
    struct Waiter {
        std::mutex m;
        std::condition_variable cv;
        std::deque<std::pair<Bytes, bool>> q;
    };
    void rx_loop();
    void write_all(const Bytes &b);

    int fd_ = -1;
    std::atomic<long> gen_{0};
    std::atomic<bool> rx_dead_{false};
    std::mutex reopen_m_;
    std::thread rx_;
    std::atomic<bool> running_{false};
    std::mutex write_m_, waiters_m_;
    mutable std::mutex dec_m_;
    Decoder dec_;
    std::map<int, std::shared_ptr<Waiter>> waiters_;
    int arm_bit_ = -1;
};

// Poller._loop: one request at a time, the stream PollSched picks. It never calls into Python:
// each reply is queued (index into the scheduler's streams, -1 the imu fill; payload; t;
// t_sent) and the Python side takes them with next_replies() on a daemon thread of its own
// and decodes and publishes them there -- so the interpreter's shutdown treats that thread as
// it treated the flown Poller's (the audit of 2026-09-27: a C++ thread still calling Python
// at exit aborted the process). Its state is shared with the thread, and stop() gives up after
// a timeout as Poller.stop's join(timeout=1.0) did (the request's own timeout bounds it anyway).
class PollThread {
public:
    struct Reply {
        int index;
        Bytes payload;
        double t, t_sent;
    };
    PollThread(std::shared_ptr<SerialLink> link, std::shared_ptr<PollSched> sched, double reply_timeout);
    ~PollThread();
    void start();                                // refuses after a stop that had to detach
    bool stop(double timeout_s = 1.0);           // false: timed out, the thread was detached
    // the queued replies, oldest first; waits up to timeout_s for the first. Empty: none came,
    // or the loop has ended (running() false) and nothing is left
    std::vector<Reply> next_replies(double timeout_s);
    bool running() const { return st_->running.load(); }
    long dropped() const { return st_->dropped.load(); }

    long ticks() const { return st_->ticks.load(); }
    long timeouts() const { return st_->timeouts.load(); }
    long msp_errors() const { return st_->msp_errors.load(); }   // requests the FC rejected (counted, polling goes on)
    long io_errors() const { return st_->io_errors.load(); }     // serial IO errors (the port is reopened, polling goes on)
    long reopens() const { return st_->reopens.load(); }
    int arm_bit() const { return st_->arm_bit.load(); }   // -1 until the loop has asked the FC
    // the error now in force, "" none, else "<MSPError|OSError>: message": cleared by the next
    // good reply. Nothing here ends the loop (2026-11-18); a stopped loop is stop()'s
    std::string error() const;

private:
    struct State {
        std::shared_ptr<SerialLink> link;
        std::shared_ptr<PollSched> sched;
        std::mutex sched_m;
        double reply_timeout = 0.05;
        std::mutex q_m;
        std::condition_variable q_cv;
        std::deque<Reply> q;
        std::atomic<long> dropped{0};
        std::atomic<bool> running{false};
        std::atomic<long> ticks{0}, timeouts{0}, msp_errors{0}, io_errors{0}, reopens{0};
        std::atomic<bool> err_live{false};
        std::atomic<int> arm_bit{-1};
        mutable std::mutex err_m;
        std::string error;
        std::mutex done_m;
        std::condition_variable done_cv;
        bool done = false;
    };
    static void loop(std::shared_ptr<State> st);
    std::shared_ptr<State> st_;
    std::thread th_;
    bool detached_ = false;
};

// RCTransmitter._loop with the stall guard's 50 ms check: one thread, the only writer of the
// setpoint besides the sequencer's set_control. It never calls into Python: a stall is counted
// in the core (TxCore::guard_stalls) and the Python side reports it from a thread of its own,
// so nothing the interpreter or the log is doing can hold the stream up (the audit of
// 2026-09-26: a warning blocked on the log's lock stopped every frame for 1.5 s). stop() gives
// up after a timeout, as RCTransmitter.close's join(timeout=1.0) did.
class TxThread {
public:
    TxThread(std::shared_ptr<SerialLink> link, std::shared_ptr<TxCore> core, std::shared_ptr<std::mutex> core_m);
    ~TxThread();
    void start();
    bool stop(double timeout_s = 1.0);           // ends the stream (after the caller's close hold)
    bool wait_until_streaming(double timeout);   // false: timed out
    long io_errors() const { return st_->io_errors.load(); }     // failed frames / thread exceptions (survived)
    long reopens() const { return st_->reopens.load(); }
    // guard_start on this thread's clock: the first check GUARD_PERIOD_S from now
    long guard_start(double stall_s, double throttle);
    // the error now in force, "" none: cleared by the next frame that goes out. The stream is
    // never ended by it (2026-11-18): the port is reopened with a backoff and the stream goes on
    std::string last_error() const;

private:
    struct State {
        std::shared_ptr<SerialLink> link;
        std::shared_ptr<TxCore> core;
        std::shared_ptr<std::mutex> core_m;
        std::atomic<bool> running{false};
        std::mutex m;
        std::condition_variable cv;
        bool started = false;
        long guard_gen = 0;
        double guard_next = 0.0;
        std::string last_error;
        std::atomic<long> io_errors{0}, reopens{0};
        std::mutex done_m;
        std::condition_variable done_cv;
        bool done = false;
    };
    static void loop(std::shared_ptr<State> st);
    std::shared_ptr<State> st_;
    std::thread th_;
    bool detached_ = false;
};

}  // namespace fc_link
}  // namespace aigp
