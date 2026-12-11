// serial_link.hpp's implementation: see the header for what each thread ports.
#include "serial_link.hpp"

#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/file.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>

namespace aigp {
namespace fc_link {

double mono() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
}

namespace {

speed_t baud_constant(int baud) {
    switch (baud) {
    case 9600: return B9600;
    case 19200: return B19200;
    case 38400: return B38400;
    case 57600: return B57600;
    case 115200: return B115200;
    case 230400: return B230400;
    case 460800: return B460800;
    case 500000: return B500000;
    case 921600: return B921600;
    case 1000000: return B1000000;
    default: throw ValueError("unsupported baud rate " + std::to_string(baud));
    }
}

std::string errstr(const std::string &what) { return what + ": " + std::strerror(errno); }

void sleep_s(double s) {
    if (s > 0)
        std::this_thread::sleep_for(std::chrono::duration<double>(s));
}

}  // namespace

// =================================================================== SerialLink =====
SerialLink::SerialLink(std::string port_, int baudrate_, double timeout_, bool use_v2_)
    : port(std::move(port_)), baudrate(baudrate_), timeout(timeout_), use_v2(use_v2_) {}

SerialLink::~SerialLink() { close(); }

// "tcp:HOST:PORT": the FC's serial port over TCP -- a Betaflight SITL's UART n listens on 5760 + n
// (native/sim/bf_sitl.hpp). The socket is read and written as the tty is; there is no baud rate,
// lock or line setting to make. Connecting is retried for up to five seconds, while the SITL starts.
static int open_tcp(const std::string &spec, const std::string &port) {
    const size_t colon = spec.rfind(':');
    if (colon == std::string::npos || colon == 0)
        throw LinkIOError("bad port " + port + ": tcp:HOST:PORT");
    const std::string host = spec.substr(0, colon);
    const int tcp_port = std::stoi(spec.substr(colon + 1));
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(static_cast<uint16_t>(tcp_port));
    if (inet_pton(AF_INET, host.c_str(), &a.sin_addr) != 1)
        throw LinkIOError("bad port " + port + ": " + host + " is not an IPv4 address");
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    for (;;) {
        const int fd = socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0)
            throw LinkIOError(errstr("socket for " + port));
        if (connect(fd, reinterpret_cast<sockaddr *>(&a), sizeof a) == 0) {
            const int one = 1;
            setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
            fcntl(fd, F_SETFL, fcntl(fd, F_GETFL, 0) | O_NONBLOCK);
            return fd;
        }
        const std::string e = errstr("could not connect to " + port);
        ::close(fd);
        if (std::chrono::steady_clock::now() >= until)
            throw LinkIOError(e);
        sleep_s(0.2);
    }
}

void SerialLink::open() {
    if (fd_ >= 0)
        return;
    if (port.rfind("tcp:", 0) == 0) {
        fd_ = open_tcp(port.substr(4), port);
        running_ = true;
        rx_dead_ = false;
        rx_ = std::thread(&SerialLink::rx_loop, this);
        return;
    }
    const speed_t speed = baud_constant(baudrate);
    int fd = ::open(port.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
    if (fd < 0)
        throw LinkIOError(errstr("could not open port " + port));
    if (flock(fd, LOCK_EX | LOCK_NB) != 0) {        // pyserial's exclusive=True
        const std::string e = errstr("could not exclusively lock port " + port);
        ::close(fd);
        throw LinkIOError(e);
    }
    termios tio{};
    if (tcgetattr(fd, &tio) != 0) {
        const std::string e = errstr("tcgetattr " + port);
        ::close(fd);
        throw LinkIOError(e);
    }
    cfmakeraw(&tio);
    tio.c_cflag |= CLOCAL | CREAD;
    tio.c_cflag &= ~(CSTOPB | PARENB | CRTSCTS);
    tio.c_cc[VMIN] = 0;
    tio.c_cc[VTIME] = 0;
    cfsetispeed(&tio, speed);
    cfsetospeed(&tio, speed);
    if (tcsetattr(fd, TCSANOW, &tio) != 0) {
        const std::string e = errstr("tcsetattr " + port);
        ::close(fd);
        throw LinkIOError(e);
    }
    sleep_s(0.15);                                    // let the FC's UART settle
    tcflush(fd, TCIOFLUSH);
    fd_ = fd;
    running_ = true;
    rx_dead_ = false;
    rx_ = std::thread(&SerialLink::rx_loop, this);
}

bool SerialLink::reopen(long seen) {
    std::lock_guard<std::mutex> rg(reopen_m_);
    if (gen_.load() != seen && fd_ >= 0 && !rx_dead_.load())
        return true;                                  // another thread has done it since the failure
    std::lock_guard<std::mutex> wg(write_m_);         // no write on the old descriptor meanwhile
    close();
    try {
        open();
    } catch (const std::exception &) {
        close();                                      // a half-open port (reader started): leave none
        return false;
    }
    ++reopens;
    ++gen_;
    return true;
}

void SerialLink::close() {
    running_ = false;
    if (rx_.joinable())
        rx_.join();
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    std::lock_guard<std::mutex> g(dec_m_);
    dec_.clear();
}

long SerialLink::crc_errors() const {
    std::lock_guard<std::mutex> g(dec_m_);
    return dec_.crc_errors;
}

void SerialLink::rx_loop() {
    uint8_t chunk[4096];
    while (running_) {
        pollfd p{fd_, POLLIN, 0};
        const int r = poll(&p, 1, 20);                // pyserial's timeout=0.02
        if (r < 0) {
            if (errno == EINTR)
                continue;
            rx_dead_ = true;
            break;
        }
        if (r == 0)
            continue;
        if (p.revents & (POLLERR | POLLNVAL)) {
            rx_dead_ = true;
            break;
        }
        const ssize_t n = ::read(fd_, chunk, sizeof chunk);
        if (n < 0) {
            if (errno == EAGAIN || errno == EINTR)
                continue;
            rx_dead_ = true;                          // the port is gone: requests time out; the threads reopen it
            break;
        }
        if (n == 0) {
            rx_dead_ = true;                          // "readiness to read but returned no data"
            break;
        }
        std::vector<Frame> frames;
        {
            std::lock_guard<std::mutex> g(dec_m_);
            frames = dec_.feed(chunk, static_cast<size_t>(n));
        }
        for (auto &f : frames) {
            ++rx_frames;
            std::shared_ptr<Waiter> w;
            {
                std::lock_guard<std::mutex> g(waiters_m_);
                auto it = waiters_.find(f.cmd);
                if (it != waiters_.end())
                    w = it->second;
            }
            if (!w)
                continue;
            {
                std::lock_guard<std::mutex> g(w->m);
                if (w->q.size() >= 8) {               // never block the reader on a full queue
                    ++dropped_replies;
                    continue;
                }
                w->q.emplace_back(std::move(f.payload), f.ok);
            }
            w->cv.notify_all();
        }
    }
}

void SerialLink::write_all(const Bytes &b) {
    std::lock_guard<std::mutex> g(write_m_);
    if (fd_ < 0)
        throw LinkIOError("the port is not open");
    size_t off = 0;
    const double deadline = mono() + 0.5;             // pyserial's write_timeout=0.5
    while (off < b.size()) {
        const ssize_t n = ::write(fd_, b.data() + off, b.size() - off);
        if (n > 0) {
            off += static_cast<size_t>(n);
            continue;
        }
        if (n < 0 && errno != EAGAIN && errno != EINTR)
            throw LinkIOError(errstr("write failed"));
        const double left = deadline - mono();
        if (left <= 0)
            throw LinkIOError("Write timeout");
        pollfd p{fd_, POLLOUT, 0};
        poll(&p, 1, static_cast<int>(left * 1000) + 1);
    }
}

void SerialLink::send(int cmd, const Bytes &payload) {
    write_all(use_v2 ? encode_v2(cmd, payload) : encode_v1(cmd, payload));
    ++tx_frames;
}

Bytes SerialLink::request(int cmd, const Bytes &payload, double timeout_s, int retries) {
    const double deadline = timeout_s < 0 ? timeout : timeout_s;
    auto w = std::make_shared<Waiter>();
    {
        std::lock_guard<std::mutex> g(waiters_m_);
        waiters_[cmd] = w;
    }
    struct Pop {
        SerialLink *self;
        int cmd;
        std::shared_ptr<Waiter> w;
        ~Pop() {
            std::lock_guard<std::mutex> g(self->waiters_m_);
            auto it = self->waiters_.find(cmd);
            if (it != self->waiters_.end() && it->second == w)
                self->waiters_.erase(it);
        }
    } pop{this, cmd, w};
    for (int attempt = 0; attempt <= retries; ++attempt) {
        {
            std::lock_guard<std::mutex> g(w->m);      // discard anything stale from a previous attempt
            w->q.clear();
        }
        send(cmd, payload);
        std::unique_lock<std::mutex> lk(w->m);
        if (!w->cv.wait_for(lk, std::chrono::duration<double>(deadline), [&] { return !w->q.empty(); }))
            continue;
        auto reply = std::move(w->q.front());
        w->q.pop_front();
        if (!reply.second)
            throw MspError("FC rejected MSP command " + std::to_string(cmd));
        return std::move(reply.first);
    }
    throw MspTimeout("no reply to MSP command " + std::to_string(cmd) + " after " + std::to_string(retries + 1) +
                     " attempts");
}

void SerialLink::set_raw_rc(const std::vector<int> &channels) {
    const size_t n = channels.size();
    if (n < 4 || n > 18)
        throw ValueError("MSP_SET_RAW_RC takes 4..18 channels");
    Bytes p;
    p.reserve(2 * n);
    for (int c : channels) {
        if (c < 0 || c > 0xFFFF)
            throw StructError("ushort format requires 0 <= number <= 65535");
        p.push_back(static_cast<uint8_t>(c & 0xFF));
        p.push_back(static_cast<uint8_t>(c >> 8));
    }
    send(MSP_SET_RAW_RC, p);
}

int SerialLink::arm_bit() {
    if (arm_bit_ < 0) {
        try {
            const Bytes ids = request(MSP_BOXIDS, {});
            int idx = 0;                              // ValueError (no ARM box): 0
            for (size_t k = 0; k < ids.size(); ++k)
                if (ids[k] == 0) {
                    idx = static_cast<int>(k);
                    break;
                }
            arm_bit_ = idx;
        } catch (const MspError &) {
            arm_bit_ = 0;
        } catch (const MspTimeout &) {
            arm_bit_ = 0;
        }
    }
    return arm_bit_;
}

namespace {
// marks the loop's end for a bounded stop(), whichever way the loop leaves
template <class St>
struct DoneOnExit {
    St &st;
    ~DoneOnExit() {
        {
            std::lock_guard<std::mutex> g(st.done_m);
            st.done = true;
        }
        st.done_cv.notify_all();
    }
};

// 2026-11-18 (owner: no serial error ends a flight): reopen the port, backing off 50 ms .. 1 s
// between failures, until it is back or the thread is stopped. `seen` is the link's generation
// before the call that failed.
template <class St>
void reconnect(St &st, long seen) {
    double wait_s = 0.05;
    while (st.running) {
        if (st.link->reopen(seen)) {
            ++st.reopens;
            return;
        }
        const double until = mono() + wait_s;
        while (st.running && mono() < until)
            sleep_s(0.01);
        wait_s = wait_s * 2 > 1.0 ? 1.0 : wait_s * 2;
        seen = st.link->generation();
    }
}

// join within timeout_s, else detach (the thread holds its own share of the state)
template <class St>
bool bounded_join(std::thread &th, St &st, double timeout_s) {
    if (!th.joinable())
        return true;
    bool ok;
    {
        std::unique_lock<std::mutex> lk(st.done_m);
        ok = st.done_cv.wait_for(lk, std::chrono::duration<double>(timeout_s), [&] { return st.done; });
    }
    if (ok)
        th.join();
    else
        th.detach();
    return ok;
}
}  // namespace

// =================================================================== PollThread =====
PollThread::PollThread(std::shared_ptr<SerialLink> link, std::shared_ptr<PollSched> sched, double reply_timeout)
    : st_(std::make_shared<State>()) {
    st_->link = std::move(link);
    st_->sched = std::move(sched);
    st_->reply_timeout = reply_timeout;
}

PollThread::~PollThread() { stop(); }

void PollThread::start() {
    if (th_.joinable())
        return;
    if (detached_)
        throw std::runtime_error("PollThread: restarted after a stop that left its loop running");
    {
        std::lock_guard<std::mutex> g(st_->done_m);
        st_->done = false;
    }
    st_->running = true;
    th_ = std::thread(&PollThread::loop, st_);
}

bool PollThread::stop(double timeout_s) {
    st_->running = false;
    st_->q_cv.notify_all();
    const bool joinable = th_.joinable();
    const bool ok = bounded_join(th_, *st_, timeout_s);
    if (joinable && !ok)
        detached_ = true;
    return ok;
}

std::vector<PollThread::Reply> PollThread::next_replies(double timeout_s) {
    std::unique_lock<std::mutex> lk(st_->q_m);
    st_->q_cv.wait_for(lk, std::chrono::duration<double>(timeout_s),
                       [&] { return !st_->q.empty() || !st_->running.load(); });
    std::vector<Reply> out(std::make_move_iterator(st_->q.begin()), std::make_move_iterator(st_->q.end()));
    st_->q.clear();
    return out;
}

std::string PollThread::error() const {
    std::lock_guard<std::mutex> g(st_->err_m);
    return st_->error;
}

template <class St>
static void set_error(St &st, const std::string &e) {
    std::lock_guard<std::mutex> g(st.err_m);
    st.error = e;
    st.err_live = true;
}

void PollThread::loop(std::shared_ptr<State> st) {
    DoneOnExit<State> done{*st};
    try {
        st->arm_bit = st->link->arm_bit();
    } catch (...) {
        st->arm_bit = 0;
    }
    while (st->running) {
        PollSched::Pick pk;
        {
            std::lock_guard<std::mutex> g(st->sched_m);
            pk = st->sched->pick(mono());
        }
        if (pk.index == -2) {
            sleep_s(pk.next_due - mono());
            continue;
        }
        const int cmd = pk.index < 0 ? MSP_RAW_IMU : st->sched->streams()[pk.index].cmd;
        const double t_sent = mono();
        Bytes p;
        const long seen = st->link->generation();
        try {
            p = st->link->request(cmd, {}, st->reply_timeout, 0);
        } catch (const MspTimeout &) {
            ++st->timeouts;
            if (!st->link->rx_alive())                // the reader has seen the port go: replies will never come
                reconnect(*st, seen);
            continue;
        } catch (const MspError &e) {                 // the FC rejected this one request: count it, poll on
            ++st->msp_errors;
            set_error(*st, std::string("MSPError: ") + e.what());
            continue;
        } catch (const std::exception &e) {           // a serial IO error (or anything else): reopen the port, poll on
            ++st->io_errors;
            set_error(*st, std::string("OSError: ") + e.what());
            reconnect(*st, seen);
            sleep_s(0.01);
            continue;
        }
        if (st->err_live.exchange(false)) {
            std::lock_guard<std::mutex> g(st->err_m);
            st->error.clear();
        }
        const double t = mono();
        ++st->ticks;
        {
            std::lock_guard<std::mutex> g(st->q_m);
            if (st->q.size() >= 4096) {               // the handler has stopped taking them
                st->q.pop_front();
                ++st->dropped;
            }
            st->q.push_back({pk.index, std::move(p), t, t_sent});
        }
        st->q_cv.notify_all();
    }
    st->q_cv.notify_all();
}

// =================================================================== TxThread =======
TxThread::TxThread(std::shared_ptr<SerialLink> link, std::shared_ptr<TxCore> core, std::shared_ptr<std::mutex> core_m)
    : st_(std::make_shared<State>()) {
    st_->link = std::move(link);
    st_->core = std::move(core);
    st_->core_m = std::move(core_m);
}

TxThread::~TxThread() { stop(); }

void TxThread::start() {
    if (th_.joinable())
        return;
    if (detached_)
        throw std::runtime_error("TxThread: restarted after a stop that left its loop running");
    {
        std::lock_guard<std::mutex> g(st_->done_m);
        st_->done = false;
    }
    st_->running = true;
    th_ = std::thread(&TxThread::loop, st_);
}

bool TxThread::stop(double timeout_s) {
    st_->running = false;
    st_->cv.notify_all();
    const bool joinable = th_.joinable();
    const bool ok = bounded_join(th_, *st_, timeout_s);
    if (joinable && !ok)
        detached_ = true;
    return ok;
}

bool TxThread::wait_until_streaming(double timeout_s) {
    std::unique_lock<std::mutex> lk(st_->m);
    return st_->cv.wait_for(lk, std::chrono::duration<double>(timeout_s), [&] { return st_->started; });
}

long TxThread::guard_start(double stall_s, double throttle) {
    long gen;
    {
        std::lock_guard<std::mutex> g(*st_->core_m);
        gen = st_->core->guard_start(stall_s, throttle);
    }
    {
        std::lock_guard<std::mutex> g(st_->m);
        st_->guard_gen = gen;
        st_->guard_next = mono() + TxCore::GUARD_PERIOD_S;
    }
    st_->cv.notify_all();
    return gen;
}

std::string TxThread::last_error() const {
    std::lock_guard<std::mutex> g(st_->m);
    return st_->last_error;
}

void TxThread::loop(std::shared_ptr<State> st) {
    DoneOnExit<State> done{*st};
    TxCore &core = *st->core;
    std::mutex &core_m = *st->core_m;
    double next_tick = mono();
    // 2026-11-18 (owner: nothing stops a flight): an exception in an iteration -- a failed write,
    // anything else -- is counted and reported through last_error(); the port is reopened with a
    // backoff and the stream goes on. The first frame still has to go out for wait_until_streaming:
    // a port that never works is a startup failure, loud there.
    while (st->running) {
        const long seen = st->link->generation();
        try {
            const double now = mono();
            long gen;
            double gnext;
            {
                std::lock_guard<std::mutex> g(st->m);
                gen = st->guard_gen;
                gnext = st->guard_next;
            }
            if (gen && gnext <= now && gnext <= next_tick) {
                int r;
                {
                    std::lock_guard<std::mutex> g(core_m);
                    r = core.guard_tick(gen, now);     // a stall is counted in the core; no Python here
                }
                std::lock_guard<std::mutex> g(st->m);
                if (st->guard_gen == gen) {
                    if (r < 0)
                        st->guard_gen = 0;             // the guard has ended, as its thread returned
                    else
                        st->guard_next = gnext + TxCore::GUARD_PERIOD_S < now ? now + TxCore::GUARD_PERIOD_S
                                                                              : gnext + TxCore::GUARD_PERIOD_S;
                }
                continue;
            }
            if (next_tick <= now) {
                TxCore::Out out;
                {
                    std::lock_guard<std::mutex> g(core_m);
                    out = core.frame(now);
                }
                st->link->set_raw_rc(out.rc);
                {
                    std::lock_guard<std::mutex> g(core_m);
                    core.note_sent();
                }
                {
                    std::lock_guard<std::mutex> g(st->m);
                    st->started = true;
                    st->last_error.clear();
                }
                st->cv.notify_all();
                next_tick += core.period;
                if (next_tick - mono() <= 0)
                    next_tick = mono();               // we fell behind; resync, do not burst
                continue;
            }
            const double wake = gen && gnext < next_tick ? gnext : next_tick;
            std::unique_lock<std::mutex> lk(st->m);
            st->cv.wait_for(lk, std::chrono::duration<double>(wake - now > 0 ? wake - now : 0.0),
                            [&] { return !st->running || st->guard_gen != gen; });
        } catch (const std::exception &e) {
            ++st->io_errors;
            {
                std::lock_guard<std::mutex> g(st->m);
                st->last_error = e.what();
            }
            if (dynamic_cast<const LinkIOError *>(&e) || !st->link->rx_alive())
                reconnect(*st, seen);                 // the port: reopen it
            else
                sleep_s(0.01);                        // anything else: report, never a tight loop
            next_tick = mono();                       // resync, do not burst
        }
    }
    st->running = false;
}

}  // namespace fc_link
}  // namespace aigp
