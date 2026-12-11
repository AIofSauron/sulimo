// topic_log.cpp -- see topic_log.hpp. Each function names the Python it restates.
#include "topic_log.hpp"

#include <pwd.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <set>

#include "pyfmt.hpp"

namespace aigplog {

namespace {

const char MAGIC[8] = {'A', 'I', 'G', 'P', 'L', 'O', 'G', '\0'};
const uint8_t VERSION = 1;

template <typename T>
void put(std::string& out, T v) {                 // struct.pack("<...") on a little-endian host
    char b[sizeof(T)];
    std::memcpy(b, &v, sizeof(T));
    out.append(b, sizeof(T));
}

void put_text16(std::string& out, const std::string& s) {
    if (s.size() > 0xFFFF) throw ValueError("topic or field name exceeds 65535 bytes");
    put<uint16_t>(out, static_cast<uint16_t>(s.size()));
    out += s;
}

bool is_space(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f'; }

std::string strip(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && is_space(s[a])) ++a;
    while (b > a && is_space(s[b - 1])) --b;
    return s.substr(a, b - a);
}

// int(str): optional sign, decimal digits, single underscores between digits.
// 0: parsed; 1: not a number (ValueError); 2: out of int64 (struct.error in the writer)
int py_int(const std::string& text, int64_t& out) {
    std::string s = strip(text);
    size_t k = 0;
    bool neg = false;
    if (k < s.size() && (s[k] == '+' || s[k] == '-')) neg = s[k++] == '-';
    if (k >= s.size()) return 1;
    unsigned __int128 acc = 0;
    bool over = false, prev_digit = false;
    for (; k < s.size(); ++k) {
        char c = s[k];
        if (c == '_') {
            if (!prev_digit || k + 1 >= s.size()) return 1;
            prev_digit = false;
            continue;
        }
        if (c < '0' || c > '9') return 1;
        prev_digit = true;
        if (!over) {
            acc = acc * 10 + static_cast<unsigned>(c - '0');
            if (acc > (static_cast<unsigned __int128>(1) << 63)) over = true;
        }
    }
    if (!prev_digit) return 1;
    if (over || (!neg && acc > static_cast<unsigned __int128>(INT64_MAX))) return 2;
    out = neg ? static_cast<int64_t>(-static_cast<__int128>(acc)) : static_cast<int64_t>(acc);
    return 0;
}

// float(str): decimal or exponent form with underscores between digits, or inf / infinity / nan
bool py_float(const std::string& text, double& out) {
    std::string s = strip(text);
    if (s.empty()) return false;
    std::string low;
    for (char c : s) low.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    size_t k = 0;
    double sign = 1.0;
    if (low[k] == '+' || low[k] == '-') sign = low[k++] == '-' ? -1.0 : 1.0;
    std::string rest = low.substr(k);
    if (rest == "inf" || rest == "infinity") {
        out = sign * std::numeric_limits<double>::infinity();
        return true;
    }
    if (rest == "nan") {
        out = std::copysign(std::numeric_limits<double>::quiet_NaN(), sign);
        return true;
    }
    std::string clean;
    bool digit_before = false, any_digit = false, seen_dot = false, seen_e = false;
    for (size_t j = 0; j < rest.size(); ++j) {
        char c = rest[j];
        if (c >= '0' && c <= '9') {
            clean.push_back(c);
            digit_before = any_digit = true;
        } else if (c == '_') {
            if (!digit_before || j + 1 >= rest.size() || rest[j + 1] < '0' || rest[j + 1] > '9') return false;
            digit_before = false;
        } else if (c == '.' && !seen_dot && !seen_e) {
            clean.push_back(c);
            seen_dot = true;
            digit_before = false;
        } else if (c == 'e' && !seen_e && any_digit) {
            clean.push_back(c);
            seen_e = true;
            digit_before = false;
            if (j + 1 < rest.size() && (rest[j + 1] == '+' || rest[j + 1] == '-')) clean.push_back(rest[++j]);
            if (j + 1 >= rest.size()) return false;
        } else {
            return false;
        }
    }
    if (!any_digit) return false;
    char* end = nullptr;
    double v = std::strtod(clean.c_str(), &end);
    if (end == clean.c_str() || *end != '\0') return false;
    out = sign * v;
    return true;
}

// str(OSError) for a failed open, with the exception's class name in front, as the writer records it
std::string oserror_text(int err, const std::string& path) {
    const char* cls = "OSError";
    if (err == ENOENT) cls = "FileNotFoundError";
    else if (err == EACCES || err == EPERM) cls = "PermissionError";
    else if (err == EISDIR) cls = "IsADirectoryError";
    else if (err == ENOTDIR) cls = "NotADirectoryError";
    else if (err == EEXIST) cls = "FileExistsError";
    return std::string(cls) + ": [Errno " + std::to_string(err) + "] " + std::strerror(err) + ": " + pyfmt::repr_str(path);
}

}  // namespace

const char* kind_name(uint8_t k) {
    switch (k) {
        case K_NONE: return "none";
        case K_BOOL: return "bool";
        case K_INT64: return "int64";
        case K_FLOAT64: return "float64";
        case K_TEXT: return "text";
    }
    return "?";
}

int64_t monotonic_ns() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<int64_t>(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
}

uint8_t kind_of(const Value& v) {
    switch (v.index()) {
        case 0: return K_TEXT;            // None: treated as text
        case 1: return K_BOOL;
        case 2: return K_INT64;
        case 3: return K_FLOAT64;
        case 4: return K_TEXT;
        default: {
            const Exotic& x = std::get<Exotic>(v);
            if (x.type_name == "int") return K_INT64;       // a Python int past 64 bits
            throw TypeError("unsupported topic value type: " + x.type_name);
        }
    }
}

bool encode_value(uint8_t kind, const Value& v, std::string& out, std::string& err) {
    switch (kind) {
        case K_NONE:
            return true;
        case K_BOOL: {                    // struct.pack("<B", int(bool(value)))
            bool t = false;
            switch (v.index()) {
                case 0: t = false; break;
                case 1: t = std::get<bool>(v); break;
                case 2: t = std::get<int64_t>(v) != 0; break;
                case 3: t = std::get<double>(v) != 0.0; break;       // NaN is true
                case 4: t = !std::get<std::string>(v).empty(); break;
                default: t = std::get<Exotic>(v).truth; break;
            }
            out.push_back(static_cast<char>(t ? 1 : 0));
            return true;
        }
        case K_INT64: {                   // 0 if value in (None, "") else int(value); TypeError/ValueError -> 0
            int64_t i = 0;
            switch (v.index()) {
                case 0: break;
                case 1: i = std::get<bool>(v) ? 1 : 0; break;
                case 2: i = std::get<int64_t>(v); break;
                case 3: {
                    double d = std::get<double>(v);
                    if (std::isnan(d)) break;                        // ValueError -> 0
                    if (std::isinf(d)) {
                        err = "OverflowError: cannot convert float infinity to integer";
                        return false;
                    }
                    d = std::trunc(d);
                    if (d >= 9223372036854775808.0 || d < -9223372036854775808.0) {
                        err = "error: argument out of range";
                        return false;
                    }
                    i = static_cast<int64_t>(d);
                    break;
                }
                case 4: {
                    const std::string& s = std::get<std::string>(v);
                    if (s.empty()) break;
                    int rc = py_int(s, i);
                    if (rc == 1) i = 0;
                    if (rc == 2) {
                        err = "error: argument out of range";
                        return false;
                    }
                    break;
                }
                default: {
                    const Exotic& x = std::get<Exotic>(v);
                    if (x.int_overflow) {
                        err = "error: argument out of range";
                        return false;
                    }
                    if (!x.int_error.empty()) {
                        err = x.int_error;
                        return false;
                    }
                    i = x.has_int ? x.i : 0;
                    break;
                }
            }
            put<int64_t>(out, i);
            return true;
        }
        case K_FLOAT64: {                 // nan if value in (None, "") else float(value); errors -> nan
            double d = std::numeric_limits<double>::quiet_NaN();
            switch (v.index()) {
                case 0: break;
                case 1: d = std::get<bool>(v) ? 1.0 : 0.0; break;
                case 2: d = static_cast<double>(std::get<int64_t>(v)); break;
                case 3: d = std::get<double>(v); break;
                case 4: {
                    const std::string& s = std::get<std::string>(v);
                    double p;
                    if (!s.empty() && py_float(s, p)) d = p;
                    break;
                }
                default: {
                    const Exotic& x = std::get<Exotic>(v);
                    if (!x.float_error.empty()) {
                        err = x.float_error;
                        return false;
                    }
                    if (x.has_float) d = x.f;
                    break;
                }
            }
            put<double>(out, d);
            return true;
        }
        case K_TEXT: {                    // _text(value): None -> b"", bytes as they are, else str(value)
            std::string t;
            switch (v.index()) {
                case 0: break;
                case 1: t = pyfmt::b(std::get<bool>(v)); break;
                case 2: t = std::to_string(std::get<int64_t>(v)); break;
                case 3: t = pyfmt::repr(std::get<double>(v)); break;
                case 4: t = std::get<std::string>(v); break;
                default: t = std::get<Exotic>(v).text; break;
            }
            if (t.size() > 0xFFFFFFFFull) {
                err = "ValueError: topic text value exceeds 4 GiB";
                return false;
            }
            put<uint32_t>(out, static_cast<uint32_t>(t.size()));
            out += t;
            return true;
        }
    }
    err = "ValueError: unknown field type " + std::to_string(kind);
    return false;
}

// ---------------------------------------------------------------------------- Stats ---
std::string Stats::json() const {
    std::string o = "{";
    o += "\"accepted_records\":" + std::to_string(accepted);
    o += ",\"created_monotonic_ns\":" + std::to_string(created_ns);
    o += ",\"dropped_records\":{";
    bool first = true;
    for (const auto& kv : dropped) {
        o += (first ? "" : ",") + pyfmt::json_str(kv.first) + ":" + std::to_string(kv.second);
        first = false;
    }
    o += "}";
    o += ",\"finished_monotonic_ns\":" + (finished_ns ? std::to_string(*finished_ns) : std::string("null"));
    o += ",\"format\":\"aigplog\"";
    o += ",\"path\":" + pyfmt::json_str(path);
    o += ",\"queue_capacity_records\":" + std::to_string(queue_capacity);
    o += ",\"queue_high_water_records\":" + std::to_string(queue_high_water);
    o += ",\"topics\":{";
    first = true;
    for (const auto& kv : topics) {
        const TopicSpec& s = kv.second;
        o += (first ? "" : ",") + pyfmt::json_str(kv.first) + ":{\"fields\":[";
        for (size_t k = 0; k < s.fields.size(); ++k) o += (k ? "," : "") + pyfmt::json_str(s.fields[k]);
        o += "],\"id\":" + std::to_string(s.id) + ",\"types\":[";
        for (size_t k = 0; k < s.kinds.size(); ++k) o += std::string(k ? "," : "") + "\"" + kind_name(s.kinds[k]) + "\"";
        o += "]}";
        first = false;
    }
    o += "}";
    o += ",\"version\":" + std::to_string(VERSION);
    o += ",\"write_errors\":" + std::to_string(write_errors);
    o += ",\"writer_error\":" + (writer_error ? pyfmt::json_str(*writer_error) : std::string("null"));
    o += ",\"written_records\":" + std::to_string(written);
    return o + "}";
}

// ---------------------------------------------------------------------- TopicLogger ---
TopicLogger::TopicLogger(std::string path, Options opt, std::optional<int64_t> created_ns)
    : path_(std::move(path)), opt_(opt), created_ns_(created_ns ? *created_ns : monotonic_ns()) {
    if (opt_.queue_records < 1) throw ValueError("queue_records must be positive");
    opt_.flush_every_s = std::max(0.0, opt_.flush_every_s);
    opt_.fsync_every_s = std::max(0.0, opt_.fsync_every_s);
    thread_ = std::thread([this] { writer(); });
}

TopicLogger::~TopicLogger() {
    try {
        close();
    } catch (...) {
    }
    if (thread_.joinable()) thread_.join();
}

bool TopicLogger::publish(const std::string& topic, const std::vector<std::string>& fields, std::vector<Value> values,
                          std::optional<int64_t> timestamp_ns) {
    if (topic.empty() || fields.empty() || fields.size() != values.size())
        throw ValueError("topic needs a name and equally sized, non-empty fields/values");
    int64_t ts = timestamp_ns ? *timestamp_ns : monotonic_ns();
    std::lock_guard<std::mutex> lk(mu_);
    if (!accepting_) return false;
    auto it = topics_.find(topic);
    if (it == topics_.end()) {
        TopicSpec spec;
        spec.id = static_cast<uint16_t>(topics_.size() + 1);
        spec.name = topic;
        spec.fields = fields;
        for (const Value& v : values) spec.kinds.push_back(kind_of(v));   // TypeError: nothing registered
        it = topics_.emplace(topic, std::move(spec)).first;
        sequence_[topic] = 0;
    } else if (it->second.fields != fields) {
        throw ValueError("topic " + pyfmt::repr_str(topic) + " changed fields; schemas are immutable");
    }
    uint64_t seq = ++sequence_[topic];
    if (q_.size() >= opt_.queue_records) {
        ++dropped_[topic];
        return false;
    }
    q_.push_back(Sample{&it->second, ts, seq, std::move(values)});
    ++accepted_;
    max_depth_ = std::max(max_depth_, q_.size());
    cv_.notify_one();
    return true;
}

Stats TopicLogger::stats_locked() const {
    Stats s;
    s.path = path_;
    s.created_ns = created_ns_;
    s.finished_ns = finished_ns_;
    s.queue_capacity = opt_.queue_records;
    s.queue_high_water = max_depth_;
    s.accepted = accepted_;
    s.written = written_;
    s.write_errors = write_errors_;
    s.dropped = dropped_;
    s.writer_error = error_;
    s.topics = topics_;
    return s;
}

Stats TopicLogger::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return stats_locked();
}

Stats TopicLogger::close(std::optional<int64_t> finished_ns) {
    std::unique_lock<std::mutex> lk(mu_);
    if (closed_) return stats_locked();
    accepting_ = false;
    finished_ns_ = finished_ns ? *finished_ns : monotonic_ns();
    // every accepted sample precedes the trailer: the writer drains the queue, then stops
    stop_ = true;
    cv_.notify_all();
    if (writer_done_) q_.clear();                 // the writer died (the file never opened): nothing to wait for
    bool done = done_cv_.wait_for(lk, std::chrono::seconds(30), [this] { return writer_done_; });
    closed_ = true;
    if (!done) {
        if (!error_) error_ = "writer did not stop within 30 seconds";
        Stats s = stats_locked();
        lk.unlock();
        thread_.detach();
        return s;
    }
    Stats s = stats_locked();
    lk.unlock();
    if (thread_.joinable()) thread_.join();
    return s;
}

void TopicLogger::writer() {
    auto fail = [this](const std::string& what) {
        std::lock_guard<std::mutex> lk(mu_);
        ++write_errors_;
        error_ = what;
        writer_done_ = true;
        done_cv_.notify_all();
    };
    FILE* fh = std::fopen(path_.c_str(), "wb");
    if (fh == nullptr) {
        fail(oserror_text(errno, path_));
        return;
    }
    std::setvbuf(fh, nullptr, _IOFBF, 1024 * 1024);
    auto record = [fh](char tag, const std::string& payload) {
        std::string h(1, tag);
        put<uint32_t>(h, static_cast<uint32_t>(payload.size()));
        return std::fwrite(h.data(), 1, h.size(), fh) == h.size() &&
               std::fwrite(payload.data(), 1, payload.size(), fh) == payload.size();
    };
    {
        std::string h(MAGIC, 8);
        h.push_back(static_cast<char>(VERSION));
        h.append(7, '\0');
        put<uint64_t>(h, static_cast<uint64_t>(created_ns_));
        std::fwrite(h.data(), 1, h.size(), fh);
    }
    std::set<uint16_t> registered;
    using clock = std::chrono::steady_clock;
    auto last_flush = clock::now(), last_sync = last_flush;
    auto secs = [](clock::duration d) { return std::chrono::duration<double>(d).count(); };
    for (;;) {
        Sample item;
        bool have = false;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait_for(lk, std::chrono::milliseconds(100), [this] { return !q_.empty() || stop_; });
            if (!q_.empty()) {
                item = std::move(q_.front());
                q_.pop_front();
                have = true;
            } else if (stop_) {
                break;
            }
        }
        if (have) {
            std::string err;
            bool ok = true;
            if (!registered.count(item.spec->id)) {
                std::string body;
                put<uint16_t>(body, item.spec->id);
                try {
                    put_text16(body, item.spec->name);
                    put<uint16_t>(body, static_cast<uint16_t>(item.spec->fields.size()));
                    for (size_t k = 0; k < item.spec->fields.size(); ++k) {
                        put_text16(body, item.spec->fields[k]);
                        body.push_back(static_cast<char>(item.spec->kinds[k]));
                    }
                    if (!record('S', body)) {
                        ok = false;
                        err = std::string("OSError: [Errno ") + std::to_string(errno) + "] " + std::strerror(errno);
                    } else {
                        registered.insert(item.spec->id);
                    }
                } catch (const ValueError& e) {
                    ok = false;
                    err = std::string("ValueError: ") + e.what();
                }
            }
            if (ok) {
                std::string body;
                put<uint16_t>(body, item.spec->id);
                put<uint64_t>(body, static_cast<uint64_t>(item.ts));
                put<uint64_t>(body, item.seq);
                for (size_t k = 0; ok && k < item.values.size(); ++k)
                    ok = encode_value(item.spec->kinds[k], item.values[k], body, err);
                if (ok && !record('D', body)) {
                    ok = false;
                    err = std::string("OSError: [Errno ") + std::to_string(errno) + "] " + std::strerror(errno);
                }
            }
            std::lock_guard<std::mutex> lk(mu_);
            if (ok) {
                ++written_;
            } else {                              // one bad record does not end the flight's logging
                ++write_errors_;
                error_ = err;
            }
        }
        auto now = clock::now();
        if (opt_.flush_every_s == 0.0 || secs(now - last_flush) >= opt_.flush_every_s) {
            std::fflush(fh);
            last_flush = now;
        }
        if (opt_.fsync_every_s == 0.0 || secs(now - last_sync) >= opt_.fsync_every_s) {
            std::fflush(fh);
            fsync(fileno(fh));
            last_sync = now;
        }
    }
    std::string trailer;
    {
        std::lock_guard<std::mutex> lk(mu_);
        trailer = stats_locked().json();
    }
    record('T', trailer);
    std::fflush(fh);
    fsync(fileno(fh));
    std::fclose(fh);
    std::lock_guard<std::mutex> lk(mu_);
    writer_done_ = true;
    done_cv_.notify_all();
}

// ------------------------------------------------------------------------ LogReader ---
namespace {

template <typename T>
T get(const std::string& d, size_t off) {
    T v;
    std::memcpy(&v, d.data() + off, sizeof(T));
    return v;
}

std::string text16(const std::string& d, size_t& off) {
    if (off + 2 > d.size()) throw ValueError("truncated text length");
    size_t n = get<uint16_t>(d, off);
    off += 2;
    if (off + n > d.size()) throw ValueError("truncated text");
    std::string s = d.substr(off, n);
    off += n;
    return s;
}

}  // namespace

LogReader::LogReader(const std::string& path, bool stop_on_truncated) : stop_(stop_on_truncated) {
    fh_ = std::fopen(path.c_str(), "rb");
    if (fh_ == nullptr) throw std::runtime_error(oserror_text(errno, path));
}

LogReader::~LogReader() {
    if (fh_ != nullptr) std::fclose(fh_);
}

bool LogReader::next(Record& r) {
    if (ended_) return false;
    try {
        if (!next_raw(r)) {
            ended_ = true;
            return false;
        }
        ++count_;
        return true;
    } catch (const ValueError& e) {
        ended_ = true;
        if (!stop_ || count_ == 0) throw;
        r = Record();
        r.type = Record::TRUNCATED;
        r.records = count_;
        r.error = e.what();
        return true;
    }
}

bool LogReader::next_raw(Record& r) {
    r = Record();
    if (!header_done_) {
        char h[24];
        if (std::fread(h, 1, sizeof h, fh_) != sizeof h) throw ValueError("not an AIGP topic log (truncated header)");
        uint8_t version = static_cast<uint8_t>(h[8]);
        if (std::memcmp(h, MAGIC, 8) != 0 || version != VERSION)
            throw ValueError("unsupported AIGP topic log: magic=" + pyfmt::repr_str(std::string(h, 8)) +
                             ", version=" + std::to_string(version));
        uint64_t created;
        std::memcpy(&created, h + 16, 8);
        header_done_ = true;
        r.type = Record::HEADER;
        r.version = version;
        r.created_ns = static_cast<int64_t>(created);
        return true;
    }
    char h[5];
    size_t got = std::fread(h, 1, sizeof h, fh_);
    if (got == 0) return false;
    if (got != sizeof h) throw ValueError("truncated record header");
    char tag = h[0];
    uint32_t size;
    std::memcpy(&size, h + 1, 4);
    std::string d(size, '\0');
    if (size && std::fread(&d[0], 1, size, fh_) != size) throw ValueError("truncated record payload");
    if (tag == 'S') {
        if (d.size() < 2) throw ValueError("truncated schema");
        TopicSpec spec;
        spec.id = get<uint16_t>(d, 0);
        size_t off = 2;
        spec.name = text16(d, off);
        if (off + 2 > d.size()) throw ValueError("truncated schema field count");
        size_t n = get<uint16_t>(d, off);
        off += 2;
        for (size_t k = 0; k < n; ++k) {
            spec.fields.push_back(text16(d, off));
            if (off + 1 > d.size()) throw ValueError("truncated schema type");
            uint8_t kind = static_cast<uint8_t>(d[off++]);
            if (kind > K_TEXT) throw ValueError("unknown schema type " + std::to_string(kind));
            spec.kinds.push_back(kind);
        }
        if (off != d.size()) throw ValueError("extra bytes in schema");
        r.type = Record::SCHEMA;
        r.topic = spec.name;
        r.topic_id = spec.id;
        r.fields = spec.fields;
        r.kinds = spec.kinds;
        schemas_[spec.id] = std::move(spec);
        return true;
    }
    if (tag == 'D') {
        if (d.size() < 18) throw ValueError("truncated data record");
        uint16_t id = get<uint16_t>(d, 0);
        auto it = schemas_.find(id);
        if (it == schemas_.end()) throw ValueError("data record refers to unknown topic id " + std::to_string(id));
        const TopicSpec& spec = it->second;
        r.type = Record::DATA;
        r.topic = spec.name;
        r.topic_id = id;
        r.fields = spec.fields;
        r.kinds = spec.kinds;
        r.timestamp_ns = static_cast<int64_t>(get<uint64_t>(d, 2));
        r.sequence = get<uint64_t>(d, 10);
        size_t off = 18;
        for (uint8_t kind : spec.kinds) {
            switch (kind) {
                case K_NONE:
                    r.values.emplace_back(None{});
                    break;
                case K_BOOL:
                    if (off + 1 > d.size()) throw ValueError("truncated bool");
                    r.values.emplace_back(d[off] != 0);
                    off += 1;
                    break;
                case K_INT64:
                    if (off + 8 > d.size()) throw ValueError("truncated int64");
                    r.values.emplace_back(get<int64_t>(d, off));
                    off += 8;
                    break;
                case K_FLOAT64:
                    if (off + 8 > d.size()) throw ValueError("truncated float64");
                    r.values.emplace_back(get<double>(d, off));
                    off += 8;
                    break;
                default: {
                    if (off + 4 > d.size()) throw ValueError("truncated text length");
                    size_t n = get<uint32_t>(d, off);
                    off += 4;
                    if (off + n > d.size()) throw ValueError("truncated text");
                    r.values.emplace_back(d.substr(off, n));
                    off += n;
                }
            }
        }
        if (off != d.size()) throw ValueError("extra bytes in data record");
        return true;
    }
    if (tag == 'T') {
        r.type = Record::STATS;
        r.stats_json = d;
        return true;
    }
    throw ValueError("unknown record tag " + pyfmt::repr_str(std::string(1, tag)));
}

// ---------------------------------------------------------------------- PrerollRing ---
PrerollRing::PrerollRing(double horizon_s) : horizon_ns_(static_cast<int64_t>(horizon_s * 1e9)) {}

bool PrerollRing::publish(const std::string& topic, const std::vector<std::string>& fields, std::vector<Value> values,
                          std::optional<int64_t> timestamp_ns) {
    int64_t t = timestamp_ns ? *timestamp_ns : monotonic_ns();
    std::lock_guard<std::mutex> lk(mu_);
    items_.push_back(Item{t, topic, fields, std::move(values)});
    int64_t cutoff = t - horizon_ns_;
    while (!items_.empty() && items_.front().t < cutoff) items_.pop_front();
    return true;
}

std::pair<long, double> PrerollRing::drain(TopicLogger& log, int64_t t_from_ns) {
    std::vector<Item> items;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (const Item& it : items_)
            if (it.t >= t_from_ns) items.push_back(it);
    }
    std::stable_sort(items.begin(), items.end(), [](const Item& a, const Item& b) { return a.t < b.t; });
    long n = 0;
    for (Item& it : items) {
        try {
            log.publish(it.topic, it.fields, it.values, it.t);
            ++n;
        } catch (const ValueError&) {
            // a schema the run already fixed differently; skip
        }
    }
    double span = items.size() > 1 ? static_cast<double>(items.back().t - items.front().t) / 1e9 : 0.0;
    return {n, span};
}

size_t PrerollRing::size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return items_.size();
}

// ------------------------------------------------------------------ run directories ---
namespace fs = std::filesystem;

std::string expand_user(const std::string& path) {
    if (path.empty() || path[0] != '~') return path;
    size_t slash = path.find('/');
    std::string user = path.substr(1, slash == std::string::npos ? std::string::npos : slash - 1);
    const passwd* pw = user.empty() ? getpwuid(getuid()) : getpwnam(user.c_str());
    if (pw == nullptr || pw->pw_dir == nullptr) return path;
    std::string home = pw->pw_dir;
    while (home.size() > 1 && home.back() == '/') home.pop_back();
    return home + (slash == std::string::npos ? "" : path.substr(slash));
}

namespace {

std::string abs_norm(const std::string& p) {
    std::string s = fs::absolute(fs::path(p)).lexically_normal().string();
    while (s.size() > 1 && s.back() == '/') s.pop_back();
    return s;
}

// NUM_RE: ^(\d{4})(?:_|\.|$)
bool run_number(const std::string& name, long& n) {
    if (name.size() < 4) return false;
    for (int k = 0; k < 4; ++k)
        if (name[k] < '0' || name[k] > '9') return false;
    if (name.size() > 4 && name[4] != '_' && name[4] != '.') return false;
    n = std::stol(name.substr(0, 4));
    return true;
}

long read_counter(const std::string& base) {
    FILE* f = std::fopen(counter_path(base).c_str(), "rb");
    if (f == nullptr) return 0;
    char buf[64];
    size_t k = std::fread(buf, 1, sizeof buf - 1, f);
    std::fclose(f);
    std::string s = strip(std::string(buf, k));
    if (s.empty()) return 0;
    int64_t v = 0;
    return py_int(s, v) == 0 ? static_cast<long>(v) : 0;
}

void write_counter(const std::string& base, long n) {
    std::string path = counter_path(base), tmp = path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (f == nullptr) return;                     // numbering still follows the directory contents
    std::fprintf(f, "%ld\n", n);
    std::fclose(f);
    std::rename(tmp.c_str(), path.c_str());
}

}  // namespace

std::string counter_path(const std::string& base) {
    std::string b = abs_norm(expand_user(base));
    if (b == "/") return "._counter";            // os.path: rstrip leaves "", whose dirname and basename are ""
    size_t slash = b.rfind('/');
    std::string dir = slash == std::string::npos ? "" : b.substr(0, slash);
    std::string leaf = slash == std::string::npos ? b : b.substr(slash + 1);
    if (dir.empty()) dir = "/";
    return (dir == "/" ? "/" : dir + "/") + "." + leaf + "_counter";
}

std::string make_run_dir(const std::string& base_in, const std::string& name) {
    std::string base = expand_user(base_in);
    fs::create_directories(base);
    auto numbers = [&base]() {
        std::vector<long> out;
        for (const auto& e : fs::directory_iterator(base)) {
            long n;
            if (run_number(e.path().filename().string(), n)) out.push_back(n);
        }
        return out;
    };
    long highest = 0;
    for (long n : numbers()) highest = std::max(highest, n);
    long n = std::max(read_counter(base), highest) + 1;
    std::string path;
    for (;; ++n) {
        char stem[32];
        std::snprintf(stem, sizeof stem, "%04ld", n);
        path = base + "/" + stem + (name.empty() ? "" : "_" + name);
        auto have = numbers();
        if (std::find(have.begin(), have.end(), n) != have.end()) continue;
        std::error_code ec;
        fs::path p(path);
        if (p.has_parent_path()) fs::create_directories(p.parent_path(), ec);
        if (mkdir(path.c_str(), 0777) == 0) break;
        if (errno != EEXIST) throw std::runtime_error(oserror_text(errno, path));
    }
    write_counter(base, n);
    return path;
}

// ------------------------------------------------------------------------ FlightLog ---
FlightLog::FlightLog(const std::string& base, double preroll, bool echo_, Options topic_opt)
    : base_dir(expand_user(base)), preroll_s(preroll), echo(echo_), topic_opt_(topic_opt), ring_(preroll + 1.0) {}

FlightLog::~FlightLog() {
    if (events_f_ != nullptr) std::fclose(events_f_);
}

bool FlightLog::publish(const std::string& topic, const std::vector<std::string>& fields, std::vector<Value> values,
                        std::optional<int64_t> timestamp_ns) {
    int64_t ts = timestamp_ns ? *timestamp_ns : monotonic_ns();
    std::lock_guard<std::recursive_mutex> lk(mu_);
    last_pub_t = static_cast<double>(ts) / 1e9;
    if (topic_) {
        try {
            return topic_->publish(topic, fields, std::move(values), ts);
        } catch (const ValueError&) {
            ++schema_errors;
            return false;
        }
    }
    return ring_.publish(topic, fields, std::move(values), ts);
}

void FlightLog::pub(const std::string& topic, const std::vector<std::string>& fields, std::vector<Value> values,
                    std::optional<double> t) {
    publish(topic, fields, std::move(values),
            t ? std::optional<int64_t>(static_cast<int64_t>(*t * 1e9)) : std::nullopt);
}

bool FlightLog::console_wants(const std::string& kind, const std::string& detail) const {
    // a frame_decision (one per camera frame from GSC, and the detector's overruns) is never on the console, at any `console`:
    // 30 lines a second buried the phases (Alexander 2026-12-08). events.txt and the event topic keep every one (runlog.py's twin)
    if (kind == "frame_decision") return false;
    if (console != "problems" || (kind != "check" && kind != "verdict_at_arm")) return true;
    return detail.rfind("PASS", 0) != 0;
}

std::string FlightLog::event_line(double t, const std::string& kind, const std::string& detail) {
    char head[64];
    std::snprintf(head, sizeof head, "%10.3f %-14s ", t, kind.c_str());
    std::string line = std::string(head) + detail;
    std::lock_guard<std::recursive_mutex> lk(mu_);
    lines_.emplace_back(t, line);
    while (!lines_.empty() && t - lines_.front().first > preroll_s + 1.0) lines_.pop_front();
    if (events_f_ != nullptr) {
        std::fputs((line + "\n").c_str(), events_f_);
        std::fflush(events_f_);
    }
    return line;
}

void FlightLog::event(double t, const std::string& kind, const std::string& detail) {
    if (echo && console_wants(kind, detail)) {
        char head[64];
        std::snprintf(head, sizeof head, "%10.3f %-14s ", t, kind.c_str());
        std::fputs((std::string(head) + detail + "\n").c_str(), stdout);
        std::fflush(stdout);
    }
    event_line(t, kind, detail);
    pub("event", {"kind", "detail"}, {Value(kind), Value(detail)}, t);
}

bool FlightLog::is_open() const {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    return topic_ != nullptr;
}

std::string FlightLog::run_dir() const {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    return run_dir_;
}

FlightLog::Opened FlightLog::open(const std::string& name, double t_from, std::optional<int64_t> created_ns) {
    Opened o;
    o.run_dir = make_run_dir(base_dir, name);
    auto topic = std::make_unique<TopicLogger>(o.run_dir + "/flight.aigplog", topic_opt_, created_ns);
    FILE* ef = std::fopen((o.run_dir + "/events.txt").c_str(), "ab");
    if (ef == nullptr) throw std::runtime_error(oserror_text(errno, o.run_dir + "/events.txt"));
    std::lock_guard<std::recursive_mutex> lk(mu_);
    auto r = ring_.drain(*topic, static_cast<int64_t>(t_from * 1e9));
    o.n = r.first;
    o.span = r.second;
    for (const auto& tl : lines_)
        if (tl.first >= t_from) std::fputs((tl.second + "\n").c_str(), ef);
    std::fflush(ef);
    topic_ = std::move(topic);
    events_f_ = ef;
    run_dir_ = o.run_dir;
    return o;
}

std::optional<std::pair<std::string, Stats>> FlightLog::close(std::optional<int64_t> finished_ns) {
    std::unique_ptr<TopicLogger> topic;
    FILE* ef;
    std::string dir;
    {
        std::lock_guard<std::recursive_mutex> lk(mu_);
        topic = std::move(topic_);
        ef = events_f_;
        dir = run_dir_;
        events_f_ = nullptr;
        run_dir_.clear();
    }
    if (!topic) return std::nullopt;
    Stats s = topic->close(finished_ns);
    if (ef != nullptr) std::fclose(ef);
    return std::make_pair(dir, s);
}

void FlightLog::write_meta(const std::string& run_dir, const std::string& json_text) {
    FILE* f = std::fopen((run_dir + "/meta.json").c_str(), "wb");
    if (f == nullptr) throw std::runtime_error(oserror_text(errno, run_dir + "/meta.json"));
    std::fwrite(json_text.data(), 1, json_text.size(), f);
    std::fflush(f);
    ::fsync(fileno(f));
    std::fclose(f);
}

double FlightLog::disk_free_gb() const {
    fs::create_directories(base_dir);
    struct statvfs sv;
    if (statvfs(base_dir.c_str(), &sv) != 0) throw std::runtime_error(oserror_text(errno, base_dir));
    return static_cast<double>(sv.f_bavail) * static_cast<double>(sv.f_frsize) / 1e9;
}

}  // namespace aigplog
