// topic_log.hpp -- the logging module in C++: stage 5 of the C++ port
// (docs/architecture/cpp-port-and-ros2.md, module 7).
//
//   TopicLogger   onboard/topic_log.py AsyncTopicLogger: the .aigplog sink. The file format is
//                 unchanged, byte for byte, so export_aigplog.py and pad_run_report.py read both.
//   LogReader     topic_log.iter_records
//   PrerollRing   sysid_logger.PrerollRing: the records of the seconds before a run opens
//   make_run_dir  run_dirs.make_run_dir: NNNN_name, the counter beside the directory
//   FlightLog     seqlib/runlog.py FlightLog: the ring until a run opens, then the file; events.txt
//
// The Python face is onboard/seqlib/native_log.py (start_sequence --native-log on). A value is
// what the Python publishes -- None, bool, int, float, str/bytes -- and is encoded by the
// topic's kinds, fixed by its first accepted publication, with the Python's own conversions.
// No environment variable is read: the home directory comes from the password database.
#pragma once

#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

namespace aigplog {

enum Kind : uint8_t { K_NONE = 0, K_BOOL = 1, K_INT64 = 2, K_FLOAT64 = 3, K_TEXT = 4 };
const char* kind_name(uint8_t k);

struct None {};
// A Python value of another type (numpy scalars, big ints, ...): what the Python's int(), float(),
// bool() and str() of it gave, taken when it was published. As a topic's first value it is the
// Python's TypeError.
struct Exotic {
    std::string type_name;
    bool has_int = false, int_overflow = false;
    int64_t i = 0;
    std::string int_error;       // "OverflowError: ..." when int() raised something the writer does not absorb
    bool has_float = false;
    double f = 0.0;
    std::string float_error;     // the same for float()
    bool truth = false;
    std::string text;
};
using Value = std::variant<None, bool, int64_t, double, std::string, Exotic>;

struct ValueError : std::runtime_error {      // the Python's ValueError (FlightLog counts it as a schema error)
    using std::runtime_error::runtime_error;
};
struct TypeError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct TopicSpec {
    uint16_t id = 0;
    std::string name;
    std::vector<std::string> fields;
    std::vector<uint8_t> kinds;
};

struct Stats {
    std::string path;
    int64_t created_ns = 0;
    std::optional<int64_t> finished_ns;
    size_t queue_capacity = 0, queue_high_water = 0;
    uint64_t accepted = 0, written = 0, write_errors = 0;
    std::map<std::string, uint64_t> dropped;
    std::optional<std::string> writer_error;
    std::map<std::string, TopicSpec> topics;
    // json.dumps(stats, sort_keys=True, separators=(",", ":")): the file's trailer
    std::string json() const;
};

struct Options {
    size_t queue_records = 16384;
    double flush_every_s = 1.0;
    double fsync_every_s = 5.0;
};

int64_t monotonic_ns();                          // CLOCK_MONOTONIC, as time.monotonic_ns()
uint8_t kind_of(const Value& v);                 // topic_log._kind; throws TypeError
// topic_log._encode_value appended to `out`; false with `err` set where the Python raised in
// the writer (the record is skipped and counted as a write error)
bool encode_value(uint8_t kind, const Value& v, std::string& out, std::string& err);

class TopicLogger {
   public:
    TopicLogger(std::string path, Options opt = {}, std::optional<int64_t> created_ns = std::nullopt);
    ~TopicLogger();
    TopicLogger(const TopicLogger&) = delete;
    TopicLogger& operator=(const TopicLogger&) = delete;

    // False when the record was dropped (queue full, or closed). Never waits on the disk.
    // ValueError: no name, no fields, sizes differ, or the topic's fields changed.
    bool publish(const std::string& topic, const std::vector<std::string>& fields, std::vector<Value> values,
                 std::optional<int64_t> timestamp_ns = std::nullopt);
    Stats close(std::optional<int64_t> finished_ns = std::nullopt);
    Stats stats() const;
    const std::string& path() const { return path_; }

   private:
    struct Sample {
        const TopicSpec* spec;
        int64_t ts;
        uint64_t seq;
        std::vector<Value> values;
    };
    void writer();
    Stats stats_locked() const;

    std::string path_;
    Options opt_;
    mutable std::mutex mu_;
    std::condition_variable cv_, done_cv_;
    std::deque<Sample> q_;
    bool stop_ = false, writer_done_ = false;
    std::map<std::string, TopicSpec> topics_;     // node-based: a spec's address is stable
    std::map<std::string, uint64_t> sequence_, dropped_;
    uint64_t accepted_ = 0, written_ = 0, write_errors_ = 0;
    size_t max_depth_ = 0;
    std::optional<std::string> error_;
    bool accepting_ = true, closed_ = false;
    int64_t created_ns_;
    std::optional<int64_t> finished_ns_;
    std::thread thread_;
};

// ---- the reader (topic_log.iter_records) --------------------------------------------------
struct Record {
    enum Type { HEADER, SCHEMA, DATA, STATS, TRUNCATED } type = HEADER;
    int version = 0;                 // HEADER
    int64_t created_ns = 0;          // HEADER
    std::string topic;               // SCHEMA, DATA
    uint16_t topic_id = 0;
    std::vector<std::string> fields; // SCHEMA, DATA
    std::vector<uint8_t> kinds;      // SCHEMA, DATA
    int64_t timestamp_ns = 0;        // DATA
    uint64_t sequence = 0;           // DATA
    std::vector<Value> values;       // DATA (None, bool, int64, double, text)
    std::string stats_json;          // STATS: the trailer's text
    uint64_t records = 0;            // TRUNCATED: how many came before the damage
    std::string error;               // TRUNCATED
};

class LogReader {
   public:
    // stop_on_truncated: a damaged tail yields one TRUNCATED record and ends (when at least one
    // record came before it); otherwise the damage throws ValueError
    explicit LogReader(const std::string& path, bool stop_on_truncated = false);
    ~LogReader();
    bool next(Record& r);

   private:
    bool next_raw(Record& r);
    FILE* fh_ = nullptr;
    bool stop_, header_done_ = false, ended_ = false;
    uint64_t count_ = 0;
    std::map<uint16_t, TopicSpec> schemas_;
};

// ---- the pre-roll ring ------------------------------------------------------------------------
class PrerollRing {
   public:
    explicit PrerollRing(double horizon_s);
    bool publish(const std::string& topic, const std::vector<std::string>& fields, std::vector<Value> values,
                 std::optional<int64_t> timestamp_ns = std::nullopt);
    // every record at or after t_from_ns into `log`, in time order: (count, span_s)
    std::pair<long, double> drain(TopicLogger& log, int64_t t_from_ns);
    size_t size() const;

   private:
    struct Item {
        int64_t t;
        std::string topic;
        std::vector<std::string> fields;
        std::vector<Value> values;
    };
    int64_t horizon_ns_;
    std::deque<Item> items_;
    mutable std::mutex mu_;
};

// ---- run directories (run_dirs.py) ----------------------------------------------------------
std::string expand_user(const std::string& path);
std::string counter_path(const std::string& base);
std::string make_run_dir(const std::string& base, const std::string& name);

// ---- the session's records (seqlib/runlog.py FlightLog) --------------------------------------
class FlightLog {
   public:
    FlightLog(const std::string& base_dir, double preroll_s, bool echo = true, Options topic_opt = {});
    ~FlightLog();

    bool publish(const std::string& topic, const std::vector<std::string>& fields, std::vector<Value> values,
                 std::optional<int64_t> timestamp_ns = std::nullopt);
    void pub(const std::string& topic, const std::vector<std::string>& fields, std::vector<Value> values,
             std::optional<double> t = std::nullopt);
    // whether a line reaches the console (--console problems: a check only when it is not a PASS)
    bool console_wants(const std::string& kind, const std::string& detail) const;
    // the line of events.txt for this event: kept for the next run's pre-roll, written when a run is open
    std::string event_line(double t, const std::string& kind, const std::string& detail);
    // event_line, the console, and the `event` record
    void event(double t, const std::string& kind, const std::string& detail);
    bool is_open() const;
    struct Opened {
        std::string run_dir;
        long n = 0;
        double span = 0.0;
    };
    Opened open(const std::string& name, double t_from, std::optional<int64_t> created_ns = std::nullopt);
    // closes the run's files; the caller writes meta.json (write_meta) with the stats in it
    std::optional<std::pair<std::string, Stats>> close(std::optional<int64_t> finished_ns = std::nullopt);
    static void write_meta(const std::string& run_dir, const std::string& json_text);
    double disk_free_gb() const;

    std::string base_dir;
    double preroll_s;
    bool echo;
    std::string console = "all";
    std::optional<double> last_pub_t;
    long schema_errors = 0;
    std::string run_dir() const;

   private:
    Options topic_opt_;
    PrerollRing ring_;
    std::deque<std::pair<double, std::string>> lines_;
    mutable std::recursive_mutex mu_;
    std::unique_ptr<TopicLogger> topic_;
    FILE* events_f_ = nullptr;
    std::string run_dir_;
};

}  // namespace aigplog
