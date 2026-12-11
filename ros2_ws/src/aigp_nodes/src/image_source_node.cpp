// image_source_node -- the camera as a node (module 2 of the design): the tap image, BGR at the
// detector's width, with its capture stamp on the session clock. One of three sources
// (native/camera/image_source.hpp), chosen by the `source` parameter:
//
//   gst     cam::GstCamera: the live pipeline of the bundle's `vision.camera` (Jetson Argus on
//           the board; `test_source`: videotestsrc anywhere). The default.
//   mkv     cam::MkvSource: a recorded run's camera.mkv (`path`), each frame at its recorded
//           capture time (the run's camera_frame records: `log`, default the flight.aigplog
//           beside it; `first_frame`, default the run's meta.json video.first_frame), paced by
//           the session clock from `start_s` into the recording. `restamp` (default true)
//           moves the stamps onto this session's clock; false keeps the recorded ones.
//   topic   a relay of a sensor_msgs/Image topic (`image_topic`: the Gazebo camera), scaled to
//           the tap width. `restamp` (default true: a simulator stamps with its own clock)
//           moves each stamp onto the session clock through the simulator's clock topic
//           (`clock_topic`, default /clock): the session time at which that clock read the
//           picture's stamp. false keeps the stamps.
//           `distort_map` (a file tools/ros2/gazebo_world.py --distort-map writes; empty: none):
//           the simulator renders an undistorted pinhole and the relay makes the drone camera's
//           distorted picture from it, cv::remap through the map (for each output pixel, where
//           its ray lands in the pinhole render: tools/ros2/sim_camera.py), before the tap's
//           resize. `record_dir` (empty: none): every relayed picture, after the distortion and
//           before the resize, as DIR/f<frame>_sim<simulator stamp ns>_t<session stamp ns>.png.
//   gz      the same relay, the picture taken straight off Gazebo's own transport (`image_topic`
//           is then Gazebo's topic), not through ros_gz_image: a 2230 x 1272 picture through the
//           bridge and DDS arrived at 1-7 a second here, 13-15 with a 64 MB shared-memory
//           segment (2026-10-09, WSL2). Built only where gz-transport13 is found (AIGP_HAVE_GZ).
//           `stage` (a file tools/ros2/gazebo_world.py --stage writes; empty: off): THE CAMERA
//           STAGE in place of the distort map's plain remap -- the drone camera's rolling shutter,
//           exposure and sensor on top of its lens, from Gazebo's global-shutter render, the
//           scene's depth and the plant's motion, and the picture stamped with the plant's time of
//           the pose Gazebo rendered (setup_stage below; docs/architecture/ros2.md "The camera
//           stage"). `stage_readout_ms`, `stage_exposure_ms` (default: the file's, 9.8 and 2 ms, the flown pin; 3.5 ms for part of 2026-12-06, 0.1 before 2026-10-18),
//           `stage_sensor` (default true), `stage_match_flight_sharpness` (default true, every drone: the stage file's fit,
//           camera_stage.hpp FlightSharpness; on and the file has none: refuses), `stage_seed`, `pose_topic`, `truth_topic`. Built where
//           Gazebo's transport and native/sim_camera are (AIGP_HAVE_SIMCAM); on the GPU.
//
//   out   /camera/image    sensor_msgs/Image, bgr8, header.stamp = the capture time; best
//                          effort, the newest only (a slow detector sees the latest picture)
//         /camera/frames   aigp_msgs/CameraFrame, one per captured frame (the log's camera_frame)
//         /seq/events      the camera's events
//
// The run's camera.mkv (the logger node does not record video):
//   record_video (default false; true in drone.launch.py unless record_video:=false, and in look.launch.py): source gst only. The
//           camera's own encoded stream (the pipeline encodes every frame anyway: bitrate_kbps, the flight's settings) goes
//           through native/recording's VideoRecorder (the same C++ the Python camera records camera.mkv with) into
//           <run>/camera.mkv while the logger's run is open (/log/status: open, run_dir), from the last keyframe at least
//           video_preroll_s before the open (default the log's own preroll_s, so the two begin together; the look: 0); at the close <run>/camera_video.json says what was written (first_frame: file frame k is camera frame
//           k + first_frame, the camera_frame records' numbering; frames, preroll_frames, caps). Nothing else changes.
#include <atomic>
#include <condition_variable>
#include <deque>
#include <thread>
#include <vector>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <unistd.h>

#include <mutex>
#include <optional>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <rosgraph_msgs/msg/clock.hpp>
#include <sensor_msgs/msg/image.hpp>

#include "aigp_msgs/msg/camera_frame.hpp"
#include "aigp_msgs/msg/logger_status.hpp"
#include "aigp_nodes/common.hpp"
#include "camera/gst_camera.hpp"
#include "camera/mkv_source.hpp"

#ifdef AIGP_HAVE_GZ
#include <gz/msgs/image.pb.h>
#include <gz/transport/Node.hh>
#endif
#ifdef AIGP_HAVE_SIMCAM
#include <chrono>
#include <cmath>
#include <cstring>

#include <gz/msgs/pose.pb.h>

#include "aigp_msgs/msg/estimator_state.hpp"
#include "sim_camera/camera_stage.hpp"
#endif

using namespace aigp;

class ImageSourceNode : public rclcpp::Node {
   public:
    explicit ImageSourceNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions())
        : Node("image_source", options), clock_(*this), events_(*this, clock_) {
        const YAML::Node b = load_bundle(*this);
        const YAML::Node v = b["vision"];
        const YAML::Node c = v ? v["camera"] : YAML::Node();
        tap_width_ = static_cast<int>(declare_parameter<int>("tap_width", v ? v["tap_width"].as<int>() : 0));
        const std::string source = declare_parameter<std::string>("source", "gst");
        const std::string path = declare_parameter<std::string>("path", "");
        const std::string log = declare_parameter<std::string>("log", "");
        const int first = static_cast<int>(declare_parameter<int>("first_frame", -1));
        const double start_s = declare_parameter<double>("start_s", 0.0);
        aigp::BundleParams bp(*this, b);
        restamp_ = bp.get<bool>("restamp", true);
        events_("node_params", bp.json());
        const std::string topic = declare_parameter<std::string>("image_topic", "/sim/camera/image_raw");

        // the picture alone goes intra-process (vision_node: the detector in this process takes the
        // pointer); the events' publisher is transient-local, which intra-process does not allow
        rclcpp::PublisherOptions image_options;
        image_options.use_intra_process_comm = rclcpp::IntraProcessSetting::Enable;
        image_pub_ = create_publisher<sensor_msgs::msg::Image>("/camera/image", qos_image(), image_options);
        frame_pub_ = create_publisher<aigp_msgs::msg::CameraFrame>("/camera/frames", qos_log());

        if (source == "topic" || source == "gz") {
            const std::string dmap = declare_parameter<std::string>("distort_map", "");
            record_dir_ = declare_parameter<std::string>("record_dir", "");
            // record_tap (default false): record the TAP picture the detector is handed (after the resize) in place
            // of the sensor's full-size one -- a quarter of the pixels to encode, so a loaded machine keeps up
            record_tap_ = declare_parameter<bool>("record_tap", false);
            if (!dmap.empty()) load_distort_map(dmap);
            if (!record_dir_.empty()) std::filesystem::create_directories(record_dir_);
            if (source == "topic") {
                relay_sub_ = create_subscription<sensor_msgs::msg::Image>(topic, qos_image(), [this](sensor_msgs::msg::Image::SharedPtr m) {
                    relay(m->data.data(), static_cast<int>(m->width), static_cast<int>(m->height), m->step, m->encoding,
                          time_of(m->header.stamp));
                });
            } else {
#ifdef AIGP_HAVE_GZ
                gz_ = std::make_unique<gz::transport::Node>();
                // the stage first: no picture may reach relay() before it is whole
                const std::string stage_file = declare_parameter<std::string>("stage", "");
                if (!stage_file.empty()) {
#ifdef AIGP_HAVE_SIMCAM
                    setup_stage(stage_file, v);
#else
                    throw std::runtime_error("image_source: stage:= needs the node built with native/sim_camera (AIGP_HAVE_SIMCAM)");
#endif
                }
                const bool ok = gz_->Subscribe(topic, std::function<void(const gz::msgs::Image&)>([this](const gz::msgs::Image& m) {
                    const char* enc = m.pixel_format_type() == gz::msgs::PixelFormatType::RGB_INT8    ? "rgb8"
                                      : m.pixel_format_type() == gz::msgs::PixelFormatType::BGR_INT8  ? "bgr8"
                                      : m.pixel_format_type() == gz::msgs::PixelFormatType::RGBA_INT8 ? "rgba8"
                                                                                                       : "unsupported";
                    relay(reinterpret_cast<const uint8_t*>(m.data().data()), static_cast<int>(m.width()), static_cast<int>(m.height()),
                          m.step() ? m.step() : m.data().size() / std::max<uint32_t>(m.height(), 1), enc,
                          m.header().stamp().sec() + 1e-9 * m.header().stamp().nsec());
                }));
                if (!ok) throw std::runtime_error("image_source: cannot subscribe to Gazebo's " + topic);
#else
                throw std::runtime_error("image_source: source:=gz needs the node built with gz-transport13 (not found at build time)");
#endif
            }
            // the simulator's clock (ros_gz_bridge: /clock), for the pictures' capture times
            const std::string clock_topic = declare_parameter<std::string>("clock_topic", "/clock");
            if (restamp_ && !clock_topic.empty())
                clock_sub_ = create_subscription<rosgraph_msgs::msg::Clock>(
                    clock_topic, rclcpp::QoS(rclcpp::KeepLast(50)).best_effort(), [this](rosgraph_msgs::msg::Clock::SharedPtr m) {
                        const double now = clock_.now();
                        std::lock_guard<std::mutex> lk(sim_mu_);
                        sim_clock_.emplace_back(time_of(m->clock), now);
                        while (sim_clock_.size() > 2 && sim_clock_.front().second < now - 5.0) sim_clock_.pop_front();
                    });
            RCLCPP_INFO(get_logger(), "image source: relay of %s%s, tap %d px", source == "gz" ? "Gazebo's " : "", topic.c_str(), tap_width_);
            return;
        }
        if (source == "mkv") {
            if (path.empty()) throw std::runtime_error("image_source: source:=mkv needs path:=<camera.mkv>");
            const std::filesystem::path dir = std::filesystem::path(path).parent_path();
            int64_t first_frame = first;
            if (first_frame < 0) {
                // the run's own statement of it (never assumed 0: docs/testing/replay.md)
                const YAML::Node meta = YAML::LoadFile((dir / "meta.json").string());
                if (!meta["video"] || !meta["video"]["first_frame"])
                    throw std::runtime_error("image_source: no video.first_frame in the run's meta.json; give first_frame:=N");
                first_frame = meta["video"]["first_frame"].as<int64_t>();
            }
            auto mkv = std::make_unique<cam::MkvSource>(path, first_frame);
            mkv->tap_width(tap_width_);
            auto stamps = cam::MkvSource::stamps_from_log(log.empty() ? (dir / "flight.aigplog").string() : log);
            if (stamps.empty()) throw std::runtime_error("image_source: no camera_frame records in the run's log");
            // the recording's clock onto this session's: `rec_t0` plays at `t_start` (both given when
            // another node replays the same run: log_replay_node), else the first frame plays now
            const double rec_t0 = declare_parameter<double>("rec_t0", -1.0), t_start = declare_parameter<double>("t_start", -1.0);
            rec_t0_ = rec_t0 >= 0 ? rec_t0 : stamps.front().first + start_s;
            mkv->set_stamps(std::move(stamps));
            t_start_ = t_start >= 0 ? t_start : clock_.now();
            mkv->set_clock([this] { return rec_t0_ + (clock_.now() - t_start_); });
            mkv_ = mkv.get();
            src_ = std::move(mkv);
        } else if (source == "gst") {
            if (!c) throw std::runtime_error("image_source: the bundle has no vision.camera (--gate-source camera)");
            cam::CameraConfig cc;
            cc.pipeline = c["pipeline"].as<std::string>();
            cc.sensor_id = c["sensor_id"].as<int>();
            cc.width = c["width"].as<int>();
            cc.height = c["height"].as<int>();
            cc.fps = c["fps"].as<int>();
            cc.bitrate_kbps = c["bitrate_kbps"].as<int>();
            cc.flip = c["flip"].as<int>();
            cc.argus_props = c["argus_props"].as<std::string>();
            cc.tap = true;
            cc.tap_width = tap_width_;
            cc.test_source = declare_parameter<bool>("test_source", c["test_source"].as<bool>());
            auto g = std::make_unique<cam::GstCamera>(cc);
            if (declare_parameter<bool>("record_video", false))
                setup_video(*g, declare_parameter<double>("video_preroll_s", b["log"]["preroll_s"].as<double>()));
            g->on_frame = [this](const cam::FrameRecord& r) {
                aigp_msgs::msg::CameraFrame m;
                m.header = header(r.t_mono, "camera");
                m.frame = r.frame;
                m.pts_ns = r.pts_ns;
                m.t_handoff_s = r.t_handoff;
                m.dt_ms = r.dt_ms;
                m.latency_ms = r.latency_ms;
                frame_pub_->publish(m);
            };
            g->on_event = [this](const std::string& kind, const std::string& detail) { events_(kind, detail); };
            gst_ = g.get();
            src_ = std::move(g);
        } else {
            throw std::runtime_error("image_source: source is gst, mkv or topic, not '" + source + "'");
        }
        for (int attempt = 1; gst_; ++attempt) {           // Argus can take a moment to release the sensor after its last client
            try {
                gst_->start();
                break;
            } catch (const std::exception& e) {
                events_("camera_failed", "start " + std::to_string(attempt) + "/5: " + e.what());
                if (attempt == 5) throw;
                std::this_thread::sleep_for(std::chrono::seconds(1));
            }
        }
        if (!gst_) src_->start();
        RCLCPP_INFO(get_logger(), "image source: %s", src_->describe().c_str());
        thread_ = std::thread([this] { loop(); });
    }

    ~ImageSourceNode() override {
#ifdef AIGP_HAVE_GZ
        gz_.reset();                          // no more pictures, then the writers drain
#endif
#ifdef AIGP_HAVE_SIMCAM
        stop_stage();
#endif
        stop_recording();
        stop_video();
        stop_ = true;
        if (thread_.joinable()) thread_.join();
        if (src_) src_->stop();
    }

   private:
    void publish(const cv::Mat& bgr, double stamp) {
        auto m = std::make_unique<sensor_msgs::msg::Image>();
        m->header = header(stamp, "camera");
        m->height = static_cast<uint32_t>(bgr.rows);
        m->width = static_cast<uint32_t>(bgr.cols);
        m->encoding = "bgr8";
        m->is_bigendian = 0;
        m->step = static_cast<uint32_t>(bgr.cols * 3);
        m->data.resize(static_cast<size_t>(bgr.rows) * m->step);
        for (int r = 0; r < bgr.rows; ++r) std::memcpy(m->data.data() + static_cast<size_t>(r) * m->step, bgr.ptr(r), m->step);
        image_pub_->publish(std::move(m));
    }

    // gst: the pipeline ended, failed or went silent. Stop it and start it again, about once a second until it plays or the
    // node stops: a camera that comes back gives the estimator its fixes back. Frame numbers and times go on (GstCamera::start).
    void restart_camera(const std::string& why) {
        events_("camera_failed", why + ": starting it again");
        RCLCPP_ERROR(get_logger(), "image source: %s: starting it again", why.c_str());
        gst_->stop();
        for (int attempt = 1; !stop_ && rclcpp::ok(); ++attempt) {
            try {
                gst_->start();
                return;
            } catch (const std::exception& e) {
                events_("camera_failed", "restart " + std::to_string(attempt) + ": " + e.what());
            }
            for (int i = 0; i < 10 && !stop_; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }

    void loop() {
        long n = 0;
        // gst: no picture for kSilentS is a dead camera; the first one after a start has kFirstPictureS (a cold Argus is slow)
        constexpr double kSilentS = 3.0, kFirstPictureS = 10.0;
        double t_last = clock_.now(), allowed = kFirstPictureS;
        std::optional<double> gone_since;                  // the last picture before the camera failed
        while (!stop_ && rclcpp::ok()) {
            cam::Image img;
            if (!src_->take(img, 0.2)) {
                if (gst_) {
                    const bool alive = gst_->poll_bus();
                    if (alive && clock_.now() - t_last < allowed) continue;
                    if (!gone_since) gone_since = t_last;
                    char silent[48];
                    std::snprintf(silent, sizeof silent, "no picture for %.1f s", clock_.now() - t_last);
                    restart_camera(alive ? silent : "the camera pipeline ended");
                    t_last = clock_.now();
                    allowed = kFirstPictureS;
                    continue;
                }
                if (mkv_ && mkv_->at_end()) {
                    RCLCPP_INFO(get_logger(), "image source: the recording has ended (%ld frames handed out)", n);
                    return;
                }
                continue;
            }
            t_last = clock_.now();
            allowed = kSilentS;
            if (gone_since) {
                char back[64];
                std::snprintf(back, sizeof back, "pictures again after %.1f s without one", t_last - *gone_since);
                events_("camera_restarted", back);
                RCLCPP_WARN(get_logger(), "image source: %s", back);
                gone_since.reset();
            }
            double stamp = img.stamp;
            if (mkv_) {
                if (restamp_) stamp = t_start_ + (img.stamp - rec_t0_);
                aigp_msgs::msg::CameraFrame m;                 // the recorded frame, as handed out
                m.header = header(stamp, "camera");
                m.frame = img.frame;
                m.pts_ns = img.pts_ns;
                m.t_handoff_s = clock_.now();
                frame_pub_->publish(m);
            }
            publish(img.data, stamp);
            ++n;
        }
    }

    // source:=topic / gz -- the simulator's camera: to BGR, distorted (distort_map), to the tap
    // width, the stamp kept. `sim_stamp`: the simulator's stamp of the picture.
    void relay(const uint8_t* data, int width, int height, size_t step, const std::string& encoding, double sim_stamp) {
        int type = 0, code = -1;
        if (encoding == "bgr8") type = CV_8UC3;
        else if (encoding == "rgb8") type = CV_8UC3, code = cv::COLOR_RGB2BGR;
        else if (encoding == "bgra8") type = CV_8UC4, code = cv::COLOR_BGRA2BGR;
        else if (encoding == "rgba8") type = CV_8UC4, code = cv::COLOR_RGBA2BGR;
        else {
            RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "image source: encoding %s is not relayed", encoding.c_str());
            return;
        }
        cv::Mat src(height, width, type, const_cast<uint8_t*>(data), step);
        cv::Mat bgr = src;
        if (code >= 0) cv::cvtColor(src, bgr, code);
#ifdef AIGP_HAVE_SIMCAM
        if (stage_) {
            if (bgr.cols != render_w_ || bgr.rows != render_h_) {
                RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "image source: the picture is %dx%d, the stage's render %dx%d",
                                      bgr.cols, bgr.rows, render_w_, render_h_);
                return;
            }
            {
                std::lock_guard<std::mutex> lk(st_mu_);
                // the stage is behind: the oldest goes. stage_queue 1 (default): the newest only, as the detector
                // takes it (2, as until 2026-11-04, held a picture 48 ms behind another at p75 in 0052)
                if (jobs_.size() >= stage_queue_) {
                    jobs_.pop_front();
                    ++stage_dropped_;
                }
                jobs_.push_back(StageJob{bgr.data == data ? bgr.clone() : bgr, sim_stamp, clock_.now()});
            }
            st_cv_.notify_all();
            return;
        }
#endif
        if (!map_x_.empty()) {
            if (bgr.cols != render_w_ || bgr.rows != render_h_) {
                RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "image source: the picture is %dx%d, the distort map's render %dx%d",
                                      bgr.cols, bgr.rows, render_w_, render_h_);
                return;
            }
            cv::Mat out;
            cv::remap(bgr, out, map_x_, map_y_, cv::INTER_LINEAR, cv::BORDER_CONSTANT);
            bgr = out;
        }
        // A simulator stamps the picture with ITS clock: the simulated time the scene was rendered
        // at. With `restamp` that is moved onto the session clock through the simulator's own clock
        // topic: the session time at which the simulator's clock read the picture's stamp. So a
        // picture held up in rendering or transport keeps its true capture time, whatever the
        // simulator's real-time factor. Before any clock message: the arrival time.
        emit(bgr, restamp_ ? session_time_of(sim_stamp) : sim_stamp, sim_stamp, bgr.data == data);
    }

    // the session time at which the simulator's clock read `sim`: the last clock reading at or
    // before it and the next, interpolated; before any clock message, now
    double session_time_of(double sim) {
        double stamp = clock_.now();
        std::lock_guard<std::mutex> lk(sim_mu_);
        for (size_t i = sim_clock_.size(); i-- > 0;) {
            if (sim_clock_[i].first > sim) continue;
            stamp = sim_clock_[i].second;
            if (i + 1 < sim_clock_.size() && sim_clock_[i + 1].first > sim_clock_[i].first)
                stamp += (sim - sim_clock_[i].first) / (sim_clock_[i + 1].first - sim_clock_[i].first) *
                         (sim_clock_[i + 1].second - sim_clock_[i].second);
            break;
        }
        return stamp;
    }

    // the relayed sensor picture (the camera's full size) to the tap, its frame record, the
    // recording and the publisher. `borrowed`: the picture is the transport's buffer (copied to record)
    void emit(const cv::Mat& sensor, double stamp, double sim_stamp, bool borrowed) {
        cv::Mat bgr = sensor;
        if (tap_width_ > 0 && bgr.cols != tap_width_) {
            const int h = static_cast<int>(std::lround(static_cast<double>(bgr.rows) * tap_width_ / bgr.cols));
            cv::Mat out;
            cv::resize(bgr, out, cv::Size(tap_width_, h), 0, 0, cv::INTER_LINEAR);
            bgr = out;
        }
        aigp_msgs::msg::CameraFrame m;
        m.header = header(stamp, "camera");
        m.frame = relayed_++;
        m.pts_ns = -1;
        m.t_handoff_s = clock_.now();
        m.latency_ms = (m.t_handoff_s - stamp) * 1e3;
        frame_pub_->publish(m);
        if (!record_dir_.empty()) {
            char name[96];
            std::snprintf(name, sizeof name, "f%06ld_sim%lld_t%lld.png", static_cast<long>(m.frame),
                          static_cast<long long>(std::llround(sim_stamp * 1e9)), static_cast<long long>(std::llround(stamp * 1e9)));
            if (record_tap_)
                record((std::filesystem::path(record_dir_) / name).string(), bgr.clone());
            else
                record((std::filesystem::path(record_dir_) / name).string(), borrowed ? sensor.clone() : sensor);
        }
        publish(bgr, stamp);
    }

    // record_dir: the PNGs are encoded and written by writer threads off the relay's own, so a
    // picture is never late for the detector because the last one is still being written; past
    // `kRecordQueue` pictures waiting, a picture is not recorded (counted, an event at the end)
    static constexpr size_t kRecordQueue = 120;
    void record(const std::string& path, const cv::Mat& img) {
        std::lock_guard<std::mutex> lk(rec_mu_);
        if (rec_threads_.empty())
            for (int i = 0; i < 4; ++i)
                rec_threads_.emplace_back([this] {
                    for (;;) {
                        std::pair<std::string, cv::Mat> job;
                        {
                            std::unique_lock<std::mutex> lk2(rec_mu_);
                            rec_cv_.wait(lk2, [this] { return rec_stop_ || !rec_q_.empty(); });
                            if (rec_q_.empty()) return;
                            job = std::move(rec_q_.front());
                            rec_q_.pop_front();
                        }
                        cv::imwrite(job.first, job.second, {cv::IMWRITE_PNG_COMPRESSION, 1});
                    }
                });
        if (rec_q_.size() >= kRecordQueue) {
            ++rec_dropped_;
            return;
        }
        rec_q_.emplace_back(path, img);
        rec_cv_.notify_one();
    }

    // record_video: the encoded stream into the open run's camera.mkv (VideoRecorder: a ring of the last seconds, attached at the
    // run's open from the newest keyframe at or before `preroll_s` ago, released at its close)
    void setup_video(cam::GstCamera& g, double preroll_s) {
        const int64_t preroll_ns = static_cast<int64_t>(preroll_s * 1e9);
        video_ = std::make_unique<rec::VideoRecorder>(preroll_s);
        rec::VideoRecorder* r = video_.get();
        cam::GstCamera* gp = &g;
        g.on_encoded = [this, r, gp](const rec::EncodedFrame& f) {
            r->set_caps(gp->encoded_caps());
            r->add(f);
            last_pts_.store(f.pts_ns);
        };
        log_sub_ = create_subscription<aigp_msgs::msg::LoggerStatus>("/log/status", qos_latest(), [this, preroll_ns](aigp_msgs::msg::LoggerStatus::SharedPtr m) {
            std::lock_guard<std::mutex> lk(video_mu_);
            if (m->open && !m->run_dir.empty() && m->run_dir != video_dir_) {
                close_video_locked();
                try {                                      // a writer that cannot start must not take the camera (and the detector) down
                    video_->attach(m->run_dir, last_pts_.load() - preroll_ns);
                    video_dir_ = m->run_dir;
                    events_("info", "camera video: recording " + video_dir_ + "/camera.mkv (the camera's own encoded stream; record_video:=true)");
                } catch (const std::exception& ex) {
                    events_("ERROR", std::string("camera video: camera.mkv NOT recorded in ") + m->run_dir + ": " + ex.what());
                }
            } else if (!m->open && !video_dir_.empty()) {
                close_video_locked();
            }
        });
        events_("info", "camera video: record_video:=true, camera.mkv is written into each run the logger opens");
    }

    // The file's EOS can take seconds (VideoWriter::close: up to 5), so it is waited for on a thread of its own and not in the
    // /log/status callback. The thread is joined, at the next close or in stop_video(), never detached: a process that left first
    // would leave camera.mkv cut short.
    void close_video_locked() {
        if (video_dir_.empty() || !video_) return;
        join_closers();
        auto writer = video_->release();
        if (!writer) {
            video_dir_.clear();
            return;
        }
        closers_.emplace_back([this, dir = video_dir_, writer = std::move(writer)] {
            try {                                          // an exception that left the thread would end the process: the camera and the detector
                writer->close();
                const rec::WriterStats st = writer->stats();
                const std::string vjson =
                    std::string("{\"path\": \"camera.mkv\", \"frames\": ") + std::to_string(st.frames) +
                    ", \"preroll_frames\": " + std::to_string(st.preroll_frames) +
                    ", \"errors\": " + std::to_string(st.errors) +
                    ", \"first_frame\": " + (st.first_frame ? std::to_string(*st.first_frame) : std::string("null")) +
                    ", \"t0_pts_ns\": " + (st.t0_pts ? std::to_string(*st.t0_pts) : std::string("null")) +
                    ", \"size_bytes\": " + std::to_string(st.size_bytes) +
                    ", \"source\": \"image_source_node record_video (native/recording VideoRecorder)\"}\n";
                if (FILE* f = std::fopen((dir + "/camera_video.json").c_str(), "wb")) {
                    std::fwrite(vjson.data(), 1, vjson.size(), f);
                    std::fflush(f);
                    ::fsync(fileno(f));
                    std::fclose(f);
                }
                events_("info", "camera video: " + dir + "/camera.mkv closed, " + std::to_string(st.frames) + " frames, first camera frame " +
                                    (st.first_frame ? std::to_string(*st.first_frame) : std::string("none")));
            } catch (const std::exception& ex) {
                events_("ERROR", std::string("camera video: closing camera.mkv: ") + ex.what());
            }
        });
        video_dir_.clear();
    }

    void join_closers() {
        for (auto& t : closers_) t.join();
        closers_.clear();
    }

    void stop_video() {
        std::lock_guard<std::mutex> lk(video_mu_);
        close_video_locked();
        join_closers();
    }

    void stop_recording() {
        {
            std::lock_guard<std::mutex> lk(rec_mu_);
            rec_stop_ = true;
        }
        rec_cv_.notify_all();
        for (auto& t : rec_threads_) t.join();
        rec_threads_.clear();
        if (rec_dropped_) RCLCPP_WARN(get_logger(), "image source: %ld pictures not recorded (the writers fell behind)", rec_dropped_);
    }

    // the relay's distortion: tools/ros2/sim_camera.py write_distort_map's file
    void load_distort_map(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        char magic[8];
        int32_t dims[4];
        if (!f.read(magic, 8) || std::string(magic, 8) != "AIGPDMAP" || !f.read(reinterpret_cast<char*>(dims), sizeof dims))
            throw std::runtime_error("image_source: " + path + " is not a distort map");
        map_x_.create(dims[1], dims[0], CV_32FC1);
        map_y_.create(dims[1], dims[0], CV_32FC1);
        const std::streamsize n = static_cast<std::streamsize>(dims[0]) * dims[1] * 4;
        if (!f.read(reinterpret_cast<char*>(map_x_.data), n) || !f.read(reinterpret_cast<char*>(map_y_.data), n))
            throw std::runtime_error("image_source: " + path + " is short");
        render_w_ = dims[2];
        render_h_ = dims[3];
        RCLCPP_INFO(get_logger(), "image source: the pinhole render %dx%d distorted into the camera's %dx%d (%s)", render_w_, render_h_,
                    dims[0], dims[1], path.c_str());
    }

    SessionClock clock_;
    EventPub events_;
    int tap_width_ = 0;
    bool restamp_ = true;
    double rec_t0_ = 0.0, t_start_ = 0.0;
    int64_t relayed_ = 0;
    cv::Mat map_x_, map_y_;
    int render_w_ = 0, render_h_ = 0;
    std::string record_dir_;
    bool record_tap_ = false;
    std::unique_ptr<rec::VideoRecorder> video_;          // record_video:=true (source gst): the run's camera.mkv
    std::atomic<int64_t> last_pts_{0};
    std::mutex video_mu_;
    std::string video_dir_;
    std::vector<std::thread> closers_;                   // the camera.mkv files being closed (close_video_locked)
    rclcpp::Subscription<aigp_msgs::msg::LoggerStatus>::SharedPtr log_sub_;
    std::mutex rec_mu_;
    std::condition_variable rec_cv_;
    std::deque<std::pair<std::string, cv::Mat>> rec_q_;
    std::vector<std::thread> rec_threads_;
    bool rec_stop_ = false;
    long rec_dropped_ = 0;
    std::mutex sim_mu_;
    std::deque<std::pair<double, double>> sim_clock_;    // (the simulator's time, the session time it was read at), 5 s
    rclcpp::Subscription<rosgraph_msgs::msg::Clock>::SharedPtr clock_sub_;
    std::unique_ptr<cam::ImageSource> src_;
    cam::MkvSource* mkv_ = nullptr;
    cam::GstCamera* gst_ = nullptr;
    std::atomic<bool> stop_{false};
    std::thread thread_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr image_pub_;
    rclcpp::Publisher<aigp_msgs::msg::CameraFrame>::SharedPtr frame_pub_;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr relay_sub_;
#ifdef AIGP_HAVE_GZ
    std::unique_ptr<gz::transport::Node> gz_;
#endif
#ifdef AIGP_HAVE_SIMCAM
    // ------------------------------------------------------------------------ the camera stage ---
    // stage:=FILE (gazebo_world.py --stage FILE; gazebo.launch.py stage:=true): the drone camera
    // between Gazebo's global-shutter pinhole render and the detector -- the lens, the rolling
    // shutter, the exposure, the sensor (native/sim_camera/camera_stage.hpp, on the GPU) -- and the
    // picture's stamp made the camera's: the session time of the pose Gazebo rendered, as the middle
    // row's exposure time, less the bundle's cam_dt_s (the detector adds it back: its t_cap is then
    // that time exactly, as on the board where the stamp is the buffer's push time, cam_dt_s after it).
    //
    // WHICH POSE. gz_pose.py puts the drone where each /sim/truth says, at 50 Hz, and Gazebo renders
    // whatever pose landed last, so a picture's own sim stamp says nothing about the plant's time
    // (up to 34.6 px of a gate's corner against its stamp, 2026-10-13). Gazebo's PosePublisher
    // (`pose_topic`) says which pose each sim step held; that pose IS one /sim/truth sample (the same
    // numbers, sent), found by its position: its session time is the picture's, its body rates and
    // velocity the motion the shutter and the exposure see.
    //
    // THE DEPTH. Not Gazebo's depth_camera (at the stage's render size it took the world from 30.5
    // to 9.6 frames a second, 2026-10-14) but the scene's own triangles ray-cast from the same pose
    // (the stage file's `scene`; checked against Gazebo's depth: camera_stage_check.py depth).
    struct TruthSample {
        double t, p[3], v[3], q[4], w[3];
    };
    struct PoseSample {
        double sim_t, p[3];
    };
    struct StageJob {
        cv::Mat bgr;
        double sim_stamp, t_arrive;
    };

    void setup_stage(const std::string& path, const YAML::Node& vision) {
        if (map_x_.empty()) throw std::runtime_error("image_source: stage:= needs the distort map (distort_map:=, gazebo_world.py --distort-map)");
        const YAML::Node s = YAML::LoadFile(path);
        simcam::Lens L;
        const YAML::Node l = s["lens"];
        L.w = l["w"].as<int>(), L.h = l["h"].as<int>();
        L.fx = l["fx"].as<double>(), L.fy = l["fy"].as<double>(), L.cx = l["cx"].as<double>(), L.cy = l["cy"].as<double>();
        L.k1 = l["k1"].as<double>(), L.k2 = l["k2"].as<double>(), L.p1 = l["p1"].as<double>(), L.p2 = l["p2"].as<double>(),
        L.k3 = l["k3"].as<double>(), L.r2_max = l["r2_max"].as<double>();
        simcam::Pinhole P;
        const YAML::Node p = s["pinhole"];
        P.w = p["w"].as<int>(), P.h = p["h"].as<int>(), P.f = p["f"].as<double>(), P.cx = p["cx"].as<double>(), P.cy = p["cy"].as<double>();
        if (P.w != render_w_ || P.h != render_h_ || L.w != map_x_.cols || L.h != map_x_.rows)
            throw std::runtime_error("image_source: the stage file's render " + std::to_string(P.w) + "x" + std::to_string(P.h) +
                                     " is not the distort map's " + std::to_string(render_w_) + "x" + std::to_string(render_h_));
        std::string why;
        if (!simcam::gpu_available(&why)) throw std::runtime_error("image_source: stage:= needs a CUDA device (" + why + ")");
        stage_ = std::make_unique<simcam::GpuStage>(L, P, map_x_, map_y_);
        simcam::Scene sc;
        const YAML::Node n = s["scene"];
        sc.tri = n["tri"].as<std::vector<float>>();
        sc.mesh_first = n["mesh_first"].as<std::vector<int>>();
        sc.mesh_count = n["mesh_count"].as<std::vector<int>>();
        sc.mesh_box = n["mesh_box"].as<std::vector<float>>();
        sc.floor = n["floor"].as<bool>(), sc.sphere = n["sphere"].as<bool>(), sc.sphere_r = n["sphere_r"].as<double>();
        sc.far_m = n["far_m"].as<double>();
        const std::vector<double> c = n["sphere_c"].as<std::vector<double>>();
        for (int i = 0; i < 3; ++i) sc.sphere_c[i] = c.at(i);
        stage_->set_scene(sc);
        const double readout = declare_parameter<double>("stage_readout_ms", s["readout_ms"].as<double>());
        const double exposure = declare_parameter<double>("stage_exposure_ms", s["exposure_ms"].as<double>());
        shutter_.readout_s = readout * 1e-3, shutter_.exposure_s = exposure * 1e-3;
        stage_sensor_ = declare_parameter<bool>("stage_sensor", true) && s["sensor"] && !s["sensor"].IsNull();
        const bool sharp_on = declare_parameter<bool>("stage_match_flight_sharpness", true);
        const bool sharp_in_file = s["sensor"] && !s["sensor"].IsNull() && s["sensor"]["flight_sharpness"] &&
                                   !s["sensor"]["flight_sharpness"].IsNull();
        if (sharp_on && (!stage_sensor_ || !sharp_in_file))
            throw std::runtime_error("image_source: stage_match_flight_sharpness is on but " +
                                     std::string(!stage_sensor_ ? "the stage has no sensor model to apply it in"
                                                                : "the stage file " + path + " carries no flight_sharpness fit") +
                                     ": refusing to start (gazebo_world.py --stage writes it; stage_match_flight_sharpness:=false turns it off)");
        std::string sharp_record = "OFF (stage_match_flight_sharpness:=false)";
        if (stage_sensor_) {
            const YAML::Node z = s["sensor"];
            sensor_.gamma = z["gamma"].as<double>(), sensor_.beta = z["beta"].as<double>();
            sensor_.psf_sigma = z["psf_sigma"].as<double>(), sensor_.a = z["a"].as<double>(), sensor_.b = z["b"].as<double>();
            sensor_.chroma_sigma = z["chroma_sigma"].as<double>(), sensor_.yuv420 = z["yuv420"].as<bool>();
            if (z["cn_levels"]) {
                sensor_.cn_sigma = z["cn_sigma"].as<double>(), sensor_.cn_levels = z["cn_levels"].as<std::vector<double>>();
                sensor_.cn_cr = z["cn_cr"].as<std::vector<double>>(), sensor_.cn_cb = z["cn_cb"].as<std::vector<double>>();
            }
            if (z["rn_levels"]) {
                sensor_.rn_sigma = z["rn_sigma"].as<double>(), sensor_.rn_levels = z["rn_levels"].as<std::vector<double>>();
                sensor_.rn_var_b = z["rn_var_b"].as<std::vector<double>>(), sensor_.rn_var_g = z["rn_var_g"].as<std::vector<double>>();
                sensor_.rn_var_r = z["rn_var_r"].as<std::vector<double>>();
            }
            // match flight sharpness (camera_stage.hpp FlightSharpness; the stage file carries the one fit,
            // tools/ros2/plant/flight_sharpness_fit.json, for every drone): drawn per picture from the plant's speed.
            // stage_match_flight_sharpness:=false leaves it out
            if (sharp_on) {
                const YAML::Node f = z["flight_sharpness"];
                flight_sharpness_.speed_mps = f["speed_mps"].as<std::vector<double>>(), flight_sharpness_.level = f["level"].as<std::vector<double>>();
                flight_sharpness_.u = f["u"].as<std::vector<double>>(), flight_sharpness_.var_x = f["var_x"].as<std::vector<double>>(),
                flight_sharpness_.var_y = f["var_y"].as<std::vector<double>>();
                simcam::check_flight_sharpness(flight_sharpness_);
                sharp_record = "ON (" + (f["source"] ? f["source"].as<std::string>() : std::string("?")) + ", sha256 " +
                               (f["sha256"] ? f["sha256"].as<std::string>() : std::string("?")) + ")";
            }
        }
        sensor_.seed = static_cast<uint64_t>(declare_parameter<int>("stage_seed", 0));
        stage_queue_ = static_cast<size_t>(std::max<int64_t>(1, declare_parameter<int>("stage_queue", 1)));
        tilt_ = s["tilt_rad"].as<double>();
        const std::vector<double> lev = s["lever_body"].as<std::vector<double>>();
        for (int i = 0; i < 3; ++i) lever_[i] = lev.at(i);
        cam_dt_s_ = vision && vision["cam_dt_s"] ? vision["cam_dt_s"].as<double>() : 0.0;
        model_ = declare_parameter<std::string>("stage_model", "drone");
        const std::string pose_topic = declare_parameter<std::string>("pose_topic", "/model/drone/pose");
        const bool ok = gz_->Subscribe(pose_topic, std::function<void(const gz::msgs::Pose&)>([this](const gz::msgs::Pose& m) {
            if (!m.name().empty() && m.name() != model_) return;
            PoseSample ps{m.header().stamp().sec() + 1e-9 * m.header().stamp().nsec(), {m.position().x(), -m.position().y(), -m.position().z()}};
            {
                std::lock_guard<std::mutex> lk(st_mu_);
                poses_.push_back(ps);
                while (poses_.size() > 2 && poses_.front().sim_t < ps.sim_t - 3.0) poses_.pop_front();
            }
            st_cv_.notify_all();
        }));
        if (!ok) throw std::runtime_error("image_source: cannot subscribe to Gazebo's " + pose_topic);
        truth_sub_ = create_subscription<aigp_msgs::msg::EstimatorState>(
            declare_parameter<std::string>("truth_topic", "/sim/truth"), rclcpp::QoS(rclcpp::KeepLast(50)).reliable(),
            [this](aigp_msgs::msg::EstimatorState::SharedPtr m) {
                TruthSample s{time_of(m->header.stamp), {}, {}, {}, {}};
                for (int i = 0; i < 3; ++i) s.p[i] = m->p[i], s.v[i] = m->v[i], s.w[i] = m->w_body[i];
                for (int i = 0; i < 4; ++i) s.q[i] = m->q[i];
                std::lock_guard<std::mutex> lk(st_mu_);
                truth_.push_back(s);
                while (truth_.size() > 2 && truth_.front().t < s.t - 3.0) truth_.pop_front();
            });
        // stage_csv:=FILE (default: record_dir's stage.csv): a row a picture, its times on the session clock
        // (sim/tools/timing.py): t_truth the pose's, t_render Gazebo's render, t_arrive here, t_out the hand-off
        std::string csv = declare_parameter<std::string>("stage_csv", "");
        if (csv.empty() && !record_dir_.empty()) csv = (std::filesystem::path(record_dir_) / "stage.csv").string();
        if (!csv.empty()) {
            stage_csv_.open(csv);
            stage_csv_ << "frame,sim_stamp,t_truth,stamp,match_mm,pose_dt_ms,omega_x,omega_y,omega_z,v_x,v_y,v_z,n_sub,travel_px,holes,unrecorded,ms,"
                          "t_render,t_arrive,t_out,sharpness_var_x,sharpness_var_y\n";
        }
        stage_thread_ = std::thread([this] { stage_loop(); });
        RCLCPP_INFO(get_logger(),
                    "image source: the camera stage (%s): render %dx%d -> %dx%d, readout %.2f ms, exposure %.3f ms, %s, "
                    "match_flight_sharpness %s, %zu triangles, stamp = the rendered pose's /sim/truth time - cam_dt %.1f ms",
                    path.c_str(), P.w, P.h, L.w, L.h, readout, exposure, stage_sensor_ ? "the sensor model" : "no sensor model",
                    sharp_record.c_str(),
                    sc.tri.size() / 9, cam_dt_s_ * 1e3);
    }

    static void quat_rot(const double q[4], double R[9]) {
        double w = q[0], x = q[1], y = q[2], z = q[3];
        const double n = std::sqrt(w * w + x * x + y * y + z * z);
        w /= n, x /= n, y /= n, z /= n;
        const double M[9] = {1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z),
                             2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)};
        std::memcpy(R, M, sizeof M);
    }

    void stage_loop() {
        for (;;) {
            StageJob j;
            {
                std::unique_lock<std::mutex> lk(st_mu_);
                st_cv_.wait(lk, [this] { return stage_stop_ || !jobs_.empty(); });
                if (stage_stop_) return;
                j = std::move(jobs_.front());
                jobs_.pop_front();
                // the pose of the picture's sim step: wait for it a little (the two topics race)
                st_cv_.wait_for(lk, std::chrono::milliseconds(300),
                                [&] { return stage_stop_ || (!poses_.empty() && poses_.back().sim_t >= j.sim_stamp - 1e-9); });
                if (stage_stop_) return;
            }
            const auto t0 = std::chrono::steady_clock::now();
            // the session time Gazebo rendered at (its clock): what breaks a tie between truth samples
            // of one pose (the drone at rest: every sample of the last seconds is the same pose)
            const double t_render = session_time_of(j.sim_stamp);
            PoseSample ps{};
            TruthSample tr{}, ta{}, tb{};     // the pose's truth sample and its neighbours (the rates' rates)
            double pose_dt = 1e9, match = 1e9;
            {
                std::lock_guard<std::mutex> lk(st_mu_);
                for (const auto& p : poses_)
                    if (std::fabs(p.sim_t - j.sim_stamp) < pose_dt) pose_dt = std::fabs(p.sim_t - j.sim_stamp), ps = p;
                size_t ib = 0;
                std::vector<double> dist(truth_.size());
                for (size_t i = 0; i < truth_.size(); ++i) {
                    const auto& t = truth_[i];
                    dist[i] = std::hypot(t.p[0] - ps.p[0], t.p[1] - ps.p[1], t.p[2] - ps.p[2]);
                    match = std::min(match, dist[i]);
                }
                // of the samples at that pose (to 0.1 mm), the newest sent before the render; else the nearest in time
                double best_dt = 1e9;
                bool before = false;
                for (size_t i = 0; i < truth_.size(); ++i) {
                    if (dist[i] > match + 1e-4) continue;
                    const double dt = t_render - truth_[i].t;
                    const bool b = dt >= -0.005;
                    if ((b && !before) || (b == before && std::fabs(dt) < best_dt)) best_dt = std::fabs(dt), before = b, ib = i;
                }
                if (!truth_.empty()) tr = truth_[ib];
                if (!truth_.empty()) ta = truth_[ib > 0 ? ib - 1 : ib], tb = truth_[ib + 1 < truth_.size() ? ib + 1 : ib];
            }
            if (pose_dt > 0.5 || match > 1.0) {        // no pose, or no truth near it: not a picture the stage can make
                ++stage_skipped_;
                RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                                     "image source: stage: a picture with no rendered pose (%.0f ms off) or no truth near it (%.3f m): skipped (%ld)",
                                     pose_dt * 1e3, match, stage_skipped_);
                continue;
            }
            double R[9];
            quat_rot(tr.q, R);
            const double ct = std::cos(tilt_), st = std::sin(tilt_);
            // the OpenCV camera's axes in the body: right = y, down = (st, 0, ct), optical = (ct, 0, -st)
            const double A[9] = {0, st, ct, 1, 0, 0, 0, ct, -st};     // columns x, y, z (row-major 3 x 3)
            double Rwc[9], c[3];
            for (int r = 0; r < 3; ++r)
                for (int k = 0; k < 3; ++k) Rwc[r * 3 + k] = R[r * 3 + 0] * A[0 * 3 + k] + R[r * 3 + 1] * A[1 * 3 + k] + R[r * 3 + 2] * A[2 * 3 + k];
            for (int r = 0; r < 3; ++r) c[r] = tr.p[r] + R[r * 3 + 0] * lever_[0] + R[r * 3 + 1] * lever_[1] + R[r * 3 + 2] * lever_[2];
            // the motion (rolling_shutter.camera_motion): the body's rates, the centre's velocity v + w x lever
            double vb[3];
            for (int k = 0; k < 3; ++k) vb[k] = R[0 * 3 + k] * tr.v[0] + R[1 * 3 + k] * tr.v[1] + R[2 * 3 + k] * tr.v[2];
            const double* w = tr.w;
            const double vc[3] = {vb[0] + (w[1] * lever_[2] - w[2] * lever_[1]), vb[1] + (w[2] * lever_[0] - w[0] * lever_[2]),
                                  vb[2] + (w[0] * lever_[1] - w[1] * lever_[0])};
            auto to_cv = [&](const double b[3], double o[3]) {
                o[0] = b[1], o[1] = st * b[0] + ct * b[2], o[2] = ct * b[0] - st * b[2];
            };
            simcam::Motion mo;
            to_cv(w, mo.omega);
            to_cv(vc, mo.v);
            // to second order (camera_stage.hpp Motion): the body rates' rate and the CG's acceleration by
            // central differences over the neighbouring truth samples (50 Hz), the lever arm's terms added
            if (tb.t > ta.t) {
                const double h = tb.t - ta.t;
                double al[3], aw[3], ab[3], ac[3];
                for (int k = 0; k < 3; ++k) al[k] = (tb.w[k] - ta.w[k]) / h, aw[k] = (tb.v[k] - ta.v[k]) / h;
                for (int k = 0; k < 3; ++k) ab[k] = R[0 * 3 + k] * aw[0] + R[1 * 3 + k] * aw[1] + R[2 * 3 + k] * aw[2];
                const double wr[3] = {w[1] * lever_[2] - w[2] * lever_[1], w[2] * lever_[0] - w[0] * lever_[2], w[0] * lever_[1] - w[1] * lever_[0]};
                for (int k = 0; k < 3; ++k) {
                    const int i1 = (k + 1) % 3, i2 = (k + 2) % 3;
                    ac[k] = ab[k] + (al[i1] * lever_[i2] - al[i2] * lever_[i1]) + (w[i1] * wr[i2] - w[i2] * wr[i1]);
                }
                to_cv(al, mo.alpha);
                to_cv(ac, mo.accel);
            }
            simcam::Stats sst;
            cv::Mat out;
            // this picture's match-flight-sharpness draw at the plant's speed (0, 0 when off), keyed by the seed and the frame
            simcam::flight_sharpness_draw(flight_sharpness_, std::sqrt(tr.v[0] * tr.v[0] + tr.v[1] * tr.v[1] + tr.v[2] * tr.v[2]), sensor_.seed,
                                     static_cast<uint64_t>(relayed_), sensor_.extra_var_x, sensor_.extra_var_y);
            try {
                stage_->scene_depth(Rwc, c);
                out = stage_->frame(j.bgr, mo, shutter_, stage_sensor_ ? &sensor_ : nullptr, static_cast<uint64_t>(relayed_), &sst);
            } catch (const std::exception& e) {
                RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "image source: stage: %s", e.what());
                continue;
            }
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            const double stamp = tr.t - cam_dt_s_;
            const int64_t frame = relayed_;
            emit(out, stamp, j.sim_stamp, false);
            ++stage_n_;
            stage_ms_ += ms, stage_ms_max_ = std::max(stage_ms_max_, ms), match_max_ = std::max(match_max_, match);
            if (stage_csv_.is_open()) {
                char line[700];
                std::snprintf(line, sizeof line, "%lld,%.6f,%.6f,%.6f,%.3f,%.2f,%.5f,%.5f,%.5f,%.4f,%.4f,%.4f,%d,%.3f,%ld,%ld,%.2f,%.6f,%.6f,%.6f,%.4f,%.4f\n",
                              static_cast<long long>(frame), j.sim_stamp, tr.t, stamp, match * 1e3, pose_dt * 1e3, mo.omega[0], mo.omega[1],
                              mo.omega[2], mo.v[0], mo.v[1], mo.v[2], sst.n_sub, sst.L_px, sst.holes, sst.unrecorded, ms, t_render,
                              j.t_arrive, clock_.now(), sensor_.extra_var_x, sensor_.extra_var_y);
                stage_csv_ << line;
            }
            if (stage_n_ % 300 == 0)
                RCLCPP_INFO(get_logger(), "image source: stage: %ld pictures, %.1f ms mean (%.1f max), the pose's truth within %.2f mm, %ld dropped, %ld skipped",
                            stage_n_, stage_ms_ / stage_n_, stage_ms_max_, match_max_ * 1e3, stage_dropped_, stage_skipped_);
        }
    }

    void stop_stage() {
        {
            std::lock_guard<std::mutex> lk(st_mu_);
            stage_stop_ = true;
        }
        st_cv_.notify_all();
        if (stage_thread_.joinable()) stage_thread_.join();
        if (stage_)
            RCLCPP_INFO(get_logger(), "image source: stage: %ld pictures made, %.1f ms mean, the pose's truth within %.2f mm, %ld dropped, %ld skipped",
                        stage_n_, stage_n_ ? stage_ms_ / stage_n_ : 0.0, match_max_ * 1e3, stage_dropped_, stage_skipped_);
    }

    std::unique_ptr<simcam::GpuStage> stage_;
    simcam::Shutter shutter_;
    simcam::SensorModel sensor_;
    simcam::FlightSharpness flight_sharpness_;   // match flight sharpness's fit; empty only with stage_match_flight_sharpness:=false
    bool stage_sensor_ = false, stage_stop_ = false;
    double tilt_ = 0.0, lever_[3] = {0, 0, 0}, cam_dt_s_ = 0.0;
    std::string model_;
    std::mutex st_mu_;
    std::condition_variable st_cv_;
    std::deque<PoseSample> poses_;
    std::deque<TruthSample> truth_;
    std::deque<StageJob> jobs_;
    size_t stage_queue_ = 1;
    long stage_dropped_ = 0, stage_skipped_ = 0, stage_n_ = 0;
    double stage_ms_ = 0.0, stage_ms_max_ = 0.0, match_max_ = 0.0;
    std::thread stage_thread_;
    std::ofstream stage_csv_;
    rclcpp::Subscription<aigp_msgs::msg::EstimatorState>::SharedPtr truth_sub_;
#endif
};

#ifndef AIGP_COMPOSED
int main(int argc, char** argv) {
    aigp::init(argc, argv);
    rclcpp::spin(std::make_shared<ImageSourceNode>());
    rclcpp::shutdown();
    return 0;
}
#endif
