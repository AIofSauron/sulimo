// mkv_source.cpp -- see mkv_source.hpp (tools/replay/harness.py Video, ReplayCamera, read_inputs).
#include "mkv_source.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <thread>

#include <opencv2/imgproc.hpp>

#include "../logging/topic_log.hpp"

namespace cam {

MkvSource::MkvSource(const std::string& path, int64_t first_frame) : path_(path), cap_(path), first_(first_frame) {
    if (!cap_.isOpened()) throw std::runtime_error("cannot open " + path);
}

void MkvSource::tap_width(int w) {
    tap_w_ = w;
    tap_h_ = static_cast<int>(std::nearbyint(tap_w_ * 9 / 16.0));      // int(round(w * 9 / 16))
}

cv::Mat MkvSource::frame(int64_t camera_frame) {
    int64_t k = camera_frame - first_;
    if (k < pos_)
        throw std::runtime_error("video: frame " + std::to_string(camera_frame) + " asked after file frame " +
                                 std::to_string(pos_));
    while (pos_ < k) {
        if (!cap_.grab()) return cv::Mat();
        ++pos_;
    }
    cv::Mat img;
    if (!cap_.read(img) || img.empty()) return cv::Mat();
    ++pos_;
    ++n_decoded_;
    if (tap_w_ > 0 && img.cols != tap_w_) {
        cv::Mat out;
        cv::resize(img, out, cv::Size(tap_w_, tap_h_), 0, 0, cv::INTER_LINEAR);
        return out;
    }
    return img.isContinuous() ? img : img.clone();
}

void MkvSource::set_stamps(std::vector<std::pair<double, int64_t>> stamps) {
    std::sort(stamps.begin(), stamps.end());
    stamps_ = std::move(stamps);
    next_idx_ = 0;
}

std::vector<std::pair<double, int64_t>> MkvSource::stamps_from_log(const std::string& aigplog) {
    std::vector<std::pair<double, int64_t>> out;
    aigplog::LogReader rd(aigplog, true);
    aigplog::Record r;
    while (rd.next(r)) {
        if (r.type != aigplog::Record::DATA || r.topic != "camera_frame") continue;
        for (size_t k = 0; k < r.fields.size(); ++k) {
            if (r.fields[k] != "frame") continue;
            if (const int64_t* f = std::get_if<int64_t>(&r.values[k]))
                out.emplace_back(static_cast<double>(r.timestamp_ns) / 1e9, *f);
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

int64_t MkvSource::frames() const {
    if (!now_) return 0;
    double t = now_();
    return std::upper_bound(stamps_.begin(), stamps_.end(), std::make_pair(t, INT64_MAX)) - stamps_.begin();
}

bool MkvSource::take(Image& out, double timeout_s) {
    if (!now_) throw std::runtime_error("MkvSource::take: no clock (set_clock)");
    auto deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>(std::max(0.0, timeout_s));
    for (;;) {
        double t = now_();
        // the newest stamp at or before now, past what was already handed out
        size_t k = std::upper_bound(stamps_.begin(), stamps_.end(), std::make_pair(t, INT64_MAX)) - stamps_.begin();
        while (k > next_idx_) {
            size_t idx = k - 1;
            cv::Mat img = frame(stamps_[idx].second);
            next_idx_ = idx + 1;
            if (img.empty()) break;                 // not in the file: the next one
            out.stamp = stamps_[idx].first;
            out.frame = stamps_[idx].second;
            out.pts_ns = -1;
            out.width = img.cols;
            out.height = img.rows;
            out.encoding = "bgr8";
            out.data = img;
            return true;
        }
        if (at_end() || std::chrono::steady_clock::now() >= deadline) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
}

std::string MkvSource::describe() const {
    return "mkv " + path_ + " (file frame 0 = camera frame " + std::to_string(first_) + ", " +
           std::to_string(stamps_.size()) + " stamps" + (tap_w_ > 0 ? ", tap " + std::to_string(tap_w_) + " px" : "") + ")";
}

}  // namespace cam
