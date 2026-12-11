// video_recorder.cpp -- see video_recorder.hpp; each function names the Python it restates.
#include "video_recorder.hpp"

#include <gst/app/gstappsrc.h>
#include <gst/gst.h>
#include <sys/stat.h>

#include <algorithm>
#include <stdexcept>

namespace rec {

// ---------------------------------------------------------------------- EncodedRing ---
EncodedRing::EncodedRing(double horizon_s) : horizon_ns_(static_cast<int64_t>(horizon_s * 1e9)) {}

void EncodedRing::add(EncodedFrame item) {
    int64_t cutoff = item.pts_ns - horizon_ns_;
    bytes_ += item.data ? item.data->size() : 0;
    items_.push_back(std::move(item));
    for (;;) {
        // Drop the head only if a keyframe at or before the cutoff follows it, so the oldest
        // kept entry is always the keyframe that starts the horizon.
        size_t nxt = 0;
        for (size_t i = 1; i < items_.size(); ++i) {
            const EncodedFrame& it = items_[i];
            if (it.pts_ns > cutoff) break;
            if (it.keyframe) {
                nxt = i;
                break;
            }
        }
        if (nxt == 0) break;
        for (size_t k = 0; k < nxt; ++k) {
            bytes_ -= items_.front().data ? items_.front().data->size() : 0;
            items_.pop_front();
        }
    }
}

std::vector<EncodedFrame> EncodedRing::from_pts(int64_t pts_from_ns) const {
    long start = -1;
    for (size_t i = 0; i < items_.size(); ++i)
        if (items_[i].keyframe && items_[i].pts_ns <= pts_from_ns) start = static_cast<long>(i);
    if (start < 0) {
        for (size_t i = 0; i < items_.size(); ++i)
            if (items_[i].keyframe) {
                start = static_cast<long>(i);
                break;
            }
    }
    if (start < 0) return {};
    return std::vector<EncodedFrame>(items_.begin() + start, items_.end());
}

// ---------------------------------------------------------------------- VideoWriter ---
VideoWriter::VideoWriter(const std::string& path, const std::string& caps) : path_(path) {
    st_.path = path;
    GstCaps* c = caps.empty() ? nullptr : gst_caps_from_string(caps.c_str());
    std::string name;
    if (c != nullptr && gst_caps_get_size(c) > 0) name = gst_structure_get_name(gst_caps_get_structure(c, 0));
    std::string parser = name == "video/x-h264" ? "h264parse ! " : "";
    std::string desc = "appsrc name=src format=time is-live=false do-timestamp=false block=true max-bytes=" +
                       std::to_string(64 << 20) + " ! " + parser + "matroskamux ! filesink location=" + path;
    GError* err = nullptr;
    pipeline_ = gst_parse_launch(desc.c_str(), &err);
    if (pipeline_ == nullptr || err != nullptr) {
        std::string what = err ? err->message : "gst_parse_launch failed";
        if (err) g_error_free(err);
        if (pipeline_) gst_object_unref(pipeline_);
        pipeline_ = nullptr;
        if (c) gst_caps_unref(c);
        throw std::runtime_error("run video: " + what);
    }
    src_ = gst_bin_get_by_name(GST_BIN(pipeline_), "src");
    if (c != nullptr) {
        g_object_set(src_, "caps", c, nullptr);
        gst_caps_unref(c);
    }
    bus_ = gst_element_get_bus(pipeline_);
    gst_element_set_state(pipeline_, GST_STATE_PLAYING);
}

VideoWriter::~VideoWriter() {
    close();
    if (src_) gst_object_unref(src_);
    if (bus_) gst_object_unref(bus_);
    if (pipeline_) gst_object_unref(pipeline_);
}

void VideoWriter::push(const EncodedFrame& item, bool preroll) {
    if (closed_ || !item.data) return;
    if (!st_.t0_pts) {
        st_.t0_pts = item.dts_ns ? std::min(item.pts_ns, *item.dts_ns) : item.pts_ns;
        st_.first_frame = item.frame;
    }
    GstBuffer* buf = gst_buffer_new_allocate(nullptr, item.data->size(), nullptr);
    gst_buffer_fill(buf, 0, item.data->data(), item.data->size());
    GST_BUFFER_PTS(buf) = static_cast<GstClockTime>(item.pts_ns - *st_.t0_pts);
    GST_BUFFER_DTS(buf) = item.dts_ns ? static_cast<GstClockTime>(*item.dts_ns - *st_.t0_pts) : GST_CLOCK_TIME_NONE;
    GST_BUFFER_DURATION(buf) = item.duration_ns ? static_cast<GstClockTime>(*item.duration_ns) : GST_CLOCK_TIME_NONE;
    if (!item.keyframe) GST_BUFFER_FLAG_SET(buf, GST_BUFFER_FLAG_DELTA_UNIT);
    if (gst_app_src_push_buffer(GST_APP_SRC(src_), buf) == GST_FLOW_OK) {       // takes the buffer
        ++st_.frames;
        if (preroll) ++st_.preroll_frames;
    } else {
        ++st_.errors;
    }
}

void VideoWriter::close() {
    if (closed_) return;
    closed_ = true;
    gst_app_src_end_of_stream(GST_APP_SRC(src_));
    GstMessage* m = gst_bus_timed_pop_filtered(bus_, 5 * GST_SECOND,
                                               static_cast<GstMessageType>(GST_MESSAGE_EOS | GST_MESSAGE_ERROR));
    if (m) gst_message_unref(m);
    gst_element_set_state(pipeline_, GST_STATE_NULL);
    struct stat sb;
    st_.size_bytes = stat(path_.c_str(), &sb) == 0 ? static_cast<int64_t>(sb.st_size) : 0;
}

WriterStats VideoWriter::stats() const {
    WriterStats s = st_;
    if (!closed_) {
        struct stat sb;
        s.size_bytes = stat(path_.c_str(), &sb) == 0 ? static_cast<int64_t>(sb.st_size) : 0;
    }
    return s;
}

// -------------------------------------------------------------------- VideoRecorder ---
VideoRecorder::VideoRecorder(double preroll_s) : ring_(preroll_s + 1.5) {}

void VideoRecorder::set_caps(const std::string& caps) {
    std::lock_guard<std::mutex> lk(mu_);
    if (caps_.empty()) caps_ = caps;
}

void VideoRecorder::add(const EncodedFrame& item) {
    std::lock_guard<std::mutex> lk(mu_);
    ring_.add(item);
    if (writer_) writer_->push(item);
}

void VideoRecorder::attach(const std::string& run_dir, int64_t pts_from_ns) {
    std::lock_guard<std::mutex> lk(mu_);
    auto writer = std::make_unique<VideoWriter>(run_dir + "/camera.mkv", caps_);
    for (const EncodedFrame& item : ring_.from_pts(pts_from_ns)) writer->push(item, true);
    writer_ = std::move(writer);
}

std::unique_ptr<VideoWriter> VideoRecorder::release() {
    std::lock_guard<std::mutex> lk(mu_);
    return std::move(writer_);
}

std::optional<WriterStats> VideoRecorder::detach() {
    std::unique_ptr<VideoWriter> writer = release();
    if (!writer) return std::nullopt;
    writer->close();
    return writer->stats();
}

size_t VideoRecorder::ring_frames() const {
    std::lock_guard<std::mutex> lk(mu_);
    return ring_.size();
}

}  // namespace rec
