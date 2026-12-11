// learned_driver.cpp -- see learned_driver.hpp.
#include "learned_driver.hpp"

#include <algorithm>
#include <chrono>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

namespace gnet {

namespace {
double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}
std::string shape_str(const std::vector<int64_t>& s) {
    std::string o = "(";
    for (size_t i = 0; i < s.size(); ++i) o += (i ? ", " : "") + std::to_string(s[i]);
    return o + ")";
}
}  // namespace

LearnedFrameDriver::LearnedFrameDriver(DriverConfig cfg) : cfg_(std::move(cfg)) {
    if (!known_decoder(cfg_.decode.name))
        throw std::invalid_argument("DET_NET_DECODE " + cfg_.decode.name +
                                    " cannot run on TensorRT (rtmo_head and yolo_head can; rtmo_ort's NMS has no "
                                    "plugin on JetPack 6.2: export the head-only graph)");
    const int N = n_priors(cfg_.decode.name, cfg_.input_w, cfg_.input_h);
    if (cfg_.n_priors && cfg_.n_priors != N)
        throw std::invalid_argument("the Python decoder expects " + std::to_string(cfg_.n_priors) +
                                    " priors, the C++ " + std::to_string(N));
    cfg_.n_priors = N;
    trt_.reset(new TrtRunner(cfg_.engine));
    trt_->set_cuda_graph(cfg_.cuda_graph);
    const TensorInfo& in = trt_->input();
    in_name_ = in.name;
    const std::vector<int64_t> want_in = {1, 3, cfg_.input_h, cfg_.input_w};
    if (in.shape != want_in)
        throw std::invalid_argument("engine input " + in.name + " is " + shape_str(in.shape) +
                                    ", DET_NET_INPUT_W/H say " + shape_str(want_in));
    // a top-K engine: anchor_idx (1, K) and every output on K rows, 0 < K <= N
    int R = N;
    if (const TensorInfo* ai = trt_->find("anchor_idx")) {
        const TensorInfo* sc = trt_->find("scores");
        if (ai->input || ai->shape.size() != 2 || ai->shape[0] != 1 || !sc || sc->shape.size() != 2 || ai->shape[1] != sc->shape[1] ||
            ai->shape[1] < 1 || ai->shape[1] > N)
            throw std::invalid_argument("decoder " + cfg_.decode.name + ": a top-K engine needs anchor_idx (1, K) and scores (1, K), " +
                                        "0 < K <= " + std::to_string(N) + "; anchor_idx is " + shape_str(ai->shape) +
                                        (sc ? ", scores " + shape_str(sc->shape) : std::string(", no scores")));
        R = static_cast<int>(ai->shape[1]);
        topk_ = true;
    }
    rows_ = R;
    std::map<std::string, std::vector<int64_t>> want = {
        {"scores", {1, R}}, {"bboxes", {1, R, 4}}, {"kpts", {1, R, 8, 2}}, {"kpt_scores", {1, R, 8}}};
    if (cfg_.decode.name == "rtmo_dcc_cpu") {
        // stage D: the engine ends at the head's convs (pose (1, R, P) instead of kpts); the DCC runs here, on the survivors
        dcc_.reset(new DccCpu(cfg_.dcc_weights.empty() ? cfg_.engine + ".dcc" : cfg_.dcc_weights));
        if (dcc_->n_priors() != N)
            throw std::invalid_argument("decoder rtmo_dcc_cpu: the DCC weights " + dcc_->path() + " have " + std::to_string(dcc_->n_priors()) +
                                        " priors, this input " + std::to_string(N));
        if (!cfg_.dcc_onnx_sha256.empty() && dcc_->meta("onnx_sha256") != cfg_.dcc_onnx_sha256)
            throw std::invalid_argument("decoder rtmo_dcc_cpu: the DCC weights " + dcc_->path() + " were written for the graph " +
                                        dcc_->meta("onnx_sha256") + ", the engine was built from " + cfg_.dcc_onnx_sha256 +
                                        " -- not the same export (export_head_size.py --dcc-cpu writes the pair)");
        dcc_->set_threads(cfg_.dcc_threads);
        want.erase("kpts");
        want["pose"] = {1, R, dcc_->pose_dim()};
    }
    for (const auto& kv : want) {
        const TensorInfo* t = trt_->find(kv.first);
        if (!t || t->input)
            throw std::invalid_argument("decoder " + cfg_.decode.name + ": the engine has no output " + kv.first);
        if (t->shape != kv.second)
            throw std::invalid_argument("decoder " + cfg_.decode.name + ": output " + kv.first + " is " +
                                        shape_str(t->shape) + ", expected " + shape_str(kv.second) +
                                        " -- the wrong DET_NET_DECODE for this engine, or the wrong input size");
    }
}

NetResult LearnedFrameDriver::infer(const cv::Mat& tap) {
    if (tap.type() != CV_8UC3 || tap.empty()) throw std::invalid_argument("infer: a BGR uint8 HxWx3 image");
    NetResult r;
    const double t0 = now_ms();
    const int W = cfg_.input_w, H = cfg_.input_h;
    // gate_net.letterbox_affine / letterbox: the same arithmetic in the same order, M in float32
    const double s = std::min(W / static_cast<double>(tap.cols), H / static_cast<double>(tap.rows));
    const double px = (W - tap.cols * s) / 2.0, py = (H - tap.rows * s) / 2.0;
    cv::Mat M(2, 3, CV_32F);
    M.at<float>(0, 0) = static_cast<float>(s);
    M.at<float>(0, 1) = 0.0f;
    M.at<float>(0, 2) = static_cast<float>(px);
    M.at<float>(1, 0) = 0.0f;
    M.at<float>(1, 1) = static_cast<float>(s);
    M.at<float>(1, 2) = static_cast<float>(py);
    cv::warpAffine(tap, canvas_, M, cv::Size(W, H), cv::INTER_LINEAR, cv::BORDER_CONSTANT,
                   cv::Scalar(114.0, 114.0, 114.0));
    float* x = trt_->host(in_name_);
    const size_t plane = static_cast<size_t>(W) * H;
    for (int yy = 0; yy < H; ++yy) {
        const uint8_t* row = canvas_.ptr<uint8_t>(yy);
        for (int xx = 0; xx < W; ++xx) {
            const size_t o = static_cast<size_t>(yy) * W + xx;
            x[o] = row[3 * xx + 0];
            x[plane + o] = row[3 * xx + 1];
            x[2 * plane + o] = row[3 * xx + 2];
        }
    }
    const double t1 = now_ms();
    trt_->run();
    const double t2 = now_ms();
    if (dcc_)
        r.inst = decode_dcc_cpu(cfg_.decode, rows_, trt_->host("scores"), trt_->host("bboxes"), trt_->host("kpt_scores"), trt_->host("pose"),
                                topk_ ? trt_->host("anchor_idx") : nullptr, *dcc_, r.n_raw, &r.ms_dcc);
    else
        r.inst = decode_head(cfg_.decode, rows_, trt_->host("scores"), trt_->host("bboxes"), trt_->host("kpts"), trt_->host("kpt_scores"),
                             r.n_raw);
    if (topk_) r.topk_saturated = r.n_raw == rows_;   // every one of the K rows above tau (the decode's own float32 compare)
    for (const Instance& in : r.inst) {
        std::array<double, 4> b;
        b[0] = (static_cast<double>(in.box[0]) - px) / s;
        b[1] = (static_cast<double>(in.box[1]) - py) / s;
        b[2] = (static_cast<double>(in.box[2]) - px) / s;
        b[3] = (static_cast<double>(in.box[3]) - py) / s;
        std::array<double, 16> k;
        for (int c = 0; c < 8; ++c) {
            k[2 * c] = (static_cast<double>(in.kpts[2 * c]) - px) / s;
            k[2 * c + 1] = (static_cast<double>(in.kpts[2 * c + 1]) - py) / s;
        }
        r.box_src.push_back(b);
        r.kpts_src.push_back(k);
    }
    const double t3 = now_ms();
    r.ms_pre = t1 - t0;
    r.ms_infer = t2 - t1;
    r.ms_decode = t3 - t2;
    r.ms_total = t3 - t0;
    return r;
}

}  // namespace gnet
