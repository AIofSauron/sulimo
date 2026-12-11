// gsc_net.cpp -- gsc_net.hpp: E2 L on TensorRT 10 with the GPU pre/post-processing of gsc_net_cu.cu.
#include "gsc_net.hpp"

#include <NvInfer.h>
#if __has_include(<NvOnnxParser.h>)
#include <NvOnnxParser.h>
#define GSC_NET_ONNX 1
#endif
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

#include "gsc_net_cu.hpp"

namespace gsc {

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("gsc net: ") + what + ": " + cudaGetErrorString(e));
}

class Logger : public nvinfer1::ILogger {
    void log(Severity s, const char* msg) noexcept override {
        if (s <= Severity::kWARNING) std::cerr << "[gsc net TensorRT] " << msg << "\n";
    }
};
Logger& logger() {
    static Logger l;
    return l;
}

double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

bool file_exists(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    return static_cast<bool>(f);
}

#ifdef GSC_NET_ONNX
void build_engine(const std::string& onnx, const std::string& engine, bool fp16) {
    std::unique_ptr<nvinfer1::IBuilder> b(nvinfer1::createInferBuilder(logger()));
    std::unique_ptr<nvinfer1::INetworkDefinition> net(b->createNetworkV2(0));
    std::unique_ptr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*net, logger()));
    if (!parser->parseFromFile(onnx.c_str(), static_cast<int>(nvinfer1::ILogger::Severity::kWARNING)))
        throw std::runtime_error("gsc net: cannot parse " + onnx);
    std::unique_ptr<nvinfer1::IBuilderConfig> cfg(b->createBuilderConfig());
    if (fp16) cfg->setFlag(nvinfer1::BuilderFlag::kFP16);
    // an explicitly quantized graph (Q/DQ nodes: tools/amodal_corners/gsc/qat, e.g. gsc_e2l_640x384.qb_int8.onnx) gets INT8 where it
    // carries Q/DQ and FP16 elsewhere, as onboard/net_engine.py --precision int8 builds it; a graph without Q/DQ is unchanged
    for (int i = 0; i < net->getNbLayers(); ++i) {
        const nvinfer1::LayerType t = net->getLayer(i)->getType();
        if (t == nvinfer1::LayerType::kQUANTIZE || t == nvinfer1::LayerType::kDEQUANTIZE) {
            cfg->setFlag(nvinfer1::BuilderFlag::kINT8);
            cfg->setFlag(nvinfer1::BuilderFlag::kFP16);
            break;
        }
    }
    std::unique_ptr<nvinfer1::IHostMemory> plan(b->buildSerializedNetwork(*net, *cfg));
    if (!plan) throw std::runtime_error("gsc net: the engine build failed for " + onnx);
    std::ofstream f(engine, std::ios::binary);
    f.write(static_cast<const char*>(plan->data()), static_cast<std::streamsize>(plan->size()));
    if (!f) throw std::runtime_error("gsc net: cannot write " + engine);
}
#endif

}  // namespace

CellsIn NetCells::view() const {
    CellsIn c;
    c.n = n;
    c.j = j.data();
    c.i = i.data();
    c.pgate = pgate.data();
    c.bar = bar.data();
    c.pmem = pmem.data();
    c.xy = xy.data();
    c.L = L.data();
    c.ctr = ctr.data();
    c.seg = seg.data();
    return c;
}

struct GscNetGpu::Impl {
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> ctx;
    cudaStream_t stream = nullptr;
    float thr = 0.3f;
    std::string in_name, out_name, info;
    // device
    uint8_t* d_src = nullptr;
    size_t src_cap = 0;
    float* d_canvas = nullptr;
    float* d_out = nullptr;
    // the D2H block: count | seg | pic640 | cells (NF x NCELL)
    char* d_blk = nullptr;
    char* h_blk = nullptr;
    uint8_t* h_src = nullptr;
    size_t hsrc_cap = 0;
    size_t o_seg = 0, o_pic = 0, o_cells = 0, blk = 0;
    cudaEvent_t ev[6] = {};
    // CUDA graphs, one per picture size captured at set-up (prepare_graphs); never captured mid-run
    struct Graph {
        int w = 0, h = 0;
        size_t step = 0;
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t gexec = nullptr;
    };
    bool graph_on = false, graph_failed = false;
    std::vector<Graph> graphs;
    const void* g_src = nullptr;                // the staging buffers the graphs read / write (fixed after prepare_graphs)
    const void* g_hsrc = nullptr;
    long n_graph = 0, n_plain = 0;
    std::string graph_err;
    void drop_graph() {
        for (auto& g : graphs) {
            if (g.gexec) cudaGraphExecDestroy(g.gexec);
            if (g.graph) cudaGraphDestroy(g.graph);
        }
        graphs.clear();
    }
    void fail(const std::string& why) {
        cudaGetLastError();
        drop_graph();
        graph_failed = true;
        graph_err = why;
        std::fprintf(stderr, "[gsc net TensorRT] CUDA graph: %s; GSC's net runs the plain launch from here on\n", why.c_str());
    }
    void ensure(size_t bytes) {                 // the staging buffers grow to the largest picture
        if (bytes > src_cap) {
            if (d_src) cudaFree(d_src);
            ck(cudaMalloc(&d_src, bytes), "malloc src");
            src_cap = bytes;
        }
        if (bytes > hsrc_cap) {
            if (h_src) cudaFreeHost(h_src);
            ck(cudaMallocHost(&h_src, bytes), "malloc host src");
            hsrc_cap = bytes;
        }
    }
    // the GPU part of run(): launched (plain) or recorded (capture)
    void issue(int w, int h, size_t step, size_t bytes) {
        cudaEventRecord(ev[0], stream);
        ck(cudaMemcpyAsync(d_src, h_src, bytes, cudaMemcpyHostToDevice, stream), "H2D");
        cudaEventRecord(ev[1], stream);
        netcu::prep(d_src, w, h, step, reinterpret_cast<uint8_t*>(d_blk + o_pic), d_canvas, stream);
        cudaEventRecord(ev[2], stream);
        if (!ctx->enqueueV3(stream)) throw std::runtime_error("gsc net: enqueueV3 failed");
        cudaEventRecord(ev[3], stream);
        netcu::decode(d_out, thr, reinterpret_cast<uint8_t*>(d_blk + o_seg), reinterpret_cast<float*>(d_blk + o_cells),
                      reinterpret_cast<int*>(d_blk), stream);
        cudaEventRecord(ev[4], stream);
        ck(cudaMemcpyAsync(h_blk, d_blk, blk, cudaMemcpyDeviceToHost, stream), "D2H");
        cudaEventRecord(ev[5], stream);
    }
    ~Impl() {
        drop_graph();
        for (auto& e : ev)
            if (e) cudaEventDestroy(e);
        ctx.reset();
        engine.reset();
        runtime.reset();
        if (d_src) cudaFree(d_src);
        if (d_canvas) cudaFree(d_canvas);
        if (d_out) cudaFree(d_out);
        if (d_blk) cudaFree(d_blk);
        if (h_blk) cudaFreeHost(h_blk);
        if (h_src) cudaFreeHost(h_src);
        if (stream) cudaStreamDestroy(stream);
    }
};

GscNetGpu::GscNetGpu(const std::string& engine, const std::string& onnx, bool fp16, float thr, bool low_priority) : p_(new Impl) {
    p_->thr = thr;
    if (!file_exists(engine)) {
#ifdef GSC_NET_ONNX
        if (onnx.empty()) throw std::runtime_error("gsc net: no engine at " + engine + " and no ONNX to build it from");
        build_engine(onnx, engine, fp16);
#else
        (void)fp16;
        throw std::runtime_error("gsc net: no engine at " + engine + " (this build has no ONNX parser to build one from " + onnx + ")");
#endif
    }
    std::ifstream f(engine, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string blob = ss.str();
    p_->runtime.reset(nvinfer1::createInferRuntime(logger()));
    p_->engine.reset(p_->runtime->deserializeCudaEngine(blob.data(), blob.size()));
    if (!p_->engine) throw std::runtime_error("gsc net: " + engine + " does not deserialize here (an engine is per TensorRT version and GPU)");
    p_->ctx.reset(p_->engine->createExecutionContext());
    int lo = 0, hi = 0;
    ck(cudaDeviceGetStreamPriorityRange(&lo, &hi), "stream priorities");
    ck(cudaStreamCreateWithPriority(&p_->stream, cudaStreamNonBlocking, low_priority ? lo : hi), "stream");
    for (int k = 0; k < p_->engine->getNbIOTensors(); ++k) {
        const char* nm = p_->engine->getIOTensorName(k);
        const nvinfer1::Dims d = p_->engine->getTensorShape(nm);
        std::vector<int64_t> sh(d.d, d.d + d.nbDims);
        if (p_->engine->getTensorDataType(nm) != nvinfer1::DataType::kFLOAT) throw std::runtime_error("gsc net: float32 I/O expected");
        if (p_->engine->getTensorIOMode(nm) == nvinfer1::TensorIOMode::kINPUT) {
            if (sh != std::vector<int64_t>{1, 3, netcu::CH, netcu::W}) throw std::runtime_error("gsc net: input is not 1 x 3 x 384 x 640");
            p_->in_name = nm;
        } else {
            if (sh != std::vector<int64_t>{1, netcu::OUT_C, netcu::OUT_H, netcu::OUT_W}) throw std::runtime_error("gsc net: output is not E2 L's");
            p_->out_name = nm;
        }
    }
    ck(cudaMalloc(&p_->d_canvas, sizeof(float) * 3 * netcu::CH * netcu::W), "malloc canvas");
    ck(cudaMalloc(&p_->d_out, sizeof(float) * netcu::OUT_C * netcu::OUT_H * netcu::OUT_W), "malloc out");
    p_->ctx->setTensorAddress(p_->in_name.c_str(), p_->d_canvas);
    p_->ctx->setTensorAddress(p_->out_name.c_str(), p_->d_out);
    p_->o_seg = 256;
    p_->o_pic = p_->o_seg + ((netcu::NCELL + 255) / 256) * 256;
    p_->o_cells = p_->o_pic + ((static_cast<size_t>(netcu::W) * netcu::H * 3 + 255) / 256) * 256;
    p_->blk = p_->o_cells + sizeof(float) * netcu::NF * netcu::NCELL;
    ck(cudaMalloc(&p_->d_blk, p_->blk), "malloc blk");
    ck(cudaMallocHost(&p_->h_blk, p_->blk), "malloc host blk");
    for (auto& e : p_->ev) ck(cudaEventCreate(&e), "event");
    cudaDeviceProp prop{};
    int dev = 0;
    cudaGetDevice(&dev);
    cudaGetDeviceProperties(&prop, dev);
    const int v = getInferLibVersion();
    p_->info = std::string("E2 L on TensorRT ") + std::to_string(v / 10000) + "." + std::to_string((v / 100) % 100) + "." + std::to_string(v % 100) +
               ", " + prop.name + ", " + engine;
}

GscNetGpu::~GscNetGpu() = default;

std::string GscNetGpu::info() const { return p_->info; }

void GscNetGpu::set_cuda_graph(bool on) {
    p_->graph_on = on;
    if (!on) p_->drop_graph();
}

void GscNetGpu::prepare_graphs(const std::vector<std::array<int, 3>>& sizes) {
    Impl& P = *p_;
    if (!P.graph_on || P.graph_failed) return;
    P.drop_graph();
    try {
        size_t big = 0;
        for (const auto& z : sizes) big = std::max(big, static_cast<size_t>(z[2]) * static_cast<size_t>(z[1]));
        P.ensure(big);                             // every size's graph reads the same staging buffers
        std::memset(P.h_src, 0, big);
        P.g_src = P.d_src, P.g_hsrc = P.h_src;
        for (const auto& z : sizes) {
            const int w = z[0], h = z[1];
            const size_t step = static_cast<size_t>(z[2]), bytes = step * static_cast<size_t>(h);
            if (w < netcu::W || h < netcu::H || step < static_cast<size_t>(w) * 3) continue;   // not a picture run() takes
            P.issue(w, h, step, bytes);            // plain first: TensorRT's lazy set-up and the decode scratch
            ck(cudaStreamSynchronize(P.stream), "sync");
            cudaError_t e = cudaStreamBeginCapture(P.stream, cudaStreamCaptureModeThreadLocal);
            if (e != cudaSuccess) return P.fail(std::string("cudaStreamBeginCapture: ") + cudaGetErrorString(e));
            std::string why;
            try {
                P.issue(w, h, step, bytes);
            } catch (const std::exception& ex) {
                why = ex.what();
            }
            Impl::Graph g;
            g.w = w, g.h = h, g.step = step;
            e = cudaStreamEndCapture(P.stream, &g.graph);
            if (!why.empty() || e != cudaSuccess || !g.graph) {
                if (g.graph) cudaGraphDestroy(g.graph);
                return P.fail("the capture failed: " + (why.empty() ? std::string(cudaGetErrorString(e)) : why));
            }
            e = cudaGraphInstantiate(&g.gexec, g.graph, 0);
            if (e != cudaSuccess) {
                cudaGraphDestroy(g.graph);
                return P.fail(std::string("cudaGraphInstantiate: ") + cudaGetErrorString(e));
            }
            P.graphs.push_back(g);
        }
    } catch (const std::exception& ex) {
        P.fail(std::string("set-up: ") + ex.what());
    }
}

bool GscNetGpu::cuda_graph() const { return p_->graph_on; }
bool GscNetGpu::graph_active() const { return !p_->graphs.empty(); }
int GscNetGpu::graph_captures() const { return static_cast<int>(p_->graphs.size()); }
std::string GscNetGpu::graph_error() const { return p_->graph_err; }
long GscNetGpu::graph_runs() const { return p_->n_graph; }
long GscNetGpu::plain_runs() const { return p_->n_plain; }

void GscNetGpu::run(const uint8_t* bgr, int w, int h, size_t step, NetCells& out, std::vector<uint8_t>& pic640, NetTiming* tm) {
    const auto t0 = std::chrono::steady_clock::now();
    Impl& P = *p_;
    const size_t bytes = step * static_cast<size_t>(h);
    P.ensure(bytes);
    if (!P.graphs.empty() && (P.d_src != P.g_src || P.h_src != P.g_hsrc))   // a picture larger than every captured one moved them
        P.fail("a picture larger than the captured sizes (" + std::to_string(w) + " x " + std::to_string(h) + ") moved the staging buffers");
    std::memcpy(P.h_src, bgr, bytes);                // pinned staging (the H2D then runs at full speed and asynchronously)
    const double t_stage = ms_since(t0);
    const auto t1 = std::chrono::steady_clock::now();
    bool launched = false;
    for (const auto& g : P.graphs) {
        if (g.w != w || g.h != h || g.step != step) continue;
        const cudaError_t e = cudaGraphLaunch(g.gexec, P.stream);
        if (e == cudaSuccess) {
            launched = true;
            ++P.n_graph;
        } else {
            P.fail(std::string("cudaGraphLaunch: ") + cudaGetErrorString(e));
        }
        break;
    }
    if (!launched) {                                 // no graph of this size (never captured mid-run): kernel by kernel
        P.issue(w, h, step, bytes);
        ++P.n_plain;
    }
    ck(cudaStreamSynchronize(P.stream), "sync");
    const double t_gpu = ms_since(t1);
    int n = 0;
    std::memcpy(&n, P.h_blk, sizeof(int));
    out.n = n;
    out.seg.assign(reinterpret_cast<uint8_t*>(P.h_blk + P.o_seg), reinterpret_cast<uint8_t*>(P.h_blk + P.o_seg) + netcu::NCELL);
    pic640.assign(reinterpret_cast<uint8_t*>(P.h_blk + P.o_pic), reinterpret_cast<uint8_t*>(P.h_blk + P.o_pic) + netcu::W * netcu::H * 3);
    const float* c = reinterpret_cast<const float*>(P.h_blk + P.o_cells);
    auto fld = [&](int f, int k) { return c[static_cast<size_t>(f) * netcu::NCELL + k]; };
    out.j.resize(n); out.i.resize(n); out.bar.resize(n);
    out.pgate.resize(n); out.pside.resize(n); out.pbar.resize(n);
    out.pmem.resize(3 * n); out.xy.resize(2 * n); out.L.resize(3 * n); out.ctr.resize(3 * n);
    for (int k = 0; k < n; ++k) {
        out.j[k] = static_cast<int>(fld(0, k));
        out.i[k] = static_cast<int>(fld(1, k));
        out.pgate[k] = fld(2, k);
        out.pside[k] = fld(3, k);
        out.bar[k] = static_cast<int>(fld(4, k));
        out.pbar[k] = fld(5, k);
        for (int e = 0; e < 3; ++e) out.pmem[3 * k + e] = fld(6 + e, k);
        for (int e = 0; e < 2; ++e) out.xy[2 * k + e] = fld(9 + e, k);
        for (int e = 0; e < 3; ++e) out.L[3 * k + e] = fld(11 + e, k);
        for (int e = 0; e < 3; ++e) out.ctr[3 * k + e] = fld(14 + e, k);
    }
    if (tm) {
        float* f[5] = {&tm->h2d, &tm->prep, &tm->infer, &tm->decode, &tm->d2h};
        for (int k = 0; k < 5; ++k) cudaEventElapsedTime(f[k], P.ev[k], P.ev[k + 1]);
        tm->stage = t_stage;
        tm->gpu = t_gpu;
        tm->total = ms_since(t0);
    }
}

void gpu_area_resize(const uint8_t* bgr, int w, int h, size_t step, uint8_t* out640) {
    uint8_t *d_src = nullptr, *d_pic = nullptr;
    float* d_can = nullptr;
    ck(cudaMalloc(&d_src, step * h), "malloc");
    ck(cudaMalloc(&d_pic, netcu::W * netcu::H * 3), "malloc");
    ck(cudaMalloc(&d_can, sizeof(float) * 3 * netcu::CH * netcu::W), "malloc");
    ck(cudaMemcpy(d_src, bgr, step * h, cudaMemcpyHostToDevice), "H2D");
    netcu::prep(d_src, w, h, step, d_pic, d_can, nullptr);
    ck(cudaMemcpy(out640, d_pic, netcu::W * netcu::H * 3, cudaMemcpyDeviceToHost), "D2H");
    cudaFree(d_src);
    cudaFree(d_pic);
    cudaFree(d_can);
}

}  // namespace gsc
