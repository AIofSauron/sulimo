// trt_runner.cpp -- see trt_runner.hpp.
#include "trt_runner.hpp"

#include <NvInferRuntime.h>
#include <cuda_runtime_api.h>

#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace gnet {

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("CUDA ") + what + ": " + cudaGetErrorString(e));
}

class Logger : public nvinfer1::ILogger {
public:
    void log(Severity s, const char* msg) noexcept override {
        if (s <= Severity::kWARNING) std::fprintf(stderr, "[gate_net TensorRT] %s\n", msg);
    }
};

Logger& logger() {
    static Logger L;
    return L;
}

}  // namespace

struct TrtRunner::Impl {
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> ctx;
    cudaStream_t stream = nullptr;
    std::map<std::string, void*> dev;
    std::map<std::string, float*> host;
    int device = 0;
    bool graph_on = false, graph_failed = false;
    long n_graph = 0, n_plain = 0;              // run() calls replayed as the graph / launched kernel by kernel
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t gexec = nullptr;
    std::string graph_err;
    void drop_graph() {
        if (gexec) cudaGraphExecDestroy(gexec);
        if (graph) cudaGraphDestroy(graph);
        gexec = nullptr, graph = nullptr;
    }
    ~Impl() {
        drop_graph();
        ctx.reset();
        engine.reset();
        runtime.reset();
        for (auto& kv : dev) cudaFree(kv.second);
        for (auto& kv : host) cudaFreeHost(kv.second);
        if (stream) cudaStreamDestroy(stream);
    }
};

TrtRunner::TrtRunner(const std::string& path, bool low_priority) : p_(new Impl) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read the engine " + path);
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string blob = ss.str();
    ck(cudaGetDevice(&p_->device), "cudaGetDevice");
    p_->runtime.reset(nvinfer1::createInferRuntime(logger()));
    if (!p_->runtime) throw std::runtime_error("createInferRuntime failed");
    p_->engine.reset(p_->runtime->deserializeCudaEngine(blob.data(), blob.size()));
    if (!p_->engine)
        throw std::runtime_error("the engine does not deserialize on this TensorRT " + trt_version() +
                                 " / this GPU (an engine is per TensorRT version and per GPU: rebuild it here)");
    p_->ctx.reset(p_->engine->createExecutionContext());
    if (!p_->ctx) throw std::runtime_error("createExecutionContext failed");
    int lo = 0, hi = 0;
    ck(cudaDeviceGetStreamPriorityRange(&lo, &hi), "cudaDeviceGetStreamPriorityRange");
    ck(cudaStreamCreateWithPriority(&p_->stream, cudaStreamNonBlocking, low_priority ? lo : hi), "cudaStreamCreateWithPriority");
    const int n = p_->engine->getNbIOTensors();
    int n_in = 0;
    for (int i = 0; i < n; ++i) {
        const char* name = p_->engine->getIOTensorName(i);
        TensorInfo t;
        t.name = name;
        t.input = p_->engine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT;
        n_in += t.input ? 1 : 0;
        const nvinfer1::Dims d = p_->engine->getTensorShape(name);
        t.count = 1;
        for (int k = 0; k < d.nbDims; ++k) {
            if (d.d[k] < 0) throw std::runtime_error(std::string("tensor ") + name + " has a dynamic dimension: "
                                                     "build the engine from the static graph");
            t.shape.push_back(d.d[k]);
            t.count *= static_cast<size_t>(d.d[k]);
        }
        if (p_->engine->getTensorDataType(name) != nvinfer1::DataType::kFLOAT)
            throw std::runtime_error(std::string("tensor ") + name + " is not float32: build with float32 I/O "
                                     "(trtexec --fp16 without --inputIOFormats/--outputIOFormats)");
        void* d_ptr = nullptr;
        float* h_ptr = nullptr;
        ck(cudaMalloc(&d_ptr, t.count * sizeof(float)), "cudaMalloc");
        ck(cudaMallocHost(reinterpret_cast<void**>(&h_ptr), t.count * sizeof(float)), "cudaMallocHost");
        p_->dev[t.name] = d_ptr;
        p_->host[t.name] = h_ptr;
        if (!p_->ctx->setTensorAddress(name, d_ptr))
            throw std::runtime_error(std::string("setTensorAddress failed for ") + name);
        tensors_.push_back(t);
    }
    if (n_in != 1) throw std::runtime_error("the engine has " + std::to_string(n_in) + " inputs; the runtime feeds one");
}

TrtRunner::~TrtRunner() = default;

const TensorInfo& TrtRunner::input() const {
    for (const auto& t : tensors_)
        if (t.input) return t;
    throw std::logic_error("no input");
}

const TensorInfo* TrtRunner::find(const std::string& name) const {
    for (const auto& t : tensors_)
        if (t.name == name) return &t;
    return nullptr;
}

float* TrtRunner::host(const std::string& name) { return p_->host.at(name); }

void TrtRunner::set_cuda_graph(bool on) {
    Impl& P = *p_;
    P.drop_graph();
    P.graph_on = on;
    P.graph_failed = false;
    P.graph_err.clear();
    if (!on) return;
    // capture NOW, at set-up, never mid-run: a capture while other threads of the process do CUDA work (GSC's solver allocating,
    // a legacy-stream copy, a module loading lazily) can be invalidated or break theirs. The caller is single-threaded here (the
    // driver's constructor, before any executor or worker runs). One plain run first (TensorRT's lazy set-up), then the same calls
    // recorded on this stream (thread-local capture mode). Any failure: logged once, the plain launch for good; nothing thrown.
    auto fail = [&](const std::string& why) {
        cudaGetLastError();
        P.drop_graph();
        P.graph_failed = true;
        P.graph_err = why;
        std::fprintf(stderr, "[gate_net TensorRT] CUDA graph: %s; this net runs the plain launch from here on\n", why.c_str());
    };
    try {
        run_plain();
    } catch (const std::exception& e) {
        fail(std::string("the warm-up run failed: ") + e.what());
        return;
    }
    cudaError_t e = cudaStreamBeginCapture(P.stream, cudaStreamCaptureModeThreadLocal);
    if (e != cudaSuccess) return fail(std::string("cudaStreamBeginCapture: ") + cudaGetErrorString(e));
    bool ok = true;
    for (const auto& t : tensors_)
        if (t.input && ok)
            ok = cudaMemcpyAsync(P.dev[t.name], P.host[t.name], t.count * sizeof(float), cudaMemcpyHostToDevice, P.stream) == cudaSuccess;
    ok = ok && P.ctx->enqueueV3(P.stream);
    for (const auto& t : tensors_)
        if (!t.input && ok)
            ok = cudaMemcpyAsync(P.host[t.name], P.dev[t.name], t.count * sizeof(float), cudaMemcpyDeviceToHost, P.stream) == cudaSuccess;
    cudaGraph_t g = nullptr;
    e = cudaStreamEndCapture(P.stream, &g);
    if (!ok || e != cudaSuccess || !g) {
        if (g) cudaGraphDestroy(g);
        return fail(std::string("the capture failed: ") + cudaGetErrorString(e != cudaSuccess ? e : cudaGetLastError()));
    }
    P.graph = g;
    e = cudaGraphInstantiate(&P.gexec, P.graph, 0);
    if (e != cudaSuccess) return fail(std::string("cudaGraphInstantiate: ") + cudaGetErrorString(e));
}

bool TrtRunner::cuda_graph() const { return p_->graph_on; }
bool TrtRunner::graph_active() const { return p_->gexec != nullptr; }
std::string TrtRunner::graph_error() const { return p_->graph_err; }
long TrtRunner::graph_runs() const { return p_->n_graph; }
long TrtRunner::plain_runs() const { return p_->n_plain; }

void TrtRunner::run() {
    Impl& P = *p_;
    if (P.gexec) {
        cudaError_t e = cudaGraphLaunch(P.gexec, P.stream);
        if (e == cudaSuccess) e = cudaStreamSynchronize(P.stream);
        if (e == cudaSuccess) {
            ++P.n_graph;
            return;
        }
        cudaGetLastError();
        P.drop_graph();
        P.graph_failed = true;
        P.graph_err = std::string("cudaGraphLaunch: ") + cudaGetErrorString(e);
        std::fprintf(stderr, "[gate_net TensorRT] CUDA graph: %s; this net runs the plain launch from here on\n", P.graph_err.c_str());
    }
    run_plain();
    ++P.n_plain;
}

void TrtRunner::run_plain() {
    for (const auto& t : tensors_)
        if (t.input)
            ck(cudaMemcpyAsync(p_->dev[t.name], p_->host[t.name], t.count * sizeof(float), cudaMemcpyHostToDevice,
                               p_->stream), "cudaMemcpyAsync H2D");
    if (!p_->ctx->enqueueV3(p_->stream)) throw std::runtime_error("enqueueV3 failed");
    for (const auto& t : tensors_)
        if (!t.input)
            ck(cudaMemcpyAsync(p_->host[t.name], p_->dev[t.name], t.count * sizeof(float), cudaMemcpyDeviceToHost,
                               p_->stream), "cudaMemcpyAsync D2H");
    ck(cudaStreamSynchronize(p_->stream), "cudaStreamSynchronize");
}

std::string TrtRunner::device_name() const {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, p_->device) != cudaSuccess) return "unknown";
    return std::string(prop.name) + " (sm_" + std::to_string(prop.major) + std::to_string(prop.minor) + ")";
}

std::string trt_version() {
    const int v = getInferLibVersion();          // MAJOR * 10000 + MINOR * 100 + PATCH (TensorRT 10)
    return std::to_string(v / 10000) + "." + std::to_string((v / 100) % 100) + "." + std::to_string(v % 100);
}

}  // namespace gnet
