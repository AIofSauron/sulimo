// trt_runner.hpp -- one TensorRT engine, run with the TensorRT 10 tensor-address API (enqueueV3)
// on a CUDA stream of its own at the device's highest priority. The pattern the shelved runtime
// documented (tools/learned/runtime_ref/learned_corner_detector.py TensorRTRunner,
// tools/learned/export/run_engine_infer.py): every I/O tensor by NAME (getNbIOTensors /
// getIOTensorName / getTensorShape / getTensorDataType), one device buffer each, bound once with
// setTensorAddress; pinned host buffers for the copies. Static shapes and float32 I/O only (what
// `trtexec --fp16` builds from the static 1x3x384x640 graph); anything else is refused at load.
// Written against TensorRT 10.3 (JetPack 6.2) and nothing newer.
#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace gnet {

struct TensorInfo {
    std::string name;
    bool input = false;
    std::vector<int64_t> shape;
    size_t count = 0;                           // elements
};

class TrtRunner {
public:
    // low_priority false (the default): the device's highest stream priority (the main net); true: its lowest, so a
    // second engine in the same process (GSC) yields the GPU to the main net's kernels
    explicit TrtRunner(const std::string& engine_path, bool low_priority = false);
    ~TrtRunner();
    TrtRunner(const TrtRunner&) = delete;
    TrtRunner& operator=(const TrtRunner&) = delete;

    const std::vector<TensorInfo>& tensors() const { return tensors_; }
    const TensorInfo& input() const;
    const TensorInfo* find(const std::string& name) const;
    float* host(const std::string& name);       // the pinned host buffer of a tensor
    // input host buffer -> device, enqueueV3, outputs -> host, synchronise. ms: the wall time.
    void run();
    // CUDA graph (default off here; the nodes' `cuda_graph` param): set_cuda_graph(true) captures run()'s H2D, enqueueV3 and D2H into
    // a graph AT ONCE (one plain run first for TensorRT's lazy set-up), and run() then replays it: one launch instead of one per
    // kernel, the same kernels on the same buffers, so the outputs are bit-identical. Call it where nothing else in the process does
    // CUDA work (set-up); nothing is ever captured mid-run. The shapes are static and the buffers bound once, so the graph stays valid
    // for the runner's life. A capture, instantiate or launch error is logged once and this runner runs the plain launch from then on
    // (graph_error() says why); it never throws. set_cuda_graph(false) drops the graph.
    void set_cuda_graph(bool on);
    bool cuda_graph() const;                    // asked for
    bool graph_active() const;                  // a captured graph is being replayed
    std::string graph_error() const;
    long graph_runs() const;                    // run() calls replayed as the graph
    long plain_runs() const;                    // run() calls launched kernel by kernel
    std::string device_name() const;

private:
    void run_plain();
    struct Impl;
    std::unique_ptr<Impl> p_;
    std::vector<TensorInfo> tensors_;
};

std::string trt_version();                      // "10.3.0", from getInferLibVersion() (the library loaded)

}  // namespace gnet
