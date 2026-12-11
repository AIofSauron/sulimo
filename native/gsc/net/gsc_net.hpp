// gsc_net.hpp -- E2 L, GSC's net, on the GPU end to end (2026-11-09): the camera picture in (any size; the 1920 x 1080 tap is an exact
// 3 x 3 area mean), INTER_AREA to 640 x 360, the 640 x 384 canvas (pad 114, RGB / 255), the TensorRT engine (FP16 by default; built on the
// device from the ONNX when the engine file is missing and the ONNX parser is there), and gsc_frame.GscNet.decode on the GPU (softmaxes,
// p(face) + p(side) >= thr, the cells compacted in row-major order). One H2D (the picture), one D2H (the cells, the seg, the 640 x 360
// picture the print scorer reads), one stream sync a picture.
#pragma once

#include <memory>
#include <array>
#include <string>
#include <vector>

#include "../gsc.hpp"

namespace gsc {

struct NetCells {                     // gsc_frame.GscNet.decode's cells (float16 fields rounded through half, as the Python stores them)
    int n = 0;
    std::vector<int> j, i, bar;
    std::vector<double> pgate, pside, pbar, pmem, xy, L, ctr;   // pmem 3n, xy 2n, L 3n, ctr 3n
    std::vector<uint8_t> seg;         // GH x GW argmax of the seg head
    CellsIn view() const;             // the chain's input (pointers into this object)
};

struct NetTiming {                    // ms
    double stage = 0, gpu = 0, total = 0;   // host staging copy; H2D + resize + TensorRT + decode + D2H (one sync); everything
    float h2d = 0, prep = 0, infer = 0, decode = 0, d2h = 0;   // GPU events between the stages
};

class GscNetGpu {
public:
    // engine: a TensorRT engine file (float32 I/O, input 1 x 3 x 384 x 640, output 1 x 28 x 96 x 160). onnx: when non-empty and the
    // engine file is missing, the engine is built from it here (fp16 true: FP16 kernels allowed) and saved at `engine`.
    // low_priority: the stream yields to the main net's kernels.
    GscNetGpu(const std::string& engine, const std::string& onnx = "", bool fp16 = true, float thr = 0.3f, bool low_priority = true);
    ~GscNetGpu();
    GscNetGpu(const GscNetGpu&) = delete;
    GscNetGpu& operator=(const GscNetGpu&) = delete;
    // bgr: a BGR8 picture h x w (row stride `step` bytes) in host memory. out: the cells; pic640: the 640 x 360 BGR picture
    void run(const uint8_t* bgr, int w, int h, size_t step, NetCells& out, std::vector<uint8_t>& pic640, NetTiming* tm = nullptr);
    std::string info() const;
    // CUDA graphs (default off here; the nodes' `cuda_graph` param): prepare_graphs(sizes) captures run()'s GPU part (H2D, prep,
    // enqueueV3, decode, D2H and the timing events) once per picture size {w, h, step} AT ONCE (each after one plain run: TensorRT's
    // lazy set-up, the decode scratch); run() then replays the graph of its picture's size: one launch instead of one per kernel, the
    // same kernels on the same buffers, so the cells are bit-identical. Call it where nothing else in the process does CUDA work
    // (set-up, before the workers start): nothing is ever captured mid-run, a size without a graph runs the plain launch. Any capture,
    // instantiate or launch error is logged once and the net runs the plain launch from then on (graph_error()); never thrown.
    void set_cuda_graph(bool on);
    void prepare_graphs(const std::vector<std::array<int, 3>>& sizes);
    bool cuda_graph() const;
    bool graph_active() const;
    int graph_captures() const;                 // the sizes captured
    std::string graph_error() const;
    long graph_runs() const;                    // run() calls replayed as a graph
    long plain_runs() const;                    // run() calls launched kernel by kernel

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

// the INTER_AREA resize alone (diagnostics: against cv2.resize)
void gpu_area_resize(const uint8_t* bgr, int w, int h, size_t step, uint8_t* out640);

}  // namespace gsc
