// gsc_net_cu.hpp -- the kernels of gsc_net.hpp behind plain types (nvcc compiles gsc_net_cu.cu; g++ the TensorRT side).
#pragma once

#include <cstddef>
#include <cstdint>

namespace gsc {
namespace netcu {

constexpr int W = 640, H = 360, CH = 384, CROW0 = 12;          // picture, canvas height, canvas row of picture row 0
constexpr int GW = 160, GH = 90, OUT_C = 28, OUT_H = 96, OUT_W = 160, OROW0 = 3;
constexpr int NF = 17;                                            // compacted fields a cell (see k_decode)
constexpr int NCELL = GW * GH;

// the picture (device, h x w BGR, row stride step) -> pic640 (device, 640 x 360 BGR, INTER_AREA) and canvas (device, 1 x 3 x 384 x 640
// float, RGB / 255, pad 114)
void prep(const uint8_t* d_src, int w, int h, size_t step, uint8_t* d_pic, float* d_canvas, void* stream);
// the net's raw output (device, 1 x 28 x 96 x 160) -> seg (GH x GW), the compacted cells (NF x NCELL floats, row-major cell order),
// their count (device int); thr: p(face) + p(side)
void decode(const float* d_out, float thr, uint8_t* d_seg, float* d_cells, int* d_count, void* stream);

}  // namespace netcu
}  // namespace gsc
