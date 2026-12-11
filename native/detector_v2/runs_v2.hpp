// runs_v2.hpp -- 8-connected components of a binary mask as row runs (2026-11-17, the V3 fast path).
//
// V3's segmentation labels whole frames only to ask set questions of the components: which ones hold a strong pixel, their
// areas and boxes, which ones hold a pixel some other mask lacks; the answers are masks again (Segmenter::hysteresis_mask,
// PipelineV2::add_chroma_). None of them depends on the label numbering, so a run-length labelling gives the SAME bytes as
// cv::connectedComponentsWithStats(.., 8) at a fraction of the cost: a mask is a few thousand runs, labelled by a union-find
// over the runs of adjacent rows (8-adjacent iff their column ranges overlap after widening one by a pixel) instead of a
// full-frame int image. The same construction as gn::Core::hysteresis (native/detector/detect.cpp). Used under v3_fast() only;
// test_v3_runs checks it against OpenCV's labelling (the same partition, areas and boxes) on random and adversarial masks.
#pragma once

#include <opencv2/core.hpp>

#include <cstdint>
#include <vector>

namespace gv2 {

struct MaskRuns {
    struct Run {
        int y, x0, x1, comp;   // x1 inclusive; comp in [0, n)
    };
    int W = 0, H = 0;
    int n = 0;                         // components (no background label)
    std::vector<Run> runs;             // raster order
    std::vector<int> row0;             // row y's runs: [row0[y], row0[y + 1])
    std::vector<long> area;            // per component
    std::vector<int> left, top, right, bottom;   // per component, right / bottom inclusive
};

// m: CV_8U, nonzero = on. Components are 8-connected.
void mask_runs8(const cv::Mat& m, MaskRuns& out);

// the number of nonzero bytes of row y of m in columns [x0, x1]
int count_nonzero_span(const cv::Mat& m, int y, int x0, int x1);
// whether row y of m has a zero byte in columns [x0, x1]
bool any_zero_span(const cv::Mat& m, int y, int x0, int x1);

}  // namespace gv2
