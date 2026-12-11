// test_gsc_deadline.cpp -- frame_deadline_ms in GSC's chain (gsc_deadline.hpp's GroupCut, the loop Chain::publish runs) and the
// shared pieces (native/common/frame_deadline.hpp), on simulated LATE frames: groups whose three stages take 8 ms an item on four
// threads against a 30 ms deadline. tools/test_gsc_deadline.py builds and runs it (g++, POSIX).
//
// It checks: a late frame publishes by the deadline (plus one item in flight) only complete groups, every near (protected) group among
// them, the far ones dropped and counted; a frame of near groups alone overruns rather than drop one; the order is protected, then
// the longest dropped, then most cells (a sparse spurious group never outranks a real gate); aging rotates the far groups so none starves over a run of busy
// frames; the next frames' admission (the wave estimate) starts only what fits; a deadline already past still publishes the
// protected groups; no deadline runs every group in the group order; the budget cap, the reserve and the frame gaps.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#include "gsc_deadline.hpp"
#include "gsc_par.hpp"

using aigp::dl::clk;

static int fails = 0;
#define CHECK(c, ...)                                   \
    do {                                                \
        if (!(c)) {                                     \
            std::printf("FAIL %s: ", #c);               \
            std::printf(__VA_ARGS__);                   \
            std::printf("\n");                          \
            ++fails;                                    \
        }                                               \
    } while (0)

struct FrameOut {
    std::vector<int> published;            // groups with every stage done and not dropped
    std::vector<char> dropped;
    std::vector<int> stages_done;          // per group
    double ms = 0;
    int cut_admit = 0, cut_late = 0;
    double next_wave = 0;
};

// the chain's shape: stage loops over the groups in GroupCut's order, each item checked at its start; publish what is complete
static FrameOut run_frame(const std::vector<gsc::GroupInfo>& info, double deadline_ms, double wave_ms, int T = 4, int stages = 3, int item_ms = 8) {
    const int ng = static_cast<int>(info.size());
    const auto t0 = clk::now();
    gsc::GroupCut cut(aigp::dl::Deadline::after(t0, deadline_ms), info, T, wave_ms);
    std::vector<int> done(ng, 0);
    for (int s = 0; s < stages; ++s) {
        gsc::par_for_n(T, ng, [&](int i) {
            const int g = cut.order(i);
            if (cut.out_of_frame(g)) return;
            std::this_thread::sleep_for(std::chrono::milliseconds(item_ms));
            ++done[g];                      // one item a group a stage: no two threads touch the same g
        });
    }
    FrameOut o;
    o.ms = aigp::dl::ms_between(t0, clk::now());
    o.dropped.assign(ng, 0);
    for (int g = 0; g < ng; ++g) {
        if (cut.dropped(g)) {
            o.dropped[g] = 1;
            continue;
        }
        CHECK(done[g] == stages, "group %d published with %d of %d stages", g, done[g], stages);
        o.published.push_back(g);
    }
    o.stages_done = done;
    o.cut_admit = cut.n_cut_admit();
    o.cut_late = cut.n_cut_late();
    o.next_wave = cut.next_wave_ms(wave_ms, o.ms);
    if (deadline_ms > 0)
        for (int g = 0; g < ng; ++g)
            if (cut.is_protected(g)) CHECK(!o.dropped[g], "protected group %d (%.1f m) dropped", g, info[g].range_m);
    return o;
}

static gsc::GroupInfo gi(double range_m, double cells, double u = 0) {
    gsc::GroupInfo f;
    f.range_m = range_m;
    f.extent_px = cells;
    f.cells = static_cast<size_t>(cells);
    f.u = u;
    return f;
}

int main() {
    // ten groups: two near (2.5 m, 4 m: protected), eight far (8 .. 20 m), cells shrinking with range; shuffled
    std::vector<gsc::GroupInfo> ten;
    const double ranges[10] = {12, 2.5, 16, 8, 20, 4, 10, 14, 18, 9};
    for (int g = 0; g < 10; ++g) ten.push_back(gi(ranges[g], 600.0 / ranges[g], 50.0 * g));

    // ---- the late frame, first of its kind (no wave estimate yet: every group starts, the cut drops the rest)
    const FrameOut a = run_frame(ten, 30.0, -1.0);
    std::printf("late frame: %.1f ms, %zu of 10 published, %d not admitted, %d cut late, next wave %.1f ms\n", a.ms, a.published.size(),
                a.cut_admit, a.cut_late, a.next_wave);
    CHECK(a.ms <= 30.0 + 8.0 + 12.0, "published at %.1f ms, past the 30 ms deadline + one 8 ms item in flight + 12 ms slack", a.ms);
    CHECK(!a.dropped[1] && !a.dropped[5], "a near group dropped");
    CHECK(a.published.size() < 10, "everything published: the frame was not late");
    CHECK(a.cut_late + a.cut_admit == 10 - static_cast<int>(a.published.size()), "dropped %d, counted %d", 10 - static_cast<int>(a.published.size()),
          a.cut_late + a.cut_admit);
    std::printf("ok late_frame_partial\n");

    // ---- the order: protected, then the longest dropped, then most cells; a sparse spurious group (its range unknown: the vote and
    // the extent disagree) is never protected and never outranks a real gate
    {
        std::vector<gsc::GroupInfo> v = {gi(30, 10), gi(9, 70), gi(2.0, 300), gi(12, 50), gi(15, 40)};
        v[0].range_m = 1e9;                // spurious: its range unknown
        v[4].age = 1;                      // dropped last frame
        gsc::GroupCut c(aigp::dl::Deadline::after(clk::now(), 30.0), v, 4, -1.0);
        CHECK(c.order(0) == 2 && c.is_protected(2), "the near group first (got %d)", c.order(0));
        CHECK(c.order(1) == 4, "the oldest dropped group second (got %d)", c.order(1));
        CHECK(!c.is_protected(0), "a group of unknown range protected");
        CHECK(c.order(2) == 1 && c.order(3) == 3 && c.order(4) == 0, "then most cells first, the spurious group last (%d %d %d)", c.order(2), c.order(3),
              c.order(4));
        // no group under 6 m: the one with the most cells is protected all the same
        std::vector<gsc::GroupInfo> w = {gi(9, 40), gi(11, 90), gi(30, 5)};
        gsc::GroupCut c2(aigp::dl::Deadline::after(clk::now(), 30.0), w, 4, -1.0);
        CHECK(c2.is_protected(1) && !c2.is_protected(0) && !c2.is_protected(2) && c2.order(0) == 1, "the most cells is the protected one");
        std::printf("ok order\n");
    }

    // ---- near groups alone: the frame overruns, none is dropped (consistency over coverage)
    {
        std::vector<gsc::GroupInfo> near;
        for (int g = 0; g < 6; ++g) near.push_back(gi(1.5 + 0.7 * g, 400.0 - 30 * g));
        const FrameOut n = run_frame(near, 10.0, -1.0);
        CHECK(n.published.size() == 6, "%zu of 6 near groups published", n.published.size());
        CHECK(n.ms > 10.0, "a 6-group near frame met a 10 ms deadline (%.1f ms): the test is not late", n.ms);
        std::printf("ok protected_overrun (%.1f ms against 10)\n", n.ms);
    }

    // ---- the next frames: the wave estimate admits only what fits; fewer groups are wasted on late cuts; aging rotates the far ones
    double w = a.next_wave;
    std::vector<int> streak(10, 0), worst(10, 0), runs(10, 0);
    std::vector<gsc::GroupInfo> cur = ten;
    for (int g = 0; g < 10; ++g) cur[g].age = a.dropped[g] ? 1 : 0;
    FrameOut z;
    for (int f = 0; f < 16; ++f) {             // 4 frames for the wave estimate to settle, then 12 counted
        z = run_frame(cur, 30.0, w);
        w = z.next_wave;
        for (int g = 0; g < 10; ++g) {
            cur[g].age = z.dropped[g] ? cur[g].age + 1 : 0;   // the chain: the frames in a row a group there was dropped
            if (f < 4) continue;
            streak[g] = z.dropped[g] ? streak[g] + 1 : 0;
            worst[g] = std::max(worst[g], streak[g]);
            runs[g] += z.dropped[g] ? 0 : 1;
        }
    }
    std::printf("after 16 frames: %.1f ms, %zu published, %d not admitted, %d cut late, wave %.1f ms; runs per group:", z.ms, z.published.size(),
                z.cut_admit, z.cut_late, w);
    for (int g = 0; g < 10; ++g) std::printf(" %d", runs[g]);
    std::printf("\n");
    CHECK(z.ms <= 30.0 + 8.0 + 12.0, "published at %.1f ms", z.ms);
    CHECK(z.cut_admit > 0, "the wave estimate admitted every group");
    CHECK(z.published.size() >= 3, "the learnt admission published %zu groups (a wave of 4 fits)", z.published.size());
    std::printf("ok admission\n");
    int starved = 0;
    for (int g = 0; g < 10; ++g) starved += runs[g] == 0 ? 1 : 0;
    CHECK(starved == 0, "%d far groups never ran in 12 busy frames", starved);
    // eight far groups, two slots a frame: each runs every fourth frame at best (3 drops in a row); one frame of slack
    for (int g = 0; g < 10; ++g) CHECK(worst[g] <= 4, "group %d (%.0f m) dropped %d frames in a row", g, ten[g].range_m, worst[g]);
    std::printf("ok aging\n");

    // ---- minimum one: a deadline already past still publishes the protected groups, whole, and nothing else
    const FrameOut c = run_frame(ten, 1e-6, -1.0);
    CHECK(c.published.size() == 2 && !c.dropped[1] && !c.dropped[5], "%zu published with a past deadline (the two near groups expected)",
          c.published.size());
    std::printf("ok minimum_one\n");

    // ---- off: every group, every stage, the group order
    {
        gsc::GroupCut off(aigp::dl::Deadline(), ten, 4, 5.0);
        CHECK(off.order(0) == 0 && off.order(1) == 1 && off.order(9) == 9, "the order moved with no deadline");
        CHECK(!off.out_of_frame(2) && !off.dropped(1) && off.n_cut_admit() == 0, "a group cut with no deadline");
    }
    const FrameOut d = run_frame(ten, 0.0, 5.0);
    CHECK(d.published.size() == 10 && d.cut_admit == 0 && d.cut_late == 0, "no deadline: %zu published", d.published.size());
    std::printf("ok off_every_group\n");

    // ---- frame_deadline.hpp: the budget cap, the reserve, the frame gaps
    {
        const auto t = clk::now();
        const aigp::dl::Deadline dl = aigp::dl::Deadline::after(t, 20.0);
        CHECK(std::abs(dl.cap_budget_ms(35.0, t) - 20.0) < 1e-6, "cap 35 by 20");
        CHECK(std::abs(dl.cap_budget_ms(10.0, t) - 10.0) < 1e-9, "a smaller budget stays");
        CHECK(std::abs(dl.cap_budget_ms(0.0, t) - 20.0) < 1e-6, "no budget: the deadline");
        CHECK(aigp::dl::Deadline().cap_budget_ms(35.0, t) == 35.0 && aigp::dl::Deadline().cap_budget_ms(0.0, t) == 0.0, "off leaves the budget");
        CHECK(aigp::dl::Deadline::after(t, -1).on == false && aigp::dl::Deadline::after(t, 0).on == false, "<= 0 is off");
        aigp::dl::Reserve r(4.0, 0.0, 15.0, 0.3, 0.5);
        for (int i = 0; i < 50; ++i) r.update(3.0);                  // cut frames overrunning by 3 ms: the reserve grows
        CHECK(r.ms() > 6.0 && r.ms() <= 15.0, "reserve %.2f after overruns", r.ms());
        for (int i = 0; i < 200; ++i) r.update(-5.0);                // ending early: it shrinks, never below 0
        CHECK(r.ms() >= 0.0 && r.ms() < 1.0, "reserve %.2f after early ends", r.ms());
        aigp::dl::StampGaps gp(1.0 / 30.0);
        double tt = 100.0;
        for (int i = 0; i < 10; ++i) gp.add(tt += 1.0 / 30.05);
        CHECK(gp.skipped() == 0, "a steady 30.05 Hz camera skipped %ld", gp.skipped());
        gp.add(tt += 3.0 / 30.05);                                   // two frames never seen
        CHECK(gp.skipped() == 2, "skipped %ld, 2 expected", gp.skipped());
        std::printf("ok common\n");
    }
    if (fails) std::printf("%d FAILED\n", fails);
    return fails ? 1 : 0;
}
