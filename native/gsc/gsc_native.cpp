// gsc_native.cpp -- _gsc_native: the GSC geometry core (native/gsc, gsc-port S2) for Python. CPU only (OpenCV calib3d + Eigen).
//
//   cam = _gsc_native.Camera(K1920 (3, 3), dist (5,))        .K (3, 3) at 640 x 360, .f, .grid_n (90, 160, 2), .set_grid_n(a)
//   pic = _gsc_native.Picture(cam, cells, seg)                cells: gsc_infer's dict (j, i, pgate, bar, pmem, xy, L, ctr), seg (90, 160)
//         .keep (kept cell indices), .groups (list of kept-index arrays), .prep_cpu_ns
//   rec = pic.solve_group(g, stack, T9, draws=None, seed=0, reps=1)
//         the group's stage-1 record fields (gsc_eval_e2c: n_cells, n_sub, edges, n_face, ray, cell_m, hyps, members, and for a stack
//         group hmembers, scores, v9t, v9b, n_seam_*, n_mem_net), plus 'trace' (every hypothesis, support, order, refine, the chosen
//         best / runner-up, the stack's other-cell sets and joint refines), 'counters' and 'cpu_ns' (thread CPU, min over reps).
//         draws = {'sub': (n,), 'picks': (k, 4), 'jsub': {'9t': (n,), '9b': (n,)}} injects Python's draws; None draws from the
//         module's own RNG seeded by `seed` (flight).
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cmath>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>

#include "gsc.hpp"
#include "cuda/gsc_cu.hpp"
#include "gsc_cuda.hpp"
#include "gsc_fastpath.hpp"
#include "cuda/gsc_fast.hpp"
#include "gsc_ev.hpp"
#include "gsc_chain.hpp"
#include "gsc_decide.hpp"
#include "gsc_options.hpp"

namespace py = pybind11;
using namespace gsc;

namespace {

using darr = py::array_t<double, py::array::c_style | py::array::forcecast>;
using iarr = py::array_t<int, py::array::c_style | py::array::forcecast>;

std::vector<double> dvec(const py::handle& h) {
    darr a = py::cast<darr>(h);
    return std::vector<double>(a.data(), a.data() + a.size());
}

std::vector<int> ivec(const py::handle& h) {
    iarr a = py::cast<iarr>(h);
    return std::vector<int>(a.data(), a.data() + a.size());
}

py::array_t<double> mat(const double* p, std::vector<py::ssize_t> shape) {
    py::array_t<double> a(shape);
    size_t n = 1;
    for (auto s : shape) n *= static_cast<size_t>(s);
    std::copy(p, p + n, a.mutable_data());
    return a;
}

py::list rows(const Mat3& R) {
    py::list o;
    for (int a = 0; a < 3; ++a) o.append(py::make_tuple(R(a, 0), R(a, 1), R(a, 2)));
    return o;
}

py::list rows6(const Mat6& H) {
    py::list o;
    for (int a = 0; a < 6; ++a) {
        py::list r;
        for (int b = 0; b < 6; ++b) r.append(H(a, b));
        o.append(r);
    }
    return o;
}

py::list vec3(const Vec3& v) {
    py::list o;
    for (int a = 0; a < 3; ++a) o.append(v[a]);
    return o;
}

py::object hyp_dict(const Hyp& h) {
    if (!h.ok) return py::none();
    py::dict d;
    d["R"] = rows(h.R);
    d["t"] = vec3(h.t);
    d["H"] = rows6(h.H);
    d["s2"] = h.s2;
    d["support"] = h.support;
    d["n_in"] = h.n_in;
    d["n_all"] = h.n_all;
    d["margin"] = h.margin;
    d["cost"] = h.cost;
    py::list alts;
    for (const auto& a : h.alts) {
        py::dict q;
        q["R"] = rows(a.R);
        q["t"] = vec3(a.t);
        q["support"] = a.support;
        q["cost"] = a.cost;
        alts.append(q);
    }
    d["alts"] = alts;
    d["n_hyp"] = h.n_hyp;
    d["from_seed"] = false;      // gsc_eval.ser: E2h seeding is not part of stage 1 here (S3)
    d["n_seeded"] = 0;
    if (h.joint) {
        d["joint_support"] = h.joint_support;
        d["joint_n"] = h.joint_n;
    }
    return std::move(d);
}

py::dict sol_dict(const RefineRec& r) {
    py::dict d;
    d["k"] = r.k;
    d["kept"] = r.kept;
    d["R"] = mat(Mat3(r.sol.R.transpose()).data(), {3, 3});   // Eigen is column-major: an evaluated R^T is R row-major
    d["t"] = mat(r.sol.t.data(), {3});
    d["cost"] = r.sol.cost;
    d["support"] = r.sol.support;
    d["n_in"] = r.sol.n_in;
    d["H"] = mat(Mat6(r.sol.H.transpose()).data(), {6, 6});
    d["iters"] = r.sol.iters;
    return d;
}

py::array_t<int> iarray(const std::vector<int>& v) {
    py::array_t<int> a(static_cast<py::ssize_t>(v.size()));
    std::copy(v.begin(), v.end(), a.mutable_data());
    return a;
}


// ------------------------------------------------------------------------------------------------ S3 (evidence) conversions
Mat3 mat3_of(const py::handle& h) {
    std::vector<double> v = dvec(h);
    if (v.size() != 9) throw std::invalid_argument("expected a 3 x 3 rotation");
    Mat3 R;
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) R(a, b) = v[3 * a + b];
    return R;
}

Vec3 vec3_of(const py::handle& h) {
    std::vector<double> v = dvec(h);
    if (v.size() != 3) throw std::invalid_argument("expected 3 values");
    return Vec3(v[0], v[1], v[2]);
}

py::array_t<double> mat3_arr(const Mat3& R) { return mat(Mat3(R.transpose()).data(), {3, 3}); }

py::dict counters_dict(const Counters& c) {
    py::dict d;
    d["resid"] = c.resid;
    d["ippe"] = c.ippe;
    d["refine"] = c.refine;
    d["lm_iter"] = c.lm_iter;
    d["lm_try"] = c.lm_try;
    return d;
}

py::dict alt_dict(const EvAlt& a) {
    py::dict d;
    d["src"] = a.src;
    d["R"] = rows(a.R);
    d["t"] = vec3(a.t);
    d["R_raw"] = mat3_arr(a.R_raw);
    d["t_raw"] = mat(a.t_raw.data(), {3});
    d["cost"] = a.cost;
    d["support"] = a.support;
    d["n_in"] = a.n_in;
    d["dcost"] = a.dcost;
    d["dc"] = a.dc;
    d["da"] = a.da;
    d["distinct"] = a.distinct;
    return d;
}

py::dict planar_dict(const PlanarOut& o) {
    py::dict d;
    d["n"] = o.n;
    if (o.has_ref) {
        py::dict r;
        r["cost"] = o.ref.cost;
        r["support"] = o.ref.support;
        r["n_in"] = o.ref.n_in;
        r["s2"] = o.ref_s2;
        r["moved"] = py::make_tuple(o.moved_dc, o.moved_da);
        r["c_frame"] = o.c_frame;
        r["R"] = rows(round_R(o.ref.R));
        r["t"] = vec3(round_t(o.ref.t));
        r["R_raw"] = mat3_arr(o.ref.R);
        r["t_raw"] = mat(o.ref.t.data(), {3});
        r["iters"] = o.ref.iters;
        d["ref"] = r;
        py::list al;
        for (const auto& a : o.alts) al.append(alt_dict(a));
        d["alts"] = al;
        if (o.has_seeded) {
            py::list sd;
            for (const auto& a : o.seeded) sd.append(alt_dict(a));
            d["seeded"] = sd;
        }
    }
    d["n_inl"] = o.n_inl;
    d["n_seeds"] = o.n_seeds;
    d["n_seed_refines"] = o.n_seed_refines;
    d["n_seed_linalg"] = o.n_seed_linalg;
    d["counters"] = counters_dict(o.cnt);
    d["ns_ref"] = o.ns_ref;
    d["ns_cframe"] = o.ns_cframe;
    d["ns_twin"] = o.ns_twin;
    d["ns_seed"] = o.ns_seed;
    return d;
}

py::list ring_list(const RingCount& r) {
    py::list l;
    l.append(r.n);
    l.append(r.n_bg);
    l.append(r.n_gate);
    return l;
}

py::dict ring3_dict(const RingCount* r) {
    py::dict d;
    d["0.0"] = ring_list(r[0]);
    d["0.1"] = ring_list(r[1]);
    d["0.2"] = ring_list(r[2]);
    return d;
}

py::dict print_dict(const PrintScore& o) {
    py::dict d;
    d["n_px"] = o.n_px;
    d["cover"] = o.cover;
    if (o.early) {
        d["score"] = o.score;
        d["margin"] = o.margin;
        d["open"] = py::list();
        d["contrast"] = o.contrast;
    } else {
        d["contrast"] = o.contrast;
        d["pred_print_share"] = o.pred_print_share;
        d["score0"] = o.score0;
        d["score"] = o.score;
        d["reg"] = py::make_tuple(o.reg[0], o.reg[1]);
        py::dict al;
        py::list op;
        for (const auto& kv : o.alts) {
            py::dict q;
            q["cover"] = kv.second.cover;
            q["score"] = kv.second.score;
            q["score_H_same"] = kv.second.score_H_same;
            q["reg"] = py::make_tuple(kv.second.reg[0], kv.second.reg[1]);
            al[py::str(kv.first)] = q;
            op.append(kv.first);
        }
        d["alts"] = al;
        d["open"] = op;
        d["margin"] = o.margin;
    }
    d["n_ok"] = o.n_ok;
    d["n_sel"] = o.n_sel;
    d["n_reg"] = o.n_reg;
    d["cpu_ns"] = o.cpu_ns;
    return d;
}

std::vector<Seed> seeds_of(const py::object& extra) {
    std::vector<Seed> v;
    if (extra.is_none()) return v;
    for (auto it : extra) {
        py::tuple tp = py::reinterpret_borrow<py::object>(it).cast<py::tuple>();
        Seed s;
        s.name = tp[0].cast<std::string>();
        s.R = mat3_of(tp[1]);
        if (tp.size() > 2 && !tp[2].is_none()) {
            s.has_t = true;
            s.t = vec3_of(tp[2]);
        }
        v.push_back(s);
    }
    return v;
}

using u8arr = py::array_t<uint8_t, py::array::c_style | py::array::forcecast>;

class PyPrintTemplate {
public:
    explicit PyPrintTemplate(const std::string& path) { T = load_print_template(path); }
    explicit PyPrintTemplate(const u8arr& m) {
        if (m.ndim() != 2) throw std::invalid_argument("PrintTemplate: a 2-D mask");
        T = print_template_from_mask(m.data(), static_cast<int>(m.shape(0)), static_cast<int>(m.shape(1)));
    }
    PrintTemplate T;
};

class PyPrintPicture {
public:
    explicit PyPrintPicture(const u8arr& a) {
        if (a.ndim() != 3 || a.shape(2) != 3) throw std::invalid_argument("PrintPicture: an H x W x 3 BGR uint8 picture");
        const int h = static_cast<int>(a.shape(0)), w = static_cast<int>(a.shape(1));
        const uint8_t* d = a.data();
        py::gil_scoped_release nogil;
        P = print_picture(d, h, w);
    }
    PrintPicture P;
};

class PyPicture {
public:
    PyPicture(std::shared_ptr<Camera> cam, const py::dict& cells, const py::handle& seg) : cam_(std::move(cam)) {
        std::vector<int> j = ivec(cells["j"]), i = ivec(cells["i"]), bar = ivec(cells["bar"]);
        std::vector<double> pg = dvec(cells["pgate"]), pm = dvec(cells["pmem"]), xy = dvec(cells["xy"]), L = dvec(cells["L"]),
                            ctr = dvec(cells["ctr"]);
        py::array_t<uint8_t, py::array::c_style | py::array::forcecast> sg = py::cast<py::array_t<uint8_t, py::array::c_style | py::array::forcecast>>(seg);
        if (sg.size() != GH * GW) throw std::invalid_argument("Picture: seg must be 90 x 160");
        const size_t n = j.size();
        if (i.size() != n || bar.size() != n || pg.size() != n || pm.size() != 3 * n || xy.size() != 2 * n || L.size() != 3 * n ||
            ctr.size() != 3 * n)
            throw std::invalid_argument("Picture: cell arrays of inconsistent length");
        CellsIn c;
        c.n = static_cast<int>(n);
        c.j = j.data(); c.i = i.data(); c.pgate = pg.data(); c.bar = bar.data(); c.pmem = pm.data(); c.xy = xy.data(); c.L = L.data();
        c.ctr = ctr.data(); c.seg = sg.data();
        py::gil_scoped_release nogil;
        pic_.reset(new Picture(*cam_, c));
    }

    py::array_t<int> keep() const { return iarray(pic_->keep()); }
    py::list groups() const {
        py::list o;
        for (const auto& g : pic_->groups()) o.append(iarray(g));
        return o;
    }
    long long prep_ns() const { return pic_->prep_cpu_ns(); }

    py::dict solve_group(int g, bool stack, const py::handle& T9h, const py::object& draws, uint64_t seed, int reps) const {
        std::vector<double> T9 = dvec(T9h);
        if (T9.size() != 3) throw std::invalid_argument("T9: 3 values");
        if (g < 0 || g >= static_cast<int>(pic_->groups().size())) throw std::out_of_range("group index");
        Draws dr;
        if (!draws.is_none() && draws.cast<py::dict>().contains("seeds")) {      // numpy's draws from the chain's seeds (flight)
            py::tuple sd = draws.cast<py::dict>()["seeds"].cast<py::tuple>();
            if (sd.size() != 3) throw std::invalid_argument("draws['seeds']: (e2c, joint 9t, joint 9b)");
            dr.seeded = true;
            dr.seed_e2c = sd[0].cast<uint64_t>();
            dr.seed_j9t = sd[1].cast<uint64_t>();
            dr.seed_j9b = sd[2].cast<uint64_t>();
        } else if (!draws.is_none()) {
            py::dict d = draws.cast<py::dict>();
            dr.have = true;
            dr.sub = ivec(d["sub"]);
            std::vector<int> pk = ivec(d["picks"]);
            if (pk.size() % 4) throw std::invalid_argument("draws['picks']: (k, 4)");
            for (size_t q = 0; q < pk.size(); q += 4) dr.picks.push_back({pk[q], pk[q + 1], pk[q + 2], pk[q + 3]});
            if (d.contains("jsub"))
                for (auto kv : d["jsub"].cast<py::dict>()) dr.jsub[kv.first.cast<std::string>()] = ivec(kv.second);
        }
        GroupOut o;
        {
            py::gil_scoped_release nogil;
            o = pic_->solve_group(g, stack, T9.data(), (dr.have || dr.seeded) ? &dr : nullptr, seed, reps);
        }
        py::dict r;
        if (!o.error.empty()) {
            r["error"] = o.error;
            r["group"] = g;
            return r;
        }
        r["group"] = o.group;
        r["kind"] = stack ? "stack" : "single";
        r["n_cells"] = o.n_cells;
        r["n_sub"] = o.n_sub;
        py::dict ed;
        for (const auto& kv : o.edges) ed[py::str(kv.first)] = kv.second;
        r["edges"] = ed;
        r["n_face"] = o.n_face;
        r["ray"] = py::make_tuple(o.ray[0], o.ray[1], o.ray[2]);
        if (o.has_cell_m) r["cell_m"] = o.cell_m;
        if (!stack) {
            py::dict hy;
            hy["0"] = hyp_dict(o.h0);
            r["hyps"] = hy;
            py::dict mm;
            mm[py::str("0")] = py::make_tuple(0.0, 0.0, 0.0);
            r["members"] = mm;
        } else {
            const double* t9 = o.T9;
            py::dict hm, h9t, h9b;
            h9t["1"] = py::make_tuple(0.0, 0.0, 0.0);
            h9t["2"] = py::make_tuple(-t9[0], -t9[1], -t9[2]);
            h9b["2"] = py::make_tuple(0.0, 0.0, 0.0);
            h9b["1"] = py::make_tuple(t9[0], t9[1], t9[2]);
            hm["9t"] = h9t;
            hm["9b"] = h9b;
            r["hmembers"] = hm;
            r["members"] = h9b;
            r["v9t"] = o.v9t;
            r["v9b"] = o.v9b;
            r["n_seam_bot"] = o.n_seam_bot;
            r["n_seam_top"] = o.n_seam_top;
            py::dict nm;
            for (const auto& kv : o.n_mem_net) nm[py::str(std::to_string(kv.first))] = kv.second;
            r["n_mem_net"] = nm;
            py::dict hy, sc;
            for (const char* H : {"9t", "9b"}) {
                auto it = o.hyps.find(H);
                hy[H] = it == o.hyps.end() ? py::none() : hyp_dict(it->second);
                auto is = o.scores.find(H);
                if (is != o.scores.end()) {
                    const StackScore& s = is->second;
                    py::dict q;
                    q["sup_own"] = s.sup_own;
                    q["sup_other"] = s.sup_other;
                    q["n_absent"] = s.n_absent;
                    q["n_pred"] = s.n_pred;
                    q["n_other_cells"] = s.n_other_cells;
                    q["n_other_raw"] = s.n_other_raw;
                    q["joint"] = s.joint;
                    q["score"] = s.score;
                    sc[H] = q;
                }
            }
            r["hyps"] = hy;
            r["scores"] = sc;
        }
        // trace
        const SolveOut& T = o.trace;
        py::dict tr;
        tr["sub"] = iarray(o.sub);
        tr["ok"] = T.ok;
        const py::ssize_t nh = static_cast<py::ssize_t>(T.Rs.size());
        py::array_t<double> Rs(std::vector<py::ssize_t>{nh, 3, 3}), ts(std::vector<py::ssize_t>{nh, 3});
        for (py::ssize_t h = 0; h < nh; ++h)
            for (int a = 0; a < 3; ++a) {
                for (int b = 0; b < 3; ++b) Rs.mutable_data()[9 * h + 3 * a + b] = T.Rs[h](a, b);
                ts.mutable_data()[3 * h + a] = T.ts[h][a];
            }
        tr["Rs"] = Rs;
        tr["ts"] = ts;
        tr["sup"] = mat(T.sup.data(), {static_cast<py::ssize_t>(T.sup.size())});
        tr["order"] = iarray(T.order);
        py::list rf;
        for (const auto& q : T.refines) rf.append(sol_dict(q));
        tr["refines"] = rf;
        tr["sols"] = iarray(T.sols);
        tr["ibest"] = T.ibest;
        tr["irunner"] = T.irunner;
        tr["s2"] = T.s2;
        tr["margin"] = T.margin;
        py::list ocs;
        for (const auto& q : o.ocs) {
            py::dict d;
            d["H"] = q.H;
            d["rnd"] = q.rnd;
            d["n_raw"] = q.n_raw;
            d["oc"] = iarray(q.oc);
            d["sup_o"] = q.sup_o;
            ocs.append(d);
        }
        tr["ocs"] = ocs;
        py::dict js, jo;
        for (const auto& kv : o.jsubs) js[py::str(kv.first)] = iarray(kv.second);
        for (const auto& kv : o.joints) jo[py::str(kv.first)] = sol_dict(kv.second);
        tr["jsub"] = js;
        tr["joint"] = jo;
        r["trace"] = tr;
        py::dict c;
        c["resid"] = o.cnt.resid;
        c["ippe"] = o.cnt.ippe;
        c["refine"] = o.cnt.refine;
        c["lm_iter"] = o.cnt.lm_iter;
        c["lm_try"] = o.cnt.lm_try;
        c["ns_hyp"] = o.cnt.ns_hyp;
        c["ns_sup"] = o.cnt.ns_sup;
        c["ns_refine"] = o.cnt.ns_refine;
        r["counters"] = c;
        r["cpu_ns"] = o.cpu_ns;
        return r;
    }


    // ---------------------------------------------------------------------------------------- S3 evidence
    py::dict e2g(int g, const py::list& hyps, const py::handle& sub, int reps) const {
        std::vector<HypIn> hv;
        for (auto it : hyps) {
            py::tuple tp = py::reinterpret_borrow<py::object>(it).cast<py::tuple>();
            hv.push_back({tp[0].cast<std::string>(), mat3_of(tp[1]), vec3_of(tp[2])});
        }
        const std::vector<int> sb = ivec(sub);
        E2gGroup o;
        std::string err;
        {
            py::gil_scoped_release nogil;
            long long best = -1;
            for (int r = 0; r < std::max(1, reps); ++r) {
                try {
                    E2gGroup q = e2g_group(*pic_, g, hv, sb);
                    const long long c = q.cpu_ns;
                    if (best < 0 || c < best) best = c;
                    o = std::move(q);
                } catch (const std::exception& e) {
                    err = e.what();
                    break;
                }
            }
            o.cpu_ns = best;
            if (err.empty()) {
                std::lock_guard<std::mutex> lk(mu_);
                for (size_t q = 0; q < o.hyps.size() && q < hv.size(); ++q)
                    if (o.hyps[q].same_as.empty()) planar_[pkey(g, hv[q].R, hv[q].t, sb)] = std::make_shared<const PlanarOut>(o.hyps[q].amb);
            }
        }
        py::dict d;
        if (!err.empty()) {
            d["error"] = err;
            return d;
        }
        d["n_face"] = o.n_face;
        d["n_open"] = o.n_open;
        py::dict hy;
        for (const auto& e : o.hyps) {
            py::dict q;
            if (!e.same_as.empty()) {
                q["same_as"] = e.same_as;
            } else {
                q["ring"] = ring3_dict(e.ring);
                py::dict amb = planar_dict(e.amb);
                if (e.amb.has_ref) {
                    py::list al = amb["alts"];
                    for (size_t k = 0; k < e.alt_ring.size(); ++k) al[k]["ring"] = ring3_dict(e.alt_ring[k].data());
                }
                q["amb"] = amb;
            }
            hy[py::str(e.H)] = q;
        }
        d["hyps"] = hy;
        d["cpu_ns"] = o.cpu_ns;
        return d;
    }

    py::dict e2h(int g, const py::handle& R, const py::handle& t, const py::handle& sub, const py::object& up_cam, const py::object& extra,
                 int reps) const {
        const Mat3 Rm = mat3_of(R);
        const Vec3 tv = vec3_of(t);
        const std::vector<int> sb = ivec(sub);
        SeedCfg cfg;
        if (!up_cam.is_none()) {
            cfg.has_up = true;
            cfg.up_cam = vec3_of(up_cam);
        }
        cfg.extra = seeds_of(extra);
        const std::vector<int>& idx = pic_->groups().at(g);
        std::vector<int> gidx;
        for (int q : sb) gidx.push_back(idx.at(q));
        PlanarOut o;
        std::string err;
        long long best = -1;
        {
            py::gil_scoped_release nogil;
            for (int r = 0; r < std::max(1, reps); ++r) {
                try {
                    const long long t0 = thread_cpu_ns();
                    std::shared_ptr<const PlanarOut> pc;
                    {
                        std::lock_guard<std::mutex> lk(mu_);
                        auto it = planar_.find(pkey(g, Rm, tv, sb));
                        if (it != planar_.end()) pc = it->second;
                    }
                    PlanarOut q;
                    if (pc) {
                        q = *pc;
                        q.cntp = std::make_shared<Counters>(*pc->cntp);
                        seeded_alternatives(q, cfg);
                    } else {
                        q = planar_alternatives(pic_->net(), gidx, Rm, tv, &cfg);
                    }
                    const long long c = thread_cpu_ns() - t0;
                    if (best < 0 || c < best) {
                        best = c;
                        o = std::move(q);
                    }
                } catch (const std::exception& e) {
                    err = e.what();
                    break;
                }
            }
        }
        if (!err.empty()) {
            py::dict d;
            d["error"] = err;
            return d;
        }
        py::dict d = planar_dict(o);
        d["cpu_ns"] = best;
        return d;
    }

    py::dict nn0(const py::handle& R9t, const py::handle& t9t, const py::handle& R9b, const py::handle& t9b, const py::handle& a_map, int reps) const {
        const Mat3 Rt = mat3_of(R9t), Rb = mat3_of(R9b);
        const Vec3 tt = vec3_of(t9t), tb = vec3_of(t9b), a = vec3_of(a_map);
        RingCount r9t, r9b;
        long long best = -1;
        {
            py::gil_scoped_release nogil;
            for (int r = 0; r < std::max(1, reps); ++r) {
                const long long t0 = thread_cpu_ns();
                r9t = nn_ring0(pic_->cam(), pic_->seg().data(), Rt, tt, false, a);
                r9b = nn_ring0(pic_->cam(), pic_->seg().data(), Rb, tb, true, a);
                const long long c = thread_cpu_ns() - t0;
                if (best < 0 || c < best) best = c;
            }
        }
        py::dict d;
        d["9t"] = ring_list(r9t);
        d["9b"] = ring_list(r9b);
        d["cpu_ns"] = best;
        return d;
    }

    py::dict r0p_(const py::list& poses, int reps) const {
        std::vector<R0pGroup> h;
        for (auto it : poses) {
            R0pGroup q;
            if (!it.is_none()) {
                py::tuple tp = py::reinterpret_borrow<py::object>(it).cast<py::tuple>();
                q.solved = true;
                q.R = mat3_of(tp[0]);
                q.t = vec3_of(tp[1]);
            }
            h.push_back(q);
        }
        R0pOut o;
        long long best = -1;
        std::string err;
        {
            py::gil_scoped_release nogil;
            for (int r = 0; r < std::max(1, reps); ++r) {
                try {
                    R0pOut q = r0p(*pic_, h);
                    if (best < 0 || q.cpu_ns < best) best = q.cpu_ns;
                    o = std::move(q);
                } catch (const std::exception& e) {
                    err = e.what();
                    break;
                }
            }
        }
        py::dict d;
        if (!err.empty()) {
            d["error"] = err;
            return d;
        }
        d["absorbed_by"] = iarray(o.absorbed_by);
        d["cpu_ns"] = best;
        return d;
    }

    // diagnostics: the least-squares translation and one refine on the group's subsampled problem (parity_s3.py diag)
    py::tuple t_for_R_(int g, const py::handle& sub, const py::handle& R) const {
        const std::vector<int>& idx = pic_->groups().at(g);
        std::vector<int> gidx;
        for (int q : ivec(sub)) gidx.push_back(idx.at(q));
        Problem pb(pic_->net(), gidx, std::vector<std::array<double, 3>>(gidx.size(), {0.0, 0.0, 0.0}));
        const Vec3 t = t_for_R(pb, mat3_of(R));
        return py::make_tuple(t[0], t[1], t[2]);
    }

    py::dict refine_on(int g, const py::handle& sub, const py::handle& R, const py::handle& t) const {
        const std::vector<int>& idx = pic_->groups().at(g);
        std::vector<int> gidx;
        for (int q : ivec(sub)) gidx.push_back(idx.at(q));
        Problem pb(pic_->net(), gidx, std::vector<std::array<double, 3>>(gidx.size(), {0.0, 0.0, 0.0}));
        const Sol s = refine(pb, mat3_of(R), vec3_of(t));
        py::dict d;
        d["R"] = mat3_arr(s.R);
        d["t"] = mat(s.t.data(), {3});
        d["cost"] = s.cost;
        d["support"] = s.support;
        d["n_in"] = s.n_in;
        d["iters"] = s.iters;
        return d;
    }

    // diagnostics of the CUDA path: GPU refines / supports from given poses on the group's subsampled problem (no certification applied)
    py::list refine_on_cuda(int g, const py::handle& sub, const py::handle& Rs, const py::handle& ts) const {
        const std::vector<int>& idx = pic_->groups().at(g);
        std::vector<int> gidx;
        for (int q : ivec(sub)) gidx.push_back(idx.at(q));
        Problem pb(pic_->net(), gidx, std::vector<std::array<double, 3>>(gidx.size(), {0.0, 0.0, 0.0}));
        const std::vector<double> R = dvec(Rs), t = dvec(ts);
        std::vector<Mat3> R0;
        std::vector<Vec3> t0;
        for (size_t k = 0; 9 * k < R.size(); ++k) {
            Mat3 M;
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) M(a, b) = R[9 * k + 3 * a + b];
            R0.push_back(M);
            t0.emplace_back(t[3 * k], t[3 * k + 1], t[3 * k + 2]);
        }
        std::vector<GRef> gr;
        {
            py::gil_scoped_release nogil;
            gr = cuda_refines(pb, R0, t0);
        }
        py::list o;
        for (const GRef& x : gr) {
            py::dict d;
            d["R"] = mat3_arr(x.R);
            d["t"] = mat(x.t.data(), {3});
            d["iters"] = x.iters;
            d["polish"] = x.polish;
            d["stop"] = x.stop;
            d["flags"] = x.flags;
            d["cert"] = x.cert;
            d["last_step"] = x.last_step;
            d["last_acc"] = x.last_acc;
            o.append(d);
        }
        return o;
    }

    py::dict supports_on_cuda(int g, const py::handle& sub, const py::handle& Rs, const py::handle& ts) const {
        const std::vector<int>& idx = pic_->groups().at(g);
        std::vector<int> gidx;
        for (int q : ivec(sub)) gidx.push_back(idx.at(q));
        Problem pb(pic_->net(), gidx, std::vector<std::array<double, 3>>(gidx.size(), {0.0, 0.0, 0.0}));
        const std::vector<double> R = dvec(Rs), t = dvec(ts);
        const int nh = static_cast<int>(R.size() / 9);
        std::vector<double> sup, err, ex(nh);
        std::vector<uint8_t> fl;
        {
            py::gil_scoped_release nogil;
            cuda_supports_raw(pb, nh, R.data(), t.data(), sup, err, fl);
            for (int h = 0; h < nh; ++h) {
                Mat3 M;
                for (int a = 0; a < 3; ++a)
                    for (int b = 0; b < 3; ++b) M(a, b) = R[9 * h + 3 * a + b];
                ex[h] = pb.support_of(M, Vec3(t[3 * h], t[3 * h + 1], t[3 * h + 2]));
            }
        }
        py::dict d;
        d["sup"] = mat(sup.data(), {nh});
        d["err"] = mat(err.data(), {nh});
        d["exact"] = mat(ex.data(), {nh});
        std::vector<double> f(fl.begin(), fl.end());
        d["flag"] = mat(f.data(), {nh});
        return d;
    }

    py::tuple print_cells(int g) const {           // e2f_print.py: the group's cells whose seg argmax is face (1)
        const Net& N = pic_->net();
        std::vector<int> js, is;
        for (int q : pic_->groups().at(g))
            if (pic_->seg()[N.js[q] * GW + N.is[q]] == 1) {
                js.push_back(N.js[q]);
                is.push_back(N.is[q]);
            }
        return py::make_tuple(iarray(js), iarray(is));
    }

    py::dict print_score_(const PyPrintTemplate& T, const PyPrintPicture& P, int g, const py::handle& R, const py::handle& t,
                          const py::object& sel_pos, uint64_t seed, int reps) const {
        const Mat3 Rm = mat3_of(R);
        const Vec3 tv = vec3_of(t);
        const Net& N = pic_->net();
        std::vector<int> js, is;
        for (int q : pic_->groups().at(g))
            if (pic_->seg()[N.js[q] * GW + N.is[q]] == 1) {
                js.push_back(N.js[q]);
                is.push_back(N.is[q]);
            }
        std::vector<int> sp;
        const bool have = !sel_pos.is_none();
        if (have) sp = ivec(sel_pos);
        PrintScore o;
        long long best = -1;
        {
            py::gil_scoped_release nogil;
            pixel_rays(*cam_);
            for (int r = 0; r < std::max(1, reps); ++r) {
                Rng rng(seed);
                PrintScore q = print_score(T.T, *cam_, P.P, js, is, Rm, tv, have ? &sp : nullptr, &rng);
                if (best < 0 || q.cpu_ns < best) best = q.cpu_ns;
                o = std::move(q);
            }
            o.cpu_ns = best;
        }
        return print_dict(o);
    }

private:
    // E2g's planar_alternatives of (group, pose, subsample), kept for E2h: e2h_amb*.py calls planar_alternatives again on the same
    // inputs before its seeds, so E2h reuses the identical result and runs only seeded_alternatives
    static std::string pkey(int g, const Mat3& R, const Vec3& t, const std::vector<int>& sub) {
        std::string k(reinterpret_cast<const char*>(&g), sizeof g);
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) { const double v = R(a, b); k.append(reinterpret_cast<const char*>(&v), sizeof v); }
        for (int a = 0; a < 3; ++a) { const double v = t[a]; k.append(reinterpret_cast<const char*>(&v), sizeof v); }
        k.append(reinterpret_cast<const char*>(sub.data()), sub.size() * sizeof(int));
        return k;
    }
    std::shared_ptr<Camera> cam_;
    std::unique_ptr<Picture> pic_;
    mutable std::mutex mu_;
    mutable std::map<std::string, std::shared_ptr<const PlanarOut>> planar_;
};

}  // namespace

// ------------------------------------------------------------------------------------------------ gsc_chain.hpp: the whole chain in C++
namespace {

Att att_of(const py::object& o) {
    Att a;
    if (o.is_none()) return a;
    py::dict d = o.cast<py::dict>();
    if (!d.contains("ok") || !py::bool_(d["ok"])) return a;
    a.ok = true;
    a.R_cn = mat3_of(d["R_cn"]);
    a.p_cam = vec3_of(d["p_cam"]);
    a.up_cam = vec3_of(d["up_cam"]);
    if (d.contains("stack_cam") && !d["stack_cam"].is_none()) {
        a.has_stack = true;
        a.stack_cam = vec3_of(d["stack_cam"]);
    }
    if (d.contains("map"))
        for (auto it : d["map"]) {
            py::sequence g = py::reinterpret_borrow<py::sequence>(it);
            a.map.emplace_back(py::str(g[0]).cast<std::string>(), vec3_of(g[1]));
        }
    if (d.contains("tilt_deg") && !d["tilt_deg"].is_none()) a.tilt_deg = d["tilt_deg"].cast<double>();
    if (d.contains("lever") && !d["lever"].is_none()) a.lever = vec3_of(d["lever"]);
    return a;
}

py::list rowlist(const Mat3& R) {
    py::list o;
    for (int a = 0; a < 3; ++a) o.append(vec3(R.row(a).transpose()));
    return o;
}

py::dict att_dict(const Att& a) {           // gsc_frame.att_record's dict
    py::dict d;
    d["ok"] = a.ok;
    d["R_cn"] = rowlist(a.R_cn);
    d["p_cam"] = vec3(a.p_cam);
    d["up_cam"] = vec3(a.up_cam);
    py::list mp;
    for (const auto& g : a.map) mp.append(py::make_tuple(g.first, vec3(g.second)));
    d["map"] = mp;
    d["tilt_deg"] = a.tilt_deg;
    d["lever"] = vec3(a.lever);
    if (a.has_stack) d["stack_cam"] = vec3(a.stack_cam);
    return d;
}

py::dict inst_dict(const Inst& g) {         // gsc_frame.publish_a3's dict (no 'board')
    py::dict d;
    d["how"] = g.how;
    d["kind"] = g.kind;
    d["member"] = g.member;
    d["k"] = g.k;
    d["full"] = g.full;
    d["alias"] = g.alias;
    d["c_cam"] = vec3(g.c_cam);
    py::list U;
    for (const Vec3& u : g.U_cam) U.append(vec3(u));
    d["U_cam"] = U;
    d["lam"] = g.lam;
    d["Sc"] = rowlist(g.Sc);
    d["n_in"] = g.n_in;
    d["range"] = g.range;
    d["group"] = g.group;
    return d;
}

Inst inst_of(const py::handle& h) {
    py::dict d = py::reinterpret_borrow<py::dict>(h);
    Inst g;
    g.how = d.contains("how") ? py::str(d["how"]).cast<std::string>() : "";
    g.kind = d.contains("kind") ? py::str(d["kind"]).cast<std::string>() : "single";
    g.member = d.contains("member") ? py::str(d["member"]).cast<std::string>() : "single";
    g.k = d["k"].cast<int>();
    g.full = g.k == 3;
    g.alias = d.contains("alias") && py::bool_(d["alias"]);
    g.c_cam = vec3_of(d["c_cam"]);
    if (d.contains("U_cam"))
        for (auto u : d["U_cam"]) g.U_cam.push_back(vec3_of(u));
    if (d.contains("lam")) g.lam = dvec(d["lam"]);
    g.Sc = mat3_of(d["Sc"]);
    g.n_in = d.contains("n_in") && !d["n_in"].is_none() ? d["n_in"].cast<int>() : 0;
    g.range = d.contains("range") && !d["range"].is_none() ? d["range"].cast<double>() : 0.0;
    g.group = d.contains("group") ? d["group"].cast<int>() : -1;
    return g;
}

std::vector<Vec3> vec3s_of(const py::handle& h) {
    std::vector<double> v = dvec(h);
    if (v.size() % 3) throw std::invalid_argument("expected (n, 3)");
    std::vector<Vec3> o;
    for (size_t q = 0; q < v.size(); q += 3) o.emplace_back(v[q], v[q + 1], v[q + 2]);
    return o;
}

class PyChain {
public:
    PyChain(const std::string& calib, const std::string& png, int threads, int inner, bool numpy_draws, bool real, const std::string& set_name) {
        ChainConfig c;
        c.calib_json = calib;
        c.print_png = png;
        c.threads = threads;
        c.inner = inner;
        c.numpy_draws = numpy_draws;
        c.real = real;
        c.set_name = set_name;
        ch_.reset(new Chain(c));
    }
    // (instances, rows or None, timing): cells / seg as Picture takes them, img the 640 x 360 BGR uint8 picture, att the att_est record
    py::tuple publish(std::shared_ptr<Camera> cam, const py::dict& cells, const py::handle& seg, const py::handle& img, const py::object& att,
                      long long key, bool rows, const py::object& meta) {
        std::vector<int> j = ivec(cells["j"]), i = ivec(cells["i"]), bar = ivec(cells["bar"]);
        std::vector<double> pg = dvec(cells["pgate"]), pm = dvec(cells["pmem"]), xy = dvec(cells["xy"]), L = dvec(cells["L"]),
                            ctr = dvec(cells["ctr"]);
        u8arr sg = py::cast<u8arr>(seg);
        if (sg.size() != GH * GW) throw std::invalid_argument("Chain.publish: seg must be 90 x 160");
        u8arr im = py::cast<u8arr>(img);
        if (im.ndim() != 3 || im.shape(0) != H || im.shape(1) != W || im.shape(2) != 3)
            throw std::invalid_argument("Chain.publish: img must be the 360 x 640 x 3 BGR picture");
        const size_t n = j.size();
        if (i.size() != n || bar.size() != n || pg.size() != n || pm.size() != 3 * n || xy.size() != 2 * n || L.size() != 3 * n ||
            ctr.size() != 3 * n)
            throw std::invalid_argument("Chain.publish: cell arrays of inconsistent length");
        CellsIn c;
        c.n = static_cast<int>(n);
        c.j = j.data(); c.i = i.data(); c.pgate = pg.data(); c.bar = bar.data(); c.pmem = pm.data(); c.xy = xy.data(); c.L = L.data();
        c.ctr = ctr.data(); c.seg = sg.data();
        const Att a = att_of(att);
        if (!meta.is_none()) {
            py::object dumps = py::module_::import("json").attr("dumps");
            std::vector<std::pair<std::string, std::string>> kv;
            for (auto it : meta.cast<py::dict>()) kv.emplace_back(py::str(it.first).cast<std::string>(), dumps(it.second).cast<std::string>());
            ch_->set_row_meta(kv);
        }
        std::vector<Inst> out;
        std::vector<std::string> rj;
        ChainTiming tm;
        {
            py::gil_scoped_release nogil;
            out = ch_->publish(*cam, c, im.data(), &a, key, &tm, rows ? &rj : nullptr);
        }
        py::list ol;
        for (const Inst& g : out) ol.append(inst_dict(g));
        py::dict td;
        td["prep"] = tm.prep; td["s1"] = tm.s1; td["e2f_e2g"] = tm.e2f_e2g; td["r0p"] = tm.r0p; td["e2h"] = tm.e2h; td["decide"] = tm.decide;
        td["total"] = tm.total; td["n_groups"] = tm.n_groups; td["n_e2h"] = tm.n_e2h;
        return py::make_tuple(ol, rows ? py::object(py::cast(rj)) : py::object(py::none()), td);
    }

private:
    std::unique_ptr<Chain> ch_;
};

void bind_chain(py::module_& m) {
    py::class_<PyChain>(m, "Chain")
        .def(py::init<const std::string&, const std::string&, int, int, bool, bool, const std::string&>(), py::arg("calib_json"),
             py::arg("print_png"), py::arg("threads") = 4, py::arg("inner") = 1, py::arg("numpy_draws") = true, py::arg("real") = true,
             py::arg("set_name") = "gsc",
             "gsc_chain.hpp Chain: the A3 flight-form chain of one picture in C++ (gsc_native_chain.NativeChain's rows / publish)")
        .def("publish", &PyChain::publish, py::arg("cam"), py::arg("cells"), py::arg("seg"), py::arg("img"), py::arg("att"), py::arg("key"),
             py::arg("rows") = true, py::arg("meta") = py::none(),
             "(instances (bd_pub A3 dicts + group), bd_inst rows as JSON lines or None, timing ms)");
    m.def("att_record", [](const py::handle& R_nb, const py::handle& p_nb, double tilt, const py::handle& lever, const py::object& gates) {
        std::vector<std::pair<std::string, Vec3>> gs;
        for (auto it : gates) {
            py::sequence g = py::reinterpret_borrow<py::sequence>(it);
            gs.emplace_back(py::str(g[0]).cast<std::string>(), vec3_of(g[1]));
        }
        return att_dict(att_record(mat3_of(R_nb), vec3_of(p_nb), tilt, vec3_of(lever), gs));
    }, py::arg("R_nb"), py::arg("p_nb"), py::arg("tilt_deg"), py::arg("lever"), py::arg("gates"), "gsc_frame.att_record");
    m.def("R_cam_from_body", [](double t) { return mat3_arr(R_cam_from_body(t)); }, py::arg("tilt_deg"));
    m.def("cv_to_body", [](double t) { return mat3_arr(cv_to_body(t)); }, py::arg("tilt_deg"), "bd_arms.cv_to_body's rotation");
    m.def("R_nb_from_rpy", [](double r, double p, double y) { return mat3_arr(R_nb_from_rpy(r, p, y)); }, py::arg("roll"), py::arg("pitch"),
          py::arg("yaw"));
    m.def("load_camera", [](const std::string& p) { return std::make_shared<Camera>(load_camera(p)); }, py::arg("calib_json"));
    m.def("owned", [](const py::list& insts, const py::handle& B, const py::handle& lever, const py::handle& ranged) {
        std::vector<Inst> v;
        for (auto it : insts) v.push_back(inst_of(it));
        py::list o;
        for (const Inst& g : owned(v, mat3_of(B), vec3_of(lever), vec3s_of(ranged))) o.append(inst_dict(g));
        return o;
    }, py::arg("insts"), py::arg("B"), py::arg("lever"), py::arg("ranged_pos"), "gsc_frame.owned (bd_arms --near-owner)");
    m.def("sighting_fields", [](const py::handle& g, const py::handle& B, const py::handle& lever) {
        const Inst in = inst_of(g);
        const SightingFields f = sighting_fields(in, mat3_of(B), vec3_of(lever));
        py::dict d;
        d["pos_body"] = mat(f.pos_body.data(), {3});
        d["range_m"] = f.range_m;
        d["method"] = f.method;
        d["range_sigma_m"] = f.range_sigma_m;
        d["area_px"] = f.area_px;
        d["part_k"] = f.part_k;
        d["part_alias"] = f.part_alias;
        d["part_u"] = mat(f.part_u.data(), {9});
        d["part_r"] = mat(f.part_r.data(), {9});
        d["part_member"] = f.part_member;
        d["how"] = in.how;
        d["n_in"] = in.n_in;
        return d;
    }, py::arg("inst"), py::arg("B"), py::arg("lever"), "gsc_frame.sighting_fields");
    m.def("md5_seed", [](const std::vector<std::string>& parts) { return dec::md5_seed(parts); }, py::arg("parts"),
          "gsc_eval.seed(*parts) with every part already str()");
}

}  // namespace

PYBIND11_MODULE(_gsc_native, m) {
    m.doc() = "GSC fallback geometry core (gsc-port S2): camera grid, keep + group, subsample, IPPE RANSAC, Cauchy LM, solve, stack evidence";
    py::class_<Camera, std::shared_ptr<Camera>>(m, "Camera")
        .def(py::init([](const py::handle& K, const py::handle& d) {
                 std::vector<double> k = dvec(K), dd = dvec(d);
                 if (k.size() != 9) throw std::invalid_argument("Camera: K1920 must be 3 x 3");
                 if (dd.size() < 5) throw std::invalid_argument("Camera: 5 distortion coefficients");
                 return std::make_shared<Camera>(k.data(), dd.data());
             }),
             py::arg("K1920"), py::arg("dist"))
        .def_property_readonly("K", [](const Camera& c) { return mat(c.K, {3, 3}); })
        .def_property_readonly("f", [](const Camera& c) { return c.f; })
        .def_property_readonly("grid_n", [](const Camera& c) { return mat(c.grid_n.data(), {GH, GW, 2}); })
        .def("set_grid_n", [](Camera& c, const py::handle& a) {
            std::vector<double> v = dvec(a);
            if (v.size() != c.grid_n.size()) throw std::invalid_argument("set_grid_n: (90, 160, 2)");
            c.grid_n = v;
        })
        .def("pixel_rays", [](const Camera& c) { return mat(pixel_rays(c).data(), {H, W, 2}); })
        .def("project", [](const Camera& c, const py::handle& X) {
            std::vector<double> x = dvec(X);
            double uv[2];
            c.project(x.data(), uv);
            return py::make_tuple(uv[0], uv[1]);
        });
    py::class_<PyPicture>(m, "Picture")
        .def(py::init<std::shared_ptr<Camera>, const py::dict&, const py::handle&>(), py::arg("cam"), py::arg("cells"), py::arg("seg"))
        .def_property_readonly("keep", &PyPicture::keep)
        .def_property_readonly("groups", &PyPicture::groups)
        .def_property_readonly("prep_cpu_ns", &PyPicture::prep_ns)
        .def("solve_group", &PyPicture::solve_group, py::arg("g"), py::arg("stack"), py::arg("T9"), py::arg("draws") = py::none(),
             py::arg("seed") = 0, py::arg("reps") = 1)
        .def("e2g", &PyPicture::e2g, py::arg("g"), py::arg("hyps"), py::arg("sub"), py::arg("reps") = 1,
             "chain e2g_amb.py for group g: hyps = [(H, R, t), ...] (stage-1 rounded poses), sub = the 'e2g' subsample positions")
        .def("e2h", &PyPicture::e2h, py::arg("g"), py::arg("R"), py::arg("t"), py::arg("sub"), py::arg("up_cam") = py::none(),
             py::arg("extra") = py::none(), py::arg("reps") = 1,
             "gsc_ambig.planar_alternatives(seed_cfg=dict(up_cam, extra)): the E2g reference + twins and the E2h seeded basins")
        .def("nn0", &PyPicture::nn0, py::arg("R9t"), py::arg("t9t"), py::arg("R9b"), py::arg("t9b"), py::arg("a_map"), py::arg("reps") = 1,
             "e2h_nn.py at psi = 0: the other member's ring [n, n_bg, n_gate] for H = 9t and 9b")
        .def("r0p", &PyPicture::r0p_, py::arg("poses"), py::arg("reps") = 1, "R0' absorbed_by (host group or -1) from every group's h0 (R, t) or None")
        .def("print_cells", &PyPicture::print_cells, py::arg("g"))
        .def("t_for_R", &PyPicture::t_for_R_, py::arg("g"), py::arg("sub"), py::arg("R"))
        .def("refine_on", &PyPicture::refine_on, py::arg("g"), py::arg("sub"), py::arg("R"), py::arg("t"))
        .def("refine_on_cuda", &PyPicture::refine_on_cuda, py::arg("g"), py::arg("sub"), py::arg("Rs"), py::arg("ts"))
        .def("supports_on_cuda", &PyPicture::supports_on_cuda, py::arg("g"), py::arg("sub"), py::arg("Rs"), py::arg("ts"))
        .def("print_score", &PyPicture::print_score_, py::arg("tpl"), py::arg("pic"), py::arg("g"), py::arg("R"), py::arg("t"),
             py::arg("sel_pos") = py::none(), py::arg("seed") = 0, py::arg("reps") = 1, "gsc_print.score on the group's seg-face cells");
    py::class_<PyPrintTemplate>(m, "PrintTemplate")
        .def(py::init<const std::string&>(), py::arg("png_path"))
        .def(py::init<const u8arr&>(), py::arg("mask"))
        .def_property_readonly("tex", [](const PyPrintTemplate& t) {
            py::array_t<float> a(std::vector<py::ssize_t>{t.T.h, t.T.w});
            std::copy(t.T.tex.begin(), t.T.tex.end(), a.mutable_data());
            return a;
        })
        .def_property_readonly("mpp", [](const PyPrintTemplate& t) { return t.T.mpp; });
    py::class_<PyPrintPicture>(m, "PrintPicture")
        .def(py::init<const u8arr&>(), py::arg("img"))
        .def_property_readonly("cpu_ns", [](const PyPrintPicture& p) { return p.P.cpu_ns; })
        .def("channel", [](const PyPrintPicture& p) {
            py::array_t<float> a(std::vector<py::ssize_t>{H, W});
            for (int v = 0; v < H; ++v)
                for (int u = 0; u < W; ++u) a.mutable_data()[v * W + u] = p.P.channel(u, v);
            return a;
        });
    m.def("np_subsample", [](const py::handle& bars, uint64_t seed, int nmax) {
        const std::vector<int> b = ivec(bars);
        Rng rng(seed);
        return iarray(subsample(b, rng, nmax));
    }, py::arg("bars"), py::arg("seed"), py::arg("nmax") = 1500,
       "gsc_solver.subsample(dict(bars=bars), np.random.default_rng(seed), nmax), draw for draw");
    m.def("np_rng_ops", [](uint64_t seed, const std::vector<std::vector<int64_t>>& ops) {
        // test hook: [0, n] choice(n-array) / [1, n, k] choice(n, k, replace=False) / [2, n] permutation(arange(n)) / [3, k] k raw 64-bit
        npr::Generator g(seed);
        std::vector<std::vector<int64_t>> out;
        for (const auto& op : ops) {
            if (op.at(0) == 0) {
                out.push_back({g.below(op.at(1))});
            } else if (op[0] == 1) {
                out.push_back(g.choice_idx(op.at(1), op.at(2)));
            } else if (op[0] == 2) {
                std::vector<int64_t> a(static_cast<size_t>(op.at(1)));
                for (int64_t q = 0; q < op[1]; ++q) a[static_cast<size_t>(q)] = q;
                out.push_back(g.permutation(a));
            } else {
                std::vector<int64_t> r;
                for (int64_t q = 0; q < op.at(1); ++q) r.push_back(static_cast<int64_t>(g.next64()));
                out.push_back(r);
            }
        }
        return out;
    }, py::arg("seed"), py::arg("ops"), "numpy default_rng(seed) draws, for the tests");
    // the CUDA path (gsc_cuda.hpp): same outputs as the CPU path, the MSAC supports, speculative refines and print registrations on the GPU
    m.def("cuda_compiled", &cuda_compiled, "built with nvcc (native/build.sh gsc found one)");
    m.def("cuda_available", []() {
        std::string why;
        const bool ok = cuda_device_ok(&why);
        return py::make_tuple(ok, why);
    }, "(ok, device or reason)");
    m.def("fast_compiled", &fast_compiled, "built with the real-time GPU kernels (native/gsc/cuda/gsc_fast.cu)");
    m.def("set_fast", &set_fast, py::arg("on"), "the real-time path (FP32 GPU solver, no certification) on / off; returns whether it is on");
    m.def("fast_active", &fast_active);
    m.def("set_fast_solve1", &set_fast_solve1, py::arg("on"), "opt-in: a preemptive solve in one GPU call (bit-identical); default off");
    m.def("set_fast_ncand", &set_fast_ncand, py::arg("k"), "opt-in: at most k refine candidates a solve (changes the output); k <= 0 off");
    m.def("fast_solve1", &fast_solve1);
    m.def("fast_ncand", &fast_ncand);
    m.def("fast_counts", []() {
        const FastCounts c = fast_counts();
        py::dict d;
        d["calls"] = c.calls; d["launches"] = c.launches; d["syncs"] = c.syncs; d["bytes_h2d"] = c.bytes_h2d; d["bytes_d2h"] = c.bytes_d2h;
        d["ns_ippe"] = c.ns_ippe; d["ns_sup"] = c.ns_sup; d["ns_ref"] = c.ns_ref; d["ns_print"] = c.ns_print; d["n_pick"] = c.n_pick;
        d["n_hyp"] = c.n_hyp; d["n_ref"] = c.n_ref; d["n_ref_iter"] = c.n_ref_iter; d["n_reg"] = c.n_reg;
        d["gns_ippe"] = c.gns_ippe; d["gns_sup"] = c.gns_sup; d["gns_ref"] = c.gns_ref; d["gns_print"] = c.gns_print;
        d["c_ippe"] = c.c_ippe; d["c_sup"] = c.c_sup; d["c_ref"] = c.c_ref; d["c_print"] = c.c_print;
        d["mx_hyp"] = c.mx_hyp; d["mx_ref"] = c.mx_ref; d["mx_reg"] = c.mx_reg; d["n_sup_full"] = c.n_sup_full;
        d["cells_sup"] = c.cells_sup; d["cells_pre"] = c.cells_pre; d["px_reg"] = c.px_reg; d["px_pre"] = c.px_pre;
        d["prp_check"] = c.prp_check; d["prp_miss"] = c.prp_miss;
        d["pre_solves"] = c.pre_solves; d["pre_check"] = c.pre_check; d["pre_miss_seq"] = c.pre_miss_seq;
        d["pre_miss_first"] = c.pre_miss_first;
        d["c_solve"] = c.c_solve; d["solve_miss"] = c.solve_miss; d["gns_cand"] = c.gns_cand;
        return d;
    });
    m.def("fast_reset_counts", &fast_reset_counts);
    m.def("fast_ippe_test", [](const py::handle& P, const py::handle& mm, const py::handle& picks) {
        // diagnostics: the GPU IPPE + MSAC of 4-cell picks on cells with object points P (n, 3), rays m (n, 2), unit covariance
        const std::vector<double> Pd = dvec(P), md = dvec(mm);
        const std::vector<int> pk = ivec(picks);
        const int n = static_cast<int>(Pd.size() / 3), np_ = static_cast<int>(pk.size() / 4);
        std::vector<float> Pf(Pd.begin(), Pd.end()), mf(md.begin(), md.end()), Ss(4 * n, 0.0f);
        for (int q = 0; q < n; ++q) { Ss[4 * q] = 1e-4f; Ss[4 * q + 3] = 1e-4f; }
        std::vector<uint8_t> c0(n, 0), c1(n, 1);
        fast::Prob pb;
        pb.n = n; pb.P = Pf.data(); pb.m = mf.data(); pb.Ss = Ss.data(); pb.c0 = c0.data(); pb.c1 = c1.data(); pb.floor = 1e-6f;
        std::vector<float> R9(18 * np_), t3(6 * np_), sup(2 * np_);
        std::vector<uint8_t> ok(2 * np_);
        fast::ippe_supports(pb, np_, pk.data(), R9.data(), t3.data(), ok.data(), sup.data());
        std::vector<double> R(R9.begin(), R9.end()), t(t3.begin(), t3.end()), sp(sup.begin(), sup.end());
        std::vector<int> okk(ok.begin(), ok.end());
        return py::make_tuple(mat(R.data(), {2 * np_, 3, 3}), mat(t.data(), {2 * np_, 3}), iarray(okk), mat(sp.data(), {2 * np_}));
    });
    m.def("set_cuda", &set_cuda, py::arg("on"), "switch the CUDA path on / off for this process (default off); returns whether it is on");
    m.def("cuda_active", &cuda_active);
    m.def("cuda_stats", []() {
        const CudaStats& s = cuda_stats();
        py::dict d;
        d["launches"] = s.launches.load(); d["gpu_ns"] = s.gpu_ns.load();
        d["sup_launch"] = s.sup_launch.load(); d["sup_ns"] = s.sup_ns.load(); d["ref_launch"] = s.ref_launch.load();
        d["ref_ns"] = s.ref_ns.load(); d["pr_launch"] = s.pr_launch.load(); d["pr_ns"] = s.pr_ns.load();
        d["sup_n"] = s.sup_n.load(); d["sup_cpu"] = s.sup_cpu.load(); d["sup_flag"] = s.sup_flag.load();
        d["sup_cells"] = s.sup_cells.load(); d["sup_cells_fp64"] = s.sup_cells_fp64.load();
        d["ref_gpu"] = s.ref_gpu.load(); d["ref_uncert"] = s.ref_uncert.load(); d["ref_wide"] = s.ref_wide.load();
        d["ref_cpu_out"] = s.ref_cpu_out.load(); d["ref_cpu_dec"] = s.ref_cpu_dec.load(); d["ref_cpu_nogpu"] = s.ref_cpu_nogpu.load();
        d["s1_gpu"] = s.s1_gpu.load(); d["s1_cpu"] = s.s1_cpu.load(); d["e2h_gpu"] = s.e2h_gpu.load(); d["e2h_cpu"] = s.e2h_cpu.load();
        d["dec_n"] = s.dec_n.load(); d["dec_unsure"] = s.dec_unsure.load();
        d["print_reg"] = s.print_reg.load(); d["print_px"] = s.print_px.load(); d["print_px_fp64"] = s.print_px_fp64.load();
        d["chk_ref"] = s.chk_ref.load(); d["chk_ref_viol"] = s.chk_ref_viol.load(); d["chk_sup"] = s.chk_sup.load();
        d["chk_sup_viol"] = s.chk_sup_viol.load(); d["chk_rot_max_of_radius"] = s.chk_rot_ppm.load() * 1e-6;
        d["chk_t_max_of_radius"] = s.chk_t_ppm.load() * 1e-6; d["chk_sup_max_of_bound"] = s.chk_sup_ppm.load() * 1e-6;
        d["polish_iters"] = s.polish_iters.load(); d["gpu_iters"] = s.gpu_iters.load();
        long long rr = 0, jj = 0;
        if (cuda_compiled()) cu::batch_counts(&rr, &jj);
        d["rounds_total"] = rr - s.rounds0.load(); d["jobs_total"] = jj - s.jobs0.load();
        return d;
    }, "the CUDA path's work counters (set_options(cuda_check=True) adds the GPU-vs-CPU distances)");
    // the run-time switches (gsc_options.hpp; environment variables GSC_* until 2026-11-11): every keyword left out keeps its value
    m.def("set_options", [](py::object cuda_check, py::object cuda_wave, py::object cuda_gather_us, py::object fast_preempt,
                            py::object fast_preempt_check, py::object fast_print_pre, py::object fast_print_check, py::object fast_ref_sub,
                            py::object green_sms) {
        Options o = options();
        auto st = [](const py::object& v, StrideTop d) { return parse_stride_top(py::str(v).cast<std::string>(), d); };
        if (!cuda_check.is_none()) o.cuda_check = cuda_check.cast<bool>();
        if (!cuda_wave.is_none()) o.cuda_wave = cuda_wave.cast<int>();
        if (!cuda_gather_us.is_none()) o.cuda_gather_us = cuda_gather_us.cast<long long>();
        if (!fast_preempt.is_none()) o.fast_preempt = st(fast_preempt, o.fast_preempt);
        if (!fast_preempt_check.is_none()) o.fast_preempt_check = fast_preempt_check.cast<bool>();
        if (!fast_print_pre.is_none()) o.fast_print_pre = st(fast_print_pre, o.fast_print_pre);
        if (!fast_print_check.is_none()) o.fast_print_check = fast_print_check.cast<bool>();
        if (!fast_ref_sub.is_none()) o.fast_ref_sub = st(fast_ref_sub, o.fast_ref_sub);
        if (!green_sms.is_none()) o.green_sms = green_sms.cast<int>();
        set_options(o);
    }, py::kw_only(), py::arg("cuda_check") = py::none(), py::arg("cuda_wave") = py::none(), py::arg("cuda_gather_us") = py::none(),
       py::arg("fast_preempt") = py::none(), py::arg("fast_preempt_check") = py::none(), py::arg("fast_print_pre") = py::none(),
       py::arg("fast_print_check") = py::none(), py::arg("fast_ref_sub") = py::none(), py::arg("green_sms") = py::none(),
       "the core's run-time switches (native/gsc/gsc_options.hpp): cuda_check, cuda_wave (16), cuda_gather_us (0), fast_preempt "
       "('8,64'), fast_preempt_check, fast_print_pre ('4,16'), fast_print_check, fast_ref_sub ('1,2'), green_sms (0: off). Before the "
       "first solve");
    m.def("get_options", []() {
        const Options o = options();
        py::dict d;
        auto st = [](StrideTop s) { return std::to_string(s.stride) + "," + std::to_string(s.top); };
        d["cuda_check"] = o.cuda_check; d["cuda_wave"] = o.cuda_wave; d["cuda_gather_us"] = o.cuda_gather_us;
        d["fast_preempt"] = st(o.fast_preempt); d["fast_preempt_check"] = o.fast_preempt_check; d["fast_print_pre"] = st(o.fast_print_pre);
        d["fast_print_check"] = o.fast_print_check; d["fast_ref_sub"] = st(o.fast_ref_sub); d["green_sms"] = o.green_sms;
        return d;
    }, "the run-time switches in force");
    m.def("cuda_reset_stats", []() { cuda_stats().reset(); });
    m.def("set_threads", [](int k) { set_par_threads(k); }, py::arg("n"), "threads for the parallel loops inside one call (1: serial)");
    m.def("get_threads", []() { return par_threads(); });
    m.def("np_round", &np_round);
    m.def("np_argsort", [](const py::handle& a) { return iarray(np_argsort(dvec(a))); }, "numpy's argsort (quicksort) replicated");
    bind_chain(m);
}
