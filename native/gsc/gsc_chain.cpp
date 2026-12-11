// gsc_chain.cpp -- gsc::Chain (gsc_chain.hpp): one picture through the frozen A3 flight-form chain with no Python, in the order and with
// the draws of gsc_native_chain.NativeChain (the reference): stage 1 (C++ solve_group, numpy's draws from gsc_eval.seed's md5 seeds, the F3
// kind from the map + the estimator pose after h0, the stack re-solve), E2f print / E2g amb (+ the record's rounding), R0' (stage-1 poses),
// the E2h group choice (decide_e2d as e2h_amb_um / e2h_amb_pos_um run it), E2h seeded basins, the NN rings at psi = 0, bd_inst (base /
// sub layers, gsc_decide.cpp) and bd_pub A3. Also the frame helpers of att_est (att_record) and bd_arms (owned, sighting_fields).
//
// Threads: the groups of a picture (and the E2f / E2g / E2h / NN items) run on ChainConfig::threads threads; every item writes its own
// slot and the slots are combined in the serial group order, so the output never depends on the thread count.
#include "gsc_chain.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>

#include "gsc_deadline.hpp"
#include "gsc_decide.hpp"
#include "gsc_ev.hpp"
#include "gsc_par.hpp"

namespace gsc {

using dec::M;
using dec::V;

// ================================================================================================ a minimal JSON reader (calibration files)
namespace {

struct JV {
    int t = 0;                                   // 0 null, 1 bool, 2 number, 3 string, 4 array, 5 object
    bool b = false;
    double n = 0;
    std::string s;
    std::vector<JV> a;
    std::vector<std::pair<std::string, JV>> o;
    const JV* get(const std::string& k) const {
        for (const auto& kv : o)
            if (kv.first == k) return &kv.second;
        return nullptr;
    }
};

class JParse {
public:
    explicit JParse(const std::string& s) : p_(s.c_str()), e_(s.c_str() + s.size()) {}
    JV value() {
        ws();
        if (p_ >= e_) throw std::runtime_error("json: unexpected end");
        JV v;
        const char c = *p_;
        if (c == '{') {
            v.t = 5;
            ++p_;
            ws();
            if (*p_ == '}') { ++p_; return v; }
            for (;;) {
                ws();
                std::string k = str();
                ws();
                expect(':');
                v.o.emplace_back(k, value());
                ws();
                if (*p_ == ',') { ++p_; continue; }
                expect('}');
                return v;
            }
        }
        if (c == '[') {
            v.t = 4;
            ++p_;
            ws();
            if (*p_ == ']') { ++p_; return v; }
            for (;;) {
                v.a.push_back(value());
                ws();
                if (*p_ == ',') { ++p_; continue; }
                expect(']');
                return v;
            }
        }
        if (c == '"') { v.t = 3; v.s = str(); return v; }
        if (!std::strncmp(p_, "true", 4)) { v.t = 1; v.b = true; p_ += 4; return v; }
        if (!std::strncmp(p_, "false", 5)) { v.t = 1; p_ += 5; return v; }
        if (!std::strncmp(p_, "null", 4)) { p_ += 4; return v; }
        if (!std::strncmp(p_, "NaN", 3)) { v.t = 2; v.n = NAN; p_ += 3; return v; }
        if (!std::strncmp(p_, "Infinity", 8)) { v.t = 2; v.n = INFINITY; p_ += 8; return v; }
        if (!std::strncmp(p_, "-Infinity", 9)) { v.t = 2; v.n = -INFINITY; p_ += 9; return v; }
        char* end = nullptr;
        v.t = 2;
        v.n = std::strtod(p_, &end);
        if (end == p_) throw std::runtime_error("json: bad value");
        p_ = end;
        return v;
    }

private:
    void ws() { while (p_ < e_ && (*p_ == ' ' || *p_ == '\n' || *p_ == '\r' || *p_ == '\t')) ++p_; }
    void expect(char c) {
        ws();
        if (p_ >= e_ || *p_ != c) throw std::runtime_error(std::string("json: expected ") + c);
        ++p_;
    }
    std::string str() {
        expect('"');
        std::string s;
        while (p_ < e_ && *p_ != '"') {
            if (*p_ == '\\' && p_ + 1 < e_) {
                ++p_;
                const char c = *p_;
                s += c == 'n' ? '\n' : c == 't' ? '\t' : c == 'r' ? '\r' : c == 'b' ? '\b' : c == 'f' ? '\f' : c;
                if (c == 'u') { s.pop_back(); s += '?'; p_ += 4; }
                ++p_;
                continue;
            }
            s += *p_++;
        }
        expect('"');
        return s;
    }
    const char* p_;
    const char* e_;
};

JV read_json(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + path);
    std::stringstream ss;
    ss << f.rdbuf();
    return JParse(ss.str()).value();
}

void flatten(const JV& v, std::vector<double>& out) {
    if (v.t == 2) out.push_back(v.n);
    else if (v.t == 4)
        for (const JV& x : v.a) flatten(x, out);
}

// ------------------------------------------------------------------------------------------------ a JSON writer (Python's json.dumps style)
std::string jnum(double x) {
    if (std::isnan(x)) return "NaN";
    if (std::isinf(x)) return x > 0 ? "Infinity" : "-Infinity";
    char buf[40];
    for (int p = 1; p <= 17; ++p) {                // repr: the shortest that reads back the same double
        std::snprintf(buf, sizeof buf, "%.*g", p, x);
        if (std::strtod(buf, nullptr) == x) break;
    }
    std::string s(buf);
    if (s.find_first_of(".eE") == std::string::npos) s += ".0";
    return s;
}
std::string jstr(const std::string& s) {
    std::string o = "\"";
    for (unsigned char c : s) {
        if (c == '"') o += "\\\"";
        else if (c == '\\') o += "\\\\";
        else if (c == '\n') o += "\\n";
        else if (c == '\t') o += "\\t";
        else if (c == '\r') o += "\\r";
        else if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o += b; }
        else o += static_cast<char>(c);
    }
    return o + "\"";
}
std::string jbool(bool b) { return b ? "true" : "false"; }
std::string jvec(const V& v) {
    std::string o = "[";
    for (size_t q = 0; q < v.size(); ++q) o += (q ? ", " : "") + jnum(v[q]);
    return o + "]";
}
std::string jmat(const M& A) {
    std::string o = "[";
    for (int i = 0; i < A.r; ++i) {
        V r(A.c);
        for (int j = 0; j < A.c; ++j) r[j] = A(i, j);
        o += (i ? ", " : "") + jvec(r);
    }
    return o + "]";
}
std::string jstrs(const std::vector<std::string>& v) {
    std::string o = "[";
    for (size_t q = 0; q < v.size(); ++q) o += (q ? ", " : "") + jstr(v[q]);
    return o + "]";
}

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

std::string sint(long long x) { return std::to_string(x); }

const double T9_REAL[3] = {0.002, -2.708, 0.0};    // gsc_real.T9_REAL
const double T9_SIM[3] = {0.0, -2.699, 0.0};       // gsc_eval.T9_SIM
const double KIND_D = 2.699;                       // stage1.KIND_D
const double SAME_GATE_M = 2.69875 / 2.0;          // gsc_frame.SAME_GATE_M

dec::HypD hypd_of(const Hyp& h) {
    dec::HypD d;
    if (!h.ok) return d;
    d.ok = true;
    d.R = h.R;
    d.t = h.t;
    d.H = h.H;
    d.s2 = h.s2;
    d.support = h.support;
    d.n_in = h.n_in;
    d.n_all = h.n_all;
    for (const auto& a : h.alts) d.alts.push_back({a.R, a.t, a.support});
    return d;
}

Mat3 round_m(const Mat3& R, int d) {
    Mat3 o;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) o(i, j) = np_round(R(i, j), d);
    return o;
}
Vec3 round_v(const Vec3& t, int d) { return Vec3(np_round(t[0], d), np_round(t[1], d), np_round(t[2], d)); }

dec::PrintD printd_of(const PrintScore& p) {
    dec::PrintD d;
    d.n_px = p.n_px;
    d.score = p.score;
    d.margin = p.margin;
    if (!p.early)
        for (const auto& kv : p.alts) {
            d.open.push_back(kv.first);
            d.alts.push_back({kv.first, kv.second.score, kv.second.score_H_same});
        }
    return d;
}

// the e2g_amb record of one hypothesis as the decision layer reads it (NativeChain._amb: R np.round 6 of the 7, t np.round 5 of the 6)
dec::AmbHypD ambhyp_of(const E2gHyp& e) {
    dec::AmbHypD a;
    a.same_as = e.same_as;
    if (!e.same_as.empty()) return a;
    for (int k = 0; k < 3; ++k) {
        a.ring[k][0] = e.ring[k].n;
        a.ring[k][1] = e.ring[k].n_bg;
        a.ring[k][2] = e.ring[k].n_gate;
    }
    a.n = e.amb.n;
    a.has_ref = e.amb.has_ref;
    if (a.has_ref) {
        a.ref_s2 = e.amb.ref_s2;
        a.ref_c_frame = e.amb.c_frame;
        for (const EvAlt& q : e.amb.alts) a.alts.push_back({round_m(q.R, 6), round_v(q.t, 5), q.dcost, q.distinct});
    }
    return a;
}

V v3(const Vec3& x) { return V{x[0], x[1], x[2]}; }
V unit_of(const Vec3& a) {                        // a / np.linalg.norm(a)
    const V x = v3(a);
    const double n = dec::norm(x);
    return V{x[0] / n, x[1] / n, x[2] / n};
}

}  // namespace

// ================================================================================================ frame helpers
Mat3 R_cam_from_body(double tilt_deg) {
    const double t = dec::py_radians(tilt_deg);
    const double ct = dec::py_cos(t), st = dec::py_sin(t);
    M to_module(3, 3), to_body(3, 3);
    const double tm[9] = {0, 0, 1, 1, 0, 0, 0, 1, 0}, tb[9] = {ct, 0, st, 0, 1, 0, -st, 0, ct};
    for (int q = 0; q < 9; ++q) { to_module.a[q] = tm[q]; to_body.a[q] = tb[q]; }
    const M P = dec::mm(to_body, to_module).T();
    Mat3 R;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) R(i, j) = P(i, j);
    return R;
}

Mat3 cv_to_body(double tilt_deg) {
    const double t = dec::py_radians(tilt_deg);
    const double ct = dec::py_cos(t), st = dec::py_sin(t);
    M to_module(3, 3), to_body(3, 3);
    const double tm[9] = {0, 0, 1, 1, 0, 0, 0, 1, 0}, tb[9] = {ct, 0, st, 0, 1, 0, -st, 0, ct};
    for (int q = 0; q < 9; ++q) { to_module.a[q] = tm[q]; to_body.a[q] = tb[q]; }
    const M P = dec::mm(to_body, to_module);
    Mat3 R;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) R(i, j) = P(i, j);
    return R;
}

Mat3 R_nb_from_rpy(double r, double p, double y) {      // gsc_node.R_nb_from_rpy (radians): FRD body -> NED
    const double cr = dec::py_cos(r), sr = dec::py_sin(r), cp = dec::py_cos(p), sp = dec::py_sin(p), cy = dec::py_cos(y), sy = dec::py_sin(y);
    Mat3 R;
    R << cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr,
         sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr,
         -sp, cp * sr, cp * cr;
    return R;
}

Att att_record(const Mat3& R_nb, const Vec3& p_nb, double tilt_deg, const Vec3& lever, const std::vector<std::pair<std::string, Vec3>>& gates) {
    const M Rnb = M::of(R_nb);
    const M Rcn = dec::mm(M::of(R_cam_from_body(tilt_deg)), Rnb.T());
    const V lv = v3(lever);
    const V pl = dec::mv(Rnb, lv);
    const V up = dec::mv(Rcn, V{0.0, 0.0, -1.0});
    Att a;
    a.ok = true;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) a.R_cn(i, j) = np_round(Rcn(i, j), 8);
        a.p_cam[i] = np_round(p_nb[i] + pl[i], 5);
        a.up_cam[i] = np_round(up[i], 8);
    }
    a.map = gates;
    a.tilt_deg = tilt_deg;
    a.lever = lever;
    const Vec3* p9t = nullptr;
    const Vec3* p9b = nullptr;
    for (const auto& g : gates) {                  // {label: p}: the last of a label wins
        if (g.first == "9t") p9t = &g.second;
        if (g.first == "9b") p9b = &g.second;
    }
    if (p9t && p9b) {
        const V a9{(*p9t)[0] - (*p9b)[0], (*p9t)[1] - (*p9b)[1], (*p9t)[2] - (*p9b)[2]};
        const double n = dec::norm(a9);
        const V s = dec::mv(Rcn, V{a9[0] / n, a9[1] / n, a9[2] / n});
        a.has_stack = true;
        for (int i = 0; i < 3; ++i) a.stack_cam[i] = np_round(s[i], 8);
    }
    return a;
}

Camera load_camera(const std::string& calib_json) {
    const JV j = read_json(calib_json);
    const JV* km = j.get("camera_matrix");
    const JV* dm = j.get("distortion_coefficients");
    if (!km || !dm) throw std::runtime_error(calib_json + ": camera_matrix / distortion_coefficients missing");
    std::vector<double> K, d;
    flatten(*km, K);
    flatten(*dm, d);
    if (K.size() != 9) throw std::runtime_error(calib_json + ": camera_matrix is not 3 x 3");
    d.resize(5, 0.0);                              // reshape(-1)[:5]
    return Camera(K.data(), d.data());
}

std::vector<Inst> owned(const std::vector<Inst>& insts, const Mat3& B, const Vec3& lever, const std::vector<Vec3>& ranged_pos_body, bool nearer_only) {
    std::vector<Inst> inst;
    for (const Inst& g : insts)
        if (g.how.find("solver:image") == std::string::npos) inst.push_back(g);
    if (ranged_pos_body.empty()) return inst;
    const M Bm = M::of(B);
    const V lv = v3(lever);
    auto pos = [&](const Inst& g) {
        const V p = dec::mv(Bm, v3(g.c_cam));
        return V{p[0] + lv[0], p[1] + lv[1], p[2] + lv[2]};
    };
    std::vector<Inst> keep;
    for (const Inst& g : inst) {
        const V pc = pos(g);
        bool same = false;
        for (const Vec3& r : ranged_pos_body) {
            const double d = dec::norm(V{r[0] - pc[0], r[1] - pc[1], r[2] - pc[2]});
            if (std::isfinite(d) && d < SAME_GATE_M) same = true;
        }
        if (!same) keep.push_back(g);
    }
    if (!nearer_only) return keep;
    double rmin = 0;
    for (size_t q = 0; q < ranged_pos_body.size(); ++q) {   // np.min: NaN propagates
        const double n = dec::norm(v3(ranged_pos_body[q]));
        if (q == 0 || std::isnan(n) || n < rmin) rmin = std::isnan(rmin) ? rmin : n;
    }
    std::vector<Inst> out;
    for (const Inst& g : keep)
        if (dec::norm(pos(g)) < rmin) out.push_back(g);
    return out;
}

SightingFields sighting_fields(const Inst& g, const Mat3& B, const Vec3& lever) {
    SightingFields f;
    const M Bm = M::of(B);
    const V p = dec::mv(Bm, v3(g.c_cam));
    const V pb{p[0] + lever[0], p[1] + lever[1], p[2] + lever[2]};
    const double r = dec::norm(pb);
    const int k = g.k;
    const M X = dec::mm(dec::mm(Bm, M::of(g.Sc)), Bm.T());
    M Sb(3, 3);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) Sb(i, j) = 0.5 * (X(i, j) + X(j, i));
    const double den = (1e-9 > r) ? 1e-9 : r;
    const V u{pb[0] / den, pb[1] / den, pb[2] / den};
    M U, Rk;
    if (k == 3) {
        U = M::eye(3);
        Rk = Sb;
    } else {
        M Uc(3, k);                                // U_cam.reshape(k, 3).T
        for (int i = 0; i < k; ++i)
            for (int j = 0; j < 3; ++j) Uc(j, i) = g.U_cam.at(i)[j];
        U = dec::mm(Bm, Uc);
        Rk = M(k, k);
        for (int i = 0; i < k; ++i) Rk(i, i) = g.lam.at(i);
    }
    f.part_u.fill(0.0);
    f.part_r.fill(0.0);
    const M UT = U.T();
    for (int q = 0; q < 3 * k && q < 9; ++q) f.part_u[q] = UT.a[q];
    for (int q = 0; q < k * k && q < 9; ++q) f.part_r[q] = Rk.a[q];
    f.pos_body = Vec3(pb[0], pb[1], pb[2]);
    f.range_m = r;
    f.method = "amodal+gsc+k" + std::to_string(k) + (g.alias ? "+alias" : "");
    if (k == 3) {
        const double q = dec::dot(dec::vm(u, Sb), u);
        f.range_sigma_m = std::sqrt((0.0 > q) ? 0.0 : q);
    } else {
        f.range_sigma_m = NAN;
    }
    f.area_px = static_cast<double>(g.n_in) * 16.0;
    f.part_k = k;
    f.part_alias = g.alias;
    const bool named = !g.alias && g.how.rfind("solver", 0) == 0 && (g.member == "9t" || g.member == "9b");
    f.part_member = named ? g.member : "";
    return f;
}

// ================================================================================================ the chain
struct Chain::Impl {
    explicit Impl(int threads) : pool(threads) {}
    // the groups of a picture: an item's exception reaches publish()'s caller with every helper idle (gsc_node counts it as the frame's
    // error and carries on)
    Pool pool;
    ChainConfig cfg;
    dec::Cal cal;
    PrintTemplate tpl;
    std::vector<std::pair<std::string, std::string>> meta;   // the row's item fields (flight, exp, frame, t, set) as raw JSON
    std::string set_name = "gsc";
    aigp::dl::Deadline dl;                         // set_deadline: the next publish() call's cut time
    double wave_ms = -1.0;                         // a wave of `threads` groups, ms (running; < 0: not measured yet, every group starts)
    std::vector<std::array<double, 4>> dropped_last;   // the last deadline frame's dropped groups: centre vote u, v, a match radius (px), age
};

Chain::Chain(const ChainConfig& cfg) : impl_(new Impl(std::max(1, cfg.threads))) {
    impl_->cfg = cfg;
    impl_->set_name = cfg.set_name;
    const JV j = read_json(cfg.calib_json);
    const JV* C = j.get("C");
    const JV* K = j.get("K");
    if (!C || !K) throw std::runtime_error(cfg.calib_json + ": no C / K");
    for (const auto& kv : C->o) impl_->cal.C[kv.first] = kv.second.n;
    for (const auto& kv : K->o) impl_->cal.K[kv.first] = kv.second.n;
    impl_->cal.alpha = 0.0;
    impl_->tpl = load_print_template(cfg.print_png);
    if (!impl_->tpl.ok()) throw std::runtime_error("cannot load the print template " + cfg.print_png);
    set_par_threads(std::max(1, cfg.inner));
}

Chain::~Chain() { delete impl_; }

void Chain::set_deadline(const aigp::dl::Deadline& d) { impl_->dl = d; }

void Chain::set_row_meta(const std::vector<std::pair<std::string, std::string>>& kv) { impl_->meta = kv; }
void Chain::set_set_name(const std::string& s) { impl_->set_name = s; }

namespace {

struct GroupWork {
    bool err = false;
    double ms_s1 = 0;                              // its stage-1 item, ms (frame_deadline_ms's per-group record)
    std::string err_msg;
    GroupOut o;                                    // the final stage-1 record (the stack re-solve for a stack group)
    bool h0raw = false;                            // the single solve's best refine (unrounded): R0' of a stack group
    Mat3 R0 = Mat3::Identity();
    Vec3 t0 = Vec3::Zero();
    bool has_kinfo = false;
    std::string near;
    double kd = 0;
    V kX;
    dec::Rec rec;
    std::vector<int> sub;                          // the "e2g" subsample (positions in the group)
    bool e2g_ok = false;
    E2gGroup e2g;
    bool absorbed = false;
    int host = -1;
    dec::RowOut out;
};

}  // namespace

std::vector<Inst> Chain::publish(const Camera& cam, const CellsIn& cells, const uint8_t* bgr640, const Att* att, long long key, ChainTiming* tm,
                                 std::vector<std::string>* rows_json) {
    using clk = std::chrono::steady_clock;
    const auto T0 = clk::now();
    ChainTiming tl;
    const ChainConfig& cfg = impl_->cfg;
    const int T = std::max(1, cfg.threads);
    const long long k = key;
    const bool att_ok = att && att->ok;
    dec::Cal cal = impl_->cal;                    // this picture's camera for the decision layer's registration term
    cal.cam = &cam;
    // ---------------------------------------------------------------- prep
    auto t = clk::now();
    pixel_rays(cam);                               // the print scorer's per-pixel rays, built once (not inside a worker)
    const Picture pic(cam, cells);
    const auto& groups = pic.groups();
    const int ng = static_cast<int>(groups.size());
    const double* T9 = cfg.real ? T9_REAL : T9_SIM;
    PrintPicture pp;
    if (att_ok) pp = print_picture(bgr640, H, W);  // E2f / E2g / E2h feed only borrowed rows: none without an attitude
    tl.prep = ms_since(t);
    tl.n_groups = ng;
    std::vector<GroupWork> G(ng);
    double ms_rec = 0;                             // the record building (decision-layer glue), summed over items
    std::mutex mu;
    // ---------------------------------------------------------------- frame_deadline_ms (set_deadline; gsc_deadline.hpp): near groups
    // protected, the rest longest-dropped first then largest first, admission, whole-group drops
    const aigp::dl::Deadline dl = impl_->dl;
    impl_->dl = aigp::dl::Deadline();              // one call
    std::vector<GroupInfo> info(ng);
    if (dl.on) {
        const Net& N0 = pic.net();
        auto median = [](std::vector<double>& z) {
            if (z.empty()) return 0.0;
            std::nth_element(z.begin(), z.begin() + static_cast<long>(z.size() / 2), z.end());
            return z[z.size() / 2];
        };
        for (int g = 0; g < ng; ++g) {
            std::vector<double> zl, zu, zv;
            double i0 = 1e9, i1 = -1e9, j0 = 1e9, j1 = -1e9;
            for (int q : groups[g]) {
                const size_t s = static_cast<size_t>(q);
                zl.push_back(N0.ctr[3 * s + 2]);
                zu.push_back((STRIDE * N0.is[q] + 1.5) + N0.ctr[3 * s] * 64.0);
                zv.push_back((STRIDE * N0.js[q] + 1.5) + N0.ctr[3 * s + 1] * 64.0);
                i0 = std::min(i0, static_cast<double>(N0.is[q])), i1 = std::max(i1, static_cast<double>(N0.is[q]));
                j0 = std::min(j0, static_cast<double>(N0.js[q])), j1 = std::max(j1, static_cast<double>(N0.js[q]));
            }
            GroupInfo& f = info[g];
            f.cells = groups[g].size();
            if (f.cells == 0) continue;
            f.extent_px = STRIDE * (std::max(i1 - i0, j1 - j0) + 1.0);
            // the predicted range: known where the depth vote and the range the pixel extent implies (stage 1's apparent-size model,
            // f 2.7 / d) agree within x 1.5. Spurious groups vote 0.2 - 0.8 m over a sparse, wide spread of cells (gsc_deadline.hpp)
            f.d_vote_m = std::exp(std::min(4.0, std::max(-2.0, median(zl))));
            f.r_ext_m = cam.f * 2.7 / std::max(1.0, f.extent_px);
            f.range_m = std::fabs(std::log(f.d_vote_m / f.r_ext_m)) <= std::log(1.5) ? std::sqrt(f.d_vote_m * f.r_ext_m) : 1e9;
            f.u = median(zu);
            f.v = median(zv);
            for (const auto& d : impl_->dropped_last)
                if (std::hypot(f.u - d[0], f.v - d[1]) <= d[2]) f.age = std::max(f.age, static_cast<int>(d[3]) + 1);
        }
    }
    GroupCut cut(dl, info, T, impl_->wave_ms);
    tl.n_cut_admit = cut.n_cut_admit();
    std::vector<int> order(ng);                    // the item loops run in this order (the identity without a deadline)
    for (int i = 0; i < ng; ++i) order[i] = cut.order(i);
    auto out_of_frame = [&](int g) -> bool { return cut.out_of_frame(g); };
    auto dropped = [&](int g) -> bool { return cut.dropped(g); };
    // ---------------------------------------------------------------- stage 1 (+ F3 kind, the stack re-solve)
    t = clk::now();
    impl_->pool.run(ng, [&](int i) {
        const int g = order[i];
        if (out_of_frame(g)) return;
        GroupWork& w = G[g];
        const auto tr0 = clk::now();
        const std::string idx0 = sint(groups[g][0]);
        Draws dr;
        Draws* dp = nullptr;
        uint64_t sd = 0;
        if (cfg.numpy_draws) {
            dr.seeded = true;
            dr.seed_e2c = dec::md5_seed({sint(k), "e2c", idx0});
            dr.seed_j9t = dec::md5_seed({sint(k), "e2c-joint", "9t", idx0});
            dr.seed_j9b = dec::md5_seed({sint(k), "e2c-joint", "9b", idx0});
            dp = &dr;
        } else {
            sd = static_cast<uint64_t>(k);
        }
        GroupOut o = pic.solve_group(g, false, T9, dp, sd, 1);
        if (!o.error.empty()) {
            w.err = true;
            w.err_msg = o.error;
            return;
        }
        if (o.trace.ok && o.trace.ibest >= 0) {
            const Sol& b = o.trace.refines[o.trace.sols[o.trace.ibest]].sol;
            w.h0raw = true;
            w.R0 = b.R;
            w.t0 = b.t;
        }
        bool stack = false;
        if (att_ok && o.h0.ok && !att->map.empty()) {   // stage1.kind_map: X = p_cam + R_cn^T t0, the nearest map opening
            const V y = dec::mv(M::of(att->R_cn).T(), v3(o.h0.t));
            const V X{att->p_cam[0] + y[0], att->p_cam[1] + y[1], att->p_cam[2] + y[2]};
            int best = 0;
            double bd = 0;
            for (size_t q = 0; q < att->map.size(); ++q) {
                const Vec3& p = att->map[q].second;
                const double d = dec::norm(V{X[0] - p[0], X[1] - p[1], X[2] - p[2]});
                if (q == 0 || d < bd) { bd = d; best = static_cast<int>(q); }
            }
            const std::string& lb = att->map[best].first;
            stack = (lb == "9t" || lb == "9b") && bd <= KIND_D;
            w.has_kinfo = true;
            w.near = lb;
            w.kd = dec::py_round(bd, 3);
            w.kX = V{np_round(X[0], 3), np_round(X[1], 3), np_round(X[2], 3)};
        }
        if (stack) {
            o = pic.solve_group(g, true, T9, dp, sd, 1);
            if (!o.error.empty()) {
                w.err = true;
                w.err_msg = o.error;
                return;
            }
        }
        const auto tr1 = clk::now();
        dec::Rec& r = w.rec;
        r.key = k;
        r.group = g;
        r.stack = stack;
        r.n_cells = o.n_cells;
        r.edges = o.edges;
        r.has_cell_m = o.has_cell_m;
        r.cell_m = o.cell_m;
        r.real = cfg.real;
        if (!stack) {
            r.hyps.emplace_back("0", hypd_of(o.h0));
        } else {
            for (const char* Hn : {"9t", "9b"}) {
                auto it = o.hyps.find(Hn);
                r.hyps.emplace_back(Hn, it == o.hyps.end() ? dec::HypD() : hypd_of(it->second));
                auto is = o.scores.find(Hn);
                if (is != o.scores.end()) r.scores[Hn] = dec::ScoreD{is->second.sup_own, is->second.sup_other, is->second.joint};
            }
            r.T9 = Vec3(o.T9[0], o.T9[1], o.T9[2]);
        }
        r.borrowed = att_ok;
        if (att_ok) {
            r.has_up = true;
            r.up_cam = att->up_cam;
            r.has_stack_axis = att->has_stack;
            r.stack_cam = att->stack_cam;
        }
        w.o = std::move(o);
        const double dt = ms_since(tr1);
        std::lock_guard<std::mutex> lk(mu);
        ms_rec += dt;
        w.ms_s1 = ms_since(tr0);
    });
    tl.s1 = ms_since(t);
    bool any_err = false;
    for (const auto& w : G) any_err |= w.err;
    // ---------------------------------------------------------------- E2f print, E2g amb (every hypothesis of every solved group)
    t = clk::now();
    if (att_ok) {
        struct Item { int g; int h; };               // h >= 0: the print of hyps[h]; -1: the group's E2g
        std::vector<Item> items;
        for (int oi = 0; oi < ng; ++oi) {
            const int g = order[oi];
            if (G[g].err || dropped(g)) continue;
            for (int h = 0; h < static_cast<int>(G[g].rec.hyps.size()); ++h)
                if (G[g].rec.hyps[h].second.ok) items.push_back({g, h});
            items.push_back({g, -1});
        }
        for (int g = 0; g < ng; ++g) {
            GroupWork& w = G[g];
            if (w.err || dropped(g)) continue;
            w.rec.has_print = true;
            for (const auto& hh : w.rec.hyps)
                if (hh.second.ok) w.rec.print.emplace_back(hh.first, dec::PrintD());
        }
        const Net& N = pic.net();
        impl_->pool.run(static_cast<int>(items.size()), [&](int i) {
            const Item& it = items[i];
            if (out_of_frame(it.g)) return;
            GroupWork& w = G[it.g];
            const std::vector<int>& idx = groups[it.g];
            if (it.h >= 0) {
                const auto& hh = w.rec.hyps[it.h];
                std::vector<int> js, is;
                for (int q : idx)
                    if (pic.seg()[N.js[q] * GW + N.is[q]] == 1) {
                        js.push_back(N.js[q]);
                        is.push_back(N.is[q]);
                    }
                Rng rng(0);
                const PrintScore ps = print_score(impl_->tpl, cam, pp, js, is, hh.second.R, hh.second.t, nullptr, &rng);
                for (auto& pq : w.rec.print)
                    if (pq.first == hh.first) pq.second = printd_of(ps);
            } else {
                std::vector<int> bars;
                for (int q : idx) bars.push_back(N.bars[q]);
                Rng rng(cfg.numpy_draws ? dec::md5_seed({sint(k), "e2g", sint(idx[0])}) : static_cast<uint64_t>(k) * 1000003ULL + idx[0]);
                w.sub = subsample(bars, rng);
                std::vector<HypIn> hv;
                for (const auto& hh : w.rec.hyps)
                    if (hh.second.ok) hv.push_back({hh.first, hh.second.R, hh.second.t});
                try {
                    w.e2g = e2g_group(pic, it.g, hv, w.sub);
                    w.e2g_ok = true;
                } catch (const std::exception&) {
                    w.e2g_ok = false;
                }
                if (w.e2g_ok) {
                    const auto ta = clk::now();
                    dec::AmbD& a = w.rec.amb;
                    a.have = true;
                    a.n_face = w.e2g.n_face;
                    a.n_open = w.e2g.n_open;
                    for (const E2gHyp& e : w.e2g.hyps) a.hyp.emplace_back(e.H, ambhyp_of(e));
                    const double dt = ms_since(ta);
                    std::lock_guard<std::mutex> lk(mu);
                    ms_rec += dt;
                }
            }
        });
    }
    tl.e2f_e2g = ms_since(t);
    // ---------------------------------------------------------------- R0' (absorbed / host from the stage-1 poses)
    t = clk::now();
    if (!any_err && ng > 0) {
        std::vector<R0pGroup> h(ng);
        for (int g = 0; g < ng; ++g) {
            const GroupWork& w = G[g];
            if (dropped(g)) continue;              // frame_deadline_ms: a group out of the frame is an unsolved one here
            if (w.rec.stack) {
                if (w.h0raw) { h[g].solved = true; h[g].R = w.R0; h[g].t = w.t0; }
            } else {
                const dec::HypD* h0 = w.rec.hyp("0");
                if (h0) { h[g].solved = true; h[g].R = h0->R; h[g].t = h0->t; }
            }
        }
        try {
            const R0pOut ro = r0p(pic, h);
            for (int g = 0; g < ng; ++g)
                if (ro.absorbed_by[g] >= 0) { G[g].absorbed = true; G[g].host = ro.absorbed_by[g]; }
        } catch (const std::exception&) {
        }
    }
    tl.r0p = ms_since(t);
    // ---------------------------------------------------------------- the E2h group choice, E2h seeded basins, NN rings
    t = clk::now();
    double ms_by = 0;
    if (att_ok) {
        const auto tb = clk::now();
        std::vector<int> ba(ng, 0), bp(ng, 0);
        std::vector<std::string> Ha(ng), Hp(ng);
        impl_->pool.run(ng, [&](int i) {
            const int g = order[i];
            if (out_of_frame(g)) return;
            GroupWork& w = G[g];
            if (w.err || !w.rec.borrowed) return;
            try {
                const dec::Decision d = dec::decide_e2d(w.rec, cal, true, true, false, false, false);
                if (d.ev && d.ev->pub) {
                    ba[g] = 1;
                    Ha[g] = w.rec.stack ? d.ev->H : "0";
                } else if (!d.ev && d.how.size() >= 11 && d.how.compare(d.how.size() - 11, 11, ":print:open") == 0) {
                    const dec::Decision d0 = dec::decide_e2d(w.rec, cal, false, false, false, false, false);
                    if (d0.ev && d0.ev->pub) {
                        bp[g] = 1;
                        Hp[g] = w.rec.stack ? d0.ev->H : "0";
                    }
                }
            } catch (const std::exception&) {
            }
        });
        ms_by = ms_since(tb);
        struct E2hItem { int g; std::string H; bool amb; };
        std::vector<E2hItem> BY;
        for (int g = 0; g < ng; ++g)
            if (ba[g] && !dropped(g)) BY.push_back({g, Ha[g], true});
        for (int g = 0; g < ng; ++g)
            if (bp[g] && !dropped(g)) BY.push_back({g, Hp[g], false});
        std::vector<dec::E2hD> ex(BY.size());
        std::vector<int> nn_rows;
        for (int g = 0; g < ng; ++g)
            if (!G[g].err && !dropped(g) && G[g].rec.stack && G[g].rec.hyp("9t") && G[g].rec.hyp("9b") && G[g].rec.borrowed) nn_rows.push_back(g);
        const int nb = static_cast<int>(BY.size());
        tl.n_e2h = nb;
        const Net& N = pic.net();
        impl_->pool.run(nb + static_cast<int>(nn_rows.size()), [&](int i) {
            if (i >= nb) {                                         // e2h_nn_um at psi = 0
                if (out_of_frame(nn_rows[i - nb])) return;
                GroupWork& w = G[nn_rows[i - nb]];
                try {
                    if (!w.rec.has_stack_axis) throw std::runtime_error("KeyError: 'stack_cam'");
                    const V a = unit_of(w.rec.stack_cam);
                    const Vec3 av(a[0], a[1], a[2]);
                    const dec::HypD* h9t = w.rec.hyp("9t");
                    const dec::HypD* h9b = w.rec.hyp("9b");
                    const RingCount r9t = nn_ring0(cam, pic.seg().data(), h9t->R, h9t->t, false, av);
                    const RingCount r9b = nn_ring0(cam, pic.seg().data(), h9b->R, h9b->t, true, av);
                    w.rec.nn.r9t = {r9t.n, r9t.n_bg, r9t.n_gate};
                    w.rec.nn.r9b = {r9b.n, r9b.n_bg, r9b.n_gate};
                    w.rec.nn.have = true;
                } catch (const std::exception&) {
                    w.rec.nn.have = false;
                }
                return;
            }
            const E2hItem& it = BY[i];
            if (out_of_frame(it.g)) return;
            const GroupWork& w = G[it.g];
            dec::E2hD& o = ex[i];
            try {
                const dec::HypD* h = w.rec.hyp(it.H);
                if (!h) throw std::runtime_error("KeyError: hyps " + it.H);
                SeedCfg sc;
                if (w.rec.stack) {
                    const std::string O = it.H == "9t" ? "9b" : "9t";
                    const dec::HypD* ho = w.rec.hyp(O);
                    if (ho) sc.extra.push_back({"hyp:" + O, ho->R, true, ho->t});
                }
                for (size_t j = 0; j < h->alts.size(); ++j) sc.extra.push_back({"ransac:" + std::to_string(j), h->alts[j].R, true, h->alts[j].t});
                V u;
                if (w.rec.stack) {
                    if (!w.rec.has_stack_axis) throw std::runtime_error("KeyError: 'stack_cam'");
                    u = unit_of(w.rec.stack_cam);
                } else {
                    u = unit_of(w.rec.up_cam);
                }
                sc.has_up = true;
                sc.up_cam = Vec3(u[0], u[1], u[2]);
                // E2g's planar_alternatives of the same (group, pose, subsample) is reused (pic.e2h's cache): only the seeds run
                const PlanarOut* pc = nullptr;
                if (w.e2g_ok)
                    for (const E2gHyp& e : w.e2g.hyps) {
                        if (!e.same_as.empty()) continue;
                        const dec::HypD* he = w.rec.hyp(e.H);      // the pose E2g ran on (bitwise the key of pic.e2h's cache)
                        if (he && std::memcmp(he->R.data(), h->R.data(), sizeof(double) * 9) == 0 &&
                            std::memcmp(he->t.data(), h->t.data(), sizeof(double) * 3) == 0) {
                            pc = &e.amb;
                            break;
                        }
                    }
                PlanarOut q;
                if (pc) {
                    q = *pc;
                    q.cntp = std::make_shared<Counters>(*pc->cntp);
                    seeded_alternatives(q, sc);
                } else {
                    const std::vector<int>& idx = groups[it.g];
                    std::vector<int> gidx;
                    for (int s : w.sub) gidx.push_back(idx.at(s));
                    q = planar_alternatives(N, gidx, h->R, h->t, &sc);
                }
                const auto ta = clk::now();
                o.have = true;
                o.H = it.H;
                o.has_ref = q.has_ref;
                if (q.has_ref) {
                    o.ref_s2 = q.ref_s2;
                    o.ref_c_frame = q.c_frame;
                    for (const EvAlt& a : q.seeded) o.seeded.push_back({round_m(a.R, 6), round_v(a.t, 5), dec::py_round(a.dcost, 3)});
                }
                const double dt = ms_since(ta);
                std::lock_guard<std::mutex> lk(mu);
                ms_rec += dt;
            } catch (const std::exception&) {
                o.have = false;                                    // an error record: not attached
            }
        });
        // bd_inst's attach: um_amb first, then um_pos for the rows still without one (the last record of a group wins)
        for (int i = 0; i < nb; ++i)
            if (BY[i].amb && ex[i].have) G[BY[i].g].rec.e2h = ex[i];
        for (int i = 0; i < nb; ++i)
            if (!BY[i].amb && ex[i].have && !G[BY[i].g].rec.e2h.have) G[BY[i].g].rec.e2h = ex[i];
    }
    tl.e2h = ms_since(t);
    // ---------------------------------------------------------------- bd_inst (base / sub) and bd_pub A3
    t = clk::now();
    // bd_inst runs for every group still in the frame (cheap; no new cut here, so a group that has its evidence is not wasted)
    impl_->pool.run(ng, [&](int i) {
        const int g = order[i];
        GroupWork& w = G[g];
        if (w.err || dropped(g)) return;
        w.out = dec::bd_one(w.rec, cal);
    });
    std::vector<Inst> out;
    std::vector<uint8_t> pubg(ng, 0);
    for (int g = 0; g < ng; ++g)
        if (!G[g].err && !dropped(g) && !G[g].out.error && G[g].out.sub.pub) pubg[g] = 1;
    for (int g = 0; g < ng; ++g) {
        const GroupWork& w = G[g];
        if (w.err || dropped(g) || w.out.error || !w.out.sub.pub) continue;
        if (w.absorbed && w.host >= 0 && w.host < ng && pubg[w.host]) continue;
        const dec::Layer& d = w.out.sub;
        Inst I;
        I.how = d.how;
        I.kind = w.rec.stack ? "stack" : "single";
        I.member = d.member;
        I.k = d.k;
        I.full = d.k == 3;
        I.alias = d.alias;
        I.c_cam = Vec3(d.c_cam[0], d.c_cam[1], d.c_cam[2]);
        for (int i = 0; i < d.k; ++i) I.U_cam.emplace_back(d.U_cam(i, 0), d.U_cam(i, 1), d.U_cam(i, 2));
        I.lam = d.lam;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) I.Sc(i, j) = d.Sc(i, j);
        I.n_in = d.n_in;
        I.range = d.rng_est;
        I.group = g;
        out.push_back(I);
    }
    if (rows_json) {
        rows_json->clear();
        std::map<std::string, std::string> meta{{"flight", "null"}, {"exp", "null"}, {"frame", "null"}, {"t", "null"}, {"set", "null"}};
        for (const auto& kv : impl_->meta) meta[kv.first] = kv.second;
        auto layer = [](const dec::Layer& L) {
            if (!L.pub) return "{\"pub\": false, \"how\": " + jstr(L.how) + "}";
            std::string s = "{\"pub\": true, \"how\": " + jstr(L.how) + ", \"k\": " + std::to_string(L.k) + ", \"rng_est\": " + jnum(L.rng_est) +
                            ", \"psub\": " + jbool(L.psub) + ", \"H\": " + jstr(L.H) + ", \"s2\": " + jnum(L.s2) + ", \"n_in\": " +
                            std::to_string(L.n_in) + ", \"n_all\": " + std::to_string(L.n_all) + ", \"alias\": " + jbool(L.alias) +
                            ", \"cls\": " + jstr(L.cls) + ", \"member\": " + jstr(L.member) + ", \"popen\": " + (L.has_p ? jstrs(L.popen) : "null") +
                            ", \"pscore\": " + (L.has_p ? jnum(L.pscore) : "null") + ", \"pmargin\": " + (L.has_p ? jnum(L.pmargin) : "null") +
                            ", \"sig\": " + jvec(L.sig) + ", \"c_cam\": " + jvec(L.c_cam) + ", \"Sc\": " + jmat(L.Sc) + ", \"U_cam\": " + jmat(L.U_cam) +
                            ", \"lam\": " + jvec(L.lam) + ", \"R_cam\": " + jmat(L.R_cam) + ", \"t_cam\": " + jvec(L.t_cam) + "}";
            return s;
        };
        for (int g = 0; g < ng; ++g) {
            const GroupWork& w = G[g];
            if (w.err || dropped(g)) continue;
            const std::string src = jstr(impl_->set_name);
            if (w.out.error) {
                rows_json->push_back("{\"key\": " + sint(k) + ", \"group\": " + std::to_string(g) + ", \"matched\": false, \"error\": " + jstr(w.out.err) +
                                     ", \"src\": " + src + "}");
                continue;
            }
            std::string km = "null";
            if (w.has_kinfo) km = "{\"near\": " + jstr(w.near) + ", \"d\": " + jnum(w.kd) + ", \"X\": " + jvec(w.kX) + "}";
            std::string s = "{\"key\": " + sint(k) + ", \"group\": " + std::to_string(g) + ", \"gate\": null, \"unit\": null, \"kind\": " +
                            jstr(w.rec.stack ? "stack" : "single") + ", \"n\": " + std::to_string(w.rec.n_cells) + ", \"flight\": " + meta["flight"] +
                            ", \"exp\": " + meta["exp"] + ", \"frame\": " + meta["frame"] + ", \"t\": " + meta["t"] + ", \"real\": " + jbool(w.rec.real) +
                            ", \"set\": " + meta["set"] + ", \"matched\": false, \"geo\": null, \"frac\": null, \"raw\": null, \"kind_lab\": \"single\"" +
                            ", \"f3_mm\": false, \"kind_map\": " + km + ", \"absorbed\": " + jbool(w.absorbed) + ", \"host\": " +
                            (w.absorbed ? std::to_string(w.host) : std::string("null")) + ", \"base\": " + layer(w.out.base) + ", \"sub\": " +
                            layer(w.out.sub) + ", \"src\": " + src + "}";
            rows_json->push_back(s);
        }
    }
    tl.decide = ms_since(t) + ms_by + ms_rec;
    tl.total = ms_since(T0);
    tl.n_cut_late = cut.n_cut_late();
    if (dl.on) {                                   // aging: where this frame dropped a group, the next frame runs it before the others
        impl_->dropped_last.clear();
        for (int g = 0; g < ng; ++g)
            if (cut.dropped(g)) impl_->dropped_last.push_back({info[g].u, info[g].v, std::max(32.0, 0.5 * info[g].extent_px), static_cast<double>(info[g].age)});
    }
    if (dl.on) {                                   // the per-group record (gsc_stats deadline.frame_groups)
        std::vector<double> pub(ng, -1.0);
        for (const Inst& I : out)
            if (I.group >= 0 && I.group < ng) pub[I.group] = I.range;
        for (int i = 0; i < ng; ++i) {
            const int g = cut.order(i);
            tl.cut_groups.push_back({static_cast<float>(i), static_cast<float>(info[g].r_ext_m), static_cast<float>(info[g].extent_px),
                                     static_cast<float>(info[g].cells), static_cast<float>(info[g].d_vote_m),
                                     static_cast<float>(cut.dropped(g) ? (i >= cut.n_admit() ? 1 : 2) : (cut.is_protected(g) ? 3 : (info[g].age > 0 ? 4 : 0))),
                                     static_cast<float>(pub[g]), static_cast<float>(G[g].ms_s1)});
        }
    }
    impl_->wave_ms = cut.next_wave_ms(impl_->wave_ms, tl.total - tl.prep);
    if (tm) *tm = tl;
    return out;
}

}  // namespace gsc
