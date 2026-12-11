// dcc_cpu.cpp -- see dcc_cpu.hpp.
#include "dcc_cpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace gnet {

namespace {

struct Rec {
    std::vector<int> dims;
    std::vector<float> v;
};

uint32_t rd_u32(std::ifstream& f, const std::string& path) {
    unsigned char b[4];
    if (!f.read(reinterpret_cast<char*>(b), 4)) throw std::runtime_error("dcc weights " + path + ": truncated");
    return static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 8) | (static_cast<uint32_t>(b[2]) << 16) |
           (static_cast<uint32_t>(b[3]) << 24);
}

// (out x in) row-major -> (in x out)
std::vector<float> transposed(const Rec& r) {
    const int O = r.dims[0], I = r.dims[1];
    std::vector<float> t(static_cast<size_t>(O) * I);
    for (int o = 0; o < O; ++o)
        for (int i = 0; i < I; ++i) t[static_cast<size_t>(i) * O + o] = r.v[static_cast<size_t>(o) * I + i];
    return t;
}

// 4-wide float vectors (GCC / Clang vector extensions: SSE on x86-64, NEON on aarch64, no intrinsics)
typedef float v4f __attribute__((vector_size(16)));
typedef int32_t v4i __attribute__((vector_size(16)));
inline v4f ld4(const float* p) {
    v4f v;
    std::memcpy(&v, p, 16);
    return v;
}
inline void st4(float* p, v4f v) { std::memcpy(p, &v, 16); }

// Y (R x O) = X (R x I) M (I x O) [+ bcol (O)] [+ brow (R)], O a multiple of 8 (checked at load): blocks of RN rows x 8 outputs
// accumulated in registers over i (one load of M's 8 a step serves RN rows), so neither Y nor M is reloaded inside the loop
template <int RN>
void block(const float* X, int I, const float* M, int O, int o0, const float* bcol, const float* brow, float* Y) {
    v4f acc[RN][2];
    for (int r = 0; r < RN; ++r) {
        const float br = brow ? brow[r] : 0.0f;
        for (int h = 0; h < 2; ++h) {
            v4f b = {br, br, br, br};
            if (bcol) b += ld4(bcol + o0 + 4 * h);
            acc[r][h] = b;
        }
    }
    for (int i = 0; i < I; ++i) {
        const float* m = M + static_cast<size_t>(i) * O + o0;
        const v4f m0 = ld4(m), m1 = ld4(m + 4);
        for (int r = 0; r < RN; ++r) {
            const float x = X[static_cast<size_t>(r) * I + i];
            const v4f xv = {x, x, x, x};
            acc[r][0] += xv * m0;
            acc[r][1] += xv * m1;
        }
    }
    for (int r = 0; r < RN; ++r) {
        st4(Y + static_cast<size_t>(r) * O + o0, acc[r][0]);
        st4(Y + static_cast<size_t>(r) * O + o0 + 4, acc[r][1]);
    }
}

// the 8-output slices outermost: a slice of M (I x 8) stays in L1 while every row block reads it, so M is read once a call
void matmul(const float* X, int R, int I, const float* M, int O, const float* bcol, const float* brow, float* Y) {
    for (int o0 = 0; o0 < O; o0 += 8) {
        for (int r0 = 0; r0 < R; r0 += 4) {
            const int rn = std::min(4, R - r0);
            const float* x = X + static_cast<size_t>(r0) * I;
            float* y = Y + static_cast<size_t>(r0) * O;
            const float* br = brow ? brow + r0 : nullptr;
            switch (rn) {
            case 4: block<4>(x, I, M, O, o0, bcol, br, y); break;
            case 3: block<3>(x, I, M, O, o0, bcol, br, y); break;
            case 2: block<2>(x, I, M, O, o0, bcol, br, y); break;
            default: block<1>(x, I, M, O, o0, bcol, br, y); break;
            }
        }
    }
}

// e^x, 4 at a time: Cephes' expf (the argument clamped to [-87, 88], range reduction by ln 2 in two parts, a degree-6 polynomial,
// 2^n from the exponent bits), within a few ulp of std::exp
inline v4f exp4(v4f x) {
    const v4f lo = {-87.0f, -87.0f, -87.0f, -87.0f}, hi = {88.0f, 88.0f, 88.0f, 88.0f};
    x = x < lo ? lo : x;
    x = x > hi ? hi : x;
    const v4f t = x * 1.44269504088896341f;
    const v4f half = t >= 0.0f ? v4f{0.5f, 0.5f, 0.5f, 0.5f} : v4f{-0.5f, -0.5f, -0.5f, -0.5f};
    const v4i k = __builtin_convertvector(t + half, v4i);
    const v4f kf = __builtin_convertvector(k, v4f);
    const v4f r = (x - kf * 0.693359375f) - kf * -2.12194440e-4f;
    v4f p = r * 1.9875691500e-4f + 1.3981999507e-3f;
    p = p * r + 8.3334519073e-3f;
    p = p * r + 4.1665795894e-2f;
    p = p * r + 1.6666665459e-1f;
    p = p * r + 5.0000001201e-1f;
    p = p * r * r + r + 1.0f;
    const v4i bits = (k + 127) << 23;
    v4f sc;
    std::memcpy(&sc, &bits, 16);
    return p * sc;
}

// y[i] = f(x[i]) for n a multiple of 4
inline void silu_inplace(float* x, size_t n) {
    for (size_t i = 0; i < n; i += 4) {
        const v4f z = ld4(x + i);
        st4(x + i, z / (1.0f + exp4(-z)));
    }
}

}  // namespace

struct DccCpu::Scratch {
    std::vector<float> kf, xn, uv, kv, x2, out, A, AT, Bq, Kq, spe, heat, bins;
    std::vector<double> c, s, cd, sd, pos, rem;
    std::vector<float> cf, sf;
};

DccCpu::DccCpu(const std::string& path) : path_(path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("dcc weights " + path + ": cannot open (the .dcc beside the engine: export_head_size.py --dcc-cpu, "
                                     "onboard/net_engine.py build copies it)");
    char magic[8];
    if (!f.read(magic, 8) || std::memcmp(magic, "AIGPDCC1", 8) != 0) throw std::runtime_error("dcc weights " + path + ": not an AIGPDCC1 file");
    if (rd_u32(f, path) != 1) throw std::runtime_error("dcc weights " + path + ": version is not 1");
    const uint32_t n = rd_u32(f, path);
    std::map<std::string, Rec> T;
    for (uint32_t r = 0; r < n; ++r) {
        const uint32_t kind = rd_u32(f, path), nl = rd_u32(f, path);
        if (nl > 256) throw std::runtime_error("dcc weights " + path + ": a record name of " + std::to_string(nl) + " bytes");
        std::string name(nl, '\0');
        if (!f.read(&name[0], nl)) throw std::runtime_error("dcc weights " + path + ": truncated");
        if (kind == 1) {
            const uint32_t sl = rd_u32(f, path);
            if (sl > (1u << 20)) throw std::runtime_error("dcc weights " + path + ": string " + name + " too long");
            std::string s(sl, '\0');
            if (sl && !f.read(&s[0], sl)) throw std::runtime_error("dcc weights " + path + ": truncated");
            meta_[name] = s;
        } else if (kind == 0) {
            Rec t;
            const uint32_t nd = rd_u32(f, path);
            if (nd > 4) throw std::runtime_error("dcc weights " + path + ": tensor " + name + " of rank " + std::to_string(nd));
            size_t cnt = 1;
            for (uint32_t d = 0; d < nd; ++d) {
                t.dims.push_back(static_cast<int>(rd_u32(f, path)));
                cnt *= static_cast<size_t>(t.dims.back());
            }
            if (cnt > (64u << 20)) throw std::runtime_error("dcc weights " + path + ": tensor " + name + " too large");
            t.v.resize(cnt);
            if (cnt && !f.read(reinterpret_cast<char*>(t.v.data()), static_cast<std::streamsize>(cnt * 4)))
                throw std::runtime_error("dcc weights " + path + ": truncated in " + name);
            T[name] = std::move(t);
        } else {
            throw std::runtime_error("dcc weights " + path + ": record kind " + std::to_string(kind));
        }
    }
    auto need = [&](const char* k, int rank) -> const Rec& {
        auto it = T.find(k);
        if (it == T.end()) throw std::runtime_error("dcc weights " + path + ": no tensor " + k);
        if (static_cast<int>(it->second.dims.size()) != rank)
            throw std::runtime_error("dcc weights " + path + ": " + k + " has rank " + std::to_string(it->second.dims.size()));
        return it->second;
    };
    auto scalar = [&](const char* k) { const Rec& r = need(k, 1); if (r.v.size() != 1) throw std::runtime_error("dcc weights " + path + ": " + k + " is not a scalar"); return r.v[0]; };
    auto fail = [&](const std::string& why) { throw std::runtime_error("dcc weights " + path + ": " + why); };
    const Rec& p2k = need("p2k_w", 2);
    const Rec& bq = need("beta_q", 2);
    K_ = bq.dims[0];
    S_ = bq.dims[1];
    P_ = p2k.dims[1];
    if (K_ <= 0 || p2k.dims[0] % K_) fail("p2k_w rows are not a multiple of the keypoints");
    C_ = p2k.dims[0] / K_;
    const Rec& uv = need("uv_w", 2);
    if (uv.dims[1] != C_ || (uv.dims[0] - S_) <= 0 || (uv.dims[0] - S_) % 2) fail("uv_w is not (2e + s, C)");
    E_ = (uv.dims[0] - S_) / 2;
    const Rec& o = need("o_w", 2);
    if (o.dims[0] != C_ || o.dims[1] != E_) fail("o_w is not (C, e)");
    const Rec& xw = need("x_fc_w", 2);
    const Rec& yw = need("y_fc_w", 2);
    if (xw.dims[0] != C_ || yw.dims[0] != C_ || xw.dims[1] != yw.dims[1]) fail("x_fc_w / y_fc_w are not (C, Cs)");
    CS_ = xw.dims[1];
    dim_t_ = need("dim_t", 1).v;
    if (static_cast<int>(dim_t_.size()) * 2 != CS_) fail("dim_t is not Cs / 2");
    for (float t : dim_t_) inv_dim_t_.push_back(1.0 / static_cast<double>(t));
    for (double t : inv_dim_t_) inv_dim_t_f_.push_back(static_cast<float>(t));
    xbins_ = need("x_bins", 1).v;
    ybins_ = need("y_bins", 1).v;
    JX_ = static_cast<int>(xbins_.size());
    JY_ = static_cast<int>(ybins_.size());
    if (JX_ < 2 || JY_ < 2) fail("fewer than 2 bins");
    const Rec& pr = need("priors", 2);
    if (pr.dims[1] != 2) fail("priors are not (N, 2)");
    N_ = pr.dims[0];
    priors_ = pr.v;
    p2kT_ = transposed(p2k);
    p2k_b_ = need("p2k_b", 1).v;
    uvT_ = transposed(uv);
    if (T.count("uv_b")) uv_b_ = need("uv_b", 1).v;
    oT_ = transposed(o);
    if (T.count("o_b")) o_b_ = need("o_b", 1).v;
    res_ = T.count("res_scale") > 0;
    if (res_) res_scale_ = need("res_scale", 1).v;
    gq_ = need("gamma_q", 1).v;
    gk_ = need("gamma_k", 1).v;
    bq_ = bq.v;
    bk_ = need("beta_k", 2).v;
    // x_hm = x' . (W spe + b) = (x' W) . spe + x' . b: W (C x Cs) as stored is already the (in = C) x (out = Cs) operand
    xw_ = xw.v;
    xb_ = need("x_fc_b", 1).v;
    yw_ = yw.v;
    yb_ = need("y_fc_b", 1).v;
    ln_g_ = scalar("ln_g");
    ln_scale_ = scalar("ln_scale");
    ln_eps_ = scalar("ln_eps");
    sqrt_s_ = scalar("sqrt_s");
    sm_eps_ = scalar("softmax_eps");
    pad_ = scalar("bbox_padding");
    clamp_ = scalar("hm_clamp");
    const std::string act = meta("act");
    if (act != "SiLU" && act != "ReLU") fail("act '" + act + "' is not SiLU or ReLU");
    silu_ = act == "SiLU";
    if (static_cast<int>(p2k_b_.size()) != K_ * C_ || static_cast<int>(gq_.size()) != S_ || static_cast<int>(gk_.size()) != S_ ||
        static_cast<int>(bk_.size()) != K_ * S_ || static_cast<int>(xb_.size()) != C_ || static_cast<int>(yb_.size()) != C_ ||
        (!uv_b_.empty() && static_cast<int>(uv_b_.size()) != 2 * E_ + S_) || (!o_b_.empty() && static_cast<int>(o_b_.size()) != C_) ||
        (res_ && static_cast<int>(res_scale_.size()) != C_))
        fail("a bias / scale has the wrong length");
    if (K_ > 16 || K_ % 8 || C_ % 8 || E_ % 8 || S_ % 8 || CS_ % 8) fail("the shapes are not the ones the kernels take (K <= 16, every width a multiple of 8)");
    set_threads(1);
}

DccCpu::~DccCpu() { set_threads(1); }

std::string DccCpu::meta(const std::string& key) const {
    auto it = meta_.find(key);
    return it == meta_.end() ? std::string() : it->second;
}

void DccCpu::set_threads(int t) {
    t = std::max(1, std::min(t, 16));
    if (!helpers_.empty()) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        go_.notify_all();
        for (auto& h : helpers_) h.join();
        helpers_.clear();
        stop_ = false;
    }
    scratch_.clear();
    for (int i = 0; i < t; ++i) {
        std::unique_ptr<Scratch> s(new Scratch);
        const int J = std::max(JX_, JY_);
        const size_t R = static_cast<size_t>(kBatch) * K_;
        s->kf.resize(R * C_);
        s->xn.resize(R * C_);
        s->uv.resize(R * (2 * E_ + S_));
        s->kv.resize(R * E_);
        s->x2.resize(R * E_);
        s->out.resize(R * C_);
        s->A.resize(R * CS_);
        s->AT.resize(static_cast<size_t>(K_) * CS_);
        s->Bq.resize(R * S_);
        s->Kq.resize(R * S_);
        s->spe.resize(static_cast<size_t>(CS_) * J);
        s->heat.resize(static_cast<size_t>(K_) * J);
        s->bins.resize(static_cast<size_t>(J));
        s->pos.resize(static_cast<size_t>(J));
        s->rem.resize(static_cast<size_t>(J));
        s->cf.resize(CS_ / 2);
        s->sf.resize(CS_ / 2);
        s->c.resize(CS_ / 2);
        s->s.resize(CS_ / 2);
        s->cd.resize(CS_ / 2);
        s->sd.resize(CS_ / 2);
        scratch_.push_back(std::move(s));
    }
    for (int i = 1; i < t; ++i) helpers_.emplace_back(&DccCpu::helper, this, i);
}

void DccCpu::chunk(int t, Scratch& s) {
    const int i0 = t * per_, i1 = std::min(n_, i0 + per_);
    for (int i = i0; i < i1; i += kBatch)
        batch(std::min(kBatch, i1 - i), pose_ + static_cast<size_t>(i) * P_, box_ + 4 * static_cast<size_t>(i), anchor_ + i,
              out_ + static_cast<size_t>(i) * 2 * K_, s);
}

void DccCpu::helper(int slot) {
    unsigned long seen = 0;
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(mu_);
            go_.wait(lk, [&] { return stop_ || gen_ != seen; });
            if (stop_) return;
            seen = gen_;
        }
        for (;;) {
            int t;
            {
                std::lock_guard<std::mutex> lk(mu_);
                t = next_ < tasks_ ? next_++ : -1;
            }
            if (t < 0) break;
            chunk(t, *scratch_[static_cast<size_t>(slot)]);
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            --busy_;
        }
        done_.notify_one();
    }
}

void DccCpu::run(int n, const float* pose, const float* box, const int* anchor, float* kpts) {
    for (int i = 0; i < n; ++i)
        if (anchor[i] < 0 || anchor[i] >= N_)
            throw std::out_of_range("dcc: anchor " + std::to_string(anchor[i]) + " outside the " + std::to_string(N_) + " priors");
    if (n <= 0) return;
    const int T = threads();
    pose_ = pose, box_ = box, anchor_ = anchor, out_ = kpts, n_ = n;
    if (T == 1 || n == 1) {
        per_ = n;
        chunk(0, *scratch_[0]);
        return;
    }
    // the instances in T contiguous chunks (at most one more instance in a chunk than in another), the caller taking chunks too
    per_ = (n + T - 1) / T;
    {
        std::lock_guard<std::mutex> lk(mu_);
        tasks_ = (n + per_ - 1) / per_, next_ = 0, busy_ = static_cast<int>(helpers_.size());
        ++gen_;
    }
    go_.notify_all();
    for (;;) {
        int t;
        {
            std::lock_guard<std::mutex> lk(mu_);
            t = next_ < tasks_ ? next_++ : -1;
        }
        if (t < 0) break;
        chunk(t, *scratch_[0]);
    }
    std::unique_lock<std::mutex> lk(mu_);
    done_.wait(lk, [&] { return busy_ == 0; });
}

// n <= kBatch instances together: the products that share weights (pose_to_kpts, the GAU's uv and o, the bin encodings' x' W) take
// all n * K rows in one pass over the weights; the GAU's attention and the bins are per instance
void DccCpu::batch(int n, const float* pose, const float* box, const int* anchor, float* kpts, Scratch& s) const {
    const int K = K_, C = C_, E = E_, S = S_, U = 2 * E_ + S_, CS = CS_, H = CS_ / 2, R = n * K_;
    // 1. pose_to_kpts (the BN folded in at export): n x (K C) = R x C
    matmul(pose, n, P_, p2kT_.data(), K * C, p2k_b_.data(), nullptr, s.kf.data());
    // 2. the GAU (its switch_to_deploy _forward), then the shortcut
    for (int r = 0; r < R; ++r) {
        const float* x = &s.kf[static_cast<size_t>(r) * C];
        float ss = 0.0f;
        for (int c = 0; c < C; ++c) ss += x[c] * x[c];
        const float nrm = std::max(std::sqrt(ss) * ln_scale_, ln_eps_);
        float* y = &s.xn[static_cast<size_t>(r) * C];
        for (int c = 0; c < C; ++c) y[c] = x[c] / nrm * ln_g_;
    }
    matmul(s.xn.data(), R, C, uvT_.data(), U, uv_b_.empty() ? nullptr : uv_b_.data(), nullptr, s.uv.data());
    const size_t nuv = static_cast<size_t>(R) * U;
    if (silu_) silu_inplace(s.uv.data(), nuv);
    else
        for (size_t i = 0; i < nuv; ++i) s.uv[i] = std::max(s.uv[i], 0.0f);
    for (int r = 0; r < R; ++r) {
        const float* base = &s.uv[static_cast<size_t>(r) * U + 2 * E];
        const size_t kb = static_cast<size_t>(r % K) * S;
        float* q = &s.Bq[static_cast<size_t>(r) * S];
        float* kk = &s.Kq[static_cast<size_t>(r) * S];
        for (int j = 0; j < S; ++j) {
            q[j] = base[j] * gq_[j] + bq_[kb + j];
            kk[j] = base[j] * gk_[j] + bk_[kb + j];
        }
    }
    for (int i = 0; i < n; ++i) {
        const size_t r0 = static_cast<size_t>(i) * K;
        float ker[16 * 16];
        for (int a = 0; a < K; ++a)
            for (int b = 0; b < K; ++b) {
                const float* q = &s.Bq[(r0 + a) * S];
                const float* kk = &s.Kq[(r0 + b) * S];
                float d = 0.0f;
                for (int j = 0; j < S; ++j) d += q[j] * kk[j];
                const float rr = std::max(d / sqrt_s_, 0.0f);
                ker[a * K + b] = rr * rr;
            }
        for (int a = 0; a < K; ++a) {
            float* y = &s.kv[(r0 + a) * E];
            std::fill(y, y + E, 0.0f);
            for (int b = 0; b < K; ++b) {
                const float w = ker[a * K + b];
                const float* v = &s.uv[(r0 + b) * U + E];
                for (int e = 0; e < E; ++e) y[e] += w * v[e];
            }
            const float* u = &s.uv[(r0 + a) * U];
            float* z = &s.x2[(r0 + a) * E];
            for (int e = 0; e < E; ++e) z[e] = u[e] * y[e];
        }
    }
    matmul(s.x2.data(), R, E, oT_.data(), C, o_b_.empty() ? nullptr : o_b_.data(), nullptr, s.out.data());
    if (res_)
        for (int r = 0; r < R; ++r)
            for (int c = 0; c < C; ++c) s.out[static_cast<size_t>(r) * C + c] += s.kf[static_cast<size_t>(r) * C + c] * res_scale_[c];
    for (int axis = 0; axis < 2; ++axis) {
        // 3. x' W (R x Cs) for every instance at once, and x' . b
        const std::vector<float>& W = axis == 0 ? xw_ : yw_;
        const std::vector<float>& bb = axis == 0 ? xb_ : yb_;
        matmul(s.out.data(), R, C, W.data(), CS, nullptr, nullptr, s.A.data());
        const std::vector<float>& bins0 = axis == 0 ? xbins_ : ybins_;
        const int J = axis == 0 ? JX_ : JY_;
        for (int i = 0; i < n; ++i) {
            const size_t r0 = static_cast<size_t>(i) * K;
            const float* bx = box + 4 * static_cast<size_t>(i);
            const float g = priors_[2 * static_cast<size_t>(anchor[i]) + axis];
            // 4. the bins, as the deploy forward_test: scale = (x2 - x1 | y2 - y1) * padding, centre - prior, bin_j = b_j * scale + centre
            // (in double here; b_j the graph's float32 linspace, which is NOT linear in j to the last bit: up to 7.5e-5 off a straight
            // line, i.e. 0.04 px at a 560 px scale)
            const double lo = bx[axis], hi = bx[axis + 2];
            const double scale = (hi - lo) * static_cast<double>(pad_);
            const double centre = (hi + lo) * 0.5 - g;
            double* pos = s.pos.data();
            for (int j = 0; j < J; ++j) {
                pos[j] = bins0[j] * scale + centre;
                s.bins[j] = static_cast<float>(pos[j]);
            }
            // 5. spe (J x Cs) = cos / sin of bin_j / dim_t, in double: bin_j = L_j + e_j with L_j = bin_0 + j (bin_{J-1} - bin_0) / (J - 1)
            // (an angle-addition recurrence: one sincos a channel for the start and one for the step) and e_j the small remainder
            // (cos / sin of e_j / dim_t by their Taylor series to the 5th power, error < 2e-9 up to 0.1 rad), then rotated by it. A box
            // so large that some |e_j| / dim_t passes 0.1 rad (a scale past ~1300 px) takes std::cos / std::sin for every entry instead
            const double step = (pos[J - 1] - pos[0]) / (J - 1);
            double* rem = s.rem.data();
            double rmax = 0.0;
            for (int j = 0; j < J; ++j) {
                rem[j] = pos[j] - (pos[0] + j * step);
                rmax = std::max(rmax, std::fabs(rem[j]));
            }
            float* sp = s.spe.data();
            const double imax = *std::max_element(inv_dim_t_.begin(), inv_dim_t_.end());
            if (!(rmax * imax <= 0.1)) {
                for (int j = 0; j < J; ++j)
                    for (int d = 0; d < H; ++d) {
                        const double a = pos[j] * inv_dim_t_[d];
                        sp[static_cast<size_t>(j) * CS + d] = static_cast<float>(std::cos(a));
                        sp[static_cast<size_t>(j) * CS + H + d] = static_cast<float>(std::sin(a));
                    }
            } else {
                double* c = s.c.data();
                double* sn = s.s.data();
                double* cd = s.cd.data();
                double* sd = s.sd.data();
                for (int d = 0; d < H; ++d) {
                    const double a0 = pos[0] * inv_dim_t_[d], da = step * inv_dim_t_[d];
                    c[d] = std::cos(a0), sn[d] = std::sin(a0), cd[d] = std::cos(da), sd[d] = std::sin(da);
                }
                // the recurrence in double (it accumulates over j), the small rotation in float (it does not; the result is float)
                const float* idt = inv_dim_t_f_.data();
                float* cf = s.cf.data();
                float* sf = s.sf.data();
                for (int j = 0; j < J; ++j) {
                    for (int d = 0; d < H; ++d) {
                        cf[d] = static_cast<float>(c[d]);
                        sf[d] = static_cast<float>(sn[d]);
                        const double c2 = c[d] * cd[d] - sn[d] * sd[d];
                        sn[d] = sn[d] * cd[d] + c[d] * sd[d];
                        c[d] = c2;
                    }
                    float* row = sp + static_cast<size_t>(j) * CS;
                    const float rj = static_cast<float>(rem[j]);
                    for (int d = 0; d < H; ++d) {
                        const float e = rj * idt[d], e2 = e * e;
                        const float ce = 1.0f - e2 * (0.5f - e2 * (1.0f / 24.0f));
                        const float se = e * (1.0f - e2 * (1.0f / 6.0f - e2 * (1.0f / 120.0f)));
                        row[d] = cf[d] * ce - sf[d] * se;
                        row[H + d] = sf[d] * ce + cf[d] * se;
                    }
                }
            }
            // 6. heat^T (J x K) = spe (x' W)^T + x' . b
            for (int k = 0; k < K; ++k)
                for (int d = 0; d < CS; ++d) s.AT[static_cast<size_t>(d) * K + k] = s.A[(r0 + k) * CS + d];
            float cb[16];
            for (int k = 0; k < K; ++k) {
                const float* x = &s.out[(r0 + k) * C];
                float acc = 0.0f;
                for (int cc = 0; cc < C; ++cc) acc += x[cc] * bb[cc];
                cb[k] = acc;
            }
            matmul(sp, J, CS, s.AT.data(), K, cb, nullptr, s.heat.data());
            // 7. clamp, softmax (+ eps), the expectation over the bins, + the prior; K a multiple of 4 (each heat row K wide)
            float* hm = s.heat.data();
            v4f mx[4];
            const v4f cl = {clamp_, clamp_, clamp_, clamp_}, ncl = -cl;
            for (int q = 0; q < K / 4; ++q) mx[q] = ncl;
            for (int j = 0; j < J; ++j)
                for (int q = 0; q < K / 4; ++q) {
                    v4f h = ld4(hm + static_cast<size_t>(j) * K + 4 * q);
                    h = h < ncl ? ncl : h;
                    h = h > cl ? cl : h;
                    mx[q] = h > mx[q] ? h : mx[q];
                    st4(hm + static_cast<size_t>(j) * K + 4 * q, h);
                }
            for (int j = 0; j < J; ++j)
                for (int q = 0; q < K / 4; ++q) {
                    float* h = hm + static_cast<size_t>(j) * K + 4 * q;
                    st4(h, exp4(ld4(h) - mx[q]));
                }
            double sum[16] = {}, acc[16] = {};
            for (int j = 0; j < J; ++j) {
                const double bj = s.bins[j];
                const float* h = hm + static_cast<size_t>(j) * K;
                for (int k = 0; k < K; ++k) {
                    sum[k] += h[k];
                    acc[k] += h[k] * bj;
                }
            }
            float* kp = kpts + static_cast<size_t>(i) * 2 * K;
            for (int k = 0; k < K; ++k) kp[2 * k + axis] = static_cast<float>(acc[k] / (sum[k] + sm_eps_)) + g;
        }
    }
}

}  // namespace gnet
