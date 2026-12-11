// np_random.hpp -- numpy's np.random.default_rng(seed) in C++, draw for draw: SeedSequence -> PCG64 (XSL-RR 128/64), the bounded
// integers (Lemire, 32-bit draws buffered in the bit generator as numpy's pcg64_next32), Generator.integers / choice / permutation.
// The GSC chain seeds every random draw (gsc_eval.seed: md5 of the key and the group); with these the C++ chain draws the SAME
// subsamples and RANSAC 4-tuples as the Python, so its rows are the frozen chain's rows. Checked against numpy itself
// (test_gsc_native.py: np_rng_* bindings vs np.random.default_rng, numpy 1.21 and 1.26 draw the same).
//
// numpy sources (numpy/random): bit_generator.pyx (SeedSequence: hashmix / mix, pool_size 4, generate_state), _pcg64.pyx +
// src/pcg64/pcg64.h (pcg64_set_seed, pcg64_next64 / next32), src/distributions/distributions.c (random_bounded_uint64,
// buffered_bounded_lemire_uint32, bounded_lemire_uint64, random_interval), _generator.pyx (choice: tail shuffle when
// pop > 10000 and size > pop // 50, else Floyd's algorithm + shuffle; _shuffle_int; shuffle / permutation of a 1-d array: _shuffle_raw
// with random_interval).
#pragma once

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace gsc {
namespace npr {

typedef unsigned __int128 u128;

// ------------------------------------------------------------------------------------------------ SeedSequence (entropy < 2^64)
inline std::vector<uint32_t> seed_state(uint64_t entropy, int n_words32) {
    const uint32_t INIT_A = 0x43b0d7e5u, MULT_A = 0x931e8875u, INIT_B = 0x8b51f9ddu, MULT_B = 0x58f38dedu;
    const uint32_t MIX_MULT_L = 0xca01f9ddu, MIX_MULT_R = 0x4973f715u;
    const int XSHIFT = 16, POOL = 4;
    std::vector<uint32_t> ent;                      // _coerce_to_uint32_array: little-endian 32-bit words, 0 -> [0]
    if (entropy == 0) ent.push_back(0);
    while (entropy) { ent.push_back(static_cast<uint32_t>(entropy & 0xffffffffu)); entropy >>= 32; }
    uint32_t hc = INIT_A;
    auto hashmix = [&](uint32_t v) { v ^= hc; hc *= MULT_A; v *= hc; v ^= v >> XSHIFT; return v; };
    auto mix = [&](uint32_t x, uint32_t y) { uint32_t r = MIX_MULT_L * x - MIX_MULT_R * y; r ^= r >> XSHIFT; return r; };
    uint32_t pool[POOL];
    for (int i = 0; i < POOL; ++i) pool[i] = hashmix(i < static_cast<int>(ent.size()) ? ent[i] : 0u);
    for (int s = 0; s < POOL; ++s)
        for (int d = 0; d < POOL; ++d)
            if (s != d) pool[d] = mix(pool[d], hashmix(pool[s]));
    for (int s = POOL; s < static_cast<int>(ent.size()); ++s)
        for (int d = 0; d < POOL; ++d) pool[d] = mix(pool[d], hashmix(ent[s]));
    std::vector<uint32_t> out(n_words32);
    uint32_t hb = INIT_B;
    for (int i = 0; i < n_words32; ++i) {
        uint32_t v = pool[i % POOL];
        v ^= hb;
        hb *= MULT_B;
        v *= hb;
        v ^= v >> XSHIFT;
        out[i] = v;
    }
    return out;
}

// ------------------------------------------------------------------------------------------------ PCG64 + Generator
class Generator {
public:
    explicit Generator(uint64_t seed) {
        const std::vector<uint32_t> w = seed_state(seed, 8);          // generate_state(4, uint64): pairs of words, little-endian
        uint64_t v[4];
        for (int i = 0; i < 4; ++i) v[i] = static_cast<uint64_t>(w[2 * i]) | (static_cast<uint64_t>(w[2 * i + 1]) << 32);
        const u128 s = (static_cast<u128>(v[0]) << 64) | v[1];
        const u128 q = (static_cast<u128>(v[2]) << 64) | v[3];
        state_ = 0;
        inc_ = (q << 1) | 1u;
        step();
        state_ += s;
        step();
    }

    uint64_t next64() {
        step();
        const uint64_t hi = static_cast<uint64_t>(state_ >> 64), lo = static_cast<uint64_t>(state_);
        const unsigned rot = static_cast<unsigned>(state_ >> 122);
        const uint64_t x = hi ^ lo;
        return (x >> rot) | (x << ((64u - rot) & 63u));
    }
    uint32_t next32() {
        if (has32_) { has32_ = false; return u32_; }
        const uint64_t n = next64();
        has32_ = true;
        u32_ = static_cast<uint32_t>(n >> 32);
        return static_cast<uint32_t>(n & 0xffffffffu);
    }

    // distributions.c random_bounded_uint64(off 0, rng, use_masked false): an integer in [0, rng]
    uint64_t bounded(uint64_t rng) {
        if (rng == 0) return 0;
        if (rng <= 0xffffffffull) {
            if (rng == 0xffffffffull) return next32();
            const uint32_t r = static_cast<uint32_t>(rng), rx = r + 1u;
            uint64_t m = static_cast<uint64_t>(next32()) * rx;
            uint32_t left = static_cast<uint32_t>(m & 0xffffffffu);
            if (left < rx) {
                const uint32_t thr = (0xffffffffu - r) % rx;
                while (left < thr) {
                    m = static_cast<uint64_t>(next32()) * rx;
                    left = static_cast<uint32_t>(m & 0xffffffffu);
                }
            }
            return m >> 32;
        }
        if (rng == ~0ull) return next64();
        const uint64_t rx = rng + 1;
        u128 m = static_cast<u128>(next64()) * rx;
        uint64_t left = static_cast<uint64_t>(m);
        if (left < rx) {
            const uint64_t thr = (~0ull - rng) % rx;
            while (left < thr) {
                m = static_cast<u128>(next64()) * rx;
                left = static_cast<uint64_t>(m);
            }
        }
        return static_cast<uint64_t>(m >> 64);
    }

    // distributions.c random_interval(max): masked rejection
    uint64_t interval(uint64_t max) {
        if (max == 0) return 0;
        uint64_t mask = max;
        mask |= mask >> 1; mask |= mask >> 2; mask |= mask >> 4; mask |= mask >> 8; mask |= mask >> 16; mask |= mask >> 32;
        uint64_t v;
        if (max <= 0xffffffffull) {
            while ((v = (next32() & mask)) > max) {}
        } else {
            while ((v = (next64() & mask)) > max) {}
        }
        return v;
    }

    // Generator.integers(0, n) / choice(a) (replace, no p, size None): one bounded draw
    int64_t below(int64_t n) {
        if (n <= 0) throw std::runtime_error("ValueError: a cannot be empty unless no samples are taken");
        return static_cast<int64_t>(bounded(static_cast<uint64_t>(n - 1)));
    }

    // Generator.permutation(a) of a 1-d array: a copy, shuffled by _shuffle_raw (random_interval)
    template <class T>
    std::vector<T> permutation(const std::vector<T>& a) {
        std::vector<T> o = a;
        for (int64_t i = static_cast<int64_t>(o.size()) - 1; i >= 1; --i) {
            const int64_t j = static_cast<int64_t>(interval(static_cast<uint64_t>(i)));
            std::swap(o[i], o[j]);
        }
        return o;
    }

    // Generator.choice(pop_size, size, replace=False) (shuffle True): positions into the population, in numpy's order
    std::vector<int64_t> choice_idx(int64_t pop, int64_t size) {
        if (size > pop) throw std::runtime_error("ValueError: Cannot take a larger sample than population when replace is False");
        std::vector<int64_t> idx;
        if (size == 0) return idx;
        if (pop > 10000 && size > pop / 50) {                // tail shuffle (numpy: only for a large population)
            std::vector<int64_t> a(pop);
            for (int64_t q = 0; q < pop; ++q) a[q] = q;
            shuffle_int(a.data(), pop, std::max<int64_t>(pop - size, 1));
            idx.assign(a.begin() + (pop - size), a.end());
            return idx;
        }
        idx.resize(size);                                    // Floyd's algorithm, then shuffle
        uint64_t set_size = static_cast<uint64_t>(1.2 * static_cast<double>(size));
        uint64_t mask = gen_mask(set_size);
        set_size = 1 + mask;
        std::vector<uint64_t> hs(set_size, ~0ull);
        for (int64_t j = pop - size; j < pop; ++j) {
            const uint64_t val = bounded(static_cast<uint64_t>(j));
            uint64_t loc = val & mask;
            while (hs[loc] != ~0ull && hs[loc] != val) loc = (loc + 1) & mask;
            if (hs[loc] == ~0ull) {
                hs[loc] = val;
                idx[j - pop + size] = static_cast<int64_t>(val);
            } else {
                loc = static_cast<uint64_t>(j) & mask;
                while (hs[loc] != ~0ull) loc = (loc + 1) & mask;
                hs[loc] = static_cast<uint64_t>(j);
                idx[j - pop + size] = j;
            }
        }
        shuffle_int(idx.data(), size, 1);
        return idx;
    }

    template <class T>
    std::vector<T> choice(const std::vector<T>& a, int64_t size) {
        const std::vector<int64_t> ix = choice_idx(static_cast<int64_t>(a.size()), size);
        std::vector<T> o(ix.size());
        for (size_t q = 0; q < ix.size(); ++q) o[q] = a[static_cast<size_t>(ix[q])];
        return o;
    }

private:
    void step() {
        const u128 MULT = (static_cast<u128>(0x2360ED051FC65DA4ull) << 64) | 0x4385DF649FCCF645ull;
        state_ = state_ * MULT + inc_;
    }
    static uint64_t gen_mask(uint64_t max) {
        uint64_t mask = max;
        mask |= mask >> 1; mask |= mask >> 2; mask |= mask >> 4; mask |= mask >> 8; mask |= mask >> 16; mask |= mask >> 32;
        return mask;
    }
    void shuffle_int(int64_t* d, int64_t n, int64_t first) {
        for (int64_t i = n - 1; i >= first; --i) {
            const int64_t j = static_cast<int64_t>(bounded(static_cast<uint64_t>(i)));
            std::swap(d[i], d[j]);
        }
    }
    u128 state_ = 0, inc_ = 0;
    bool has32_ = false;
    uint32_t u32_ = 0;
};

}  // namespace npr
}  // namespace gsc
