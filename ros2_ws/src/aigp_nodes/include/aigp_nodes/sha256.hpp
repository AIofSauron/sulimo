// sha256.hpp -- SHA-256 of a byte string or a file, header only (FIPS 180-4). The nodes hash what they load (an engine, a profile) so a
// run records the file it actually used, not the one the launch expected. No library, no environment.
#pragma once
#include <array>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>

namespace aigp {

class Sha256 {
   public:
    Sha256() { reset(); }
    void update(const void* data, size_t n) {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        len_ += n;
        while (n) {
            const size_t k = std::min(n, 64 - fill_);
            for (size_t i = 0; i < k; ++i) buf_[fill_ + i] = p[i];
            fill_ += k, p += k, n -= k;
            if (fill_ == 64) block(buf_), fill_ = 0;
        }
    }
    std::string hex() {
        const uint64_t bits = len_ * 8;
        const uint8_t one = 0x80, zero = 0;
        update(&one, 1);
        while (fill_ != 56) update(&zero, 1);
        uint8_t l[8];
        for (int i = 0; i < 8; ++i) l[i] = static_cast<uint8_t>(bits >> (56 - 8 * i));
        update(l, 8);
        char out[65];
        for (int i = 0; i < 8; ++i) std::snprintf(out + 8 * i, 9, "%08x", h_[i]);
        return std::string(out, 64);
    }

   private:
    void reset() {
        static const uint32_t iv[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
        for (int i = 0; i < 8; ++i) h_[i] = iv[i];
        len_ = 0, fill_ = 0;
    }
    static uint32_t rr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
    void block(const uint8_t* b) {
        static const uint32_t K[64] = {
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be,
            0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa,
            0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85,
            0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
            0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f,
            0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = (uint32_t(b[4 * i]) << 24) | (uint32_t(b[4 * i + 1]) << 16) | (uint32_t(b[4 * i + 2]) << 8) | uint32_t(b[4 * i + 3]);
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rr(w[i - 15], 7) ^ rr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rr(w[i - 2], 17) ^ rr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], bb = h_[1], c = h_[2], d = h_[3], e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t t1 = h + (rr(e, 6) ^ rr(e, 11) ^ rr(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i];
            const uint32_t t2 = (rr(a, 2) ^ rr(a, 13) ^ rr(a, 22)) + ((a & bb) ^ (a & c) ^ (bb & c));
            h = g, g = f, f = e, e = d + t1, d = c, c = bb, bb = a, a = t1 + t2;
        }
        h_[0] += a, h_[1] += bb, h_[2] += c, h_[3] += d, h_[4] += e, h_[5] += f, h_[6] += g, h_[7] += h;
    }
    uint32_t h_[8];
    uint64_t len_;
    uint8_t buf_[64];
    size_t fill_;
};

inline std::string sha256_bytes(const std::string& s) {
    Sha256 h;
    h.update(s.data(), s.size());
    return h.hex();
}

// "" when the file cannot be read
inline std::string sha256_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return "";
    Sha256 h;
    std::string buf(1 << 20, '\0');
    while (f) {
        f.read(&buf[0], static_cast<std::streamsize>(buf.size()));
        h.update(buf.data(), static_cast<size_t>(f.gcount()));
    }
    return h.hex();
}

// Launch check, WARN ONLY (Neel 2026-12-08: never rebuild an engine at launch): "" when the engine's sidecar (ENGINE.json, written at
// build time by onboard/net_engine.py and gsc_node) records the ONNX's sha256, else a warning naming both sha256s. The engine runs anyway.
inline std::string stale_engine_warning(const std::string& engine, const std::string& onnx) {
    const std::string want = sha256_file(onnx);
    std::ifstream f(engine + ".json");
    const std::string sc((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    const size_t k = sc.find("\"onnx_sha256\"");
    const size_t q = k == std::string::npos ? k : sc.find_first_of("\"n", sc.find(':', k) + 1);   // its value: a string, or null
    const std::string rec = (q == std::string::npos || sc[q] != '"') ? "none" : sc.substr(q + 1, sc.find('"', q + 1) - q - 1);
    if (want.empty() || rec == want) return "";
    return "WARNING: STALE ENGINE? " + engine + " was built from an ONNX with sha256 " + rec + ", but " + onnx + " is sha256 " + want +
           ". The EXISTING engine runs. Rebuild it in the pre-flight step (docs/runbooks/get-the-models.md section 4).";
}

}  // namespace aigp
