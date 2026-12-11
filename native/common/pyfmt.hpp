// pyfmt.hpp -- Python's text for numbers and strings, restated so the C++ port writes the same
// bytes the Python that flew 0185 wrote: the log's TEXT fields, events.txt, the event topic's
// details (which the regression baseline compares character for character). Header-only.
//
// Each helper names the Python it follows:
//   repr(x)                 float_repr (shortest round-trip digits, fixed for 1e-4 <= |x| < 1e16)
//   fixed(x, n)             f"{x:.nf}"   (correctly rounded, as glibc's printf is)
//   g(x), g(x, n)           f"{x:g}", f"{x:.ng}"
//   pct(x, n)               f"{x:.n%}"
//   repr_str(s)             repr of a str
//   json_str(s)             json.dumps(s) (ensure_ascii)
#pragma once

#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace pyfmt {

// repr(float): CPython float_repr -> PyOS_double_to_string(x, 'r', 0, Py_DTSF_ADD_DOT_0)
inline std::string repr(double x) {
    if (std::isnan(x)) return "nan";
    if (std::isinf(x)) return x > 0 ? "inf" : "-inf";
    char buf[64];
    auto r = std::to_chars(buf, buf + sizeof buf, x, std::chars_format::scientific);
    std::string s(buf, r.ptr);                    // [-]d[.ddd]e[+-]XX, the shortest that round-trips
    bool neg = !s.empty() && s[0] == '-';
    if (neg) s.erase(0, 1);
    size_t e = s.find('e');
    std::string digits;
    for (size_t i = 0; i < e; ++i)
        if (s[i] != '.') digits.push_back(s[i]);
    int exp10 = std::atoi(s.c_str() + e + 1);
    int decpt = exp10 + 1;                        // digits are 0.DIGITS x 10^decpt
    int nd = static_cast<int>(digits.size());
    std::string out;
    if (-4 < decpt && decpt <= 16) {
        if (decpt <= 0) {
            out = "0." + std::string(static_cast<size_t>(-decpt), '0') + digits;
        } else if (decpt >= nd) {
            out = digits + std::string(static_cast<size_t>(decpt - nd), '0') + ".0";
        } else {
            out = digits.substr(0, static_cast<size_t>(decpt)) + "." + digits.substr(static_cast<size_t>(decpt));
        }
    } else {
        out = digits.substr(0, 1);
        if (nd > 1) out += "." + digits.substr(1);
        char eb[16];
        std::snprintf(eb, sizeof eb, "e%c%02d", exp10 < 0 ? '-' : '+', std::abs(exp10));
        out += eb;
    }
    return neg ? "-" + out : out;
}

// f"{x:.nf}"
inline std::string fixed(double x, int n) {
    if (std::isnan(x)) return "nan";
    if (std::isinf(x)) return x > 0 ? "inf" : "-inf";
    char buf[400];
    int k = std::snprintf(buf, sizeof buf, "%.*f", n, x);
    return std::string(buf, static_cast<size_t>(k));
}

// f"{x:Wd.nf}" right-aligned in width w
inline std::string fixed_w(double x, int w, int n) {
    std::string s = fixed(x, n);
    if (static_cast<int>(s.size()) < w) s.insert(0, static_cast<size_t>(w) - s.size(), ' ');
    return s;
}

// f"{x:g}" (precision 6) and f"{x:.ng}": C's %g, which is Python's 'g' for a float
inline std::string g(double x, int n = 6) {
    if (std::isnan(x)) return "nan";
    if (std::isinf(x)) return x > 0 ? "inf" : "-inf";
    char buf[64];
    int k = std::snprintf(buf, sizeof buf, "%.*g", n, x);
    return std::string(buf, static_cast<size_t>(k));
}

// f"{x:+.nf}"
inline std::string fixed_plus(double x, int n) {
    std::string s = fixed(x, n);
    if (!s.empty() && s[0] != '-' && !std::isnan(x)) s.insert(0, 1, '+');
    return s;
}

// f"{x:.n%}"
inline std::string pct(double x, int n) { return fixed(x * 100.0, n) + "%"; }

// str(int)
inline std::string i(long long v) { return std::to_string(v); }

// str(bool)
inline const char* b(bool v) { return v ? "True" : "False"; }

// repr(str): single quotes unless the text has one and no double quote; \\, \n, \r, \t and
// the quote escaped; other control characters as \xNN. Non-ASCII printable text is kept.
inline std::string repr_str(const std::string& s) {
    bool has_sq = s.find('\'') != std::string::npos, has_dq = s.find('"') != std::string::npos;
    char q = (has_sq && !has_dq) ? '"' : '\'';
    std::string out(1, q);
    for (unsigned char c : s) {
        if (c == static_cast<unsigned char>(q) || c == '\\') {
            out.push_back('\\');
            out.push_back(static_cast<char>(c));
        } else if (c == '\n') {
            out += "\\n";
        } else if (c == '\r') {
            out += "\\r";
        } else if (c == '\t') {
            out += "\\t";
        } else if (c < 0x20 || c == 0x7f) {
            char eb[8];
            std::snprintf(eb, sizeof eb, "\\x%02x", c);
            out += eb;
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    out.push_back(q);
    return out;
}

// repr of a list of str: ['a', 'b']
inline std::string repr_list(const std::vector<std::string>& v) {
    std::string out = "[";
    for (size_t k = 0; k < v.size(); ++k) out += (k ? ", " : "") + repr_str(v[k]);
    return out + "]";
}

// repr of a list of float: [1.0, 2.5]
inline std::string repr_list(const std::vector<double>& v) {
    std::string out = "[";
    for (size_t k = 0; k < v.size(); ++k) out += (k ? ", " : "") + repr(v[k]);
    return out + "]";
}

// json.dumps(s): ensure_ascii, the escapes of json.encoder.py_encode_basestring_ascii
inline std::string json_str(const std::string& s) {
    std::string out = "\"";
    size_t n = s.size();
    for (size_t k = 0; k < n;) {
        unsigned char c = static_cast<unsigned char>(s[k]);
        uint32_t cp = c;
        size_t len = 1;
        if (c >= 0xF0 && k + 3 < n) {
            cp = (c & 0x07u) << 18 | (static_cast<unsigned char>(s[k + 1]) & 0x3Fu) << 12 |
                 (static_cast<unsigned char>(s[k + 2]) & 0x3Fu) << 6 | (static_cast<unsigned char>(s[k + 3]) & 0x3Fu);
            len = 4;
        } else if (c >= 0xE0 && k + 2 < n) {
            cp = (c & 0x0Fu) << 12 | (static_cast<unsigned char>(s[k + 1]) & 0x3Fu) << 6 |
                 (static_cast<unsigned char>(s[k + 2]) & 0x3Fu);
            len = 3;
        } else if (c >= 0xC0 && k + 1 < n) {
            cp = (c & 0x1Fu) << 6 | (static_cast<unsigned char>(s[k + 1]) & 0x3Fu);
            len = 2;
        }
        k += len;
        char eb[16];
        switch (cp) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            default:
                if (cp >= 0x20 && cp < 0x7f) {
                    out.push_back(static_cast<char>(cp));
                } else if (cp < 0x10000) {
                    std::snprintf(eb, sizeof eb, "\\u%04x", cp);
                    out += eb;
                } else {
                    uint32_t v = cp - 0x10000;
                    std::snprintf(eb, sizeof eb, "\\u%04x\\u%04x", 0xd800 | ((v >> 10) & 0x3ff), 0xdc00 | (v & 0x3ff));
                    out += eb;
                }
        }
    }
    return out + "\"";
}

}  // namespace pyfmt
