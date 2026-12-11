// pynum.hpp -- the Python and numpy arithmetic the control laws are written in, restated so a
// C++ port computes the same doubles: each helper names the CPython or numpy 1.21 code it
// follows. Header-only; the control module's own copy (native/eskf keeps its own, unchanged).
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace ctl {
namespace pyn {

constexpr double PI = 3.141592653589793;           // math.pi
constexpr double TAU = 2.0 * PI;
constexpr double DEG_TO_RAD = PI / 180.0;          // CPython mathmodule.c degToRad (math.radians)
constexpr double RAD_TO_DEG = 180.0 / PI;          // radToDeg (math.degrees); numpy's npy_rad2deg too
constexpr double NaN = std::numeric_limits<double>::quiet_NaN();
constexpr double INF = std::numeric_limits<double>::infinity();

// libm through volatile pointers: GCC folds pow(x, 2.0) into x*x (glibc's pow is not correctly
// rounded), merges sin/cos of one argument into sincos and folds constants; Python calls each
// function as it is written. (native/eskf/eskf15_core.cpp does the same.)
namespace detail {
inline double (*volatile p_pow)(double, double) = &::pow;
inline double (*volatile p_sin)(double) = &::sin;
inline double (*volatile p_cos)(double) = &::cos;
inline double (*volatile p_tan)(double) = &::tan;
inline double (*volatile p_acos)(double) = &::acos;
inline double (*volatile p_atan2)(double, double) = &::atan2;
}  // namespace detail
// Where Python raises, so does the port: an exception in a law is part of what it does (the
// course law's is caught and lands the drone). std::domain_error and std::overflow_error reach
// Python as ValueError and OverflowError (pybind11); ZeroDivisionError is translated by the
// module (control_native.cpp). numpy never raises: its operations use the plain C ones below.
struct ZeroDivisionError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Python's a / b on two floats (float_div): b == 0 raises
inline double fdiv(double a, double b) {
    if (b == 0.0) throw ZeroDivisionError("float division by zero");
    return a / b;
}

// CPython mathmodule.c math_1: the function, then its errors
inline double math_1(double x, double r, bool can_overflow) {
    if (std::isnan(r) && !std::isnan(x)) throw std::domain_error("math domain error");
    if (std::isinf(r) && std::isfinite(x)) {
        if (can_overflow) throw std::overflow_error("math range error");
        throw std::domain_error("math domain error");
    }
    return r;
}
inline double sin(double x) { return math_1(x, detail::p_sin(x), false); }       // math.sin
inline double cos(double x) { return math_1(x, detail::p_cos(x), false); }       // math.cos
inline double tan(double x) { return math_1(x, detail::p_tan(x), false); }       // math.tan
inline double acos(double x) { return math_1(x, detail::p_acos(x), false); }     // math.acos
inline double sqrt(double x) { return math_1(x, std::sqrt(x), false); }          // math.sqrt

// CPython mathmodule.c m_atan2 (math.atan2): the special cases, then libm
inline double atan2(double y, double x) {
    if (std::isnan(x) || std::isnan(y)) return NaN;
    if (std::isinf(y)) {
        if (std::isinf(x)) return std::copysign(std::copysign(1.0, x) == 1.0 ? 0.25 * PI : 0.75 * PI, y);
        return std::copysign(0.5 * PI, y);
    }
    if (std::isinf(x) || y == 0.0) return std::copysign(std::copysign(1.0, x) == 1.0 ? 0.0 : PI, y);
    return detail::p_atan2(y, x);
}

// CPython floatobject.c float_pow: Python's x ** y on floats, its special cases and errors
inline bool is_odd_integer(double x) { return std::fmod(std::fabs(x), 2.0) == 1.0; }   // DOUBLE_IS_ODD_INTEGER
inline double pow(double iv, double iw) {
    if (iw == 0.0) return 1.0;
    if (std::isnan(iv)) return iw == 0.0 ? 1.0 : iv;
    if (std::isnan(iw)) return iv == 1.0 ? 1.0 : iw;
    if (std::isinf(iw)) {
        iv = std::fabs(iv);
        if (iv == 1.0) return 1.0;
        if ((iw > 0.0) == (iv > 1.0)) return std::fabs(iw);
        return 0.0;
    }
    if (std::isinf(iv)) {
        const bool odd = is_odd_integer(iw);
        if (iw > 0.0) return odd ? iv : std::fabs(iv);
        return odd ? std::copysign(0.0, iv) : 0.0;
    }
    if (iv == 0.0) {
        const bool odd = is_odd_integer(iw);
        if (iw < 0.0) throw ZeroDivisionError("0.0 cannot be raised to a negative power");
        return odd ? iv : 0.0;
    }
    bool negate = false;
    if (iv < 0.0) {
        if (iw != std::floor(iw))
            throw std::domain_error("negative number cannot be raised to a fractional power");
        iv = -iv;
        negate = is_odd_integer(iw);
    }
    if (iv == 1.0) return negate ? -1.0 : 1.0;
    double ix = detail::p_pow(iv, iw);
    if (std::isinf(ix)) throw std::overflow_error("(34, 'Numerical result out of range')");
    return negate ? -ix : ix;
}
// numpy's power on float64 (np.float64 ** 2, an array ** 2 is np.square): libm, no errors
inline double np_pow(double x, double y) { return detail::p_pow(x, y); }

// Python's max(a, b) / min(a, b): the first unless the second is strictly past it
inline double max(double a, double b) { return b > a ? b : a; }
inline double min(double a, double b) { return b < a ? b : a; }
inline double max3(double a, double b, double c) { return max(max(a, b), c); }
inline double min3(double a, double b, double c) { return min(min(a, b), c); }

// aigp.mathx.clamp: lo if x < lo else hi if x > hi else x
inline double clamp(double x, double lo, double hi) { return x < lo ? lo : (x > hi ? hi : x); }

// CPython floatobject.c float_rem: Python's a % b on floats
inline double mod(double vx, double wx) {
    double m = std::fmod(vx, wx);
    if (m != 0.0) {
        if ((wx < 0) != (m < 0)) m += wx;
    } else {
        m = std::copysign(0.0, wx);
    }
    return m;
}

// aigp.mathx.wrap_pi: (a + math.pi) % (2.0 * math.pi) - math.pi
inline double wrap_pi(double a) { return mod(a + PI, TAU) - PI; }

// aigp.mathx.unwrap_to
inline double unwrap_to(double psi, double target) { return psi + wrap_pi(target - psi); }

// CPython 3.10 mathmodule.c vector_norm, as math.hypot calls it for two arguments
inline double hypot(double x0, double x1) {
    double vec[2] = {std::fabs(x0), std::fabs(x1)};
    double mx = 0.0;
    bool found_nan = false;
    for (double x : vec) {
        found_nan |= std::isnan(x);
        if (x > mx) mx = x;
    }
    const double T27 = 134217729.0;           // ldexp(1.0, 27) + 1.0
    double x, scale, oldcsum, csum = 1.0, frac1 = 0.0, frac2 = 0.0, frac3 = 0.0;
    double t, hi, lo, h;
    int max_e;
    if (std::isinf(mx)) return mx;
    if (found_nan) return NaN;
    if (mx == 0.0) return mx;
    std::frexp(mx, &max_e);
    if (max_e >= -1023) {
        scale = std::ldexp(1.0, -max_e);
        for (int i = 0; i < 2; ++i) {
            x = vec[i];
            x *= scale;
            t = x * T27;
            hi = t - (t - x);
            lo = x - hi;
            x = hi * hi;
            oldcsum = csum;
            csum += x;
            frac1 += (oldcsum - csum) + x;
            x = 2.0 * hi * lo;
            oldcsum = csum;
            csum += x;
            frac2 += (oldcsum - csum) + x;
            frac3 += lo * lo;
        }
        h = std::sqrt(csum - 1.0 + (frac1 + frac2 + frac3));
        x = h;
        t = x * T27;
        hi = t - (t - x);
        lo = x - hi;
        x = -hi * hi;
        oldcsum = csum;
        csum += x;
        frac1 += (oldcsum - csum) + x;
        x = -2.0 * hi * lo;
        oldcsum = csum;
        csum += x;
        frac2 += (oldcsum - csum) + x;
        x = -lo * lo;
        oldcsum = csum;
        csum += x;
        frac3 += (oldcsum - csum) + x;
        x = csum - 1.0 + (frac1 + frac2 + frac3);
        return (h + x / (2.0 * h)) / scale;
    }
    // max_e < -1023: ldexp(1.0, -max_e) would overflow; divide by max instead
    for (int i = 0; i < 2; ++i) {
        x = vec[i];
        x /= mx;
        x = x * x;
        oldcsum = csum;
        csum += x;
        frac1 += (oldcsum - csum) + x;
    }
    return mx * std::sqrt(csum - 1.0 + frac1);
}

// ------------------------------------------------------------------- numpy ------
// DOUBLE_dot (BLAS ddot for n < 5: a sequential sum from 0.0): v @ w, float(v @ w)
inline double dot2(const double* a, const double* b) {
    double t = 0.0;
    t = t + a[0] * b[0];
    t = t + a[1] * b[1];
    return t;
}
inline double dot3(const double* a, const double* b) {
    double t = 0.0;
    t = t + a[0] * b[0];
    t = t + a[1] * b[1];
    t = t + a[2] * b[2];
    return t;
}
// np.linalg.norm of a 1-d float vector: sqrt(dot(x, x))
inline double norm2(const double* a) { return std::sqrt(dot2(a, a)); }
inline double norm3(const double* a) { return std::sqrt(dot3(a, a)); }

// numpy's _NPY_CLIP for doubles (np.clip with ARRAY bounds): MIN(MAX(x, lo), hi), NaN in x
// propagating (and a NaN bound propagating too)
inline double clip(double x, double lo, double hi) {
    double y = std::isnan(x) ? x : (x > lo ? x : lo);
    return std::isnan(y) ? y : (y < hi ? y : hi);
}
// np.clip with SCALAR bounds: numpy 1.21's _methods._clip replaces a scalar NaN bound by -inf
// (min) or +inf (max) before the ufunc (_clip_dep_is_scalar_nan, a deprecation never finished)
inline double clip_s(double x, double lo, double hi) {
    return clip(x, std::isnan(lo) ? -INF : lo, std::isnan(hi) ? INF : hi);
}

// DOUBLE_LT: NaN sorts last
inline bool np_lt(double a, double b) { return a < b || (b != b && a == a); }

// np.searchsorted(arr, key) (side='left'): the first i with not arr[i] < key
inline std::ptrdiff_t searchsorted_left(const double* arr, std::ptrdiff_t n, double key) {
    std::ptrdiff_t lo = 0, hi = n;
    while (lo < hi) {
        const std::ptrdiff_t mid = lo + ((hi - lo) >> 1);
        if (np_lt(arr[mid], key)) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

// numpy 1.21 compiled_base.c binary_search_with_guess
inline std::ptrdiff_t binary_search_with_guess(double key, const double* arr, std::ptrdiff_t len,
                                               std::ptrdiff_t guess) {
    const std::ptrdiff_t LIKELY_IN_CACHE_SIZE = 8;
    std::ptrdiff_t imin = 0, imax = len;
    if (key > arr[len - 1]) return len;
    if (key < arr[0]) return -1;
    if (len <= 4) {                            // linear_search(key, arr, len, 1)
        std::ptrdiff_t i = 1;
        for (; i < len && key >= arr[i]; ++i) {}
        return i - 1;
    }
    if (guess > len - 3) guess = len - 3;
    if (guess < 1) guess = 1;
    if (key < arr[guess]) {
        if (key < arr[guess - 1]) {
            imax = guess - 1;
            if (guess > LIKELY_IN_CACHE_SIZE && key >= arr[guess - LIKELY_IN_CACHE_SIZE])
                imin = guess - LIKELY_IN_CACHE_SIZE;
        } else {
            return guess - 1;
        }
    } else {
        if (key < arr[guess + 1]) return guess;
        if (key < arr[guess + 2]) return guess + 1;
        imin = guess + 2;
        if (guess < len - LIKELY_IN_CACHE_SIZE - 1 && key < arr[guess + LIKELY_IN_CACHE_SIZE])
            imax = guess + LIKELY_IN_CACHE_SIZE;
    }
    while (imin < imax) {
        const std::ptrdiff_t imid = imin + ((imax - imin) >> 1);
        if (key >= arr[imid]) imin = imid + 1;
        else imax = imid;
    }
    return imin - 1;
}

// np.interp(x, xp, fp) for one scalar x (numpy 1.21 arr_interp; slopes are not precomputed
// when len(xp) > len(x), which is always so here)
inline double interp(double x, const std::vector<double>& xp, const std::vector<double>& fp) {
    const std::ptrdiff_t n = static_cast<std::ptrdiff_t>(xp.size());
    const double* dx = xp.data();
    const double* dy = fp.data();
    if (n == 1) return dy[0];                  // left, right and the one value are all fp[0], NaN too
    if (std::isnan(x)) return x;
    const std::ptrdiff_t j = binary_search_with_guess(x, dx, n, 0);
    if (j == -1) return dy[0];
    if (j == n) return dy[n - 1];
    if (j == n - 1) return dy[j];
    if (dx[j] == x) return dy[j];
    const double slope = (dy[j + 1] - dy[j]) / (dx[j + 1] - dx[j]);
    double r = slope * (x - dx[j]) + dy[j];
    if (std::isnan(r)) {
        r = slope * (x - dx[j + 1]) + dy[j + 1];
        if (std::isnan(r) && dy[j] == dy[j + 1]) r = dy[j];
    }
    return r;
}

}  // namespace pyn
}  // namespace ctl
