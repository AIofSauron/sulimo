// test_gsc_reg.cpp -- gsc_reg.hpp, the amodal registration term of GSC's published centre covariance, on an ideal 640 x 360 pinhole
// (f 422.5, the gollum calibration's focal length at 640): a full view adds nothing, a gate cut by the picture's edge gets
// REG_K f_out r^2 / f in its own plane and nothing along its normal, a gate behind the camera or past the field of view counts as
// out of the picture. tools/test_gsc_reg.py builds and runs it (g++, Eigen, POSIX).
#include <cmath>
#include <cstdio>

#include "gsc_reg.hpp"

using gsc::Mat3;
using gsc::Vec3;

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

static const double F = 422.5, CX = 319.5, CY = 179.5;
static void pinhole(const double X[3], double uv[2]) {
    uv[0] = F * X[0] / X[2] + CX;
    uv[1] = F * X[1] / X[2] + CY;
}

static Mat3 yaw(double deg) {             // the gate turned about the camera's y axis (an oblique view)
    const double a = deg * M_PI / 180.0;
    Mat3 R;
    R << std::cos(a), 0, std::sin(a), 0, 1, 0, -std::sin(a), 0, std::cos(a);
    return R;
}

int main() {
    using namespace gsc::reg;
    // a full view: 8 m straight ahead, the whole outline in the picture -> no term at all
    {
        const double fo = outline_out_fraction(pinhole, Mat3::Identity(), Vec3(0, 0, 8));
        CHECK(fo == 0.0, "full view f_out %g", fo);
        CHECK(cov(sigma(fo, 8.0, F), Mat3::Identity()).norm() == 0.0, "full view adds a covariance");
        std::printf("ok full_view\n");
    }
    // a gate cut by the right edge: its centre at the edge, 8.5 m, 30 deg oblique -> about half the outline out
    {
        const double z = 8.5, x = (640 - CX) * z / F;
        const Mat3 R = yaw(30.0);
        const double fo = outline_out_fraction(pinhole, R, Vec3(x, 0, z));
        CHECK(fo > 0.35 && fo < 0.65, "cut view f_out %g", fo);
        const double r = std::sqrt(x * x + z * z), s = sigma(fo, r, F);
        CHECK(std::fabs(s - REG_K * fo * r * r / F) < 1e-12, "sigma %g", s);
        CHECK(std::fabs(s * F / r - REG_K * fo * r) < 1e-9, "sigma in px %g", s * F / r);
        const Mat3 S = cov(s, R);
        const Vec3 n = R.col(2), a = R.col(0), b = R.col(1);
        CHECK(std::fabs(n.dot(S * n)) < 1e-15, "variance along the gate normal %g", n.dot(S * n));
        CHECK(std::fabs(a.dot(S * a) - s * s) < 1e-15 && std::fabs(b.dot(S * b) - s * s) < 1e-15, "in-plane variance");
        CHECK((S - S.transpose()).norm() < 1e-18, "not symmetric");
        std::printf("ok cut_view f_out %.3f sigma %.4f m (%.2f px at %.2f m)\n", fo, s, s * F / r, r);
    }
    // farther and more cut -> larger; nearer -> smaller (r^2)
    {
        CHECK(sigma(0.5, 9.0, F) > sigma(0.5, 6.0, F) && sigma(0.8, 6.0, F) > sigma(0.4, 6.0, F), "monotone");
        std::printf("ok monotone\n");
    }
    // behind the camera, and past the field of view (where a distortion polynomial would fold back in): all out
    {
        const double fb = outline_out_fraction(pinhole, Mat3::Identity(), Vec3(0, 0, -5));
        CHECK(fb == 1.0, "behind f_out %g", fb);
        const double fs = outline_out_fraction(pinhole, Mat3::Identity(), Vec3(20, 0, 3));
        CHECK(fs == 1.0, "beyond the field of view f_out %g", fs);
        std::printf("ok out_of_view\n");
    }
    if (fails) std::printf("%d FAILED\n", fails);
    return fails ? 1 : 0;
}
