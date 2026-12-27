# SPDX-License-Identifier: Apache-2.0
"""Check solid angle sampling of rectangles in C++ and ISPC without a full build."""
import os
from pathlib import Path
import subprocess
import tempfile


def test_spherical_rectangle():
    root = Path(__file__).resolve().parents[4] / "lib/rendering/pbr/light"
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)
        (path / "rect.ispc").write_text('''
#include "SphericalRectangle.hh"
export void draw(uniform int n, uniform float px, uniform float py, uniform float pz,
                 uniform float w, uniform float h, uniform const float u[], uniform const float v[],
                 uniform float x[], uniform float y[], uniform float angle[]) {
    foreach (i = 0 ... n) {
        SphericalRectangle s;
        const float qx = px;
        sphericalRectangleInit(s, qx, py, pz, w, h);
        angle[i] = s.solidAngle;
        float a = 0.f, b = 0.f;
        if (s.solidAngle > 0.f) sphericalRectangleSample(s, u[i], v[i], a, b);
        x[i] = a;
        y[i] = b;
    }
}
''')
        (path / "test.cpp").write_text('''
#include "SphericalRectangle.hh"
#include "rect.h"
#include <cassert>
#include <cstdio>
#include <vector>
using namespace moonray::pbr;

double corner(double x, double y, double z) { return std::atan2(x*y, z*std::sqrt(x*x + y*y + z*z)); }

int main() {
    constexpr int side = 256, n = side*side;
    std::vector<float> u(n), v(n), x(n), y(n), angle(n);
    for (int i = 0; i < n; ++i) { u[i] = (i%side + .5f)/side; v[i] = (i/side + .5f)/side; }
    struct Case { float px, py, pz, w, h; };
    const Case cases[] = {{0,0,1,1,1}, {0,0,.05f,1,1}, {0,0,-.3f,1,.5f}, {2,0,.5f,1,1}, {.9f,.4f,.1f,1,.5f},
                          {3,1,.02f,1,1}, {0,0,3,1,1}, {.2f,0,.4f,3,.05f}, {500,20,300,400,250},
                          {.0002f,0,.0005f,.001f,.001f}, {0,0,.0001f,1,1}};
    double worstAngle = 0, worstMoment = 0, worstVector = 0;
    for (const Case& c : cases) {
        SphericalRectangle s;
        sphericalRectangleInit(s, c.px, c.py, c.pz, c.w, c.h);
        const double z = std::abs(double(c.pz));
        const double x0 = -double(c.w) - c.px, x1 = double(c.w) - c.px;
        const double y0 = -double(c.h) - c.py, y1 = double(c.h) - c.py;
        const double exact = corner(x1,y1,z) - corner(x0,y1,z) - corner(x1,y0,z) + corner(x0,y0,z);
        assert(s.solidAngle > 0);
        worstAngle = std::max(worstAngle, std::abs(s.solidAngle/exact - 1));
        ispc::draw(n, c.px, c.py, c.pz, c.w, c.h, u.data(), v.data(), x.data(), y.data(), angle.data());

        // Even in solid angle means these averages match a fine area quadrature.
        double got[4] = {}, want[4] = {};
        for (int i = 0; i < n; ++i) {
            float a, b;
            sphericalRectangleSample(s, u[i], v[i], a, b);
            assert(std::isfinite(a) && std::isfinite(b));
            assert(a >= s.x0 && a <= s.x1 && b >= s.y0 && b <= s.y1);
            const double d = std::sqrt(double(a)*a + double(b)*b + z*z);
            const double f[4] = {z/d, a/d, b/d, double(a)*b/(d*d)};
            const double vd = std::sqrt(double(x[i])*x[i] + double(y[i])*y[i] + z*z);
            worstVector = std::max({worstVector, std::abs(a/d - x[i]/vd), std::abs(b/d - y[i]/vd),
                                    double(std::abs(angle[i]/s.solidAngle - 1))});
            for (int k = 0; k < 4; ++k) got[k] += f[k]/n;
        }
        // Substitute x = z tan(t) in both axes so the reference resolves near contact.
        constexpr int m = 1500;
        const double s0 = std::atan(x0/z), s1 = std::atan(x1/z), t0 = std::atan(y0/z), t1 = std::atan(y1/z);
        double total = 0;
        for (int i = 0; i < m; ++i) for (int j = 0; j < m; ++j) {
            const double a = z*std::tan(s0 + (s1-s0)*(i+.5)/m), b = z*std::tan(t0 + (t1-t0)*(j+.5)/m);
            const double d2 = a*a + b*b + z*z, d = std::sqrt(d2);
            const double weight = z/(d2*d) * (z + a*a/z) * (z + b*b/z);
            const double f[4] = {z/d, a/d, b/d, a*b/d2};
            for (int k = 0; k < 4; ++k) want[k] += weight*f[k];
            total += weight;
        }
        for (int k = 0; k < 4; ++k) worstMoment = std::max(worstMoment, std::abs(got[k] - want[k]/total));
    }
    printf("solid angle error %.2g, even spread error %.2g, scalar vs vector %.2g\\n",
           worstAngle, worstMoment, worstVector);
    assert(worstAngle < 1.e-4 && worstMoment < 1.e-3 && worstVector < 1.e-3);

    // Far away, thin or edge-on rectangles keep area sampling.
    SphericalRectangle s;
    sphericalRectangleInit(s, 0, 0, 10, 1, 1);
    assert(s.solidAngle == 0);
    sphericalRectangleInit(s, 2, 0, 0, 1, 1);
    assert(s.solidAngle == 0);
    sphericalRectangleInit(s, 0, 0, 1, 1, 1.e-5f);
    assert(s.solidAngle == 0);
}
''')
        ispc = os.environ.get("ISPC", "ispc")
        subprocess.run([ispc, "-O2", "--target=host", "-DISPC", f"-I{root}", "rect.ispc",
                        "-o", "rect.o", "-h", "rect.h"], cwd=path, check=True)
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", f"-I{root}", "test.cpp",
                        "rect.o", "-o", "test"], cwd=path, check=True)
        subprocess.run([path / "test"], check=True)


if __name__ == "__main__":
    test_spherical_rectangle()
