# SPDX-License-Identifier: Apache-2.0
"""Check the porous diffuse model in C++ and ISPC without a full build."""
import os
from pathlib import Path
import subprocess
import tempfile


def test_vmf_diffuse():
    root = Path(__file__).resolve().parents[4] / "lib/rendering/shading/bsdf"
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)
        (path / "vmf.ispc").write_text('''
#include "VmfDiffuse.h"
export void draw(uniform int n, uniform float roughness, uniform float color, uniform float mu,
                 uniform const float u[], uniform const float v[], uniform float out[]) {
    foreach (i = 0 ... n) {
        VmfDiffuse d;
        const float r = roughness;
        vmfInit(d, r);
        const VmfColor c = vmfColor(d, color);
        float x, y, z;
        vmfSample(d, u[i], v[i], x, y, z);
        const VmfSide o = vmfSide(d, mu);
        out[4*i] = z;
        out[4*i+1] = vmfTint(vmfEval(d, o, vmfSide(d, z), x * sqrt(1.f - mu*mu)), c);
        out[4*i+2] = vmfPdf(d, z);
        out[4*i+3] = vmfReflectance(o, c);
    }
}
''')
        (path / "test.cpp").write_text('''
#include "VmfDiffuse.h"
#include "vmf.h"
#include <cassert>
#include <cstdio>
#include <vector>
using namespace moonray::shading;

int main() {
    constexpr int side = 256, n = side*side;
    std::vector<float> u(n), v(n), out(4*n);
    for (int i = 0; i < n; ++i) { u[i] = (i%side + .5f)/side; v[i] = (i/side + .5f)/side; }
    double white = 0, color = 0, sampled = 0, swap = 0, vector = 0, weight = 0;
    for (float r : {0.f, .02f, .1f, .25f, .5f, .75f, 1.f}) {
        VmfDiffuse d;
        vmfInit(d, r);
        // Painted colors come back as the average reflectance.
        for (int i = 0; i <= 50; ++i)
            color = std::max(color, double(std::abs(vmfAverage(d, vmfColor(d, i/50.f)) - i/50.f)));
        const VmfColor one = vmfColor(d, 1.f), tint = vmfColor(d, .6f);
        for (float mu : {.05f, .2f, .5f, .8f, 1.f}) {
            const VmfSide o = vmfSide(d, mu);
            const float so = std::sqrt(1 - mu*mu);
            // Integrate on a grid that resolves grazing angles.
            double total = 0;
            for (int i = 0; i < 200; ++i) for (int j = 0; j < 48; ++j) {
                const float q = (i + .5f)/200, z = q*q, t = so*std::sqrt(1 - z*z)*std::cos((j + .5f)*3.14159265f/48);
                const VmfSide s = vmfSide(d, z);
                const float f = vmfTint(vmfEval(d, o, s, t), one);
                total += f*z*4*q*3.14159265/(200*48);
                swap = std::max(swap, double(std::abs(vmfTint(vmfEval(d, s, o, t), one)/f - 1)));
            }
            white = std::max(white, std::abs(total - 1));

            ispc::draw(n, r, .6f, mu, u.data(), v.data(), out.data());
            double sum = 0, area = 0;
            for (int i = 0; i < n; ++i) {
                float x, y, z;
                vmfSample(d, u[i], v[i], x, y, z);
                const float f = vmfTint(vmfEval(d, o, vmfSide(d, z), x*so), tint), p = vmfPdf(d, z);
                assert(std::isfinite(f) && f >= 0 && p > 0);
                sum += double(f)*z/p/n;
                area += 1/(p*6.2831853)/n;
                weight = std::max(weight, double(f)*z/p);
                vector = std::max({vector, double(std::abs(out[4*i] - z)),
                                   std::abs(double(out[4*i+1])*out[4*i]/out[4*i+2] - double(f)*z/p),
                                   double(std::abs(out[4*i+3] - vmfReflectance(o, tint)))});
            }
            sampled = std::max(sampled, std::abs(sum - vmfReflectance(o, tint)));
            if (r > .05f) assert(std::abs(area - 1) < .02);
            if (r == 0) assert(std::abs(sum - .6) < 1.e-3);  // Lambertian
        }
    }
    printf("white furnace %.2g, painted color %.2g, sampled albedo %.2g, reciprocity %.2g, vector %.2g, weight %.2f\\n",
           white, color, sampled, swap, vector, weight);
    assert(white < .003 && color < .003 && sampled < .006 && swap < 1.e-3 && vector < 2.e-3 && weight < 6);
}
''')
        ispc = os.environ.get("ISPC", "ispc")
        subprocess.run([ispc, "-O2", "--target=host", "--wno-perf", "-DISPC", f"-I{root}", "vmf.ispc",
                        "-o", "vmf.o", "-h", "vmf.h"], cwd=path, check=True)
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", f"-I{root}", "test.cpp",
                        "vmf.o", "-o", "test"], cwd=path, check=True)
        subprocess.run([path / "test"], check=True)


if __name__ == "__main__":
    test_vmf_diffuse()
