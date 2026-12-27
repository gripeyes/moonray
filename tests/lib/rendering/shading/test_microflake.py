# SPDX-License-Identifier: Apache-2.0
"""Check the microflake layer in C++ and ISPC against a random walk, without a full build."""
import os
from pathlib import Path
import subprocess
import tempfile


def test_microflake():
    root = Path(__file__).resolve().parents[4] / "lib/rendering/shading/bsdf"
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)
        (path / "flake.ispc").write_text('''
#include "Microflake.h"
export void draw(uniform int n, uniform bool threads, uniform float roughness, uniform float density,
                 uniform const float o[], uniform const float u[], uniform const float v[],
                 uniform float out[]) {
    foreach (i = 0 ... n) {
        Microflake m;
        const bool t = threads;
        microflakeInit(m, t, t ? 1.f : 0.f, 0.f, t ? 0.f : 1.f, roughness, density);
        float x, y, z, pdf = 0.f, f = 0.f;
        microflakeSample(m, o[0], o[1], o[2], u[i], v[i], x, y, z);
        if (z > 1.e-3f) f = microflakeEval(m, o[0], o[1], o[2], x, y, z, pdf);
        const MicroflakeResponse r = microflakeResponse(m, t, roughness, o[0], o[1], o[2]);
        out[7*i] = x; out[7*i+1] = y; out[7*i+2] = z; out[7*i+3] = f; out[7*i+4] = pdf;
        out[7*i+5] = microflakeReflectance(r, 0.8f); out[7*i+6] = microflakeTransmittance(r, 0.8f);
    }
}
''')
        (path / "test.cpp").write_text('''
#include "Microflake.h"
#include "flake.h"
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>
using namespace moonray::shading;

int main() {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> random(1.e-7f, 1.f - 1.e-7f);
    double worstPdf = 0, worstSpread = 0, worstVector = 0, worstOnce = 0, worstTotal = 0, worstEnergy = 0;
    constexpr int n = 40000, bands = 200, turns = 400;
    std::vector<float> u(n), v(n), out(7*n);
    for (int i = 0; i < n; ++i) { u[i] = random(rng); v[i] = random(rng); }

    for (bool threads : {false, true}) for (float roughness : {.2f, .5f, 1.f}) for (float density : {.3f, 1.f, 4.f})
    for (float theta : {.1f, .9f, 1.3f}) {
        const float phi = .6f;
        const float o[3] = {std::sin(theta)*std::cos(phi), std::sin(theta)*std::sin(phi), std::cos(theta)};
        Microflake m;
        microflakeInit(m, threads, threads, 0, !threads, roughness, density);
        const MicroflakeResponse r = microflakeResponse(m, threads, roughness, o[0], o[1], o[2]);
        ispc::draw(n, threads, roughness, density, o, u.data(), v.data(), out.data());

        // The density of the upper half matches the share of samples landing there.
        double upper = 0, share = 0;
        if (roughness > .3f) for (int i = 0; i < bands; ++i) for (int j = 0; j < turns; ++j) {
            const float z = (i + .5f)/bands, s = std::sqrt(1 - z*z), p = (j + .5f)*6.2831853f/turns;
            float pdf;
            microflakeEval(m, o[0], o[1], o[2], s*std::cos(p), s*std::sin(p), z, pdf);
            upper += pdf*6.2831853/(bands*turns);
        }
        for (int i = 0; i < n; ++i) {
            float x, y, z, f = 0, pdf = 0;
            microflakeSample(m, o[0], o[1], o[2], u[i], v[i], x, y, z);
            assert(std::abs(x*x + y*y + z*z - 1) < 1.e-3f);
            share += double(z > 0)/n;
            if (z <= 2.e-3f) continue;
            f = microflakeEval(m, o[0], o[1], o[2], x, y, z, pdf);
            // Weight never exceeds one, so a single sample cannot create a bright dot.
            assert(f*z <= pdf*1.001f);
            const float* w = &out[7*i];
            worstVector = std::max({worstVector, double(std::abs(w[0]-x)), double(std::abs(w[1]-y)),
                                    double(std::abs(w[2]-z)), std::abs(w[3]*w[2]/w[4] - double(f)*z/pdf),
                                    double(std::abs(w[5] - microflakeReflectance(r, .8f))),
                                    double(std::abs(w[6] - microflakeTransmittance(r, .8f)))});
        }
        if (roughness > .3f) worstSpread = std::max(worstSpread, std::abs(upper - share));

        // Random walk through the same layer.
        double once = 0, up = 0;
        for (int i = 0; i < n; ++i) {
            float x = -o[0], y = -o[1], z = -o[2], depth = 0;
            int hits = 0;
            for (; hits < 200; ++hits) {
                depth -= std::log(random(rng))/microflakeArea(m, x, y, z)*z;
                if (depth >= 0 || depth <= -density) break;
                float a, b, c;
                microflakeSample(m, -x, -y, -z, random(rng), random(rng), a, b, c);
                x = a; y = b; z = c;
            }
            if (depth >= 0) { up += std::pow(.8, hits)/n; once += double(hits == 1)/n; }
        }
        worstOnce = std::max(worstOnce, std::abs(once - r.single));
        worstTotal = std::max(worstTotal, std::abs(up - microflakeReflectance(r, .8f)));
        worstEnergy = std::max(worstEnergy, std::abs(1. - microflakeReflectance(r, 1.f) - microflakeTransmittance(r, 1.f)));
        for (float c : {0.f, .3f, 1.f})
            assert(microflakeReflectance(r, c) + microflakeTransmittance(r, c) < 1.00001f);
        const MicroflakeResponse a = microflakeResponse(m, threads, roughness, .5774f, .5774f, .5774f);
        worstEnergy = std::max(worstEnergy, double(std::abs(1 - microflakeReflectance(r, 1.f) - microflakeBelow(r, a, 1.f))));
    }
    printf("density %.2g, vector %.2g, one bounce %.2g, all bounces %.2g, white energy %.2g\\n",
           worstSpread, worstVector, worstOnce, worstTotal, worstEnergy);
    assert(worstSpread < .015 && worstVector < 3.e-3);
    assert(worstOnce < .03 && worstTotal < .06 && worstEnergy < 1.e-3);

    // No density leaves the surface untouched.
    Microflake m;
    microflakeInit(m, false, 0, 0, 1, .5f, 0);
    const MicroflakeResponse r = microflakeResponse(m, false, .5f, 0, 0, 1);
    assert(microflakeReflectance(r, .8f) == 0 && microflakeBelow(r, r, .8f) == 1);
}
''')
        ispc = os.environ.get("ISPC", "ispc")
        subprocess.run([ispc, "-O2", "--target=host", "--wno-perf", "-DISPC", f"-I{root}", "flake.ispc",
                        "-o", "flake.o", "-h", "flake.h"], cwd=path, check=True)
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", f"-I{root}", "test.cpp",
                        "flake.o", "-o", "test"], cwd=path, check=True)
        subprocess.run([path / "test"], check=True)


if __name__ == "__main__":
    test_microflake()
