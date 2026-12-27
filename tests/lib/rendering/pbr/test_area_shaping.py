# SPDX-License-Identifier: Apache-2.0
"""Exercise the shared C++ and ISPC angular response without a full build."""
import os
from pathlib import Path
import subprocess
import tempfile


def test_area_shaping():
    root = Path(__file__).resolve().parents[4] / "lib/rendering/pbr/light"
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)
        (path / "shape.ispc").write_text('''
#include "AreaShaping.hh"
export void sampleAngles(uniform float x[], uniform float z[], uniform float w[], uniform float tint[],
                         uniform int n, uniform float focus, uniform float angle, uniform float soft) {
    foreach (i = 0 ... n) {
        float t;
        w[i] = areaEmissionWeight(x[i], 0.f, z[i], focus, angle, soft, t);
        tint[i] = t;
    }
}
''')
        (path / "test.cpp").write_text('''
#include "AreaShaping.hh"
#include "shape.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
using moonray::pbr::areaEmissionWeight;
int main() {
    constexpr int n = 16384;
    constexpr float halfPi = 1.57079632679f;
    float x[n], z[n], w[n], tint[n], t, other, worst = 0;
    for (int i=0; i<n; ++i) {
        z[i] = (i + .5f) / n;
        x[i] = std::sqrt(1.f-z[i]*z[i]);
    }
    for (float focus : {0.f, 1.f, 8.f, 64.f}) {
        for (float angle : {0.f, .2f, .8f, halfPi}) {
            for (float soft : {0.f, .25f, 1.f}) {
                ispc::sampleAngles(x,z,w,tint,n,focus,angle,soft);
                double flux = 0;
                for (int i=0; i<n; ++i) {
                    const float v = areaEmissionWeight(x[i],0,z[i],focus,angle,soft,t);
                    assert(v>=0 && v<=1 && std::abs(v-w[i]) < 0.0001f);
                    assert(v == areaEmissionWeight(0,x[i],-z[i],focus,angle,soft,other));
                    assert(std::abs(t-tint[i]) < .0001f);
                    const float cone = areaEmissionWeight(x[i],0,z[i],0,angle,soft,other);
                    assert(std::abs(v+t-cone)<.00001f); // white tint cancels focus
                    const float f = std::pow(z[i],focus);
                    assert(std::abs(v+.4f*t-cone*(f+.4f*(1.f-f)))<.00001f);
                    worst = std::max(worst,std::abs(t-tint[i]));
                    worst = std::max(worst,std::abs(v-w[i]));
                    // Cosine-weighted hemisphere, normalized by Lambertian flux.
                    flux += 2.0 * z[i] * v / n;
                }
                assert(flux <= 1.00001);
                if (!soft) {
                    double exact = 2.0*(1-std::pow(std::max(0.,std::cos(double(angle))),focus+2))/(focus+2);
                    assert(std::abs(flux-exact)<.0001);
                }
            }
        }
    }
    assert(areaEmissionWeight(0,0,1,0,halfPi,0,t)==1);
    assert(areaEmissionWeight(1,0,0,1,halfPi,0,t)==0);
    printf("48 profiles, maximum scalar vs vector error %.8g\\n",worst);
}
''')
        subprocess.run([os.environ.get("ISPC", "ispc"), "-I", str(root),
                        "shape.ispc", "-o", "shape.o", "-h", "shape.h"], cwd=temp, check=True)
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-I", str(root),
                        "test.cpp", "shape.o", "-o", "test"], cwd=temp, check=True)
        subprocess.run([str(path / "test")], cwd=temp, check=True)


if __name__ == "__main__":
    test_area_shaping()
