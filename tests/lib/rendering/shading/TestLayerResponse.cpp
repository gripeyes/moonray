// SPDX-License-Identifier: Apache-2.0
// Standalone. Build with -std=c++17 -Iinclude.
#include <moonray/rendering/shading/bsdf/LayerResponse.h>
#include <cassert>

int main()
{
    using namespace moonray::shading;
    constexpr double pi = 3.141592653589793;
    float table[384] = {};
    for (int i = 0; i < 128; ++i) {
        table[3*i] = 1.f;
        table[3*i+1] = float(i);
        table[3*i+2] = i == 15 ? 128.f : 0.f;
    }
    // Constant, ramp, and an impulse across the wrap seam.
    double sum[3] = {};
    for (int j = 0; j < 256; ++j) {
        const double z = std::sqrt((j+.5)/256);
        for (int i = 0; i < 512; ++i) {
            const double a = 2*pi*(i+.5)/512;
            const auto l = layerLookup(std::cos(a), std::sin(a), z);
            for (int c = 0; c < 3; ++c) {
                const float f = layerValue(table, l, c);
                assert(std::isfinite(f) && f >= 0);
                sum[c] += f / (256.*512.);
            }
        }
    }
    assert(std::abs(sum[0]-1.) < 1.e-6);
    assert(std::abs(sum[1]-63.5) < 1.e-5);
    assert(std::abs(sum[2]-1.) < 1.e-5);
}
