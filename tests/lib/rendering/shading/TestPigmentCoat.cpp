// SPDX-License-Identifier: Apache-2.0
// Standalone kernel test. Compile with -std=c++17 -Iinclude.
#include <moonray/rendering/shading/bsdf/PigmentCoat.h>
#include <cassert>
#include <cmath>

using namespace moonray::shading;

int main()
{
    assert(supportsPigmentCoat(1.f, .2f, 0, 0, 0));
    assert(!supportsPigmentCoat(std::nextafter(1.f, 2.f), .2f, 0, 0, 0));
    assert(!supportsPigmentCoat(1.5f, .2f, 1, 0, 0));
    assert(!supportsPigmentCoat(1.5f, .2f, 0, 1.e-8f, 0));
    assert(!supportsPigmentCoat(1.5f, .2f, 0, 0, 1.e-8f));
    assert(!supportsPigmentCoat(1.5f, 0, 0, 0, 0));

    const float indices[] = {1.f, 1.001f, 1.5f, 3.f};
    const float angles[] = {.00001f, .25f, 1.f};
    const float masks[] = {0.f, .3f, 1.f};
    for (float n : indices) {
        const auto white = pigmentBand(n, 1.f, 0.f, 0.f);
        const auto opaque = pigmentBand(n, 1.f, 0.f, .01f);
        const auto tinted = pigmentBand(n, .7f, .3f, .2f);
        for (float u : angles) {
            const auto v = coatRay(n, u);
            assert(pigmentResponse(opaque, 1, 1, v, v, true) == 0.f);
            for (float m : masks) {
                double sum = m * (1.f - v.transmission);
                const int count = 16384;
                for (int i = 0; i < count; ++i) {
                    const float z = (i + .5f) / count;
                    const auto l = coatRay(n, z);
                    sum += 2. * z * pigmentResponse(white, 1, m, v, l, false) / count;
                    const float a = pigmentResponse(tinted, .7f, m, v, l, false);
                    const float b = pigmentResponse(tinted, .7f, m, l, v, false);
                    assert(std::abs(a - b) < 1.e-6f);
                    if (m == 0.f) assert(a == .7f);
                }
                assert(std::abs(sum - 1.) < 2.e-5);
            }
        }
    }
}
