// SPDX-License-Identifier: Apache-2.0

#pragma once

// A thin layer of mirror flakes or threads over a surface.
// Distribution and visible normal sampling: Heitz, Dupuy, Crassin and
// Dachsbacher, The SGGX Microflake Distribution (SIGGRAPH 2015).
// Single scattering in a flat layer: Wang, Jin, Fan, Yang, Holzschuch and Yan,
// SpongeCake (TOG 2022). Independent implementation from the papers.

#ifdef ISPC
#define MICROFLAKE_UNIFORM uniform
#define MICROFLAKE_REF
#elif defined(__METAL_VERSION__)
#define MICROFLAKE_UNIFORM
#define MICROFLAKE_REF thread
namespace moonray {
namespace shading {
using namespace metal;
#else
#define MICROFLAKE_UNIFORM
#define MICROFLAKE_REF
#define MICROFLAKE_STD
#include <algorithm>
#include <cmath>
namespace moonray {
namespace shading {
#endif

// Directions are in the shading frame with z along the normal. The SGGX matrix
// is p * I + q * axis * axis^T. Flakes face along the axis, threads run along it.
struct Microflake
{
    float ax, ay, az;
    float p, q;
    float scale;    // normalization of the distribution of normals
    float density;  // optical thickness seen by the widest side of a flake
};

static inline void
microflakeInit(MICROFLAKE_REF Microflake& m, bool threads, float ax, float ay, float az, float roughness, float density)
{
#ifdef MICROFLAKE_STD
    using std::max;
    using std::min;
#endif
    const float r = min(max(roughness, 0.05f), 1.f);
    const float r2 = r * r;
    m.ax = ax;
    m.ay = ay;
    m.az = az;
    m.p = threads ? 1.f : r2;
    m.q = threads ? r2 - 1.f : 1.f - r2;
    m.scale = (threads ? r : r2) * 3.14159265359f;
    m.density = max(density, 0.f);
}

// Projected area of the flakes seen from a direction, at most one.
static inline float
microflakeArea(MICROFLAKE_REF const Microflake& m, float x, float y, float z)
{
#ifdef MICROFLAKE_STD
    using std::max;
    using std::sqrt;
#endif
    const float c = m.ax*x + m.ay*y + m.az*z;
    return sqrt(max(m.p + m.q*c*c, 1.e-8f));
}

static inline float
microflakeNormals(MICROFLAKE_REF const Microflake& m, float x, float y, float z)
{
    const float c = m.ax*x + m.ay*y + m.az*z;
    const float s = (1.f - m.q * c*c / (m.p + m.q)) / m.p;
    return 1.f / (m.scale * s*s);
}

// Fraction scattered once before leaving, for one pair of path lengths.
static inline float
microflakeEscape(float a, float b, float density)
{
#ifdef MICROFLAKE_STD
    using std::exp;
#endif
    const float s = (a + b) * density;
    return s < 1.e-3f ? density * (1.f - 0.5f*s) : (1.f - exp(-s)) / (a + b);
}

// Reflection of white flakes without the incoming cosine. Both z are positive.
static inline float
microflakeEval(MICROFLAKE_REF const Microflake& m, float ox, float oy, float oz, float ix, float iy, float iz, MICROFLAKE_REF float& pdf)
{
#ifdef MICROFLAKE_STD
    using std::max;
    using std::sqrt;
#endif
    const float hx = ox + ix, hy = oy + iy, hz = oz + iz;
    const float k = 1.f / sqrt(max(hx*hx + hy*hy + hz*hz, 1.e-12f));
    const float d = 0.25f * microflakeNormals(m, k*hx, k*hy, k*hz);
    const float areaO = microflakeArea(m, ox, oy, oz);
    pdf = d / areaO;
    return d * microflakeEscape(areaO / oz, microflakeArea(m, ix, iy, iz) / iz, m.density) / (oz * iz);
}

// Reflect about a visible flake. The result can point below the surface.
static inline void
microflakeSample(MICROFLAKE_REF const Microflake& m, float ox, float oy, float oz, float u, float v,
                 MICROFLAKE_REF float& ix, MICROFLAKE_REF float& iy, MICROFLAKE_REF float& iz)
{
#ifdef MICROFLAKE_STD
    using std::cos;
    using std::max;
    using std::sin;
    using std::sqrt;
#endif
    // Orthonormal frame around the outgoing direction, k and j across it.
    const float s = oz < 0.f ? -1.f : 1.f;
    const float a = -1.f / (s + oz);
    const float b = ox * oy * a;
    const float kx = 1.f + s*ox*ox*a, ky = s*b, kz = -s*ox;
    const float jx = b, jy = s + oy*oy*a, jz = -oy;
    const float ck = m.ax*kx + m.ay*ky + m.az*kz;
    const float cj = m.ax*jx + m.ay*jy + m.az*jz;
    const float ci = m.ax*ox + m.ay*oy + m.az*oz;
    const float sjj = m.p + m.q*cj*cj, sii = max(m.p + m.q*ci*ci, 1.e-8f);
    const float skj = m.q*ck*cj, ski = m.q*ck*ci, sji = m.q*cj*ci;
    const float root = 1.f / sqrt(sii);
    const float t = sqrt(max(sjj*sii - sji*sji, 1.e-12f));

    const float radius = sqrt(u), phi = 6.28318530718f * v;
    const float x = radius * cos(phi), y = radius * sin(phi), z = sqrt(max(1.f - u, 0.f));
    const float nk = x * m.p * sqrt(m.p + m.q) / t - y * root * (ski*sji - skj*sii) / t + z * root * ski;
    const float nj = y * root * t + z * root * sji;
    const float ni = z * root * sii;
    float nx = nk*kx + nj*jx + ni*ox;
    float ny = nk*ky + nj*jy + ni*oy;
    float nz = nk*kz + nj*jz + ni*oz;
    const float scale = 1.f / sqrt(max(nx*nx + ny*ny + nz*nz, 1.e-12f));
    nx *= scale;
    ny *= scale;
    nz *= scale;
    const float d = 2.f * (nx*ox + ny*oy + nz*oz);
    ix = d*nx - ox;
    iy = d*ny - oy;
    iz = d*nz - oz;
}

// Energy of the layer for one outgoing direction. The part scattered more than
// once is fitted to random walks through the same layer and conserves energy.
struct MicroflakeResponse
{
    float single;       // white flakes, scattered once
    float rest;         // scattered at least twice, or once and down
    float up;           // share of the rest that returns to the viewer's side
    float keep;         // chance of another bounce
    float straight;     // passes without touching a flake
};

static inline MicroflakeResponse
microflakeResponse(MICROFLAKE_REF const Microflake& m, bool threads, float roughness, float ox, float oy, float oz)
{
#ifdef MICROFLAKE_STD
    using std::exp;
    using std::max;
    using std::min;
#endif
    MicroflakeResponse r;
    r.single = 0.f;
    // Fibonacci lattice, within 0.01 of the exact integral on average.
    for (MICROFLAKE_UNIFORM int i = 0; i < 34; ++i) {
        float x, y, z, pdf;
        microflakeSample(m, ox, oy, oz, (i + 0.5f) / 34.f, (i * 21 % 34 + 0.5f) / 34.f, x, y, z);
        if (z > 1.e-4f) {
            const float f = microflakeEval(m, ox, oy, oz, x, y, z, pdf);
            r.single += f * z / (34.f * pdf);
        }
    }
    r.straight = exp(-m.density * microflakeArea(m, ox, oy, oz) / oz);
    r.single = min(r.single, 1.f - r.straight);
    r.rest = max(1.f - r.straight - r.single, 0.f);
    r.up = m.density / (m.density + (threads ? 1.42f : 2.02f - 0.65f*roughness));
    r.keep = m.density / (m.density + 0.63f);
    return r;
}

// Diffuse part of the reflection for one color channel.
static inline float
microflakeMultiple(MICROFLAKE_REF const MicroflakeResponse& r, float color)
{
    return color * color * r.rest * r.up * (1.f - r.keep) / (1.f - color * r.keep);
}

static inline float
microflakeReflectance(MICROFLAKE_REF const MicroflakeResponse& r, float color)
{
    return color * r.single + microflakeMultiple(r, color);
}

static inline float
microflakeTransmittance(MICROFLAKE_REF const MicroflakeResponse& r, float color)
{
    return r.straight + color * r.rest * (1.f - r.up) * (1.f - r.keep) / (1.f - color * r.keep);
}

// Weight of everything below the layer. Light crosses it twice, and the second
// crossing includes light bouncing between the layer and a bright surface. White
// flakes only redistribute light, so they lose none.
static inline float
microflakeBelow(MICROFLAKE_REF const MicroflakeResponse& view, MICROFLAKE_REF const MicroflakeResponse& average, float color)
{
#ifdef MICROFLAKE_STD
    using std::max;
#endif
    return microflakeTransmittance(view, color) * microflakeTransmittance(average, color) /
           max(1.f - microflakeReflectance(average, color), 1.e-4f);
}

#undef MICROFLAKE_UNIFORM
#undef MICROFLAKE_REF
#undef MICROFLAKE_STD

#ifndef ISPC
} // namespace shading
} // namespace moonray
#endif
