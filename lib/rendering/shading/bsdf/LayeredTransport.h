// SPDX-License-Identifier: Apache-2.0
#pragma once

// Reflection of up to three layers over pigment or metal, without the direct
// reflection of the outermost interface. Every evaluation walks through the
// layers once and connects each event to the light, so the average is exact for
// single scattering interfaces: nothing is tabulated, fitted or normalized.
//
// The vector renderer calls it lane by lane, which is faster than walking lanes
// together because their paths part after the first event.
//
// Position-free path integral: Guo, Hasan and Zhao, Position-Free Monte Carlo
// Simulation for Arbitrary Layered BSDFs (2018). Particles: Heitz et al., The
// SGGX Microflake Distribution (2015). Particles between interfaces: Wang et
// al., SpongeCake (2022). Independent implementation from the papers.
//
// Two techniques share the last crossing. One refracts the light down first and
// connects to it. The other lets the walk leave and evaluates the crossing. The
// balance heuristic picks whichever interface is the rougher one.
//
// Directions are in the shading frame, z along the normal, and point away from
// the surface. Interface 0 lies above layer 0. Lengths are in millimetres.

#ifndef LT_NO_ENERGY
#include "LayeredEnergy.h"
#endif
#include "Microflake.h"

#ifdef __METAL_VERSION__
#define LT_REF thread
namespace moonray {
namespace shading {
namespace std = metal;
#else
#define LT_REF
#include <algorithm>
#include <cmath>
namespace moonray {
namespace shading {
#endif

typedef unsigned int LtUint;

#define LT_LAYERS 3
#define LT_PI 3.14159265359f

struct LtVec { float x, y, z; };
struct LtColor { float r, g, b; };

struct LtInterface
{
    LtVec x, y, z;      // z is the normal, x the direction of anisotropy
    float ax, ay;       // GGX widths, zero for a mirror
};

struct LtLayer
{
    LtInterface top;
    float ior, mm;
    LtColor absorb, scatter;    // per millimetre
    float g;                    // round grains
    int particles;              // 0 grains, 1 flakes, 2 threads
    Microflake flake;
};

struct LtStack
{
    int count;
    LtLayer layers[LT_LAYERS];
    LtInterface base;           // only for metal
    bool metal;
    LtColor albedo;             // pigment
    LtColor eta, k;             // metal
};

inline LtVec ltVec(float x, float y, float z) { LtVec v; v.x = x; v.y = y; v.z = z; return v; }
inline LtColor ltColor(float r, float g, float b) { LtColor c; c.r = r; c.g = g; c.b = b; return c; }
inline LtColor ltMul(LT_REF const LtColor& a, LT_REF const LtColor& b) { return ltColor(a.r*b.r, a.g*b.g, a.b*b.b); }
inline LtColor ltScale(LT_REF const LtColor& a, float s) { return ltColor(a.r*s, a.g*s, a.b*s); }
inline float ltDot(LT_REF const LtVec& a, LT_REF const LtVec& b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
inline LtVec ltNeg(LT_REF const LtVec& a) { return ltVec(-a.x, -a.y, -a.z); }

inline LtVec ltUnit(LT_REF const LtVec& a)
{
    const float s = 1.f / std::sqrt(std::max(ltDot(a, a), 1.e-20f));
    return ltVec(a.x*s, a.y*s, a.z*s);
}

inline LtVec ltLocal(LT_REF const LtInterface& f, LT_REF const LtVec& v)
{
    return ltVec(ltDot(f.x, v), ltDot(f.y, v), ltDot(f.z, v));
}

inline LtVec ltWorld(LT_REF const LtInterface& f, LT_REF const LtVec& v)
{
    return ltVec(f.x.x*v.x + f.y.x*v.y + f.z.x*v.z,
                 f.x.y*v.x + f.y.y*v.y + f.z.y*v.z,
                 f.x.z*v.x + f.y.z*v.y + f.z.z*v.z);
}

inline LtUint ltHash(LtUint a, LtUint b)
{
    LtUint h = a ^ (b * 0x9e3779b9u + 0x7f4a7c15u + (a << 6) + (a >> 2));
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    return h ^ (h >> 16);
}

// PCG, in [0, 1)
inline float ltRandom(LT_REF LtUint& s)
{
    s = s * 747796405u + 2891336453u;
    const LtUint w = ((s >> ((s >> 28) + 4u)) ^ s) * 277803737u;
    return (float)(((w >> 22) ^ w) >> 8) * 5.9604645e-8f;
}

inline float ltFresnel(float c, float ratio, LT_REF float& t)
{
    const float k = 1.f - ratio*ratio*(1.f - c*c);
    if (k <= 0.f) {
        t = 0.f;
        return 1.f;
    }
    t = std::sqrt(k);
    const float a = (ratio*c - t) / (ratio*c + t), b = (c - ratio*t) / (c + ratio*t);
    return 0.5f * (a*a + b*b);
}

inline float ltConductor(float c, float eta, float k)
{
    const float c2 = c*c;
    const float s2 = 1.f - c2;
    const float t0 = eta*eta - k*k - s2;
    const float ab = std::sqrt(std::max(t0*t0 + 4.f*eta*eta*k*k, 0.f));
    const float a = std::sqrt(std::max(0.5f*(ab + t0), 0.f));
    const float rs = (ab + c2 - 2.f*a*c) / (ab + c2 + 2.f*a*c);
    const float q = c2*ab + s2*s2, w = 2.f*a*c*s2;
    return 0.5f * rs * (1.f + (q - w) / (q + w));
}

inline bool ltSmooth(LT_REF const LtInterface& f) { return f.ax <= 0.f; }

inline float ltSmith(LT_REF const LtInterface& f, LT_REF const LtVec& v)
{
    const float x = v.x*f.ax, y = v.y*f.ay, z2 = v.z*v.z;
    return 2.f / (1.f + std::sqrt(1.f + (x*x + y*y)/(z2 + 1.e-20f)));
}

// GGX density of the facets that are visible from v, with c = dot(v, m)
inline float ltFacets(LT_REF const LtInterface& f, LT_REF const LtVec& v, LT_REF const LtVec& m, float c)
{
    const float x = m.x/f.ax, y = m.y/f.ay;
    const float t = x*x + y*y + m.z*m.z;
    const float a = v.x*f.ax, b = v.y*f.ay;
    return 2.f*c / (LT_PI*f.ax*f.ay*t*t * (std::abs(v.z) + std::sqrt(a*a + b*b + v.z*v.z)));
}

// Visible facets by a spherical cap, Dupuy and Benyoub 2023, on the side of v
inline LtVec ltFacet(LT_REF const LtInterface& f, LT_REF const LtVec& v, float r1, float r2)
{
    const LtVec s = ltUnit(ltVec(v.x*f.ax, v.y*f.ay, std::abs(v.z)));
    const float phi = 2.f*LT_PI*r1, z = (1.f - r2)*(1.f + s.z) - s.z;
    const float r = std::sqrt(std::max(1.f - z*z, 0.f));
    const LtVec m = ltUnit(ltVec((r*std::cos(phi) + s.x)*f.ax, (r*std::sin(phi) + s.y)*f.ay, std::max(z + s.z, 1.e-6f)));
    return ltVec(m.x, m.y, v.z < 0.f ? -m.z : m.z);
}

// Light that a rough interface scatters more than once leaves in the same
// directions here instead of being lost, so white layers stay white. Always
// uses the direction toward the eye, v, like the walk.
inline float ltGain(LT_REF const LtInterface& f, LT_REF const LtVec& v, float ratio)
{
#ifdef LT_NO_ENERGY
    return 1.f;
#else
    if (ltSmooth(f)) return 1.f;
    const float a = std::min(std::sqrt(std::sqrt(f.ax*f.ay)), 1.f) * 8.f;
    const float b = std::sqrt(std::min(std::abs(v.z), 1.f)) * 8.f;
    const float c = ratio <= 0.f ? 12.f : std::min(std::max(((ratio - 1.f)/(ratio + 1.f) + 0.5f) * 11.f, 0.f), 11.f);
    const int i = std::min((int)a, 7), j = std::min((int)b, 7), k = (int)std::min(c, ratio <= 0.f ? 12.f : 10.f);
    const float u = a - i, w = b - j, q = c - k;
    float e = 0.f;
    for (int n = 0; n < 2; ++n) {
        const float part = n == 0 ? 1.f - q : q;
        if (part > 0.f) {
            const int o = ((k + n)*9 + i)*9 + j;
            e += part * ((1.f - u) * ((1.f - w)*sLayeredEnergy[o] + w*sLayeredEnergy[o + 1]) +
                         u * ((1.f - w)*sLayeredEnergy[o + 9] + w*sLayeredEnergy[o + 10]));
        }
    }
    return 1.f / std::max(e, 0.1f);
#endif
}

struct LtBounce
{
    LtVec o;
    float weight;       // value * cosine / density, zero when the path ends
    float pdf;          // zero for a mirror
    bool reflected;
};

// v and o are local. The weight counts energy, without the change of radiance
// between media. 'through' forces a crossing and keeps its Fresnel weight.
inline LtBounce
ltBounce(LT_REF const LtInterface& f, LT_REF const LtVec& v, float ratio, bool through, float r0, float r1, float r2)
{
    LtBounce b;
    b.o = ltVec(0.f, 0.f, 1.f);
    b.weight = 0.f;
    b.pdf = 0.f;
    b.reflected = false;
    const float side = v.z < 0.f ? -1.f : 1.f;
    LtVec m = ltVec(0.f, 0.f, side);
    if (!ltSmooth(f)) {
        m = ltFacet(f, v, r1, r2);
    }
    const float c = ltDot(v, m);
    if (c <= 1.e-6f || std::abs(v.z) < 1.e-6f) return b;
    float t;
    const float F = ltFresnel(c, ratio, t);
    b.reflected = !through && r0 < F;
    if (through && F >= 1.f) return b;
    b.o = b.reflected ? ltVec(2.f*c*m.x - v.x, 2.f*c*m.y - v.y, 2.f*c*m.z - v.z)
                      : ltVec((ratio*c - t)*m.x - ratio*v.x, (ratio*c - t)*m.y - ratio*v.y,
                              (ratio*c - t)*m.z - ratio*v.z);
    if (b.o.z * side * (b.reflected ? 1.f : -1.f) <= 1.e-6f) return b;
    b.weight = through ? 1.f - F : 1.f;
    if (ltSmooth(f)) return b;
    b.weight *= ltSmith(f, b.o);
    const float d = ltFacets(f, v, m, c);
    if (b.reflected) {
        b.pdf = F * d / (4.f*c);
    } else {
        const float q = ratio*c - t;
        b.pdf = (through ? 1.f : 1.f - F) * d * t / std::max(q*q, 1.e-12f);
    }
    return b;
}

// Both directions on the side of v. Value without cosine, and the density of ltBounce.
inline float
ltReflect(LT_REF const LtInterface& f, LT_REF const LtVec& v, LT_REF const LtVec& o, float ratio, LT_REF float& pdf)
{
    pdf = 0.f;
    if (v.z*o.z <= 0.f || ltSmooth(f)) return 0.f;
    const LtVec h = ltUnit(ltVec(v.x + o.x, v.y + o.y, v.z + o.z));
    const float c = ltDot(v, h);
    if (c <= 1.e-6f) return 0.f;
    float t;
    const float F = ltFresnel(c, ratio, t);
    pdf = F * ltFacets(f, v, h, c) / (4.f*c);
    return pdf * ltSmith(f, o) / std::abs(o.z);
}

// Light comes from v and leaves along o on the other side. Energy per solid angle
// without the cosine of o. The density belongs to a forced crossing.
inline float
ltTransmit(LT_REF const LtInterface& f, LT_REF const LtVec& v, LT_REF const LtVec& o, float ratio, LT_REF float& pdf)
{
    pdf = 0.f;
    if (v.z*o.z >= 0.f || ltSmooth(f)) return 0.f;
    LtVec m = ltUnit(ltVec(ratio*v.x + o.x, ratio*v.y + o.y, ratio*v.z + o.z));
    if (m.z*v.z < 0.f) m = ltNeg(m);
    const float c = ltDot(v, m), u = -ltDot(o, m);
    if (c <= 1.e-6f || u <= 1.e-6f) return 0.f;
    float t;
    const float F = ltFresnel(c, ratio, t);
    if (F >= 1.f) return 0.f;
    const float q = ratio*c - u;
    pdf = ltFacets(f, v, m, c) * u / std::max(q*q, 1.e-12f);
    return (1.f - F) * pdf * ltSmith(f, o) / std::abs(o.z);
}

// Share of the light that particles remove per millimetre along d
inline float ltArea(LT_REF const LtLayer& l, LT_REF const LtVec& d)
{
    return l.particles == 0 ? 1.f : microflakeArea(l.flake, d.x, d.y, d.z);
}

// d is the direction of travel, o the next one
inline float ltPhase(LT_REF const LtLayer& l, LT_REF const LtVec& d, LT_REF const LtVec& o)
{
    if (l.particles == 0) {
        const float q = std::max(1.f + l.g*l.g - 2.f*l.g*ltDot(d, o), 1.e-8f);
        return (1.f - l.g*l.g) / (4.f*LT_PI*q*std::sqrt(q));
    }
    const LtVec h = ltUnit(ltVec(o.x - d.x, o.y - d.y, o.z - d.z));
    return 0.25f * microflakeNormals(l.flake, h.x, h.y, h.z) / microflakeArea(l.flake, d.x, d.y, d.z);
}

inline LtVec ltPhaseSample(LT_REF const LtLayer& l, LT_REF const LtVec& d, float u, float v)
{
    LtVec o;
    if (l.particles != 0) {
        microflakeSample(l.flake, -d.x, -d.y, -d.z, u, v, o.x, o.y, o.z);
        return ltUnit(o);
    }
    float c = 1.f - 2.f*u;
    if (std::abs(l.g) > 1.e-3f) {
        const float q = (1.f - l.g*l.g) / (1.f - l.g + 2.f*l.g*u);
        c = std::min(std::max((1.f + l.g*l.g - q*q) / (2.f*l.g), -1.f), 1.f);
    }
    const float s = std::sqrt(std::max(1.f - c*c, 0.f)), phi = 2.f*LT_PI*v;
    const float p = s*std::cos(phi), q = s*std::sin(phi);
    // Orthonormal frame around d
    const float sign = d.z < 0.f ? -1.f : 1.f;
    const float a = -1.f / (sign + d.z);
    const float b = d.x*d.y*a;
    return ltUnit(ltVec(p*(1.f + sign*d.x*d.x*a) + q*b + c*d.x,
                        p*sign*b + q*(sign + d.y*d.y*a) + c*d.y,
                        -p*sign*d.x - q*d.y + c*d.z));
}

inline LtColor ltDecay(LT_REF const LtLayer& l, float area, float length)
{
    return ltColor(std::exp(-(l.absorb.r + area*l.scatter.r)*length),
                   std::exp(-(l.absorb.g + area*l.scatter.g)*length),
                   std::exp(-(l.absorb.b + area*l.scatter.b)*length));
}

// Chance that the walk crosses this length without an event, over the channels
inline float ltSurvive(LT_REF const LtLayer& l, float area, float length)
{
    const float s = area*length;
    return (std::exp(-l.scatter.r*s) + std::exp(-l.scatter.g*s) + std::exp(-l.scatter.b*s)) * (1.f/3.f);
}

inline float ltBalance(float a, float b)
{
    if (!(a > 0.f)) return 0.f;
    const float q = b / a;
    return 1.f / (1.f + q*q);
}

// Light refracted down through all interfaces
struct LtChain
{
    LtVec d[LT_LAYERS];         // toward the light inside each layer
    LtColor weight[LT_LAYERS];  // radiance at the top of each layer
    float pdf[LT_LAYERS];       // of the last bent crossing, zero for a mirror
    float survive[LT_LAYERS];   // between that crossing and the top of the layer
    float area[LT_LAYERS];
};

// One estimate of the reflection times the cosine of wi. White, lossless layers
// return less than one only for light that rough interfaces send into each other.
inline LtColor
ltEval(LT_REF const LtStack& s, LT_REF const LtVec& wo, LT_REF const LtVec& wi, LT_REF LtUint& seed)
{
    LtColor sum = ltColor(0.f, 0.f, 0.f);
    if (wo.z <= 1.e-5f || wi.z <= 1.e-5f || s.count == 0) return sum;

    LtChain chain;
    LtVec x = wi;
    LtColor weight = ltColor(1.f, 1.f, 1.f);
    float above = 1.f, pdf = 0.f, survive = 1.f;
    int lit = 0;    // layers that the light reaches
    for (int j = 0; j < LT_LAYERS; ++j) {
        if (j < s.count && lit == j) {
            const float ior = s.layers[j].ior;
            bool alive = true;
            if (j > 0) {
                const float length = s.layers[j-1].mm / x.z;
                weight = ltMul(weight, ltDecay(s.layers[j-1], chain.area[j-1], length));
                survive *= ltSurvive(s.layers[j-1], chain.area[j-1], length);
            }
            if (ior != above) {
                const float r1 = ltRandom(seed), r2 = ltRandom(seed);
                const LtVec v = ltLocal(s.layers[j].top, x);
                const LtBounce b = ltBounce(s.layers[j].top, v, above/ior, true, 0.f, r1, r2);
                x = ltNeg(ltWorld(s.layers[j].top, b.o));
                alive = b.weight > 0.f && x.z > 1.e-4f;
                weight = ltScale(weight, b.weight * std::abs(v.z / b.o.z) * ltGain(s.layers[j].top, b.o, ior/above));
                pdf = b.pdf;
                survive = 1.f;
            }
            if (alive) {
                chain.d[j] = x;
                chain.weight[j] = weight;
                chain.pdf[j] = pdf;
                chain.survive[j] = survive;
                chain.area[j] = ltArea(s.layers[j], x);
                above = ior;
                lit = j + 1;
            }
        }
    }

    // The walk starts at the eye and is forced through the first interface.
    LtVec d = ltNeg(wo);
    LtColor w = ltColor(1.f, 1.f, 1.f);
    if (s.layers[0].ior != 1.f) {
        const float r1 = ltRandom(seed), r2 = ltRandom(seed);
        const LtBounce b = ltBounce(s.layers[0].top, ltLocal(s.layers[0].top, wo), 1.f/s.layers[0].ior, true, 0.f, r1, r2);
        if (!(b.weight > 0.f)) return sum;
        d = ltWorld(s.layers[0].top, b.o);
        w = ltScale(w, b.weight * ltGain(s.layers[0].top, wo, 1.f/s.layers[0].ior));
    }
    int i = 0;
    float depth = 0.f;
    bool fresh = false;     // no bent crossing since the last event
    float last = 0.f;       // its density and the chance to get here
    for (int step = 0; step < 2048; ++step) {
        if (std::abs(d.z) < 1.e-5f) return sum;
        const float gain = std::max(w.r, std::max(w.g, w.b));
        if (!(gain > 0.f)) return sum;
        if (step > 3) {
            const float keep = std::min(gain, step < 64 ? 1.f : 0.98f);
            if (ltRandom(seed) >= keep) return sum;
            w = ltScale(w, 1.f/keep);
        }

        LT_REF const LtLayer& l = s.layers[i];
        const float scale = 1.f / (l.ior*l.ior);
        const float length = std::max(d.z < 0.f ? l.mm - depth : depth, 0.f) / std::abs(d.z);
        const float most = std::max(l.scatter.r, std::max(l.scatter.g, l.scatter.b));
        if (most > 0.f && l.mm > 0.f) {
            const float area = ltArea(l, d);
            const float pick = ltRandom(seed) * 3.f;
            const float rate = area * (pick < 1.f ? l.scatter.r : (pick < 2.f ? l.scatter.g : l.scatter.b));
            const float flight = rate > 0.f ? -std::log(1.f - ltRandom(seed)) / rate : 1.e30f;
            const float path = std::min(flight, length);
            w = ltMul(w, ltDecay(l, area, path));
            if (flight < length) {
                const LtColor e = ltColor(area*l.scatter.r, area*l.scatter.g, area*l.scatter.b);
                const float p = (e.r*std::exp(-e.r*path) + e.g*std::exp(-e.g*path) + e.b*std::exp(-e.b*path)) * (1.f/3.f);
                w = ltScale(ltMul(w, e), 1.f/std::max(p, 1.e-30f));
                depth = std::min(std::max(depth - d.z*path, 0.f), l.mm);
                if (lit > i) {
                    const LtVec u = chain.d[i];
                    const float up = depth / u.z;
                    const float f = ltPhase(l, d, u);
                    float share = 1.f;
                    if (chain.pdf[i] > 0.f)
                        share = ltBalance(chain.pdf[i], f * ltSurvive(l, chain.area[i], up) * chain.survive[i]);
                    const LtColor c = ltMul(ltMul(w, chain.weight[i]), ltDecay(l, chain.area[i], up));
                    const float k = f * share * scale;
                    sum.r += c.r*k;
                    sum.g += c.g*k;
                    sum.b += c.b*k;
                }
                const float r1 = ltRandom(seed), r2 = ltRandom(seed);
                const LtVec o = ltPhaseSample(l, d, r1, r2);
                last = ltPhase(l, d, o);
                d = o;
                fresh = true;
                continue;
            }
            const float p = ltSurvive(l, area, length);
            w = ltScale(w, 1.f/std::max(p, 1.e-30f));
            last *= p;
        } else {
            w = ltMul(w, ltDecay(l, 0.f, length));
        }

        const bool down = d.z < 0.f;
        if (down && i + 1 == s.count) {
            // Pigment or metal
            const LtVec v = ltNeg(d);
            const float up = lit > i ? l.mm / chain.d[i].z : 0.f;
            if (s.metal) {
                const LtVec lv = ltLocal(s.base, v);
                w = ltScale(w, ltGain(s.base, lv, 0.f));
                if (lit > i) {
                    float density;
                    const LtVec lo = ltLocal(s.base, chain.d[i]);
                    const float f = ltReflect(s.base, lv, lo, 0.f, density);
                    if (f > 0.f) {
                        const LtVec h = ltUnit(ltVec(lv.x + lo.x, lv.y + lo.y, lv.z + lo.z));
                        const float c = ltDot(lv, h);
                        float share = 1.f;
                        if (chain.pdf[i] > 0.f)
                            share = ltBalance(chain.pdf[i], density * ltSurvive(l, chain.area[i], up) * chain.survive[i]);
                        const LtColor a = ltMul(ltMul(w, chain.weight[i]), ltDecay(l, chain.area[i], up));
                        const float k = f * share * scale * std::abs(lo.z);
                        sum.r += a.r * k * ltConductor(c, s.eta.r, s.k.r);
                        sum.g += a.g * k * ltConductor(c, s.eta.g, s.k.g);
                        sum.b += a.b * k * ltConductor(c, s.eta.b, s.k.b);
                    }
                }
                // A ratio of zero reflects everything, the color follows below.
                const float r1 = ltRandom(seed), r2 = ltRandom(seed);
                const LtBounce b = ltBounce(s.base, lv, 0.f, false, -1.f, r1, r2);
                if (!(b.weight > 0.f)) return sum;
                const LtVec h = ltUnit(ltVec(lv.x + b.o.x, lv.y + b.o.y, lv.z + b.o.z));
                const float c = ltDot(lv, h);
                w = ltScale(ltMul(w, ltColor(ltConductor(c, s.eta.r, s.k.r), ltConductor(c, s.eta.g, s.k.g),
                                             ltConductor(c, s.eta.b, s.k.b))), b.weight);
                last = b.pdf;
                d = ltWorld(s.base, b.o);
                if (d.z <= 0.f) return sum;
            } else {
                w = ltMul(w, s.albedo);
                if (lit > i) {
                    const float density = chain.d[i].z / LT_PI;
                    float share = 1.f;
                    if (chain.pdf[i] > 0.f)
                        share = ltBalance(chain.pdf[i], density * ltSurvive(l, chain.area[i], up) * chain.survive[i]);
                    const LtColor a = ltMul(ltMul(w, chain.weight[i]), ltDecay(l, chain.area[i], up));
                    const float k = density * share * scale;
                    sum.r += a.r*k;
                    sum.g += a.g*k;
                    sum.b += a.b*k;
                }
                const float r1 = ltRandom(seed), phi = 2.f*LT_PI*ltRandom(seed);
                const float r = std::sqrt(r1), z = std::sqrt(std::max(1.f - r1, 0.f));
                d = ltVec(r*std::cos(phi), r*std::sin(phi), z);
                last = z / LT_PI;
            }
            fresh = true;
            depth = l.mm;
            continue;
        }

        // An interface. Matching media do not bend the path.
        const int j = down ? i + 1 : i;
        const float outer = j > 0 ? s.layers[j-1].ior : 1.f;
        const float inner = s.layers[j].ior;
        if (outer != inner) {
            LT_REF const LtInterface& f = s.layers[j].top;
            const LtVec v = ltLocal(f, ltNeg(d));
            w = ltScale(w, ltGain(f, v, down ? outer/inner : inner/outer));
            if (down && lit > i) {
                float density;
                const LtVec u = chain.d[i];
                const LtVec lu = ltLocal(f, u);
                const float value = ltReflect(f, v, lu, outer/inner, density);
                if (value > 0.f) {
                    const float up = l.mm / u.z;
                    float share = 1.f;
                    if (chain.pdf[i] > 0.f)
                        share = ltBalance(chain.pdf[i], density * ltSurvive(l, chain.area[i], up) * chain.survive[i]);
                    const LtColor a = ltMul(ltMul(w, chain.weight[i]), ltDecay(l, chain.area[i], up));
                    const float k = value * share * scale * std::abs(lu.z);
                    sum.r += a.r*k;
                    sum.g += a.g*k;
                    sum.b += a.b*k;
                }
            }
            if (!down && fresh && lit >= j) {
                // Evaluate the crossing toward the refracted light
                float density;
                LtVec u = wi;
                if (j > 0) u = chain.d[j-1];
                const LtVec lu = ltLocal(f, u);
                const float value = ltTransmit(f, lu, v, outer/inner, density);
                if (value > 0.f) {
                    LtColor a = w;
                    if (j > 0) {
                        LT_REF const LtLayer& o = s.layers[j-1];
                        a = ltMul(ltMul(a, chain.weight[j-1]), ltDecay(o, chain.area[j-1], o.mm / u.z));
                    }
                    const float k = value * ltBalance(last, density) * scale * std::abs(lu.z);
                    sum.r += a.r*k;
                    sum.g += a.g*k;
                    sum.b += a.b*k;
                }
            }
            const float r0 = ltRandom(seed), r1 = ltRandom(seed), r2 = ltRandom(seed);
            const LtBounce b = ltBounce(f, v, down ? outer/inner : inner/outer, false, r0, r1, r2);
            if (!(b.weight > 0.f)) return sum;
            w = ltScale(w, b.weight);
            d = ltWorld(f, b.o);
            if (d.z * (down == b.reflected ? 1.f : -1.f) <= 0.f) return sum;
            fresh = b.reflected;
            last = b.pdf;
            if (b.reflected) {
                depth = down ? l.mm : 0.f;
                continue;
            }
        }
        i = down ? i + 1 : i - 1;
        if (i < 0) return sum;
        depth = down ? 0.f : s.layers[i].mm;
    }
    return sum;
}

// Flat description of a shading point. The shader fills it and the lobe reads it.
// Interfaces take 8 floats: normal, tangent, widths. Three layers of LT_STRIDE
// floats follow the header: interface, coverage, index, mm, absorption,
// scattering, phase, particles, their axis and roughness.
#define LT_HEADER 32
#define LT_STRIDE 24
#define LT_FLOATS (LT_HEADER + LT_LAYERS*LT_STRIDE)
#define LT_COUNT 0
#define LT_METAL 1
#define LT_ALBEDO 2
#define LT_ETA 5
#define LT_K 8
#define LT_FLUX 11
#define LT_BASE 16
inline LtUint ltBits(float x) 
{
#ifdef __METAL_VERSION__
    return as_type<LtUint>(x);
#else
    union { float f; LtUint i; } u;
    u.f = x;
    return u.i;
#endif
}

inline LtInterface ltFace(LT_REF const float* p, int o)
{
    LtInterface f;
    f.z = ltVec(p[o], p[o+1], p[o+2]);
    f.x = ltVec(p[o+3], p[o+4], p[o+5]);
    f.y = ltVec(f.z.y*f.x.z - f.z.z*f.x.y, f.z.z*f.x.x - f.z.x*f.x.z, f.z.x*f.x.y - f.z.y*f.x.x);
    f.ax = p[o+6];
    f.ay = p[o+7];
    return f;
}

// Holes go through whole layers. Every estimate draws one of the columns that has
// at least one layer. The returned share of the surface has such a column.
inline float ltColumn(LT_REF const float* p, LT_REF LtUint& seed, LT_REF LtStack& s)
{
    const int count = (int)p[LT_COUNT];
    float bare = 1.f;
    for (int j = 0; j < LT_LAYERS; ++j)
        if (j < count) bare *= 1.f - p[LT_HEADER + j*LT_STRIDE + 8];
    s.count = 0;
    s.metal = p[LT_METAL] > 0.f;
    s.albedo = ltColor(p[LT_ALBEDO], p[LT_ALBEDO+1], p[LT_ALBEDO+2]);
    s.eta = ltColor(p[LT_ETA], p[LT_ETA+1], p[LT_ETA+2]);
    s.k = ltColor(p[LT_K], p[LT_K+1], p[LT_K+2]);
    s.base = ltFace(p, LT_BASE);
    float choice = bare > 0.f ? ltRandom(seed) * (1.f - bare) : 0.f, gaps = 1.f;
    for (int j = 0; j < LT_LAYERS; ++j) {
        if (j < count) {
            const int o = LT_HEADER + j*LT_STRIDE;
            const float mask = p[o+8];
            bool present = true;
            if (mask < 1.f) {
                if (s.count == 0) {
                    const float mass = gaps * mask;
                    gaps *= 1.f - mask;
                    present = choice < mass || j + 1 == count;
                    if (!present) choice -= mass;
                } else {
                    present = ltRandom(seed) < mask;
                }
            }
            if (present) {
                LtLayer l;
                l.top = ltFace(p, o);
                l.ior = p[o+9];
                l.mm = p[o+10];
                l.absorb = ltColor(p[o+11], p[o+12], p[o+13]);
                l.scatter = ltColor(p[o+14], p[o+15], p[o+16]);
                l.g = p[o+17];
                l.particles = (int)p[o+18];
                microflakeInit(l.flake, l.particles == 2, p[o+19], p[o+20], p[o+21], p[o+22], 1.f);
                s.layers[s.count] = l;
                s.count = s.count + 1;
            }
        }
    }
    return 1.f - bare;
}

// Width of a buried reflection seen from outside. Refraction widens it by the
// index, and both crossings add their own blur.
inline void ltGlossy(LT_REF const float* p, int slot, int count, LT_REF LtInterface& f)
{
    f = ltFace(p, slot < count ? LT_HEADER + slot*LT_STRIDE : LT_BASE);
    const float ior = p[LT_HEADER + (slot - 1)*LT_STRIDE + 9];
    float blur = 0.f;
    for (int j = 0; j < LT_LAYERS; ++j) {
        if (j < slot) {
            const int o = LT_HEADER + j*LT_STRIDE;
            const float step = p[o+9] - (j > 0 ? p[o - LT_STRIDE + 9] : 1.f);
            blur += 0.5f * step*step * p[o+6]*p[o+7];
        }
    }
    f.ax = std::min(std::sqrt(ior*ior*f.ax*f.ax + blur), 1.f);
    f.ay = std::min(std::sqrt(ior*ior*f.ay*f.ay + blur), 1.f);
}

// Shares of a cosine lobe and of one glossy lobe for each buried reflector.
inline void ltShares(LT_REF const float* p, LT_REF float* shares)
{
    const int count = (int)p[LT_COUNT];
    const bool metal = p[LT_METAL] > 0.f;
    float cloud = 0.f;
    for (int j = 0; j < LT_LAYERS; ++j)
        if (j < count) {
            const int o = LT_HEADER + j*LT_STRIDE;
            cloud += p[o+8] * p[o+10] * std::max(p[o+14], std::max(p[o+15], p[o+16]));
        }
    const float haze = cloud / (cloud + 1.f);
    float total = metal ? 0.15f + haze : 0.1f + (p[LT_ALBEDO] + p[LT_ALBEDO+1] + p[LT_ALBEDO+2]) * (1.f/3.f) + haze;
    shares[0] = total;
    for (int j = 1; j <= LT_LAYERS; ++j) {
        shares[j] = 0.f;
        if (j < count) {
            const float a = p[LT_HEADER + (j-1)*LT_STRIDE + 9], b = p[LT_HEADER + j*LT_STRIDE + 9];
            const float r = (a - b)/(a + b);
            if (a != b) shares[j] = (0.02f + 2.f*r*r) * p[LT_HEADER + j*LT_STRIDE + 8];
        } else if (j == count && metal) {
            shares[j] = 1.f;
        }
        total += shares[j];
    }
    for (int j = 0; j <= LT_LAYERS; ++j) shares[j] = shares[j] / total;
}

inline float ltGlossyPdf(LT_REF const LtInterface& f, LT_REF const LtVec& o, LT_REF const LtVec& i)
{
    const LtVec v = ltLocal(f, o), l = ltLocal(f, i);
    if (v.z <= 0.f) return 0.f;
    const LtVec h = ltUnit(ltVec(v.x + l.x, v.y + l.y, v.z + l.z));
    const float c = ltDot(v, h);
    return h.z > 0.f && c > 1.e-6f ? ltFacets(f, v, h, c) / (4.f*c) : 0.f;
}

inline LtVec ltGlossySample(LT_REF const LtInterface& f, LT_REF const LtVec& o, float r1, float r2)
{
    const LtVec v = ltLocal(f, o);
    if (v.z <= 0.f) return ltVec(0.f, 0.f, -1.f);
    const LtVec h = ltFacet(f, v, r1, r2);
    const float c = 2.f*ltDot(v, h);
    return ltWorld(f, ltVec(c*h.x - v.x, c*h.y - v.y, c*h.z - v.z));
}

// A single walk can carry light far outside the average highlight. A wide lobe
// keeps those directions from becoming bright specks.
#define LT_WIDE 0.3f
inline void ltWiden(LT_REF LtInterface& f)
{
    f.ax = std::min(2.f*f.ax + 0.25f, 1.f);
    f.ay = std::min(2.f*f.ay + 0.25f, 1.f);
}

inline float ltPdf(LT_REF const float* p, LT_REF const LtVec& wo, LT_REF const LtVec& wi)
{
    if (wo.z <= 0.f || wi.z <= 0.f) return 0.f;
    float shares[LT_LAYERS + 1];
    ltShares(p, shares);
    float pdf = shares[0] * wi.z * (1.f/LT_PI);
    const int count = (int)p[LT_COUNT];
    for (int j = 1; j <= LT_LAYERS; ++j) {
        if (shares[j] > 0.f) {
            LtInterface f;
            ltGlossy(p, j, count, f);
            pdf += shares[j] * (1.f - LT_WIDE) * ltGlossyPdf(f, wo, wi);
            ltWiden(f);
            pdf += shares[j] * LT_WIDE * ltGlossyPdf(f, wo, wi);
        }
    }
    return pdf;
}

inline LtVec ltSample(LT_REF const float* p, LT_REF const LtVec& wo, float r1, float r2)
{
    float shares[LT_LAYERS + 1];
    ltShares(p, shares);
    if (r1 < shares[0]) {
        const float r = std::sqrt(r2), phi = 2.f*LT_PI*r1/shares[0];
        return ltVec(r*std::cos(phi), r*std::sin(phi), std::sqrt(std::max(1.f - r2, 0.f)));
    }
    float u = r1 - shares[0];
    int slot = 0;
    float share = 1.f;
    for (int j = 1; j <= LT_LAYERS; ++j) {
        if (shares[j] > 0.f && (slot == 0 || u >= share)) {
            if (slot != 0) u -= share;
            slot = j;
            share = shares[j];
        }
    }
    if (slot == 0) return ltVec(0.f, 0.f, -1.f);
    LtInterface f;
    ltGlossy(p, slot, (int)p[LT_COUNT], f);
    u = std::min(u/share, 0.9999999f);
    if (u < LT_WIDE) {
        ltWiden(f);
        u = u / LT_WIDE;
    } else {
        u = std::min((u - LT_WIDE) / (1.f - LT_WIDE), 0.9999999f);
    }
    return ltGlossySample(f, wo, u, r2);
}

// Reflection times cosine. The directions are the only random seed, so a render
// repeats exactly and every camera sample gets an independent walk.
inline LtColor ltReflection(LT_REF const float* p, LT_REF const LtVec& wo, LT_REF const LtVec& wi)
{
    LtUint seed = ltHash(ltHash(ltHash(ltBits(wo.x), ltBits(wo.y)), ltHash(ltBits(wo.z), ltBits(wi.x))),
                         ltHash(ltBits(wi.y), ltBits(wi.z)));
    // Reflections of metal through a rough coat vary most from walk to walk.
    const int walks = p[LT_METAL] > 0.f ? 4 : 1;
    LtColor sum = ltColor(0.f, 0.f, 0.f);
    for (int n = 0; n < 4; ++n) {
        if (n < walks) {
            LtStack s;
            const float covered = ltColumn(p, seed, s);
            const LtColor c = ltEval(s, wo, wi, seed);
            sum.r += c.r * covered;
            sum.g += c.g * covered;
            sum.b += c.b * covered;
        }
    }
    return ltScale(sum, 1.f/walks);
}

} // namespace shading
} // namespace moonray
