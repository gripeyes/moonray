// SPDX-License-Identifier: Apache-2.0
#pragma once

// Nearly uniform solid angle sampling of a disk with an exact density. Guillen
// et al. 2017 (Area-Preserving Parameterizations for Spherical Ellipses) invert
// elliptic integrals for this. Here the azimuth is first stretched so that the
// remaining weight stays between one half and one, then drawn from a few linear
// segments. Any difference to the exact weight is part of the density.

#if defined(__METAL_VERSION__)
#define MOONRAY_DISK_REF thread
#else
#define MOONRAY_DISK_REF
#endif

#ifndef ISPC
#ifndef __METAL_VERSION__
#include <algorithm>
#include <cmath>
#endif
namespace moonray {
namespace pbr {
#endif

#define SPHERICAL_DISK_SEGMENTS 4

struct SphericalDisk
{
    float x, y, z;              // axis of the elliptical cone in light space
    float ex, ey, ez;           // narrow direction, the wide one is cross(axis, e)
    float a, b;                 // tangents of the wide and narrow half angles
    float cosA2, cosB2;         // squared cosines of both half angles
    float sinA2, sinB2;
    float weight[SPHERICAL_DISK_SEGMENTS + 1];
    float total;                // zero when area sampling is the better choice
    float scale;                // solid angle per unit of weight
};

// One minus the cosine of the cone's half angle in the stretched azimuth.
static inline float
sphericalDiskHeight(MOONRAY_DISK_REF const SphericalDisk& s, float c2, MOONRAY_DISK_REF float& cosine)
{
#if !defined(ISPC) && !defined(__METAL_VERSION__)
    using std::sqrt;
#endif
    cosine = sqrt(c2 * s.cosA2 + (1.f - c2) * s.cosB2);
    return (c2 * s.sinA2 + (1.f - c2) * s.sinB2) / (1.f + cosine);
}

// The position is in the local space of a disk of radius one at the origin.
// Draws and reverse hits must make the same choice, so it depends on nothing else.
static inline void
sphericalDiskInit(MOONRAY_DISK_REF SphericalDisk& s, float px, float py, float pz)
{
#if !defined(ISPC) && !defined(__METAL_VERSION__)
    using std::abs;
    using std::sqrt;
#endif
    s.total = 0.f;
    const float d2 = px*px + py*py;
    const float h2 = pz*pz;
    // Beyond four radii both densities are nearly the same.
    if (d2 + h2 > 16.f || !(h2 > 1.e-12f)) return;

    // The disk's cone in the plane through the point and the disk's axis. Its two
    // eigenvalues multiply to -h2. Take the larger first to avoid cancellation.
    const float trace = d2 + h2 - 1.f;
    const float root = sqrt(trace*trace + 4.f*h2);
    const float m = trace > 0.f ? 2.f*h2 / (root + trace) : .5f * (root - trace);

    s.cosA2 = h2 / (h2 + m);
    s.sinA2 = m / (h2 + m);
    s.cosB2 = h2 / (h2 + m*m);
    s.sinB2 = m*m / (h2 + m*m);
    const float h = sqrt(h2);
    s.a = sqrt(m) / h;
    s.b = m / h;
    s.scale = m * sqrt(m) / sqrt((h2 + m) * (h2 + m*m));

    const float d = sqrt(d2);
    const float cx = d > 1.e-6f ? px / d : 1.f;
    const float cy = d > 1.e-6f ? py / d : 0.f;
    const float side = pz > 0.f ? -1.f : 1.f;
    const float across = d * h;
    const float along = h2 + m;
    const float inv = 1.f / sqrt(across*across + along*along);
    s.x = -across * inv * cx;
    s.y = -across * inv * cy;
    s.z = along * inv * side;
    s.ex = along * inv * cx;
    s.ey = along * inv * cy;
    s.ez = across * inv * side;

    // Squared cosines of the segment ends
#ifndef __METAL_VERSION__
    static
#endif
    const float ends[SPHERICAL_DISK_SEGMENTS + 1] = {1.f, .85355339f, .5f, .14644661f, 0.f};
    float sum = 0.f;
    for (int i = 0; i <= SPHERICAL_DISK_SEGMENTS; ++i) {
        const float cosine = sqrt(ends[i] * s.cosA2 + (1.f - ends[i]) * s.cosB2);
        s.weight[i] = 1.f / (1.f + cosine);
        sum += (i == 0 || i == SPHERICAL_DISK_SEGMENTS) ? .5f * s.weight[i] : s.weight[i];
    }
    const float width = 1.57079632679f / SPHERICAL_DISK_SEGMENTS;
    // Slivers lose their float precision and gain nothing.
    if (4.f * s.scale * sum * width > 1.e-3f) s.total = sum;
}

// Density per solid angle for a stretched azimuth given by segment and fraction.
static inline float
sphericalDiskDensity(MOONRAY_DISK_REF const SphericalDisk& s, float drawn, float cosine)
{
    const float width = 1.57079632679f / SPHERICAL_DISK_SEGMENTS;
    return drawn * (1.f + cosine) / (4.f * width * s.total * s.scale);
}

// Point on the disk and the density of its direction.
static inline float
sphericalDiskSample(MOONRAY_DISK_REF const SphericalDisk& s, float px, float py, float pz, float u, float v,
                         MOONRAY_DISK_REF float& x, MOONRAY_DISK_REF float& y)
{
#if !defined(ISPC) && !defined(__METAL_VERSION__)
    using std::abs;
    using std::cos;
    using std::max;
    using std::min;
    using std::sin;
    using std::sqrt;
#endif
    // Quadrants alternate their direction so that neighbours stay neighbours.
    const float turn = 4.f * min(max(u, 0.f), .9999999f);
    const int quadrant = (int)turn;
    const float part = turn - quadrant;
    float rest = ((quadrant & 1) ? 1.f - part : part) * s.total;
    int k = 0;
    float w0 = s.weight[0];
    float w1 = s.weight[1];
    for (int i = 1; i < SPHERICAL_DISK_SEGMENTS; ++i) {
        const float area = .5f * (w0 + w1);
        if (k == i - 1 && rest > area) {
            rest -= area;
            k = i;
            w0 = w1;
            w1 = s.weight[i + 1];
        }
    }
    const float slope = w1 - w0;
    const float f = min(2.f * rest / (w0 + sqrt(max(w0*w0 + 2.f * slope * rest, 0.f))), 1.f);
    const float drawn = w0 + slope * f;

    const float psi = (k + f) * (1.57079632679f / SPHERICAL_DISK_SEGMENTS);
    const float cp = cos(psi);
    const float sp = sin(psi);
    float cosine;
    const float height = sphericalDiskHeight(s, cp*cp, cosine);
    const float drop = v * height;
    const float sine = sqrt(drop * (2.f - drop));

    // tan(narrow, wide) follows from the stretch, see the density below
    const float stretch = sqrt(s.cosB2 / s.cosA2);
    float wide = s.a * cp;
    float narrow = s.b * stretch * sp;
    const float inv = sine / sqrt(wide*wide + narrow*narrow);
    wide *= (quadrant == 1 || quadrant == 2) ? -inv : inv;
    narrow *= quadrant >= 2 ? -inv : inv;

    const float axis = 1.f - drop;
    const float wx = s.y * s.ez - s.z * s.ey;
    const float wy = s.z * s.ex - s.x * s.ez;
    const float wz = s.x * s.ey - s.y * s.ex;
    const float dx = axis * s.x + narrow * s.ex + wide * wx;
    const float dy = axis * s.y + narrow * s.ey + wide * wy;
    const float dz = axis * s.z + narrow * s.ez + wide * wz;
    const float t = abs(pz) / max(abs(dz), 1.e-9f);
    x = px + t * dx;
    y = py + t * dy;
    const float r2 = x*x + y*y;
    if (r2 > 1.f) {
        const float r = 1.f / sqrt(r2);
        x *= r;
        y *= r;
    }
    return sphericalDiskDensity(s, drawn, cosine);
}

// Density of a direction, in light space, that hits the disk.
static inline float
sphericalDiskPdf(MOONRAY_DISK_REF const SphericalDisk& s, float dx, float dy, float dz)
{
#if !defined(ISPC) && !defined(__METAL_VERSION__)
    using std::abs;
    using std::atan2;
    using std::max;
    using std::min;
    using std::sqrt;
#endif
    const float wx = s.y * s.ez - s.z * s.ey;
    const float wy = s.z * s.ex - s.x * s.ez;
    const float wz = s.x * s.ey - s.y * s.ex;
    const float stretch = sqrt(s.cosB2 / s.cosA2);
    const float cp = abs(dx*wx + dy*wy + dz*wz) * s.b * stretch;
    const float sp = abs(dx*s.ex + dy*s.ey + dz*s.ez) * s.a;
    const float len2 = cp*cp + sp*sp;
    const float c2 = len2 > 0.f ? cp*cp / len2 : 1.f;
    const float at = len2 > 0.f ? atan2(sp, cp) * (SPHERICAL_DISK_SEGMENTS / 1.57079632679f) : 0.f;
    const int k = min(max((int)at, 0), SPHERICAL_DISK_SEGMENTS - 1);
    float w0 = s.weight[0];
    float w1 = s.weight[1];
    for (int i = 1; i < SPHERICAL_DISK_SEGMENTS; ++i) {
        if (k == i) {
            w0 = s.weight[i];
            w1 = s.weight[i + 1];
        }
    }
    float cosine;
    sphericalDiskHeight(s, c2, cosine);
    return sphericalDiskDensity(s, w0 + (w1 - w0) * (at - k), cosine);
}

#ifndef ISPC
} // namespace pbr
} // namespace moonray
#endif

#undef MOONRAY_DISK_REF
