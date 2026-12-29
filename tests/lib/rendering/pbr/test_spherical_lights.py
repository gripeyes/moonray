# SPDX-License-Identifier: Apache-2.0
"""Check solid angle sampling of disks and triangles and the cosine warp in C++ and ISPC without a full build."""
import os
from pathlib import Path
import subprocess
import tempfile

VECTOR = '''
#pragma once
#include <cmath>
namespace scene_rdl2 { namespace math {
struct Vec3f { float x, y, z; Vec3f() {} Vec3f(float a, float b, float c): x(a), y(b), z(c) {} };
inline Vec3f operator+(Vec3f a, Vec3f b) { return {a.x+b.x, a.y+b.y, a.z+b.z}; }
inline Vec3f operator-(Vec3f a, Vec3f b) { return {a.x-b.x, a.y-b.y, a.z-b.z}; }
inline Vec3f operator*(Vec3f a, float s) { return {a.x*s, a.y*s, a.z*s}; }
inline float dot(Vec3f a, Vec3f b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
inline Vec3f cross(Vec3f a, Vec3f b) { return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x}; }
inline float length(Vec3f a) { return std::sqrt(dot(a, a)); }
}}
'''

ISPC = '''
typedef float<3> Vec3f;
static inline Vec3f Vec3f_ctor(float a, float b, float c) { Vec3f v = {a, b, c}; return v; }
static inline float dot(Vec3f a, Vec3f b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
static inline Vec3f cross(Vec3f a, Vec3f b) {
    return Vec3f_ctor(a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x);
}
static inline float length(Vec3f a) { return sqrt(dot(a, a)); }
#include "SphericalDisk.hh"
#include "SphericalRectangle.hh"
#include "SphericalTriangle.hh"
export void disk(uniform int n, uniform float px, uniform float py, uniform float pz, uniform const float u[],
                 uniform const float v[], uniform float x[], uniform float y[], uniform float pdf[]) {
    foreach (i = 0 ... n) {
        SphericalDisk s;
        const float qx = px;
        sphericalDiskInit(s, qx, py, pz);
        float a, b;
        pdf[i] = sphericalDiskSample(s, qx, py, pz, u[i], v[i], a, b);
        x[i] = a;
        y[i] = b;
    }
}
export void triangle(uniform int n, uniform const float c[], uniform const float u[], uniform const float v[],
                     uniform float x[], uniform float y[], uniform float pdf[]) {
    foreach (i = 0 ... n) {
        const Vec3f p = Vec3f_ctor(c[0], c[1], c[2]), q = Vec3f_ctor(c[3], c[4], c[5]), r = Vec3f_ctor(c[6], c[7], c[8]);
        const float angle = sphericalTriangleAngle(p, q, r);
        float a, b;
        sphericalTriangleSample(p, q, r, angle, u[i], v[i], a, b);
        x[i] = a;
        y[i] = b;
        pdf[i] = 1.f / angle;
    }
}
export void warp(uniform int n, uniform const float c[], uniform const float u[], uniform const float v[],
                 uniform float x[], uniform float y[], uniform float pdf[]) {
    foreach (i = 0 ... n) {
        SphericalRectangle s;
        const float px = c[0];
        sphericalRectangleInit(s, px, c[1], c[2], c[3], c[4]);
        CosineWarp w;
        cosineWarpInit(w, s, c[5], c[6], -c[7] * c[2]);
        float a = u[i], b = v[i], p, q;
        cosineWarpSample(w, a, b);
        pdf[i] = cosineWarpPdf(w, a, b) / s.solidAngle;
        sphericalRectangleSample(s, a, b, p, q);
        x[i] = p;
        y[i] = q;
    }
}
'''

TEST = '''
#include "vector.h"
#include "SphericalDisk.hh"
#include "SphericalRectangle.hh"
#include "SphericalTriangle.hh"
#include "lights.h"
#undef NDEBUG
#include <cassert>
#include <cstdio>
#include <functional>
#include <vector>
using namespace moonray::pbr;
using scene_rdl2::math::Vec3f;

constexpr int side = 512, n = side*side;
std::vector<float> U(n), V(n), X(n), Y(n), P(n);
struct Worst { double moment = 0, reverse = 0, vector = 0, spread = 1, noise = 0; };

// Moments of the direction, each drawn sample weighted by one over its density.
static void features(double x, double y, double z, double* f) {
    const double d = std::sqrt(x*x + y*y + z*z);
    f[0] = 1; f[1] = x/d; f[2] = y/d; f[3] = std::abs(z)/d; f[4] = x*y/(d*d);
}

static void compare(Worst& worst, const double* got, const double* want) {
    for (int k = 0; k < 5; ++k) worst.moment = std::max(worst.moment, std::abs(got[k] - want[k]) / want[0]);
}

int main() {
    for (int i = 0; i < n; ++i) { U[i] = (i%side + .5f)/side; V[i] = (i/side + .5f)/side; }

    Worst disk;
    const float disks[][3] = {{0,0,1}, {0,0,.02f}, {.5f,.3f,-.4f}, {.95f,0,.05f}, {1.f,0,.01f}, {1.05f,0,.02f},
                              {0,2,.5f}, {2,2,2}, {3,0,.2f}, {.7f,-.7f,-.001f}, {0,0,3.9f}, {.3f,0,1.e-4f}};
    for (const auto& p : disks) {
        SphericalDisk s;
        sphericalDiskInit(s, p[0], p[1], p[2]);
        assert(s.total > 0);
        ispc::disk(n, p[0], p[1], p[2], U.data(), V.data(), X.data(), Y.data(), P.data());
        double got[5] = {}, want[5] = {}, low = 1e30, high = 0;
        for (int i = 0; i < n; ++i) {
            float x, y;
            const float pdf = sphericalDiskSample(s, p[0], p[1], p[2], U[i], V[i], x, y);
            assert(std::isfinite(x) && std::isfinite(y) && x*x + y*y <= 1.00001f && pdf > 0);
            const double a = x - p[0], b = y - p[1], d = std::sqrt(a*a + b*b + p[2]*p[2]);
            const float back = sphericalDiskPdf(s, a/d, b/d, -p[2]/d);
            disk.reverse = std::max(disk.reverse, std::abs(back/double(pdf) - 1));
            const double va = X[i] - p[0], vb = Y[i] - p[1], vd = std::sqrt(va*va + vb*vb + p[2]*p[2]);
            disk.vector = std::max({disk.vector, std::abs(a/d - va/vd), std::abs(b/d - vb/vd), std::abs(P[i]/double(pdf) - 1)});
            double f[5];
            features(a, b, p[2], f);
            for (int k = 0; k < 5; ++k) got[k] += f[k]/pdf/n;
            low = std::min<double>(low, pdf);
            high = std::max<double>(high, pdf);
        }
        disk.spread = std::max(disk.spread, high/low);
        // Polar around the point's foot resolves near contact: x = z tan(t).
        const double z = std::abs(double(p[2])), r = std::hypot(p[0], p[1]);
        const double base = std::atan2(-p[1], -p[0]);
        constexpr int mt = 2000, mp = 2000;
        const double reach = r < 1 ? M_PI : std::asin(1/r);
        for (int j = 0; j < mp; ++j) {
            // Substitute the azimuth to soften the ends of the chord
            const double c = M_PI*(j + .5)/mp, phi = -std::cos(c)*reach, dphi = std::sin(c)*reach*M_PI/mp;
            const double mid = r*std::cos(phi), half2 = 1 - r*r*std::sin(phi)*std::sin(phi);
            if (half2 <= 0) continue;
            const double half = std::sqrt(half2);
            const double t0 = std::atan(std::max(0., mid - half)/z), t1 = std::atan((mid + half)/z);
            for (int i = 0; i < mt; ++i) {
                const double t = t0 + (t1 - t0)*(i + .5)/mt, w = std::sin(t)*(t1 - t0)/mt*dphi;
                double f[5];
                features(std::sin(t)*std::cos(base + phi), std::sin(t)*std::sin(base + phi), std::cos(t), f);
                for (int k = 0; k < 5; ++k) want[k] += w*f[k];
            }
        }
        compare(disk, got, want);
    }
    printf("disk: moments %.2g, reverse density %.2g, scalar vs vector %.2g, density max/min %.3f\\n",
           disk.moment, disk.reverse, disk.vector, disk.spread);
    assert(disk.moment < 1.e-3 && disk.reverse < 2.e-2 && disk.vector < 5.e-3 && disk.spread < 1.1);

    Worst tri;
    const float tris[][9] = {{-1,-1,1, 1,-1,1, 0,1,1}, {-1,-1,.05f, 1,-1,.05f, 0,1,.05f}, {1,0,.3f, 2,0,.3f, 1,1,.8f},
                             {0,0,1, 3,0,1, 0,.2f,1}, {.1f,.1f,.2f, 1,.1f,.2f, .1f,1,.2f}, {-2,1,-1, 1,1.5f,-1, 1,-2,-1.5f}};
    for (const auto& c : tris) {
        const Vec3f a(c[0],c[1],c[2]), b(c[3],c[4],c[5]), d(c[6],c[7],c[8]);
        const float angle = sphericalTriangleAngle(a, b, d);
        assert(angle > 1.e-3f);
        ispc::triangle(n, c, U.data(), V.data(), X.data(), Y.data(), P.data());
        double got[5] = {}, want[5] = {}, f[5];
        for (int i = 0; i < n; ++i) {
            float wb, wc;
            sphericalTriangleSample(a, b, d, angle, U[i], V[i], wb, wc);
            assert(wb >= 0 && wc >= 0 && wb + wc <= 1.00001f);
            const Vec3f h = a + (b - a)*wb + (d - a)*wc, vh = a + (b - a)*X[i] + (d - a)*Y[i];
            const Vec3f e = h*(1/length(h)) - vh*(1/length(vh));
            tri.vector = std::max({tri.vector, double(length(e)), std::abs(P[i]*double(angle) - 1)});
            features(h.x, h.y, h.z, f);
            for (int k = 0; k < 5; ++k) got[k] += f[k]*angle/n;
        }
        constexpr int m = 2500;
        for (int i = 0; i < m; ++i) for (int j = 0; j < m; ++j) {
            const double u = (i + .5)/m, v = (j + .5)/m, wb = u*(1 - v), wc = v, jac = (1 - v)/(double(m)*m);
            const double x = a.x + (b.x-a.x)*wb + (d.x-a.x)*wc, y = a.y + (b.y-a.y)*wb + (d.y-a.y)*wc,
                         z = a.z + (b.z-a.z)*wb + (d.z-a.z)*wc;
            const double l = std::sqrt(x*x + y*y + z*z);
            const double w = std::abs(double(dot(a, cross(b - a, d - a))))/(l*l*l)*jac;
            features(x, y, z, f);
            for (int k = 0; k < 5; ++k) want[k] += w*f[k];
        }
        compare(tri, got, want);
    }
    printf("triangle: moments %.2g, scalar vs vector %.2g\\n", tri.moment, tri.vector);
    assert(tri.moment < 1.e-3 && tri.vector < 5.e-3);

    Worst warp;
    const float rects[][8] = {{0,0,1,1,1, 0,0,-1}, {0,0,-.3f,1,.5f, 0,.6f,.8f}, {2,0,.5f,1,1, -1,0,0},
                              {.9f,.4f,.1f,1,.5f, .6f,0,-.8f}, {0,0,1,1,1, 0,0,1}, {0,0,1,1,1, 0,0,0}};
    for (const auto& c : rects) {
        SphericalRectangle s;
        sphericalRectangleInit(s, c[0], c[1], c[2], c[3], c[4]);
        CosineWarp w;
        cosineWarpInit(w, s, c[5], c[6], -c[7]*c[2]);
        ispc::warp(n, c, U.data(), V.data(), X.data(), Y.data(), P.data());
        double got[5] = {}, want[5] = {}, f[5], light = 0, square = 0, flat = 0, flatSquare = 0;
        for (int i = 0; i < n; ++i) {
            float u = U[i], v = V[i], x, y, bu, bv;
            sphericalRectangleSample(s, u, v, x, y);
            features(x, y, s.z, f);
            for (int k = 0; k < 5; ++k) want[k] += f[k]*s.solidAngle/n;
            auto cosine = [&] {
                return std::max(0.f, (c[5]*x + c[6]*y - c[7]*c[2])/std::sqrt(x*x + y*y + s.z*s.z)) * double(s.solidAngle);
            };
            double value = cosine();
            flat += value/n;
            flatSquare += value*value/n;
            cosineWarpSample(w, u, v);
            const double pdf = cosineWarpPdf(w, u, v);
            sphericalRectangleSample(s, u, v, x, y);
            sphericalRectangleInvert(s, x, y, bu, bv);
            warp.reverse = std::max(warp.reverse, std::abs(cosineWarpPdf(w, bu, bv)/pdf - 1));
            warp.vector = std::max(warp.vector, std::abs(P[i]*double(s.solidAngle)/pdf - 1));
            features(x, y, s.z, f);
            for (int k = 0; k < 5; ++k) got[k] += f[k]*s.solidAngle/pdf/n;
            value = cosine()/pdf;
            light += value/n;
            square += value*value/n;
        }
        compare(warp, got, want);
        if (flat > 0) {
            assert(std::abs(light/flat - 1) < 2.e-3);
            printf("  relative noise of a matte surface %.3f, before %.3f\\n", std::sqrt(std::max(0., square/light/light - 1)),
                   std::sqrt(flatSquare/flat/flat - 1));
        }
    }
    printf("cosine warp: moments %.2g, reverse density %.2g, scalar vs vector %.2g\\n", warp.moment, warp.reverse, warp.vector);
    assert(warp.moment < 1.e-3 && warp.reverse < 2.e-2 && warp.vector < 1.e-2);

    // Far or edge-on lights keep area sampling.
    SphericalDisk s;
    sphericalDiskInit(s, 0, 0, 10);
    assert(s.total == 0);
    sphericalDiskInit(s, 2, 0, 0);
    assert(s.total == 0);
    assert(!sphericalTriangleNear(Vec3f(0,0,9), Vec3f(1,0,9), Vec3f(0,1,9)));
}
'''


def test_spherical_lights():
    root = Path(__file__).resolve().parents[4] / "lib/rendering/pbr/light"
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)
        (path / "vector.h").write_text(VECTOR)
        (path / "lights.ispc").write_text(ISPC)
        (path / "test.cpp").write_text(TEST)
        ispc = os.environ.get("ISPC", "ispc")
        subprocess.run([ispc, "-O2", "--target=host", "-DISPC", f"-I{root}", "lights.ispc",
                        "-o", "lights.o", "-h", "lights.h"], cwd=path, check=True)
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", f"-I{root}", "test.cpp",
                        "lights.o", "-o", "test"], cwd=path, check=True)
        subprocess.run([path / "test"], check=True)


if __name__ == "__main__":
    test_spherical_lights()
