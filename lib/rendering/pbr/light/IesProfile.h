// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "IesLookup.hh"
#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace moonray { namespace pbr {
class IesProfile
{
public:
    void load(const std::string& path, float scale, bool normalize)
    {
        auto check = [&](bool ok, const char* reason) {
            if (!ok) throw std::runtime_error("IES " + path + ": " + reason);
        };
        std::ifstream file(path, std::ios::ate);
        check(file && file.tellg() >= 0 && file.tellg() <= 16777216, "cannot read file or exceeds 16 MiB");
        file.seekg(0);
        std::string line;
        while (std::getline(file,line) && line.find("TILT=") != 0) {}
        line.resize(line.find_last_not_of(" \t\r") + 1);
        check(line == "TILT=NONE" || line == "TILT=INCLUDE", "expected TILT=NONE or TILT=INCLUDE");
        std::string body((std::istreambuf_iterator<char>(file)), {});
        std::replace(body.begin(), body.end(), ',', ' ');
        std::istringstream input(body);
        input.imbue(std::locale::classic());
        auto number = [&]() {
            float f = 0.f;
            check(bool(input >> f) && std::isfinite(f), "missing or invalid number");
            return f;
        };
        auto integer = [&](int min, int max) {
            float f = number();
            check(f >= min && f <= max && std::floor(f) == f, "invalid count or photometric type");
            return int(f);
        };
        float tilt = 1.f;
        if (line == "TILT=INCLUDE") {
            integer(1,3);
            int n = integer(1,4096);
            check(number() == 0.f, "expected zero reference tilt");
            for (int i=1; i<n; ++i) number();
            tilt = number();
            for (int i=1; i<n; ++i) number();
        }
        integer(1,1000000);
        number();
        float gain = number() * tilt;
        int nv = integer(2,65536), nh = integer(1,65536);
        int type = integer(1,3);
        check(nv <= 2000000 / nh && std::isfinite(scale) && gain > 0.f && std::isfinite(gain),
              "invalid table size, multiplier or angle scale");
        integer(1,2);
        for (int i=0; i<6; ++i) number();
        mData = {float(nv),float(nh),float(type),scale,gain};
        auto angles = [&](int n, int low, int high) {
            for (int i=0; i<n; ++i) {
                float a = number();
                check(a >= low && a <= high && (!i || a > mData.back()), "invalid angle sequence");
                mData.push_back(a);
            }
        };
        angles(nv,type == 1 ? 0 : -90,type == 1 ? 180 : 90);
        angles(nh,type == 1 ? 0 : -90,type == 1 ? 360 : 90);
        float start = mData[5+nv], end = mData.back();
        check(type == 1 ? ((start == 0 && (nh == 1 || end == 90 || end == 180 || end == 360)) ||
                           (start == 90 && end == 270)) :
                          ((start == -90 || start == 0) && (nh == 1 || end == 90)),
              "unsupported horizontal symmetry");
        for (int i=0; i<nv*nh; ++i) {
            float value = number();
            check(value >= 0.f && std::isfinite(value*gain), "invalid candela value");
            mData.push_back(value);
        }
        if (normalize) {
            // Integrate in native cells so even a sub-degree spike contributes.
            // C planes use polar coordinates. A and B have different latitude
            // axes. The angular warp changes solid angle by |s| sin(t')/sin(t).
            const float* va = mData.data()+5;
            const float* ha = va+nv;
            const float* cd = ha+nh;
            const double rad = M_PI/180.;
            const double factor = scale == 0 ? 1. : std::abs(double(scale));
            const double pole = scale < 0 ? M_PI : 0.;
            const double symmetry = nh == 1 ? 1. : (type == 1 ? 360. : 180.)/(end-start);
            const double mirror = type != 1 && va[0] == 0 ? 2. : 1.;
            double integral = 0.;
            for (int j=0; j<std::max(1,nh-1); ++j) {
                const double h0 = nh == 1 ? (type == 1 ? 0. : -90.) : ha[j];
                const double dh = nh == 1 ? (type == 1 ? 360. : 180.) : ha[j+1]-h0;
                const int nx = type == 1 ? 1 : std::max(1,int(std::ceil(dh)));
                for (int i=0; i<nv-1; ++i) {
                    const double dv = va[i+1]-va[i];
                    // Clip C planes in the original coordinates before quadrature.
                    double lo = 0., hi = 1.;
                    if (type == 1 && factor > 1.) {
                        if (scale > 0) hi = std::min(1., (180./factor-va[i])/dv);
                        else lo = std::max(0., (180.-180./factor-va[i])/dv);
                        if (hi <= lo) continue;
                    }
                    const int ny = 2*std::max(1,int(std::ceil(dv*(hi-lo)*(type == 1 ? factor : 1.))));
                    const int a = j*nv+i, b = nh == 1 ? a : a+nv;
                    for (int ix=0; ix<nx; ++ix) {
                        const double u = (ix+.5)/nx, h = (h0+u*dh)*rad;
                        const double c0 = (1-u)*cd[a]+u*cd[b];
                        const double c1 = (1-u)*cd[a+1]+u*cd[b+1];
                        for (int iy=0; iy<ny; ++iy) {
                            // Two Gauss points integrate linear intensity times the
                            // near-pole sine accurately even in very thin cells.
                            const double offset = (iy % 2 ? 1. : -1.) / std::sqrt(3.);
                            const double t = lo + (hi-lo)*(2*(iy/2)+1.+offset)/ny;
                            const double v = (va[i]+t*dv)*rad;
                            const double theta = type == 1 ? v : std::acos(std::cos(h)*std::cos(v));
                            const double warped = pole + (theta-pole)*factor;
                            if (warped < 0. || warped > M_PI) continue;
                            double jac = factor * std::sin(warped);
                            if (type != 1) {
                                const double lat = type == 2 ? h : v;
                                jac = theta == 0. ? factor*factor : jac * std::cos(lat)/std::sin(theta);
                            }
                            integral += ((1-t)*c0+t*c1)*jac*dh*dv*rad*rad*(hi-lo)/nx/ny;
                        }
                    }
                }
            }
            // An all-black file must remain black, even with normalization on.
            mData[4] = integral > 0. ? 4.*M_PI/(integral*symmetry*mirror) : 0.f;
            check(std::isfinite(mData[4]), "normalization overflow");
        }
    }

    // Return the peak density of the proposal, or zero for geometry alone.
    template <class Distribution>
    float tabulate(Distribution& dist, int width, int height) const
    {
        std::vector<float> weights(width*height);
        float peak = 0.f;
        for (int j = 0; j < height; ++j) {
            const float z = 1.f - 2.f * (j + .5f) / height;
            const float r = std::sqrt(1.f - z*z);
            for (int i = 0; i < width; ++i) {
                const float phi = (2.f * float(M_PI)) * (i + .5f) / width;
                float w = evaluate(r * std::cos(phi), r * std::sin(phi), z);
                if (j == 0 || j == height-1) {
                    w = std::max(w, evaluate(0.f, 0.f, j == 0 ? 1.f : -1.f));
                }
                weights[j*width+i] = w;
                peak = std::max(peak,w);
            }
        }
        // A narrow peak can fall between cells. Geometry always has support.
        if (peak > 0.f) {
            // A positive floor keeps every float prefix strictly increasing,
            // including the first bin at random variate zero.
            double sum = 0.;
            for (int k = 0; k < width*height; ++k) {
                const float weight = std::max(0.00004f, weights[k] / peak);
                dist.setWeight(k % width, k / width, weight);
                sum += weight;
            }
            dist.tabulateCdf();
            return double(width*height) / (4.*M_PI * sum);
        }
        return 0.f;
    }

    float evaluate(float x, float y, float z) const { return iesLookup(mData.data(),x,y,z); }
    const std::vector<float>& data() const { return mData; }
private:
    std::vector<float> mData;
};
}}
