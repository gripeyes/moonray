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
            double integral = 0.;
            for (int i=0; i<360; ++i) {
                double theta = (i+.5) * M_PI / 360.;
                for (int j=0; j<720; ++j) {
                    double phi = (j+.5) * M_PI / 360.;
                    integral += std::sin(theta) * evaluate(std::sin(theta)*std::cos(phi),
                                                           std::sin(theta)*std::sin(phi),std::cos(theta));
                }
            }
            check(integral > 0., "no power on half-degree normalization grid");
            mData[4] *= 4.*360.*360. / (M_PI * integral);
            check(std::isfinite(mData[4]), "normalization overflow");
        }
    }

    float evaluate(float x, float y, float z) const { return iesLookup(mData.data(),x,y,z); }
    const std::vector<float>& data() const { return mData; }
private:
    std::vector<float> mData;
};
}}
