// SPDX-License-Identifier: Apache-2.0
// Standalone. Supply a fresh scratch filename.
#include <moonray/rendering/pbr/light/IesProfile.h>
#include <moonray/rendering/pbr/light/AreaShaping.hh>
#include <cassert>
using namespace moonray::pbr;

int main(int argc, char** argv)
{
    if (argc != 2 || std::ifstream(argv[1])) return 2;
    const auto path = argv[1];
    IesProfile profile;
    for (int type : {1, 2, 3}) {
        std::ofstream(path) << "IESNA:LM-63-2002\nTILT=NONE\n1 -1 2 3 2 " << type
                            << " 2 0 0 0 1 1 5\n"
                            << (type == 1 ? "0 90 180 0 180" : "-90 0 90 -90 90")
                            << "\n1 1 1 1 1 1\n";
        profile.load(path, 0, false);
        assert(profile.evaluate(0,0,1) == 2);
        assert(profile.evaluate(0,0,-1) == (type == 1 ? 2 : 0));
        profile.load(path, 0, true);
        assert(std::abs(profile.evaluate(0,0,1) - (type == 1 ? 1 : 2)) < .0001f);
    }
    for (float peak : {0.f, 1.f, 1.e37f}) {
        std::ofstream(path) << "TILT=NONE\n1 -1 1 3 1 1 2 0 0 0 1 1 5\n0 .1 180 0\n"
                            << peak << " 0 0\n";
        profile.load(path, 0, true);
        assert(profile.evaluate(1,0,0) == 0);
        const float value = profile.evaluate(0,0,1);
        assert(std::isfinite(value) && (peak == 0 ? value == 0 : std::abs(value * std::pow(M_PI/1800., 2) - 12.) < .001));
    }
    for (float unit : {.01f, 1.f}) {
        assert(areaDiskFits(0,0,unit,unit,unit));
        assert(!areaDiskFits(unit,0,unit,unit,unit));
        assert(!areaDiskFits(0,0,0,unit,unit));
    }
    for (float focus : {0.f, 1.f, 10000.f}) {
        float tint;
        assert(areaEmissionWeight(0,0,-1,focus,1,0,tint,true) == 0 && tint == 0);
        assert(areaEmissionWeight(0,0,1,focus,1,1,tint,true) == 1 && tint == 0);
        const float white = areaEmissionWeight(1,0,0,focus,2,0,tint,true);
        assert(white + tint == 1 && white >= 0);
    }
    std::ofstream(path) << "TILT=NONE\n1 -1 1 2";
    try {
        profile.load(path, 0, false);
    } catch (const std::runtime_error& e) {
        return std::string(e.what()).find(path) == std::string::npos;
    }
    return 1;
}
