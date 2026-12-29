// SPDX-License-Identifier: Apache-2.0

#include "LayeredTransport.h"

// Calls from ISPC. io holds wo and wi, and returns the color and the density.
extern "C" void
layeredTransportEval(const float* table, float* io)
{
    using namespace moonray::shading;
    const LtVec o = ltVec(io[0], io[1], io[2]), i = ltVec(io[3], io[4], io[5]);
    const LtColor c = ltReflection(table, o, i);
    io[6] = c.r;
    io[7] = c.g;
    io[8] = c.b;
    io[9] = ltPdf(table, o, i);
}

// io holds wo and two random numbers, and returns wi.
extern "C" void
layeredTransportSample(const float* table, float* io)
{
    using namespace moonray::shading;
    const LtVec i = ltSample(table, ltVec(io[0], io[1], io[2]), io[3], io[4]);
    io[5] = i.x;
    io[6] = i.y;
    io[7] = i.z;
}
