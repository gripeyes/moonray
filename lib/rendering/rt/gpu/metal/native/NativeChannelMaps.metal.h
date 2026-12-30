// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

inline float channelMean(float3 c)
{
    return precise::divide(c.x + c.y + c.z, 3.f);
}

inline float3 evaluateChannelColor(const device MapInstruction& op, thread const float3* results)
{
    return float3(op.thresholdMin * channelMean(results[op.colorA]),
                  op.thresholdMax * channelMean(results[op.colorB]),
                  op.amount * channelMean(results[op.amountInput]));
}

inline float evaluateMonoColor(float3 c, int mode)
{
    switch (mode) { // RgbToFloatMap's published mode values.
    case 0: case 1: case 2: return c[mode];
    case 3: {
        const float rg = c.x < c.y ? c.x : c.y;
        return rg < c.z ? rg : c.z;
    }
    case 4: {
        const float rg = c.x > c.y ? c.x : c.y;
        return rg > c.z ? rg : c.z;
    }
    case 5: return channelMean(c);
    case 6: return c.x + c.y + c.z;
    case 7: return .299f * c.x + .587f * c.y + .114f * c.z;
    default: return 0.f;
    }
}
