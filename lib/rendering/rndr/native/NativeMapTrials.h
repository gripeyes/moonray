// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdlib>
#include <string>

namespace moonray::rndr {

inline bool nativeMapTrial(const char* name)
{
#if defined(MOONRAY_NATIVE_PHASE2_TRIALS)
    const char* value = std::getenv(name);
    return value && value[0] == '1' && value[1] == '\0';
#else
    (void)name;
    return false;
#endif
}

inline bool isTrialChannelMap(const std::string& type)
{
    return (type == "FloatToRgbMap" || type == "RgbToFloatMap" || type == "ND_combine2_vector2") &&
           nativeMapTrial("MOONRAY_NATIVE_TRIAL_CHANNEL_MAPS");
}

inline bool isTrialSwitchMap(const std::string& type)
{
    return (type == "SwitchColorMap" || type == "SwitchFloatMap") &&
           nativeMapTrial("MOONRAY_NATIVE_TRIAL_SWITCH_MAP");
}

// RampMap accepts twenty points. ColorRampControl stores the first ten
// before sorting, which also determines the result when later points are closer.
inline constexpr int kRampMapCpuPointLimit = 20;

} // namespace moonray::rndr
