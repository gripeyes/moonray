// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdlib>

namespace moonray::rndr {

inline bool nativeMapTrial(const char* name)
{
    const char* value = std::getenv(name);
    return value && value[0] == '1' && value[1] == '\0';
}

// RampMap accepts twenty points. ColorRampControl stores the first ten
// before sorting, which also determines the result when later points are closer.
inline constexpr int kRampMapCpuPointLimit = 20;

} // namespace moonray::rndr
