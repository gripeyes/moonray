// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

namespace moonray::rt {

// Keep production dispatch on the established CPU volume path until the
// candidate has passed paired transport and regression checks.
inline constexpr bool kNativeMediaQualified = false;

} // namespace moonray::rt
