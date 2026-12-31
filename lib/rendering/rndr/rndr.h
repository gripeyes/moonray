// Copyright 2023-2024 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0


#pragma once

#include "PixelBufferUtils.h"
#include "RenderContext.h"
#include "RenderOptions.h"
#include "Types.h"

#include <scene_rdl2/common/fb_util/PixelBuffer.h>
#include <scene_rdl2/common/fb_util/SparseTiledPixelBuffer.h>
#include <scene_rdl2/common/fb_util/VariablePixelBuffer.h>

namespace moonray {
namespace rndr {

/// For viewports. While the GPU programs of a scene are made for the first time, which can take
/// over a minute, metal mode draws with xpu instead of waiting. Off for final frames.
void setDrawWhilePreparing(bool on);
bool drawsWhilePreparing();

} // namespace rndr
} // namespace moonray

