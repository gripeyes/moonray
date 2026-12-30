// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "NativeBakeCamera.h"

#include <moonray/rendering/pbr/camera/DomeMaster3DCamera.h>
#include <moonray/rendering/pbr/camera/FisheyeCamera.h>
#include <moonray/rendering/pbr/camera/SphericalCamera.h>

namespace moonray::rndr {

inline const char* packNativeCameraProjection(const pbr::Camera& camera, native::Frame& frame, std::vector<float>& curves)
{
    if (const auto* spherical = dynamic_cast<const pbr::SphericalCamera*>(&camera)) {
        bool insideOut;
        spherical->getProjectionParameters(frame.cameraParameters, insideOut);
        frame.cameraProjectionFlags = insideOut ? native::CAMERA_INSIDE_OUT : 0;
        frame.cameraProjection = native::CAMERA_SPHERICAL;
    } else if (const auto* fisheye = dynamic_cast<const pbr::FisheyeCamera*>(&camera)) {
        const int mapping = fisheye->getProjectionParameters(frame.cameraParameters);
        if (mapping < 0 || mapping > 3) return "unsupported fisheye mapping";
        frame.cameraProjectionFlags = unsigned(mapping);
        frame.cameraProjection = native::CAMERA_FISHEYE;
    } else if (const auto* dome = dynamic_cast<const pbr::DomeMaster3DCamera*>(&camera)) {
        if (dome->hasInterocularDistanceMap()) return "mapped dome stereo separation";
        bool zenith, flipX, flipY, stereo;
        dome->getProjectionParameters(frame.cameraParameters, zenith, flipX, flipY, stereo);
        frame.cameraProjectionFlags = (zenith ? native::CAMERA_ZENITH : 0) |
                                      (flipX ? native::CAMERA_FLIP_X : 0) |
                                      (flipY ? native::CAMERA_FLIP_Y : 0) |
                                      (stereo ? native::CAMERA_STEREO : 0);
        frame.cameraProjection = native::CAMERA_DOME;
    } else if (const auto* bake = dynamic_cast<const pbr::BakeCamera*>(&camera)) {
        return packNativeBakeCamera(*bake, frame, curves);
    } else {
        return "unsupported nonprojective camera";
    }
    return nullptr;
}

} // namespace moonray::rndr
