// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "../RenderDriver.h"
#include "NativeRenderer.h"

#include <scene_rdl2/render/logging/logging.h>

namespace moonray::rndr {

// The regular checkpoint driver still owns stint selection, the Film and all
// EXR snapshots. Only its execution of a queue's explicit sample spans changes.
bool
RenderDriver::beginNativeCheckpoint(RenderDriver* driver, const FrameState& fs)
{
    using scene_rdl2::logging::Logger;
    if (driver->mCheckpointController.isMemorySnapshotActive() || driver->mFilm->getDeepBuffer()) {
        Logger::warn("Native Metal does not support signal-based or deep checkpoints, using xpu.");
        return false;
    }

    auto* primary = mcrt_common::getTLSList()->mPbrTls.get();
    primary->enableCancellation(false);
    try {
        if (fs.mNative->begin(fs, [primary] { return primary->isCanceled(); })) {
            Logger::info("Rendering checkpoints with native Metal, ", fs.mNative->getSummary());
            return true;
        }
        Logger::warn("Native Metal cannot draw this checkpoint scene exactly, using xpu: ",
                     fs.mNative->getObstacle());
    } catch (const std::exception& e) {
        Logger::error("Native Metal: ", e.what());
    }
    return false;
}

RenderDriver::RenderPassesResult
RenderDriver::renderNativeCheckpointPasses(RenderDriver* driver, const FrameState& fs, bool allowCancelation)
{
    using scene_rdl2::logging::Logger;
    using scene_rdl2::util::getSeconds;

    NativeRenderer& native = *fs.mNative;
    Film& film = *driver->mFilm;
    const auto& queue = driver->mTileWorkQueue;
    const auto& tiles = *driver->getTiles();
    auto* tls = mcrt_common::getTLSList();
    auto* primary = tls->mPbrTls.get();
    if (allowCancelation) {
        primary->enableCancellation(false);
    } else {
        primary->disableCancellation();
    }
    const auto cancelled = [primary] { return primary->isCanceled(); };

    auto& timing = driver->getRenderFrameTimingRecord();
    timing.setRenderPassesSamplesPerTile(queue.getTotalTileSamples());
    auto& passesTiming = timing.startRenderPasses(1);
    auto& engine = passesTiming.getEngineTimingRecord(0);
    uint64_t processedSamples = 0;
    uint64_t processedTiles = 0;
    auto result = RenderPassesResult::OK_AND_TRY_NEXT;
    std::vector<NativeRenderer::Pixel> pixels;

    for (unsigned i = 0; i < queue.getNumPasses(); ++i) {
        if (driver->mRenderStopAtPassBoundary) {
            result = RenderPassesResult::STOP_AT_PASS_BOUNDARY;
            break;
        }
        const Pass& pass = queue.getPass(i);
        const unsigned samples = pass.mEndSampleIdx - pass.mStartSampleIdx;
        if (samples == 0) continue;
        pixels.clear();
        for (size_t tileIndex = 0; tileIndex < tiles.size(); ++tileIndex) {
            const auto& tile = tiles[tileIndex];
            for (unsigned pixel = pass.mStartPixelIdx; pixel < pass.mEndPixelIdx; ++pixel) {
                const unsigned place = Film::getPixelFillOrder(tileIndex, pixel);
                const unsigned x = (tile.mMinX & ~7u) + (place & 7);
                const unsigned y = (tile.mMinY & ~7u) + (place >> 3);
                if (fs.mViewport.contains(x, y)) pixels.push_back({x, y, pass.mStartSampleIdx});
            }
        }

        if (!native.renderPass(fs, film, pixels, samples, cancelled)) {
            if (native.hasFailed()) Logger::error("Native Metal checkpoint failed: ", native.getObstacle());
            result = RenderPassesResult::ERROR_OR_CANCEL;
            break;
        }
        if (film.hasPixelInfoBuffer() && !driver->mCoarsePassesComplete) {
            for (const auto& pixel : pixels) computePixelInfo(driver, tls, film, pixel.x, pixel.y);
        }
        const size_t count = pixels.size() * samples;
        driver->mProgressEstimation.atomicAddSamples(count);
        processedSamples += count;
        processedTiles += tiles.size();
        if (driver->getDisplayFilterDriver().hasDisplayFilters())
            driver->getDisplayFilterDriver().requestAllTilesUpdate();
    }

    const double end = getSeconds();
    engine.setId(0);
    engine.set(RenderEngineTimingRecord::TagDBL::RENDERTILES, end - passesTiming.getStartTime());
    engine.set(RenderEngineTimingRecord::TagDBL::ACTIVE, end - passesTiming.getStartTime());
    engine.set(RenderEngineTimingRecord::TagDBL::ENDGAP, end);
    engine.set(RenderEngineTimingRecord::TagULL::PROCESSEDTILESTOTAL, processedTiles);
    engine.set(RenderEngineTimingRecord::TagULL::PROCESSEDSAMPLETOTAL, processedSamples);
    timing.finalizeRenderPasses();
    driver->mProgressEstimation.updatePassInfo(timing);
    return result;
}

} // namespace moonray::rndr
