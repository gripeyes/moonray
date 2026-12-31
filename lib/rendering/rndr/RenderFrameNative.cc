// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

/// @file RenderFrameNative.cc
/// Frames of the native Metal renderer. It works on the whole picture at once,
/// so it goes around the tile queue and the thread pool.

#include "RenderDriver.h"
#include "native/NativeOutputDeep.h"

#include "AdaptiveRenderTilesTable.h"
#include "RenderContext.h"
#include "ResumeHistoryMetaData.h"
#include "native/NativeRenderer.h"
#include "native/NativeOutputSampleMapPass.h"
#include "native/NativeOutputCheckpoint.h"

#include <scene_rdl2/render/logging/logging.h>

#include <tbb/parallel_for.h>

namespace moonray {
namespace rndr {

namespace {

mcrt_common::ThreadLocalState*
getPrimaryTLS()
{
    return mcrt_common::getTLSList();
}

// How long the GPU may work before the picture is refreshed
constexpr double sEarlyPassSeconds = .2, sLatePassSeconds = 1., sEarlyFrameSeconds = 3.;

} // anonymous namespace

RenderDriver::NativeResult
RenderDriver::nativeRenderFrame(RenderDriver* driver, const FrameState& fs)
{
    using scene_rdl2::logging::Logger;

    NativeRenderer& native = *fs.mNative;
    pbr::TLState* const primary = getPrimaryTLS()->mPbrTls.get();
    const auto cancelled = [primary] { return primary->isCanceled(); };

    // Every frame shows something, as in the other modes
    primary->enableCancellation(fs.mRenderMode != RenderMode::BATCH);
    bool begun = false;
    try {
        begun = native.begin(fs, cancelled);
    } catch (const std::exception& e) {
        Logger::error("Native Metal: ", e.what());
    }
    if (!begun) {
        if (native.isPreparing()) {
            Logger::info("Native Metal: making the GPU programs. Drawing with xpu until the first change after that.");
            return NativeResult::UNSUPPORTED;
        }
        Logger::warn("Native Metal cannot draw this scene exactly, using xpu: ", native.getObstacle());
        return NativeResult::UNSUPPORTED;
    }
    Logger::info("Rendering with native Metal, ", native.getSummary());

    driver->getRenderFrameTimingRecord().reset(0);
    fs.mRenderContext->getResumeHistoryMetaData()->setMCRTStintStartTime();

    Film& film = *driver->mFilm;
    const bool deep = film.getDeepBuffer() != nullptr;
    if (deep) configureNativeDeep(*film.getDeepBuffer(), fs.mMaxSamplesPerPixel);
    const auto& tiles = *driver->getTiles();
    const auto& displayFilters = driver->getDisplayFilterDriver();
    const auto updateDisplayFilters = [&] {
        if (!displayFilters.hasDisplayFilters()) return;
        displayFilters.requestAllTilesUpdate();
        if (fs.mRenderMode == RenderMode::PROGRESSIVE || fs.mRenderMode == RenderMode::PROGRESSIVE_FAST)
            fs.mRenderContext->runDisplayFiltersBatch();
    };
    const bool adaptive = fs.mSamplingMode == SamplingMode::ADAPTIVE;
    unsigned most = fs.mMaxSamplesPerPixel;

    // One render thread's state for each parallel worker
    std::vector<mcrt_common::ThreadLocalState*> states;
    mcrt_common::forEachTLS([&](mcrt_common::ThreadLocalState* tls) { states.push_back(tls); });
    const auto forEachTile = [&](const auto& work) {
        std::atomic<size_t> next{0};
        tbb::parallel_for(size_t(0), states.size(), [&](size_t worker) {
            for (size_t i; (i = next++) < tiles.size();) work(i, states[worker]);
        }, tbb::simple_partitioner());
    };

    std::vector<NativeRenderer::Pixel> pixels;
    std::vector<unsigned> counts(adaptive ? size_t(fs.mWidth) * fs.mHeight : 0, 0);
    for (const auto& tile : tiles) {
        for (unsigned y = tile.mMinY; y < tile.mMaxY; ++y) {
            for (unsigned x = tile.mMinX; x < tile.mMaxX; ++x) pixels.push_back({x, y, 0});
        }
    }

    const auto sampleLimit = [&fs](const NativeRenderer::Pixel& pixel) {
        return computeTotalNumSamples(fs, 0, pixel.x, pixel.y);
    };
    if (fs.mPixelSampleMap) {
        most = 0;
        for (const auto& pixel : pixels) most = std::max(most, sampleLimit(pixel));
    }
    const unsigned uniform = adaptive ? fs.mMinSamplesPerPixel : most;

    const auto render = [&](const std::vector<NativeRenderer::Pixel>& batch, unsigned samples, size_t& rendered) {
        if (fs.mPixelSampleMap) {
            const auto submit = [&](const auto& group, unsigned groupSamples, unsigned total) {
                return native.renderPass(fs, film, group, groupSamples, cancelled, total);
            };
            return renderNativeSampleMapPass(batch, samples, sampleLimit, submit, rendered);
        }
        const bool good = native.hasDeepVolume()
            ? native.renderDeepVolume(fs, film, batch, samples, primary, cancelled)
            : native.renderPass(fs, film, batch, samples, cancelled);
        if (!good) return false;
        rendered += batch.size() * samples;
        return true;
    };

    const auto countProgress = [driver](size_t rendered) {
        // The progress bar counts in passes of the tile queue
        for (size_t pass = 0; pass < driver->mTileWorkQueue.getNumPasses() && rendered; ++pass) {
            const size_t part = std::min(driver->mSamplesPerPass[pass] - driver->mPrimaryRaysSubmitted[pass], rendered);
            driver->mPrimaryRaysSubmitted[pass] += part;
            rendered -= part;
        }
    };

    // A few pixels of each tile first, the display fills the gaps. Together
    // these passes are the first sample of every pixel.
    std::vector<std::vector<NativeRenderer::Pixel>> coarse;
    if (fs.mRenderMode != RenderMode::BATCH) {
        constexpr unsigned sEnds[] = {4, 16, 64};
        unsigned begin = 0;
        for (const unsigned end : sEnds) {
            coarse.emplace_back();
            for (size_t i = 0; i < tiles.size(); ++i) {
                for (unsigned p = begin; p < end; ++p) {
                    const unsigned place = Film::getPixelFillOrder(i, p);
                    const unsigned x = (tiles[i].mMinX & ~7u) + (place & 7), y = (tiles[i].mMinY & ~7u) + (place >> 3);
                    if (x >= tiles[i].mMinX && x < tiles[i].mMaxX && y >= tiles[i].mMinY && y < tiles[i].mMaxY) {
                        coarse.back().push_back({x, y, 0});
                    }
                }
            }
            begin = end;
        }
    }

    double secondsPerSample = 0.;       // for one pixel
    const double start = scene_rdl2::util::getSeconds();
    unsigned done = 0;                  // samples of the pixels that are still active
    while (done < most && !pixels.empty()) {
        // Doubles the picture each time, within the time a pass may take
        unsigned samples = std::max(1u, done);
        if (secondsPerSample > 0.) {
            const double limit =
                scene_rdl2::util::getSeconds() - start < sEarlyFrameSeconds ? sEarlyPassSeconds : sLatePassSeconds;
            const double fitting = limit / (secondsPerSample * pixels.size());
            samples = std::min(samples, unsigned(std::min(std::max(fitting, 1.), 4096.)));
        }
        samples = native.hasDeepVolume() ? uniform :
                  deep ? 1u : std::min(samples, (done < uniform ? uniform : most) - done);

        const double before = scene_rdl2::util::getSeconds();
        const bool first = done == 0;
        bool good = true;
        size_t rendered = 0;
        if (first && !coarse.empty()) {
            for (size_t i = 0; good && i < coarse.size(); ++i) {
                if (coarse[i].empty()) continue;
                size_t batchRendered = 0;
                good = render(coarse[i], 1, batchRendered);
                rendered += batchRendered;
                if (good && i + 1 < coarse.size()) {
                    if (i > 0) updateDisplayFilters();
                    driver->setReadyForDisplay();
                    if (driver->mStopAtFrameReadyForDisplay) return NativeResult::CANCELED;
                    primary->mCurrentPassIdx = 1;       // can be cancelled from here on
                }
                countProgress(batchRendered);
            }
            std::vector<std::vector<NativeRenderer::Pixel>>().swap(coarse);
        } else {
            good = render(pixels, samples, rendered);
            countProgress(rendered);
        }
        if (!good) {
            if (native.hasFailed()) {
                // The film holds only whole passes, but another renderer cannot continue them
                Logger::error("Native Metal stopped, starting again with xpu: ", native.getObstacle());
                film.clearAllBuffers();
                return NativeResult::UNSUPPORTED;
            }
            return NativeResult::CANCELED;
        }
        secondsPerSample = (scene_rdl2::util::getSeconds() - before) / double(rendered);

        done += samples;
        for (auto& pixel : pixels) {
            pixel.samples += samples;
            if (fs.mPixelSampleMap) pixel.samples = std::min(pixel.samples, sampleLimit(pixel));
            if (adaptive) counts[size_t(pixel.y) * fs.mWidth + pixel.x] = pixel.samples;
        }

        if (first) {
            if (film.hasPixelInfoBuffer()) {
                forEachTile([&](size_t i, mcrt_common::ThreadLocalState* tls) {
                    for (unsigned y = tiles[i].mMinY; y < tiles[i].mMaxY; ++y) {
                        for (unsigned x = tiles[i].mMinX; x < tiles[i].mMaxX; ++x) {
                            computePixelInfo(driver, tls, film, x, y);
                        }
                    }
                });
            }
            driver->setCoarsePassesComplete();
        }
        updateDisplayFilters();
        if (first) {
            driver->setReadyForDisplay();
            if (driver->mStopAtFrameReadyForDisplay) return NativeResult::CANCELED;
            primary->mCurrentPassIdx = 1;
        }

        if (adaptive && done >= uniform) {
            forEachTile([&](size_t i, mcrt_common::ThreadLocalState* tls) {
                film.updateAdaptiveError(tiles[i], film.getRenderBuffer(), *film.getRenderBufferOdd(), tls, done);
            });
            // Pixels that are good enough can become active again, with the
            // samples they had. Those behind catch up in the same pass.
            std::vector<std::vector<NativeRenderer::Pixel>> active(tiles.size());
            forEachTile([&](size_t i, mcrt_common::ThreadLocalState* tls) {
                const auto mask = film.getAdaptiveSampleArea(tiles[i], tls);
                for (unsigned y = tiles[i].mMinY; y < tiles[i].mMaxY; ++y) {
                    for (unsigned x = tiles[i].mMinX; x < tiles[i].mMaxX; ++x) {
                        const unsigned count = counts[size_t(y) * fs.mWidth + x];
                        if (count < most && mask(x - tiles[i].mMinX, y - tiles[i].mMinY)) {
                            active[i].push_back({x, y, count});
                        }
                    }
                }
                if (active[i].empty()) film.getAdaptiveRenderTilesTable()->setTileCompleteAdaptiveStage(i);
            });
            pixels.clear();
            for (const auto& list : active) pixels.insert(pixels.end(), list.begin(), list.end());
            // No pixel may go beyond the most
            done = 0;
            for (const auto& pixel : pixels) done = std::max(done, pixel.samples);
        }
    }

    if (adaptive) {
        for (size_t i = 0; i < tiles.size(); ++i) film.getAdaptiveRenderTilesTable()->setTileCompleteAdaptiveStage(i);
    }
    Logger::info("Native Metal finished in ", scene_rdl2::util::getSeconds() - start, " s");
    driver->setFrameComplete();
    fs.mRenderContext->getResumeHistoryMetaData()->setMCRTStintEndTime(0, false);
    return NativeResult::DONE;
}

} // namespace rndr
} // namespace moonray
