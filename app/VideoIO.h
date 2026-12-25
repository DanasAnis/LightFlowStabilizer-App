#pragma once

#include "FrameWarper.h"
#include "MotionTracker.h"
#include "PathSolver.h"
#include "TrajectoryCodec.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace lfstudio {

struct VideoInfo {
    std::string path;
    std::string filename;
    int width{0};
    int height{0};
    double fps{25.0};
    double durationSec{0.0};
    int frameCount{0};
    std::string codecName;
    std::string pixFmtName;
    bool hasAudio{false};
    bool valid{false};
    cv::Mat thumbnailRgba; // 160x90 CV_8UC4 for Media Pool preview
};

struct AnalysisProgress {
    int currentFrame{0};
    int totalFrames{0};
    double fps{0.0};
    double elapsedSec{0.0};
    std::string decoderName;
};

struct AnalysisOutput {
    lfstab::TrajectoryBlob blob;
    int analyzedFrames{0};
    double elapsedSec{0.0};
    double avgFps{0.0};
    std::string decoderName;
    bool cancelled{false};
    bool ok{false};
    std::string error;
};

enum class ExportCodec : int {
    H264_Auto   = 0, // h264_nvenc -> libx264
    HEVC_Auto   = 1, // hevc_nvenc -> libx265
    ProRes422HQ = 2, // prores_ks (profile 3, yuv422p10le) — Lightworks mezzanine
    DNxHR_HQ    = 3  // dnxhd (dnxhr_hq, yuv422p) — Lightworks mezzanine
};

struct ExportConfig {
    std::string outputPath;
    ExportCodec codec{ExportCodec::H264_Auto};
    int qualityCrf{18};      // 14..28 (lower = higher quality, used for H.264/HEVC)
    bool copyAudio{true};
    int startFrame{0};       // inclusive
    int endFrame{-1};        // inclusive, -1 = end of clip
};

struct ExportProgress {
    int currentFrame{0};
    int totalFrames{0};
    double fps{0.0};
    double elapsedSec{0.0};
    std::string encoderName;
};

struct ExportResult {
    int encodedFrames{0};
    double elapsedSec{0.0};
    double avgFps{0.0};
    std::string encoderName;
    std::string outputPath;
    bool cancelled{false};
    bool ok{false};
    std::string error;
};

// Map UI Tracking dropdown choice (0..7) to AnalysisConfig (identical to OFX v1.2.4)
lfstab::AnalysisConfig makeAnalysisConfig(int trackChoice);
const char* trackChoiceLabel(int trackChoice);
std::string formatStatusLine(const lfstab::SolvedTrajectory& solved, int trackChoice);

// Probe video metadata and grab a small RGBA thumbnail for the Media Pool.
VideoInfo probeVideoFile(const std::string& path);

// Unleashed direct Y-plane 3-stage pipelined optical-flow analysis (zero RGBA overhead).
// Uses NVDEC hardware decode when available with automatic multi-threaded CPU fallback.
AnalysisOutput analyzeVideoClip(
    const std::string& path,
    const lfstab::AnalysisConfig& cfg,
    bool preferHwDecode,
    std::atomic<bool>& cancelFlag,
    const std::function<void(const AnalysisProgress&)>& onProgress = nullptr,
    int startFrame = 0,
    int endFrame = -1);

// Export stabilized video using FrameWarper (CUDA/Vulkan/AVX2) + hardware/mezzanine FFmpeg encoder.
ExportResult exportStabilizedClip(
    const std::string& inputPath,
    const lfstab::SolvedTrajectory& solved,
    const lfstab::WarpRenderOptions& warpOpts,
    const ExportConfig& exportCfg,
    bool preferHwDecode,
    std::atomic<bool>& cancelFlag,
    const std::function<void(const ExportProgress&)>& onProgress = nullptr);

// Random-access + fast sequential RGBA frame reader for smooth live viewport playback.
class VideoReader {
public:
    VideoReader();
    ~VideoReader();

    VideoReader(const VideoReader&) = delete;
    VideoReader& operator=(const VideoReader&) = delete;

    bool open(const std::string& path);
    void close();
    bool isOpen() const;

    int width() const;
    int height() const;
    double fps() const;
    int frameCount() const;
    int currentFrameIndex() const;

    // Decode next sequential frame into top-down CV_8UC4 RGBA (fast path for playback).
    bool readNextFrame(cv::Mat& outRgba, int& outFrameIndex);

    // Seek accurately to targetFrame (0-based) and decode into top-down CV_8UC4 RGBA.
    bool seekAndReadFrame(int targetFrame, cv::Mat& outRgba, int& outFrameIndex);

private:
    struct Impl;
    std::unique_ptr<Impl> m_;
};

} // namespace lfstudio
