#include "VideoIO.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/hwcontext.h>
#include <libavutil/imgutils.h>
#include <libavutil/opt.h>
#include <libavutil/pixdesc.h>
#include <libswscale/swscale.h>
}

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <thread>

namespace lfstudio {

namespace {

// Quiet FFmpeg noisy stderr spam during probing/seeking
struct FfmpegLogInit {
    FfmpegLogInit() { av_log_set_level(AV_LOG_ERROR); }
};
static FfmpegLogInit gFfmpegLogInit;

// Exact 3x3 homography square root via Newton iteration (identical to LightFlowOFX.cpp)
cv::Matx33d homographySqrtSafe(const cv::Matx33d& H, const cv::Matx33d& fallbackHalf) {
    double detH = cv::determinant(H);
    if (!std::isfinite(detH) || detH <= 0.1) return fallbackHalf;
    cv::Matx33d X = fallbackHalf;
    for (int it = 0; it < 4; ++it) {
        double dX = cv::determinant(X);
        if (!std::isfinite(dX) || std::abs(dX) < 1e-6) return fallbackHalf;
        X = lfstab::normalizeH22(0.5 * (X + H * X.inv()));
    }
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            if (!std::isfinite(X(r, c))) return fallbackHalf;
        }
    }
    return X;
}

// Split multi-frame step (frameStep == 2) into exact single-frame steps (identical to LightFlowOFX.cpp)
void splitStepIntoSingleFrames(const lfstab::FrameStepMotion& step,
                               int prevF, int currF,
                               std::map<int, lfstab::FrameStepMotion>& outSteps,
                               std::vector<int>& anchorWindowFrames) {
    const int df = currF - prevF;
    if (df <= 1) {
        outSteps[currF] = step;
        if ((step.flags & lfstab::FrameStepMotion::kFlagCut) == 0) {
            anchorWindowFrames.push_back(currF);
        }
        return;
    }

    if ((step.flags & lfstab::FrameStepMotion::kFlagCut) != 0) {
        for (int f = prevF + 1; f < currF; ++f) {
            lfstab::FrameStepMotion hold;
            hold.frame = f;
            hold.inlierRatio = step.inlierRatio;
            hold.inlierCount = step.inlierCount;
            outSteps[f] = hold;
        }
        outSteps[currF] = step;
        return;
    }

    const double invDf = 1.0 / static_cast<double>(df);
    const double halfAng = step.simAngle * invDf;
    const double halfLogS = step.simLogScale * invDf;
    double halfDx = step.simDx * invDf;
    double halfDy = step.simDy * invDf;
    if (df == 2) {
        const double sH = std::exp(std::clamp(halfLogS, -0.35, 0.35));
        const double m00 = 1.0 + sH * std::cos(halfAng);
        const double m01 = -sH * std::sin(halfAng);
        const double m10 =  sH * std::sin(halfAng);
        const double m11 = m00;
        const double det = m00 * m11 - m01 * m10;
        if (std::abs(det) > 1e-6) {
            halfDx = ( m11 * step.simDx - m01 * step.simDy) / det;
            halfDy = (-m10 * step.simDx + m00 * step.simDy) / det;
        }
    }

    lfstab::FrameStepMotion sub = step;
    sub.simDx       = halfDx;
    sub.simDy       = halfDy;
    sub.simAngle    = halfAng;
    sub.simLogScale = halfLogS;
    sub.transDx     = step.transDx * invDf;
    sub.transDy     = step.transDy * invDf;

    const cv::Matx33d halfSimMat = sub.stepMatrixForMode(lfstab::StabilizeMode::Similarity);
    if ((step.flags & lfstab::FrameStepMotion::kFlagPerspFallback) == 0 && df == 2) {
        sub.H_persp = homographySqrtSafe(step.H_persp, halfSimMat);
    } else {
        sub.H_persp = halfSimMat;
    }

    for (int f = prevF + 1; f <= currF; ++f) {
        lfstab::FrameStepMotion s = sub;
        s.frame = f;
        outSteps[f] = s;
        anchorWindowFrames.push_back(f);
    }
}

// Fast 8-bit Y-plane extraction & resize directly to proxyWidth (zero chroma/RGBA cost!)
cv::Mat extractLumaProxyDirect(const AVFrame* frame, int targetWidth, SwsContext*& fallbackSws,
                               int& swsSrcW, int& swsSrcH, int& swsSrcFmt, int& swsDstW, int& swsDstH) {
    if (!frame || frame->width <= 0 || frame->height <= 0) return {};

    const int srcW = frame->width;
    const int srcH = frame->height;
    const int dstW = std::max(160, std::min(targetWidth, srcW));
    const int dstH = std::max(90, static_cast<int>(std::llround(
        static_cast<double>(srcH) * static_cast<double>(dstW) / static_cast<double>(srcW))));

    const AVPixelFormat fmt = static_cast<AVPixelFormat>(frame->format);

    // Direct 8-bit planar Y plane (YUV420P, YUV422P, YUV444P, NV12, NV21, YUVJ*, GRAY8)
    const bool is8BitYPlane =
        fmt == AV_PIX_FMT_YUV420P || fmt == AV_PIX_FMT_YUVJ420P ||
        fmt == AV_PIX_FMT_YUV422P || fmt == AV_PIX_FMT_YUVJ422P ||
        fmt == AV_PIX_FMT_YUV444P || fmt == AV_PIX_FMT_YUVJ444P ||
        fmt == AV_PIX_FMT_NV12    || fmt == AV_PIX_FMT_NV21     ||
        fmt == AV_PIX_FMT_GRAY8;

    if (is8BitYPlane && frame->data[0] && frame->linesize[0] >= srcW) {
        cv::Mat yPlane(srcH, srcW, CV_8UC1, frame->data[0], static_cast<size_t>(frame->linesize[0]));
        if (dstW == srcW && dstH == srcH) {
            return yPlane.clone();
        }
        cv::Mat out(dstH, dstW, CV_8UC1);
        const double scale = static_cast<double>(srcW) / static_cast<double>(dstW);
        // Fast 2-tap diagonal box downsample for >= 1.25x reduction (super fast on 4K -> 960/640!)
        if (scale >= 1.25) {
            const float stepX = static_cast<float>(srcW) / static_cast<float>(dstW);
            const float stepY = static_cast<float>(srcH) / static_cast<float>(dstH);
            const int maxX = srcW - 1;
            const int maxY = srcH - 1;
            const uint8_t* base = frame->data[0];
            const ptrdiff_t stride = frame->linesize[0];

            // Precompute X lookup table once per call (tiny: <= 1920 ints)
            std::vector<int> x0Lut(static_cast<size_t>(dstW));
            std::vector<int> x1Lut(static_cast<size_t>(dstW));
            for (int x = 0; x < dstW; ++x) {
                int x0 = std::min(maxX, static_cast<int>((x + 0.25f) * stepX));
                int x1 = std::min(maxX, static_cast<int>((x + 0.75f) * stepX));
                x0Lut[static_cast<size_t>(x)] = x0;
                x1Lut[static_cast<size_t>(x)] = x1;
            }
            for (int y = 0; y < dstH; ++y) {
                const int y0 = std::min(maxY, static_cast<int>((y + 0.25f) * stepY));
                const int y1 = std::min(maxY, static_cast<int>((y + 0.75f) * stepY));
                const uint8_t* r0 = base + y0 * stride;
                const uint8_t* r1 = base + y1 * stride;
                uint8_t* dst = out.ptr<uint8_t>(y);
                for (int x = 0; x < dstW; ++x) {
                    const int v = static_cast<int>(r0[x0Lut[static_cast<size_t>(x)]]) +
                                  static_cast<int>(r1[x1Lut[static_cast<size_t>(x)]]);
                    dst[x] = static_cast<uint8_t>((v + 1) >> 1);
                }
            }
            return out;
        }
        cv::resize(yPlane, out, cv::Size(dstW, dstH), 0.0, 0.0, cv::INTER_LINEAR);
        return out;
    }

    // 10-bit / 12-bit / 16-bit / packed YUV / RGB fallback via libswscale directly to GRAY8
    if (!fallbackSws || swsSrcW != srcW || swsSrcH != srcH || swsSrcFmt != frame->format ||
        swsDstW != dstW || swsDstH != dstH) {
        if (fallbackSws) sws_freeContext(fallbackSws);
        fallbackSws = sws_getContext(srcW, srcH, fmt, dstW, dstH, AV_PIX_FMT_GRAY8,
                                     SWS_FAST_BILINEAR, nullptr, nullptr, nullptr);
        swsSrcW = srcW;
        swsSrcH = srcH;
        swsSrcFmt = frame->format;
        swsDstW = dstW;
        swsDstH = dstH;
    }
    if (!fallbackSws) return {};

    cv::Mat out(dstH, dstW, CV_8UC1);
    uint8_t* dstData[4] = { out.data, nullptr, nullptr, nullptr };
    int dstLinesize[4]  = { static_cast<int>(out.step[0]), 0, 0, 0 };
    sws_scale(fallbackSws, frame->data, frame->linesize, 0, srcH, dstData, dstLinesize);
    return out;
}

// Helper: try opening decoder with optional CUDA/VAAPI hardware acceleration, else multi-threaded CPU
struct OpenDecoderResult {
    AVCodecContext* ctx{nullptr};
    AVBufferRef* hwDeviceCtx{nullptr};
    AVPixelFormat hwPixFmt{AV_PIX_FMT_NONE};
    std::string decoderName;
};

OpenDecoderResult openVideoDecoder(AVStream* vStream, bool preferHwDecode) {
    OpenDecoderResult res;
    if (!vStream || !vStream->codecpar) return res;

    const AVCodec* codec = avcodec_find_decoder(vStream->codecpar->codec_id);
    if (!codec) return res;

    // Try OS-native hardware video decode first when requested and supported by the codec
    if (preferHwDecode) {
#if defined(__APPLE__)
        const AVHWDeviceType hwTypes[] = { AV_HWDEVICE_TYPE_VIDEOTOOLBOX };
        const char* hwNames[] = { "VideoToolbox" };
        constexpr int kNumHw = 1;
#elif defined(_WIN32)
        const AVHWDeviceType hwTypes[] = { AV_HWDEVICE_TYPE_CUDA, AV_HWDEVICE_TYPE_D3D11VA };
        const char* hwNames[] = { "NVDEC (CUDA)", "D3D11VA" };
        constexpr int kNumHw = 2;
#else
        const AVHWDeviceType hwTypes[] = { AV_HWDEVICE_TYPE_CUDA, AV_HWDEVICE_TYPE_VAAPI };
        const char* hwNames[] = { "NVDEC (CUDA)", "VAAPI" };
        constexpr int kNumHw = 2;
#endif

        for (int ti = 0; ti < kNumHw; ++ti) {
            AVPixelFormat foundPixFmt = AV_PIX_FMT_NONE;
            for (int i = 0;; ++i) {
                const AVCodecHWConfig* cfg = avcodec_get_hw_config(codec, i);
                if (!cfg) break;
                if ((cfg->methods & AV_CODEC_HW_CONFIG_METHOD_HW_DEVICE_CTX) &&
                    cfg->device_type == hwTypes[ti]) {
                    foundPixFmt = cfg->pix_fmt;
                    break;
                }
            }
            if (foundPixFmt == AV_PIX_FMT_NONE) continue;

            AVBufferRef* hwDev = nullptr;
            if (av_hwdevice_ctx_create(&hwDev, hwTypes[ti], nullptr, nullptr, 0) < 0) {
                continue;
            }

            AVCodecContext* ctx = avcodec_alloc_context3(codec);
            if (!ctx || avcodec_parameters_to_context(ctx, vStream->codecpar) < 0) {
                if (ctx) avcodec_free_context(&ctx);
                av_buffer_unref(&hwDev);
                continue;
            }
            ctx->hw_device_ctx = av_buffer_ref(hwDev);
            ctx->extra_hw_frames = 4;
            res.hwPixFmt = foundPixFmt;
            // Note: caller must keep res alive or update opaque; we set a static/persistent slot below
            if (avcodec_open2(ctx, codec, nullptr) >= 0) {
                res.ctx = ctx;
                res.hwDeviceCtx = hwDev;
                res.decoderName = std::string(hwNames[ti]) + " (" + codec->name + ")";
                return res;
            }
            avcodec_free_context(&ctx);
            av_buffer_unref(&hwDev);
            res.hwPixFmt = AV_PIX_FMT_NONE;
        }
    }

    // Multi-threaded CPU decode fallback (fast for ProRes, DNxHR, MJPEG, or systems without NVDEC)
    AVCodecContext* ctx = avcodec_alloc_context3(codec);
    if (!ctx) return res;
    if (avcodec_parameters_to_context(ctx, vStream->codecpar) < 0) {
        avcodec_free_context(&ctx);
        return res;
    }
    ctx->thread_count = 0; // auto all cores
    ctx->thread_type = FF_THREAD_FRAME | FF_THREAD_SLICE;
    if (avcodec_open2(ctx, codec, nullptr) < 0) {
        avcodec_free_context(&ctx);
        return res;
    }
    res.ctx = ctx;
    res.decoderName = std::string("CPU Multi-Thread (") + codec->name + ")";
    return res;
}

double computeStreamFps(AVFormatContext* fmtCtx, AVStream* st) {
    AVRational fr = av_guess_frame_rate(fmtCtx, st, nullptr);
    if (fr.num > 0 && fr.den > 0) {
        double v = av_q2d(fr);
        if (std::isfinite(v) && v > 1.0 && v < 1000.0) return v;
    }
    if (st->avg_frame_rate.num > 0 && st->avg_frame_rate.den > 0) {
        double v = av_q2d(st->avg_frame_rate);
        if (std::isfinite(v) && v > 1.0 && v < 1000.0) return v;
    }
    return 25.0;
}

int estimateFrameCount(AVFormatContext* fmtCtx, AVStream* st, double fps) {
    if (st->nb_frames > 0 && st->nb_frames < 10000000) {
        return static_cast<int>(st->nb_frames);
    }
    double dur = 0.0;
    if (st->duration != AV_NOPTS_VALUE && st->duration > 0) {
        dur = static_cast<double>(st->duration) * av_q2d(st->time_base);
    } else if (fmtCtx->duration != AV_NOPTS_VALUE && fmtCtx->duration > 0) {
        dur = static_cast<double>(fmtCtx->duration) / static_cast<double>(AV_TIME_BASE);
    }
    if (dur > 0.0 && fps > 0.0) {
        return std::max(1, static_cast<int>(std::llround(dur * fps)));
    }
    return 0;
}

// Convert decoded AVFrame (HW or SW) to top-down CV_8UC4 RGBA
bool avFrameToRgba(AVFrame* srcFrame, AVFrame* swTmpFrame,
                   SwsContext*& swsCtx, int& swsW, int& swsH, int& swsFmt,
                   cv::Mat& outRgba) {
    AVFrame* useFrame = srcFrame;
    if (srcFrame->hw_frames_ctx) {
        av_frame_unref(swTmpFrame);
        if (av_hwframe_transfer_data(swTmpFrame, srcFrame, 0) < 0) return false;
        useFrame = swTmpFrame;
    }
    const int w = useFrame->width;
    const int h = useFrame->height;
    const AVPixelFormat fmt = static_cast<AVPixelFormat>(useFrame->format);
    if (w <= 0 || h <= 0 || fmt == AV_PIX_FMT_NONE) return false;

    if (!swsCtx || swsW != w || swsH != h || swsFmt != useFrame->format) {
        if (swsCtx) sws_freeContext(swsCtx);
        swsCtx = sws_getContext(w, h, fmt, w, h, AV_PIX_FMT_RGBA,
                                SWS_BILINEAR, nullptr, nullptr, nullptr);
        swsW = w;
        swsH = h;
        swsFmt = useFrame->format;
    }
    if (!swsCtx) return false;

    if (outRgba.empty() || outRgba.cols != w || outRgba.rows != h || outRgba.type() != CV_8UC4) {
        outRgba.create(h, w, CV_8UC4);
    }
    uint8_t* dstData[4] = { outRgba.data, nullptr, nullptr, nullptr };
    int dstLinesize[4]  = { static_cast<int>(outRgba.step[0]), 0, 0, 0 };
    sws_scale(swsCtx, useFrame->data, useFrame->linesize, 0, h, dstData, dstLinesize);
    return true;
}

} // namespace

lfstab::AnalysisConfig makeAnalysisConfig(int trackChoice) {
    lfstab::AnalysisConfig cfg;
    const int c = std::clamp(trackChoice, 0, 7);
    cfg.trackChoice = static_cast<uint8_t>(c);
    switch (c) {
        case 0: cfg.proxyWidth = 960;  cfg.proxyDivisor = 0; cfg.frameStep = 1; break;
        case 1: cfg.proxyWidth = 1280; cfg.proxyDivisor = 0; cfg.frameStep = 1; break;
        case 2: cfg.proxyWidth = 640;  cfg.proxyDivisor = 0; cfg.frameStep = 1; break;
        case 3: cfg.proxyWidth = 640;  cfg.proxyDivisor = 0; cfg.frameStep = 2; break;
        case 4: cfg.proxyWidth = 0;    cfg.proxyDivisor = 1; cfg.frameStep = 1; break;
        case 5: cfg.proxyWidth = 0;    cfg.proxyDivisor = 2; cfg.frameStep = 1; break;
        case 6: cfg.proxyWidth = 0;    cfg.proxyDivisor = 4; cfg.frameStep = 1; break;
        case 7: cfg.proxyWidth = 0;    cfg.proxyDivisor = 8; cfg.frameStep = 1; break;
        default: cfg.proxyWidth = 960; cfg.proxyDivisor = 0; cfg.frameStep = 1; break;
    }
    return cfg;
}

const char* trackChoiceLabel(int trackChoice) {
    static const char* kLabels[8] = {
        "Standard (960)",
        "High (1280)",
        "Fast (640)",
        "Faster (640 1/2 rate)",
        "Original size",
        "1/2 size",
        "1/4 size",
        "1/8 size"
    };
    return kLabels[std::clamp(trackChoice, 0, 7)];
}

std::string formatStatusLine(const lfstab::SolvedTrajectory& solved, int trackChoice) {
    std::ostringstream oss;
    oss << trackChoiceLabel(trackChoice) << " | "
        << solved.totalFrames << "f | Zoom +" << std::fixed << std::setprecision(1)
        << std::max(0.0, (solved.maxAppliedZoom - 1.0) * 100.0) << "% | Track "
        << static_cast<int>(std::round(solved.avgInlierRatio * 100.0)) << "%";
    if (solved.segmentCount > 1) {
        oss << " | " << solved.segmentCount << " shots";
    }
    return oss.str();
}

VideoInfo probeVideoFile(const std::string& path) {
    VideoInfo info;
    info.path = path;
    info.filename = std::filesystem::path(path).filename().string();

    AVFormatContext* fmtCtx = nullptr;
    if (avformat_open_input(&fmtCtx, path.c_str(), nullptr, nullptr) < 0) {
        return info;
    }
    if (avformat_find_stream_info(fmtCtx, nullptr) < 0) {
        avformat_close_input(&fmtCtx);
        return info;
    }

    int vIdx = av_find_best_stream(fmtCtx, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    int aIdx = av_find_best_stream(fmtCtx, AVMEDIA_TYPE_AUDIO, -1, -1, nullptr, 0);
    if (vIdx < 0) {
        avformat_close_input(&fmtCtx);
        return info;
    }

    AVStream* vst = fmtCtx->streams[vIdx];
    info.width  = vst->codecpar->width;
    info.height = vst->codecpar->height;
    info.fps    = computeStreamFps(fmtCtx, vst);
    info.frameCount = estimateFrameCount(fmtCtx, vst, info.fps);
    if (fmtCtx->duration != AV_NOPTS_VALUE && fmtCtx->duration > 0) {
        info.durationSec = static_cast<double>(fmtCtx->duration) / static_cast<double>(AV_TIME_BASE);
    } else if (info.frameCount > 0 && info.fps > 0.0) {
        info.durationSec = static_cast<double>(info.frameCount) / info.fps;
    }
    if (const AVCodec* dec = avcodec_find_decoder(vst->codecpar->codec_id)) {
        info.codecName = dec->name ? dec->name : "unknown";
    }
    if (const char* pf = av_get_pix_fmt_name(static_cast<AVPixelFormat>(vst->codecpar->format))) {
        info.pixFmtName = pf;
    }
    info.hasAudio = (aIdx >= 0);

    // Grab first frame for Media Pool thumbnail (160x90)
    auto dec = openVideoDecoder(vst, false);
    if (dec.ctx) {
        AVPacket* pkt = av_packet_alloc();
        AVFrame* frm = av_frame_alloc();
        AVFrame* swTmp = av_frame_alloc();
        SwsContext* sws = nullptr;
        int sw = 0, sh = 0, sf = -1;
        bool gotThumb = false;

        while (!gotThumb && av_read_frame(fmtCtx, pkt) >= 0) {
            if (pkt->stream_index == vIdx) {
                if (avcodec_send_packet(dec.ctx, pkt) >= 0) {
                    if (avcodec_receive_frame(dec.ctx, frm) >= 0) {
                        cv::Mat fullRgba;
                        if (avFrameToRgba(frm, swTmp, sws, sw, sh, sf, fullRgba)) {
                            const int tw = 160;
                            const int th = std::max(45, std::min(120, static_cast<int>(
                                std::llround(160.0 * static_cast<double>(fullRgba.rows) / std::max(1, fullRgba.cols)))));
                            cv::resize(fullRgba, info.thumbnailRgba, cv::Size(tw, th), 0, 0, cv::INTER_AREA);
                            gotThumb = true;
                        }
                    }
                }
            }
            av_packet_unref(pkt);
        }
        if (sws) sws_freeContext(sws);
        av_frame_free(&swTmp);
        av_frame_free(&frm);
        av_packet_free(&pkt);
        avcodec_free_context(&dec.ctx);
        if (dec.hwDeviceCtx) av_buffer_unref(&dec.hwDeviceCtx);
    }

    avformat_close_input(&fmtCtx);
    info.valid = (info.width > 0 && info.height > 0);
    return info;
}

AnalysisOutput analyzeVideoClip(
    const std::string& path,
    const lfstab::AnalysisConfig& cfg,
    bool preferHwDecode,
    std::atomic<bool>& cancelFlag,
    const std::function<void(const AnalysisProgress&)>& onProgress,
    int startFrame,
    int endFrame) {

    AnalysisOutput result;
    const auto tStart = std::chrono::steady_clock::now();

    AVFormatContext* fmtCtx = nullptr;
    if (avformat_open_input(&fmtCtx, path.c_str(), nullptr, nullptr) < 0) {
        result.error = "Failed to open video file.";
        return result;
    }
    if (avformat_find_stream_info(fmtCtx, nullptr) < 0) {
        avformat_close_input(&fmtCtx);
        result.error = "Failed to read stream info.";
        return result;
    }

    int vIdx = av_find_best_stream(fmtCtx, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    if (vIdx < 0) {
        avformat_close_input(&fmtCtx);
        result.error = "No video stream found.";
        return result;
    }

    AVStream* vst = fmtCtx->streams[vIdx];
    const double fps = computeStreamFps(fmtCtx, vst);
    const int estTotal = estimateFrameCount(fmtCtx, vst, fps);
    const int srcW = vst->codecpar->width;
    const int srcH = vst->codecpar->height;
    const int proxyW = cfg.resolveProxyWidth(srcW);
    const int frameStep = std::max(1, cfg.frameStep);

    auto dec = openVideoDecoder(vst, preferHwDecode);
    if (!dec.ctx) {
        avformat_close_input(&fmtCtx);
        result.error = "Failed to initialize video decoder.";
        return result;
    }
    result.decoderName = dec.decoderName;

    result.blob.aspectRatio = static_cast<double>(srcW) / static_cast<double>(std::max(1, srcH));
    result.blob.trackMode   = cfg.trackChoice;

    // 3-stage pipelined optical flow (same exact algorithm as LightFlowOFX v1.2.4, zero RGBA copy!)
    struct RawItem {
        int seq{0};
        int frame{0};
        cv::Mat rawGray;
    };

    const unsigned int hwCores = std::max(2u, std::thread::hardware_concurrency());
    const int numPrepWorkers = std::clamp(static_cast<int>(hwCores / 2u), 2, 6);
    constexpr size_t kMaxRawQueueDepth = 24;

    std::mutex rawMtx;
    std::condition_variable rawCv;
    std::deque<RawItem> rawQueue;
    bool decodeDone = false;

    std::mutex readyMtx;
    std::condition_variable readyCv;
    std::map<int, lfstab::PreparedFrameProxy> readyMap;
    int activePrepWorkers = numPrepWorkers;

    std::atomic<bool> stopPipeline{false};
    std::atomic<int> trackedCount{0};

    // Stage 2: Parallel CLAHE + LK pyramid + Shi-Tomasi features
    std::vector<std::thread> prepWorkers;
    prepWorkers.reserve(static_cast<size_t>(numPrepWorkers));
    for (int w = 0; w < numPrepWorkers; ++w) {
        prepWorkers.emplace_back([&]() {
            while (true) {
                RawItem item;
                {
                    std::unique_lock<std::mutex> lk(rawMtx);
                    rawCv.wait(lk, [&]() {
                        return stopPipeline.load(std::memory_order_relaxed) ||
                               !rawQueue.empty() || decodeDone;
                    });
                    if (stopPipeline.load(std::memory_order_relaxed)) break;
                    if (rawQueue.empty()) {
                        if (decodeDone) break;
                        continue;
                    }
                    item = std::move(rawQueue.front());
                    rawQueue.pop_front();
                }
                rawCv.notify_one();

                lfstab::PreparedFrameProxy prep = lfstab::MotionTracker::prepareFrameProxy(
                    item.rawGray, item.frame, cfg, false, true);
                {
                    std::lock_guard<std::mutex> lk(readyMtx);
                    readyMap.emplace(item.seq, std::move(prep));
                }
                readyCv.notify_one();
            }
            {
                std::lock_guard<std::mutex> lk(readyMtx);
                --activePrepWorkers;
            }
            readyCv.notify_all();
        });
    }

    // Stage 3: Ordered bidirectional LK tracker + anchor drift lock
    std::thread trackerThread([&]() {
        bool hasFirst = false;
        lfstab::PreparedFrameProxy prevProxy;
        lfstab::PreparedFrameProxy anchorProxy;
        std::vector<int> anchorWindowFrames;
        double accumDx = 0.0, accumDy = 0.0, accumAng = 0.0, accumLogS = 0.0;
        bool hasPrevStep = false;
        lfstab::FrameStepMotion prevStep{};
        int nextSeq = 0;

        while (true) {
            lfstab::PreparedFrameProxy currProxy;
            {
                std::unique_lock<std::mutex> lk(readyMtx);
                readyCv.wait(lk, [&]() {
                    return stopPipeline.load(std::memory_order_relaxed) ||
                           readyMap.find(nextSeq) != readyMap.end() ||
                           (activePrepWorkers == 0 && readyMap.empty());
                });
                if (stopPipeline.load(std::memory_order_relaxed)) break;
                auto it = readyMap.find(nextSeq);
                if (it == readyMap.end()) {
                    if (activePrepWorkers == 0) break;
                    continue;
                }
                currProxy = std::move(it->second);
                readyMap.erase(it);
            }
            ++nextSeq;
            if (!currProxy.valid) continue;

            if (!hasFirst) {
                lfstab::FrameStepMotion initStep;
                initStep.frame = currProxy.frame;
                result.blob.steps[currProxy.frame] = initStep;
                prevProxy = currProxy;
                anchorProxy = currProxy;
                hasFirst = true;
                trackedCount.store(1, std::memory_order_relaxed);
                continue;
            }

            const int f = currProxy.frame;
            lfstab::FrameStepMotion step = lfstab::MotionTracker::estimateStepPrepared(
                prevProxy, currProxy, f, cfg, hasPrevStep ? &prevStep : nullptr);
            splitStepIntoSingleFrames(step, prevProxy.frame, f, result.blob.steps, anchorWindowFrames);
            prevStep = result.blob.steps[f];
            hasPrevStep = true;
            trackedCount.store(static_cast<int>(result.blob.steps.size()), std::memory_order_relaxed);

            if ((step.flags & lfstab::FrameStepMotion::kFlagCut) != 0) {
                anchorProxy = currProxy;
                anchorWindowFrames.clear();
                accumDx = accumDy = accumAng = accumLogS = 0.0;
            } else {
                accumDx   += step.simDx;
                accumDy   += step.simDy;
                accumAng  += step.simAngle;
                accumLogS += step.simLogScale;

                const double dispFromAnchor = std::hypot(accumDx, accumDy);
                if (dispFromAnchor > 0.10 || anchorWindowFrames.size() >= 48) {
                    anchorProxy = currProxy;
                    anchorWindowFrames.clear();
                    accumDx = accumDy = accumAng = accumLogS = 0.0;
                } else if (anchorWindowFrames.size() >= 24 && anchorProxy.valid) {
                    lfstab::FrameStepMotion direct = lfstab::MotionTracker::estimateStepPrepared(
                        anchorProxy, currProxy, f, cfg);
                    if ((direct.flags & lfstab::FrameStepMotion::kFlagCut) == 0 &&
                        direct.inlierRatio >= 0.35f && direct.inlierCount >= 40) {
                        const double ddx = direct.simDx - accumDx;
                        const double ddy = direct.simDy - accumDy;
                        const double dang = direct.simAngle - accumAng;
                        const double dls = direct.simLogScale - accumLogS;
                        if (std::hypot(ddx, ddy) < 0.045 && std::abs(dang) < 0.04 && std::abs(dls) < 0.025) {
                            const double invN = 1.0 / static_cast<double>(anchorWindowFrames.size());
                            for (int wf : anchorWindowFrames) {
                                auto sit = result.blob.steps.find(wf);
                                if (sit == result.blob.steps.end()) continue;
                                sit->second.simDx       += ddx * invN;
                                sit->second.simDy       += ddy * invN;
                                sit->second.simAngle    += dang * invN;
                                sit->second.simLogScale += dls * invN;
                                sit->second.transDx     += ddx * invN;
                                sit->second.transDy     += ddy * invN;
                            }
                        }
                    }
                    anchorProxy = currProxy;
                    anchorWindowFrames.clear();
                    accumDx = accumDy = accumAng = accumLogS = 0.0;
                }
            }

            prevProxy = std::move(currProxy);
        }
    });

    // Stage 1: Sequential FFmpeg decode + direct Y-plane proxy extraction
    AVPacket* pkt = av_packet_alloc();
    AVFrame* frm = av_frame_alloc();
    AVFrame* swFrm = av_frame_alloc();
    SwsContext* fallbackSws = nullptr;
    int swsW = 0, swsH = 0, swsFmt = -1, swsDW = 0, swsDH = 0;

    int frameIdx = 0;
    int seq = 0;
    int lastEnqueuedFrame = -1;
    AVFrame* pendingLastFrame = av_frame_alloc();
    int pendingLastFrameIdx = -1;
    bool hasPendingLast = false;

    const int rangeStart = std::max(0, startFrame);
    const int rangeEnd   = (endFrame >= rangeStart) ? endFrame : -1;
    const int expectedRangeTotal = (rangeEnd >= 0) ? (rangeEnd - rangeStart + 1) : std::max(1, estTotal - rangeStart);

    auto lastProgTime = tStart;

    auto pushFrameIfWanted = [&](AVFrame* decoded, int fIdx, bool forceInclude) {
        if (fIdx < rangeStart) return;
        if (rangeEnd >= 0 && fIdx > rangeEnd) return;

        const bool isSampled = forceInclude || ((fIdx - rangeStart) % frameStep == 0);
        if (!isSampled) {
            // Keep a ref to the most recent skipped frame in case it turns out to be the final frame
            av_frame_unref(pendingLastFrame);
            av_frame_ref(pendingLastFrame, decoded);
            pendingLastFrameIdx = fIdx;
            hasPendingLast = true;
            return;
        }
        hasPendingLast = false;

        AVFrame* useF = decoded;
        if (decoded->hw_frames_ctx) {
            av_frame_unref(swFrm);
            if (av_hwframe_transfer_data(swFrm, decoded, 0) < 0) return;
            useF = swFrm;
        }

        cv::Mat rawGray = extractLumaProxyDirect(useF, proxyW, fallbackSws,
                                                 swsW, swsH, swsFmt, swsDW, swsDH);
        if (rawGray.empty()) return;

        {
            std::unique_lock<std::mutex> lk(rawMtx);
            rawCv.wait(lk, [&]() {
                return stopPipeline.load(std::memory_order_relaxed) ||
                       rawQueue.size() < kMaxRawQueueDepth;
            });
            if (stopPipeline.load(std::memory_order_relaxed)) return;
            rawQueue.push_back(RawItem{seq++, fIdx, std::move(rawGray)});
            lastEnqueuedFrame = fIdx;
        }
        rawCv.notify_one();
    };

    auto reportProgressIfDue = [&](int curF) {
        if (!onProgress) return;
        const auto now = std::chrono::steady_clock::now();
        if (std::chrono::duration_cast<std::chrono::milliseconds>(now - lastProgTime).count() < 50) return;
        lastProgTime = now;
        const double elapsed = std::chrono::duration<double>(now - tStart).count();
        const int doneF = std::max(1, curF - rangeStart + 1);
        AnalysisProgress p;
        p.currentFrame = doneF;
        p.totalFrames  = std::max(doneF, expectedRangeTotal);
        p.elapsedSec   = elapsed;
        p.fps          = (elapsed > 0.02) ? (static_cast<double>(doneF) / elapsed) : 0.0;
        p.decoderName  = dec.decoderName;
        onProgress(p);
    };

    bool reachedRangeEnd = false;
    while (!reachedRangeEnd) {
        if (cancelFlag.load(std::memory_order_relaxed)) {
            result.cancelled = true;
            stopPipeline.store(true, std::memory_order_relaxed);
            rawCv.notify_all();
            readyCv.notify_all();
            break;
        }
        int r = av_read_frame(fmtCtx, pkt);
        if (r < 0) break;
        if (pkt->stream_index == vIdx) {
            if (avcodec_send_packet(dec.ctx, pkt) >= 0) {
                while (avcodec_receive_frame(dec.ctx, frm) >= 0) {
                    const int fIdx = frameIdx++;
                    const bool isFinalInRange = (rangeEnd >= 0 && fIdx == rangeEnd);
                    pushFrameIfWanted(frm, fIdx, isFinalInRange);
                    reportProgressIfDue(fIdx);
                    av_frame_unref(frm);
                    if (rangeEnd >= 0 && fIdx >= rangeEnd) {
                        reachedRangeEnd = true;
                        break;
                    }
                    if (cancelFlag.load(std::memory_order_relaxed)) {
                        result.cancelled = true;
                        stopPipeline.store(true, std::memory_order_relaxed);
                        break;
                    }
                }
            }
        }
        av_packet_unref(pkt);
    }

    // Flush decoder
    if (!result.cancelled && !reachedRangeEnd) {
        avcodec_send_packet(dec.ctx, nullptr);
        while (avcodec_receive_frame(dec.ctx, frm) >= 0) {
            const int fIdx = frameIdx++;
            const bool isFinalInRange = (rangeEnd >= 0 && fIdx == rangeEnd);
            pushFrameIfWanted(frm, fIdx, isFinalInRange);
            av_frame_unref(frm);
            if (rangeEnd >= 0 && fIdx >= rangeEnd) break;
        }
    }

    // Ensure the very last decoded frame is always included in frameStep == 2 mode
    if (!result.cancelled && hasPendingLast && pendingLastFrameIdx > lastEnqueuedFrame) {
        pushFrameIfWanted(pendingLastFrame, pendingLastFrameIdx, true);
    }

    {
        std::lock_guard<std::mutex> lk(rawMtx);
        decodeDone = true;
    }
    rawCv.notify_all();

    for (auto& t : prepWorkers) {
        if (t.joinable()) t.join();
    }
    if (trackerThread.joinable()) trackerThread.join();

    if (fallbackSws) sws_freeContext(fallbackSws);
    av_frame_free(&pendingLastFrame);
    av_frame_free(&swFrm);
    av_frame_free(&frm);
    av_packet_free(&pkt);
    avcodec_free_context(&dec.ctx);
    if (dec.hwDeviceCtx) av_buffer_unref(&dec.hwDeviceCtx);
    avformat_close_input(&fmtCtx);

    const double totalElapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - tStart).count();

    result.analyzedFrames = static_cast<int>(result.blob.steps.size());
    result.elapsedSec     = totalElapsed;
    result.avgFps         = (totalElapsed > 0.001) ? (static_cast<double>(result.analyzedFrames) / totalElapsed) : 0.0;
    result.ok             = (!result.cancelled && result.analyzedFrames >= 2);
    if (!result.ok && !result.cancelled && result.error.empty()) {
        result.error = "Clip had fewer than 2 decodable frames.";
    }
    return result;
}

ExportResult exportStabilizedClip(
    const std::string& inputPath,
    const lfstab::SolvedTrajectory& solved,
    const lfstab::WarpRenderOptions& warpOpts,
    const ExportConfig& exportCfg,
    bool preferHwDecode,
    std::atomic<bool>& cancelFlag,
    const std::function<void(const ExportProgress&)>& onProgress) {

    ExportResult res;
    res.outputPath = exportCfg.outputPath;
    const auto tStart = std::chrono::steady_clock::now();

    AVFormatContext* inFmt = nullptr;
    if (avformat_open_input(&inFmt, inputPath.c_str(), nullptr, nullptr) < 0) {
        res.error = "Failed to open input clip for export.";
        return res;
    }
    if (avformat_find_stream_info(inFmt, nullptr) < 0) {
        avformat_close_input(&inFmt);
        res.error = "Failed to inspect input clip streams.";
        return res;
    }

    int inVIdx = av_find_best_stream(inFmt, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    int inAIdx = exportCfg.copyAudio ? av_find_best_stream(inFmt, AVMEDIA_TYPE_AUDIO, -1, -1, nullptr, 0) : -1;
    if (inVIdx < 0) {
        avformat_close_input(&inFmt);
        res.error = "No video stream in input file.";
        return res;
    }

    AVStream* inVst = inFmt->streams[inVIdx];
    const int W = inVst->codecpar->width;
    const int H = inVst->codecpar->height;
    const double fps = computeStreamFps(inFmt, inVst);
    const int estTotal = estimateFrameCount(inFmt, inVst, fps);

    auto dec = openVideoDecoder(inVst, preferHwDecode);
    if (!dec.ctx) {
        avformat_close_input(&inFmt);
        res.error = "Failed to open video decoder for export.";
        return res;
    }

    // Open output muxer
    AVFormatContext* outFmt = nullptr;
    if (avformat_alloc_output_context2(&outFmt, nullptr, nullptr, exportCfg.outputPath.c_str()) < 0 || !outFmt) {
        avcodec_free_context(&dec.ctx);
        if (dec.hwDeviceCtx) av_buffer_unref(&dec.hwDeviceCtx);
        avformat_close_input(&inFmt);
        res.error = "Failed to create output container.";
        return res;
    }

    // Pick encoder according to ExportCodec with automatic hardware -> software fallback
    const AVCodec* encCodec = nullptr;
    AVPixelFormat encPixFmt = AV_PIX_FMT_YUV420P;
    std::string chosenEncName;
    AVDictionary* encOpts = nullptr;

    auto tryOpenEncoder = [&](const char* name, AVPixelFormat pixFmt,
                              const std::vector<std::pair<const char*, std::string>>& opts) -> AVCodecContext* {
        const AVCodec* c = avcodec_find_encoder_by_name(name);
        if (!c) return nullptr;
        AVCodecContext* ctx = avcodec_alloc_context3(c);
        if (!ctx) return nullptr;
        ctx->width = W;
        ctx->height = H;
        AVRational fr = av_d2q(fps, 100000);
        ctx->framerate = fr;
        ctx->time_base = av_inv_q(fr);
        ctx->pix_fmt = pixFmt;
        ctx->gop_size = std::max(1, static_cast<int>(std::llround(fps)));
        ctx->thread_count = 0;
        if (outFmt->oformat->flags & AVFMT_GLOBALHEADER) {
            ctx->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
        }
        // DNxHR requires a bitrate hint or profile
        if (std::string(name) == "dnxhd") {
            ctx->bit_rate = 0;
        }
        AVDictionary* d = nullptr;
        for (const auto& kv : opts) {
            av_dict_set(&d, kv.first, kv.second.c_str(), 0);
        }
        int err = avcodec_open2(ctx, c, &d);
        av_dict_free(&d);
        if (err < 0) {
            avcodec_free_context(&ctx);
            return nullptr;
        }
        encCodec = c;
        encPixFmt = pixFmt;
        chosenEncName = name;
        return ctx;
    };

    AVCodecContext* encCtx = nullptr;
    const int crf = std::clamp(exportCfg.qualityCrf, 12, 30);

    if (exportCfg.codec == ExportCodec::H264_Auto) {
#if defined(__APPLE__)
        encCtx = tryOpenEncoder("h264_videotoolbox", AV_PIX_FMT_NV12,
                                {{"q:v", std::to_string(std::clamp(100 - crf * 2, 40, 85))}});
#else
        encCtx = tryOpenEncoder("h264_nvenc", AV_PIX_FMT_NV12,
                                {{"preset", "p4"}, {"rc", "vbr"}, {"cq", std::to_string(crf)}, {"b", "0"}});
#endif
        if (!encCtx) {
            encCtx = tryOpenEncoder("libx264", AV_PIX_FMT_YUV420P,
                                    {{"preset", "fast"}, {"crf", std::to_string(crf)}});
        }
        if (!encCtx) {
            encCtx = tryOpenEncoder("mpeg4", AV_PIX_FMT_YUV420P, {{"qscale:v", "3"}});
        }
    } else if (exportCfg.codec == ExportCodec::HEVC_Auto) {
#if defined(__APPLE__)
        encCtx = tryOpenEncoder("hevc_videotoolbox", AV_PIX_FMT_NV12,
                                {{"q:v", std::to_string(std::clamp(100 - crf * 2, 40, 85))}});
#else
        encCtx = tryOpenEncoder("hevc_nvenc", AV_PIX_FMT_NV12,
                                {{"preset", "p4"}, {"rc", "vbr"}, {"cq", std::to_string(crf)}, {"b", "0"}});
#endif
        if (!encCtx) {
            encCtx = tryOpenEncoder("libx265", AV_PIX_FMT_YUV420P,
                                    {{"preset", "fast"}, {"crf", std::to_string(crf)}});
        }
        if (!encCtx) {
            encCtx = tryOpenEncoder("libx264", AV_PIX_FMT_YUV420P,
                                    {{"preset", "fast"}, {"crf", std::to_string(crf)}});
        }
    } else if (exportCfg.codec == ExportCodec::ProRes422HQ) {
        encCtx = tryOpenEncoder("prores_ks", AV_PIX_FMT_YUV422P10LE,
                                {{"profile", "3"}, {"vendor", "apl0"}});
    } else if (exportCfg.codec == ExportCodec::DNxHR_HQ) {
        encCtx = tryOpenEncoder("dnxhd", AV_PIX_FMT_YUV422P,
                                {{"profile", "dnxhr_hq"}});
    }

    if (!encCtx) {
        avformat_free_context(outFmt);
        avcodec_free_context(&dec.ctx);
        if (dec.hwDeviceCtx) av_buffer_unref(&dec.hwDeviceCtx);
        avformat_close_input(&inFmt);
        res.error = "No compatible FFmpeg encoder found for selected format.";
        return res;
    }
    res.encoderName = chosenEncName;

    AVStream* outVst = avformat_new_stream(outFmt, encCodec);
    avcodec_parameters_from_context(outVst->codecpar, encCtx);
    outVst->time_base = encCtx->time_base;
    outVst->avg_frame_rate = encCtx->framerate;

    // Optional lossless audio passthrough stream
    AVStream* outAst = nullptr;
    bool remuxAudio = false;
    if (inAIdx >= 0) {
        AVStream* inAst = inFmt->streams[inAIdx];
        outAst = avformat_new_stream(outFmt, nullptr);
        if (outAst && avcodec_parameters_copy(outAst->codecpar, inAst->codecpar) >= 0) {
            outAst->codecpar->codec_tag = 0;
            outAst->time_base = inAst->time_base;
            remuxAudio = true;
        }
    }

    if (!(outFmt->oformat->flags & AVFMT_NOFILE)) {
        if (avio_open(&outFmt->pb, exportCfg.outputPath.c_str(), AVIO_FLAG_WRITE) < 0) {
            avcodec_free_context(&encCtx);
            avformat_free_context(outFmt);
            avcodec_free_context(&dec.ctx);
            if (dec.hwDeviceCtx) av_buffer_unref(&dec.hwDeviceCtx);
            avformat_close_input(&inFmt);
            res.error = "Cannot open output file for writing.";
            return res;
        }
    }

    AVDictionary* muxOpts = nullptr;
    if (exportCfg.codec == ExportCodec::H264_Auto || exportCfg.codec == ExportCodec::HEVC_Auto) {
        av_dict_set(&muxOpts, "movflags", "+faststart", 0);
    }
    if (avformat_write_header(outFmt, &muxOpts) < 0) {
        av_dict_free(&muxOpts);
        // Retry without audio if audio codec wasn't supported by container (e.g. PCM in MP4)
        if (remuxAudio) {
            if (!(outFmt->oformat->flags & AVFMT_NOFILE)) avio_closep(&outFmt->pb);
            avformat_free_context(outFmt);
            avformat_alloc_output_context2(&outFmt, nullptr, nullptr, exportCfg.outputPath.c_str());
            outVst = avformat_new_stream(outFmt, encCodec);
            avcodec_parameters_from_context(outVst->codecpar, encCtx);
            outVst->time_base = encCtx->time_base;
            outVst->avg_frame_rate = encCtx->framerate;
            outAst = nullptr;
            remuxAudio = false;
            if (!(outFmt->oformat->flags & AVFMT_NOFILE)) {
                avio_open(&outFmt->pb, exportCfg.outputPath.c_str(), AVIO_FLAG_WRITE);
            }
            if (avformat_write_header(outFmt, nullptr) < 0) {
                avcodec_free_context(&encCtx);
                if (!(outFmt->oformat->flags & AVFMT_NOFILE)) avio_closep(&outFmt->pb);
                avformat_free_context(outFmt);
                avcodec_free_context(&dec.ctx);
                if (dec.hwDeviceCtx) av_buffer_unref(&dec.hwDeviceCtx);
                avformat_close_input(&inFmt);
                res.error = "Failed to write output file header.";
                return res;
            }
        } else {
            avcodec_free_context(&encCtx);
            if (!(outFmt->oformat->flags & AVFMT_NOFILE)) avio_closep(&outFmt->pb);
            avformat_free_context(outFmt);
            avcodec_free_context(&dec.ctx);
            if (dec.hwDeviceCtx) av_buffer_unref(&dec.hwDeviceCtx);
            avformat_close_input(&inFmt);
            res.error = "Failed to write output file header.";
            return res;
        }
    }
    av_dict_free(&muxOpts);

    AVPacket* inPkt  = av_packet_alloc();
    AVPacket* outPkt = av_packet_alloc();
    AVFrame* decFrm  = av_frame_alloc();
    AVFrame* swFrm   = av_frame_alloc();
    AVFrame* encFrm  = av_frame_alloc();
    encFrm->format = encPixFmt;
    encFrm->width  = W;
    encFrm->height = H;
    av_frame_get_buffer(encFrm, 32);

    SwsContext* toRgbaSws = nullptr;
    int swsW = 0, swsH = 0, swsFmt = -1;
    SwsContext* fromRgbaSws = sws_getContext(W, H, AV_PIX_FMT_RGBA, W, H, encPixFmt,
                                             SWS_BILINEAR, nullptr, nullptr, nullptr);

    cv::Mat srcRgba(H, W, CV_8UC4);
    cv::Mat dstRgba(H, W, CV_8UC4);

    const int rangeStart = std::max(0, exportCfg.startFrame);
    const int rangeEnd   = (exportCfg.endFrame >= rangeStart) ? exportCfg.endFrame : -1;
    const int expectedFrames = (rangeEnd >= 0) ? (rangeEnd - rangeStart + 1) : std::max(1, estTotal - rangeStart);

    int decodedIdx = 0;
    int encodedIdx = 0;
    auto lastProgTime = tStart;

    auto drainEncoder = [&]() {
        while (avcodec_receive_packet(encCtx, outPkt) >= 0) {
            av_packet_rescale_ts(outPkt, encCtx->time_base, outVst->time_base);
            outPkt->stream_index = outVst->index;
            av_interleaved_write_frame(outFmt, outPkt);
            av_packet_unref(outPkt);
        }
    };

    auto processDecodedFrame = [&](AVFrame* frm) {
        const int fIdx = decodedIdx++;
        if (fIdx < rangeStart) return;
        if (rangeEnd >= 0 && fIdx > rangeEnd) return;

        if (!avFrameToRgba(frm, swFrm, toRgbaSws, swsW, swsH, swsFmt, srcRgba)) return;

        // FrameWarper uses OpenFX's row-order convention where `bottomUp == true`
        // means row 0 is at the TOP of the image (matching FFmpeg top-down RGBA).
        lfstab::ImageView srcView;
        srcView.mat = srcRgba;
        srcView.width = W;
        srcView.height = H;
        srcView.bitDepth = 8;
        srcView.bottomUp = true;
        srcView.valid = true;

        lfstab::ImageView dstView;
        dstView.mat = dstRgba;
        dstView.width = W;
        dstView.height = H;
        dstView.bitDepth = 8;
        dstView.bottomUp = true;
        dstView.valid = true;

        lfstab::SolvedFrame sf;
        sf.frame = fIdx;
        if (!solved.frames.empty()) {
            auto it = solved.frames.lower_bound(fIdx);
            if (it == solved.frames.end()) {
                sf = solved.frames.rbegin()->second;
            } else if (it->first == fIdx || it == solved.frames.begin()) {
                sf = it->second;
            } else {
                auto prevIt = std::prev(it);
                sf = (fIdx - prevIt->first <= it->first - fIdx) ? prevIt->second : it->second;
            }
        }

        lfstab::FrameWarper::renderFrame(srcView, dstView, sf, warpOpts);

        av_frame_make_writable(encFrm);
        const uint8_t* srcData[4] = { dstRgba.data, nullptr, nullptr, nullptr };
        const int srcLinesize[4]  = { static_cast<int>(dstRgba.step[0]), 0, 0, 0 };
        sws_scale(fromRgbaSws, srcData, srcLinesize, 0, H, encFrm->data, encFrm->linesize);
        encFrm->pts = encodedIdx++;

        if (avcodec_send_frame(encCtx, encFrm) >= 0) {
            drainEncoder();
        }

        if (onProgress) {
            const auto now = std::chrono::steady_clock::now();
            if (std::chrono::duration_cast<std::chrono::milliseconds>(now - lastProgTime).count() >= 50) {
                lastProgTime = now;
                const double elapsed = std::chrono::duration<double>(now - tStart).count();
                ExportProgress p;
                p.currentFrame = encodedIdx;
                p.totalFrames  = std::max(encodedIdx, expectedFrames);
                p.elapsedSec   = elapsed;
                p.fps          = (elapsed > 0.02) ? (static_cast<double>(encodedIdx) / elapsed) : 0.0;
                p.encoderName  = chosenEncName;
                onProgress(p);
            }
        }
    };

    const bool fullClipRemuxAudio = remuxAudio && (rangeStart == 0) && (rangeEnd < 0);
    bool reachedEnd = false;

    while (!reachedEnd) {
        if (cancelFlag.load(std::memory_order_relaxed)) {
            res.cancelled = true;
            break;
        }
        if (av_read_frame(inFmt, inPkt) < 0) break;

        if (inPkt->stream_index == inVIdx) {
            if (avcodec_send_packet(dec.ctx, inPkt) >= 0) {
                while (avcodec_receive_frame(dec.ctx, decFrm) >= 0) {
                    processDecodedFrame(decFrm);
                    av_frame_unref(decFrm);
                    if (rangeEnd >= 0 && decodedIdx > rangeEnd) {
                        reachedEnd = true;
                        break;
                    }
                    if (cancelFlag.load(std::memory_order_relaxed)) {
                        res.cancelled = true;
                        break;
                    }
                }
            }
        } else if (fullClipRemuxAudio && inPkt->stream_index == inAIdx && outAst) {
            av_packet_rescale_ts(inPkt, inFmt->streams[inAIdx]->time_base, outAst->time_base);
            inPkt->stream_index = outAst->index;
            inPkt->pos = -1;
            av_interleaved_write_frame(outFmt, inPkt);
        }
        av_packet_unref(inPkt);
    }

    if (!res.cancelled && !reachedEnd) {
        avcodec_send_packet(dec.ctx, nullptr);
        while (avcodec_receive_frame(dec.ctx, decFrm) >= 0) {
            processDecodedFrame(decFrm);
            av_frame_unref(decFrm);
            if (rangeEnd >= 0 && decodedIdx > rangeEnd) break;
        }
    }

    if (!res.cancelled) {
        avcodec_send_frame(encCtx, nullptr);
        drainEncoder();
        av_write_trailer(outFmt);
    }

    if (toRgbaSws) sws_freeContext(toRgbaSws);
    if (fromRgbaSws) sws_freeContext(fromRgbaSws);
    av_frame_free(&encFrm);
    av_frame_free(&swFrm);
    av_frame_free(&decFrm);
    av_packet_free(&outPkt);
    av_packet_free(&inPkt);
    avcodec_free_context(&encCtx);
    if (!(outFmt->oformat->flags & AVFMT_NOFILE)) avio_closep(&outFmt->pb);
    avformat_free_context(outFmt);
    avcodec_free_context(&dec.ctx);
    if (dec.hwDeviceCtx) av_buffer_unref(&dec.hwDeviceCtx);
    avformat_close_input(&inFmt);
    av_dict_free(&encOpts);

    const double elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - tStart).count();
    res.encodedFrames = encodedIdx;
    res.elapsedSec    = elapsed;
    res.avgFps        = (elapsed > 0.001) ? (static_cast<double>(encodedIdx) / elapsed) : 0.0;
    res.ok            = (!res.cancelled && encodedIdx > 0);
    return res;
}

// ============================================================================
// VideoReader (Interactive Live Preview + Accurate Scrubbing)
// ============================================================================

struct VideoReader::Impl {
    AVFormatContext* fmtCtx{nullptr};
    AVCodecContext* decCtx{nullptr};
    AVBufferRef* hwDevCtx{nullptr};
    SwsContext* swsCtx{nullptr};
    AVPacket* pkt{nullptr};
    AVFrame* frm{nullptr};
    AVFrame* swFrm{nullptr};
    int vIdx{-1};
    int width{0};
    int height{0};
    double fps{25.0};
    int frameCount{0};
    int curFrame{-1};
    int swsW{0};
    int swsH{0};
    int swsFmt{-1};
    int64_t startPts{AV_NOPTS_VALUE};
    bool hasExactStartPts{false};
    bool eof{false};

    int ptsToFrame(int64_t pts) const {
        if (pts == AV_NOPTS_VALUE || !fmtCtx || vIdx < 0) return curFrame + 1;
        AVStream* st = fmtCtx->streams[vIdx];
        int64_t base = (startPts != AV_NOPTS_VALUE) ? startPts : 0;
        double sec = static_cast<double>(pts - base) * av_q2d(st->time_base);
        return std::max(0, static_cast<int>(std::llround(sec * fps)));
    }
};

VideoReader::VideoReader() : m_(std::make_unique<Impl>()) {}
VideoReader::~VideoReader() { close(); }

bool VideoReader::open(const std::string& path) {
    close();
    if (avformat_open_input(&m_->fmtCtx, path.c_str(), nullptr, nullptr) < 0) {
        return false;
    }
    if (avformat_find_stream_info(m_->fmtCtx, nullptr) < 0) {
        close();
        return false;
    }
    m_->vIdx = av_find_best_stream(m_->fmtCtx, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    if (m_->vIdx < 0) {
        close();
        return false;
    }
    AVStream* st = m_->fmtCtx->streams[m_->vIdx];
    auto dec = openVideoDecoder(st, false); // CPU multi-threaded gives fastest low-latency random seeking
    if (!dec.ctx) {
        close();
        return false;
    }
    m_->decCtx     = dec.ctx;
    m_->hwDevCtx   = dec.hwDeviceCtx;
    m_->width      = st->codecpar->width;
    m_->height     = st->codecpar->height;
    m_->fps        = computeStreamFps(m_->fmtCtx, st);
    m_->frameCount = estimateFrameCount(m_->fmtCtx, st, m_->fps);
    m_->startPts   = (st->start_time != AV_NOPTS_VALUE) ? st->start_time : 0;
    m_->hasExactStartPts = false;
    m_->pkt        = av_packet_alloc();
    m_->frm        = av_frame_alloc();
    m_->swFrm      = av_frame_alloc();
    m_->curFrame   = -1;
    m_->eof        = false;
    return true;
}

void VideoReader::close() {
    if (!m_) return;
    if (m_->swsCtx) { sws_freeContext(m_->swsCtx); m_->swsCtx = nullptr; }
    if (m_->swFrm)  { av_frame_free(&m_->swFrm); }
    if (m_->frm)    { av_frame_free(&m_->frm); }
    if (m_->pkt)    { av_packet_free(&m_->pkt); }
    if (m_->decCtx) { avcodec_free_context(&m_->decCtx); }
    if (m_->hwDevCtx) { av_buffer_unref(&m_->hwDevCtx); }
    if (m_->fmtCtx) { avformat_close_input(&m_->fmtCtx); }
    m_->vIdx = -1;
    m_->width = m_->height = m_->frameCount = 0;
    m_->curFrame = -1;
    m_->swsW = m_->swsH = 0;
    m_->swsFmt = -1;
    m_->eof = false;
}

bool VideoReader::isOpen() const { return m_ && m_->fmtCtx && m_->decCtx; }
int VideoReader::width() const { return m_ ? m_->width : 0; }
int VideoReader::height() const { return m_ ? m_->height : 0; }
double VideoReader::fps() const { return m_ ? m_->fps : 25.0; }
int VideoReader::frameCount() const { return m_ ? m_->frameCount : 0; }
int VideoReader::currentFrameIndex() const { return m_ ? m_->curFrame : -1; }

bool VideoReader::readNextFrame(cv::Mat& outRgba, int& outFrameIndex) {
    if (!isOpen()) return false;

    while (true) {
        int r = avcodec_receive_frame(m_->decCtx, m_->frm);
        if (r == 0) {
            if (!m_->hasExactStartPts && m_->curFrame < 0 && m_->frm->best_effort_timestamp != AV_NOPTS_VALUE) {
                m_->startPts = m_->frm->best_effort_timestamp;
                m_->hasExactStartPts = true;
            }
            const int fIdx = (m_->frm->best_effort_timestamp != AV_NOPTS_VALUE)
                ? m_->ptsToFrame(m_->frm->best_effort_timestamp)
                : (m_->curFrame + 1);
            m_->curFrame = fIdx;
            if (fIdx + 1 > m_->frameCount) m_->frameCount = fIdx + 1;
            outFrameIndex = fIdx;
            bool ok = avFrameToRgba(m_->frm, m_->swFrm, m_->swsCtx,
                                    m_->swsW, m_->swsH, m_->swsFmt, outRgba);
            av_frame_unref(m_->frm);
            return ok;
        }
        if (r == AVERROR_EOF) {
            m_->eof = true;
            return false;
        }
        if (m_->eof) return false;

        int pr = av_read_frame(m_->fmtCtx, m_->pkt);
        if (pr < 0) {
            m_->eof = true;
            avcodec_send_packet(m_->decCtx, nullptr);
            continue;
        }
        if (m_->pkt->stream_index == m_->vIdx) {
            avcodec_send_packet(m_->decCtx, m_->pkt);
        }
        av_packet_unref(m_->pkt);
    }
}

bool VideoReader::seekAndReadFrame(int targetFrame, cv::Mat& outRgba, int& outFrameIndex) {
    if (!isOpen()) return false;
    targetFrame = std::max(0, targetFrame);
    if (m_->frameCount > 0) targetFrame = std::min(targetFrame, m_->frameCount - 1);

    // Fast path: stepping forward slightly without keyframe seek
    if (m_->curFrame >= 0 && targetFrame > m_->curFrame && targetFrame <= m_->curFrame + 10) {
        int gotIdx = m_->curFrame;
        while (gotIdx < targetFrame) {
            if (!readNextFrame(outRgba, gotIdx)) return !outRgba.empty();
        }
        outFrameIndex = gotIdx;
        return true;
    }

    // Keyframe seek backwards to target timestamp
    AVStream* st = m_->fmtCtx->streams[m_->vIdx];
    const double targetSec = static_cast<double>(targetFrame) / std::max(1.0, m_->fps);
    const int64_t basePts = (m_->startPts != AV_NOPTS_VALUE) ? m_->startPts : 0;
    const int64_t seekTs  = basePts + static_cast<int64_t>(std::llround(targetSec / av_q2d(st->time_base)));

    av_seek_frame(m_->fmtCtx, m_->vIdx, seekTs, AVSEEK_FLAG_BACKWARD);
    avcodec_flush_buffers(m_->decCtx);
    m_->eof = false;
    m_->curFrame = -1;

    // Decode forward up to targetFrame (skipping RGBA conversion for intermediate frames!)
    bool gotAny = false;
    while (true) {
        int r = avcodec_receive_frame(m_->decCtx, m_->frm);
        if (r == 0) {
            if (targetFrame == 0 && !m_->hasExactStartPts && m_->frm->best_effort_timestamp != AV_NOPTS_VALUE) {
                m_->startPts = m_->frm->best_effort_timestamp;
                m_->hasExactStartPts = true;
            }
            const int fIdx = (m_->frm->best_effort_timestamp != AV_NOPTS_VALUE)
                ? m_->ptsToFrame(m_->frm->best_effort_timestamp)
                : (m_->curFrame + 1);
            m_->curFrame = fIdx;
            if (fIdx >= targetFrame) {
                outFrameIndex = fIdx;
                gotAny = avFrameToRgba(m_->frm, m_->swFrm, m_->swsCtx,
                                       m_->swsW, m_->swsH, m_->swsFmt, outRgba);
                av_frame_unref(m_->frm);
                return gotAny;
            }
            // Keep last decoded frame in case targetFrame is past actual last frame
            av_frame_unref(m_->frm);
            continue;
        }
        if (r == AVERROR_EOF) {
            m_->eof = true;
            break;
        }
        if (m_->eof) break;

        int pr = av_read_frame(m_->fmtCtx, m_->pkt);
        if (pr < 0) {
            m_->eof = true;
            avcodec_send_packet(m_->decCtx, nullptr);
            continue;
        }
        if (m_->pkt->stream_index == m_->vIdx) {
            avcodec_send_packet(m_->decCtx, m_->pkt);
        }
        av_packet_unref(m_->pkt);
    }

    return gotAny;
}

} // namespace lfstudio
