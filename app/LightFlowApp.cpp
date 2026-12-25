#include "VideoIO.h"

#include "GpuWarperCuda.h"
#include "GpuWarperVulkan.h"

#include "imgui.h"
#include "imgui_impl_opengl3.h"
#include "imgui_impl_sdl2.h"

#define SDL_MAIN_HANDLED
#if __has_include(<SDL2/SDL.h>)
#  include <SDL2/SDL.h>
#else
#  include <SDL.h>
#endif
#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  include <commdlg.h>
#  include <shlobj.h>
#  include <GL/gl.h>
#elif defined(__APPLE__)
#  define GL_SILENCE_DEPRECATION
#  include <OpenGL/gl3.h>
#else
#  include <GL/gl.h>
#endif
#ifndef GL_CLAMP_TO_EDGE
#  define GL_CLAMP_TO_EDGE 0x812F
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace {

// ============================================================================
// Parameters & Per-Clip State (Media Pool Item)
// ============================================================================

struct ClipParams {
    int trackChoice{0};       // 0..7 (default Standard 960)
    int mode{1};              // 0=Perspective, 1=Similarity (default), 2=Translation, 3=Translation+Horizon
    bool cameraLock{false};
    int zoomMode{0};          // 0=AutoFixed, 1=AutoDynamic, 2=Off
    float cropRatio{0.50f};
    float smooth{0.35f};
    float strength{1.00f};
    float splitWipe{1.00f};
    int overlayMode{0};       // 0..4

    // Advanced
    int solver{0};            // 0=CinematicL1, 1=Gaussian, 2=SavitzkyGolay
    int quality{0};           // 0=Lanczos4, 1=Bicubic, 2=Bilinear
    int accelMode{0};         // 0=Auto, 1=CUDA, 2=Vulkan, 3=CPU
    float manualZoomPct{0.0f};
    float rollingShutter{0.0f};
    int edgeFill{0};          // 0=Black, 1=Mirror, 2=Clamp

    lfstab::SolveSettings toSolveSettings(double aspectRatio) const {
        lfstab::SolveSettings s;
        s.mode           = static_cast<lfstab::StabilizeMode>(std::clamp(mode, 0, 3));
        s.solver         = static_cast<lfstab::PathSolverType>(std::clamp(solver, 0, 1));
        s.zoomMode       = static_cast<lfstab::ZoomMode>(std::clamp(zoomMode, 0, 2));
        s.cameraLock     = cameraLock;
        s.smooth         = smooth;
        s.strength       = strength;
        s.croppingRatio  = cropRatio;
        s.manualZoomPct  = manualZoomPct;
        s.rollingShutter = rollingShutter;
        s.aspectRatio    = (aspectRatio > 0.1) ? aspectRatio : (16.0 / 9.0);
        return s;
    }

    lfstab::WarpRenderOptions toWarpOptions(const std::string& hudText) const {
        lfstab::WarpRenderOptions o;
        o.quality     = static_cast<lfstab::ResampleQuality>(std::clamp(quality, 0, 2));
        o.edgeFill    = static_cast<lfstab::EdgeFillMode>(std::clamp(edgeFill, 0, 2));
        o.accelMode   = static_cast<lfstab::AccelMode>(std::clamp(accelMode, 0, 3));
        o.splitWipe   = splitWipe;
        o.overlayMode = static_cast<lfstab::OverlayMode>(std::clamp(overlayMode, 0, 4));
        o.hudText     = hudText;
        return o;
    }
};

struct MotionCurveCache {
    std::vector<float> rawMag;      // Raw cumulative camera motion magnitude
    std::vector<float> smoothMag;   // Stabilized camera motion magnitude
    std::vector<int>   cutFrames;   // Detected scene cut frame indices
    float maxAbsVal{0.01f};
    bool valid{false};
};

struct MediaClip {
    lfstudio::VideoInfo info;
    ClipParams params;

    // Analysis & solved trajectory
    bool hasAnalysis{false};
    lfstab::TrajectoryBlob blob;
    lfstab::SolvedTrajectory solved;
    MotionCurveCache curve;
    double lastAnalysisSec{0.0};
    double lastAnalysisFps{0.0};
    std::string lastDecoder;
    std::string statusLine{"Not analyzed"};

    // Export state
    bool exported{false};
    double lastExportSec{0.0};
    double lastExportFps{0.0};
    std::string lastExportPath;
    std::string lastExportEncoder;

    // OpenGL thumbnail texture for Media Pool
    GLuint thumbTex{0};
    int thumbW{0};
    int thumbH{0};

    void uploadThumbnailIfNeeded() {
        if (thumbTex != 0 || info.thumbnailRgba.empty()) return;
        thumbW = info.thumbnailRgba.cols;
        thumbH = info.thumbnailRgba.rows;
        glGenTextures(1, &thumbTex);
        glBindTexture(GL_TEXTURE_2D, thumbTex);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, thumbW, thumbH, 0,
                     GL_RGBA, GL_UNSIGNED_BYTE, info.thumbnailRgba.data);
        glBindTexture(GL_TEXTURE_2D, 0);
    }

    void destroyTexture() {
        if (thumbTex != 0) {
            glDeleteTextures(1, &thumbTex);
            thumbTex = 0;
        }
    }

    void resolveTrajectory() {
        if (!hasAnalysis || blob.steps.empty()) {
            solved = {};
            curve = {};
            statusLine = "Not analyzed";
            return;
        }
        const double ar = (info.height > 0) ? (static_cast<double>(info.width) / info.height) : blob.aspectRatio;
        solved = lfstab::PathSolver::solve(blob.steps, params.toSolveSettings(ar));
        statusLine = lfstudio::formatStatusLine(solved, blob.trackMode);
        rebuildMotionCurve();
    }

    void rebuildMotionCurve() {
        curve = {};
        if (blob.steps.empty()) return;
        const int n = static_cast<int>(blob.steps.size());
        curve.rawMag.reserve(static_cast<size_t>(n));
        curve.smoothMag.reserve(static_cast<size_t>(n));

        double cumX = 0.0, cumY = 0.0;
        float maxVal = 0.01f;

        for (const auto& kv : blob.steps) {
            const int f = kv.first;
            const auto& st = kv.second;
            if ((st.flags & lfstab::FrameStepMotion::kFlagCut) != 0) {
                cumX = 0.0;
                cumY = 0.0;
                curve.cutFrames.push_back(f);
            } else {
                cumX += st.simDx;
                cumY += st.simDy;
            }

            // Raw camera path displacement (signed primary axis + magnitude blend)
            const float rawV = static_cast<float>(cumX + cumY * 0.7);
            float stabV = rawV;
            auto sit = solved.frames.find(f);
            if (sit != solved.frames.end()) {
                // Correction shifts raw path toward smooth path: smooth = raw + correction_tx/ty
                const cv::Matx33d& invC = sit->second.invCorrNorm;
                const double corrX = invC(0, 2);
                const double corrY = invC(1, 2);
                stabV = static_cast<float>((cumX - corrX) + (cumY - corrY) * 0.7);
            }
            curve.rawMag.push_back(rawV);
            curve.smoothMag.push_back(stabV);
            maxVal = std::max(maxVal, std::max(std::abs(rawV), std::abs(stabV)));
        }
        curve.maxAbsVal = maxVal;
        curve.valid = (curve.rawMag.size() >= 2);
    }
};

// ============================================================================
// Native Cross-Platform File / Folder Dialogs (Windows, macOS, Linux)
// ============================================================================

#if !defined(_WIN32)
std::string runShellCapture(const std::string& cmd) {
    std::string out;
    FILE* pipe = popen(cmd.c_str(), "r");
    if (!pipe) return out;
    char buf[4096];
    while (fgets(buf, sizeof(buf), pipe) != nullptr) {
        out += buf;
    }
    pclose(pipe);
    return out;
}

bool commandExists(const char* name) {
    std::string cmd = std::string("command -v ") + name + " >/dev/null 2>&1";
    return (std::system(cmd.c_str()) == 0);
}
#endif

std::vector<std::string> openVideoFilesDialog() {
    std::vector<std::string> files;
#if defined(_WIN32)
    std::vector<char> buf(65536, '\0');
    OPENFILENAMEA ofn{};
    ofn.lStructSize = sizeof(ofn);
    ofn.lpstrFilter = "Video Files (*.mp4;*.mov;*.mkv;*.avi;*.mxf;*.webm;*.m4v;*.mts;*.ts)\0*.mp4;*.mov;*.mkv;*.avi;*.mxf;*.webm;*.m4v;*.mts;*.ts\0All Files (*.*)\0*.*\0";
    ofn.lpstrFile   = buf.data();
    ofn.nMaxFile    = static_cast<DWORD>(buf.size());
    ofn.lpstrTitle  = "Add Video Clips to LightFlow Stabilizer";
    ofn.Flags       = OFN_EXPLORER | OFN_ALLOWMULTISELECT | OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
    if (GetOpenFileNameA(&ofn)) {
        const char* p = buf.data();
        std::string first = p;
        p += first.size() + 1;
        if (*p == '\0') {
            if (fs::exists(first)) files.push_back(first);
        } else {
            fs::path dir(first);
            while (*p != '\0') {
                std::string name = p;
                p += name.size() + 1;
                fs::path full = dir / name;
                if (fs::exists(full)) files.push_back(full.string());
            }
        }
    }
#elif defined(__APPLE__)
    std::string raw = runShellCapture(
        "osascript -e 'set theFiles to choose file with prompt \"Add Video Clips to LightFlow Stabilizer\" "
        "of type {\"public.movie\"} with multiple selections allowed' "
        "-e 'set out to \"\"' "
        "-e 'repeat with f in theFiles' "
        "-e 'set out to out & POSIX path of f & linefeed' "
        "-e 'end repeat' -e 'return out' 2>/dev/null");
    std::istringstream iss(raw);
    std::string line;
    while (std::getline(iss, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (!line.empty() && fs::exists(line)) files.push_back(line);
    }
#else
    std::string raw;
    if (commandExists("kdialog")) {
        raw = runShellCapture(
            "kdialog --title 'Add Video Clips to LightFlow Stabilizer' "
            "--multiple --separate-output --getopenfilename \"$HOME/Videos\" "
            "'Video Files (*.mp4 *.mov *.mkv *.avi *.mxf *.webm *.m4v *.mts *.ts)|All Files (*)' 2>/dev/null");
    } else if (commandExists("zenity")) {
        raw = runShellCapture(
            "zenity --file-selection --multiple --separator='\\n' "
            "--title='Add Video Clips to LightFlow Stabilizer' "
            "--file-filter='Video files | *.mp4 *.mov *.mkv *.avi *.mxf *.webm *.m4v *.mts *.ts' "
            "--file-filter='All files | *' 2>/dev/null");
    }
    std::istringstream iss(raw);
    std::string line;
    while (std::getline(iss, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (!line.empty() && fs::exists(line)) {
            files.push_back(line);
        }
    }
#endif
    return files;
}

std::string chooseFolderDialog(const std::string& startDir) {
#if defined(_WIN32)
    BROWSEINFOA bi{};
    bi.lpszTitle = "Choose Export Folder";
    bi.ulFlags   = BIF_RETURNONLYFSDIRS | BIF_NEWDIALOGSTYLE;
    LPITEMIDLIST pidl = SHBrowseForFolderA(&bi);
    if (!pidl) return {};
    char pathBuf[MAX_PATH] = {};
    std::string out;
    if (SHGetPathFromIDListA(pidl, pathBuf)) {
        out = pathBuf;
    }
    CoTaskMemFree(pidl);
    return out;
#elif defined(__APPLE__)
    std::string raw = runShellCapture(
        "osascript -e 'POSIX path of (choose folder with prompt \"Choose Export Folder\")' 2>/dev/null");
    while (!raw.empty() && (raw.back() == '\r' || raw.back() == '\n')) raw.pop_back();
    return raw;
#else
    std::string dir = startDir.empty() ? std::string(getenv("HOME") ? getenv("HOME") : ".") : startDir;
    std::string raw;
    if (commandExists("kdialog")) {
        raw = runShellCapture("kdialog --title 'Choose Export Folder' --getexistingdirectory '" + dir + "' 2>/dev/null");
    } else if (commandExists("zenity")) {
        raw = runShellCapture("zenity --file-selection --directory --title='Choose Export Folder' --filename='" + dir + "/' 2>/dev/null");
    }
    while (!raw.empty() && (raw.back() == '\r' || raw.back() == '\n')) raw.pop_back();
    return raw;
#endif
}

std::string buildOutputFilePath(const std::string& inputPath,
                                const std::string& outputDir,
                                lfstudio::ExportCodec codec) {
    fs::path inP(inputPath);
    fs::path outFolder = outputDir.empty() ? inP.parent_path() : fs::path(outputDir);
    std::string ext = (codec == lfstudio::ExportCodec::ProRes422HQ || codec == lfstudio::ExportCodec::DNxHR_HQ)
        ? ".mov" : ".mp4";
    std::string stem = inP.stem().string() + "_stabilized";
    fs::path candidate = outFolder / (stem + ext);
    int idx = 2;
    while (fs::exists(candidate) && idx < 999) {
        candidate = outFolder / (stem + "_" + std::to_string(idx++) + ext);
    }
    return candidate.string();
}

std::string formatTimecode(int frame, double fps) {
    if (fps <= 0.1) fps = 25.0;
    const int iFps = std::max(1, static_cast<int>(std::llround(fps)));
    const int ff = frame % iFps;
    const int totalSec = frame / iFps;
    const int ss = totalSec % 60;
    const int mm = (totalSec / 60) % 60;
    const int hh = totalSec / 3600;
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%02d:%02d:%02d:%02d", hh, mm, ss, ff);
    return buf;
}

// ============================================================================
// Crisp HiDPI Font & Sleek Lightworks-Inspired Studio Theme
// ============================================================================

std::string findSystemFontPath() {
    const char* candidates[] = {
#if defined(_WIN32)
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibri.ttf"
#elif defined(__APPLE__)
        "/System/Library/Fonts/SFNS.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc"
#else
        "/usr/share/fonts/truetype/roboto/unhinted/RobotoTTF/Roboto-Regular.ttf",
        "/usr/share/fonts/truetype/roboto/hinted/Roboto-Regular.ttf",
        "/usr/share/fonts/truetype/roboto/unhinted/RobotoTTF/Roboto-Medium.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/TTF/Roboto-Regular.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf"
#endif
    };
    for (const char* p : candidates) {
        if (fs::exists(p)) return p;
    }
    return {};
}

void applyStudioTheme(float uiScale) {
    ImGuiStyle& style = ImGui::GetStyle();
    style = ImGuiStyle(); // reset before scaling
    ImGui::StyleColorsDark(&style);

    style.WindowRounding    = 0.0f;
    style.ChildRounding     = 6.0f;
    style.FrameRounding     = 5.0f;
    style.PopupRounding     = 6.0f;
    style.ScrollbarRounding = 6.0f;
    style.GrabRounding      = 5.0f;
    style.TabRounding       = 5.0f;
    style.WindowBorderSize  = 1.0f;
    style.ChildBorderSize   = 1.0f;
    style.FrameBorderSize   = 0.0f;
    style.WindowPadding     = ImVec2(10.0f, 10.0f);
    style.FramePadding      = ImVec2(8.0f, 5.0f);
    style.ItemSpacing       = ImVec2(8.0f, 6.0f);
    style.ItemInnerSpacing  = ImVec2(6.0f, 4.0f);
    style.ScrollbarSize     = 11.0f;
    style.GrabMinSize       = 10.0f;

    ImVec4* c = style.Colors;
    c[ImGuiCol_Text]                 = ImVec4(0.92f, 0.93f, 0.96f, 1.00f);
    c[ImGuiCol_TextDisabled]         = ImVec4(0.50f, 0.54f, 0.60f, 1.00f);
    c[ImGuiCol_WindowBg]             = ImVec4(0.065f, 0.073f, 0.090f, 1.00f);
    c[ImGuiCol_ChildBg]              = ImVec4(0.092f, 0.104f, 0.128f, 1.00f);
    c[ImGuiCol_PopupBg]              = ImVec4(0.105f, 0.118f, 0.145f, 0.98f);
    c[ImGuiCol_Border]               = ImVec4(0.18f, 0.21f, 0.26f, 0.85f);
    c[ImGuiCol_FrameBg]              = ImVec4(0.135f, 0.152f, 0.188f, 1.00f);
    c[ImGuiCol_FrameBgHovered]       = ImVec4(0.185f, 0.208f, 0.255f, 1.00f);
    c[ImGuiCol_FrameBgActive]        = ImVec4(0.220f, 0.250f, 0.310f, 1.00f);
    c[ImGuiCol_TitleBg]              = ImVec4(0.06f, 0.07f, 0.09f, 1.00f);
    c[ImGuiCol_TitleBgActive]        = ImVec4(0.09f, 0.10f, 0.13f, 1.00f);
    c[ImGuiCol_MenuBarBg]            = ImVec4(0.08f, 0.09f, 0.11f, 1.00f);
    c[ImGuiCol_ScrollbarBg]          = ImVec4(0.07f, 0.08f, 0.10f, 0.80f);
    c[ImGuiCol_ScrollbarGrab]        = ImVec4(0.24f, 0.27f, 0.33f, 1.00f);
    c[ImGuiCol_ScrollbarGrabHovered] = ImVec4(0.32f, 0.36f, 0.44f, 1.00f);
    c[ImGuiCol_ScrollbarGrabActive]  = ImVec4(0.84f, 0.24f, 0.26f, 1.00f);
    c[ImGuiCol_CheckMark]            = ImVec4(0.92f, 0.29f, 0.31f, 1.00f);
    c[ImGuiCol_SliderGrab]           = ImVec4(0.85f, 0.25f, 0.27f, 1.00f);
    c[ImGuiCol_SliderGrabActive]     = ImVec4(0.96f, 0.34f, 0.36f, 1.00f);
    c[ImGuiCol_Button]               = ImVec4(0.165f, 0.188f, 0.235f, 1.00f);
    c[ImGuiCol_ButtonHovered]        = ImVec4(0.225f, 0.255f, 0.315f, 1.00f);
    c[ImGuiCol_ButtonActive]         = ImVec4(0.275f, 0.310f, 0.380f, 1.00f);
    c[ImGuiCol_Header]               = ImVec4(0.16f, 0.185f, 0.235f, 1.00f);
    c[ImGuiCol_HeaderHovered]        = ImVec4(0.22f, 0.25f, 0.315f, 1.00f);
    c[ImGuiCol_HeaderActive]         = ImVec4(0.82f, 0.24f, 0.26f, 0.85f);
    c[ImGuiCol_Separator]            = ImVec4(0.19f, 0.22f, 0.28f, 0.90f);
    c[ImGuiCol_PlotLines]            = ImVec4(0.26f, 0.82f, 0.65f, 1.00f);
    c[ImGuiCol_PlotLinesHovered]     = ImVec4(0.95f, 0.38f, 0.32f, 1.00f);

    style.ScaleAllSizes(uiScale);
}

void rebuildFonts(float uiScale, float fbScale, const std::string& fontPath) {
    ImGuiIO& io = ImGui::GetIO();
    io.Fonts->Clear();
    const float pixelSize = std::round(15.5f * uiScale * fbScale);
    if (!fontPath.empty()) {
        ImFontConfig cfg;
        cfg.OversampleH = 2;
        cfg.OversampleV = 2;
        cfg.PixelSnapH  = true;
        io.Fonts->AddFontFromFileTTF(fontPath.c_str(), pixelSize, &cfg);
    } else {
        ImFontConfig cfg;
        cfg.SizePixels = pixelSize;
        io.Fonts->AddFontDefault(&cfg);
    }
    io.FontGlobalScale = 1.0f / std::max(1.0f, fbScale);
    ImGui_ImplOpenGL3_DestroyFontsTexture();
    ImGui_ImplOpenGL3_CreateFontsTexture();
}

float detectAutoUiScale(SDL_Window* win) {
    int winW = 0, winH = 0, drawW = 0, drawH = 0;
    SDL_GetWindowSize(win, &winW, &winH);
    SDL_GL_GetDrawableSize(win, &drawW, &drawH);
    const float fbScale = (winW > 0) ? (static_cast<float>(drawW) / static_cast<float>(winW)) : 1.0f;

    // When the OS compositor already applies HiDPI scaling (Wayland / KDE / macOS),
    // target the crisp 115% studio proportion directly without double-scaling via physical DPI.
    if (fbScale > 1.20f) {
        return 1.15f;
    }

    int dispIdx = SDL_GetWindowDisplayIndex(win);
    SDL_DisplayMode dm{};
    if (dispIdx >= 0 && SDL_GetCurrentDisplayMode(dispIdx, &dm) == 0 && dm.h > 0) {
        if (dm.h >= 2500) return 1.60f; // 5K / 6K unscaled
        if (dm.h >= 1900) return 1.35f; // 4K (2160p) unscaled — balanced studio proportions
        if (dm.h >= 1250) return 1.15f; // 1440p / 1600p — exact 115% sweet spot
        return 1.05f;                   // 1080p / 1200p — compact & crisp
    }
    return 1.15f;
}

// ============================================================================
// Headless CLI Benchmark Mode (--bench <video> [trackChoice|all])
// ============================================================================

int runHeadlessBench(const std::string& path, const std::string& modeArg, bool preferHwDecode) {
    auto info = lfstudio::probeVideoFile(path);
    if (!info.valid) {
        std::cerr << "Error: Cannot open video '" << path << "'\n";
        return 1;
    }
    std::cout << "=== LightFlow Stabilizer App — Standalone Benchmark ===\n"
              << "Clip:   " << info.filename << " (" << info.width << "x" << info.height
              << " @ " << std::fixed << std::setprecision(2) << info.fps << " fps, ~"
              << info.frameCount << " frames, codec=" << info.codecName
              << ", pix_fmt=" << info.pixFmtName << ")\n\n";

    std::vector<int> choices;
    if (modeArg == "all") {
        choices = {4, 5, 6, 7, 1, 0, 2, 3}; // Same order as Hugly's table!
    } else {
        choices.push_back(std::clamp(std::atoi(modeArg.c_str()), 0, 7));
    }

    std::cout << std::left << std::setw(24) << "Tracking Mode"
              << std::right << std::setw(8) << "Frames"
              << std::setw(10) << "Time (s)"
              << std::setw(10) << "Speed"
              << "   " << std::left << std::setw(24) << "Decoder"
              << "Status\n"
              << std::string(105, '-') << "\n";

    for (int ch : choices) {
        std::atomic<bool> cancel{false};
        auto cfg = lfstudio::makeAnalysisConfig(ch);
        auto out = lfstudio::analyzeVideoClip(path, cfg, preferHwDecode, cancel);
        if (!out.ok) {
            std::cout << std::left << std::setw(24) << lfstudio::trackChoiceLabel(ch)
                      << " FAILED: " << out.error << "\n";
            continue;
        }
        lfstab::SolveSettings ss;
        ss.mode = lfstab::StabilizeMode::Similarity;
        ss.aspectRatio = out.blob.aspectRatio;
        auto solved = lfstab::PathSolver::solve(out.blob.steps, ss);
        std::string status = lfstudio::formatStatusLine(solved, ch);

        std::cout << std::left << std::setw(24) << lfstudio::trackChoiceLabel(ch)
                  << std::right << std::setw(8) << out.analyzedFrames
                  << std::setw(10) << std::fixed << std::setprecision(2) << out.elapsedSec
                  << std::setw(8) << std::fixed << std::setprecision(1) << out.avgFps << " f/s"
                  << "   " << std::left << std::setw(24) << out.decoderName
                  << status << "\n";
    }
    return 0;
}

// ============================================================================
// Built-In 8-Mode Benchmark Suite (Hugly Order + Auto .txt Report)
// ============================================================================

struct BenchRow {
    std::string clipFilename;
    int clipW{0};
    int clipH{0};
    double clipFps{0.0};
    std::string clipCodec;
    int trackChoice{0};
    std::string modeLabel;
    int frames{0};
    double elapsedSec{0.0};
    double avgFps{0.0};
    double zoomPct{0.0};
    int trackPct{0};
    int shots{1};
    std::string decoderName;
    bool ok{false};
};

std::string currentTimestampCompact() {
    std::time_t t = std::time(nullptr);
    std::tm tmBuf{};
#if defined(_WIN32)
    localtime_s(&tmBuf, &t);
#else
    localtime_r(&t, &tmBuf);
#endif
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%d_%H-%M-%S", &tmBuf);
    return buf;
}

std::string osPlatformLabel() {
#if defined(_WIN32)
    return "Windows (x64)";
#elif defined(__APPLE__)
    return "macOS (Apple Silicon / Intel)";
#else
    return "Linux (x86_64)";
#endif
}

std::string formatBenchmarkReportText(const std::vector<BenchRow>& rows,
                                      const std::string& engineBadge,
                                      bool hwDecode) {
    std::ostringstream oss;
    oss << "=================================================================================================\n";
    oss << "LightFlow Stabilizer App v1.0.0 — Automated 8-Mode Performance Benchmark\n";
    oss << "=================================================================================================\n";
    oss << "Platform:        " << osPlatformLabel() << "\n";
    oss << "CPU Threads:     " << std::max(1u, std::thread::hardware_concurrency()) << "\n";
    oss << "Warp Engine:     " << engineBadge << "\n";
    oss << "HW Video Decode: " << (hwDecode ? "Enabled (NVDEC / D3D11VA / VAAPI / VideoToolbox)" : "Disabled (CPU Multi-Thread)") << "\n";
    oss << "Timestamp:       " << currentTimestampCompact() << "\n\n";

    // Group rows by clip filename in encounter order
    std::vector<std::string> clipOrder;
    for (const auto& r : rows) {
        if (std::find(clipOrder.begin(), clipOrder.end(), r.clipFilename) == clipOrder.end()) {
            clipOrder.push_back(r.clipFilename);
        }
    }

    for (const auto& clipName : clipOrder) {
        std::vector<const BenchRow*> cr;
        for (const auto& r : rows) {
            if (r.clipFilename == clipName) cr.push_back(&r);
        }
        if (cr.empty()) continue;

        double sumFps = 0.0;
        int okCnt = 0;
        for (const auto* r : cr) {
            if (r->ok) { sumFps += r->avgFps; ++okCnt; }
        }
        const double meanFps = (okCnt > 0) ? (sumFps / static_cast<double>(okCnt)) : 0.0;

        const BenchRow* first = cr[0];
        oss << "Clip: " << first->clipFilename
            << " (" << first->clipW << "x" << first->clipH
            << " @ " << std::fixed << std::setprecision(2) << first->clipFps << " fps"
            << ", codec=" << first->clipCodec
            << ", decoder=" << first->decoderName << ")\n";
        oss << "-------------------------------------------------------------------------------------------------\n";
        oss << std::left  << std::setw(24) << "Tracking Mode"
            << std::right << std::setw(8)  << "Frames"
            << std::setw(10) << "Time (s)"
            << std::setw(12) << "Speed (fps)"
            << std::setw(10) << "% of Avg"
            << std::setw(10) << "Zoom"
            << std::setw(9)  << "Track"
            << std::setw(7)  << "Shots" << "\n";
        oss << "-------------------------------------------------------------------------------------------------\n";

        for (const auto* r : cr) {
            if (!r->ok) {
                oss << std::left << std::setw(24) << r->modeLabel << "  FAILED\n";
                continue;
            }
            const double pctAvg = (meanFps > 0.01) ? (100.0 * r->avgFps / meanFps) : 100.0;
            oss << std::left  << std::setw(24) << r->modeLabel
                << std::right << std::setw(8)  << r->frames
                << std::setw(10) << std::fixed << std::setprecision(2) << r->elapsedSec
                << std::setw(12) << std::fixed << std::setprecision(1) << r->avgFps
                << std::setw(9)  << std::fixed << std::setprecision(0) << pctAvg << "%"
                << std::setw(8)  << std::fixed << std::setprecision(1) << ("+" + ([&]{ std::ostringstream z; z << std::fixed << std::setprecision(1) << r->zoomPct; return z.str(); })()) << "%"
                << std::setw(8)  << r->trackPct << "%"
                << std::setw(7)  << r->shots << "\n";
        }
        oss << "-------------------------------------------------------------------------------------------------\n";
        oss << std::left << std::setw(42) << "AVERAGE (8 Modes)"
            << std::right << std::setw(12) << std::fixed << std::setprecision(1) << meanFps << " fps\n\n";

        // Compact Hugly-style horizontal summary (easy copy-paste into spreadsheets / forums)
        oss << "Compact Summary (fps):  | 1/1 | 1/2 | 1/4 | 1/8 | High | Std | Fast | Faster | Avg |\n";
        oss << "                        |";
        const int huglyOrder[8] = {4, 5, 6, 7, 1, 0, 2, 3};
        for (int ch : huglyOrder) {
            const BenchRow* found = nullptr;
            for (const auto* r : cr) {
                if (r->trackChoice == ch && r->ok) { found = r; break; }
            }
            if (found) {
                oss << " " << std::fixed << std::setprecision(0) << found->avgFps << " |";
            } else {
                oss << " - |";
            }
        }
        oss << " " << std::fixed << std::setprecision(1) << meanFps << " |\n\n";
    }
    return oss.str();
}

// ============================================================================
// Background Job Coordinator (Analyze Single / Batch, Export Single / Batch, Benchmark)
// ============================================================================

enum class JobKind { None, AnalyzeSingle, AnalyzeAll, ExportSingle, ExportAll, Benchmark };

struct WorkerState {
    std::mutex mtx;
    std::atomic<bool> running{false};
    std::atomic<bool> cancel{false};
    JobKind kind{JobKind::None};
    int currentClipIndex{-1};
    int batchDone{0};
    int batchTotal{0};
    float progressFrac{0.0f};
    std::string headline;
    std::string detail;
    std::thread workerThread;

    // Completed results handed safely back to the UI thread
    struct FinishedAnalysis {
        int clipIdx{-1};
        lfstudio::AnalysisOutput out;
    };
    struct FinishedExport {
        int clipIdx{-1};
        lfstudio::ExportResult res;
    };
    std::vector<FinishedAnalysis> doneAnalyses;
    std::vector<FinishedExport> doneExports;

    // Live benchmark results (protected by mtx)
    std::vector<BenchRow> benchRows;
    std::string benchSavedPath;
    std::string benchReportText;
    bool benchFinished{false};

    void joinIfFinished() {
        if (!running.load() && workerThread.joinable()) {
            workerThread.join();
        }
    }
    void stopAndJoin() {
        cancel.store(true);
        if (workerThread.joinable()) workerThread.join();
        running.store(false);
    }
};

} // namespace

// ============================================================================
// Main Application
// ============================================================================

int main(int argc, char** argv) {
    // Headless benchmark CLI mode: LightFlowStudio --bench <file> [0..7|all] [--cpu-decode]
    if (argc >= 3 && std::string(argv[1]) == "--bench") {
        std::string modeArg = (argc >= 4 && argv[3][0] != '-') ? argv[3] : "all";
        bool hwDec = true;
        for (int i = 3; i < argc; ++i) {
            if (std::string(argv[i]) == "--cpu-decode") hwDec = false;
        }
        return runHeadlessBench(argv[2], modeArg, hwDec);
    }

    if (SDL_Init(SDL_INIT_VIDEO | SDL_INIT_TIMER) != 0) {
        std::cerr << "SDL_Init failed: " << SDL_GetError() << "\n";
        return 1;
    }

#if defined(__APPLE__)
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_FLAGS, SDL_GL_CONTEXT_FORWARD_COMPATIBLE_FLAG);
#else
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_FLAGS, 0);
#endif
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 3);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 3);
    SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);
    SDL_GL_SetAttribute(SDL_GL_DEPTH_SIZE, 24);
    SDL_GL_SetAttribute(SDL_GL_STENCIL_SIZE, 8);

    SDL_Window* window = SDL_CreateWindow(
        "LightFlow Stabilizer  |  Standalone Optical-Flow Video Stabilizer",
        SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
        1560, 920,
        SDL_WINDOW_OPENGL | SDL_WINDOW_RESIZABLE | SDL_WINDOW_ALLOW_HIGHDPI
    );
    if (!window) {
        std::cerr << "SDL_CreateWindow failed: " << SDL_GetError() << "\n";
        SDL_Quit();
        return 1;
    }

    SDL_GLContext glCtx = SDL_GL_CreateContext(window);
    SDL_GL_MakeCurrent(window, glCtx);
    SDL_GL_SetSwapInterval(1); // VSync
    SDL_EventState(SDL_DROPFILE, SDL_ENABLE);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    io.IniFilename = nullptr; // Clean predictable layout every launch

    ImGui_ImplSDL2_InitForOpenGL(window, glCtx);
    ImGui_ImplOpenGL3_Init("#version 330 core");

    const std::string fontPath = findSystemFontPath();
    int uiScalePreset = 0; // 0=Auto, 1=100%, 2=115%, 3=120%, 4=125%, 5=150%, 6=175%, 7=200%
    const float kScalePresets[] = { 0.0f, 1.0f, 1.15f, 1.20f, 1.25f, 1.50f, 1.75f, 2.00f };
    float currentUiScale = detectAutoUiScale(window);
    int winW = 1, winH = 1, drawW = 1, drawH = 1;
    SDL_GetWindowSize(window, &winW, &winH);
    SDL_GL_GetDrawableSize(window, &drawW, &drawH);
    float currentFbScale = (winW > 0) ? (static_cast<float>(drawW) / static_cast<float>(winW)) : 1.0f;

    applyStudioTheme(currentUiScale);
    rebuildFonts(currentUiScale, currentFbScale, fontPath);
    bool pendingFontRebuild = false;

    // Probe active GPU warp engine once for header badge
    std::string engineBadge = "CPU (AVX2)";
    if (lfstab::sharedCudaWarper().initStandalone()) {
        engineBadge = "GPU (CUDA)";
    } else if (lfstab::sharedVulkanWarper().init()) {
        engineBadge = "GPU (Vulkan)";
    }

    // Studio state
    std::vector<std::unique_ptr<MediaClip>> mediaPool;
    int selectedClip = -1;
    bool showMediaPool = true;
    bool preferHwDecode = true;

    // Export settings (shared across single & batch export)
    int exportCodecIdx = 0; // 0=H.264, 1=H.265, 2=ProRes 422 HQ, 3=DNxHR HQ
    int exportCrf = 18;
    bool exportCopyAudio = true;
    std::string exportOutputDir;

    // Preview & playback state
    lfstudio::VideoReader reader;
    int readerClipIdx = -1;
    cv::Mat currentRawRgba;
    cv::Mat currentDisplayRgba;
    int currentFrameIdx = 0;
    bool previewDirty = false;
    bool isPlaying = false;
    bool loopPlayback = true;
    bool bypassStab = false;
    std::string lastWarpBackend;
    double lastRenderMs = 0.0;
    auto lastPlaybackTick = std::chrono::steady_clock::now();

    GLuint previewTex = 0;
    int previewTexW = 0;
    int previewTexH = 0;

    WorkerState worker;
    bool showBenchModal = false;
    bool openBenchModalNext = false;
    int benchScope = 0; // 0 = Active Clip, 1 = All Clips in Media Pool
    std::string toastMessage;
    auto toastUntil = std::chrono::steady_clock::now();

    auto setToast = [&](const std::string& msg) {
        toastMessage = msg;
        toastUntil = std::chrono::steady_clock::now() + std::chrono::seconds(4);
    };

    auto uploadPreviewTexture = [&](const cv::Mat& rgba) {
        if (rgba.empty() || rgba.type() != CV_8UC4) return;
        if (previewTex == 0) {
            glGenTextures(1, &previewTex);
            glBindTexture(GL_TEXTURE_2D, previewTex);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        } else {
            glBindTexture(GL_TEXTURE_2D, previewTex);
        }
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
        if (rgba.cols != previewTexW || rgba.rows != previewTexH) {
            previewTexW = rgba.cols;
            previewTexH = rgba.rows;
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, previewTexW, previewTexH, 0,
                         GL_RGBA, GL_UNSIGNED_BYTE, rgba.data);
        } else {
            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, previewTexW, previewTexH,
                            GL_RGBA, GL_UNSIGNED_BYTE, rgba.data);
        }
        glBindTexture(GL_TEXTURE_2D, 0);
    };

    auto renderPreviewFrame = [&]() {
        if (selectedClip < 0 || selectedClip >= static_cast<int>(mediaPool.size())) return;
        if (currentRawRgba.empty()) return;
        MediaClip& clip = *mediaPool[static_cast<size_t>(selectedClip)];

        const auto t0 = std::chrono::steady_clock::now();
        if (!clip.hasAnalysis || bypassStab || clip.solved.frames.empty()) {
            uploadPreviewTexture(currentRawRgba);
            lastWarpBackend = bypassStab ? "Original (Bypass)" : "Original";
            lastRenderMs = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            previewDirty = false;
            return;
        }

        if (currentDisplayRgba.cols != currentRawRgba.cols ||
            currentDisplayRgba.rows != currentRawRgba.rows ||
            currentDisplayRgba.type() != CV_8UC4) {
            currentDisplayRgba.create(currentRawRgba.rows, currentRawRgba.cols, CV_8UC4);
        }

        // FrameWarper uses OpenFX's row-order convention where `bottomUp == true`
        // means row 0 is at the TOP of the image (matching FFmpeg & OpenGL top-down RGBA).
        lfstab::ImageView srcV{currentRawRgba, currentRawRgba.cols, currentRawRgba.rows, 8, true, true};
        lfstab::ImageView dstV{currentDisplayRgba, currentDisplayRgba.cols, currentDisplayRgba.rows, 8, true, true};

        lfstab::SolvedFrame sf;
        sf.frame = currentFrameIdx;
        auto it = clip.solved.frames.lower_bound(currentFrameIdx);
        if (it == clip.solved.frames.end()) {
            sf = clip.solved.frames.rbegin()->second;
        } else if (it->first == currentFrameIdx || it == clip.solved.frames.begin()) {
            sf = it->second;
        } else {
            auto prevIt = std::prev(it);
            sf = (currentFrameIdx - prevIt->first <= it->first - currentFrameIdx) ? prevIt->second : it->second;
        }

        auto warpOpts = clip.params.toWarpOptions(clip.statusLine);
        lfstab::FrameWarper::renderFrame(srcV, dstV, sf, warpOpts, &lastWarpBackend);
        uploadPreviewTexture(currentDisplayRgba);

        lastRenderMs = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        previewDirty = false;
    };

    auto selectClipIndex = [&](int idx) {
        if (idx < 0 || idx >= static_cast<int>(mediaPool.size())) {
            selectedClip = -1;
            reader.close();
            readerClipIdx = -1;
            currentRawRgba.release();
            isPlaying = false;
            return;
        }
        selectedClip = idx;
        isPlaying = false;
        if (readerClipIdx != idx) {
            readerClipIdx = idx;
            if (reader.open(mediaPool[static_cast<size_t>(idx)]->info.path)) {
                int gotF = 0;
                if (reader.seekAndReadFrame(0, currentRawRgba, gotF)) {
                    currentFrameIdx = gotF;
                    previewDirty = true;
                }
            }
        }
    };

    auto addClipPath = [&](const std::string& path) {
        if (!fs::exists(path) || fs::is_directory(path)) return;
        // Avoid duplicates
        for (size_t i = 0; i < mediaPool.size(); ++i) {
            if (mediaPool[i]->info.path == path) {
                selectClipIndex(static_cast<int>(i));
                return;
            }
        }
        auto info = lfstudio::probeVideoFile(path);
        if (!info.valid) {
            setToast("Could not open video: " + fs::path(path).filename().string());
            return;
        }
        auto clip = std::make_unique<MediaClip>();
        clip->info = std::move(info);
        clip->uploadThumbnailIfNeeded();
        mediaPool.push_back(std::move(clip));
        if (selectedClip < 0) {
            selectClipIndex(static_cast<int>(mediaPool.size()) - 1);
        }
    };

    // Start background analysis for a list of clip indices
    auto launchAnalyzeJobs = [&](std::vector<int> clipIndices, JobKind kind) {
        if (worker.running.load() || clipIndices.empty()) return;
        worker.joinIfFinished();

        struct JobItem {
            int idx;
            std::string path;
            std::string filename;
            lfstab::AnalysisConfig cfg;
        };
        std::vector<JobItem> items;
        for (int idx : clipIndices) {
            if (idx < 0 || idx >= static_cast<int>(mediaPool.size())) continue;
            items.push_back({
                idx,
                mediaPool[static_cast<size_t>(idx)]->info.path,
                mediaPool[static_cast<size_t>(idx)]->info.filename,
                lfstudio::makeAnalysisConfig(mediaPool[static_cast<size_t>(idx)]->params.trackChoice)
            });
        }
        if (items.empty()) return;

        worker.cancel.store(false);
        worker.running.store(true);
        {
            std::lock_guard<std::mutex> lk(worker.mtx);
            worker.kind = kind;
            worker.batchDone = 0;
            worker.batchTotal = static_cast<int>(items.size());
            worker.progressFrac = 0.0f;
            worker.headline = "Analyzing...";
            worker.detail = "";
        }

        const bool hwDec = preferHwDecode;
        worker.workerThread = std::thread([&, items = std::move(items), hwDec]() {
            for (size_t i = 0; i < items.size(); ++i) {
                if (worker.cancel.load()) break;
                const auto& it = items[i];
                {
                    std::lock_guard<std::mutex> lk(worker.mtx);
                    worker.currentClipIndex = it.idx;
                    worker.batchDone = static_cast<int>(i);
                    worker.headline = "Analyzing " + it.filename;
                    worker.progressFrac = 0.0f;
                }
                auto out = lfstudio::analyzeVideoClip(
                    it.path, it.cfg, hwDec, worker.cancel,
                    [&](const lfstudio::AnalysisProgress& p) {
                        std::lock_guard<std::mutex> lk(worker.mtx);
                        worker.progressFrac = (p.totalFrames > 0)
                            ? std::clamp(static_cast<float>(p.currentFrame) / static_cast<float>(p.totalFrames), 0.0f, 1.0f)
                            : 0.0f;
                        std::ostringstream oss;
                        oss << "Frame " << p.currentFrame << " / " << p.totalFrames
                            << "  |  " << std::fixed << std::setprecision(0) << p.fps << " fps"
                            << "  |  " << p.decoderName;
                        worker.detail = oss.str();
                    });
                {
                    std::lock_guard<std::mutex> lk(worker.mtx);
                    worker.doneAnalyses.push_back({it.idx, std::move(out)});
                    worker.batchDone = static_cast<int>(i + 1);
                }
            }
            worker.running.store(false);
        });
    };

    // Start background export for a list of clip indices
    auto launchExportJobs = [&](std::vector<int> clipIndices, JobKind kind) {
        if (worker.running.load() || clipIndices.empty()) return;
        worker.joinIfFinished();

        struct ExportItem {
            int idx;
            std::string inputPath;
            std::string filename;
            lfstab::SolvedTrajectory solved;
            lfstab::WarpRenderOptions warpOpts;
            lfstudio::ExportConfig expCfg;
        };
        std::vector<ExportItem> items;
        for (int idx : clipIndices) {
            if (idx < 0 || idx >= static_cast<int>(mediaPool.size())) continue;
            MediaClip& c = *mediaPool[static_cast<size_t>(idx)];
            if (!c.hasAnalysis || c.solved.frames.empty()) continue;

            lfstudio::ExportConfig ec;
            ec.codec      = static_cast<lfstudio::ExportCodec>(std::clamp(exportCodecIdx, 0, 3));
            ec.qualityCrf = exportCrf;
            ec.copyAudio  = exportCopyAudio;
            ec.outputPath = buildOutputFilePath(c.info.path, exportOutputDir, ec.codec);

            items.push_back({
                idx,
                c.info.path,
                c.info.filename,
                c.solved,
                c.params.toWarpOptions(c.statusLine),
                ec
            });
        }
        if (items.empty()) {
            setToast("Analyze at least one clip before exporting.");
            return;
        }

        worker.cancel.store(false);
        worker.running.store(true);
        {
            std::lock_guard<std::mutex> lk(worker.mtx);
            worker.kind = kind;
            worker.batchDone = 0;
            worker.batchTotal = static_cast<int>(items.size());
            worker.progressFrac = 0.0f;
            worker.headline = "Exporting...";
            worker.detail = "";
        }

        const bool hwDec = preferHwDecode;
        worker.workerThread = std::thread([&, items = std::move(items), hwDec]() {
            for (size_t i = 0; i < items.size(); ++i) {
                if (worker.cancel.load()) break;
                const auto& it = items[i];
                {
                    std::lock_guard<std::mutex> lk(worker.mtx);
                    worker.currentClipIndex = it.idx;
                    worker.batchDone = static_cast<int>(i);
                    worker.headline = "Exporting " + it.filename;
                    worker.progressFrac = 0.0f;
                }
                auto res = lfstudio::exportStabilizedClip(
                    it.inputPath, it.solved, it.warpOpts, it.expCfg, hwDec, worker.cancel,
                    [&](const lfstudio::ExportProgress& p) {
                        std::lock_guard<std::mutex> lk(worker.mtx);
                        worker.progressFrac = (p.totalFrames > 0)
                            ? std::clamp(static_cast<float>(p.currentFrame) / static_cast<float>(p.totalFrames), 0.0f, 1.0f)
                            : 0.0f;
                        std::ostringstream oss;
                        oss << "Frame " << p.currentFrame << " / " << p.totalFrames
                            << "  |  " << std::fixed << std::setprecision(1) << p.fps << " fps"
                            << "  |  " << p.encoderName;
                        worker.detail = oss.str();
                    });
                {
                    std::lock_guard<std::mutex> lk(worker.mtx);
                    worker.doneExports.push_back({it.idx, std::move(res)});
                    worker.batchDone = static_cast<int>(i + 1);
                }
            }
            worker.running.store(false);
        });
    };

    // Start automated 8-mode Hugly Benchmark across 1 or all clips, auto-saving .txt report
    auto launchBenchmarkJob = [&](std::vector<int> clipIndices) {
        if (worker.running.load() || clipIndices.empty()) return;
        worker.joinIfFinished();

        struct BenchClipSpec {
            std::string path;
            std::string filename;
            int w{0}, h{0};
            double fps{0.0};
            std::string codec;
        };
        std::vector<BenchClipSpec> specs;
        for (int idx : clipIndices) {
            if (idx < 0 || idx >= static_cast<int>(mediaPool.size())) continue;
            const auto& inf = mediaPool[static_cast<size_t>(idx)]->info;
            specs.push_back({inf.path, inf.filename, inf.width, inf.height, inf.fps, inf.codecName});
        }
        if (specs.empty()) return;

        // Determine auto-save output folder (Export Folder if chosen, else first clip's parent folder)
        fs::path outDir = exportOutputDir.empty()
            ? fs::path(specs[0].path).parent_path()
            : fs::path(exportOutputDir);
        const std::string outTxtPath = (outDir / ("LightFlow_Benchmark_" + currentTimestampCompact() + ".txt")).string();

        worker.cancel.store(false);
        worker.running.store(true);
        {
            std::lock_guard<std::mutex> lk(worker.mtx);
            worker.kind = JobKind::Benchmark;
            worker.batchDone = 0;
            worker.batchTotal = static_cast<int>(specs.size()) * 8;
            worker.progressFrac = 0.0f;
            worker.headline = "Running 8-Mode Benchmark...";
            worker.detail = "";
            worker.benchRows.clear();
            worker.benchSavedPath.clear();
            worker.benchReportText.clear();
            worker.benchFinished = false;
        }

        const bool hwDec = preferHwDecode;
        const std::string engBadge = engineBadge;
        worker.workerThread = std::thread([&, specs = std::move(specs), hwDec, engBadge, outTxtPath]() {
            const int huglyOrder[8] = {4, 5, 6, 7, 1, 0, 2, 3};
            int stepDone = 0;
            const int totalSteps = static_cast<int>(specs.size()) * 8;

            for (const auto& spc : specs) {
                if (worker.cancel.load()) break;
                for (int ch : huglyOrder) {
                    if (worker.cancel.load()) break;
                    const std::string mLabel = lfstudio::trackChoiceLabel(ch);
                    {
                        std::lock_guard<std::mutex> lk(worker.mtx);
                        worker.batchDone = stepDone;
                        worker.batchTotal = totalSteps;
                        worker.headline = spc.filename + "  |  " + mLabel;
                        worker.progressFrac = 0.0f;
                        worker.detail = "";
                    }
                    auto cfg = lfstudio::makeAnalysisConfig(ch);
                    auto out = lfstudio::analyzeVideoClip(
                        spc.path, cfg, hwDec, worker.cancel,
                        [&](const lfstudio::AnalysisProgress& p) {
                            std::lock_guard<std::mutex> lk(worker.mtx);
                            worker.progressFrac = (p.totalFrames > 0)
                                ? std::clamp(static_cast<float>(p.currentFrame) / static_cast<float>(p.totalFrames), 0.0f, 1.0f)
                                : 0.0f;
                            std::ostringstream oss;
                            oss << "Frame " << p.currentFrame << " / " << p.totalFrames
                                << "  |  " << std::fixed << std::setprecision(0) << p.fps << " fps"
                                << "  |  " << p.decoderName;
                            worker.detail = oss.str();
                        });

                    if (out.cancelled) break;

                    BenchRow row;
                    row.clipFilename = spc.filename;
                    row.clipW        = spc.w;
                    row.clipH        = spc.h;
                    row.clipFps      = spc.fps;
                    row.clipCodec    = spc.codec;
                    row.trackChoice  = ch;
                    row.modeLabel    = mLabel;
                    row.frames       = out.analyzedFrames;
                    row.elapsedSec   = out.elapsedSec;
                    row.avgFps       = out.avgFps;
                    row.decoderName  = out.decoderName;
                    row.ok           = out.ok;

                    if (out.ok) {
                        lfstab::SolveSettings ss;
                        ss.mode = lfstab::StabilizeMode::Similarity;
                        ss.aspectRatio = out.blob.aspectRatio;
                        auto solved = lfstab::PathSolver::solve(out.blob.steps, ss);
                        row.zoomPct  = std::max(0.0, (solved.maxAppliedZoom - 1.0) * 100.0);
                        row.trackPct = static_cast<int>(std::round(solved.avgInlierRatio * 100.0));
                        row.shots    = std::max(1, solved.segmentCount);
                    }

                    ++stepDone;
                    {
                        std::lock_guard<std::mutex> lk(worker.mtx);
                        worker.benchRows.push_back(std::move(row));
                        worker.batchDone = stepDone;
                    }
                }
            }

            // Format & auto-save .txt report when at least 1 row finished
            std::vector<BenchRow> snapshot;
            {
                std::lock_guard<std::mutex> lk(worker.mtx);
                snapshot = worker.benchRows;
            }
            if (!snapshot.empty()) {
                std::string txt = formatBenchmarkReportText(snapshot, engBadge, hwDec);
                std::string savedAt;
                std::ofstream ofs(outTxtPath, std::ios::out | std::ios::trunc);
                if (ofs.is_open()) {
                    ofs << txt;
                    ofs.close();
                    savedAt = outTxtPath;
                }
                std::lock_guard<std::mutex> lk(worker.mtx);
                worker.benchReportText = std::move(txt);
                worker.benchSavedPath  = std::move(savedAt);
                worker.benchFinished   = true;
            }
            worker.running.store(false);
        });
    };

    // Load any clips passed on the command line
    for (int i = 1; i < argc; ++i) {
        if (argv[i][0] != '-') {
            addClipPath(argv[i]);
        }
    }

    // ========================================================================
    // Main UI Loop
    // ========================================================================
    bool running = true;
    while (running) {
        SDL_Event ev;
        while (SDL_PollEvent(&ev)) {
            ImGui_ImplSDL2_ProcessEvent(&ev);
            if (ev.type == SDL_QUIT) {
                running = false;
            } else if (ev.type == SDL_WINDOWEVENT && ev.window.event == SDL_WINDOWEVENT_CLOSE &&
                       ev.window.windowID == SDL_GetWindowID(window)) {
                running = false;
            } else if (ev.type == SDL_DROPFILE) {
                if (ev.drop.file) {
                    addClipPath(ev.drop.file);
                    SDL_free(ev.drop.file);
                }
            } else if (ev.type == SDL_KEYDOWN && !io.WantTextInput) {
                if (ev.key.keysym.sym == SDLK_SPACE && selectedClip >= 0) {
                    isPlaying = !isPlaying;
                    lastPlaybackTick = std::chrono::steady_clock::now();
                } else if (ev.key.keysym.sym == SDLK_b && selectedClip >= 0) {
                    bypassStab = !bypassStab;
                    previewDirty = true;
                } else if (ev.key.keysym.sym == SDLK_PERIOD && selectedClip >= 0 && reader.isOpen()) {
                    isPlaying = false;
                    int gotF = currentFrameIdx;
                    if (reader.readNextFrame(currentRawRgba, gotF)) {
                        currentFrameIdx = gotF;
                        previewDirty = true;
                    }
                } else if (ev.key.keysym.sym == SDLK_COMMA && selectedClip >= 0 && reader.isOpen()) {
                    isPlaying = false;
                    int gotF = currentFrameIdx;
                    if (reader.seekAndReadFrame(std::max(0, currentFrameIdx - 1), currentRawRgba, gotF)) {
                        currentFrameIdx = gotF;
                        previewDirty = true;
                    }
                }
            }
        }

        // Apply any pending font/DPI scale rebuild cleanly before NewFrame
        SDL_GetWindowSize(window, &winW, &winH);
        SDL_GL_GetDrawableSize(window, &drawW, &drawH);
        const float newFbScale = (winW > 0) ? (static_cast<float>(drawW) / static_cast<float>(winW)) : 1.0f;
        if (std::abs(newFbScale - currentFbScale) > 0.05f) {
            currentFbScale = newFbScale;
            pendingFontRebuild = true;
        }
        if (pendingFontRebuild) {
            currentUiScale = (uiScalePreset == 0) ? detectAutoUiScale(window) : kScalePresets[uiScalePreset];
            applyStudioTheme(currentUiScale);
            rebuildFonts(currentUiScale, currentFbScale, fontPath);
            pendingFontRebuild = false;
        }

        // Drain completed background jobs safely onto UI thread
        {
            std::vector<WorkerState::FinishedAnalysis> finA;
            std::vector<WorkerState::FinishedExport> finE;
            {
                std::lock_guard<std::mutex> lk(worker.mtx);
                finA.swap(worker.doneAnalyses);
                finE.swap(worker.doneExports);
            }
            for (auto& fa : finA) {
                if (fa.clipIdx >= 0 && fa.clipIdx < static_cast<int>(mediaPool.size())) {
                    MediaClip& c = *mediaPool[static_cast<size_t>(fa.clipIdx)];
                    if (fa.out.ok) {
                        c.blob = std::move(fa.out.blob);
                        c.hasAnalysis = true;
                        c.lastAnalysisSec = fa.out.elapsedSec;
                        c.lastAnalysisFps = fa.out.avgFps;
                        c.lastDecoder = fa.out.decoderName;
                        if (fa.out.analyzedFrames > c.info.frameCount) {
                            c.info.frameCount = fa.out.analyzedFrames;
                        }
                        c.resolveTrajectory();
                        if (fa.clipIdx == selectedClip) previewDirty = true;

                        std::ostringstream oss;
                        oss << "Analyzed " << c.info.filename << " in "
                            << std::fixed << std::setprecision(2) << c.lastAnalysisSec << "s ("
                            << std::setprecision(0) << c.lastAnalysisFps << " fps)";
                        setToast(oss.str());
                    } else if (!fa.out.cancelled && !fa.out.error.empty()) {
                        setToast("Analysis failed: " + fa.out.error);
                    }
                }
            }
            for (auto& fe : finE) {
                if (fe.clipIdx >= 0 && fe.clipIdx < static_cast<int>(mediaPool.size())) {
                    MediaClip& c = *mediaPool[static_cast<size_t>(fe.clipIdx)];
                    if (fe.res.ok) {
                        c.exported = true;
                        c.lastExportSec = fe.res.elapsedSec;
                        c.lastExportFps = fe.res.avgFps;
                        c.lastExportPath = fe.res.outputPath;
                        c.lastExportEncoder = fe.res.encoderName;
                        std::ostringstream oss;
                        oss << "Exported " << fs::path(fe.res.outputPath).filename().string()
                            << " (" << std::fixed << std::setprecision(1) << fe.res.avgFps << " fps, "
                            << fe.res.encoderName << ")";
                        setToast(oss.str());
                    } else if (!fe.res.cancelled && !fe.res.error.empty()) {
                        setToast("Export failed: " + fe.res.error);
                    }
                }
            }
            worker.joinIfFinished();
        }

        // Advance real-time playback when playing
        if (isPlaying && selectedClip >= 0 && reader.isOpen()) {
            const double clipFps = std::max(1.0, reader.fps());
            const double framePeriodMs = 1000.0 / clipFps;
            const auto now = std::chrono::steady_clock::now();
            const double dtMs = std::chrono::duration<double, std::milli>(now - lastPlaybackTick).count();
            if (dtMs >= framePeriodMs) {
                lastPlaybackTick = now;
                int gotF = currentFrameIdx;
                if (reader.readNextFrame(currentRawRgba, gotF)) {
                    currentFrameIdx = gotF;
                    previewDirty = true;
                } else if (loopPlayback) {
                    if (reader.seekAndReadFrame(0, currentRawRgba, gotF)) {
                        currentFrameIdx = gotF;
                        previewDirty = true;
                    } else {
                        isPlaying = false;
                    }
                } else {
                    isPlaying = false;
                }
            }
        }

        if (previewDirty) {
            renderPreviewFrame();
        }

        // Begin ImGui Frame
        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplSDL2_NewFrame();
        ImGui::NewFrame();

        // Full-viewport root window
        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(io.DisplaySize);
        ImGuiWindowFlags rootFlags =
            ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
            ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoNavFocus;

        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(8.0f * currentUiScale, 6.0f * currentUiScale));
        ImGui::Begin("##LightFlowStudioRoot", nullptr, rootFlags);
        ImGui::PopStyleVar();

        const bool busy = worker.running.load();
        const float sp = 8.0f * currentUiScale;

        // ====================================================================
        // TOP TOOLBAR
        // ====================================================================
        {
            const float barH = 38.0f * currentUiScale;
            ImGui::BeginChild("##TopBar", ImVec2(0, barH), true, ImGuiWindowFlags_NoScrollbar);

            ImGui::AlignTextToFramePadding();
            ImGui::TextColored(ImVec4(0.95f, 0.30f, 0.32f, 1.0f), "LIGHTFLOW");
            ImGui::SameLine(0.0f, 4.0f * currentUiScale);
            ImGui::TextColored(ImVec4(0.86f, 0.89f, 0.94f, 1.0f), "STABILIZER");
            ImGui::SameLine();
            ImGui::TextDisabled("App v1.0.0");

            ImGui::SameLine(0.0f, 16.0f * currentUiScale);
            ImGui::BeginDisabled(busy);
            if (ImGui::Button("+ Add Clips")) {
                auto picked = openVideoFilesDialog();
                for (const auto& p : picked) addClipPath(p);
            }
            ImGui::SameLine();
            if (ImGui::Button(showMediaPool ? "Hide Pool" : "Media Pool")) {
                showMediaPool = !showMediaPool;
            }
            ImGui::SameLine();
            if (ImGui::Button("Stabilize All")) {
                std::vector<int> todo;
                for (int i = 0; i < static_cast<int>(mediaPool.size()); ++i) {
                    if (!mediaPool[static_cast<size_t>(i)]->hasAnalysis) todo.push_back(i);
                }
                if (todo.empty()) {
                    for (int i = 0; i < static_cast<int>(mediaPool.size()); ++i) todo.push_back(i);
                }
                launchAnalyzeJobs(std::move(todo), JobKind::AnalyzeAll);
            }
            ImGui::SameLine();
            if (ImGui::Button("Export All")) {
                std::vector<int> ready;
                for (int i = 0; i < static_cast<int>(mediaPool.size()); ++i) {
                    if (mediaPool[static_cast<size_t>(i)]->hasAnalysis) ready.push_back(i);
                }
                launchExportJobs(std::move(ready), JobKind::ExportAll);
            }
            ImGui::SameLine();
            if (ImGui::Button("Benchmark")) {
                openBenchModalNext = true;
                showBenchModal = true;
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Run automated 8-mode performance benchmark (Hugly test)\nand auto-save a text report.");
            }
            ImGui::EndDisabled();

            // Center integrated telemetry readout (moved off the video frame!)
            std::string centerTelemetry;
            if (selectedClip >= 0 && selectedClip < static_cast<int>(mediaPool.size()) && !lastWarpBackend.empty()) {
                MediaClip& ac = *mediaPool[static_cast<size_t>(selectedClip)];
                std::ostringstream oss;
                oss << lastWarpBackend << "  |  " << std::fixed << std::setprecision(1) << lastRenderMs << " ms";
                if (ac.hasAnalysis && !bypassStab) {
                    auto it = ac.solved.frames.lower_bound(currentFrameIdx);
                    if (it != ac.solved.frames.end()) {
                        oss << "  |  Zoom +" << std::setprecision(1)
                            << std::max(0.0, (it->second.appliedZoom - 1.0) * 100.0) << "%";
                    }
                }
                centerTelemetry = oss.str();
            }

            // Right-aligned controls: HW Decode, UI Scale, Engine badge
            const float rightClusterW = 395.0f * currentUiScale;
            const float rightStartX = ImGui::GetWindowWidth() - rightClusterW - 10.0f * currentUiScale;
            const float curEndX = ImGui::GetItemRectMax().x - ImGui::GetWindowPos().x;

            if (!centerTelemetry.empty()) {
                const float pillPadX = 10.0f * currentUiScale;
                const float txtW = ImGui::CalcTextSize(centerTelemetry.c_str()).x;
                const float pillW = txtW + pillPadX * 2.0f;
                const float freeW = rightStartX - curEndX - 16.0f * currentUiScale;
                if (freeW >= pillW) {
                    const float pillX = curEndX + (freeW - pillW) * 0.5f + 8.0f * currentUiScale;
                    ImGui::SameLine(pillX);
                    const ImVec2 pMin = ImGui::GetCursorScreenPos();
                    const float h = ImGui::GetFrameHeight();
                    const ImVec2 pMax(pMin.x + pillW, pMin.y + h);
                    ImDrawList* dl = ImGui::GetWindowDrawList();
                    dl->AddRectFilled(pMin, pMax, IM_COL32(28, 33, 44, 240), 5.0f * currentUiScale);
                    dl->AddRect(pMin, pMax, IM_COL32(55, 65, 84, 180), 5.0f * currentUiScale);
                    ImGui::SetCursorScreenPos(ImVec2(pMin.x + pillPadX, pMin.y + (h - ImGui::GetTextLineHeight()) * 0.5f));
                    ImGui::TextColored(ImVec4(0.86f, 0.90f, 0.96f, 1.0f), "%s", centerTelemetry.c_str());
                }
            }

            if (rightStartX > curEndX + 8.0f) {
                ImGui::SameLine(rightStartX);
            } else {
                ImGui::SameLine();
            }

            ImGui::Checkbox("HW Decode", &preferHwDecode);
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Use GPU NVDEC/VAAPI hardware video decoding when supported.\nAutomatically falls back to multi-threaded CPU decode.");
            }
            ImGui::SameLine();
            ImGui::SetNextItemWidth(96.0f * currentUiScale);
            const char* scaleLabels[] = { "Scale: Auto", "100%", "115%", "120%", "125%", "150%", "175%", "200%" };
            if (ImGui::Combo("##UiScale", &uiScalePreset, scaleLabels, IM_ARRAYSIZE(scaleLabels))) {
                pendingFontRebuild = true;
            }
            ImGui::SameLine();
            ImVec4 badgeCol = (engineBadge.find("GPU") != std::string::npos)
                ? ImVec4(0.24f, 0.85f, 0.56f, 1.0f) : ImVec4(0.75f, 0.78f, 0.84f, 1.0f);
            ImGui::TextColored(badgeCol, "[%s]", engineBadge.c_str());

            ImGui::EndChild();
        }

        // Main 3-Pane Body
        const float footerH = 26.0f * currentUiScale;
        const float bodyH = std::max(200.0f, ImGui::GetContentRegionAvail().y - footerH - sp * 0.5f);
        const float totalW = ImGui::GetContentRegionAvail().x;
        const float poolW = showMediaPool ? std::clamp(totalW * 0.20f, 230.0f * currentUiScale, 340.0f * currentUiScale) : 0.0f;
        const float inspW = std::clamp(totalW * 0.24f, 290.0f * currentUiScale, 400.0f * currentUiScale);
        const float centerW = std::max(260.0f, totalW - poolW - inspW - (showMediaPool ? sp * 2.0f : sp));

        // ====================================================================
        // LEFT PANE: MEDIA POOL & BATCH QUEUE
        // ====================================================================
        if (showMediaPool) {
            ImGui::BeginChild("##MediaPool", ImVec2(poolW, bodyH), true);
            ImGui::Text("MEDIA POOL (%d)", static_cast<int>(mediaPool.size()));
            ImGui::Separator();

            const float batchFooterH = 72.0f * currentUiScale;
            ImGui::BeginChild("##PoolList", ImVec2(0, std::max(60.0f, ImGui::GetContentRegionAvail().y - batchFooterH)), false);

            int removeIdx = -1;
            for (int i = 0; i < static_cast<int>(mediaPool.size()); ++i) {
                MediaClip& c = *mediaPool[static_cast<size_t>(i)];
                const bool isSel = (i == selectedClip);

                ImGui::PushID(i);
                ImGui::PushStyleColor(ImGuiCol_ChildBg,
                    isSel ? ImVec4(0.18f, 0.20f, 0.26f, 1.0f) : ImVec4(0.115f, 0.128f, 0.158f, 1.0f));
                ImGui::PushStyleColor(ImGuiCol_Border,
                    isSel ? ImVec4(0.88f, 0.28f, 0.30f, 1.0f) : ImVec4(0.18f, 0.21f, 0.26f, 0.60f));

                const float cardH = 76.0f * currentUiScale;
                ImGui::BeginChild("##Card", ImVec2(0, cardH), true, ImGuiWindowFlags_NoScrollbar);

                // Thumbnail on left
                const float thH = cardH - 14.0f * currentUiScale;
                const float thW = thH * (16.0f / 9.0f);
                if (c.thumbTex != 0) {
                    ImGui::Image(static_cast<ImTextureID>(static_cast<uintptr_t>(c.thumbTex)), ImVec2(thW, thH));
                } else {
                    ImGui::Dummy(ImVec2(thW, thH));
                }
                ImGui::SameLine();

                ImGui::BeginGroup();
                // Single-line ellipsized filename so card metrics never clip (full name on hover)
                const float textAvail = std::max(40.0f, ImGui::GetContentRegionAvail().x - 22.0f * currentUiScale);
                std::string dispName = c.info.filename;
                if (ImGui::CalcTextSize(dispName.c_str()).x > textAvail) {
                    while (dispName.size() > 6 && ImGui::CalcTextSize((dispName + "...").c_str()).x > textAvail) {
                        dispName.pop_back();
                    }
                    dispName += "...";
                }
                ImGui::TextUnformatted(dispName.c_str());
                if (ImGui::IsItemHovered() && dispName != c.info.filename) {
                    ImGui::SetTooltip("%s", c.info.filename.c_str());
                }

                ImGui::TextDisabled("%dx%d  %.0ffps  %df", c.info.width, c.info.height, c.info.fps, c.info.frameCount);

                if (c.exported) {
                    ImGui::TextColored(ImVec4(0.35f, 0.72f, 1.0f, 1.0f), "Exported (%.0f fps)", c.lastExportFps);
                } else if (c.hasAnalysis) {
                    ImGui::TextColored(ImVec4(0.24f, 0.85f, 0.56f, 1.0f), "Ready (%.0f fps)", c.lastAnalysisFps);
                } else {
                    ImGui::TextColored(ImVec4(0.85f, 0.68f, 0.28f, 1.0f), "Pending analysis");
                }
                ImGui::EndGroup();

                // Click anywhere on card selects clip
                if (ImGui::IsWindowHovered() && ImGui::IsMouseClicked(0)) {
                    selectClipIndex(i);
                }

                // Small remove button top-right
                if (!busy) {
                    ImGui::SetCursorPos(ImVec2(ImGui::GetWindowWidth() - 24.0f * currentUiScale, 4.0f * currentUiScale));
                    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0, 0, 0, 0));
                    if (ImGui::SmallButton("x")) removeIdx = i;
                    ImGui::PopStyleColor();
                }

                ImGui::EndChild();
                ImGui::PopStyleColor(2);
                ImGui::PopID();
            }

            if (removeIdx >= 0 && !busy) {
                mediaPool[static_cast<size_t>(removeIdx)]->destroyTexture();
                mediaPool.erase(mediaPool.begin() + removeIdx);
                if (mediaPool.empty()) {
                    selectClipIndex(-1);
                } else if (selectedClip >= static_cast<int>(mediaPool.size())) {
                    selectClipIndex(static_cast<int>(mediaPool.size()) - 1);
                } else if (selectedClip == removeIdx) {
                    readerClipIdx = -1;
                    selectClipIndex(selectedClip);
                } else if (readerClipIdx > removeIdx) {
                    --readerClipIdx;
                }
            }

            if (mediaPool.empty()) {
                ImGui::Spacing();
                ImGui::TextDisabled("Drag & drop video clips here\nor click '+ Add Clips'.");
            }
            ImGui::EndChild();

            // Media Pool batch controls
            ImGui::Separator();
            ImGui::BeginDisabled(busy || selectedClip < 0 || mediaPool.size() < 2);
            if (ImGui::Button("Apply Settings to All", ImVec2(-1, 0))) {
                const ClipParams srcP = mediaPool[static_cast<size_t>(selectedClip)]->params;
                for (auto& mc : mediaPool) {
                    mc->params = srcP;
                    if (mc->hasAnalysis) mc->resolveTrajectory();
                }
                previewDirty = true;
                setToast("Applied stabilization settings to all " + std::to_string(mediaPool.size()) + " clips.");
            }
            ImGui::EndDisabled();

            ImGui::BeginDisabled(busy || mediaPool.empty());
            if (ImGui::Button("Clear Pool", ImVec2(-1, 0))) {
                for (auto& mc : mediaPool) mc->destroyTexture();
                mediaPool.clear();
                selectClipIndex(-1);
            }
            ImGui::EndDisabled();

            ImGui::EndChild();
            ImGui::SameLine(0.0f, sp);
        }

        // ====================================================================
        // CENTER PANE: GPU VIDEO VIEWPORT + MOTION CURVE + TIMELINE
        // ====================================================================
        {
            ImGui::BeginChild("##CenterPane", ImVec2(centerW, bodyH), false, ImGuiWindowFlags_NoScrollbar);

            const float curveH = 92.0f * currentUiScale;
            const float transportH = 68.0f * currentUiScale;
            const float viewH = std::max(140.0f, bodyH - curveH - transportH - sp * 1.5f);

            // 1. Live GPU Video Viewport
            ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.035f, 0.040f, 0.050f, 1.0f));
            ImGui::BeginChild("##Viewport", ImVec2(0, viewH), true, ImGuiWindowFlags_NoScrollbar);

            const ImVec2 avail = ImGui::GetContentRegionAvail();
            if (selectedClip >= 0 && previewTex != 0 && previewTexW > 0 && previewTexH > 0) {
                const float vidAspect = static_cast<float>(previewTexW) / static_cast<float>(previewTexH);
                const float boxAspect = avail.x / std::max(1.0f, avail.y);
                float drawWpx = avail.x;
                float drawHpx = avail.y;
                if (boxAspect > vidAspect) {
                    drawWpx = avail.y * vidAspect;
                } else {
                    drawHpx = avail.x / vidAspect;
                }
                const ImVec2 curStart = ImGui::GetCursorPos();
                const ImVec2 imgPos(curStart.x + (avail.x - drawWpx) * 0.5f,
                                    curStart.y + (avail.y - drawHpx) * 0.5f);
                ImGui::SetCursorPos(imgPos);
                const ImVec2 imgScreenMin = ImGui::GetCursorScreenPos();
                ImGui::Image(static_cast<ImTextureID>(static_cast<uintptr_t>(previewTex)), ImVec2(drawWpx, drawHpx));

                // Split-Wipe interactive hint labels when Split Wipe is active
                MediaClip& clip = *mediaPool[static_cast<size_t>(selectedClip)];
                ImDrawList* dl = ImGui::GetWindowDrawList();
                if (clip.hasAnalysis && !bypassStab && clip.params.splitWipe > 0.01f && clip.params.splitWipe < 0.99f) {
                    const float wx = imgScreenMin.x + drawWpx * clip.params.splitWipe;
                    dl->AddLine(ImVec2(wx, imgScreenMin.y), ImVec2(wx, imgScreenMin.y + drawHpx),
                                IM_COL32(240, 80, 82, 230), 2.0f);
                    dl->AddText(ImVec2(wx - 78.0f * currentUiScale, imgScreenMin.y + drawHpx - 24.0f * currentUiScale),
                                IM_COL32(80, 235, 165, 235), "STABILIZED");
                    dl->AddText(ImVec2(wx + 8.0f * currentUiScale, imgScreenMin.y + drawHpx - 24.0f * currentUiScale),
                                IM_COL32(255, 190, 95, 235), "ORIGINAL");
                }
            } else {
                const char* msg = "Drop video files anywhere on this window, or click '+ Add Clips'";
                const ImVec2 ts = ImGui::CalcTextSize(msg);
                ImGui::SetCursorPos(ImVec2((avail.x - ts.x) * 0.5f, (avail.y - ts.y) * 0.5f));
                ImGui::TextDisabled("%s", msg);
            }
            ImGui::EndChild();
            ImGui::PopStyleColor();

            // 2. Live Motion Curve Graph (Original Shake vs. Stabilized Smooth Path)
            ImGui::BeginChild("##MotionGraph", ImVec2(0, curveH), true, ImGuiWindowFlags_NoScrollbar);
            {
                const ImVec2 gMin = ImGui::GetCursorScreenPos();
                const ImVec2 gAvail = ImGui::GetContentRegionAvail();
                const ImVec2 gMax(gMin.x + gAvail.x, gMin.y + gAvail.y);
                ImDrawList* dl = ImGui::GetWindowDrawList();

                // Header legend (drawn color swatches — zero missing Unicode glyphs!)
                const float legY = gMin.y + ImGui::GetTextLineHeight() * 0.5f;
                dl->AddText(ImVec2(gMin.x + 4.0f, gMin.y), IM_COL32(160, 170, 185, 220), "MOTION PATH");
                const float origX = gMin.x + 115.0f * currentUiScale;
                dl->AddLine(ImVec2(origX, legY), ImVec2(origX + 14.0f * currentUiScale, legY), IM_COL32(240, 115, 90, 235), 2.0f);
                dl->AddText(ImVec2(origX + 19.0f * currentUiScale, gMin.y), IM_COL32(240, 115, 90, 235), "Original");
                const float stabX = origX + 90.0f * currentUiScale;
                dl->AddLine(ImVec2(stabX, legY), ImVec2(stabX + 14.0f * currentUiScale, legY), IM_COL32(65, 225, 168, 245), 2.5f);
                dl->AddText(ImVec2(stabX + 19.0f * currentUiScale, gMin.y), IM_COL32(65, 225, 168, 245), "Stabilized");

                const float topY = gMin.y + 18.0f * currentUiScale;
                const float botY = gMax.y - 4.0f * currentUiScale;
                const float midY = 0.5f * (topY + botY);
                const float halfH = std::max(6.0f, (botY - topY) * 0.45f);

                // Baseline
                dl->AddLine(ImVec2(gMin.x, midY), ImVec2(gMax.x, midY), IM_COL32(55, 64, 80, 160), 1.0f);

                if (selectedClip >= 0) {
                    MediaClip& clip = *mediaPool[static_cast<size_t>(selectedClip)];
                    const int totalF = std::max(1, std::max(clip.info.frameCount, reader.frameCount()));

                    if (clip.curve.valid) {
                        const int n = static_cast<int>(clip.curve.rawMag.size());
                        const float invMax = 1.0f / std::max(0.005f, clip.curve.maxAbsVal);
                        const int stride = std::max(1, n / std::max(1, static_cast<int>(gAvail.x)));

                        auto plotSeries = [&](const std::vector<float>& vals, ImU32 col, float thick) {
                            ImVec2 prevPt;
                            bool hasPrev = false;
                            for (int i = 0; i < n; i += stride) {
                                const float fx = gMin.x + (static_cast<float>(i) / static_cast<float>(std::max(1, n - 1))) * gAvail.x;
                                const float fy = midY - std::clamp(vals[static_cast<size_t>(i)] * invMax, -1.0f, 1.0f) * halfH;
                                ImVec2 pt(fx, fy);
                                if (hasPrev) dl->AddLine(prevPt, pt, col, thick);
                                prevPt = pt;
                                hasPrev = true;
                            }
                        };

                        plotSeries(clip.curve.rawMag,    IM_COL32(238, 108, 82, 190), 1.5f);
                        plotSeries(clip.curve.smoothMag, IM_COL32(60, 224, 165, 245), 2.0f);

                        // Scene cut markers
                        for (int cf : clip.curve.cutFrames) {
                            const float cx = gMin.x + (static_cast<float>(cf) / static_cast<float>(std::max(1, totalF - 1))) * gAvail.x;
                            dl->AddLine(ImVec2(cx, topY), ImVec2(cx, botY), IM_COL32(250, 200, 70, 200), 1.5f);
                        }
                    } else {
                        const char* hint = "Click STABILIZE to plot original camera shake vs. smoothed path";
                        const ImVec2 hs = ImGui::CalcTextSize(hint);
                        dl->AddText(ImVec2(gMin.x + (gAvail.x - hs.x) * 0.5f, midY - hs.y * 0.5f),
                                    IM_COL32(120, 130, 145, 200), hint);
                    }

                    // Playhead line + click/drag scrub on graph
                    const float px = gMin.x + (static_cast<float>(currentFrameIdx) / static_cast<float>(std::max(1, totalF - 1))) * gAvail.x;
                    dl->AddLine(ImVec2(px, topY), ImVec2(px, botY), IM_COL32(240, 70, 72, 240), 2.0f);

                    ImGui::SetCursorScreenPos(ImVec2(gMin.x, topY));
                    ImGui::InvisibleButton("##GraphScrub", ImVec2(std::max(1.0f, gAvail.x), std::max(1.0f, botY - topY)));
                    if (ImGui::IsItemActive() && reader.isOpen()) {
                        isPlaying = false;
                        const float norm = std::clamp((io.MousePos.x - gMin.x) / std::max(1.0f, gAvail.x), 0.0f, 1.0f);
                        const int targetF = static_cast<int>(std::llround(norm * static_cast<float>(std::max(0, totalF - 1))));
                        if (targetF != currentFrameIdx) {
                            int gotF = currentFrameIdx;
                            if (reader.seekAndReadFrame(targetF, currentRawRgba, gotF)) {
                                currentFrameIdx = gotF;
                                previewDirty = true;
                            }
                        }
                    }
                }
            }
            ImGui::EndChild();

            // 3. Transport & Scrubber Bar
            ImGui::BeginChild("##Transport", ImVec2(0, transportH), true, ImGuiWindowFlags_NoScrollbar);
            {
                const bool hasClip = (selectedClip >= 0 && reader.isOpen());
                const int maxF = hasClip ? std::max(1, std::max(mediaPool[static_cast<size_t>(selectedClip)]->info.frameCount, reader.frameCount()) - 1) : 1;

                ImGui::BeginDisabled(!hasClip);
                ImGui::SetNextItemWidth(-1);
                int scrubF = currentFrameIdx;
                if (ImGui::SliderInt("##TimelineScrub", &scrubF, 0, maxF, "")) {
                    isPlaying = false;
                    int gotF = currentFrameIdx;
                    if (reader.seekAndReadFrame(scrubF, currentRawRgba, gotF)) {
                        currentFrameIdx = gotF;
                        previewDirty = true;
                    }
                }

                if (ImGui::Button("|<")) {
                    isPlaying = false;
                    int gotF = 0;
                    if (reader.seekAndReadFrame(0, currentRawRgba, gotF)) {
                        currentFrameIdx = gotF;
                        previewDirty = true;
                    }
                }
                ImGui::SameLine();
                if (ImGui::Button("<")) {
                    isPlaying = false;
                    int gotF = currentFrameIdx;
                    if (reader.seekAndReadFrame(std::max(0, currentFrameIdx - 1), currentRawRgba, gotF)) {
                        currentFrameIdx = gotF;
                        previewDirty = true;
                    }
                }
                ImGui::SameLine();
                if (ImGui::Button(isPlaying ? "Pause" : " Play ", ImVec2(64.0f * currentUiScale, 0))) {
                    isPlaying = !isPlaying;
                    lastPlaybackTick = std::chrono::steady_clock::now();
                }
                ImGui::SameLine();
                if (ImGui::Button(">")) {
                    isPlaying = false;
                    int gotF = currentFrameIdx;
                    if (reader.readNextFrame(currentRawRgba, gotF)) {
                        currentFrameIdx = gotF;
                        previewDirty = true;
                    }
                }
                ImGui::SameLine();
                ImGui::Checkbox("Loop", &loopPlayback);
                ImGui::SameLine();
                if (ImGui::Checkbox("Bypass (B)", &bypassStab)) {
                    previewDirty = true;
                }
                ImGui::EndDisabled();

                if (hasClip) {
                    const double fps = reader.fps();
                    const std::string tc = formatTimecode(currentFrameIdx, fps);
                    char infoBuf[96];
                    std::snprintf(infoBuf, sizeof(infoBuf), "%s   |   Frame %d / %d", tc.c_str(), currentFrameIdx, maxF);
                    const float tw = ImGui::CalcTextSize(infoBuf).x;
                    const float ax = ImGui::GetContentRegionAvail().x;
                    if (ax > tw + 10.0f) {
                        ImGui::SameLine(ImGui::GetCursorPosX() + ax - tw);
                    } else {
                        ImGui::SameLine();
                    }
                    ImGui::TextColored(ImVec4(0.84f, 0.87f, 0.92f, 1.0f), "%s", infoBuf);
                }
            }
            ImGui::EndChild();

            ImGui::EndChild();
            ImGui::SameLine(0.0f, sp);
        }

        // ====================================================================
        // RIGHT PANE: LIGHTFLOW INSPECTOR & EXPORT
        // ====================================================================
        {
            ImGui::BeginChild("##Inspector", ImVec2(inspW, bodyH), true);

            if (selectedClip < 0 || selectedClip >= static_cast<int>(mediaPool.size())) {
                ImGui::TextDisabled("Select a clip in the Media Pool\nto configure stabilization.");
            } else {
                MediaClip& clip = *mediaPool[static_cast<size_t>(selectedClip)];
                ClipParams& p = clip.params;
                bool solveChanged = false;
                bool renderChanged = false;

                // ---- ANALYSIS SECTION ----
                ImGui::TextColored(ImVec4(0.75f, 0.80f, 0.88f, 1.0f), "ANALYSIS");
                ImGui::Separator();

                const char* trackItems[8] = {
                    "Standard (960)",
                    "High (1280)",
                    "Fast (640)",
                    "Faster (640 1/2 rate)",
                    "Original size",
                    "1/2 size",
                    "1/4 size",
                    "1/8 size"
                };
                ImGui::SetNextItemWidth(-1);
                ImGui::Combo("##Tracking", &p.trackChoice, trackItems, 8);
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("Tracking resolution used during STABILIZE.\nLower = faster analysis; Higher = finer detail on 4K footage.");
                }

                ImGui::Spacing();
                if (busy) {
                    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.65f, 0.20f, 0.22f, 1.0f));
                    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.78f, 0.24f, 0.26f, 1.0f));
                    if (ImGui::Button("CANCEL JOB", ImVec2(-1, 34.0f * currentUiScale))) {
                        worker.cancel.store(true);
                    }
                    ImGui::PopStyleColor(2);
                } else {
                    const float btnW = ImGui::GetContentRegionAvail().x;
                    const float resetW = 80.0f * currentUiScale;
                    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.82f, 0.22f, 0.24f, 1.0f));
                    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.92f, 0.29f, 0.31f, 1.0f));
                    ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.72f, 0.17f, 0.19f, 1.0f));
                    if (ImGui::Button("STABILIZE", ImVec2(btnW - resetW - 6.0f * currentUiScale, 34.0f * currentUiScale))) {
                        launchAnalyzeJobs({selectedClip}, JobKind::AnalyzeSingle);
                    }
                    ImGui::PopStyleColor(3);
                    ImGui::SameLine();
                    if (ImGui::Button("Reset", ImVec2(resetW, 34.0f * currentUiScale))) {
                        clip.hasAnalysis = false;
                        clip.blob = {};
                        clip.solved = {};
                        clip.curve = {};
                        clip.statusLine = "Not analyzed";
                        previewDirty = true;
                    }
                }

                // Live Worker Progress Bar
                if (busy) {
                    std::string h, d;
                    float frac = 0.0f;
                    int bd = 0, bt = 0;
                    {
                        std::lock_guard<std::mutex> lk(worker.mtx);
                        h = worker.headline;
                        d = worker.detail;
                        frac = worker.progressFrac;
                        bd = worker.batchDone;
                        bt = worker.batchTotal;
                    }
                    ImGui::Spacing();
                    if (bt > 1) {
                        ImGui::TextColored(ImVec4(0.95f, 0.78f, 0.35f, 1.0f), "[%d/%d] %s", std::min(bd + 1, bt), bt, h.c_str());
                    } else {
                        ImGui::TextColored(ImVec4(0.95f, 0.78f, 0.35f, 1.0f), "%s", h.c_str());
                    }
                    ImGui::ProgressBar(frac, ImVec2(-1, 16.0f * currentUiScale));
                    if (!d.empty()) ImGui::TextDisabled("%s", d.c_str());
                }

                // Status Card
                ImGui::Spacing();
                ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.12f, 0.138f, 0.172f, 1.0f));
                ImGui::BeginChild("##StatusCard", ImVec2(0, (clip.hasAnalysis ? 52.0f : 32.0f) * currentUiScale), true, ImGuiWindowFlags_NoScrollbar);
                if (clip.hasAnalysis) {
                    ImGui::TextColored(ImVec4(0.28f, 0.88f, 0.60f, 1.0f), "%s", clip.statusLine.c_str());
                    ImGui::TextDisabled("Analyzed in %.2fs (%.0f fps)  |  %s",
                                        clip.lastAnalysisSec, clip.lastAnalysisFps, clip.lastDecoder.c_str());
                } else {
                    ImGui::TextDisabled("Status: Not analyzed yet");
                }
                ImGui::EndChild();
                ImGui::PopStyleColor();

                ImGui::Spacing();
                ImGui::TextColored(ImVec4(0.75f, 0.80f, 0.88f, 1.0f), "STABILIZATION");
                ImGui::Separator();

                const char* modeItems[] = { "Perspective", "Similarity", "Translation", "Translation + Horizon" };
                if (ImGui::Combo("Mode", &p.mode, modeItems, 4)) solveChanged = true;
                if (ImGui::Checkbox("Camera Lock", &p.cameraLock)) solveChanged = true;

                const char* zoomItems[] = { "Auto (Fixed Clip)", "Auto (Dynamic)", "Off" };
                if (ImGui::Combo("Zoom", &p.zoomMode, zoomItems, 3)) solveChanged = true;

                if (ImGui::SliderFloat("Crop Ratio", &p.cropRatio, 0.0f, 1.0f, "%.2f")) solveChanged = true;
                if (ImGui::SliderFloat("Smooth",     &p.smooth,    0.0f, 1.0f, "%.2f")) solveChanged = true;
                if (ImGui::SliderFloat("Strength",   &p.strength,  0.0f, 1.0f, "%.2f")) solveChanged = true;

                ImGui::Spacing();
                if (ImGui::SliderFloat("Split Wipe", &p.splitWipe, 0.0f, 1.0f, "%.2f")) renderChanged = true;

                const char* overlayItems[] = {
                    "Off", "Motion Guide", "Motion Guide (Minimal)", "Diagnostics HUD", "Both"
                };
                if (ImGui::Combo("Overlay", &p.overlayMode, overlayItems, 5)) renderChanged = true;

                // ---- ADVANCED SETTINGS (collapsed) ----
                ImGui::Spacing();
                if (ImGui::CollapsingHeader("Advanced Settings")) {
                    const char* solverItems[] = { "Cinematic L1", "Zero-Phase Gaussian" };
                    if (ImGui::Combo("Path Solver", &p.solver, solverItems, 2)) solveChanged = true;

                    const char* qualItems[] = { "Lanczos-4", "Bicubic", "Bilinear" };
                    if (ImGui::Combo("Resampling", &p.quality, qualItems, 3)) renderChanged = true;

                    const char* accelItems[] = { "Auto", "CUDA", "Vulkan", "CPU" };
                    if (ImGui::Combo("Acceleration", &p.accelMode, accelItems, 4)) renderChanged = true;

                    if (ImGui::SliderFloat("Manual Zoom %",   &p.manualZoomPct,  0.0f, 50.0f, "%.1f%%")) solveChanged = true;
                    if (ImGui::SliderFloat("Rolling Shutter", &p.rollingShutter, 0.0f, 1.0f,  "%.2f"))   solveChanged = true;

                    const char* edgeItems[] = { "Black", "Mirror", "Clamp" };
                    if (ImGui::Combo("Edge Fill", &p.edgeFill, edgeItems, 3)) renderChanged = true;
                }

                // ---- EXPORT SECTION ----
                ImGui::Spacing();
                ImGui::TextColored(ImVec4(0.75f, 0.80f, 0.88f, 1.0f), "EXPORT");
                ImGui::Separator();

                const char* codecItems[] = {
#if defined(__APPLE__)
                    "H.264 MP4 (VideoToolbox / x264)",
                    "H.265 MP4 (VideoToolbox / x265)",
#else
                    "H.264 MP4 (NVENC / x264)",
                    "H.265 MP4 (NVENC / x265)",
#endif
                    "ProRes 422 HQ (.mov)",
                    "DNxHR HQ (.mov)"
                };
                ImGui::Combo("Format", &exportCodecIdx, codecItems, 4);
                if (exportCodecIdx <= 1) {
                    ImGui::SliderInt("Quality (CRF)", &exportCrf, 12, 28, "%d (lower = better)");
                }
                ImGui::Checkbox("Copy Original Audio", &exportCopyAudio);

                // Output folder display + picker
                const std::string displayDir = exportOutputDir.empty() ? "(Same as source clip)" : exportOutputDir;
                ImGui::TextDisabled("Folder: %s", displayDir.c_str());
                if (ImGui::Button("Choose Folder...", ImVec2(-1, 0))) {
                    std::string picked = chooseFolderDialog(exportOutputDir);
                    if (!picked.empty()) exportOutputDir = picked;
                }

                ImGui::Spacing();
                ImGui::BeginDisabled(busy || !clip.hasAnalysis);
                ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.16f, 0.56f, 0.38f, 1.0f));
                ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.20f, 0.68f, 0.46f, 1.0f));
                if (ImGui::Button("Export Stabilized Clip", ImVec2(-1, 32.0f * currentUiScale))) {
                    launchExportJobs({selectedClip}, JobKind::ExportSingle);
                }
                ImGui::PopStyleColor(2);
                ImGui::EndDisabled();

                if (clip.exported && !clip.lastExportPath.empty()) {
                    ImGui::TextColored(ImVec4(0.35f, 0.75f, 1.0f, 1.0f), "Saved: %s",
                                       fs::path(clip.lastExportPath).filename().string().c_str());
                    ImGui::TextDisabled("%.2fs  |  %.1f fps  |  %s",
                                        clip.lastExportSec, clip.lastExportFps, clip.lastExportEncoder.c_str());
                }

                if (solveChanged) {
                    clip.resolveTrajectory();
                    previewDirty = true;
                } else if (renderChanged) {
                    previewDirty = true;
                }
            }

            ImGui::EndChild();
        }

        // ====================================================================
        // BOTTOM STATUS / TOAST BAR
        // ====================================================================
        {
            ImGui::BeginChild("##Footer", ImVec2(0, footerH), false, ImGuiWindowFlags_NoScrollbar);
            const auto now = std::chrono::steady_clock::now();
            if (!toastMessage.empty() && now < toastUntil) {
                ImGui::TextColored(ImVec4(0.35f, 0.88f, 0.62f, 1.0f), "%s", toastMessage.c_str());
            } else {
                ImGui::TextDisabled("Shortcuts:  [Space] Play/Pause   [,] [.] Step Frame   [B] Bypass   |   Drag & drop multiple clips to batch process");
            }
            ImGui::EndChild();
        }

        // ====================================================================
        // AUTOMATED 8-MODE BENCHMARK MODAL (HUGLY TEST + .TXT REPORT)
        // ====================================================================
        if (openBenchModalNext) {
            ImGui::OpenPopup("Automated Performance Benchmark");
            openBenchModalNext = false;
        }
        ImGui::SetNextWindowSize(ImVec2(760.0f * currentUiScale, 490.0f * currentUiScale), ImGuiCond_Appearing);
        if (ImGui::BeginPopupModal("Automated Performance Benchmark", &showBenchModal, ImGuiWindowFlags_NoCollapse)) {
            const bool benchRunning = worker.running.load() && worker.kind == JobKind::Benchmark;

            ImGui::TextWrapped("Runs all 8 Tracking modes in standard benchmark order (Original, 1/2, 1/4, 1/8, High 1280, Standard 960, Fast 640, Faster 1/2 rate) and automatically saves a formatted .txt performance report.");
            ImGui::Spacing();

            ImGui::BeginDisabled(benchRunning || busy);
            ImGui::RadioButton("Selected Clip", &benchScope, 0);
            ImGui::SameLine();
            ImGui::RadioButton("All Clips in Media Pool", &benchScope, 1);
            ImGui::SameLine(0.0f, 18.0f * currentUiScale);

            const bool canStart = !mediaPool.empty() && (benchScope == 1 || selectedClip >= 0);
            ImGui::BeginDisabled(!canStart);
            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.82f, 0.22f, 0.24f, 1.0f));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.92f, 0.29f, 0.31f, 1.0f));
            if (ImGui::Button("Run 8-Mode Benchmark")) {
                std::vector<int> targets;
                if (benchScope == 0 && selectedClip >= 0) {
                    targets.push_back(selectedClip);
                } else {
                    for (int i = 0; i < static_cast<int>(mediaPool.size()); ++i) targets.push_back(i);
                }
                launchBenchmarkJob(std::move(targets));
            }
            ImGui::PopStyleColor(2);
            ImGui::EndDisabled();
            ImGui::EndDisabled();

            if (benchRunning) {
                ImGui::SameLine();
                if (ImGui::Button("Cancel")) {
                    worker.cancel.store(true);
                }
            }

            // Snapshot benchmark state safely
            std::vector<BenchRow> rowsSnap;
            std::string bHead, bDet, bSaved, bReport;
            float bFrac = 0.0f;
            int bDone = 0, bTotal = 0;
            bool bFin = false;
            {
                std::lock_guard<std::mutex> lk(worker.mtx);
                rowsSnap = worker.benchRows;
                bHead    = worker.headline;
                bDet     = worker.detail;
                bFrac    = worker.progressFrac;
                bDone    = worker.batchDone;
                bTotal   = worker.batchTotal;
                bSaved   = worker.benchSavedPath;
                bReport  = worker.benchReportText;
                bFin     = worker.benchFinished;
            }

            if (benchRunning) {
                ImGui::Spacing();
                ImGui::TextColored(ImVec4(0.95f, 0.78f, 0.35f, 1.0f),
                                   "Pass %d / %d  |  %s", std::min(bDone + 1, std::max(1, bTotal)), bTotal, bHead.c_str());
                const float overallFrac = (bTotal > 0) ? ((static_cast<float>(bDone) + bFrac) / static_cast<float>(bTotal)) : bFrac;
                ImGui::ProgressBar(overallFrac, ImVec2(-1, 18.0f * currentUiScale));
                if (!bDet.empty()) ImGui::TextDisabled("%s", bDet.c_str());
            }

            ImGui::Spacing();
            ImGui::Separator();

            // Live Results Table
            const float tableH = std::max(150.0f, ImGui::GetContentRegionAvail().y - 68.0f * currentUiScale);
            if (ImGui::BeginTable("##BenchResults", 7,
                ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY | ImGuiTableFlags_Resizable,
                ImVec2(0, tableH))) {
                ImGui::TableSetupScrollFreeze(0, 1);
                ImGui::TableSetupColumn("Clip",     ImGuiTableColumnFlags_WidthStretch, 1.3f);
                ImGui::TableSetupColumn("Tracking", ImGuiTableColumnFlags_WidthStretch, 1.1f);
                ImGui::TableSetupColumn("Frames",   ImGuiTableColumnFlags_WidthFixed, 62.0f * currentUiScale);
                ImGui::TableSetupColumn("Time (s)", ImGuiTableColumnFlags_WidthFixed, 68.0f * currentUiScale);
                ImGui::TableSetupColumn("Speed",    ImGuiTableColumnFlags_WidthFixed, 86.0f * currentUiScale);
                ImGui::TableSetupColumn("Zoom",     ImGuiTableColumnFlags_WidthFixed, 66.0f * currentUiScale);
                ImGui::TableSetupColumn("Track",    ImGuiTableColumnFlags_WidthFixed, 58.0f * currentUiScale);
                ImGui::TableHeadersRow();

                for (const auto& r : rowsSnap) {
                    ImGui::TableNextRow();
                    ImGui::TableNextColumn(); ImGui::TextUnformatted(r.clipFilename.c_str());
                    ImGui::TableNextColumn(); ImGui::TextUnformatted(r.modeLabel.c_str());
                    if (r.ok) {
                        ImGui::TableNextColumn(); ImGui::Text("%d", r.frames);
                        ImGui::TableNextColumn(); ImGui::Text("%.2f", r.elapsedSec);
                        ImGui::TableNextColumn(); ImGui::TextColored(ImVec4(0.28f, 0.88f, 0.60f, 1.0f), "%.1f fps", r.avgFps);
                        ImGui::TableNextColumn(); ImGui::Text("+%.1f%%", r.zoomPct);
                        ImGui::TableNextColumn(); ImGui::Text("%d%%", r.trackPct);
                    } else {
                        ImGui::TableNextColumn(); ImGui::TextColored(ImVec4(0.95f, 0.35f, 0.35f, 1.0f), "FAILED");
                    }
                }
                ImGui::EndTable();
            }

            // Saved Report Footer & Clipboard Copy
            ImGui::Spacing();
            if (bFin && !bSaved.empty()) {
                ImGui::TextColored(ImVec4(0.35f, 0.85f, 0.62f, 1.0f), "Saved report: %s", bSaved.c_str());
            } else if (!benchRunning && rowsSnap.empty()) {
                ImGui::TextDisabled("Report will auto-save as LightFlow_Benchmark_<timestamp>.txt in the clip/export folder.");
            }

            ImGui::BeginDisabled(bReport.empty());
            if (ImGui::Button("Copy Report to Clipboard")) {
                ImGui::SetClipboardText(bReport.c_str());
                setToast("Copied benchmark table to clipboard.");
            }
            ImGui::SameLine();
            if (ImGui::Button("Save Report to Folder...")) {
                std::string dir = chooseFolderDialog(exportOutputDir);
                if (!dir.empty()) {
                    std::string p = (fs::path(dir) / ("LightFlow_Benchmark_" + currentTimestampCompact() + ".txt")).string();
                    std::ofstream ofs(p, std::ios::out | std::ios::trunc);
                    if (ofs.is_open()) {
                        ofs << bReport;
                        ofs.close();
                        std::lock_guard<std::mutex> lk(worker.mtx);
                        worker.benchSavedPath = p;
                        setToast("Saved benchmark report: " + fs::path(p).filename().string());
                    }
                }
            }
            ImGui::EndDisabled();

            ImGui::SameLine();
            ImGui::BeginDisabled(benchRunning);
            if (ImGui::Button("Close")) {
                showBenchModal = false;
                ImGui::CloseCurrentPopup();
            }
            ImGui::EndDisabled();

            ImGui::EndPopup();
        }

        ImGui::End();

        // Render OpenGL Frame
        ImGui::Render();
        glViewport(0, 0, drawW, drawH);
        glClearColor(0.05f, 0.055f, 0.07f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
        SDL_GL_SwapWindow(window);
    }

    // Clean shutdown
    worker.stopAndJoin();
    reader.close();
    if (previewTex != 0) glDeleteTextures(1, &previewTex);
    for (auto& mc : mediaPool) mc->destroyTexture();

    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplSDL2_Shutdown();
    ImGui::DestroyContext();
    SDL_GL_DeleteContext(glCtx);
    SDL_DestroyWindow(window);
    SDL_Quit();
    return 0;
}
