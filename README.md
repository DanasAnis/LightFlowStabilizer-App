# LightFlow Stabilizer (Standalone App)

A fast, open-source, cross-platform desktop optical-flow video stabilizer powered by the **LightFlow Stabilizer** engine — built in pure C++ with **FFmpeg hardware decode/encode**, **CUDA / Vulkan / AVX2+FMA acceleration**, and a crisp HiDPI **Dear ImGui** studio interface.

> Looking for the **OpenFX plugin** for Lightworks / NLE timelines? See [LightFlowStabilizer](https://github.com/DanasAnis/LightFlowStabilizer).

---

## Highlights

- **Unleashed Hardware-Accelerated Analysis:** Direct Y-plane optical flow via `NVDEC` (Linux/Windows), `D3D11VA` (Windows), `VAAPI` (Linux), or `VideoToolbox` (macOS) with multi-threaded CPU fallback — eliminating NLE host overhead (**130–470+ fps at 4K**, **400–825+ fps at SD/HD**).
- **Cinema-Grade Stabilization Engine:**
  - **4 Motion Models:** `Similarity` *(default)*, `Perspective`, `Translation + Horizon`, `Translation`.
  - **2 Path Solvers:** `Cinematic L1` (virtual tripod / steady-pan / smooth-tilt) and `Zero-Phase Gaussian`.
  - **Camera Lock**, **Auto-Zoom (Fixed Clip / Dynamic / Off)**, **Rolling Shutter Dewarp**, and **False-Cut-Safe Scene Detection**.
  - **GPU / SIMD Warping:** Persistent CUDA GPU worker, Vulkan Compute GPU, and runtime-dispatched AVX2+FMA CPU with **Lanczos-4**, **Bicubic**, and **Bilinear** resampling.
- **Media Pool & Batch Workflow:** Drag-and-drop multiple clips, tweak per-clip settings, **`Apply Settings to All`**, **`Stabilize All`**, and **`Export All`**.
- **Built-In Benchmark Suite:** Click **`Benchmark`** in the top bar to automatically test all 3 relative Tracking scales (`1/1 size`, `1/2 size`, `1/4 size`) on one or all clips, displaying live fps results and auto-saving a formatted `LightFlow_Benchmark_<timestamp>.txt` report (with 1-click clipboard copy).
- **Interactive Motion Path Graph & Visual Guides:**
  - Live **Original vs. Stabilized** trajectory plot with scene-cut markers and click-to-scrub.
  - Real-time **Split Wipe**, **Bypass (`B`)**, and optional **Motion Guide** (Shark / Minimal) & **Diagnostics HUD**.
- **Pro & Web Export (Audio Preserved Losslessly):**
  - **H.264 / H.265 MP4** (`NVENC` / `VideoToolbox` / `x264` / `x265`)
  - **Apple ProRes 422 HQ (`.mov`)** & **Avid DNxHR HQ (`.mov`)** ready for Lightworks and other NLEs.
- **HiDPI-Sharp Dark UI:** Crisp scaled typography across 1080p, 1440p, and 4K displays (`Auto / 100% / 115% / 120% / 125% / 150% / 175% / 200%`).

---

## Downloads

Prebuilt binaries for **Linux**, **Windows (Win64)**, and **macOS (Apple Silicon)** are available on the [Releases](https://github.com/DanasAnis/LightFlowStabilizer-App/releases) page.

---

## Building from Source (Linux)

```bash
sudo apt install build-essential cmake pkg-config libsdl2-dev \
  libavformat-dev libavcodec-dev libavutil-dev libswscale-dev \
  libopencv-dev libgl-dev libvulkan-dev

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
./build/LightFlowStabilizer
```

### Headless CLI Benchmark Mode

```bash
./build/LightFlowStabilizer --bench /path/to/video.mp4 all
```

---

## Keyboard Shortcuts

| Key | Action |
| :--- | :--- |
| `Space` | Play / Pause |
| `,` / `.` | Step Backward / Forward 1 frame |
| `B` | Toggle Stabilization Bypass (Before / After) |

---

## Credits & Acknowledgements

Special thanks to **hugly** (Lightworks community forum) for extensive cross-platform testing, real-world performance benchmarking, and invaluable UI and workflow feedback that shaped LightFlow Stabilizer.

---

## License

MIT License — see [LICENSE](LICENSE). Uses vendored [Dear ImGui](https://github.com/ocornut/imgui) (MIT).
