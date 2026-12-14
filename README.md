# Open Swapface

**100% offline, pure-Rust GPU desktop face-swap studio** built with **eframe / egui (`wgpu` LowPower)**, **ONNX Runtime (`ort` CUDA 12 / cuDNN 9)**, and **FFmpeg (NVDEC / NVENC)**.

Designed from the ground up for **Windows laptops with 4 GB VRAM NVIDIA GPUs** (validated on **AMD Ryzen 7 4800H 8C/16T**, **24 GB RAM**, **NVIDIA GeForce RTX 3050 Laptop GPU 4096 MiB SM 8.6 Ampere** + **AMD Radeon iGPU**). Zero Python, zero Node.js, zero Electron/Chromium, and zero runtime network calls.

---

## Pure-Rust 4-Crate Architecture

```text
open-swapface/
├── Cargo.toml                  # Workspace: crates/swapface-{core,video,cli,gui}
├── Open Swapface.cmd           # Launches target\release\open-swapface.exe
├── runtime/                    # Flat offline ONNX Runtime 1.26.0 + CUDA 12 + cuDNN 9 DLLs (25 DLLs)
├── models/                     # manifest.json, .fp16_variants.json, checkpoints/*.onnx, luts/*.cube
├── outputs/                    # settings.json, gallery.json, rendered photos & videos
├── scripts/ffmpeg/bin/         # Portable ffmpeg.exe & ffprobe.exe
├── benchmarks/                 # fixtures/, python_baseline.json, rust_comparison.json, judge_artifacts/
└── crates/
    ├── swapface-core/          # Model registry, SHA-256 + protobuf emap, VRAM budget, CV/math, SwapEngine
    ├── swapface-video/         # FFmpeg probe/decode/encode/mux, 3-stage pipeline, Image/Batch, Live, GIF->MP4
    ├── swapface-cli/           # Headless CLI (check-hw, swap-image, swap-video, bench)
    └── swapface-gui/           # Native eframe/egui (wgpu PowerPreference::LowPower) desktop studio
```

### Key Features

- **Native Pure-Rust Desktop Studio (`open-swapface.exe`)**:
  - Uses `eframe` with `Renderer::Wgpu` and `wgpu::PowerPreference::LowPower` so Windows Optimus keeps GUI compositing on the **AMD Radeon iGPU** (`~0 MiB` RTX 3050 VRAM overhead), leaving the full 4 GB RTX 3050 dedicated to inference.
  - Plain-English 3-step layout (`1. Choose Face` → `2. Video / Photo / Live Camera / Saved` → `3. Style & Look`) with `Natural` (default), `Portrait Studio`, `Glam Polish`, and `Movie Mood` looks, plus `All Settings` modal (`Basics & Saving`, `Face & Look`, `Speed & Battery`, `Face Tracking`, `Installed Features`).
  - Reliable `.mp4` and `.ts`/`.m2ts`/`.mts` completion (`0% -> 99.0% -> 99.5% Finalizing -> 100.0% Done!`) with Win32 `ShellExecuteW` (`Open Video`) and `explorer.exe /select` (`Show in Folder`).
- **Hyper-Realistic Face, Hair & Boundary Blending (`swapface-core`)**:
  - Single-pass `FFHQ_512` BiSeNet parsing + `BorderMode::Constant(0)` chin safety + `ArcFace_256` XSeg occlusion gating + verified `hyperswap_1a_256` learned mask fusion.
  - Deformation-free landmark stabilization (weighted Umeyama 2D similarity, One-Euro filtering keyed by persistent `track_id`, rigid inner-feature pinning, `face_structure_strength = 0.35`).
  - Unified continuous hairline overlap + pose-aware TPS/perspective hair warp, continuous `f32` OpenCV-scale `[0, 255]` `Spatial-LAB` color matching, arbitrary odd-dim Laplacian pyramid blending, and L3-cached `64³` `.cube` LUT grading.
- **3-Stage Bounded Video & Live Pipelines (`swapface-video`)**:
  - Overlapped `Decode -> Infer -> NVENC/libx264` pipeline with trim (`Start/End`), `fps_limit`, `upscale_2x` (Lanczos3), `auto_rotate`, atomic same-filesystem muxing (`.ts` copy-only `aac_adtstoasc`, `+faststart` for MP4/MOV), `ImagePipeline` (single + batch), `nokhwa` webcam capture with triple-buffered drop-stale mailbox, and GIF/WebP → MP4 converter.

---

## Canonical Build, Test & Run Commands (Windows)

Ensure Rust (`stable-x86_64-pc-windows-msvc`) and MSVC Build Tools 2022 + Windows SDK are on `PATH` (with `LIB` / `INCLUDE` configured).

```powershell
# Debug compile check across all 4 crates
cargo check --workspace

# Run all unit & end-to-end integration tests
cargo test --workspace

# Build optimized release binaries (target\release\open-swapface.exe & target\release\swapface-cli.exe)
cargo build --release --workspace

# Launch the native desktop studio
.\target\release\open-swapface.exe
# or double-click "Open Swapface.cmd"
```

### CLI Usage (`swapface-cli.exe`)

```powershell
# Inspect CPU, RAM, RTX 3050 VRAM, CUDA EP, FFmpeg, NVENC/NVDEC, and webcams
.\target\release\swapface-cli.exe check-hw

# Swap a face in a single image
.\target\release\swapface-cli.exe swap-image --source benchmarks\fixtures\src_portrait.png --target benchmarks\fixtures\still_pair_lighting.png --output outputs\swapped.png

# Swap a face across a video (.mp4 or .ts)
.\target\release\swapface-cli.exe swap-video --source benchmarks\fixtures\src_portrait.png --target benchmarks\fixtures\bench_720p_offset.ts --output outputs\swapped.ts

# Reproduce the 4-case benchmark comparison against Python baseline
.\target\release\swapface-cli.exe bench --compare benchmarks\python_baseline.json --output benchmarks\rust_comparison.json
```

---

## Eco / Balanced / Turbo Profiles (4 GB VRAM Budget)

| Profile | VRAM Cap | Live FPS | Detect Cadence | Face Restorer | ORT Intra Threads | NVENC Preset |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Cool & Quiet (`Eco`)** | `2200 MiB` | `20 fps` | Every `3` frames | Disabled (auto-evicted) | `2` | `p2` |
| **Balanced** *(default)* | `3072 MiB` | `30 fps` | Every `1` frame (GPU) | Allowed (lazy-loaded) | `4` | `p4` (`-cq 21`) |
| **Maximum Speed (`Turbo`)** | `3276 MiB` | `60 fps` | Every `1` frame | Allowed (lazy-loaded) | `6` | `p1` (`-cq 19`) |

---

## Verified Benchmark Results (`benchmarks/rust_comparison.json`)

Measured on **NVIDIA GeForce RTX 3050 Laptop GPU (4096 MiB)** under `Balanced` profile (`3072 MiB` cap) using identical real-face 720p 120-frame fixtures (`bench_720p.mp4` and PTS-offset `bench_720p_offset.ts`) and identical ONNX models (`scrfd_2.5g.fp16`, `hyperswap_1a_256`, `bisenet_resnet_34.fp16`, `xseg_3.fp16`, `fan_68_5`, `+/- gfpgan_1.4`):

| Benchmark Case | Mode | Python Steady FPS | Rust Steady FPS | Speedup | Python Wall (s) | Rust Wall (s) | Peak VRAM (MiB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `bench_720p.mp4` | Default Hyperreal (`gfpgan_1.4` on) | `1.371` | **`1.683`** | **1.23x** | `90.55` | **`75.48`** | `2940.7` |
| `bench_720p.mp4` | Fast (`restorer` off) | `2.188` | **`2.641`** | **1.21x** | `57.29` | **`48.31`** | `1681.4` |
| `bench_720p_offset.ts` | Default Hyperreal (`gfpgan_1.4` on) | `1.271` | **`1.708`** | **1.34x** | `96.80` | **`74.66`** | `2940.7` |
| `bench_720p_offset.ts` | Fast (`restorer` off) | `1.991` | **`2.641`** | **1.33x** | `63.04` | **`49.05`** | `1681.4` |

- Every benchmark case produces **120 / 120 output frames**, **`4.000s` duration**, valid **AAC audio**, `100.0%` completion without stalling, and stays strictly below the `3072 MiB` `Balanced` VRAM budget.

---

## Licensing

- Application source code (`crates/`) is licensed under the **MIT License** ([LICENSE](./LICENSE)).
- External tools (Gyan.FFmpeg GPLv3 CLI) and local ONNX checkpoints carry separate licenses documented in [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md).
