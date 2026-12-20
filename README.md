<p align="center">
  <img src="assets/banner.svg" alt="Open Swapface — offline, GPU-accelerated face swap studio written in pure Rust" width="100%">
</p>

<p align="center">
  <a href="https://github.com/sourav12368/Open-Swapface/actions/workflows/build.yml"><img alt="Build" src="https://github.com/sourav12368/Open-Swapface/actions/workflows/build.yml/badge.svg"></a>
  <a href="https://github.com/sourav12368/Open-Swapface/releases"><img alt="Release" src="https://img.shields.io/github/v/release/sourav12368/Open-Swapface?include_prereleases&sort=semver&color=ff7a59"></a>
  <a href="./LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-60a5fa"></a>
  <img alt="Rust" src="https://img.shields.io/badge/rust-stable-orange?logo=rust">
  <img alt="Platforms" src="https://img.shields.io/badge/platforms-Windows%20%7C%20Linux%20%7C%20macOS-5eead4">
</p>

<p align="center">
  <b>Native desktop app &nbsp;·&nbsp; Photo, video &amp; live camera &nbsp;·&nbsp; CUDA, TensorRT, DirectML &amp; CoreML &nbsp;·&nbsp; Zero network calls</b>
</p>

---

Open Swapface is a face swap studio that runs **entirely on your own machine**. It is a single native
Rust application, with no Python, Node.js, Electron or browser inside, and it never talks to the network.
It was tuned on a laptop with a **4 GB NVIDIA GPU**, so it stays inside a strict VRAM budget while
keeping hair, skin tone and face edges natural.

## Contents

- [Highlights](#highlights)
- [Download](#download)
- [Getting started](#getting-started)
- [Build from source](#build-from-source)
- [Command-line interface](#command-line-interface)
- [Performance profiles](#performance-profiles)
- [Benchmarks](#benchmarks)
- [Architecture](#architecture)
- [Configuration](#configuration)
- [Responsible use](#responsible-use)
- [License](#license)

## Highlights

| | |
| :--- | :--- |
| 🖥️ **Native and light** | `eframe`/`egui` on `wgpu`, using the low-power GPU for the interface so the dedicated GPU is free for inference. |
| 🔒 **Fully offline** | Models are checked by SHA-256 and ONNX signature before loading. No telemetry, no downloads at runtime. |
| 🎞️ **Photo, video and live** | Single and batch photos, videos (`.mp4`, `.mov`, `.ts`, `.m2ts`, `.mts`) with trim and 2× upscale, live webcam, and GIF/WebP to MP4. |
| 💇 **Realistic blending** | Face parsing, occlusion masks, landmark stabilisation, pose-aware hair warp, LAB colour matching and Laplacian pyramid blending. |
| 🎨 **One-click looks** | `Natural`, `Portrait Studio`, `Glam Polish` and `Movie Mood` presets, plus `.cube` LUT grading. |
| ⚡ **Every major GPU** | ONNX Runtime with CUDA and TensorRT (NVIDIA), DirectML (any Windows GPU) and CoreML (Apple Silicon and Intel Macs). |
| 🧠 **VRAM aware** | Eco, Balanced and Turbo profiles cap VRAM, evict optional models and pick the right video encoder. |

## Download

Pre-built archives for every platform are produced by
[GitHub Actions](https://github.com/sourav12368/Open-Swapface/actions/workflows/build.yml) on each push,
and attached to [Releases](https://github.com/sourav12368/Open-Swapface/releases) for tagged versions.

| Platform | Archive |
| :--- | :--- |
| Windows 10/11 (x64) | `open-swapface-windows-x64.zip` |
| Linux (x64, glibc) | `open-swapface-linux-x64.tar.gz` |
| macOS, Apple Silicon | `open-swapface-macos-arm64.tar.gz` |
| macOS, Intel | `open-swapface-macos-x64.tar.gz` |

> [!NOTE]
> The archives contain the app and CLI only. ONNX Runtime, the model files and FFmpeg are supplied
> by you (see below), because their licences differ from this project's.

## Getting started

Every archive has the same layout. Fill in the three empty pieces and launch.

```text
open-swapface-<platform>/
├── Open Swapface.cmd | .sh | .command   ← double-click to launch
├── target/release/open-swapface         ← desktop app
├── target/release/swapface-cli          ← headless CLI
├── runtime/<platform>/                  ← 1. put ONNX Runtime here
├── models/checkpoints/                  ← 2. put .onnx models here
├── models/manifest.json                 ← model registry (hashes, roles, VRAM estimates)
└── outputs/                             ← renders, gallery and settings
```

**1. ONNX Runtime.** Download [ONNX Runtime](https://github.com/microsoft/onnxruntime/releases)
(GPU build for NVIDIA) and copy its library into `runtime/<platform>/`:

| Platform | File | GPU acceleration |
| :--- | :--- | :--- |
| Windows | `onnxruntime.dll` (+ CUDA 12 / cuDNN 9 DLLs for NVIDIA) | CUDA, TensorRT, DirectML |
| Linux | `libonnxruntime.so` (+ CUDA libs on `LD_LIBRARY_PATH`) | CUDA, TensorRT |
| macOS | `libonnxruntime.dylib` | CoreML (built into macOS) |

**2. Models.** Place the ONNX checkpoints you want to use in `models/checkpoints/`. The registry in
[`models/manifest.json`](models/manifest.json) lists the supported files and their SHA-256 hashes:
face detectors (`scrfd_2.5g`, `yoloface_8n`, `det_10g`), recognizer (`arcface_w600k_r50`),
swappers (`hyperswap_1a_256`, `inswapper_128_fp16`), occlusion (`xseg_3`), parsers (`bisenet_resnet_34/18`),
landmarkers (`fan_68_5`, `2dfan4`), restorer (`gfpgan_1.4`) and the LivePortrait set.
Check each model's own licence before use.

**3. FFmpeg** (for video). Windows: run `scripts/install_ffmpeg.ps1`. Linux: `sudo apt install ffmpeg`.
macOS: `brew install ffmpeg`.

Then double-click the launcher, or run `swapface-cli check-hw` to see what was detected.

## Build from source

You need the [Rust stable toolchain](https://rustup.rs).

<details>
<summary><b>Windows</b></summary>

Install Visual Studio 2022 Build Tools with the C++ workload and Windows SDK, then:

```powershell
cargo build --release --workspace
.\target\release\open-swapface.exe
```
</details>

<details>
<summary><b>Linux (Debian / Ubuntu)</b></summary>

```bash
sudo apt-get install -y build-essential pkg-config clang libclang-dev \
  libgtk-3-dev libx11-dev libxkbcommon-dev libwayland-dev libudev-dev \
  libv4l-dev libfontconfig1-dev libssl-dev libasound2-dev
cargo build --release --workspace
./"Open Swapface.sh"
```
</details>

<details>
<summary><b>macOS</b></summary>

Install the Xcode command-line tools (`xcode-select --install`), then:

```bash
cargo build --release --workspace
./"Open Swapface.command"
```
</details>

Run the tests that need no GPU or models:

```bash
cargo test -p swapface-platform --lib
cargo test -p swapface-gui --bins
```

The full suite (`cargo test --workspace`) also runs end-to-end tests that need the models and FFmpeg.

## Command-line interface

```bash
# Detected CPU, RAM, GPU, VRAM, execution providers, FFmpeg encoders and cameras
swapface-cli check-hw

# Swap a face in a photo
swapface-cli swap-image --source face.png --target photo.png --output outputs/swapped.png

# Swap a face across a video
swapface-cli swap-video --source face.png --target clip.mp4 --output outputs/swapped.mp4

# Benchmarks: full pipeline, and per-frame engine timing as the Live tab sees it
swapface-cli bench --compare benchmarks/python_baseline.json --output benchmarks/rust_comparison.json
swapface-cli bench-live --help
```

## Performance profiles

| Profile | VRAM cap | Live FPS target | Detection | Face restorer | NVENC preset |
| :--- | :---: | :---: | :--- | :--- | :---: |
| **Cool & Quiet** (`eco`) | 2200 MiB | 20 | every 3rd frame | off | `p2` |
| **Balanced** (default) | 3072 MiB | 30 | every frame | on demand | `p4` |
| **Maximum Speed** (`turbo`) | 3276 MiB | 60 | every frame | on demand | `p1` |

## Benchmarks

Measured on an **RTX 3050 Laptop GPU (4 GB)**, Balanced profile, 720p 120-frame clips, against the
earlier Python implementation with the same models
([`benchmarks/rust_comparison.json`](benchmarks/rust_comparison.json)):

| Clip | Mode | Python FPS | Rust FPS | Speed-up | Peak VRAM |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `bench_720p.mp4` | Hyperreal (GFPGAN on) | 1.37 | **1.68** | **1.23×** | 2941 MiB |
| `bench_720p.mp4` | Fast (restorer off) | 2.19 | **2.64** | **1.21×** | 1681 MiB |
| `bench_720p_offset.ts` | Hyperreal (GFPGAN on) | 1.27 | **1.71** | **1.34×** | 2941 MiB |
| `bench_720p_offset.ts` | Fast (restorer off) | 1.99 | **2.64** | **1.33×** | 1681 MiB |

Every run produced 120/120 frames with intact AAC audio and stayed under the 3072 MiB budget.
Per-stage live timings from the GPU hot-path work are in [`benchmarks/phase2/`](benchmarks/phase2).

## Architecture

```mermaid
flowchart LR
    GUI["swapface-gui<br/><sub>egui desktop studio</sub>"] --> VIDEO
    CLI["swapface-cli<br/><sub>headless + benchmarks</sub>"] --> VIDEO
    VIDEO["swapface-video<br/><sub>decode → infer → encode<br/>photo, batch, live, GIF</sub>"] --> CORE
    CORE["swapface-core<br/><sub>model registry, VRAM budget,<br/>detect · swap · mask · blend</sub>"] --> ORT[("ONNX Runtime<br/>CUDA · TensorRT<br/>DirectML · CoreML")]
    VIDEO --> FF[("FFmpeg<br/>NVENC / libx264")]
    GUI & CLI & VIDEO & CORE --> PLAT["swapface-platform<br/><sub>runtime paths, cameras,<br/>tools, OS shell</sub>"]
```

| Crate | Responsibility |
| :--- | :--- |
| [`swapface-core`](crates/swapface-core) | Model registry with SHA-256 checks, VRAM budgeting, detection, tracking, landmarks, swapping, masking, colour matching, blending, LUTs, profiling. |
| [`swapface-video`](crates/swapface-video) | FFmpeg probe/decode/encode/mux, the overlapped three-stage video pipeline, photo and batch pipelines, live camera, GIF/WebP conversion. |
| [`swapface-gui`](crates/swapface-gui) | The desktop studio: Choose Face → Video / Photo / Live Camera / Saved → Style & Look, plus the full settings dialog. |
| [`swapface-cli`](crates/swapface-cli) | `check-hw`, `swap-image`, `swap-video`, `bench`, `bench-live`. |
| [`swapface-platform`](crates/swapface-platform) | Per-OS details: where ONNX Runtime and FFmpeg live, camera discovery, opening files and folders. |

## Configuration

Settings are saved to `outputs/settings.json` from the app. These environment variables override paths
and limits, which is handy for portable installs and CI:

| Variable | Purpose |
| :--- | :--- |
| `OPEN_SWAPFACE_ROOT` | Base folder for `models/`, `runtime/` and `outputs/` |
| `OPEN_SWAPFACE_MODELS_DIR` | Model folder |
| `OPEN_SWAPFACE_RUNTIME_DIR` | ONNX Runtime folder |
| `OPEN_SWAPFACE_OUTPUTS_DIR` | Output folder |
| `OPEN_SWAPFACE_FFMPEG`, `OPEN_SWAPFACE_FFPROBE` | Explicit FFmpeg / FFprobe executables |
| `OPEN_SWAPFACE_PROFILE` | `eco`, `balanced` or `turbo` |
| `OPEN_SWAPFACE_VRAM_CAP_MB` | Custom VRAM ceiling |
| `OPEN_SWAPFACE_ALLOW_UNVERIFIED` | Load models whose hash is not in the manifest |

## Responsible use

Face swapping can hurt people when it is used without their consent. By using Open Swapface you agree to:

- only use faces of people who have given you **clear permission**, or your own;
- **label** swapped media as altered when you share it;
- never use it for harassment, fraud, impersonation, non-consensual intimate imagery, or political
  disinformation, and follow the laws where you live.

The authors are not responsible for misuse.

## License

The application source code is released under the [MIT License](LICENSE). FFmpeg, ONNX Runtime,
GPU vendor libraries and the model checkpoints are separate works under their own licences; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
