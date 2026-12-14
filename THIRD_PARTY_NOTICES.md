# Third-Party Notices & License Separation

Open Swapface strictly separates its clean-room application source code from external CLI media tools and user-supplied neural network model checkpoints.

---

## 1. Open Swapface Application Source Code (MIT License)

All original source code authored in this repository under:

- `backend/app/`
- `backend/tests/`
- `frontend/`
- `electron/`
- `scripts/`
- `models/manifest.json` and procedural LUTs in `models/luts/*.cube`

is licensed under the **MIT License** (see [LICENSE](./LICENSE)).

---

## 2. Open-Source Runtime Dependencies

### Python Backend (`backend/requirements.txt`)
- **FastAPI** — MIT License
- **Uvicorn** (`uvicorn[standard]`) — BSD-3-Clause License
- **WebSockets** — BSD-3-Clause License
- **Pydantic** — MIT License
- **ONNX Runtime (`onnxruntime-gpu` + `onnxruntime.transformers.float16`)** — MIT License
- **NVIDIA CUDA / cuDNN Redistributable Runtime Wheels** — Subject to the NVIDIA Software License Agreement / CUDA EULA (installed via PyPI runtime wheels; not redistributed as repository source)
- **ONNX** — Apache-2.0 License
- **OpenCV (`opencv-python-headless`)** — Apache-2.0 License
- **NumPy** — BSD-3-Clause License
- **Pillow** — Historical Permission Notice and Disclaimer (HPND) / MIT-CMU
- **pyvirtualcam** — GPL-2.0 License
- **psutil** — BSD-3-Clause License
- **nvidia-ml-py** — BSD-3-Clause License
- **python-multipart** — Apache-2.0 License
- **pytest** / **httpx** — MIT / BSD-3-Clause Licenses

### Desktop & Frontend (`frontend/package.json`, `electron/package.json`)
- **Electron** — MIT License (bundles Chromium, V8, and Node.js under their respective BSD/MIT/Apache open-source licenses)
- **React & React DOM** — MIT License
- **Vite** — MIT License
- **TypeScript** — Apache-2.0 License
- **Lucide Icons (`lucide-react`)** — ISC License

---

## 3. Standalone Out-of-Process Media Tools

- **FFmpeg / FFprobe (`scripts/ffmpeg/bin/ffmpeg.exe`, `ffprobe.exe`)**:
  Installed locally by `scripts/install_ffmpeg.ps1` using official **Gyan.FFmpeg full_build** releases, which are licensed under the **GNU General Public License v3.0 (GPL-3.0)**.
  Open Swapface invokes `ffmpeg.exe` and `ffprobe.exe` strictly out-of-process as standalone CLI executables (`subprocess`) and does not statically or dynamically link FFmpeg libraries into MIT-licensed application modules. See `scripts/ffmpeg/LICENSE` after installation.
- **Virtual Camera Drivers (User-Installed)**:
  - **OBS Studio Virtual Camera** (OBS Studio 28+) — GPL-2.0 License
  - **Unity Capture** — MIT License

---

## 4. User-Supplied / Optionally Downloaded Open Research Checkpoints (`models/checkpoints/`)

**IMPORTANT:** No pretrained neural network weights or model checkpoints are bundled in this repository or downloaded automatically by the application runtime. Any `.onnx` files placed in `models/checkpoints/` (manually or via the explicit `scripts/download_models.py` CLI) are **NOT covered by the MIT License** and remain governed exclusively by their respective upstream authors' licenses:

| Role | Supported ONNX Filenames | Upstream Project & License / Research Terms |
| :--- | :--- | :--- |
| **Face Detector** | `scrfd_2.5g.onnx`, `det_10g.onnx` | **InsightFace SCRFD** — Released for **non-commercial research / academic use** by InsightFace/DeepInsight (commercial use requires separate authorization from InsightFace). |
| **Face Detector (Alt)** | `yoloface_8n.onnx` | **YOLOv8-Face / Ultralytics** — Subject to upstream **AGPL-3.0** (or commercial enterprise license from Ultralytics) and face-detection training dataset terms. |
| **Face Recognizer** | `arcface_w600k_r50.onnx` (`w600k_r50.onnx`) | **InsightFace ArcFace (WebFace600K ResNet50)** — Released for **non-commercial research use only** under InsightFace / WebFace600K terms. |
| **Face Swapper (128px)** | `inswapper_128_fp16.onnx` | **InsightFace `inswapper_128`** — Released for **non-commercial research / evaluation use only** by InsightFace. |
| **Face Swapper (256px)** | `hyperswap_1a_256.onnx` | **FaceFusion HyperSwap 256** — Subject to upstream **HyperSwap / FaceFusion model release license & research terms**. |
| **Occlusion Masking** | `xseg_3.onnx` | **XSeg (DeepFaceLab / FaceFusion ONNX export)** — **GPL-3.0** / upstream XSeg model terms. |
| **Semantic Parsing** | `bisenet_resnet_34.onnx`, `bisenet_resnet_18.onnx` | **BiSeNet (Face Parsing)** — **MIT License** for BiSeNet code; pretrained weights trained on **CelebAMask-HQ** carry CelebAMask-HQ's **non-commercial research agreement**. |
| **68-Point Landmarker** | `fan_68_5.onnx`, `2dfan4.onnx` | **face-alignment / 2D-FAN** — **BSD-3-Clause** code license; pretrained weights carry upstream research/academic terms. |
| **Portrait Animation & Expression Mimic** | `live_portrait_feature_extractor.onnx`, `live_portrait_motion_extractor.onnx`, `live_portrait_generator.onnx`, `live_portrait_stitcher.onnx`, `live_portrait_eye_retargeter.onnx`, `live_portrait_lip_retargeter.onnx` | **LivePortrait (Kuaishou / FaceFusion ONNX exports)** — Released under the **MIT License** (subject to upstream LivePortrait model weights & responsible-use guidelines). |
| **Face Restorer** | `gfpgan_1.4.onnx` | **Tencent ARC GFPGAN v1.4** — **Apache-2.0 License** for GFPGAN code and model release (note upstream FaceXLib / FFHQ dataset terms where applicable). |

Open Swapface verifies local checkpoint integrity completely offline via SHA-256 checksums and ONNX tensor-signature inspection against `models/manifest.json`, and surfaces per-model license notices inside the UI Model Manager. Users are solely responsible for ensuring they have the legal right to download and use any checkpoint placed in `models/checkpoints/`.
