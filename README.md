# pr²

Native, low-resource cross-platform anime dynamic wallpaper & 3DGS viewer — the desktop successor to [PRPR](https://github.com/laplamgor/PRPR).

Built in Rust with `wgpu` (Metal on Apple Silicon macOS, DirectX 12 on Windows 11 24H2+) and `iced` — no Electron, WebView, or Qt.

## Features

- **Hybrid `Mesh+GS` & Compute-Projected 3DGS** — adaptive high-resolution textured surface mesh with 2×2 cliff subdivision for smooth regions + compute-projected 3D Gaussian Splatting (`EWA` / `2DGS`) for depth cliffs and disocclusion infill (`Diffusion` / `Telea` / `Dream` / `AI`).
- **AI / Neural Inpainting Backfill** — optional LaMa or MI-GAN background plate generated locally via OpenCV DNN and rendered behind untouched original layers only in `AI` infill mode, with in-app model download/switch/delete/cleanup.
- **Depth-Aware Screen-Space DoF** — smooth bokeh around the active Focus Plane using the hardware `Depth32Float` buffer.
- **Responsive Parallax & Free 3D Viewer** — zero-lag critically-damped cursor tracking with gentle pendulum afterswing, click-to-pivot `(x, y, z)`, Perspective/Orthographic toggle, and Free 3D orbit/pan/fly (`WASD`/`QE`).
- **Low-Power Desktop Wallpaper Daemon (`pr2-daemon`)** — sits above the static wallpaper and below desktop icons; defaults to hardware max refresh rate (`Auto`), supports uncapped `Max` benchmarking, respects Low Power Mode, and drops to 0% GPU burn when settled.
- **Multi-Source Image Browser** — pluggable connectors for Yande.re, Konachan, Danbooru, and the Bing Wallpaper Archive (country-edition selector, year-month archive tags). Search, tag suggestions, sorting, and rating controls are shown only for sources that actually support them; favorites, browse history, and wallpaper history snapshots work across all sources.
- **Optional Depth Pro 2 Integration** — BYOM in-app Depth Pro 2 export with automatic vertical FOV estimation and progress HUD.

## Build & Run

```bash
# Run Studio app
cargo run --release -p pr2-app

# Run desktop wallpaper daemon directly
cargo run --release -p pr2-daemon

# Headless GPU verification & benchmarks
cargo run --release -p pr2-daemon -- --verify-gpu
```

### Optional: Depth Pro 2

To enable in-app depth generation, set up a Python venv at `.venv` with PyTorch and `ml-depth-pro-2` (weights are downloaded locally by the user into `~/.cache/torch/hub/checkpoints/`).

### Optional: AI Inpainting (LaMa / MI-GAN)

AI infill uses the same `.venv` with `opencv-python`, `numpy`, and `Pillow`. Models are downloaded on demand from Model Settings into `~/.cache/torch/hub/checkpoints/` (`inpaint-lama-fp32.onnx`, Apache-2.0; `inpaint-migan-v2.onnx`, MIT) and run on CPU via OpenCV DNN.

## License

`pr²` source code is licensed under the [MIT License](LICENSE).

Apple **Depth Pro 2** model weights are **not** included in this repository; if you download them locally, they remain governed by Apple's separate research-only `LICENSE_MODEL`. Optional inpainting weights (LaMa under Apache-2.0, MI-GAN under MIT) are also downloaded locally by the user. Generated demo assets under `assets/demo/` are gitignored for the same reason.
