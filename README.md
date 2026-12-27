# pr²

Native, low-resource cross-platform anime dynamic wallpaper & 3DGS viewer — the desktop successor to [PRPR](https://github.com/laplamgor/PRPR).

Built in Rust with `wgpu` (Metal on Apple Silicon macOS, DirectX 12 on Windows 11 24H2+, Vulkan on Linux) and `iced` — no Electron, WebView, or Qt.

## Features

- **Hybrid `Mesh+GS` & Compute-Projected 3DGS** — adaptive high-resolution textured surface mesh with 2×2 cliff subdivision for smooth regions + compute-projected 3D Gaussian Splatting (`EWA` / `2DGS`) for depth cliffs and disocclusion infill (`Diffusion` / `Telea` / `Dream` / `AI`).
- **AI / Neural Inpainting Backfill** — optional LaMa or MI-GAN background plate generated locally via OpenCV DNN and rendered behind untouched original layers only in `AI` infill mode, with in-app model download/switch/delete/cleanup.
- **Depth-Aware Screen-Space DoF** — smooth bokeh around the active Focus Plane using the hardware `Depth32Float` buffer.
- **Responsive Parallax & Free 3D Viewer** — zero-lag critically-damped cursor tracking with gentle pendulum afterswing, click-to-pivot `(x, y, z)`, Perspective/Orthographic toggle, and Free 3D orbit/pan/fly (`WASD`/`QE`).
- **Low-Power Desktop Wallpaper Daemon (`pr2-daemon`)** — sits above the static wallpaper and below desktop icons; defaults to hardware max refresh rate (`Auto`), supports uncapped `Max` benchmarking, respects Low Power Mode, and drops to 0% GPU burn when settled.
- **Multi-Source Image Browser** — pluggable connectors for Yande.re, Konachan, Danbooru, and the Bing Wallpaper Archive (country-edition selector, year-month archive tags). Search, tag suggestions, sorting, and rating controls are shown only for sources that actually support them; favorites, browse history, and wallpaper history snapshots work across all sources.
- **Optional Depth Pro 2 Integration** — BYOM in-app Depth Pro 2 export with automatic vertical FOV estimation and progress HUD.
- **Local Image Import** — import individual files (`Ctrl+O` / "Import Image", multi-select supported) or whole folders ("Folder") into Studio. Supports PNG, JPEG, WebP, BMP, GIF (first frame), TIFF, ICO, and TGA. Thumbnails appear in the `DEPTH & SCENE` panel (or use `←`/`→` to cycle); click "Set Wallpaper" to apply immediately, or "Generate Depth Pro 2" to create real 3D parallax depth first.

## Build & Run

```bash
# Run Studio app
cargo run --release -p pr2-app

# Run desktop wallpaper daemon directly
cargo run --release -p pr2-daemon

# Headless GPU verification & benchmarks
cargo run --release -p pr2-daemon -- --verify-gpu
```

### Linux: KDE Plasma 6 Support

`pr2-daemon` and `pr2-app` support KDE Plasma 6 on Wayland (recommended, tested on Plasma 6.8 / KWin) and X11.

How it works on Plasma:
- **Wallpaper surface (Wayland):** creates a `zwlr_layer_shell_v1` surface on the Background layer with an empty input region, so desktop clicks, selection, and right-click context menus pass through to Plasma.
- **Transparent desktop window:** installs a tiny transparent Plasma wallpaper package (`io.github.laplamgor.pr2`) into `~/.local/share/plasma/wallpapers/` and switches Plasma desktops to it via D-Bus so Plasma's icons and widgets stay visible and interactive above the live wallpaper.
- **KWin stacking & telemetry:** loads a temporary KWin script to keep Plasma's desktop window stacked directly above pr2's surface and to report cursor position and fullscreen-app state (used for parallax and automatic power saving). On native Plasma Wayland sessions pr2 does not fall back to an XWayland root window.

Build dependencies (distribution package names vary):
- Rust toolchain (2024 edition)
- `libwayland` / Wayland client headers (`wayland-client` with `system` feature)
- `libx11` (`x11` crate)
- Vulkan loader and GPU driver (e.g. `vulkan-icd-loader` + Mesa/RADV or NVIDIA driver)
- `dbus` / session bus (Plasma shell and KWin D-Bus interfaces)

Usage & recovery:
```bash
# Run the wallpaper daemon on KDE Plasma
cargo run --release -p pr2-daemon

# Optional: pin a specific Wayland output (default: primary output)
PR2_WAYLAND_OUTPUT=DP-1 cargo run --release -p pr2-daemon

# Restore the previous Plasma wallpaper manually at any time
cargo run --release -p pr2-daemon -- --restore-wallpaper
```

Clean exit (Ctrl+C / `SIGINT` / `SIGTERM` / IPC `shutdown`) automatically unloads the KWin script and restores your previous Plasma wallpaper. If the daemon is killed forcefully (`SIGKILL`), the KWin script detects the daemon's exit and unloads itself within ~1s; run `pr2-daemon --restore-wallpaper` to restore the previous Plasma wallpaper. On the next normal start, pr2 also recovers any desktops left on its transparent plugin.

Current limitations on Linux:
- The live wallpaper layer surface is rendered on the primary output (or `PR2_WAYLAND_OUTPUT`), while Plasma's wallpaper switch applies per Plasma desktop. Multi-monitor per-display surfaces are not yet implemented.
- GNOME or non-layer-shell compositors are not targeted by this backend.

### Optional: Depth Pro 2

To enable in-app depth generation, set up a Python venv at `.venv` (in the repository root) with OpenCV, PyTorch, and Apple's official Depth Pro 2 package (`depth_pro_2`, installed from GitHub — `ml-depth-pro-2` is not on PyPI):

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r scripts/requirements-depth.txt

# Pick ONE PyTorch flavor (install torch + torchvision together so versions match):
#   AMD GPU (ROCm 7.2, verified on RDNA 4 / RX 9070 XT gfx1201, no system ROCm toolkit needed):
#   (triton-rocm~=3.8.0 is resolved from the same PyTorch index automatically)
.venv/bin/python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/rocm7.2
#   CPU-only fallback (any machine):
#   .venv/bin/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
#   NVIDIA GPU: use the matching cuXXX index from https://pytorch.org/get-started/locally/

.venv/bin/python -m pip install "git+https://github.com/apple-aiml-research/ml-depth-pro-2.git"
```

If PyPI is slow from your network (e.g. in mainland China), append `-i https://pypi.tuna.tsinghua.edu.cn/simple` to `pip install` commands (install PyTorch + torchvision from the `download.pytorch.org/whl/...` index with `--extra-index-url https://pypi.tuna.tsinghua.edu.cn/simple` so ROCm/CUDA wheels come from PyTorch and small dependencies from the mirror).

AMD GPU acceleration notes (Depth Pro 2):
- `pr2-daemon` rendering itself already uses the AMD GPU via Vulkan (`wgpu`).
- For Depth Pro 2, a ROCm build of PyTorch exposes the AMD GPU through PyTorch's `cuda` device type. The script automatically detects ROCm/HIP (`torch.version.hip`), logs the detected AMD GPU and `gcnArchName` (e.g. `gfx1201`), applies a conservative VRAM fraction cap to leave headroom for the desktop, and runs model inference in `bfloat16` on the GPU.
- Requires kernel `amdgpu` driver with `/dev/kfd` access (world-rw on most distributions; no `rocminfo` or `/opt/rocm` install needed because ROCm user-space libraries ship inside the wheels).
- Force a specific compute device with `PR2_DEPTH_DEVICE=cpu|cuda` (or pass `--device cpu|cuda` when running the script manually).

`pr2-app` automatically uses `.venv/bin/python` (or `.venv\Scripts\python.exe` on Windows) when it finds it; you can also override the interpreter with the `PR2_PYTHON` environment variable. Model weights are downloaded locally by the user on first run (under `~/.cache/torch/hub/checkpoints/` and the Hugging Face cache).

### Optional: AI Inpainting (LaMa / MI-GAN)

AI infill uses the same `.venv` with `opencv-python`, `numpy`, and `Pillow`. Models are downloaded on demand from Model Settings into `~/.cache/torch/hub/checkpoints/` (`inpaint-lama-fp32.onnx`, Apache-2.0; `inpaint-migan-v2.onnx`, MIT) and run on CPU via OpenCV DNN.

## License

`pr²` source code is licensed under the [MIT License](LICENSE).

Apple **Depth Pro 2** model weights are **not** included in this repository; if you download them locally, they remain governed by Apple's separate research-only `LICENSE_MODEL`. Optional inpainting weights (LaMa under Apache-2.0, MI-GAN under MIT) are also downloaded locally by the user. Generated demo assets under `assets/demo/` are gitignored for the same reason.
