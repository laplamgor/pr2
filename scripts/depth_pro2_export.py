#!/usr/bin/env python3
"""Generate real Depth Pro 2 H+ inverse-depth disparity maps for pr2.

Upgrades over the initial helper:
  - Uses true projective inverse-depth disparity (1.0 / depth_m), matching
    how real 3D camera parallax behaves across landscape + foreground.
  - Composites RGBA inputs over solid white before inference and applies
    kantai3d-depth-gen's 3x3 median + outward 5px silhouette edge bleed so
    POM / 3DGS rays never hit a 0-depth cliff around fine anime hair strands.
  - Supports single-image mode (called by pr2-app Studio's in-app button),
    2-layer BG+FG mode (reusing one loaded model instance), and legacy
    positional `.pr2` bundle export.

Output depth PNGs use Kantai3D-compatible 16-bit RG encoding:
  R = high byte, G = low byte, B = 0, higher value = closer to camera.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Optional

try:
    import cv2
    import numpy as np
    from PIL import Image, ImageOps
except ModuleNotFoundError as exc:
    missing = exc.name or "a required Python package"
    raise SystemExit(
        f"Missing Python module '{missing}' in {sys.executable}.\n"
        "Install the script dependencies into the project's .venv, e.g.:\n"
        "  python3 -m venv .venv\n"
        "  .venv/bin/python -m pip install -r scripts/requirements-depth.txt\n"
        "Or set PR2_PYTHON to a Python interpreter that has these packages installed."
    ) from exc

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
# MPS requires low <= high watermark ratio; PyTorch defaults low to 1.4, so
# lowering only the high watermark raises "invalid low watermark ratio 1.4".
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.80")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.60")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:False")
# ROCm/HIP (AMD GPUs) reads either HIP-specific or legacy CUDA allocator config.
os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:False")


def _configure_strict_vram_limit(device) -> tuple[Optional[float], Optional[float]]:
    """Cap CUDA allocation to free VRAM minus headroom so PyTorch fails fast instead of swapping."""
    import torch

    if device.type != "cuda":
        return None, None
    try:
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        headroom = 512 * 1024 * 1024  # Keep 512 MiB for OS/desktop/renderer
        usable = max(0, free_bytes - headroom)
        frac = max(0.10, min(0.88, usable / float(max(total_bytes, 1))))
        torch.cuda.set_per_process_memory_fraction(frac, device)
        free_gb = free_bytes / (1024.0 ** 3)
        total_gb = total_bytes / (1024.0 ** 3)
        print(
            f"[depth_pro_2] Strict VRAM cap: {frac * 100.0:.0f}% "
            f"({free_gb:.1f} GB free / {total_gb:.1f} GB total, swapping disabled)",
            flush=True,
        )
        return free_gb, total_gb
    except Exception:
        return None, None


def _is_oom_error(exc: BaseException) -> bool:
    name = type(exc).__name__
    msg = str(exc).lower()
    return (
        "OutOfMemoryError" in name
        or "out of memory" in msg
        or "mps backend out of memory" in msg
        or "memory fraction" in msg
    )


def _load_rgba_and_white_rgb(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    img = Image.open(path)
    ImageOps.exif_transpose(img, in_place=True)
    rgba = np.array(img.convert("RGBA"))
    alpha = rgba[..., 3]
    a = alpha[..., None].astype(np.float32) / 255.0
    rgb = (rgba[..., :3] * a + 255.0 * (1.0 - a)).astype(np.uint8)
    return rgba, rgb, alpha


def _foreground_edge_bleed(value: np.ndarray, alpha: np.ndarray, bleed: int = 5) -> np.ndarray:
    """Denoise edge depth & bleed foreground depth outward over transparent border."""
    v = value.astype(np.float32, copy=False)
    sprite = alpha > 24
    if not np.any(sprite) or np.all(sprite):
        return v

    h, w = alpha.shape
    d_out = cv2.distanceTransform((~sprite).astype(np.uint8), cv2.DIST_L2, 5)
    # 3x3 median denoise inside opaque region to suppress single-pixel hair spikes.
    v_u16 = np.clip(np.rint(v * 65535.0), 0, 65535).astype(np.uint16)
    med = cv2.medianBlur(v_u16, 3).astype(np.float32) / 65535.0
    out = np.where(sprite, med, 0.0)

    # Nearest foreground depth propagation outward across the bleed band.
    cur = out.copy()
    mask = sprite.copy()
    for _ in range(bleed):
        prev = cur
        prev_mask = mask
        best_val = prev.copy()
        best_mask = prev_mask.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                shifted_v = np.roll(np.roll(prev, dy, axis=0), dx, axis=1)
                shifted_m = np.roll(np.roll(prev_mask, dy, axis=0), dx, axis=1)
                take = (~best_mask) & shifted_m
                best_val = np.where(take, shifted_v, best_val)
                best_mask = best_mask | shifted_m
        cur = best_val
        mask = best_mask

    in_band = (~sprite) & (d_out <= float(bleed))
    out = np.where(in_band, cur, out)
    out[(~sprite) & (d_out > float(bleed))] = 0.0
    return out


def depth_to_disparity_norm(
    depth_m: np.ndarray,
    alpha: np.ndarray,
    min_d: float,
    max_d: float,
    is_foreground: bool,
    gamma: float = 0.85,
) -> np.ndarray:
    """Convert metric depth (smaller=closer) to normalized disparity in [min_d, max_d]."""
    sprite = alpha > 24 if np.any(alpha < 245) else np.ones(depth_m.shape, dtype=bool)
    finite = np.isfinite(depth_m) & (depth_m > 1e-4)
    valid = sprite & finite
    if not np.any(valid):
        return np.full(depth_m.shape, (min_d + max_d) * 0.5, dtype=np.float32)

    safe_depth = np.where(finite, np.maximum(depth_m, 1e-3), np.nanmax(depth_m[valid]))
    disp = 1.0 / safe_depth
    vals = disp[valid]
    lo, hi = (float(x) for x in np.percentile(vals, [0.5, 99.5]))
    span = max(hi - lo, 1e-6)
    norm = np.clip((disp - lo) / span, 0.0, 1.0)
    # Gentle gamma lifts mid-ground (town/bay) separation on wide landscapes.
    if gamma != 1.0:
        norm = np.power(norm, gamma)

    mapped = (min_d + norm * (max_d - min_d)).astype(np.float32)
    if is_foreground and np.any(alpha < 245):
        mapped = _foreground_edge_bleed(mapped, alpha, bleed=5)
    return np.clip(mapped, 0.0, 1.0)


def encode_rg16_bgr(norm_depth: np.ndarray) -> np.ndarray:
    v16 = np.rint(np.clip(norm_depth, 0.0, 1.0) * 65535.0).astype(np.uint16)
    r = (v16 >> 8).astype(np.uint8)
    g = (v16 & 0xFF).astype(np.uint8)
    b = np.zeros_like(r)
    return np.stack([b, g, r], axis=-1)


def _write_progress(progress_file: Optional[Path], pct: int, stage: str) -> None:
    if progress_file is None:
        return
    try:
        progress_file.parent.mkdir(parents=True, exist_ok=True)
        progress_file.write_text(f"{pct}|{stage}\n", encoding="utf-8")
    except OSError:
        pass


def _resolve_torch_device(requested: Optional[str], torch) -> "torch.device":
    """Pick inference device; on ROCm PyTorch exposes the AMD GPU as device 'cuda'."""
    want = (requested or os.environ.get("PR2_DEPTH_DEVICE") or "auto").strip().lower()
    if want not in ("auto", "cuda", "gpu", "cpu", "mps"):
        print(f"[depth_pro_2] Unknown device '{want}', falling back to auto", flush=True)
        want = "auto"

    if want in ("auto", "cuda", "gpu"):
        if torch.cuda.is_available():
            dev = torch.device("cuda")
            backend = "AMD ROCm/HIP" if getattr(torch.version, "hip", None) else "NVIDIA CUDA"
            props = torch.cuda.get_device_properties(dev)
            arch = getattr(props, "gcnArchName", None)
            label = f"{props.name}{' (' + str(arch) + ')' if arch else ''}"
            print(
                f"[depth_pro_2] GPU acceleration enabled via {backend}: {label} "
                f"(torch {torch.__version__}, hip {getattr(torch.version, 'hip', None) or 'n/a'})",
                flush=True,
            )
            return dev
        if want != "auto":
            print(
                "[depth_pro_2] WARNING: GPU device requested but torch.cuda.is_available() "
                f"is False (torch {torch.__version__}); falling back to CPU/MPS. "
                "For AMD GPUs install a ROCm build of PyTorch.",
                flush=True,
            )
    if want in ("auto", "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    print(f"[depth_pro_2] Using CPU inference (torch {torch.__version__})", flush=True)
    return torch.device("cpu")


def load_depth_pro2(
    model_name: str,
    progress_file: Optional[Path] = None,
    device_arg: Optional[str] = None,
):
    try:
        import torch
    except ModuleNotFoundError as exc:
        raise SystemExit(
            f"Missing 'torch' in {sys.executable}. Install PyTorch into .venv first:\n"
            "  .venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu\n"
            "  (For AMD GPUs use a ROCm index URL such as .../whl/rocm7.2; on CUDA GPUs use .../whl/cu128.)"
        ) from exc
    try:
        import depth_pro_2
    except ModuleNotFoundError as exc:
        raise SystemExit(
            f"Missing 'depth_pro_2' in {sys.executable}. Install Apple's official package:\n"
            "  .venv/bin/python -m pip install "
            '"git+https://github.com/apple-aiml-research/ml-depth-pro-2.git"'
        ) from exc

    device = _resolve_torch_device(device_arg, torch)
    vram_info = _configure_strict_vram_limit(device)
    _write_progress(progress_file, 15, f"Loading {model_name} on {device}...")
    print(f"[depth_pro_2] Loading {model_name} on {device}...", flush=True)
    model, transform = depth_pro_2.create_model_and_transforms(model_name, device=device)
    model.eval()
    _write_progress(progress_file, 35, f"Model {model_name} ready on {device}")
    return model, transform, device, vram_info


def infer_and_save(
    model,
    transform,
    device,
    input_path: Path,
    out_depth_path: Path,
    min_d: float,
    max_d: float,
    is_foreground: bool,
    gamma: float,
    viz_path: Optional[Path] = None,
    emit_fov: bool = False,
    max_size: int = 0,
) -> tuple[np.ndarray, Optional[float]]:
    import torch

    rgba, rgb, alpha = _load_rgba_and_white_rgb(input_path)
    src_h, src_w = rgb.shape[:2]
    infer_rgb = rgb
    infer_alpha = alpha
    if max_size > 0 and max(src_h, src_w) > max_size:
        scale = max_size / float(max(src_h, src_w))
        new_w = max(1, int(round(src_w * scale)))
        new_h = max(1, int(round(src_h * scale)))
        infer_rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
        infer_alpha = cv2.resize(alpha, (new_w, new_h), interpolation=cv2.INTER_AREA)
        print(
            f"[depth_pro_2] Downscaled {src_w}x{src_h} -> {new_w}x{new_h} for inference",
            flush=True,
        )

    if device.type == "cuda":
        torch.cuda.empty_cache()

    with torch.no_grad():
        pred = model.infer(transform(infer_rgb))
    depth_m = pred["depth"].float().cpu().numpy()

    fov_y_deg: Optional[float] = None
    f_px = pred.get("focallength_px")
    if f_px is not None:
        try:
            f_val = float(f_px.item() if hasattr(f_px, "item") else f_px)
            if math.isfinite(f_val) and f_val > 1.0:
                raw_fov = math.degrees(2.0 * math.atan((infer_rgb.shape[0] * 0.5) / f_val))
                fov_y_deg = max(16.0, min(82.0, raw_fov))
                if emit_fov:
                    print(f"FOV_Y_DEG={fov_y_deg:.2f}", flush=True)
        except Exception:
            fov_y_deg = None

    norm = depth_to_disparity_norm(
        depth_m=depth_m,
        alpha=infer_alpha,
        min_d=min_d,
        max_d=max_d,
        is_foreground=is_foreground,
        gamma=gamma,
    )
    out_depth_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_depth_path), encode_rg16_bgr(norm))

    if viz_path is not None:
        viz_path.parent.mkdir(parents=True, exist_ok=True)
        gray = np.clip(np.rint(norm * 255.0), 0, 255).astype(np.uint8)
        cv2.imwrite(str(viz_path), gray)

    print(
        f"[depth_pro_2] Saved {out_depth_path} ({infer_rgb.shape[1]}x{infer_rgb.shape[0]}, "
        f"disparity [{min_d:.2f}, {max_d:.2f}]"
        f"{f', fov_y={fov_y_deg:.1f}°' if fov_y_deg is not None else ''})",
        flush=True,
    )
    return rgba, fov_y_deg


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Depth Pro 2 H+ 16-bit RG depth maps")
    parser.add_argument("positional_input", nargs="?", type=Path, help="Optional legacy input image")
    parser.add_argument("positional_out", nargs="?", type=Path, help="Optional legacy output .pr2 dir")
    parser.add_argument("--input", type=Path, help="Single-image input path")
    parser.add_argument("--out-depth", type=Path, help="Single-image output RG16 depth PNG path")
    parser.add_argument("--foreground", action="store_true", help="Apply foreground RGBA edge bleed")
    parser.add_argument("--bg", type=Path, help="2-layer background color image")
    parser.add_argument("--fg", type=Path, help="2-layer foreground RGBA character image")
    parser.add_argument("--out-dir", type=Path, help="2-layer output directory")
    parser.add_argument("--viz-dir", type=Path, help="Optional directory for grayscale preview PNGs")
    parser.add_argument("--model", default="depthpro2-h", help="Depth Pro 2 model preset")
    parser.add_argument(
        "--max-size",
        type=int,
        default=0,
        help="Optional max long-edge pixels for inference (0 = full resolution)",
    )
    parser.add_argument("--progress-file", type=Path, help="Optional file receiving '<pct>|<stage>' updates")
    parser.add_argument("--download-only", action="store_true", help="Download/verify model weights and exit")
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "gpu", "cpu", "mps"],
        default=None,
        help="Inference device ('cuda'/'gpu' uses ROCm for AMD or CUDA for NVIDIA; also PR2_DEPTH_DEVICE)",
    )
    args = parser.parse_args()

    _write_progress(args.progress_file, 5, f"Initializing Python & {args.model}...")
    vram_info: tuple[Optional[float], Optional[float]] = (None, None)
    try:
        model, transform, device, vram_info = load_depth_pro2(args.model, args.progress_file, args.device)

        if args.download_only:
            _write_progress(args.progress_file, 100, f"Downloaded {args.model}")
            print(f"[depth_pro_2] Model {args.model} ready.", flush=True)
            return

        if args.bg and args.fg and args.out_dir:
            viz_bg = args.viz_dir / "bg_depth_viz.png" if args.viz_dir else None
            viz_fg = args.viz_dir / "fg_depth_viz.png" if args.viz_dir else None
            _write_progress(args.progress_file, 45, "Estimating background depth...")
            infer_and_save(
                model, transform, device,
                args.bg, args.out_dir / "bg_depth.png",
                min_d=0.04, max_d=0.72, is_foreground=False, gamma=0.80, viz_path=viz_bg, emit_fov=True,
                max_size=args.max_size,
            )
            _write_progress(args.progress_file, 75, "Estimating foreground character depth...")
            infer_and_save(
                model, transform, device,
                args.fg, args.out_dir / "fg_depth.png",
                min_d=0.75, max_d=0.97, is_foreground=True, gamma=1.0, viz_path=viz_fg, emit_fov=False,
                max_size=args.max_size,
            )
            _write_progress(args.progress_file, 100, "Complete")
            return

        if args.input and args.out_depth:
            viz = args.viz_dir / f"{args.out_depth.stem}_viz.png" if args.viz_dir else None
            _write_progress(args.progress_file, 50, "Estimating image depth...")
            infer_and_save(
                model, transform, device,
                args.input, args.out_depth,
                min_d=0.04, max_d=0.96, is_foreground=args.foreground, gamma=0.85, viz_path=viz, emit_fov=True,
                max_size=args.max_size,
            )
            _write_progress(args.progress_file, 100, "Complete")
            return

        if args.positional_input and args.positional_out:
            out_dir = args.positional_out
            out_dir.mkdir(parents=True, exist_ok=True)
            rgba, fov_y_deg = infer_and_save(
                model, transform, device,
                args.positional_input, out_dir / "depth.png",
                min_d=0.04, max_d=0.96, is_foreground=True, gamma=0.85, emit_fov=True,
                max_size=args.max_size,
            )
            Image.fromarray(rgba, mode="RGBA").save(out_dir / "color.png")
            manifest = {
                "name": args.positional_input.stem,
                "layers": [
                    {
                        "name": "Layer 0",
                        "color_path": "color.png",
                        "depth_path": "depth.png",
                        "encoding": "kantai_rg16",
                        "is_foreground": bool(np.any(rgba[..., 3] < 250)),
                        "depth_scale": 1.0,
                        "z_offset": 0.0,
                    }
                ],
                "params": {
                    "tech": "mip_splat",
                    "projection": "perspective",
                    "infill": "diffusion",
                    "display_mode": "color",
                    "strength": 0.055,
                    "focus": 0.50,
                    "zoom": 1.0,
                    "splat_scale": 1.0,
                    "fov_deg": round(fov_y_deg, 2) if fov_y_deg is not None else 38.0,
                    "dof_strength": 0.35,
                    "breathing": 0.15,
                    "target_fps": 30,
                },
            }
            (out_dir / "scene.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            print(f"[depth_pro_2] Exported .pr2 scene bundle to {out_dir}", flush=True)
            return
    except Exception as exc:
        if _is_oom_error(exc):
            free_gb, total_gb = vram_info
            if free_gb is not None and total_gb is not None:
                mem_detail = f" ({free_gb:.1f} GB free / {total_gb:.1f} GB total)"
            else:
                mem_detail = ""
            user_msg = (
                f"Not enough GPU VRAM for {args.model}{mem_detail}. "
                "VRAM swapping is disabled to keep your system responsive. "
                "Switch to a smaller Depth Pro 2 weight in Settings or open a lower image resolution."
            )
            _write_progress(args.progress_file, 0, "Out of GPU VRAM")
            print(f"PR2_USER_ERROR: {user_msg}", file=sys.stderr, flush=True)
            sys.exit(2)
        raise

    parser.error("Provide --input/--out-depth, --bg/--fg/--out-dir, or positional input output_dir")


if __name__ == "__main__":
    main()
