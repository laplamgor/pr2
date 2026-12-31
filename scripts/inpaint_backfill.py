#!/usr/bin/env python3
"""Generate an AI-inpainted background backfill plate for pr2.

The renderer keeps the original layer untouched in front and uses the generated
plate (color + depth) as a hidden background layer behind it. When combined
with a 3DGS infill mode (Diffusion / Telea / Dream), the 3DGS infill runs on
this backfill plate while the front layer stays clean.

Supported presets:
  - realvisxl-inpaint : OzzyGT/RealVisXL_V4.0_inpainting (diffusers SDXL, ungated, ~6.5 GB)
  - sdxl-inpaint      : diffusers/stable-diffusion-xl-1.0-inpainting-0.1 (diffusers SDXL, ungated, ~6.5 GB)
  - flux-fill         : black-forest-labs/FLUX.1-Fill-dev (diffusers FLUX Fill, gated HF token, ~24 GB)
  - lama-512          : LaMa (big-lama) ONNX fp32, fast fallback (~198 MB)
  - migan-512         : MI-GAN ONNX pipeline, compact mobile inpainting (~28 MB)
"""

from __future__ import annotations

import argparse
import collections
import os
import urllib.request
from pathlib import Path
from typing import Optional

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.80")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.60")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:False")

import cv2
import numpy as np
from PIL import Image, ImageOps


MODELS = {
    "realvisxl-inpaint": {
        "label": "RealVisXL Inpaint",
        "backend": "sdxl",
        "repo_id": "OzzyGT/RealVisXL_V4.0_inpainting",
        "variant": "fp16",
        "approx_bytes": 6_900_000_000,
    },
    "sdxl-inpaint": {
        "label": "SDXL Inpaint",
        "backend": "sdxl",
        "repo_id": "diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
        "variant": "fp16",
        "approx_bytes": 6_900_000_000,
    },
    "flux-fill": {
        "label": "FLUX.1 Fill [dev]",
        "backend": "flux",
        "repo_id": "black-forest-labs/FLUX.1-Fill-dev",
        "variant": None,
        "approx_bytes": 24_000_000_000,
    },
    "lama-512": {
        "label": "LaMa 512",
        "backend": "onnx",
        "filename": "inpaint-lama-fp32.onnx",
        "url": "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx",
        "approx_bytes": 208_044_816,
    },
    "migan-512": {
        "label": "MI-GAN 512",
        "backend": "onnx",
        "filename": "inpaint-migan-v2.onnx",
        "url": "https://huggingface.co/andraniksargsyan/migan/resolve/main/migan_pipeline_v2.onnx",
        "approx_bytes": 29_500_000,
    },
}

DEFAULT_BG_PROMPT = (
    "clean seamless background continuation, natural consistent lighting, "
    "matching texture and depth, empty background, photorealistic, high quality"
)
DEFAULT_NEG_PROMPT = (
    "person, character, face, hair, body, clothing, foreground object, "
    "silhouette, outline, ghosting, smear, blurry, distorted, artifact, text, watermark"
)


def checkpoints_dir() -> Path:
    home = os.environ.get("HOME") or os.environ.get("USERPROFILE") or os.path.expanduser("~")
    return Path(home) / ".cache" / "torch" / "hub" / "checkpoints"


def write_progress(progress_file: Optional[Path], pct: int, stage: str) -> None:
    if progress_file is None:
        return
    try:
        progress_file.parent.mkdir(parents=True, exist_ok=True)
        progress_file.write_text(f"{pct}|{stage}\n", encoding="utf-8")
    except OSError:
        pass


def download_onnx_model(model_id: str, progress_file: Optional[Path]) -> Path:
    spec = MODELS[model_id]
    dest = checkpoints_dir() / spec["filename"]
    if dest.is_file() and dest.stat().st_size > 1024 * 1024:
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(
        spec["url"],
        headers={"User-Agent": "pr2-desktop/0.1"},
    )
    write_progress(progress_file, 5, f"Downloading {spec['label']}...")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            total = int(resp.headers.get("Content-Length", "0")) or spec["approx_bytes"]
            done = 0
            last_pct = -1
            with open(tmp, "wb") as fh:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    fh.write(chunk)
                    done += len(chunk)
                    pct = min(95, int(done * 90 / max(total, 1)) + 5)
                    if pct != last_pct:
                        last_pct = pct
                        write_progress(
                            progress_file,
                            pct,
                            f"Downloading {spec['label']}... {done / 1048576:.0f}/{total / 1048576:.0f} MB",
                        )
        os.replace(tmp, dest)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    write_progress(progress_file, 95, f"Downloaded {spec['label']}")
    return dest


def _handle_hf_error(model_id: str, exc: BaseException) -> RuntimeError:
    spec = MODELS[model_id]
    msg = str(exc)
    if any(tok in msg for tok in ("401", "403", "GatedRepo", "gated", "Unauthorized")):
        return RuntimeError(
            f"{spec['label']} ({spec['repo_id']}) is gated on Hugging Face. "
            f"Accept the license at https://huggingface.co/{spec['repo_id']} and "
            "run `hf auth login` (or set HF_TOKEN) before downloading."
        )
    return RuntimeError(f"Failed to load {spec['label']}: {exc}")


def download_hf_model(model_id: str, progress_file: Optional[Path]) -> str:
    from huggingface_hub import snapshot_download

    spec = MODELS[model_id]
    repo_id = spec["repo_id"]
    write_progress(progress_file, 10, f"Downloading {spec['label']} (Hugging Face)...")
    try:
        allow_patterns = None
        if spec["backend"] == "sdxl":
            # Keep only fp16 safetensors + configs to avoid downloading duplicate fp32/bin weights.
            allow_patterns = [
                "model_index.json",
                "*.json",
                "*.txt",
                "**/config.json",
                "**/*.fp16.safetensors",
            ]
        path = snapshot_download(
            repo_id=repo_id,
            allow_patterns=allow_patterns,
        )
    except Exception as exc:
        raise _handle_hf_error(model_id, exc) from exc
    write_progress(progress_file, 95, f"Downloaded {spec['label']}")
    return path


def decode_rg16_depth(path: Path) -> np.ndarray:
    arr = np.array(Image.open(path).convert("RGBA"))
    v16 = arr[..., 0].astype(np.float32) * 256.0 + arr[..., 1].astype(np.float32)
    return v16 / 65535.0


def encode_rg16_depth(depth: np.ndarray) -> np.ndarray:
    v16 = np.clip(np.rint(np.clip(depth, 0.0, 1.0) * 65535.0), 0, 65535).astype(np.uint16)
    r = (v16 >> 8).astype(np.uint8)
    g = (v16 & 0xFF).astype(np.uint8)
    b = np.zeros_like(r)
    a = np.full_like(r, 255)
    return np.stack([r, g, b, a], axis=-1)


def build_occlusion_mask(
    rgba: np.ndarray,
    depth: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (full-res binary mask [255 = hole], smooth background depth map full-res).

    Uses depth-bounded geodesic region growing from foreground-side cliff edges
    so the ENTIRE occluding foreground silhouette is masked out (preventing the
    "thin border looks fine, interior looks weird" artifact where inpainting
    models smear foreground pixels into the background), then reconstructs a
    smooth cliff-free background depth map via Telea inpainting.
    """
    h, w = depth.shape
    max_side = 512.0
    scale = min(1.0, max_side / float(max(h, w)))
    gw = max(16, int(round(w * scale)))
    gh = max(16, int(round(h * scale)))

    # 3x3 median smooth suppresses single-pixel depth noise before cliff detection.
    d_u16 = np.clip(np.rint(np.clip(depth, 0.0, 1.0) * 65535.0), 0, 65535).astype(np.uint16)
    d_med = cv2.medianBlur(d_u16, 3).astype(np.float32) / 65535.0
    depth_small = cv2.resize(d_med, (gw, gh), interpolation=cv2.INTER_AREA)
    alpha_small = cv2.resize(rgba[..., 3], (gw, gh), interpolation=cv2.INTER_AREA)

    # Detect foreground-side cliff edge seeds and record local background depth.
    r = 3
    kernel_seed = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    local_min = cv2.erode(depth_small, kernel_seed, borderType=cv2.BORDER_REPLICATE)
    cliff_seed = (depth_small - local_min > 0.045) | (alpha_small < 8)

    # Depth-bounded geodesic BFS inward from cliff seeds into foreground occluders.
    max_inward = max(24, int(round(0.22 * max(gw, gh))))
    hole_small = np.zeros((gh, gw), dtype=bool)
    dist = np.full((gh, gw), -1, dtype=np.int32)
    seed_bg = np.full((gh, gw), 1.0, dtype=np.float32)

    ys, xs = np.nonzero(cliff_seed)
    queue: collections.deque[tuple[int, int]] = collections.deque()
    for y, x in zip(ys.tolist(), xs.tolist()):
        hole_small[y, x] = True
        dist[y, x] = 0
        seed_bg[y, x] = local_min[y, x]
        queue.append((y, x))

    # 4-connected growth keeps the region tightly bounded by depth edges.
    while queue:
        y, x = queue.popleft()
        nd = dist[y, x] + 1
        if nd > max_inward:
            continue
        dp = float(depth_small[y, x])
        bg_p = float(seed_bg[y, x])
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if ny < 0 or ny >= gh or nx < 0 or nx >= gw:
                continue
            if hole_small[ny, nx]:
                continue
            dq = float(depth_small[ny, nx])
            # Grow only into pixels clearly closer than the local background
            # and smoothly connected to the foreground surface (stops at ground).
            if dq > bg_p + 0.038 and abs(dq - dp) < 0.045:
                hole_small[ny, nx] = True
                dist[ny, nx] = nd
                seed_bg[ny, nx] = bg_p
                queue.append((ny, nx))

    mask_u8 = (hole_small.astype(np.uint8) * 255)
    if np.any(hole_small):
        # Close tiny unmasked islands inside foreground silhouettes.
        close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, close_k)
        # Remove small unmasked islands completely enclosed by the mask (e.g.
        # flat spots on a character's chest) so Telea depth inpaint never
        # propagates a foreground depth spike into the background plate.
        unmasked = (mask_u8 == 0).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(unmasked, connectivity=4)
        min_keep_area = max(16, int(0.01 * gw * gh))
        for lbl in range(1, num_labels):
            if stats[lbl, cv2.CC_STAT_AREA] < min_keep_area:
                mask_u8[labels == lbl] = 255
        # Dilate outward ~5-6 px on 512px grid to cover anti-aliased foreground halos.
        dilate_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        mask_u8 = cv2.dilate(mask_u8, dilate_k, iterations=1)

        # Smooth, cliff-free background depth map via Telea inpainting on the grid.
        depth_u8 = np.clip(np.rint(depth_small * 255.0), 0, 255).astype(np.uint8)
        bg_d_u8 = cv2.inpaint(depth_u8, mask_u8, inpaintRadius=7, flags=cv2.INPAINT_TELEA)
        bg_depth_small = np.clip(bg_d_u8.astype(np.float32) / 255.0, 0.0, 0.98)
    else:
        bg_depth_small = depth_small.copy()

    mask_full = cv2.resize(mask_u8, (w, h), interpolation=cv2.INTER_LINEAR)
    mask_full = np.where(mask_full > 127, 255, 0).astype(np.uint8)
    bg_depth_full = cv2.resize(bg_depth_small, (w, h), interpolation=cv2.INTER_LINEAR)
    return mask_full, bg_depth_full


def _select_torch_device():
    import torch

    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _fit_dims_mult64(w: int, h: int, max_side: int = 1024) -> tuple[int, int]:
    scale = min(1.0, float(max_side) / float(max(w, h)))
    tw = max(64, int(round(w * scale / 64.0)) * 64)
    th = max(64, int(round(h * scale / 64.0)) * 64)
    return tw, th


def run_sdxl_inpaint(
    model_id: str,
    rgb: np.ndarray,
    mask: np.ndarray,
    steps: int = 25,
    seed: int = 42,
    progress_file: Optional[Path] = None,
) -> np.ndarray:
    import torch
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionXLInpaintPipeline

    spec = MODELS[model_id]
    device = _select_torch_device()
    # bfloat16 on MPS gives fp32 exponent range (no black/NaN SDXL VAE outputs)
    # and avoids dtype mismatch between fp16 image inputs and fp32 VAE weights.
    if device.type == "mps":
        dtype = torch.bfloat16
    elif device.type == "cuda":
        dtype = torch.float16
    else:
        dtype = torch.float32

    write_progress(progress_file, 45, f"Loading {spec['label']} on {device.type.upper()}...")
    try:
        kwargs = {"dtype": dtype}
        if spec.get("variant") and dtype in (torch.float16, torch.bfloat16):
            kwargs["variant"] = spec["variant"]
        pipe = StableDiffusionXLInpaintPipeline.from_pretrained(spec["repo_id"], **kwargs)
    except Exception:
        # Fallback if fp16 variant files are absent in repo.
        try:
            pipe = StableDiffusionXLInpaintPipeline.from_pretrained(spec["repo_id"], dtype=dtype)
        except Exception as exc:
            raise _handle_hf_error(model_id, exc) from exc

    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config, use_karras_sigmas=True
    )
    pipe = pipe.to(device)
    if hasattr(pipe, "enable_attention_slicing"):
        pipe.enable_attention_slicing()

    h, w = rgb.shape[:2]
    tw, th = _fit_dims_mult64(w, h, max_side=1024)
    img_pil = Image.fromarray(rgb, mode="RGB").resize((tw, th), Image.Resampling.LANCZOS)
    mask_pil = Image.fromarray(mask, mode="L").resize((tw, th), Image.Resampling.NEAREST)
    blurred_mask = pipe.mask_processor.blur(mask_pil, blur_factor=8)

    write_progress(progress_file, 60, f"Inpainting with {spec['label']} ({tw}×{th})...")
    generator = torch.Generator(device="cpu").manual_seed(seed)

    def _on_step(pipe_obj, step_idx, timestep, callback_kwargs):
        pct = 60 + int((step_idx + 1) * 28 / max(steps, 1))
        write_progress(progress_file, min(88, pct), f"{spec['label']} step {step_idx + 1}/{steps}...")
        return callback_kwargs

    out_pil = pipe(
        prompt=DEFAULT_BG_PROMPT,
        negative_prompt=DEFAULT_NEG_PROMPT,
        image=img_pil,
        mask_image=blurred_mask,
        width=tw,
        height=th,
        num_inference_steps=steps,
        strength=0.99,
        guidance_scale=7.5,
        generator=generator,
        callback_on_step_end=_on_step,
    ).images[0]

    out_rgb = np.array(out_pil.convert("RGB").resize((w, h), Image.Resampling.LANCZOS))
    return out_rgb


def run_flux_fill(
    model_id: str,
    rgb: np.ndarray,
    mask: np.ndarray,
    steps: int = 24,
    seed: int = 42,
    progress_file: Optional[Path] = None,
) -> np.ndarray:
    import torch
    from diffusers import FluxFillPipeline

    spec = MODELS[model_id]
    write_progress(progress_file, 45, f"Loading {spec['label']}...")
    try:
        pipe = FluxFillPipeline.from_pretrained(
            spec["repo_id"],
            torch_dtype=torch.bfloat16,
        )
    except Exception as exc:
        raise _handle_hf_error(model_id, exc) from exc

    # Offload layers so FLUX.1-Fill-dev fits comfortably on 32 GB Apple Silicon.
    pipe.enable_model_cpu_offload()

    h, w = rgb.shape[:2]
    tw, th = _fit_dims_mult64(w, h, max_side=1024)
    img_pil = Image.fromarray(rgb, mode="RGB").resize((tw, th), Image.Resampling.LANCZOS)
    mask_pil = Image.fromarray(mask, mode="L").resize((tw, th), Image.Resampling.NEAREST)

    write_progress(progress_file, 60, f"Inpainting with {spec['label']} ({tw}×{th})...")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    out_pil = pipe(
        prompt=DEFAULT_BG_PROMPT,
        image=img_pil,
        mask_image=mask_pil,
        width=tw,
        height=th,
        guidance_scale=30.0,
        num_inference_steps=steps,
        max_sequence_length=512,
        generator=generator,
    ).images[0]

    out_rgb = np.array(out_pil.convert("RGB").resize((w, h), Image.Resampling.LANCZOS))
    return out_rgb


def run_lama(net: cv2.dnn.Net, rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    # Square pad with mean UNMASKED background color (never BORDER_REFLECT_101,
    # which mirrors foreground characters touching the bottom edge into the mask!).
    side = max(h, w)
    pad_top = (side - h) // 2
    pad_bottom = side - h - pad_top
    pad_left = (side - w) // 2
    pad_right = side - w - pad_left

    known = mask <= 127
    if np.any(known):
        fill_rgb = tuple(int(v) for v in rgb[known].mean(axis=0))
    else:
        fill_rgb = (128, 128, 128)
    rgb_sq = cv2.copyMakeBorder(
        rgb, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_CONSTANT, value=fill_rgb
    )
    mask_sq = cv2.copyMakeBorder(
        mask, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_CONSTANT, value=255
    )

    img512 = cv2.resize(rgb_sq, (512, 512), interpolation=cv2.INTER_AREA)
    mask512 = cv2.resize(mask_sq, (512, 512), interpolation=cv2.INTER_NEAREST)
    img_in = (img512.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
    mask_in = ((mask512 > 127).astype(np.float32))[None, None, ...]
    net.setInput(np.ascontiguousarray(img_in), "image")
    net.setInput(np.ascontiguousarray(mask_in), "mask")
    out = net.forward()
    out = np.asarray(out, dtype=np.float32)
    if out.ndim == 4:
        out = out[0]
    if out.shape[0] == 3:
        out = out.transpose(1, 2, 0)
    out = np.clip(out, 0.0, 255.0).astype(np.uint8)
    out_sq = cv2.resize(out, (side, side), interpolation=cv2.INTER_CUBIC)
    return out_sq[pad_top : pad_top + h, pad_left : pad_left + w]


def run_migan(net: cv2.dnn.Net, rgb: np.ndarray, mask_hole: np.ndarray) -> np.ndarray:
    # MI-GAN pipeline v2 expects RGB uint8 NCHW image and 1-channel uint8 mask
    # where 255 = known region and 0 = hole.
    img_in = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None, ...])
    known_mask = np.ascontiguousarray((255 - mask_hole).astype(np.uint8)[None, None, ...])
    net.setInput(img_in, "image")
    net.setInput(known_mask, "mask")
    out = net.forward()
    out = np.asarray(out)
    if out.ndim == 4:
        out = out[0]
    if out.shape[0] == 3:
        out = out.transpose(1, 2, 0)
    if out.dtype != np.uint8:
        out = np.clip(out, 0.0, 255.0).astype(np.uint8)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate AI-inpainted background backfill plate")
    parser.add_argument("--model", default="realvisxl-inpaint", choices=sorted(MODELS.keys()))
    parser.add_argument("--color", type=Path)
    parser.add_argument("--depth", type=Path)
    parser.add_argument("--out-color", type=Path)
    parser.add_argument("--out-depth", type=Path)
    parser.add_argument("--progress-file", type=Path)
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--steps", type=int, default=0, help="Override diffusion steps (0 = default)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    spec = MODELS[args.model]
    backend = spec["backend"]

    if args.download_only:
        if backend == "onnx":
            path = download_onnx_model(args.model, args.progress_file)
        else:
            path = download_hf_model(args.model, args.progress_file)
        write_progress(args.progress_file, 100, f"Downloaded {spec['label']}")
        print(f"[inpaint] Model {args.model} ready: {path}", flush=True)
        return

    if not args.color or not args.depth or not args.out_color or not args.out_depth:
        parser.error("Provide --color, --depth, --out-color, and --out-depth")

    write_progress(args.progress_file, 15, "Loading source image & depth...")
    color_img = Image.open(args.color)
    ImageOps.exif_transpose(color_img, in_place=True)
    rgba = np.array(color_img.convert("RGBA"))
    rgb = rgba[..., :3]
    depth = decode_rg16_depth(args.depth)
    if depth.shape[:2] != rgb.shape[:2]:
        depth = cv2.resize(depth, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)

    write_progress(args.progress_file, 30, "Detecting occlusion silhouettes...")
    mask_full, bg_depth_full = build_occlusion_mask(rgba, depth)
    hole_pixels = int(np.count_nonzero(mask_full > 127))
    print(
        f"[inpaint] Mask pixels: {hole_pixels} / {mask_full.size} "
        f"({100.0 * hole_pixels / max(mask_full.size, 1):.1f}%)",
        flush=True,
    )

    if hole_pixels == 0:
        out_rgba = rgba
        out_depth = np.clip(depth - 0.008, 0.0, 1.0)
    else:
        if backend == "onnx":
            model_path = download_onnx_model(args.model, args.progress_file)
            write_progress(args.progress_file, 50, f"Running {spec['label']}...")
            net = cv2.dnn.readNetFromONNX(str(model_path))
            if args.model == "lama-512":
                ai_rgb = run_lama(net, rgb, mask_full)
            else:
                ai_rgb = run_migan(net, rgb, mask_full)
        elif backend == "sdxl":
            steps = args.steps if args.steps > 0 else 25
            ai_rgb = run_sdxl_inpaint(
                args.model, rgb, mask_full, steps=steps, seed=args.seed, progress_file=args.progress_file
            )
        elif backend == "flux":
            steps = args.steps if args.steps > 0 else 24
            ai_rgb = run_flux_fill(
                args.model, rgb, mask_full, steps=steps, seed=args.seed, progress_file=args.progress_file
            )
        else:
            raise ValueError(f"Unknown backend: {backend}")

        # Soft feathered composite so unmasked background keeps 100% native pixels.
        feather_k = 11
        alpha_blend = cv2.GaussianBlur(
            (mask_full > 127).astype(np.float32), (feather_k, feather_k), sigmaX=2.5
        )
        alpha_blend = np.clip(alpha_blend, 0.0, 1.0)[..., None]
        composed_rgb = np.clip(
            ai_rgb.astype(np.float32) * alpha_blend + rgb.astype(np.float32) * (1.0 - alpha_blend),
            0.0,
            255.0,
        ).astype(np.uint8)
        hole_bool = mask_full > 127
        # Ensure inpainted hole regions (including originally transparent cutouts)
        # are opaque in the backfill plate so the renderer does not discard them.
        out_alpha = np.where(hole_bool, 255, rgba[..., 3]).astype(np.uint8)[..., None]
        out_rgba = np.concatenate([composed_rgb, out_alpha], axis=-1)

        # Keep the entire backfill plate cleanly behind the front layer.
        out_depth = np.clip(depth - 0.008, 0.0, 1.0)
        out_depth[hole_bool] = np.clip(
            np.minimum(bg_depth_full[hole_bool], depth[hole_bool] - 0.02),
            0.0,
            1.0,
        )

    write_progress(args.progress_file, 92, "Saving AI backfill...")
    args.out_color.parent.mkdir(parents=True, exist_ok=True)
    args.out_depth.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out_rgba, mode="RGBA").save(args.out_color)
    Image.fromarray(encode_rg16_depth(out_depth), mode="RGBA").save(args.out_depth)
    write_progress(args.progress_file, 100, "Complete")
    print(f"[inpaint] Saved {args.out_color} and {args.out_depth}", flush=True)


if __name__ == "__main__":
    main()
