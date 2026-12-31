#!/usr/bin/env python3
"""1-click FLiTo sidecar for pr² Studio's Hybrid 2-Layer Mode.

Talks to a locally running `apple-aiml-research/ml-flito` FastAPI demo server
(`demos/flito/fastapi_flito_demo.py`), optionally auto-starting it or setting
it up locally (macOS/Linux native, or WSL2 on Windows).

It does NOT bundle FLiTo or its model weights (Apple ML Research Model License,
non-commercial research use only).

Usage:
    # Export foreground image to 3DGS .ply (auto-starting server if installed)
    python scripts/flito_fg_export.py --input fg.png --output fg.ply --auto-start --progress p.txt

    # One-time local clone & environment setup
    python scripts/flito_fg_export.py --setup --progress p.txt
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import platform
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Optional


DEFAULT_FLITO_URL = os.environ.get("PR2_FLITO_URL", "http://127.0.0.1:8000")
FLITO_REPO_URL = "https://github.com/apple-aiml-research/ml-flito.git"
WSL_SENTINEL = Path("__PR2_WSL_ML_FLITO__")


def write_progress(progress_file: Optional[Path], pct: int, stage: str) -> None:
    """Write `pct|stage` matching pr2-app's `read_progress_file` format."""
    if progress_file is None:
        return
    try:
        progress_file.parent.mkdir(parents=True, exist_ok=True)
        progress_file.write_text(f"{max(0, min(100, int(pct)))}|{stage}\n", encoding="utf-8")
    except OSError:
        pass


def _app_data_flito_dir() -> Path:
    if platform.system() == "Windows":
        base = os.environ.get("APPDATA") or os.path.expanduser("~")
        return Path(base) / "pr2" / "ml-flito"
    if platform.system() == "Darwin":
        return Path.home() / "Library" / "Application Support" / "pr2" / "ml-flito"
    xdg = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(xdg) / "pr2" / "ml-flito"


def _wsl_has_ml_flito() -> bool:
    if platform.system() != "Windows":
        return False
    try:
        res = subprocess.run(
            ["wsl", "-e", "bash", "-lc", "test -d ~/ml-flito && echo OK"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return res.returncode == 0 and "OK" in (res.stdout or "")
    except Exception:
        return False


def discover_flito_dir() -> Optional[Path]:
    """Locate a local `ml-flito` checkout (or `WSL_SENTINEL` on Windows WSL)."""
    candidates: list[Path] = []
    env_dir = os.environ.get("PR2_FLITO_DIR")
    if env_dir:
        candidates.append(Path(env_dir).expanduser())

    candidates.extend([
        Path.cwd() / "ml-flito",
        Path.cwd().parent / "ml-flito",
        Path.home() / "ml-flito",
        _app_data_flito_dir(),
    ])

    for p in candidates:
        if (p / "demos" / "flito" / "fastapi_flito_demo.py").is_file():
            return p

    if _wsl_has_ml_flito():
        return WSL_SENTINEL
    return None


def _probe_server(base_url: str, timeout: float = 2.0) -> bool:
    root = base_url.rstrip("/")
    for suffix in ("/openapi.json", "/"):
        try:
            req = urllib.request.Request(f"{root}{suffix}", method="GET")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if 200 <= resp.status < 500:
                    return True
        except Exception:
            continue
    return False


def _spawn_flito_server(flito_dir: Path, port: int) -> None:
    system = platform.system()
    if flito_dir == WSL_SENTINEL:
        cmd = [
            "wsl",
            "-e",
            "bash",
            "-lc",
            (
                f"cd ~/ml-flito && "
                f"export PATH=\"$HOME/.pixi/bin:$PATH\" && "
                f"pixi run -e infer python demos/flito/fastapi_flito_demo.py --port {port}"
            ),
        ]
        subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
            | getattr(subprocess, "DETACHED_PROCESS", 0),
        )
        return

    if system == "Darwin":
        cmd = ["pixi", "run", "python", "demos/flito/fastapi_flito_demo.py", "--port", str(port)]
    else:
        cmd = [
            "pixi",
            "run",
            "-e",
            "infer",
            "python",
            "demos/flito/fastapi_flito_demo.py",
            "--port",
            str(port),
        ]

    kwargs: dict = {
        "cwd": str(flito_dir),
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "stdin": subprocess.DEVNULL,
    }
    if system == "Windows":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(
            subprocess, "DETACHED_PROCESS", 0
        )
    else:
        kwargs["start_new_session"] = True
    subprocess.Popen(cmd, **kwargs)


def _setup_help_message() -> str:
    return (
        "FLiTo local server is not installed or not running.\n\n"
        "Click \"Setup FLiTo\" in pr² Studio to install apple-aiml-research/ml-flito locally "
        "(macOS Apple Silicon, Linux CUDA, or Windows WSL2 — non-commercial research license),\n"
        "or start it manually:\n"
        f"  1. git clone --recurse-submodules --single-branch {FLITO_REPO_URL}\n"
        "  2. cd ml-flito\n"
        "  3. macOS: bash env/setup_mac.sh  |  Linux/WSL2: PIXI_ENV=infer bash env/setup.sh\n"
        "  4. macOS: pixi run python demos/flito/fastapi_flito_demo.py --port 8000\n"
        "     Linux/WSL2: pixi run -e infer python demos/flito/fastapi_flito_demo.py --port 8000\n\n"
        "Tip: You can also import any existing 3DGS .ply file directly with \"Import .ply\"."
    )


def ensure_server_running(
    base_url: str,
    port: int,
    progress_file: Optional[Path],
    auto_start: bool,
) -> None:
    write_progress(progress_file, 10, "Checking local FLiTo server...")
    if _probe_server(base_url, timeout=2.5):
        write_progress(progress_file, 25, "Connected to local FLiTo server")
        return

    if not auto_start:
        raise ConnectionError(f"Could not connect to FLiTo server at {base_url}.\n\n{_setup_help_message()}")

    flito_dir = discover_flito_dir()
    if flito_dir is None:
        raise ConnectionError(
            f"Local ml-flito installation not found and server at {base_url} is offline.\n\n"
            f"{_setup_help_message()}"
        )

    label = "WSL2 ~/ml-flito" if flito_dir == WSL_SENTINEL else str(flito_dir)
    write_progress(progress_file, 15, f"Starting FLiTo server ({label})...")
    try:
        _spawn_flito_server(flito_dir, port)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to launch FLiTo server from {label}: {exc}\n\n{_setup_help_message()}"
        ) from exc

    deadline = time.monotonic() + 120.0
    start = time.monotonic()
    while time.monotonic() < deadline:
        if _probe_server(base_url, timeout=1.5):
            write_progress(progress_file, 40, "FLiTo server is ready")
            return
        elapsed = int(time.monotonic() - start)
        pct = min(38, 16 + int(elapsed * 0.2))
        write_progress(progress_file, pct, f"Waiting for FLiTo server... ({elapsed}s)")
        time.sleep(1.5)

    raise TimeoutError(
        f"Timed out waiting for FLiTo server at {base_url} after 120s.\n\n{_setup_help_message()}"
    )


def discover_generate_endpoint(base_url: str) -> list[tuple[str, str]]:
    """Inspect OpenAPI schema to find POST multipart/form-data routes + file field name."""
    candidates: list[tuple[str, str]] = []
    openapi_url = f"{base_url.rstrip('/')}/openapi.json"
    try:
        with urllib.request.urlopen(openapi_url, timeout=5.0) as resp:
            spec = json.loads(resp.read().decode("utf-8", errors="replace"))
        paths = spec.get("paths") or {}
        components = (spec.get("components") or {}).get("schemas") or {}

        for path_str, methods in paths.items():
            if not isinstance(methods, dict):
                continue
            post_op = methods.get("post")
            if not isinstance(post_op, dict):
                continue
            content = ((post_op.get("requestBody") or {}).get("content")) or {}
            mp = content.get("multipart/form-data")
            if not isinstance(mp, dict):
                continue
            schema = mp.get("schema") or {}
            if "$ref" in schema:
                ref_name = schema["$ref"].rsplit("/", 1)[-1]
                schema = components.get(ref_name) or {}
            props = schema.get("properties") or {}
            field_name = "file"
            for k, v in props.items():
                if isinstance(v, dict) and (v.get("format") == "binary" or "image" in k.lower() or "file" in k.lower()):
                    field_name = k
                    break
            candidates.append((path_str, field_name))
    except Exception:
        pass

    # Append standard fallbacks without duplicating already discovered paths.
    seen = {p for p, _ in candidates}
    for fallback in (("/generate", "file"), ("/api/generate", "file"), ("/predict", "file")):
        if fallback[0] not in seen:
            candidates.append(fallback)
    return candidates


def _encode_multipart(field_name: str, file_path: Path) -> tuple[bytes, str]:
    boundary = f"----pr2flito{uuid.uuid4().hex}"
    content_type = mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"
    file_bytes = file_path.read_bytes()

    parts = [
        f"--{boundary}\r\n".encode("utf-8"),
        (
            f'Content-Disposition: form-data; name="{field_name}"; '
            f'filename="{file_path.name}"\r\n'
        ).encode("utf-8"),
        f"Content-Type: {content_type}\r\n\r\n".encode("utf-8"),
        file_bytes,
        f"\r\n--{boundary}--\r\n".encode("utf-8"),
    ]
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def _extract_ply_from_response(base_url: str, data: bytes, content_type: str) -> bytes:
    """Handle direct PLY bytes or JSON response referencing a PLY download URL/path."""
    if data.startswith(b"ply\n") or data.startswith(b"ply\r\n"):
        return data

    if "application/json" in content_type or data.lstrip().startswith(b"{"):
        payload = json.loads(data.decode("utf-8", errors="replace"))
        for key in ("ply_url", "ply", "download_url", "url"):
            val = payload.get(key)
            if isinstance(val, str) and val:
                dl_url = val if val.startswith("http") else f"{base_url.rstrip('/')}/{val.lstrip('/')}"
                with urllib.request.urlopen(dl_url, timeout=180) as dl_resp:
                    return dl_resp.read()

    raise RuntimeError(
        f"Unexpected FLiTo response (content-type={content_type!r}, bytes={len(data)}). "
        "Expected PLY data or JSON with a PLY download URL."
    )


def export_via_flito(
    input_path: Path,
    output_path: Path,
    base_url: str,
    progress_file: Optional[Path],
    auto_start: bool,
) -> None:
    if not input_path.is_file():
        raise FileNotFoundError(f"Input image not found: {input_path}")

    parsed = urllib.parse.urlparse(base_url)
    port = parsed.port or 8000

    ensure_server_running(base_url, port, progress_file, auto_start)

    write_progress(progress_file, 48, "Discovering FLiTo endpoint...")
    endpoints = discover_generate_endpoint(base_url)
    last_error: Exception | None = None

    for endpoint, field_name in endpoints:
        url = f"{base_url.rstrip('/')}{endpoint}"
        body, content_type = _encode_multipart(field_name, input_path)
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": content_type,
                "Accept": "application/octet-stream, application/json",
            },
            method="POST",
        )
        write_progress(progress_file, 60, f"Generating 3D foreground via FLiTo ({endpoint})...")
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                resp_bytes = resp.read()
                resp_ct = resp.headers.get("Content-Type", "")
                write_progress(progress_file, 88, "Saving 3DGS .ply output...")
                ply_bytes = _extract_ply_from_response(base_url, resp_bytes, resp_ct)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_bytes(ply_bytes)
                write_progress(progress_file, 100, "FLiTo 3D foreground ready")
                print(
                    f"[flito_fg_export] Saved {len(ply_bytes)} bytes to {output_path}",
                    flush=True,
                )
                return
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code in (404, 405, 422):
                continue
            detail = exc.read().decode("utf-8", errors="replace")[:400]
            raise RuntimeError(f"FLiTo server returned HTTP {exc.code} from {url}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise ConnectionError(
                f"Could not connect to FLiTo server at {base_url}: {exc}\n\n{_setup_help_message()}"
            ) from exc

    raise RuntimeError(
        f"No compatible FLiTo generation endpoint responded on {base_url} "
        f"(tried {[e for e, _ in endpoints]}). Last error: {last_error}\n\n{_setup_help_message()}"
    )


def setup_flito(progress_file: Optional[Path]) -> str:
    """Clone `ml-flito` and run its official setup script (macOS/Linux native, or WSL2 on Windows)."""
    system = platform.system()
    if system == "Windows":
        write_progress(progress_file, 10, "Checking WSL2 for FLiTo setup...")
        check = subprocess.run(
            ["wsl", "-e", "bash", "-lc", "echo WSL_OK"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if check.returncode != 0 or "WSL_OK" not in (check.stdout or ""):
            raise RuntimeError(
                "WSL2 Linux distribution is not available. Windows is not natively supported by "
                "apple-aiml-research/ml-flito.\n\n"
                "Install WSL2 first in an elevated PowerShell:\n"
                "  wsl --install\n"
                "Then click \"Setup FLiTo\" again, or import any 3DGS .ply directly."
            )

        write_progress(progress_file, 25, "Cloning ml-flito inside WSL2 (~/ml-flito)...")
        script = (
            "set -e; "
            "if [ ! -d ~/ml-flito ]; then "
            f"git clone --recurse-submodules --single-branch {FLITO_REPO_URL} ~/ml-flito; "
            "fi; "
            "cd ~/ml-flito && PIXI_ENV=infer bash env/setup.sh"
        )
        res = subprocess.run(["wsl", "-e", "bash", "-lc", script], capture_output=True, text=True)
        if res.returncode != 0:
            tail = (res.stderr or res.stdout or "").strip()[-600:]
            raise RuntimeError(f"WSL2 FLiTo setup failed:\n{tail}")
        write_progress(progress_file, 100, "FLiTo setup complete in WSL2")
        return "FLiTo installed in WSL2 (~/ml-flito). Click Run FLiTo Hybrid!"

    target_dir = discover_flito_dir()
    if target_dir is None or target_dir == WSL_SENTINEL:
        target_dir = _app_data_flito_dir()
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        write_progress(progress_file, 20, f"Cloning ml-flito into {target_dir}...")
        clone_res = subprocess.run(
            [
                "git",
                "clone",
                "--recurse-submodules",
                "--single-branch",
                FLITO_REPO_URL,
                str(target_dir),
            ],
            capture_output=True,
            text=True,
        )
        if clone_res.returncode != 0:
            tail = (clone_res.stderr or clone_res.stdout or "").strip()[-600:]
            raise RuntimeError(f"git clone ml-flito failed:\n{tail}")

    env = os.environ.copy()
    if system == "Darwin":
        write_progress(progress_file, 55, "Running FLiTo macOS MLX setup (env/setup_mac.sh)...")
        setup_cmd = ["bash", "env/setup_mac.sh"]
    else:
        write_progress(progress_file, 55, "Running FLiTo Linux CUDA setup (env/setup.sh)...")
        env["PIXI_ENV"] = "infer"
        setup_cmd = ["bash", "env/setup.sh"]

    res = subprocess.run(setup_cmd, cwd=str(target_dir), env=env, capture_output=True, text=True)
    if res.returncode != 0:
        tail = (res.stderr or res.stdout or "").strip()[-600:]
        raise RuntimeError(f"FLiTo environment setup failed:\n{tail}")

    write_progress(progress_file, 100, "FLiTo setup complete")
    return f"FLiTo installed at {target_dir}. Click Run FLiTo Hybrid!"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="1-click FLiTo sidecar for pr² Studio Hybrid 2-Layer Mode."
    )
    parser.add_argument("--input", type=Path, help="Input foreground/scene image path")
    parser.add_argument("--output", type=Path, help="Output .ply file path")
    parser.add_argument(
        "--url",
        default=DEFAULT_FLITO_URL,
        help=f"Local FLiTo server URL (default: {DEFAULT_FLITO_URL})",
    )
    parser.add_argument(
        "--progress",
        type=Path,
        default=None,
        help="Optional progress file path (writes `pct|stage`)",
    )
    parser.add_argument(
        "--auto-start",
        action="store_true",
        help="Automatically start a locally installed ml-flito FastAPI server if offline",
    )
    parser.add_argument(
        "--setup",
        action="store_true",
        help="Clone and set up apple-aiml-research/ml-flito locally",
    )
    args = parser.parse_args()

    try:
        if args.setup:
            msg = setup_flito(args.progress)
            print(msg, flush=True)
            return 0
        if not args.input or not args.output:
            parser.error("--input and --output are required unless --setup is specified")
        export_via_flito(args.input, args.output, args.url, args.progress, args.auto_start)
        return 0
    except Exception as exc:
        print(f"[flito_fg_export] ERROR: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
