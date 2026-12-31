use std::path::PathBuf;

#[derive(Debug, Clone)]
pub struct HardwareProfile {
    pub label: String,
    pub recommended_model: &'static str,
}

#[derive(Debug, Clone)]
pub struct ModelPresetInfo {
    pub id: &'static str,
    pub label: &'static str,
    pub desc: &'static str,
    pub approx_size: &'static str,
    pub min_vram_hint: &'static str,
    pub is_shared: bool,
    pub installed_path: Option<PathBuf>,
    pub installed_bytes: u64,
}

const PRESETS: [(&str, &str, &str, &str, &str, &str, bool); 5] = [
    (
        "depthpro2-s",
        "Depth Pro 2 Small",
        "Fastest inference, compact footprint",
        "~97 MB",
        "≥ 2 GB VRAM / CPU",
        "depthpro2-s-",
        false,
    ),
    (
        "depthpro2-b",
        "Depth Pro 2 Base",
        "Balanced speed & edge sharpness",
        "~386 MB",
        "≥ 4 GB VRAM",
        "depthpro2-b-",
        false,
    ),
    (
        "depthpro2-l",
        "Depth Pro 2 Large",
        "High detail for complex anime scenes",
        "~1.3 GB",
        "≥ 6 GB VRAM",
        "depthpro2-l-",
        false,
    ),
    (
        "depthpro2-h",
        "Depth Pro 2 Huge+",
        "Maximum sharpness & accuracy",
        "~3.25 GB",
        "≥ 8 GB VRAM",
        "depthpro2-h-",
        false,
    ),
    (
        "depthpro2-fov",
        "FOV Estimator (Shared)",
        "Automatic focal-length estimation for all presets",
        "~90 MB",
        "Shared",
        "depthpro2-fov-",
        true,
    ),
];

pub fn recommended_model_for_vram_mb(vram_mb: u64, is_unified: bool) -> &'static str {
    if is_unified {
        if vram_mb >= 15_000 {
            "depthpro2-h"
        } else if vram_mb >= 11_000 {
            "depthpro2-l"
        } else if vram_mb >= 7_500 {
            "depthpro2-b"
        } else {
            "depthpro2-s"
        }
    } else if vram_mb >= 7_600 {
        "depthpro2-h"
    } else if vram_mb >= 5_600 {
        "depthpro2-l"
    } else if vram_mb >= 3_600 {
        "depthpro2-b"
    } else {
        "depthpro2-s"
    }
}

pub fn detect_hardware() -> HardwareProfile {
    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = std::process::Command::new("sysctl")
            .args(["-n", "hw.memsize"])
            .output()
        {
            if out.status.success() {
                if let Ok(bytes) = String::from_utf8_lossy(&out.stdout).trim().parse::<u64>() {
                    let mb = bytes / (1024 * 1024);
                    let gb = bytes as f64 / (1024.0 * 1024.0 * 1024.0);
                    return HardwareProfile {
                        label: format!("Apple Silicon Unified Memory ({gb:.1} GB)"),
                        recommended_model: recommended_model_for_vram_mb(mb, true),
                    };
                }
            }
        }
        return HardwareProfile {
            label: "macOS (memory unknown)".into(),
            recommended_model: "depthpro2-s",
        };
    }

    #[cfg(not(target_os = "macos"))]
    {
        let mut cmd = std::process::Command::new("nvidia-smi");
        cmd.args([
            "--query-gpu=name,memory.total",
            "--format=csv,noheader,nounits",
        ]);
        #[cfg(target_os = "windows")]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000);
        }
        if let Ok(out) = cmd.output() {
            if out.status.success() {
                let text = String::from_utf8_lossy(&out.stdout);
                let best = text
                    .lines()
                    .filter_map(|line| {
                        let (name, mem_str) = line.rsplit_once(',')?;
                        let mib = mem_str.trim().parse::<u64>().ok()?;
                        Some((name.trim().to_string(), mib))
                    })
                    .max_by_key(|(_, mib)| *mib);
                if let Some((name, mib)) = best {
                    let gb = mib as f64 / 1024.0;
                    return HardwareProfile {
                        label: format!("{name} ({gb:.1} GB VRAM)"),
                        recommended_model: recommended_model_for_vram_mb(mib, false),
                    };
                }
            }
        }
        HardwareProfile {
            label: "CPU / Non-CUDA GPU".into(),
            recommended_model: "depthpro2-s",
        }
    }
}

pub fn torch_checkpoints_dir() -> PathBuf {
    let home = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    home.join(".cache").join("torch").join("hub").join("checkpoints")
}

pub fn scan_models() -> Vec<ModelPresetInfo> {
    let dir = torch_checkpoints_dir();
    let entries: Vec<(String, PathBuf, u64)> = std::fs::read_dir(&dir)
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            let meta = e.metadata().ok()?;
            meta.is_file().then_some((name, e.path(), meta.len()))
        })
        .collect();

    PRESETS
        .iter()
        .map(
            |&(id, label, desc, approx_size, min_vram_hint, prefix, is_shared)| {
                let found = entries
                    .iter()
                    .find(|(name, _, _)| name.starts_with(prefix) && name.ends_with(".pt"));
                ModelPresetInfo {
                    id,
                    label,
                    desc,
                    approx_size,
                    min_vram_hint,
                    is_shared,
                    installed_path: found.map(|(_, p, _)| p.clone()),
                    installed_bytes: found.map(|(_, _, sz)| *sz).unwrap_or(0),
                }
            },
        )
        .collect()
}

pub fn total_cache_bytes(models: &[ModelPresetInfo]) -> u64 {
    models.iter().map(|m| m.installed_bytes).sum()
}

#[derive(Debug, Clone)]
pub struct InpaintModelInfo {
    pub id: &'static str,
    pub label: &'static str,
    pub desc: &'static str,
    pub approx_size: &'static str,
    pub speed_hint: &'static str,
    pub installed_path: Option<PathBuf>,
    pub installed_bytes: u64,
}

pub fn hf_hub_cache_dir() -> PathBuf {
    let home = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    home.join(".cache").join("huggingface").join("hub")
}

fn dir_size_bytes(path: &std::path::Path) -> u64 {
    let Ok(rd) = std::fs::read_dir(path) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in rd.flatten() {
        let p = entry.path();
        let Ok(meta) = std::fs::symlink_metadata(&p) else {
            continue;
        };
        // Follow only real files/dirs inside blobs/snapshots (skip symlinks to avoid double-counting).
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_file() {
            total += meta.len();
        } else if meta.is_dir() {
            total += dir_size_bytes(&p);
        }
    }
    total
}

enum InpaintSource {
    OnnxPrefix(&'static str),
    HfRepo(&'static str),
}

struct InpaintPreset {
    id: &'static str,
    label: &'static str,
    desc: &'static str,
    approx_size: &'static str,
    speed_hint: &'static str,
    source: InpaintSource,
}

const INPAINT_PRESETS: [InpaintPreset; 5] = [
    InpaintPreset {
        id: "realvisxl-inpaint",
        label: "RealVisXL Inpaint",
        desc: "SDXL diffusion inpainting (OzzyGT RealVisXL V4.0, ungated) — sharp, natural background reconstruction at 1024px",
        approx_size: "~6.5 GB",
        speed_hint: "MPS/CUDA · ~15–25 s / image",
        source: InpaintSource::HfRepo("models--OzzyGT--RealVisXL_V4.0_inpainting"),
    },
    InpaintPreset {
        id: "sdxl-inpaint",
        label: "SDXL Inpaint",
        desc: "Official Stable Diffusion XL 1.0 inpainting (ungated) — clean 1024px diffusion fill for general scenes",
        approx_size: "~6.5 GB",
        speed_hint: "MPS/CUDA · ~15–25 s / image",
        source: InpaintSource::HfRepo("models--diffusers--stable-diffusion-xl-1.0-inpainting-0.1"),
    },
    InpaintPreset {
        id: "flux-fill",
        label: "FLUX.1 Fill [dev]",
        desc: "Flow-matching transformer inpainting (gated HF token required) — highest quality lighting & texture blending",
        approx_size: "~24 GB",
        speed_hint: "32 GB+ MPS/CUDA · ~60–120 s / image",
        source: InpaintSource::HfRepo("models--black-forest-labs--FLUX.1-Fill-dev"),
    },
    InpaintPreset {
        id: "lama-512",
        label: "LaMa 512",
        desc: "Fast Fourier-convolution ONNX fallback (aspect-preserved background pad) — lightweight non-diffusion fill",
        approx_size: "~198 MB",
        speed_hint: "CPU · ~5–8 s / image",
        source: InpaintSource::OnnxPrefix("inpaint-lama-"),
    },
    InpaintPreset {
        id: "migan-512",
        label: "MI-GAN 512",
        desc: "Mobile inpainting GAN — compact and very fast for quick previews",
        approx_size: "~28 MB",
        speed_hint: "CPU · <1 s / image",
        source: InpaintSource::OnnxPrefix("inpaint-migan-"),
    },
];

pub fn recommended_inpaint_model(depth_recommended: &str) -> &'static str {
    if matches!(depth_recommended, "depthpro2-h" | "depthpro2-l") {
        "realvisxl-inpaint"
    } else {
        "lama-512"
    }
}

pub fn scan_inpaint_models() -> Vec<InpaintModelInfo> {
    let dir = torch_checkpoints_dir();
    let hf_dir = hf_hub_cache_dir();
    let entries: Vec<(String, PathBuf, u64)> = std::fs::read_dir(&dir)
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            let meta = e.metadata().ok()?;
            meta.is_file().then_some((name, e.path(), meta.len()))
        })
        .collect();

    INPAINT_PRESETS
        .iter()
        .map(|preset| {
            let (installed_path, installed_bytes) = match preset.source {
                InpaintSource::OnnxPrefix(prefix) => {
                    let found = entries
                        .iter()
                        .find(|(name, _, _)| name.starts_with(prefix) && name.ends_with(".onnx"));
                    (
                        found.map(|(_, p, _)| p.clone()),
                        found.map(|(_, _, sz)| *sz).unwrap_or(0),
                    )
                }
                InpaintSource::HfRepo(repo_folder) => {
                    let p = hf_dir.join(repo_folder);
                    if p.is_dir() {
                        let sz = dir_size_bytes(&p);
                        // Require >10 MB so a metadata-only download is not treated as installed.
                        if sz > 10 * 1024 * 1024 {
                            (Some(p), sz)
                        } else {
                            (None, 0)
                        }
                    } else {
                        (None, 0)
                    }
                }
            };
            InpaintModelInfo {
                id: preset.id,
                label: preset.label,
                desc: preset.desc,
                approx_size: preset.approx_size,
                speed_hint: preset.speed_hint,
                installed_path,
                installed_bytes,
            }
        })
        .collect()
}

pub fn total_inpaint_bytes(models: &[InpaintModelInfo]) -> u64 {
    models.iter().map(|m| m.installed_bytes).sum()
}

pub fn remove_inpaint_path(path: &std::path::Path) -> std::io::Result<()> {
    if path.is_dir() {
        std::fs::remove_dir_all(path)
    } else {
        std::fs::remove_file(path)
    }
}

pub fn clean_unused_inpaint_models(active_id: &str) -> (usize, u64) {
    let mut deleted = 0usize;
    let mut freed = 0u64;
    for m in scan_inpaint_models() {
        if m.id != active_id {
            if let Some(path) = m.installed_path {
                if remove_inpaint_path(&path).is_ok() {
                    deleted += 1;
                    freed += m.installed_bytes;
                }
            }
        }
    }
    (deleted, freed)
}

pub fn clean_unused_models(active_id: &str) -> (usize, u64) {
    let mut deleted = 0usize;
    let mut freed = 0u64;
    for m in scan_models() {
        if !m.is_shared && m.id != active_id {
            if let Some(path) = m.installed_path {
                if std::fs::remove_file(&path).is_ok() {
                    deleted += 1;
                    freed += m.installed_bytes;
                }
            }
        }
    }
    (deleted, freed)
}

pub fn format_bytes(bytes: u64) -> String {
    if bytes == 0 {
        "Not downloaded".into()
    } else if bytes >= 1024 * 1024 * 1024 {
        format!("{:.2} GB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
    } else {
        format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
    }
}

pub fn read_progress_file(path: &PathBuf) -> Option<(f32, String)> {
    let raw = std::fs::read_to_string(path).ok()?;
    let line = raw.lines().next()?;
    let (pct_s, stage) = line.split_once('|')?;
    let pct = pct_s.trim().parse::<f32>().ok()?.clamp(0.0, 100.0);
    Some((pct, stage.trim().to_string()))
}

pub fn open_folder(path: &PathBuf) {
    let _ = std::fs::create_dir_all(path);
    #[cfg(target_os = "macos")]
    {
        let _ = std::process::Command::new("open").arg(path).spawn();
    }
    #[cfg(target_os = "windows")]
    {
        let _ = std::process::Command::new("explorer").arg(path).spawn();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selects_largest_preset_for_dedicated_vram() {
        assert_eq!(recommended_model_for_vram_mb(2048, false), "depthpro2-s");
        assert_eq!(recommended_model_for_vram_mb(4096, false), "depthpro2-b");
        assert_eq!(recommended_model_for_vram_mb(6144, false), "depthpro2-l");
        assert_eq!(recommended_model_for_vram_mb(8192, false), "depthpro2-h");
        assert_eq!(recommended_model_for_vram_mb(12282, false), "depthpro2-h");
    }

    #[test]
    fn selects_largest_preset_for_unified_memory() {
        assert_eq!(recommended_model_for_vram_mb(6144, true), "depthpro2-s");
        assert_eq!(recommended_model_for_vram_mb(8192, true), "depthpro2-b");
        assert_eq!(recommended_model_for_vram_mb(12288, true), "depthpro2-l");
        assert_eq!(recommended_model_for_vram_mb(16384, true), "depthpro2-h");
        assert_eq!(recommended_model_for_vram_mb(32768, true), "depthpro2-h");
    }
}
