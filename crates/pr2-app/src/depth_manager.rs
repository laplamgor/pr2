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
