use std::path::PathBuf;

#[derive(Debug, Clone)]
pub struct ModelPresetInfo {
    pub id: &'static str,
    pub label: &'static str,
    pub desc: &'static str,
    pub approx_size: &'static str,
    pub is_shared: bool,
    pub installed_path: Option<PathBuf>,
    pub installed_bytes: u64,
}

const PRESETS: [(&str, &str, &str, &str, &str, bool); 5] = [
    (
        "depthpro2-s",
        "Depth Pro 2 Small",
        "Fastest inference, compact footprint",
        "~97 MB",
        "depthpro2-s-",
        false,
    ),
    (
        "depthpro2-b",
        "Depth Pro 2 Base",
        "Balanced speed & edge sharpness",
        "~386 MB",
        "depthpro2-b-",
        false,
    ),
    (
        "depthpro2-l",
        "Depth Pro 2 Large",
        "High detail for complex anime scenes",
        "~1.3 GB",
        "depthpro2-l-",
        false,
    ),
    (
        "depthpro2-h",
        "Depth Pro 2 Huge+",
        "Maximum sharpness & accuracy (recommended)",
        "~3.25 GB",
        "depthpro2-h-",
        false,
    ),
    (
        "depthpro2-fov",
        "FOV Estimator (Shared)",
        "Automatic focal-length estimation for all presets",
        "~90 MB",
        "depthpro2-fov-",
        true,
    ),
];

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
        .map(|&(id, label, desc, approx_size, prefix, is_shared)| {
            let found = entries
                .iter()
                .find(|(name, _, _)| name.starts_with(prefix) && name.ends_with(".pt"));
            ModelPresetInfo {
                id,
                label,
                desc,
                approx_size,
                is_shared,
                installed_path: found.map(|(_, p, _)| p.clone()),
                installed_bytes: found.map(|(_, _, sz)| *sz).unwrap_or(0),
            }
        })
        .collect()
}

pub fn total_cache_bytes(models: &[ModelPresetInfo]) -> u64 {
    models.iter().map(|m| m.installed_bytes).sum()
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
