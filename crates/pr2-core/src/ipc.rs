use crate::scene::{DepthEncoding, RenderParams, SplatTech};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// JSON-newline framed commands sent from `pr2-app` to `pr2-daemon`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum DaemonCommand {
    UpdateParams { params: RenderParams },
    SetScenePair {
        bg_color: Option<PathBuf>,
        bg_depth: Option<PathBuf>,
        fg_color: Option<PathBuf>,
        fg_depth: Option<PathBuf>,
        #[serde(default)]
        ai_color: Option<PathBuf>,
        #[serde(default)]
        ai_depth: Option<PathBuf>,
        #[serde(default)]
        fg_ply: Option<PathBuf>,
        encoding: DepthEncoding,
        params: RenderParams,
    },
    SetDemoScene { params: RenderParams },
    SetPaused { paused: bool },
    GetStatus,
    Shutdown,
}

/// Snapshot of live wallpaper daemon health & power metrics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DaemonStatus {
    pub running: bool,
    pub paused: bool,
    pub pause_reason: String,
    pub tech: SplatTech,
    pub active_fps: f32,
    pub splat_count: usize,
    pub scene_name: String,
}

/// Cross-platform local IPC endpoint between `pr2-app` and `pr2-daemon`.
pub fn ipc_endpoint() -> &'static str {
    #[cfg(unix)]
    {
        "/tmp/pr2-daemon.sock"
    }
    #[cfg(windows)]
    {
        r"\\.\pipe\pr2-daemon"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ipc_command_roundtrip() {
        let cmd = DaemonCommand::UpdateParams {
            params: RenderParams {
                tech: SplatTech::Surfel2dgs,
                strength: 0.055,
                ..RenderParams::default()
            },
        };
        let json = serde_json::to_string(&cmd).unwrap();
        let parsed: DaemonCommand = serde_json::from_str(&json).unwrap();
        match parsed {
            DaemonCommand::UpdateParams { params } => {
                assert_eq!(params.tech, SplatTech::Surfel2dgs);
                assert!((params.strength - 0.055).abs() < 1e-6);
            }
            _ => panic!("unexpected command variant"),
        }
    }
}
