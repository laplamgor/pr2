use raw_window_handle::{HasDisplayHandle, HasWindowHandle};

/// Power and visibility state used by `pr2-daemon` to cut GPU usage to 0%.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PowerState {
    Active,
    Occluded,
    FullscreenApp,
    Sleeping,
    LowPower,
}

impl PowerState {
    pub fn as_str(self) -> &'static str {
        match self {
            PowerState::Active => "active",
            PowerState::Occluded => "occluded",
            PowerState::FullscreenApp => "fullscreen_app",
            PowerState::Sleeping => "sleeping",
            PowerState::LowPower => "low_power",
        }
    }
}

/// Platform-native desktop wallpaper host (sits above static wallpaper, behind desktop icons).
pub trait DesktopHost: HasWindowHandle + HasDisplayHandle {
    /// Physical backing pixel dimensions `(width, height)`.
    fn drawable_size(&self) -> (u32, u32);
    /// Maximum display refresh rate in Hz (e.g. 60, 120 ProMotion).
    fn max_refresh_rate(&self) -> u32 {
        60
    }
    /// Normalized cursor position in `[-1.0, 1.0]` relative to screen center (no input hooks/perms).
    fn poll_cursor_normalized(&self) -> (f32, f32);
    /// Check occlusion, fullscreen apps, and Low Power / battery saver mode.
    fn query_power_state(&self) -> PowerState;
    /// Pump OS events without blocking.
    fn pump_events(&mut self);
    /// Whether the host surface was closed by the compositor (e.g. monitor removed).
    fn should_quit(&self) -> bool {
        false
    }
}

#[cfg(target_os = "linux")]
pub mod linux;
#[cfg(target_os = "linux")]
pub use linux::{
    KdeDesktopHost as PlatformDesktopHost, primary_refresh_rate_hz, primary_screen_size,
    restore_plasma_wallpapers,
};

#[cfg(target_os = "macos")]
pub mod macos;
#[cfg(target_os = "macos")]
pub use macos::{
    MacDesktopHost as PlatformDesktopHost, primary_refresh_rate_hz, primary_screen_size,
};

#[cfg(target_os = "windows")]
pub mod windows;
#[cfg(target_os = "windows")]
pub use windows::{Win11DesktopHost as PlatformDesktopHost, primary_screen_size};
#[cfg(target_os = "windows")]
pub fn primary_refresh_rate_hz() -> u32 {
    60
}
