mod plasma;
pub mod wayland_host;
pub mod x11_host;

use crate::{DesktopHost, PowerState};
use anyhow::Result;
use raw_window_handle::{
    DisplayHandle, HandleError, HasDisplayHandle, HasWindowHandle, WindowHandle,
};
use std::sync::OnceLock;

pub use plasma::PlasmaSession;

/// Linux desktop wallpaper host for KDE Plasma 6 on Wayland (preferred) or X11.
pub enum KdeDesktopHost {
    Wayland(wayland_host::WaylandDesktopHost),
    X11(x11_host::X11DesktopHost),
}

impl KdeDesktopHost {
    pub fn new() -> Result<Self> {
        let session_type = std::env::var("XDG_SESSION_TYPE").unwrap_or_default();
        let has_wayland = std::env::var_os("WAYLAND_DISPLAY").is_some();
        let has_x11 = std::env::var_os("DISPLAY").is_some();

        if has_wayland && session_type != "x11" {
            match wayland_host::WaylandDesktopHost::new() {
                Ok(host) => return Ok(Self::Wayland(host)),
                Err(err) => {
                    // On a native Plasma Wayland session, an X11 window would only
                    // be an XWayland window and cannot act as the desktop below
                    // plasmashell. Surface the Wayland error directly instead.
                    if session_type == "wayland" || !has_x11 {
                        return Err(err);
                    }
                    log::warn!("Wayland wallpaper host failed ({err:#}); falling back to X11");
                }
            }
        }
        if has_x11 {
            return x11_host::X11DesktopHost::new().map(Self::X11);
        }
        bail_no_session()
    }
}

fn bail_no_session() -> Result<KdeDesktopHost> {
    anyhow::bail!(
        "No usable Wayland or X11 display found for KDE Plasma wallpaper host. \
         Run inside a KDE Plasma Wayland or X11 session."
    )
}

impl DesktopHost for KdeDesktopHost {
    fn drawable_size(&self) -> (u32, u32) {
        match self {
            Self::Wayland(h) => h.drawable_size(),
            Self::X11(h) => h.drawable_size(),
        }
    }

    fn max_refresh_rate(&self) -> u32 {
        match self {
            Self::Wayland(h) => h.max_refresh_rate(),
            Self::X11(h) => h.max_refresh_rate(),
        }
    }

    fn poll_cursor_normalized(&self) -> (f32, f32) {
        match self {
            Self::Wayland(h) => h.poll_cursor_normalized(),
            Self::X11(h) => h.poll_cursor_normalized(),
        }
    }

    fn query_power_state(&self) -> PowerState {
        match self {
            Self::Wayland(h) => h.query_power_state(),
            Self::X11(h) => h.query_power_state(),
        }
    }

    fn pump_events(&mut self) {
        match self {
            Self::Wayland(h) => h.pump_events(),
            Self::X11(h) => h.pump_events(),
        }
    }

    fn should_quit(&self) -> bool {
        match self {
            Self::Wayland(h) => h.should_quit(),
            Self::X11(h) => h.should_quit(),
        }
    }
}

impl HasWindowHandle for KdeDesktopHost {
    fn window_handle(&self) -> std::result::Result<WindowHandle<'_>, HandleError> {
        match self {
            Self::Wayland(h) => h.window_handle(),
            Self::X11(h) => h.window_handle(),
        }
    }
}

impl HasDisplayHandle for KdeDesktopHost {
    fn display_handle(&self) -> std::result::Result<DisplayHandle<'_>, HandleError> {
        match self {
            Self::Wayland(h) => h.display_handle(),
            Self::X11(h) => h.display_handle(),
        }
    }
}

fn screen_and_refresh() -> &'static ((u32, u32), u32) {
    static CACHE: OnceLock<((u32, u32), u32)> = OnceLock::new();
    CACHE.get_or_init(|| {
        if let Some((size, hz, _)) = wayland_host::primary_output_info() {
            return (size, hz);
        }
        if let Some(info) = x11_host::primary_x11_info() {
            return info;
        }
        ((1920, 1080), 60)
    })
}

pub fn primary_screen_size() -> (u32, u32) {
    screen_and_refresh().0
}

pub fn primary_refresh_rate_hz() -> u32 {
    screen_and_refresh().1
}

/// Restore Plasma desktops switched to pr2's transparent wallpaper back to their
/// previous wallpaper plugin. Safe to call even when no daemon is running.
pub fn restore_plasma_wallpapers() -> Result<String> {
    PlasmaSession::restore_wallpapers_now()
}
