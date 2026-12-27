use crate::{DesktopHost, PowerState};
use anyhow::{Context, Result, bail};
use raw_window_handle::{
    DisplayHandle, HandleError, HasDisplayHandle, HasWindowHandle, RawDisplayHandle,
    RawWindowHandle, WaylandDisplayHandle, WaylandWindowHandle, WindowHandle,
};
use std::ffi::c_void;
use std::num::NonZeroU32;
use std::os::fd::AsRawFd;
use std::ptr::NonNull;
use std::time::{Duration, Instant};
use wayland_client::{
    Connection, Dispatch, EventQueue, Proxy, QueueHandle, WEnum,
    globals::{GlobalListContents, registry_queue_init},
    protocol::{
        wl_compositor::WlCompositor,
        wl_output,
        wl_output::WlOutput,
        wl_registry::WlRegistry,
        wl_surface::{self, WlSurface},
    },
};
use wayland_protocols::wp::fractional_scale::v1::client::{
    wp_fractional_scale_manager_v1::WpFractionalScaleManagerV1,
    wp_fractional_scale_v1::{Event as FractionalScaleEvent, WpFractionalScaleV1},
};
use wayland_protocols::wp::viewporter::client::{
    wp_viewport::WpViewport, wp_viewporter::WpViewporter,
};
use wayland_protocols_wlr::layer_shell::v1::client::{
    zwlr_layer_shell_v1::{Layer, ZwlrLayerShellV1},
    zwlr_layer_surface_v1::{
        Anchor, Event as LayerSurfaceEvent, KeyboardInteractivity, ZwlrLayerSurfaceV1,
    },
};

use super::plasma::PlasmaSession;

const LAYER_NAMESPACE: &str = "pr2";

struct OutputInfo {
    global_name: u32,
    proxy: WlOutput,
    name: Option<String>,
    width: i32,
    height: i32,
    refresh_mhz: i32,
    scale: i32,
}

struct WaylandState {
    outputs: Vec<OutputInfo>,
    configured: bool,
    closed: bool,
    conn_error: bool,
    logical_w: i32,
    logical_h: i32,
    output_scale: i32,
    surface_preferred_scale: i32,
    fractional_scale: Option<f32>,
    refresh_mhz: i32,
    target_global_name: u32,
    phys_w: i32,
    phys_h: i32,
}

impl WaylandState {
    fn recompute_scale(&self) -> f32 {
        self.fractional_scale.unwrap_or_else(|| {
            self.output_scale
                .max(1)
                .max(self.surface_preferred_scale.max(1)) as f32
        })
    }

    fn update_physical_size(
        &self,
        logical_w: i32,
        logical_h: i32,
        has_viewport: bool,
    ) -> (u32, u32) {
        let factor = self.recompute_scale().max(0.1);
        if has_viewport {
            let approx_w = logical_w.max(1) as f32 * factor;
            let approx_h = logical_h.max(1) as f32 * factor;
            // Prefer the exact native wl_output mode size for full-output surfaces
            // (avoids rounding e.g. 1707 * 1.5 = 2560.5 up to 2561 instead of 2560).
            if self.phys_w > 0
                && self.phys_h > 0
                && (self.phys_w as f32 - approx_w).abs() <= 2.0
                && (self.phys_h as f32 - approx_h).abs() <= 2.0
            {
                (self.phys_w as u32, self.phys_h as u32)
            } else {
                (
                    approx_w.round().max(1.0) as u32,
                    approx_h.round().max(1.0) as u32,
                )
            }
        } else {
            let scale = factor.round().max(1.0) as i32;
            (
                (logical_w.max(1) * scale) as u32,
                (logical_h.max(1) * scale) as u32,
            )
        }
    }
}

impl Dispatch<WlRegistry, GlobalListContents> for WaylandState {
    fn event(
        _: &mut Self,
        _: &WlRegistry,
        _: wayland_client::protocol::wl_registry::Event,
        _: &GlobalListContents,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WlCompositor, ()> for WaylandState {
    fn event(
        _: &mut Self,
        _: &WlCompositor,
        _: wayland_client::protocol::wl_compositor::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WlSurface, ()> for WaylandState {
    fn event(
        state: &mut Self,
        _: &WlSurface,
        event: wl_surface::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wl_surface::Event::PreferredBufferScale { factor } = event {
            state.surface_preferred_scale = factor.max(1);
        }
    }
}

impl Dispatch<WlOutput, u32> for WaylandState {
    fn event(
        state: &mut Self,
        _: &WlOutput,
        event: wl_output::Event,
        udata: &u32,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let Some(out) = state.outputs.iter_mut().find(|o| o.global_name == *udata) {
            match event {
                wl_output::Event::Geometry { .. } => {}
                wl_output::Event::Mode {
                    flags,
                    width,
                    height,
                    refresh,
                } => {
                    if matches!(flags, WEnum::Value(wl_output::Mode::Current)) {
                        out.width = width;
                        out.height = height;
                        out.refresh_mhz = refresh;
                    }
                }
                wl_output::Event::Scale { factor } => {
                    out.scale = factor.max(1);
                }
                wl_output::Event::Name { name } => {
                    out.name = Some(name);
                }
                _ => {}
            }
            // Keep the aggregate integer scale/refresh in sync for the target output only.
            if state.target_global_name == 0 || state.target_global_name == out.global_name {
                state.output_scale = out.scale.max(1);
                state.refresh_mhz = out.refresh_mhz;
                if out.width > 0 && out.height > 0 {
                    state.phys_w = out.width;
                    state.phys_h = out.height;
                }
            }
        }
    }
}

impl Dispatch<wayland_client::protocol::wl_region::WlRegion, ()> for WaylandState {
    fn event(
        _: &mut Self,
        _: &wayland_client::protocol::wl_region::WlRegion,
        _: wayland_client::protocol::wl_region::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZwlrLayerShellV1, ()> for WaylandState {
    fn event(
        _: &mut Self,
        _: &ZwlrLayerShellV1,
        _: wayland_protocols_wlr::layer_shell::v1::client::zwlr_layer_shell_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZwlrLayerSurfaceV1, ()> for WaylandState {
    fn event(
        state: &mut Self,
        layer_surface: &ZwlrLayerSurfaceV1,
        event: LayerSurfaceEvent,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            LayerSurfaceEvent::Configure {
                serial,
                width,
                height,
            } => {
                layer_surface.ack_configure(serial);
                if width > 0 {
                    state.logical_w = width as i32;
                }
                if height > 0 {
                    state.logical_h = height as i32;
                }
                state.configured = true;
            }
            LayerSurfaceEvent::Closed => {
                state.closed = true;
            }
            _ => {}
        }
    }
}

impl Dispatch<WpViewporter, ()> for WaylandState {
    fn event(
        _: &mut Self,
        _: &WpViewporter,
        _: wayland_protocols::wp::viewporter::client::wp_viewporter::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WpViewport, ()> for WaylandState {
    fn event(
        _: &mut Self,
        _: &WpViewport,
        _: wayland_protocols::wp::viewporter::client::wp_viewport::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WpFractionalScaleManagerV1, ()> for WaylandState {
    fn event(
        _: &mut Self,
        _: &WpFractionalScaleManagerV1,
        _: wayland_protocols::wp::fractional_scale::v1::client::wp_fractional_scale_manager_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WpFractionalScaleV1, ()> for WaylandState {
    fn event(
        state: &mut Self,
        _: &WpFractionalScaleV1,
        event: FractionalScaleEvent,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let FractionalScaleEvent::PreferredScale { scale } = event {
            if scale > 0 {
                state.fractional_scale = Some(scale as f32 / 120.0);
            }
        }
    }
}

/// Wayland layer-shell wallpaper host for KDE Plasma 6 (and wlroots compositors).
///
/// Renders on `Layer::Background` with an empty input region so mouse clicks and
/// right-clicks fall through to Plasma. `PlasmaSession` makes Plasma's own
/// desktop window transparent and keeps it stacked above this surface so icons,
/// widgets and context menus remain intact.
pub struct WaylandDesktopHost {
    // Dropped before layer_surface/surface in Drop.
    plasma: Option<PlasmaSession>,
    conn: Connection,
    queue: EventQueue<WaylandState>,
    state: WaylandState,
    surface: WlSurface,
    layer_surface: ZwlrLayerSurfaceV1,
    viewport: Option<WpViewport>,
    frac_scale: Option<WpFractionalScaleV1>,
    _fractional_manager: Option<WpFractionalScaleManagerV1>,
    _viewporter: Option<WpViewporter>,
    _compositor: WlCompositor,
    _output: Option<WlOutput>,
    logical_w: i32,
    logical_h: i32,
    physical_w: u32,
    physical_h: u32,
    applied_buffer_scale: i32,
    created_at: Instant,
    warned_script_dead: bool,
}

impl WaylandDesktopHost {
    pub fn new() -> Result<Self> {
        let conn = Connection::connect_to_env().context("Failed to connect to Wayland display")?;
        let (globals, mut queue) =
            registry_queue_init::<WaylandState>(&conn).context("Failed to read Wayland globals")?;
        let qh = queue.handle();

        let compositor: WlCompositor = globals
            .bind(&qh, 4..=4, ())
            .context("Compositor lacks wl_compositor (v4+)")?;
        let layer_shell: ZwlrLayerShellV1 = globals
            .bind(&qh, 1..=4, ())
            .context("Compositor lacks zwlr_layer_shell_v1 (KDE Plasma Wayland required)")?;
        let viewporter: Option<WpViewporter> = globals.bind(&qh, 1..=1, ()).ok();
        let fractional_manager: Option<WpFractionalScaleManagerV1> =
            globals.bind(&qh, 1..=1, ()).ok();

        let output_globals: Vec<_> = globals
            .contents()
            .clone_list()
            .into_iter()
            .filter(|g| g.interface == "wl_output")
            .collect();
        let mut state = WaylandState {
            outputs: output_globals
                .iter()
                .map(|g| OutputInfo {
                    global_name: g.name,
                    proxy: globals.bind::<WlOutput, _, _>(&qh, 1..=4, g.name).unwrap(),
                    name: None,
                    width: 0,
                    height: 0,
                    refresh_mhz: 60_000,
                    scale: 1,
                })
                .collect(),
            configured: false,
            closed: false,
            conn_error: false,
            logical_w: 0,
            logical_h: 0,
            output_scale: 1,
            surface_preferred_scale: 1,
            fractional_scale: None,
            refresh_mhz: 60_000,
            target_global_name: 0,
            phys_w: 0,
            phys_h: 0,
        };
        if let Err(e) = queue.roundtrip(&mut state) {
            bail!("Wayland initial roundtrip failed: {e}");
        }
        if state.outputs.is_empty() {
            bail!("Wayland compositor reported no outputs");
        }

        let requested = std::env::var("PR2_WAYLAND_OUTPUT").ok();
        let selected_idx = requested
            .as_deref()
            .and_then(|name| {
                state
                    .outputs
                    .iter()
                    .position(|o| o.name.as_deref() == Some(name))
            })
            .unwrap_or(0);
        let selected = &state.outputs[selected_idx];
        let output_name = selected
            .name
            .clone()
            .unwrap_or_else(|| "default".to_string());
        let selected_proxy = selected.proxy.clone();
        let initial_output_scale = selected.scale.max(1);
        let initial_refresh = selected.refresh_mhz.max(1_000);
        state.output_scale = initial_output_scale;
        state.refresh_mhz = initial_refresh;
        state.target_global_name = selected.global_name;
        state.phys_w = selected.width;
        state.phys_h = selected.height;

        let surface = compositor.create_surface(&qh, ());
        let layer_surface = layer_shell.get_layer_surface(
            &surface,
            Some(&selected_proxy),
            Layer::Background,
            LAYER_NAMESPACE.to_string(),
            &qh,
            (),
        );
        layer_surface.set_size(0, 0);
        layer_surface.set_anchor(Anchor::Top | Anchor::Bottom | Anchor::Left | Anchor::Right);
        layer_surface.set_exclusive_zone(-1);
        layer_surface.set_margin(0, 0, 0, 0);
        layer_surface.set_keyboard_interactivity(KeyboardInteractivity::None);

        // Empty input region -> clicks/right-clicks pass straight through to Plasma.
        let empty_region = compositor.create_region(&qh, ());
        surface.set_input_region(Some(&empty_region));
        empty_region.destroy();

        surface.commit();
        queue
            .flush()
            .context("Failed to flush initial Wayland layer-surface commit")?;

        // Bounded wait for the compositor's initial configure event.
        let deadline = Instant::now() + Duration::from_secs(5);
        while !state.configured {
            if state.closed || state.conn_error {
                bail!("Wayland compositor closed pr2 surface before initial configure");
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                bail!("Timed out waiting for layer-shell configure event");
            }
            pump_once(
                &conn,
                &mut queue,
                &mut state,
                remaining.min(Duration::from_millis(100)),
            );
        }

        let viewport: Option<WpViewport> = viewporter
            .as_ref()
            .map(|vp| vp.get_viewport(&surface, &qh, ()));
        let frac_scale: Option<WpFractionalScaleV1> = fractional_manager
            .as_ref()
            .map(|fm| fm.get_fractional_scale(&surface, &qh, ()));

        // Roundtrip once so fractional preferred_scale arrives before sizing wgpu.
        let _ = queue.roundtrip(&mut state);

        let logical_w = state.logical_w.max(1);
        let logical_h = state.logical_h.max(1);
        state.logical_w = logical_w;
        state.logical_h = logical_h;

        let mut host = Self {
            plasma: None,
            conn,
            queue,
            state,
            surface,
            layer_surface,
            viewport,
            frac_scale,
            _fractional_manager: fractional_manager,
            _viewporter: viewporter,
            _compositor: compositor,
            _output: Some(selected_proxy),
            logical_w,
            logical_h,
            physical_w: 1,
            physical_h: 1,
            applied_buffer_scale: 1,
            created_at: Instant::now(),
            warned_script_dead: false,
        };
        host.apply_scaling_state();

        // Only after the layer surface is configured do we make Plasma transparent.
        let plasma = PlasmaSession::begin(&output_name)?;
        host.plasma = Some(plasma);
        log::info!(
            "Wayland wallpaper host on output {output_name}: logical {}x{}, physical {}x{}",
            host.logical_w,
            host.logical_h,
            host.physical_w,
            host.physical_h
        );
        Ok(host)
    }

    fn apply_scaling_state(&mut self) {
        let factor = self.state.recompute_scale().max(0.1);
        if let Some(viewport) = &self.viewport {
            self.surface.set_buffer_scale(1);
            viewport.set_destination(self.logical_w.max(1), self.logical_h.max(1));
            self.applied_buffer_scale = 1;
        } else {
            let scale = factor.round().max(1.0) as i32;
            if scale != self.applied_buffer_scale {
                self.surface.set_buffer_scale(scale);
                self.applied_buffer_scale = scale;
            }
        }
        let (pw, ph) = self.state.update_physical_size(
            self.logical_w,
            self.logical_h,
            self.viewport.is_some(),
        );
        self.physical_w = pw;
        self.physical_h = ph;
        self.surface.commit();
        let _ = self.queue.flush();
    }

    pub fn max_refresh_rate(&self) -> u32 {
        (self.state.refresh_mhz.max(1_000) / 1_000).max(1) as u32
    }
}

fn pump_once(
    conn: &Connection,
    queue: &mut EventQueue<WaylandState>,
    state: &mut WaylandState,
    timeout: Duration,
) {
    let _ = queue.dispatch_pending(state);
    let Some(guard) = queue.prepare_read() else {
        let _ = queue.dispatch_pending(state);
        return;
    };
    let fd = guard.connection_fd().as_raw_fd();
    let mut pfd = libc::pollfd {
        fd,
        events: libc::POLLIN,
        revents: 0,
    };
    let ret = unsafe { libc::poll(&mut pfd, 1, timeout.as_millis().min(2000) as libc::c_int) };
    if ret > 0 && (pfd.revents & (libc::POLLIN | libc::POLLERR | libc::POLLHUP)) != 0 {
        if guard.read().is_err() {
            state.conn_error = true;
        }
    }
    // Dropping guard without read() cancels prepared read cleanly.
    let _ = conn.backend().dispatch_inner_queue();
    let _ = queue.dispatch_pending(state);
    let _ = queue.flush();
}

impl DesktopHost for WaylandDesktopHost {
    fn drawable_size(&self) -> (u32, u32) {
        (self.physical_w.max(1), self.physical_h.max(1))
    }

    fn max_refresh_rate(&self) -> u32 {
        WaylandDesktopHost::max_refresh_rate(self)
    }

    fn poll_cursor_normalized(&self) -> (f32, f32) {
        if let Some(plasma) = &self.plasma {
            let report = plasma.report_state();
            if report
                .at
                .is_some_and(|t| t.elapsed() < Duration::from_secs(10))
            {
                return (report.cursor_nx, report.cursor_ny);
            }
        }
        (0.0, 0.0)
    }

    fn query_power_state(&self) -> PowerState {
        self.plasma
            .as_ref()
            .map(|p| p.query_power_state())
            .unwrap_or(PowerState::Active)
    }

    fn pump_events(&mut self) {
        pump_once(&self.conn, &mut self.queue, &mut self.state, Duration::ZERO);

        if self.state.logical_w > 0 && self.state.logical_h > 0 {
            let lw = self.state.logical_w;
            let lh = self.state.logical_h;
            let (pw, ph) = self
                .state
                .update_physical_size(lw, lh, self.viewport.is_some());
            if lw != self.logical_w
                || lh != self.logical_h
                || (pw, ph) != (self.physical_w, self.physical_h)
            {
                self.logical_w = lw;
                self.logical_h = lh;
                self.apply_scaling_state();
            }
        }

        if !self.warned_script_dead
            && self.created_at.elapsed() > Duration::from_secs(8)
            && self.plasma.as_ref().is_some_and(|p| !p.is_script_alive())
        {
            self.warned_script_dead = true;
            log::warn!(
                "pr2 KWin helper script has not reported cursor/stacking state; \
                 check KWin scripting support"
            );
        }
    }

    fn should_quit(&self) -> bool {
        self.state.closed || self.state.conn_error
    }
}

impl HasWindowHandle for WaylandDesktopHost {
    fn window_handle(&self) -> std::result::Result<WindowHandle<'_>, HandleError> {
        let proxy_ptr = self.surface.id().as_ptr() as *mut c_void;
        let ptr = NonNull::new(proxy_ptr).ok_or(HandleError::Unavailable)?;
        let handle = WaylandWindowHandle::new(ptr);
        Ok(unsafe { WindowHandle::borrow_raw(RawWindowHandle::Wayland(handle)) })
    }
}

impl HasDisplayHandle for WaylandDesktopHost {
    fn display_handle(&self) -> std::result::Result<DisplayHandle<'_>, HandleError> {
        let raw_display = self.conn.backend().display_ptr() as *mut c_void;
        let ptr = NonNull::new(raw_display).ok_or(HandleError::Unavailable)?;
        let handle = WaylandDisplayHandle::new(ptr);
        Ok(unsafe { DisplayHandle::borrow_raw(RawDisplayHandle::Wayland(handle)) })
    }
}

impl Drop for WaylandDesktopHost {
    fn drop(&mut self) {
        // Restore Plasma's opaque wallpaper and unload the KWin script first,
        // while our surface is still below Plasma and never exposes a gap.
        drop(self.plasma.take());
        if let Some(f) = self.frac_scale.take() {
            f.destroy();
        }
        if let Some(v) = self.viewport.take() {
            v.destroy();
        }
        self.layer_surface.destroy();
        // Do not destroy wl_surface explicitly here: dropping the Wayland
        // connection right after this closes the socket and lets the server
        // clean up every proxy in order without risking a use-after-free.
        let _ = self.queue.flush();
    }
}

/// Non-window query of the primary (or PR2_WAYLAND_OUTPUT) Wayland output for
/// `pr2-app` screen-size and refresh-rate helpers.
pub fn primary_output_info() -> Option<((u32, u32), u32, String)> {
    let conn = Connection::connect_to_env().ok()?;
    let (globals, mut queue) = registry_queue_init::<WaylandState>(&conn).ok()?;
    let qh = queue.handle();
    let mut state = WaylandState {
        outputs: globals
            .contents()
            .clone_list()
            .into_iter()
            .filter(|g| g.interface == "wl_output")
            .filter_map(|g| {
                let proxy = globals.bind::<WlOutput, _, _>(&qh, 1..=4, g.name).ok()?;
                Some(OutputInfo {
                    global_name: g.name,
                    proxy,
                    name: None,
                    width: 0,
                    height: 0,
                    refresh_mhz: 60_000,
                    scale: 1,
                })
            })
            .collect(),
        configured: true,
        closed: false,
        conn_error: false,
        logical_w: 0,
        logical_h: 0,
        output_scale: 1,
        surface_preferred_scale: 1,
        fractional_scale: None,
        refresh_mhz: 60_000,
        target_global_name: 0,
        phys_w: 0,
        phys_h: 0,
    };
    queue.roundtrip(&mut state).ok()?;
    let requested = std::env::var("PR2_WAYLAND_OUTPUT").ok();
    let selected = requested
        .as_deref()
        .and_then(|name| {
            state
                .outputs
                .iter()
                .find(|o| o.name.as_deref() == Some(name))
        })
        .or_else(|| state.outputs.first())?;
    let w = NonZeroU32::new(selected.width.max(1) as u32)?.get();
    let h = NonZeroU32::new(selected.height.max(1) as u32)?.get();
    let hz = (selected.refresh_mhz.max(1_000) / 1_000) as u32;
    let name = selected
        .name
        .clone()
        .unwrap_or_else(|| "default".to_string());
    Some(((w, h), hz.max(1), name))
}
