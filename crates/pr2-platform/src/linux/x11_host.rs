use crate::{DesktopHost, PowerState};
use anyhow::{Result, bail};
use raw_window_handle::{
    DisplayHandle, HandleError, HasDisplayHandle, HasWindowHandle, RawDisplayHandle,
    RawWindowHandle, WindowHandle, XlibDisplayHandle, XlibWindowHandle,
};
use std::ffi::{CString, c_void};
use std::ptr::{NonNull, null};
use std::time::Duration;
use x11::xlib::{self, Atom, Window};

use super::plasma::PlasmaSession;

unsafe fn atom(dpy: *mut xlib::Display, name: &str) -> Atom {
    let c = CString::new(name).expect("atom name without NUL");
    unsafe { xlib::XInternAtom(dpy, c.as_ptr(), 0) }
}

unsafe fn set_cardinal_property(
    dpy: *mut xlib::Display,
    window: Window,
    name: &str,
    values: &[u32],
) {
    let prop = unsafe { atom(dpy, name) };
    unsafe {
        xlib::XChangeProperty(
            dpy,
            window,
            prop,
            xlib::XA_CARDINAL,
            32,
            xlib::PropModeReplace,
            values.as_ptr() as *const u8,
            values.len() as i32,
        );
    }
}

/// X11 desktop wallpaper host (`_NET_WM_WINDOW_TYPE_DESKTOP` at the bottom of
/// the stack). Combined with the transparent Plasma wallpaper type and the KWin
/// stacking helper so Plasma icons and context menus stay above pr2.
pub struct X11DesktopHost {
    plasma: Option<PlasmaSession>,
    dpy: *mut xlib::Display,
    window: Window,
    screen: i32,
    width: u32,
    height: u32,
}

impl X11DesktopHost {
    pub fn new() -> Result<Self> {
        unsafe {
            let dpy = xlib::XOpenDisplay(null());
            if dpy.is_null() {
                bail!("Failed to open X11 display (DISPLAY not reachable)");
            }
            let screen = xlib::XDefaultScreen(dpy);
            let root = xlib::XDefaultRootWindow(dpy);
            let width = xlib::XDisplayWidth(dpy, screen).max(1) as u32;
            let height = xlib::XDisplayHeight(dpy, screen).max(1) as u32;

            let window = xlib::XCreateSimpleWindow(dpy, root, 0, 0, width, height, 0, 0, 0);
            if window == 0 {
                xlib::XCloseDisplay(dpy);
                bail!("Failed to create X11 desktop window");
            }

            let title = CString::new("pr2").unwrap();
            xlib::XStoreName(dpy, window, title.as_ptr());

            let res_name = CString::new("pr2").unwrap();
            let res_class = CString::new("pr2").unwrap();
            let mut class_hint = xlib::XClassHint {
                res_name: res_name.as_ptr() as *mut std::ffi::c_char,
                res_class: res_class.as_ptr() as *mut std::ffi::c_char,
            };
            xlib::XSetClassHint(dpy, window, &mut class_hint);

            // Window type: _NET_WM_WINDOW_TYPE_DESKTOP.
            let desktop_type = atom(dpy, "_NET_WM_WINDOW_TYPE_DESKTOP");
            set_cardinal_property(dpy, window, "_NET_WM_WINDOW_TYPE", &[desktop_type as u32]);

            // Stay below other windows, out of taskbar and pager.
            let states = [
                atom(dpy, "_NET_WM_STATE_BELOW") as u32,
                atom(dpy, "_NET_WM_STATE_SKIP_TASKBAR") as u32,
                atom(dpy, "_NET_WM_STATE_SKIP_PAGER") as u32,
                atom(dpy, "_NET_WM_STATE_STICKY") as u32,
            ];
            set_cardinal_property(dpy, window, "_NET_WM_STATE", &states);

            // Undecorated window (Motif WM hints: flags=2 decorations, value=0).
            let motif = atom(dpy, "_MOTIF_WM_HINTS");
            let hints: [u32; 5] = [2, 0, 0, 0, 0];
            xlib::XChangeProperty(
                dpy,
                window,
                motif,
                motif,
                32,
                xlib::PropModeReplace,
                hints.as_ptr() as *const u8,
                hints.len() as i32,
            );

            xlib::XSelectInput(dpy, window, xlib::StructureNotifyMask);
            xlib::XMapWindow(dpy, window);
            xlib::XLowerWindow(dpy, window);
            xlib::XFlush(dpy);

            // Create the X11 window before making Plasma transparent so the
            // handoff from static wallpaper to pr2 is seamless.
            let plasma = PlasmaSession::begin("")?;

            Ok(Self {
                plasma: Some(plasma),
                dpy,
                window,
                screen,
                width,
                height,
            })
        }
    }
}

impl DesktopHost for X11DesktopHost {
    fn drawable_size(&self) -> (u32, u32) {
        (self.width.max(1), self.height.max(1))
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
        let mut root_ret: Window = 0;
        let mut child_ret: Window = 0;
        let mut root_x = 0;
        let mut root_y = 0;
        let mut win_x = 0;
        let mut win_y = 0;
        let mut mask = 0;
        unsafe {
            if xlib::XQueryPointer(
                self.dpy,
                xlib::XDefaultRootWindow(self.dpy),
                &mut root_ret,
                &mut child_ret,
                &mut root_x,
                &mut root_y,
                &mut win_x,
                &mut win_y,
                &mut mask,
            ) != 0
            {
                let nx = (root_x as f32 / self.width.max(1) as f32) * 2.0 - 1.0;
                let ny = (root_y as f32 / self.height.max(1) as f32) * 2.0 - 1.0;
                return (nx.clamp(-1.0, 1.0), ny.clamp(-1.0, 1.0));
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
        unsafe {
            while xlib::XPending(self.dpy) > 0 {
                let mut ev: xlib::XEvent = std::mem::zeroed();
                xlib::XNextEvent(self.dpy, &mut ev);
                let ty = ev.type_;
                if ty == xlib::ConfigureNotify {
                    let cfg = ev.configure;
                    if cfg.width > 0 && cfg.height > 0 {
                        self.width = cfg.width as u32;
                        self.height = cfg.height as u32;
                    }
                } else if ty == xlib::MapNotify {
                    xlib::XLowerWindow(self.dpy, self.window);
                }
            }
            xlib::XFlush(self.dpy);
        }
    }
}

impl HasWindowHandle for X11DesktopHost {
    fn window_handle(&self) -> std::result::Result<WindowHandle<'_>, HandleError> {
        let mut handle = XlibWindowHandle::new(self.window);
        handle.visual_id = 0;
        Ok(unsafe { WindowHandle::borrow_raw(RawWindowHandle::Xlib(handle)) })
    }
}

impl HasDisplayHandle for X11DesktopHost {
    fn display_handle(&self) -> std::result::Result<DisplayHandle<'_>, HandleError> {
        let display = NonNull::new(self.dpy as *mut c_void);
        let handle = XlibDisplayHandle::new(display, self.screen);
        Ok(unsafe { DisplayHandle::borrow_raw(RawDisplayHandle::Xlib(handle)) })
    }
}

impl Drop for X11DesktopHost {
    fn drop(&mut self) {
        drop(self.plasma.take());
        unsafe {
            xlib::XDestroyWindow(self.dpy, self.window);
            xlib::XCloseDisplay(self.dpy);
        }
    }
}

/// X11 root screen dimensions `(width, height)` for helper queries.
pub fn primary_x11_info() -> Option<((u32, u32), u32)> {
    unsafe {
        let dpy = xlib::XOpenDisplay(null());
        if dpy.is_null() {
            return None;
        }
        let screen = xlib::XDefaultScreen(dpy);
        let w = xlib::XDisplayWidth(dpy, screen).max(1) as u32;
        let h = xlib::XDisplayHeight(dpy, screen).max(1) as u32;
        xlib::XCloseDisplay(dpy);
        Some(((w, h), 60))
    }
}
