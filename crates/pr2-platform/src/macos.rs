use crate::{DesktopHost, PowerState};
use anyhow::{Context, Result};
use objc2::rc::Retained;
use objc2::{MainThreadMarker, MainThreadOnly};
use objc2_app_kit::{
    NSApplication, NSApplicationActivationPolicy, NSBackingStoreType, NSColor, NSEvent,
    NSScreen, NSView, NSWindow, NSWindowCollectionBehavior, NSWindowStyleMask,
};
use objc2_core_graphics::{CGWindowLevelForKey, CGWindowLevelKey};
use objc2_foundation::{NSDate, NSDefaultRunLoopMode, NSPoint, NSProcessInfo, NSRect, NSRunLoop};
use raw_window_handle::{
    AppKitDisplayHandle, AppKitWindowHandle, DisplayHandle, HandleError, HasDisplayHandle,
    HasWindowHandle, RawDisplayHandle, RawWindowHandle, WindowHandle,
};
use std::ptr::NonNull;

/// Native macOS (Apple Silicon+) desktop wallpaper host using AppKit `NSWindow`.
/// Places a borderless Metal-backed window at `CGWindowLevelForKey(.desktopWindow) + 1`:
/// above the static system wallpaper, below Finder desktop icons & widgets.
pub struct MacDesktopHost {
    mtm: MainThreadMarker,
    _window: Retained<NSWindow>,
    content_view: Retained<NSView>,
    screen_frame: NSRect,
    backing_scale: f64,
    max_fps: u32,
}

/// Detect the main display's maximum refresh rate (e.g. 120 Hz on ProMotion).
pub fn primary_refresh_rate_hz() -> u32 {
    MainThreadMarker::new()
        .and_then(NSScreen::mainScreen)
        .map(|s| (s.maximumFramesPerSecond() as u32).clamp(30, 240))
        .unwrap_or(60)
}

/// Primary monitor physical pixel dimensions `(width, height)`.
pub fn primary_screen_size() -> (u32, u32) {
    MainThreadMarker::new()
        .and_then(NSScreen::mainScreen)
        .map(|s| {
            let f = s.frame();
            let scale = s.backingScaleFactor();
            let w = (f.size.width * scale).round().max(1.0) as u32;
            let h = (f.size.height * scale).round().max(1.0) as u32;
            (w, h)
        })
        .unwrap_or((1920, 1080))
}

impl MacDesktopHost {
    pub fn new() -> Result<Self> {
        let mtm = MainThreadMarker::new()
            .context("MacDesktopHost must be initialized on the main thread")?;

        let app = NSApplication::sharedApplication(mtm);
        // Accessory policy: no Dock icon, no app menu stealing focus.
        app.setActivationPolicy(NSApplicationActivationPolicy::Accessory);
        app.finishLaunching();

        let screen = NSScreen::mainScreen(mtm).context("No main NSScreen available")?;
        let screen_frame = screen.frame();
        let backing_scale = screen.backingScaleFactor();
        let max_fps = (screen.maximumFramesPerSecond() as u32).clamp(30, 240);

        let window = unsafe {
            NSWindow::initWithContentRect_styleMask_backing_defer(
                NSWindow::alloc(mtm),
                screen_frame,
                NSWindowStyleMask::Borderless,
                NSBackingStoreType::Buffered,
                false,
            )
        };

        // Sit directly above static wallpaper and safely below desktop icons/widgets.
        let desktop_level = CGWindowLevelForKey(CGWindowLevelKey::DesktopWindowLevelKey);
        window.setLevel((desktop_level + 1) as isize);

        // Stay pinned across Spaces/Mission Control and keep out of Cmd+Tab switcher.
        window.setCollectionBehavior(
            NSWindowCollectionBehavior::CanJoinAllSpaces
                | NSWindowCollectionBehavior::Stationary
                | NSWindowCollectionBehavior::IgnoresCycle
                | NSWindowCollectionBehavior::FullScreenNone,
        );

        // Preserve Sonoma/Sequoia/Tahoe "Click wallpaper to reveal desktop" and Finder clicks.
        window.setIgnoresMouseEvents(true);
        window.setHasShadow(false);
        window.setOpaque(false);
        window.setBackgroundColor(Some(&NSColor::clearColor()));
        unsafe {
            window.setReleasedWhenClosed(false);
        }

        let content_view = window
            .contentView()
            .context("NSWindow missing contentView")?;
        content_view.setWantsLayer(true);

        window.orderFrontRegardless();

        Ok(Self {
            mtm,
            _window: window,
            content_view,
            screen_frame,
            backing_scale,
            max_fps,
        })
    }
}

impl DesktopHost for MacDesktopHost {
    fn drawable_size(&self) -> (u32, u32) {
        let w = (self.screen_frame.size.width * self.backing_scale).round().max(1.0) as u32;
        let h = (self.screen_frame.size.height * self.backing_scale).round().max(1.0) as u32;
        (w, h)
    }

    fn max_refresh_rate(&self) -> u32 {
        self.max_fps
    }

    fn poll_cursor_normalized(&self) -> (f32, f32) {
        // Zero Accessibility / Input Monitoring permissions required.
        let pt: NSPoint = NSEvent::mouseLocation();
        let w = self.screen_frame.size.width.max(1.0);
        let h = self.screen_frame.size.height.max(1.0);
        let nx = ((pt.x - self.screen_frame.origin.x) / w) * 2.0 - 1.0;
        let ny = ((pt.y - self.screen_frame.origin.y) / h) * 2.0 - 1.0;
        (nx.clamp(-1.0, 1.0) as f32, (-ny).clamp(-1.0, 1.0) as f32)
    }

    fn query_power_state(&self) -> PowerState {
        let proc_info = NSProcessInfo::processInfo();
        if proc_info.isLowPowerModeEnabled() {
            return PowerState::LowPower;
        }
        PowerState::Active
    }

    fn pump_events(&mut self) {
        let _ = self.mtm;
        let run_loop = NSRunLoop::currentRunLoop();
        let now = NSDate::date();
        unsafe {
            run_loop.runMode_beforeDate(NSDefaultRunLoopMode, &now);
        }
    }
}

impl HasWindowHandle for MacDesktopHost {
    fn window_handle(&self) -> std::result::Result<WindowHandle<'_>, HandleError> {
        let ptr = Retained::as_ptr(&self.content_view) as *mut std::ffi::c_void;
        let ns_view = NonNull::new(ptr).expect("NSView pointer is non-null");
        let handle = AppKitWindowHandle::new(ns_view);
        Ok(unsafe { WindowHandle::borrow_raw(RawWindowHandle::AppKit(handle)) })
    }
}

impl HasDisplayHandle for MacDesktopHost {
    fn display_handle(&self) -> std::result::Result<DisplayHandle<'_>, HandleError> {
        let handle = AppKitDisplayHandle::new();
        Ok(unsafe { DisplayHandle::borrow_raw(RawDisplayHandle::AppKit(handle)) })
    }
}
