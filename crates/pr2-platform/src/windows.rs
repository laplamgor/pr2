use crate::{DesktopHost, PowerState};
use anyhow::{Context, Result};
use raw_window_handle::{
    DisplayHandle, HandleError, HasDisplayHandle, HasWindowHandle, RawDisplayHandle,
    RawWindowHandle, Win32WindowHandle, WindowHandle, WindowsDisplayHandle,
};
use std::num::NonZeroIsize;
use windows::Win32::Foundation::{HWND, LPARAM, POINT, RECT};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Power::{GetSystemPowerStatus, SYSTEM_POWER_STATUS};
use windows::Win32::UI::Shell::{
    QUNS_BUSY, QUNS_NOT_PRESENT, QUNS_PRESENTATION_MODE, QUNS_RUNNING_D3D_FULL_SCREEN,
    SHQueryUserNotificationState,
};
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DispatchMessageW, EnumChildWindows, FindWindowExW, FindWindowW, GetCursorPos,
    GetSystemMetrics, GetWindowRect, HWND_BOTTOM, MSG, PM_REMOVE, PeekMessageW, SM_CXSCREEN,
    SM_CYSCREEN, SMTO_NORMAL, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, SendMessageTimeoutW,
    SetLayeredWindowAttributes, SetParent, SetWindowPos, ShowWindow, TranslateMessage,
    WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TRANSPARENT, WS_POPUP, WS_VISIBLE,
    LWA_ALPHA, SW_SHOWNOACTIVATE,
};
use windows::core::{BOOL, w};

/// Native Windows 11 (24H2 / 25H2+) desktop wallpaper host.
/// Uses the raised-desktop hierarchy inside `Progman`:
///   Progman -> SHELLDLL_DefView (icons) -> [pr2 render window] -> WorkerW (static wallpaper).
pub struct Win11DesktopHost {
    hwnd: HWND,
    width: u32,
    height: u32,
}

/// Primary monitor physical pixel dimensions `(width, height)`.
pub fn primary_screen_size() -> (u32, u32) {
    let w = unsafe { GetSystemMetrics(SM_CXSCREEN) };
    let h = unsafe { GetSystemMetrics(SM_CYSCREEN) };
    if w > 0 && h > 0 {
        (w as u32, h as u32)
    } else {
        (1920, 1080)
    }
}

impl Win11DesktopHost {
    pub fn new() -> Result<Self> {
        unsafe {
            let h_progman = FindWindowW(w!("Progman"), None)
                .context("Could not find Progman window")?;

            // Trigger Windows 11 24H2+ raised desktop layout.
            let mut _result = 0usize;
            let _ = SendMessageTimeoutW(
                h_progman,
                0x052C,
                windows::Win32::Foundation::WPARAM(0x0D),
                LPARAM(0x01),
                SMTO_NORMAL,
                1000,
                Some(&mut _result),
            );

            let h_shell_view = FindWindowExW(Some(h_progman), None, w!("SHELLDLL_DefView"), None)
                .unwrap_or_default();
            let h_worker_w = find_child_worker_w(h_progman);

            let mut rect = RECT::default();
            let _ = GetWindowRect(h_progman, &mut rect);
            let width = (rect.right - rect.left).max(GetSystemMetrics(SM_CXSCREEN)) as u32;
            let height = (rect.bottom - rect.top).max(GetSystemMetrics(SM_CYSCREEN)) as u32;

            let h_instance = GetModuleHandleW(None)?;
            let ex_style =
                WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW;
            let hwnd = CreateWindowExW(
                ex_style,
                w!("Static"),
                w!("pr2_wallpaper"),
                WS_POPUP | WS_VISIBLE,
                0,
                0,
                width as i32,
                height as i32,
                None,
                None,
                Some(h_instance.into()),
                None,
            )?;

            let _ = SetLayeredWindowAttributes(hwnd, windows::Win32::Foundation::COLORREF(0), 255, LWA_ALPHA);
            let _ = SetParent(hwnd, Some(h_progman));

            // Place strictly below desktop icons (`SHELLDLL_DefView`) and above static `WorkerW`.
            if !h_shell_view.0.is_null() {
                let _ = SetWindowPos(hwnd, Some(h_shell_view), 0, 0, width as i32, height as i32, SWP_NOACTIVATE);
            } else {
                let _ = SetWindowPos(hwnd, Some(HWND_BOTTOM), 0, 0, width as i32, height as i32, SWP_NOACTIVATE);
            }
            if !h_worker_w.0.is_null() {
                let _ = SetWindowPos(h_worker_w, Some(hwnd), 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE);
            }

            let _ = ShowWindow(hwnd, SW_SHOWNOACTIVATE);
            Ok(Self { hwnd, width, height })
        }
    }
}

unsafe extern "system" fn enum_worker_proc(hwnd: HWND, lparam: LPARAM) -> BOOL {
    let mut class_name = [0u16; 32];
    let len = windows::Win32::UI::WindowsAndMessaging::GetClassNameW(hwnd, &mut class_name);
    if len > 0 && &class_name[..len as usize] == "WorkerW".encode_utf16().collect::<Vec<_>>().as_slice() {
        let out = lparam.0 as *mut HWND;
        *out = hwnd;
        return BOOL(0);
    }
    BOOL(1)
}

unsafe fn find_child_worker_w(parent: HWND) -> HWND {
    let mut found = HWND::default();
    let _ = EnumChildWindows(Some(parent), Some(enum_worker_proc), LPARAM(&mut found as *mut HWND as isize));
    found
}

impl DesktopHost for Win11DesktopHost {
    fn drawable_size(&self) -> (u32, u32) {
        (self.width.max(1), self.height.max(1))
    }

    fn poll_cursor_normalized(&self) -> (f32, f32) {
        let mut pt = POINT::default();
        if unsafe { GetCursorPos(&mut pt) }.is_ok() {
            let nx = (pt.x as f32 / self.width.max(1) as f32) * 2.0 - 1.0;
            let ny = (pt.y as f32 / self.height.max(1) as f32) * 2.0 - 1.0;
            (nx.clamp(-1.0, 1.0), ny.clamp(-1.0, 1.0))
        } else {
            (0.0, 0.0)
        }
    }

    fn query_power_state(&self) -> PowerState {
        let mut sps = SYSTEM_POWER_STATUS::default();
        if unsafe { GetSystemPowerStatus(&mut sps) }.is_ok() && sps.SystemStatusFlag == 1 {
            return PowerState::LowPower;
        }
        if let Ok(state) = unsafe { SHQueryUserNotificationState() } {
            if state == QUNS_RUNNING_D3D_FULL_SCREEN
                || state == QUNS_BUSY
                || state == QUNS_PRESENTATION_MODE
            {
                return PowerState::FullscreenApp;
            }
            if state == QUNS_NOT_PRESENT {
                return PowerState::Sleeping;
            }
        }
        PowerState::Active
    }

    fn pump_events(&mut self) {
        unsafe {
            let mut msg = MSG::default();
            while PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE).as_bool() {
                let _ = TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }
    }
}

impl HasWindowHandle for Win11DesktopHost {
    fn window_handle(&self) -> std::result::Result<WindowHandle<'_>, HandleError> {
        let raw = NonZeroIsize::new(self.hwnd.0 as isize).expect("HWND is non-null");
        let handle = Win32WindowHandle::new(raw);
        Ok(unsafe { WindowHandle::borrow_raw(RawWindowHandle::Win32(handle)) })
    }
}

impl HasDisplayHandle for Win11DesktopHost {
    fn display_handle(&self) -> std::result::Result<DisplayHandle<'_>, HandleError> {
        let handle = WindowsDisplayHandle::new();
        Ok(unsafe { DisplayHandle::borrow_raw(RawDisplayHandle::Windows(handle)) })
    }
}
