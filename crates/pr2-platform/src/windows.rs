use crate::{DesktopHost, PowerState};
use anyhow::{Context, Result};
use raw_window_handle::{
    DisplayHandle, HandleError, HasDisplayHandle, HasWindowHandle, RawDisplayHandle,
    RawWindowHandle, Win32WindowHandle, WindowHandle, WindowsDisplayHandle,
};
use std::num::NonZeroIsize;
use std::sync::Once;
use windows::Win32::Foundation::{
    CloseHandle, ERROR_PIPE_BUSY, ERROR_PIPE_CONNECTED, GENERIC_READ, GENERIC_WRITE, HANDLE, HWND,
    LPARAM, LRESULT, POINT, RECT, WPARAM,
};
use windows::Win32::Graphics::Gdi::{
    DEVMODEW, ENUM_CURRENT_SETTINGS, EnumDisplayMonitors, EnumDisplaySettingsW, GetMonitorInfoW,
    HDC, HMONITOR, MONITORINFO,
};
use windows::Win32::Storage::FileSystem::{
    CreateFileW, FILE_ATTRIBUTE_NORMAL, FILE_SHARE_NONE, FlushFileBuffers, OPEN_EXISTING,
    PIPE_ACCESS_DUPLEX, ReadFile, WriteFile,
};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Pipes::{
    ConnectNamedPipe, CreateNamedPipeW, DisconnectNamedPipe, PIPE_READMODE_BYTE, PIPE_TYPE_BYTE,
    PIPE_UNLIMITED_INSTANCES, PIPE_WAIT, WaitNamedPipeW,
};
use windows::Win32::System::Power::{GetSystemPowerStatus, SYSTEM_POWER_STATUS};
use windows::Win32::UI::HiDpi::{
    DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetProcessDpiAwarenessContext,
};
use windows::Win32::UI::Shell::{
    QUNS_NOT_PRESENT, QUNS_PRESENTATION_MODE, QUNS_RUNNING_D3D_FULL_SCREEN,
    SHQueryUserNotificationState,
};
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, EnumChildWindows,
    EnumWindows, FindWindowExW, FindWindowW, GetClassNameW, GetCursorPos, GetSystemMetrics,
    GetWindowRect, HTTRANSPARENT, HWND_BOTTOM, MSG, PM_REMOVE, PeekMessageW, RegisterClassW,
    SM_CXSCREEN, SM_CXVIRTUALSCREEN, SM_CYSCREEN, SM_CYVIRTUALSCREEN, SM_XVIRTUALSCREEN,
    SM_YVIRTUALSCREEN, SMTO_NORMAL, SW_SHOWNOACTIVATE, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE,
    SendMessageTimeoutW, SetWindowPos, ShowWindow, TranslateMessage, WM_ERASEBKGND, WM_NCHITTEST,
    WNDCLASSW, WS_CHILD, WS_CLIPCHILDREN, WS_CLIPSIBLINGS, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW,
    WS_EX_TRANSPARENT, WS_VISIBLE,
};
use windows::core::{BOOL, HSTRING, w};

static DPI_INIT: Once = Once::new();
static CLASS_INIT: Once = Once::new();

fn ensure_dpi_aware() {
    DPI_INIT.call_once(|| unsafe {
        let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    });
}

unsafe extern "system" fn wallpaper_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    match msg {
        WM_ERASEBKGND => LRESULT(1),
        WM_NCHITTEST => LRESULT(HTTRANSPARENT as isize),
        _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
    }
}

fn ensure_window_class(h_instance: windows::Win32::Foundation::HMODULE) {
    CLASS_INIT.call_once(|| unsafe {
        let wc = WNDCLASSW {
            lpfnWndProc: Some(wallpaper_wnd_proc),
            hInstance: h_instance.into(),
            lpszClassName: w!("Pr2WallpaperHost"),
            ..Default::default()
        };
        let _ = RegisterClassW(&wc);
    });
}

/// Native Windows 11 desktop wallpaper host.
/// Supports both Windows 11 24H2+ raised-desktop (`Progman` child) and
/// classic `WorkerW` fallback (Windows 10 / Windows 11 22H2–23H2).
pub struct Win11DesktopHost {
    hwnd: HWND,
    width: u32,
    height: u32,
    virtual_origin: (i32, i32),
    monitors: Vec<(u32, u32, u32, u32)>,
    max_fps: u32,
}

/// Primary monitor physical pixel dimensions `(width, height)`.
pub fn primary_screen_size() -> (u32, u32) {
    ensure_dpi_aware();
    let w = unsafe { GetSystemMetrics(SM_CXSCREEN) };
    let h = unsafe { GetSystemMetrics(SM_CYSCREEN) };
    if w > 0 && h > 0 {
        (w as u32, h as u32)
    } else {
        (1920, 1080)
    }
}

/// Detect the primary display's current refresh rate in Hz.
pub fn primary_refresh_rate_hz() -> u32 {
    ensure_dpi_aware();
    unsafe {
        let mut devmode = DEVMODEW {
            dmSize: std::mem::size_of::<DEVMODEW>() as u16,
            ..Default::default()
        };
        if EnumDisplaySettingsW(None, ENUM_CURRENT_SETTINGS, &mut devmode).as_bool()
            && devmode.dmDisplayFrequency >= 30
        {
            return devmode.dmDisplayFrequency.clamp(30, 240);
        }
    }
    60
}

impl Win11DesktopHost {
    pub fn new() -> Result<Self> {
        ensure_dpi_aware();
        unsafe {
            let h_progman =
                FindWindowW(w!("Progman"), None).context("Could not find Progman window")?;

            // Trigger Windows desktop wallpaper layer creation (works on 24H2+ raised desktop and classic WorkerW).
            let mut _result = 0usize;
            let _ = SendMessageTimeoutW(
                h_progman,
                0x052C,
                WPARAM(0x0D),
                LPARAM(0x01),
                SMTO_NORMAL,
                1000,
                Some(&mut _result),
            );

            let h_shell_view = FindWindowExW(Some(h_progman), None, w!("SHELLDLL_DefView"), None)
                .unwrap_or_default();

            let (parent, h_worker_w) = if !h_shell_view.0.is_null() {
                // Win11 24H2+ raised desktop hierarchy inside Progman.
                (h_progman, find_child_worker_w(h_progman))
            } else {
                // Win10 / Win11 22H2–23H2 classic WorkerW fallback.
                let worker_with_defview = find_top_worker_with_defview();
                let classic_worker = if !worker_with_defview.0.is_null() {
                    FindWindowExW(None, Some(worker_with_defview), w!("WorkerW"), None)
                        .unwrap_or_default()
                } else {
                    HWND::default()
                };
                if !classic_worker.0.is_null() {
                    (classic_worker, HWND::default())
                } else {
                    (h_progman, find_child_worker_w(h_progman))
                }
            };

            let vx = GetSystemMetrics(SM_XVIRTUALSCREEN);
            let vy = GetSystemMetrics(SM_YVIRTUALSCREEN);
            let vw = GetSystemMetrics(SM_CXVIRTUALSCREEN)
                .max(GetSystemMetrics(SM_CXSCREEN))
                .max(1);
            let vh = GetSystemMetrics(SM_CYVIRTUALSCREEN)
                .max(GetSystemMetrics(SM_CYSCREEN))
                .max(1);

            let mut parent_rect = RECT::default();
            let _ = GetWindowRect(parent, &mut parent_rect);
            let origin_x = vx - parent_rect.left;
            let origin_y = vy - parent_rect.top;

            let h_instance = GetModuleHandleW(None)?;
            ensure_window_class(h_instance);

            let ex_style = WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | WS_EX_TRANSPARENT;
            let style = WS_CHILD | WS_VISIBLE | WS_CLIPSIBLINGS | WS_CLIPCHILDREN;
            let hwnd = CreateWindowExW(
                ex_style,
                w!("Pr2WallpaperHost"),
                w!("pr2_wallpaper"),
                style,
                origin_x,
                origin_y,
                vw,
                vh,
                Some(parent),
                None,
                Some(h_instance.into()),
                None,
            )?;

            // Place strictly below desktop icons (`SHELLDLL_DefView`) and above static `WorkerW`.
            if !h_shell_view.0.is_null() && parent == h_progman {
                let _ = SetWindowPos(
                    hwnd,
                    Some(h_shell_view),
                    origin_x,
                    origin_y,
                    vw,
                    vh,
                    SWP_NOACTIVATE,
                );
                if !h_worker_w.0.is_null() {
                    let _ = SetWindowPos(
                        h_worker_w,
                        Some(hwnd),
                        0,
                        0,
                        0,
                        0,
                        SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE,
                    );
                }
            } else {
                let _ = SetWindowPos(
                    hwnd,
                    Some(HWND_BOTTOM),
                    origin_x,
                    origin_y,
                    vw,
                    vh,
                    SWP_NOACTIVATE,
                );
            }

            let _ = ShowWindow(hwnd, SW_SHOWNOACTIVATE);

            let width = vw as u32;
            let height = vh as u32;
            let monitors = enumerate_monitor_viewports(vx, vy, width, height);
            let max_fps = primary_refresh_rate_hz();

            Ok(Self {
                hwnd,
                width,
                height,
                virtual_origin: (vx, vy),
                monitors,
                max_fps,
            })
        }
    }
}

impl Drop for Win11DesktopHost {
    fn drop(&mut self) {
        unsafe {
            let _ = DestroyWindow(self.hwnd);
        }
    }
}

unsafe extern "system" fn enum_worker_proc(hwnd: HWND, lparam: LPARAM) -> BOOL {
    let mut class_name = [0u16; 32];
    let len = unsafe { GetClassNameW(hwnd, &mut class_name) };
    if len > 0
        && &class_name[..len as usize]
            == "WorkerW".encode_utf16().collect::<Vec<_>>().as_slice()
    {
        let out = lparam.0 as *mut HWND;
        unsafe { *out = hwnd };
        return BOOL(0);
    }
    BOOL(1)
}

unsafe fn find_child_worker_w(parent: HWND) -> HWND {
    let mut found = HWND::default();
    let _ = unsafe {
        EnumChildWindows(
            Some(parent),
            Some(enum_worker_proc),
            LPARAM(&mut found as *mut HWND as isize),
        )
    };
    found
}

unsafe extern "system" fn enum_top_defview_proc(hwnd: HWND, lparam: LPARAM) -> BOOL {
    let shell_view = unsafe { FindWindowExW(Some(hwnd), None, w!("SHELLDLL_DefView"), None) }
        .unwrap_or_default();
    if !shell_view.0.is_null() {
        let out = lparam.0 as *mut HWND;
        unsafe { *out = hwnd };
        return BOOL(0);
    }
    BOOL(1)
}

unsafe fn find_top_worker_with_defview() -> HWND {
    let mut found = HWND::default();
    let _ = unsafe {
        EnumWindows(
            Some(enum_top_defview_proc),
            LPARAM(&mut found as *mut HWND as isize),
        )
    };
    found
}

struct MonitorEnumCtx {
    vx: i32,
    vy: i32,
    vw: u32,
    vh: u32,
    list: Vec<(u32, u32, u32, u32)>,
}

unsafe extern "system" fn enum_monitor_proc(
    hmon: HMONITOR,
    _hdc: HDC,
    _rect: *mut RECT,
    lparam: LPARAM,
) -> BOOL {
    let ctx = unsafe { &mut *(lparam.0 as *mut MonitorEnumCtx) };
    let mut info = MONITORINFO {
        cbSize: std::mem::size_of::<MONITORINFO>() as u32,
        ..Default::default()
    };
    if unsafe { GetMonitorInfoW(hmon, &mut info) }.as_bool() {
        let r = info.rcMonitor;
        let x0 = (r.left - ctx.vx).clamp(0, ctx.vw as i32) as u32;
        let y0 = (r.top - ctx.vy).clamp(0, ctx.vh as i32) as u32;
        let x1 = (r.right - ctx.vx).clamp(0, ctx.vw as i32) as u32;
        let y1 = (r.bottom - ctx.vy).clamp(0, ctx.vh as i32) as u32;
        if x1 > x0 && y1 > y0 {
            ctx.list.push((x0, y0, x1 - x0, y1 - y0));
        }
    }
    BOOL(1)
}

fn enumerate_monitor_viewports(vx: i32, vy: i32, vw: u32, vh: u32) -> Vec<(u32, u32, u32, u32)> {
    let mut ctx = MonitorEnumCtx {
        vx,
        vy,
        vw,
        vh,
        list: Vec::new(),
    };
    unsafe {
        let _ = EnumDisplayMonitors(
            None,
            None,
            Some(enum_monitor_proc),
            LPARAM(&mut ctx as *mut MonitorEnumCtx as isize),
        );
    }
    if ctx.list.is_empty() {
        vec![(0, 0, vw, vh)]
    } else {
        ctx.list
    }
}

impl DesktopHost for Win11DesktopHost {
    fn drawable_size(&self) -> (u32, u32) {
        (self.width.max(1), self.height.max(1))
    }

    fn monitor_viewports(&self) -> Vec<(u32, u32, u32, u32)> {
        self.monitors.clone()
    }

    fn max_refresh_rate(&self) -> u32 {
        self.max_fps
    }

    fn poll_cursor_normalized(&self) -> (f32, f32) {
        let mut pt = POINT::default();
        if unsafe { GetCursorPos(&mut pt) }.is_ok() {
            let rx = pt.x - self.virtual_origin.0;
            let ry = pt.y - self.virtual_origin.1;
            if let Some(&(mx, my, mw, mh)) = self.monitors.iter().find(|&&(mx, my, mw, mh)| {
                rx >= mx as i32
                    && rx < (mx + mw) as i32
                    && ry >= my as i32
                    && ry < (my + mh) as i32
            }) {
                let nx = ((rx - mx as i32) as f32 / mw.max(1) as f32) * 2.0 - 1.0;
                let ny = ((ry - my as i32) as f32 / mh.max(1) as f32) * 2.0 - 1.0;
                return (nx.clamp(-1.0, 1.0), ny.clamp(-1.0, 1.0));
            }
            let nx = (rx as f32 / self.width.max(1) as f32) * 2.0 - 1.0;
            let ny = (ry as f32 / self.height.max(1) as f32) * 2.0 - 1.0;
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
            if state == QUNS_RUNNING_D3D_FULL_SCREEN || state == QUNS_PRESENTATION_MODE {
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

const MAX_IPC_BYTES: usize = 65536;

fn read_line_from_pipe(handle: HANDLE) -> Vec<u8> {
    let mut out = Vec::new();
    let mut buf = [0u8; 4096];
    while out.len() < MAX_IPC_BYTES {
        let mut read = 0u32;
        let ok = unsafe { ReadFile(handle, Some(&mut buf), Some(&mut read), None) };
        if ok.is_err() || read == 0 {
            break;
        }
        let chunk = &buf[..read as usize];
        if let Some(pos) = chunk.iter().position(|&b| b == b'\n') {
            out.extend_from_slice(&chunk[..pos]);
            break;
        }
        out.extend_from_slice(chunk);
    }
    out
}

fn write_all_to_pipe(handle: HANDLE, mut data: &[u8]) {
    while !data.is_empty() {
        let mut written = 0u32;
        if unsafe { WriteFile(handle, Some(data), Some(&mut written), None) }.is_err()
            || written == 0
        {
            break;
        }
        data = &data[written as usize..];
    }
}

/// Spawn a background Windows Named Pipe server handling newline-delimited JSON requests.
pub fn spawn_named_pipe_server<F>(pipe_name: &str, handler: F) -> Result<()>
where
    F: Fn(&str) -> Option<String> + Send + 'static,
{
    let pipe_name = pipe_name.to_string();
    std::thread::spawn(move || {
        let wide_name = HSTRING::from(pipe_name.as_str());
        loop {
            let handle = unsafe {
                CreateNamedPipeW(
                    &wide_name,
                    PIPE_ACCESS_DUPLEX,
                    PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT,
                    PIPE_UNLIMITED_INSTANCES,
                    MAX_IPC_BYTES as u32,
                    MAX_IPC_BYTES as u32,
                    0,
                    None,
                )
            };
            if handle.is_invalid() {
                std::thread::sleep(std::time::Duration::from_millis(100));
                continue;
            }

            let connected = match unsafe { ConnectNamedPipe(handle, None) } {
                Ok(()) => true,
                Err(e) => e.code() == ERROR_PIPE_CONNECTED.to_hresult(),
            };

            if connected {
                let raw = read_line_from_pipe(handle);
                if let Ok(line) = std::str::from_utf8(&raw) {
                    let trimmed = line.trim();
                    if !trimmed.is_empty() {
                        if let Some(resp) = handler(trimmed) {
                            let mut payload = resp.into_bytes();
                            payload.push(b'\n');
                            write_all_to_pipe(handle, &payload);
                            unsafe {
                                let _ = FlushFileBuffers(handle);
                            }
                        }
                    }
                }
            }

            unsafe {
                let _ = DisconnectNamedPipe(handle);
                let _ = CloseHandle(handle);
            }
        }
    });
    Ok(())
}

/// Send a single newline-delimited JSON request to a Windows Named Pipe server.
pub fn send_named_pipe_request(pipe_name: &str, line: &str) -> Result<Option<String>> {
    let wide_name = HSTRING::from(pipe_name);
    let open = || unsafe {
        CreateFileW(
            &wide_name,
            GENERIC_READ.0 | GENERIC_WRITE.0,
            FILE_SHARE_NONE,
            None,
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL,
            None,
        )
    };

    let handle = match open() {
        Ok(h) => h,
        Err(e) if e.code() == ERROR_PIPE_BUSY.to_hresult() => {
            unsafe {
                let _ = WaitNamedPipeW(&wide_name, 300);
            }
            open().context("Failed to open Windows Named Pipe after waiting")?
        }
        Err(e) => return Err(e).context("Failed to open Windows Named Pipe"),
    };

    let mut payload = line.as_bytes().to_vec();
    payload.push(b'\n');
    write_all_to_pipe(handle, &payload);
    let resp_bytes = read_line_from_pipe(handle);
    unsafe {
        let _ = CloseHandle(handle);
    }

    let resp = String::from_utf8_lossy(&resp_bytes).trim().to_string();
    Ok(if resp.is_empty() { None } else { Some(resp) })
}
