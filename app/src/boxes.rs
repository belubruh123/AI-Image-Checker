//! Boxes and tags on Windows.
//!
//! The window is cut to exactly the shape of the boxes and tags, so it cannot cover anything else. A see-through
//! window over the whole screen turned out solid black on Windows, because the graphics library draws into a
//! surface that has no transparency there.

use crate::scan::Found;
use std::ptr::{null, null_mut};
use std::sync::{mpsc, Mutex};
use windows_sys::core::w;
use windows_sys::Win32::Foundation::{COLORREF, HWND, LPARAM, LRESULT, RECT, SIZE, WPARAM};
use windows_sys::Win32::Graphics::Gdi::*;
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::UI::HiDpi::GetDpiForSystem;
use windows_sys::Win32::UI::WindowsAndMessaging::*;

static SHOWN: Mutex<Vec<Found>> = Mutex::new(Vec::new());

/// The window with the boxes. It lives on a thread of its own until the program ends.
pub struct Boxes(isize);

struct Shape {
    area: RECT,
    color: COLORREF,
    text: Option<Vec<u16>>,
}

/// Four lines around each picture and a tag in its bottom right corner.
fn shapes(found: &[Found], scale: f32, width_of: impl Fn(&[u16]) -> i32) -> Vec<Shape> {
    let px = |v: f32| (v * scale).round() as i32;
    let (line, pad, tall) = (px(3.0).max(2), px(6.0), px(24.0));
    let mut out = Vec::new();
    for f in found {
        let [r, g, b] = f.color().map(u32::from);
        let color = r | g << 8 | b << 16;
        let (x0, y0) = (f.rect.x as i32, f.rect.y as i32);
        let (x1, y1) = (x0 + f.rect.w as i32, y0 + f.rect.h as i32);
        let mut add = |left, top, right, bottom, text| {
            out.push(Shape { area: RECT { left, top, right, bottom }, color, text });
        };
        add(x0 - line, y0 - line, x1 + line, y0, None);
        add(x0 - line, y1, x1 + line, y1 + line, None);
        add(x0 - line, y0, x0, y1, None);
        add(x1, y0, x1 + line, y1, None);
        let text: Vec<u16> = f.label().encode_utf16().collect();
        add(x1 - width_of(&text) - 2 * pad, y1 - tall, x1, y1, Some(text));
    }
    out
}

/// Run `f` with the tag font chosen into the drawing context.
unsafe fn with_font<T>(dc: HDC, scale: f32, f: impl FnOnce() -> T) -> T {
    unsafe {
        let size = -(15.0 * scale).round() as i32;
        let font = CreateFontW(size, 0, 0, 0, 600, 0, 0, 0, 0, 0, 0, CLEARTYPE_QUALITY as u32, 0, w!("Segoe UI"));
        let old = SelectObject(dc, font);
        let out = f();
        SelectObject(dc, old);
        DeleteObject(font);
        out
    }
}

unsafe fn current(dc: HDC) -> Vec<Shape> {
    let found = SHOWN.lock().unwrap_or_else(|e| e.into_inner()).clone();
    unsafe {
        let scale = GetDpiForSystem() as f32 / 96.0;
        with_font(dc, scale, || {
            shapes(&found, scale, |text| {
                let mut size = SIZE { cx: 0, cy: 0 };
                GetTextExtentPoint32W(dc, text.as_ptr(), text.len() as i32, &mut size);
                size.cx
            })
        })
    }
}

/// Cut the window to its new shape and show it, or hide it when there is nothing to show.
unsafe fn arrange(window: HWND) {
    unsafe {
        let dc = GetDC(window);
        let shapes = current(dc);
        ReleaseDC(window, dc);
        if shapes.is_empty() {
            ShowWindow(window, SW_HIDE);
            return;
        }
        let whole = CreateRectRgn(0, 0, 0, 0);
        for s in &shapes {
            let part = CreateRectRgnIndirect(&s.area);
            CombineRgn(whole, whole, part, RGN_OR);
            DeleteObject(part);
        }
        // The window owns the region from here on.
        if SetWindowRgn(window, whole, 1) == 0 {
            DeleteObject(whole);
            ShowWindow(window, SW_HIDE); // never an uncut window over the screen
            return;
        }
        let (w, h) = (GetSystemMetrics(SM_CXSCREEN), GetSystemMetrics(SM_CYSCREEN));
        SetWindowPos(window, HWND_TOPMOST, 0, 0, w, h, SWP_NOACTIVATE | SWP_SHOWWINDOW);
        InvalidateRect(window, null(), 0);
        UpdateWindow(window);
    }
}

unsafe fn paint(window: HWND) {
    unsafe {
        let mut p: PAINTSTRUCT = std::mem::zeroed();
        let dc = BeginPaint(window, &mut p);
        let shapes = current(dc);
        let scale = GetDpiForSystem() as f32 / 96.0;
        with_font(dc, scale, || {
            SetBkMode(dc, TRANSPARENT as i32);
            SetTextColor(dc, 0x00ff_ffff);
            for s in shapes {
                let brush = CreateSolidBrush(s.color);
                FillRect(dc, &s.area, brush);
                DeleteObject(brush);
                if let Some(text) = s.text {
                    let mut area = s.area;
                    let how = DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX;
                    DrawTextW(dc, text.as_ptr(), text.len() as i32, &mut area, how);
                }
            }
        });
        EndPaint(window, &p);
    }
}

unsafe extern "system" fn handle(window: HWND, message: u32, w: WPARAM, l: LPARAM) -> LRESULT {
    unsafe {
        match message {
            WM_APP => arrange(window),
            WM_PAINT => paint(window),
            WM_ERASEBKGND => return 1,
            _ => return DefWindowProcW(window, message, w, l),
        }
        0
    }
}

impl Boxes {
    pub fn open() -> std::io::Result<Self> {
        let (tell, told) = mpsc::channel();
        std::thread::spawn(move || unsafe {
            let program = GetModuleHandleW(null());
            let name = w!("AiImageDetectorBoxes");
            let class = WNDCLASSW { lpfnWndProc: Some(handle), hInstance: program, lpszClassName: name, ..std::mem::zeroed() };
            RegisterClassW(&class);
            // Clicks go through it, it never takes the keyboard, and it is not in the task bar.
            let style = WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE;
            let title = w!("AI Image Detector boxes");
            let window = CreateWindowExW(style, name, title, WS_POPUP, 0, 0, 1, 1, null_mut(), null_mut(), program, null());
            if window.is_null() {
                let _ = tell.send(Err(std::io::Error::last_os_error()));
                return;
            }
            SetLayeredWindowAttributes(window, 0, 255, LWA_ALPHA);
            let _ = tell.send(Ok(Boxes(window as isize)));
            let mut m: MSG = std::mem::zeroed();
            while GetMessageW(&mut m, null_mut(), 0, 0) > 0 {
                DispatchMessageW(&m);
            }
        });
        told.recv().unwrap_or_else(|_| Err(std::io::Error::other("the window for the boxes did not open")))
    }

    /// Show these boxes instead of the ones before. None at all hides the window.
    pub fn show(&self, found: Vec<Found>) {
        *SHOWN.lock().unwrap_or_else(|e| e.into_inner()) = found;
        unsafe { PostMessageW(self.0 as HWND, WM_APP, 0, 0) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::regions::Rect;

    #[test]
    fn boxes_cover_only_lines_and_a_tag() {
        let found = [Found { rect: Rect { x: 100, y: 80, w: 640, h: 480 }, p: 0.9 }];
        let all = shapes(&found, 1.5, |t| t.len() as i32 * 12);
        let covered: i32 = all.iter().map(|s| (s.area.right - s.area.left) * (s.area.bottom - s.area.top)).sum();
        assert_eq!(all.len(), 5);
        assert!(covered < 640 * 480 / 15, "{covered} pixels");
        let tag = &all[4].area;
        assert_eq!((tag.right, tag.bottom), (740, 560));
    }
}
