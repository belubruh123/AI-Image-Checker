//! The live scanner: a small control window, and a click-through overlay that draws the results.

use crate::classifier::Classifier;
use crate::regions::{find, Frame, Rect};
use crate::tracker::{Track, Tracker, Verdict};
use crate::{primary_screen, CROPS, MIN_SIDE};
use eframe::egui::{self, pos2, vec2, Align2, Color32, FontId, StrokeKind, ViewportBuilder, ViewportCommand, ViewportId};
use global_hotkey::hotkey::{HotKey, Modifiers};
use global_hotkey::{GlobalHotKeyEvent, GlobalHotKeyManager, HotKeyState};
use std::error::Error;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::thread::Thread;
use std::time::{Duration, Instant};

/// Time from one screenshot to the next.
const PERIOD: Duration = Duration::from_secs(1);
/// New or changed images classified per screenshot, so a page full of pictures cannot stall it.
const BUDGET: usize = 6;

#[derive(Default, PartialEq)]
struct Scan {
    tracks: Vec<Track>,
    screen: (usize, usize),
    error: Option<String>,
}

/// Put back the pixels under our own boxes and tags from the previous clean screenshot.
///
/// Linux has no way to keep a window out of screenshots, and a tag inside a picture would change
/// where the picture seems to end. Windows and macOS hide the overlay themselves.
fn erase_marks(rgba: &mut [u8], (w, h): (usize, usize), clean: &[u8], marks: &[Rect]) {
    if clean.len() != rgba.len() {
        return;
    }
    for m in marks {
        let (x0, x1) = (m.x.min(w) * 4, (m.x + m.w).min(w) * 4);
        for y in m.y..(m.y + m.h).min(h) {
            let row = y * w * 4;
            rgba[row + x0..row + x1].copy_from_slice(&clean[row + x0..row + x1]);
        }
    }
}

type Marks = Arc<Mutex<Vec<Rect>>>;

fn scan_once(
    model: &Classifier,
    tracker: &mut Tracker,
    marks: &Marks,
    clean: &mut Vec<u8>,
) -> Result<(Vec<Track>, (usize, usize)), Box<dyn Error>> {
    let (mut rgba, w, h) = primary_screen()?;
    if cfg!(target_os = "linux") {
        erase_marks(&mut rgba, (w, h), clean, &marks.lock().unwrap_or_else(|e| e.into_inner()));
        clean.clone_from(&rgba);
    }
    let f = Frame { rgba: &rgba, w, h };
    let regions = find(&f, MIN_SIDE);
    let tracks = tracker.update(&f, &regions, BUDGET, |r| model.logit(&f, r, CROPS))?;
    let mut tracks = tracks.to_vec();
    tracks.sort_by_key(|t| (t.rect.y, t.rect.x)); // a fixed order, so equal results compare equal
    Ok((tracks, (w, h)))
}

fn scan_forever(model: Classifier, scan: Arc<Mutex<Scan>>, on: Arc<AtomicBool>, marks: Marks, ctx: egui::Context) {
    let (mut tracker, mut clean) = (Tracker::default(), Vec::new());
    loop {
        if !on.load(Relaxed) {
            // Paused: drop everything seen so far and use no CPU until `Switch::toggle` wakes us.
            (tracker, clean) = (Tracker::default(), Vec::new());
            *scan.lock().unwrap_or_else(|e| e.into_inner()) = Scan::default();
            ctx.request_repaint();
            while !on.load(Relaxed) {
                std::thread::park();
            }
        }
        let start = Instant::now();
        let next = match scan_once(&model, &mut tracker, &marks, &mut clean) {
            Ok((tracks, screen)) => Scan { tracks, screen, error: None },
            Err(e) => Scan { error: Some(e.to_string()), ..Scan::default() },
        };
        // Drawing a full-screen overlay costs more than a scan that finds nothing new.
        let old = std::mem::replace(&mut *scan.lock().unwrap_or_else(|e| e.into_inner()), next);
        if old != *scan.lock().unwrap_or_else(|e| e.into_inner()) {
            ctx.request_repaint();
        }
        // On a slow or busy computer, rest as long as the scan took instead of running non-stop.
        let took = start.elapsed();
        std::thread::park_timeout(PERIOD.saturating_sub(took).max(took.min(PERIOD)));
    }
}

/// Turns scanning on and off, from the button or the hotkey.
#[derive(Clone)]
struct Switch {
    on: Arc<AtomicBool>,
    scanner: Thread,
    ctx: egui::Context,
}

impl Switch {
    fn toggle(&self) {
        self.on.fetch_xor(true, Relaxed);
        self.scanner.unpark();
        self.ctx.request_repaint();
    }
}

/// The name of a hotkey as people write it, such as `Ctrl+Shift+D`.
fn readable(hotkey: HotKey) -> String {
    let mac = cfg!(target_os = "macos");
    let held = [
        (Modifiers::META, if mac { "Cmd+" } else { "Win+" }),
        (Modifiers::CONTROL, "Ctrl+"),
        (Modifiers::ALT, if mac { "Option+" } else { "Alt+" }),
        (Modifiers::SHIFT, "Shift+"),
    ];
    let key = hotkey.key.to_string();
    let key = key.strip_prefix("Key").or(key.strip_prefix("Digit")).unwrap_or(&key);
    held.iter().filter(|(m, _)| hotkey.mods.contains(*m)).map(|(_, name)| *name).chain([key]).collect()
}

/// Make `hotkey` toggle `switch` whatever program is in front. It works for as long as the result is kept.
fn listen(hotkey: HotKey, switch: Switch) -> Result<GlobalHotKeyManager, global_hotkey::Error> {
    let manager = GlobalHotKeyManager::new()?;
    manager.register(hotkey)?;
    GlobalHotKeyEvent::set_event_handler(Some(move |e: GlobalHotKeyEvent| {
        if e.state() == HotKeyState::Pressed {
            switch.toggle();
        }
    }));
    Ok(manager)
}

fn label(t: &Track) -> (String, Color32) {
    let p = t.probability();
    match t.verdict() {
        Verdict::Ai => (format!("AI {:.0}%", p * 100.0), Color32::from_rgb(214, 48, 62)),
        Verdict::Real => (format!("Real {:.0}%", (1.0 - p) * 100.0), Color32::from_rgb(24, 132, 84)),
        Verdict::Unsure => (format!("Not sure (AI {:.0}%)", p * 100.0), Color32::from_rgb(96, 96, 104)),
    }
}

struct App {
    scan: Arc<Mutex<Scan>>,
    switch: Switch,
    marks: Marks,
    only_ai: bool,
    /// Frames drawn since the overlay window opened, 0 while it is closed.
    drawn: usize,
    hotkey: String,
    listener: Result<GlobalHotKeyManager, global_hotkey::Error>,
}

impl App {
    fn overlay(&self, ctx: &egui::Context, tracks: &[Track], screen: (usize, usize)) {
        let scale = ctx.pixels_per_point();
        let size = vec2(screen.0 as f32, screen.1 as f32) / scale;
        let window = ViewportBuilder::default()
            .with_title("AI Image Detector overlay")
            .with_position([0.0, 0.0])
            .with_inner_size(size)
            .with_decorations(false)
            .with_transparent(true)
            .with_has_shadow(false)
            .with_resizable(false)
            .with_taskbar(false)
            .with_active(false)
            .with_always_on_top()
            .with_mouse_passthrough(true);
        ctx.show_viewport_immediate(ViewportId::from_hash_of("overlay"), window, |ui, _| {
            // Keep the boxes out of our own screenshots (Windows and macOS; no effect on Linux).
            // Each command forces another frame, so stop once the new window has surely got it.
            if self.drawn <= 3 {
                ui.ctx().send_viewport_cmd(ViewportCommand::ContentProtected(true));
            }
            let scale = ui.ctx().pixels_per_point();
            let origin = ui.ctx().input(|i| i.viewport().inner_rect).map_or(egui::Vec2::ZERO, |r| r.min.to_vec2());
            let paint = ui.painter();
            let mut marks = Vec::new();
            // Screen pixels covered by a shape, with room for anti-aliased edges.
            let mut mark = |r: egui::Rect| {
                let (a, b) = ((r.min + origin).to_vec2() * scale, (r.max + origin).to_vec2() * scale);
                let (x, y) = ((a.x.max(2.0) - 2.0) as usize, (a.y.max(2.0) - 2.0) as usize);
                marks.push(Rect { x, y, w: (b.x.max(0.0) as usize + 3).saturating_sub(x), h: (b.y.max(0.0) as usize + 3).saturating_sub(y) });
            };
            for t in tracks.iter().filter(|t| !self.only_ai || t.verdict() == Verdict::Ai) {
                let (text, color) = label(t);
                let min = pos2(t.rect.x as f32, t.rect.y as f32) / scale - origin;
                let rect = egui::Rect::from_min_size(min, vec2(t.rect.w as f32, t.rect.h as f32) / scale);
                paint.rect_stroke(rect, 0.0, (3.0, color), StrokeKind::Outside);
                let words = paint.layout_no_wrap(text, FontId::proportional(15.0), Color32::WHITE);
                let tag = words.size() + vec2(12.0, 6.0);
                let tag = egui::Rect::from_min_size(rect.max - tag, tag); // bottom right, inside the picture
                paint.rect_filled(tag, 0.0, color);
                let edge = rect.expand(3.0);
                mark(tag);
                mark(edge.with_max_y(rect.top()));
                mark(edge.with_min_y(rect.bottom()));
                mark(edge.with_max_x(rect.left()));
                mark(edge.with_min_x(rect.right()));
                let at = Align2::CENTER_CENTER.anchor_size(tag.center(), words.size()).min;
                paint.galley(at, words, Color32::WHITE);
            }
            *self.marks.lock().unwrap_or_else(|e| e.into_inner()) = marks;
        });
    }
}

impl eframe::App for App {
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // `ui` does not run while the control window is minimised, so ask for the one run that opens the overlay.
        let hidden = ctx.input(|i| i.viewport().visible()) == Some(false);
        if hidden && self.drawn == 0 && !self.scan.lock().unwrap_or_else(|e| e.into_inner()).tracks.is_empty() {
            ctx.send_viewport_cmd(ViewportCommand::RequestPaintWhileHidden);
            ctx.request_repaint();
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let (tracks, screen, error) = {
            let s = self.scan.lock().unwrap_or_else(|e| e.into_inner());
            (s.tracks.clone(), s.screen, s.error.clone())
        };
        let on = self.switch.on.load(Relaxed);
        egui::Frame::central_panel(ui.style()).show(ui, |ui| {
            ui.set_min_size(ui.available_size());
            let ai = tracks.iter().filter(|t| t.verdict() == Verdict::Ai).count();
            ui.heading(match (on, &error) {
                (false, _) => "Paused".to_owned(),
                (_, Some(_)) => "Cannot read the screen".to_owned(),
                _ if tracks.is_empty() => "No images on screen".to_owned(),
                _ => format!("{ai} of {} images look AI-generated", tracks.len()),
            });
            if let Some(e) = &error {
                ui.label(e);
            }
            ui.add_space(8.0);
            ui.checkbox(&mut self.only_ai, "Only mark AI images");
            if ui.button(if on { "Pause scanning" } else { "Start scanning" }).clicked() {
                self.switch.toggle();
            }
            match &self.listener {
                Ok(_) => ui.weak(format!("{} does the same anywhere", self.hotkey)),
                Err(global_hotkey::Error::AlreadyRegistered(_)) => {
                    ui.weak(format!("Another program uses {}. Start with --hotkey to pick another.", self.hotkey))
                }
                Err(e) => ui.weak(format!("{} does not work: {e}", self.hotkey)),
            };
        });
        self.drawn = if on && !tracks.is_empty() { self.drawn + 1 } else { 0 };
        if self.drawn > 0 {
            self.overlay(ui.ctx(), &tracks, screen);
        } else {
            self.marks.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
    }
}

pub fn run(model: Classifier, hotkey: HotKey) -> Result<(), Box<dyn Error>> {
    #[cfg_attr(not(target_os = "linux"), allow(unused_mut))]
    let mut options = eframe::NativeOptions {
        viewport: ViewportBuilder::default()
            .with_title("AI Image Detector")
            .with_inner_size([300.0, 150.0])
            .with_resizable(false)
            .with_always_on_top(),
        ..Default::default()
    };
    // Wayland does not let a window place itself or stay on top, so use XWayland when it is there.
    #[cfg(target_os = "linux")]
    if std::env::var_os("DISPLAY").is_some() {
        use winit::platform::x11::EventLoopBuilderExtX11;
        options.event_loop_builder = Some(Box::new(|b| {
            b.with_x11();
        }));
    }
    eframe::run_native(
        "AI Image Detector",
        options,
        Box::new(move |cc| {
            let (scan, on) = (Arc::new(Mutex::new(Scan::default())), Arc::new(AtomicBool::new(true)));
            let marks = Marks::default();
            let (s, o, m, ctx) = (scan.clone(), on.clone(), marks.clone(), cc.egui_ctx.clone());
            let scanner = std::thread::spawn(move || scan_forever(model, s, o, m, ctx)).thread().clone();
            let switch = Switch { on, scanner, ctx: cc.egui_ctx.clone() };
            let listener = listen(hotkey, switch.clone());
            Ok(Box::new(App { scan, switch, marks, only_ai: false, drawn: 0, hotkey: readable(hotkey), listener }))
        }),
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hotkeys_are_readable() {
        let name = |s: &str| readable(s.parse().unwrap());
        assert_eq!(name(crate::HOTKEY), if cfg!(target_os = "macos") { "Cmd+Shift+D" } else { "Ctrl+Shift+D" });
        assert_eq!(name("Shift+Control+Digit1"), "Ctrl+Shift+1");
        assert_eq!(name("F9"), "F9");
    }

    #[test]
    fn own_marks_are_erased() {
        let clean = vec![7u8; 20 * 10 * 4];
        let mut shot = clean.clone();
        let mark = Rect { x: 15, y: 6, w: 9, h: 9 }; // reaches past the screen edge
        for y in 6..10 {
            shot[(y * 20 + 15) * 4..(y * 20 + 20) * 4].fill(255);
        }
        shot[0] = 99; // a real change elsewhere must survive
        erase_marks(&mut shot, (20, 10), &clean, &[mark]);
        assert_eq!(shot[0], 99);
        assert_eq!(shot[1..], clean[1..]);
    }
}
