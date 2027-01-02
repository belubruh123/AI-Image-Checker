//! The live app: waits for the hotkey, scans the screen once, and shows the result until something moves.

use crate::classifier::Classifier;
#[cfg(not(windows))]
use crate::regions::Rect;
use crate::regions::Frame;
use crate::scan::{judge, Found, Verdict, Watch};
use crate::primary_screen;
use eframe::egui::{self, ViewportBuilder};
use global_hotkey::hotkey::{HotKey, Modifiers};
use global_hotkey::{GlobalHotKeyEvent, GlobalHotKeyManager, HotKeyState};
use std::error::Error;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// Time from one check for movement to the next, while boxes are shown.
const CHECK: Duration = Duration::from_millis(250);
/// Boxes on something that moves all the time go away after this, or they would never go.
const VIDEO: Duration = Duration::from_secs(5);
/// Time for old boxes to leave the screen before a screenshot.
const CLEAR: Duration = Duration::from_millis(80);

#[derive(Clone, Default, PartialEq)]
enum State {
    /// Nothing runs until the key is pressed.
    #[default]
    Ready,
    Scanning,
    Shown(Vec<Found>),
    /// Something moved before the scan was done, so the boxes would be in the wrong place.
    Moved,
    Failed(String),
}

/// What the scanner, the hotkey and the windows share.
struct Shared {
    state: Mutex<(State, u64)>,
    only_ai: AtomicBool,
    ctx: egui::Context,
    #[cfg(windows)]
    boxes: crate::boxes::Boxes,
}

impl Shared {
    fn state(&self) -> MutexGuard<'_, (State, u64)> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn set(&self, state: State) {
        let mut s = self.state();
        *s = (state, s.1 + 1);
        drop(s);
        self.refresh();
    }

    /// The pictures that get a box now.
    fn boxed(&self) -> Vec<Found> {
        match &self.state().0 {
            State::Shown(found) => {
                let all = !self.only_ai.load(Relaxed);
                found.iter().filter(|f| all || f.verdict() == Verdict::Ai).copied().collect()
            }
            _ => Vec::new(),
        }
    }

    fn refresh(&self) {
        #[cfg(windows)]
        self.boxes.show(self.boxed());
        self.ctx.request_repaint();
    }
}

/// One scan: what was found and how to notice movement, or nothing if the screen moved meanwhile.
fn scan(model: &Classifier) -> Result<Option<(Vec<Found>, Watch)>, Box<dyn Error>> {
    let (rgba, w, h) = primary_screen()?;
    let f = Frame { rgba: &rgba, w, h };
    let found = judge(model, &f)?;
    let pictures: Vec<_> = found.iter().map(|f| f.rect).collect();
    let mut watch = Watch::new(&f, &pictures);
    let (rgba, w, h) = primary_screen()?;
    let now = Frame { rgba: &rgba, w, h };
    watch.note_videos(&now);
    Ok((!watch.moved(&now)).then_some((found, watch)))
}

fn has_moved(watch: &Watch) -> bool {
    primary_screen().map_or(true, |(rgba, w, h)| watch.moved(&Frame { rgba: &rgba, w, h }))
}

/// Wait for a press, scan once, show the boxes until something moves or the next press, and wait again.
fn serve(model: Classifier, presses: Receiver<()>, shared: Arc<Shared>) {
    while presses.recv().is_ok() {
        shared.set(State::Scanning);
        std::thread::sleep(CLEAR);
        let result = scan(&model);
        while presses.try_recv().is_ok() {} // pressed again out of impatience
        let (found, watch) = match result {
            Ok(Some(r)) => r,
            Ok(None) => {
                shared.set(State::Moved);
                continue;
            }
            Err(e) => {
                shared.set(State::Failed(e.to_string()));
                continue;
            }
        };
        let none = found.is_empty();
        shared.set(State::Shown(found));
        if none {
            continue;
        }
        let (start, limit) = (Instant::now(), if watch.has_video() { VIDEO } else { Duration::MAX });
        loop {
            match presses.recv_timeout(CHECK) {
                Err(RecvTimeoutError::Timeout) if start.elapsed() < limit && !has_moved(&watch) => {}
                Err(RecvTimeoutError::Disconnected) => return,
                _ => break,
            }
        }
        shared.set(State::Ready);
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

/// Report every press of `hotkey`, whatever program is in front. It works for as long as the result is kept.
fn listen(hotkey: HotKey, press: Sender<()>) -> Result<GlobalHotKeyManager, global_hotkey::Error> {
    let manager = GlobalHotKeyManager::new()?;
    manager.register(hotkey)?;
    GlobalHotKeyEvent::set_event_handler(Some(move |e: GlobalHotKeyEvent| {
        if e.state() == HotKeyState::Pressed {
            let _ = press.send(());
        }
    }));
    Ok(manager)
}

struct App {
    shared: Arc<Shared>,
    press: Sender<()>,
    /// The state the windows were last drawn for.
    drawn: u64,
    /// Frames until the control window has surely taken its place.
    settling: u8,
    hotkey: String,
    listener: Result<GlobalHotKeyManager, global_hotkey::Error>,
}

/// A see-through window over the whole screen. Not on Windows, see `boxes.rs`.
#[cfg(not(windows))]
fn overlay(ctx: &egui::Context, found: &[Found]) {
    use egui::{pos2, vec2, Align2, Color32, FontId, StrokeKind};
    let scale = ctx.pixels_per_point();
    let screen = ctx.input(|i| i.viewport().monitor_size).unwrap_or_else(|| {
        // Large enough for every box, should the system not tell.
        let far = |f: fn(&Rect) -> usize| found.iter().map(|t| f(&t.rect)).max().unwrap_or(0) as f32 + 20.0;
        vec2(far(|r| r.x + r.w), far(|r| r.y + r.h)) / scale
    });
    let window = ViewportBuilder::default()
        .with_title("AI Image Detector overlay")
        .with_position([0.0, 0.0])
        .with_inner_size(screen)
        .with_decorations(false)
        .with_transparent(true)
        .with_has_shadow(false)
        .with_resizable(false)
        .with_taskbar(false)
        .with_active(false)
        .with_always_on_top()
        .with_mouse_passthrough(true);
    ctx.show_viewport_immediate(egui::ViewportId::from_hash_of("overlay"), window, |ui, _| {
        let scale = ui.ctx().pixels_per_point();
        let origin = ui.ctx().input(|i| i.viewport().inner_rect).map_or(egui::Vec2::ZERO, |r| r.min.to_vec2());
        let paint = ui.painter();
        for f in found {
            let [r, g, b] = f.color();
            let color = Color32::from_rgb(r, g, b);
            let min = pos2(f.rect.x as f32, f.rect.y as f32) / scale - origin;
            let rect = egui::Rect::from_min_size(min, vec2(f.rect.w as f32, f.rect.h as f32) / scale);
            paint.rect_stroke(rect, 0.0, (3.0, color), StrokeKind::Outside);
            let words = paint.layout_no_wrap(f.label(), FontId::proportional(15.0), Color32::WHITE);
            let tag = words.size() + vec2(12.0, 6.0);
            let tag = egui::Rect::from_min_size(rect.max - tag, tag); // bottom right, inside the picture
            paint.rect_filled(tag, 0.0, color);
            paint.galley(Align2::CENTER_CENTER.anchor_size(tag.center(), words.size()).min, words, Color32::WHITE);
        }
    });
}

/// Width and height of the control window.
const CONTROL: [f32; 2] = [300.0, 150.0];

/// Keep the control window off the pictures: into the top right corner at the start, and out of our own
/// screenshots (Windows and macOS, no effect on Linux).
fn step_aside(ctx: &egui::Context) {
    ctx.send_viewport_cmd(egui::ViewportCommand::ContentProtected(true));
    if let Some(screen) = ctx.input(|i| i.viewport().monitor_size) {
        ctx.send_viewport_cmd(egui::ViewportCommand::OuterPosition(egui::pos2(screen.x - CONTROL[0] - 24.0, 48.0)));
    }
}

impl eframe::App for App {
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // `ui` does not run while the control window is minimised, so ask for a run when the boxes must change.
        let hidden = ctx.input(|i| i.viewport().visible()) == Some(false);
        if cfg!(not(windows)) && hidden && self.drawn != self.shared.state().1 {
            ctx.send_viewport_cmd(egui::ViewportCommand::RequestPaintWhileHidden);
            ctx.request_repaint();
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let (state, version) = self.shared.state().clone();
        self.drawn = version;
        if self.settling > 0 {
            self.settling -= 1;
            step_aside(ui.ctx());
        }
        egui::Frame::central_panel(ui.style()).show(ui, |ui| {
            ui.set_min_size(ui.available_size());
            ui.heading(match &state {
                State::Ready => "Ready".to_owned(),
                State::Scanning => "Scanning...".to_owned(),
                State::Shown(found) if found.is_empty() => "No images on screen".to_owned(),
                State::Shown(found) => {
                    let ai = found.iter().filter(|f| f.verdict() == Verdict::Ai).count();
                    format!("{ai} of {} images look AI-generated", found.len())
                }
                State::Moved => "The screen moved, try again".to_owned(),
                State::Failed(_) => "Cannot read the screen".to_owned(),
            });
            if let State::Failed(e) = &state {
                ui.label(e);
            }
            ui.add_space(8.0);
            let mut only_ai = self.shared.only_ai.load(Relaxed);
            if ui.checkbox(&mut only_ai, "Only mark AI images").changed() {
                self.shared.only_ai.store(only_ai, Relaxed);
                self.shared.refresh();
            }
            let boxed = matches!(&state, State::Shown(found) if !found.is_empty());
            let button = egui::Button::new(if boxed { "Remove the boxes" } else { "Scan once" });
            if ui.add_enabled(state != State::Scanning, button).clicked() {
                let _ = self.press.send(());
            }
            match &self.listener {
                Ok(_) => ui.weak(format!("{} does the same anywhere", self.hotkey)),
                Err(global_hotkey::Error::AlreadyRegistered(_)) => {
                    ui.weak(format!("Another program uses {}. Start with --hotkey to pick another.", self.hotkey))
                }
                Err(e) => ui.weak(format!("{} does not work: {e}", self.hotkey)),
            };
        });
        #[cfg(not(windows))]
        {
            let found = self.shared.boxed();
            if !found.is_empty() {
                overlay(ui.ctx(), &found);
            }
        }
    }
}

/// Let other programs go first, so that games and videos keep running smoothly during a scan.
fn step_back() {
    #[cfg(windows)]
    unsafe {
        use windows_sys::Win32::System::Threading::*;
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    }
}

pub fn run(model: Classifier, hotkey: HotKey) -> Result<(), Box<dyn Error>> {
    let cores = std::thread::available_parallelism().map_or(2, |n| n.get());
    let threads = rayon::ThreadPoolBuilder::new().num_threads((cores / 4).clamp(2, 4));
    threads.start_handler(|_| step_back()).build_global()?;
    #[cfg_attr(not(target_os = "linux"), allow(unused_mut))]
    let mut options = eframe::NativeOptions {
        viewport: ViewportBuilder::default()
            .with_title("AI Image Detector")
            .with_inner_size(CONTROL)
            .with_resizable(false)
            // On a Mac the overlay is only see-through if the first window could be as well.
            .with_transparent(cfg!(target_os = "macos"))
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
            let shared = Arc::new(Shared {
                state: Mutex::default(),
                only_ai: AtomicBool::new(false),
                ctx: cc.egui_ctx.clone(),
                #[cfg(windows)]
                boxes: crate::boxes::Boxes::open()?,
            });
            let (press, presses) = mpsc::channel();
            let for_scanner = shared.clone();
            std::thread::spawn(move || serve(model, presses, for_scanner));
            let listener = listen(hotkey, press.clone());
            Ok(Box::new(App { shared, press, drawn: 0, settling: 3, hotkey: readable(hotkey), listener }))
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
}
