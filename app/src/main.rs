//! Finds images on the screen and says how likely each one is to be AI-generated.

#[cfg(windows)]
mod boxes;
mod classifier;
mod overlay;
mod regions;
mod scan;

use classifier::{probability, Classifier, Look};
use regions::{find, Frame, Rect};
use std::error::Error;
use std::path::PathBuf;
use std::time::Instant;

const USAGE: &str = "\
ai-image-detector                    wait for the hotkey, then scan the screen once and mark the images
ai-image-detector --image FILE...    classify whole image files
ai-image-detector --screen FILE      find and classify the images inside a screenshot file
ai-image-detector --once             do the same for the current screen
ai-image-detector --regions FILE     only list the image rectangles in a screenshot file
ai-image-detector --bench FILE       time both steps on a screenshot file
Options: --model PATH   (default: model.onnx next to the program)
         --hotkey KEYS  the key that scans the screen (default: CmdOrCtrl+Shift+D)";

/// Scans the screen once. `CmdOrCtrl` is Cmd on a Mac and Ctrl elsewhere.
pub const HOTKEY: &str = "CmdOrCtrl+Shift+D";

/// Started with a double click, the program has a text window of its own, which nobody needs.
#[cfg(windows)]
mod console {
    use windows_sys::Win32::System::Console::{FreeConsole, GetConsoleProcessList};
    use windows_sys::Win32::UI::WindowsAndMessaging::{MessageBoxW, MB_ICONERROR};

    fn own() -> bool {
        let mut users = [0u32; 2];
        unsafe { GetConsoleProcessList(users.as_mut_ptr(), 2) == 1 }
    }

    pub fn leave() {
        if own() {
            unsafe { FreeConsole() };
        }
    }

    /// Errors would vanish with the text window, so show them in a message.
    pub fn complain(error: &str) {
        let wide = |s: &str| s.encode_utf16().chain([0]).collect::<Vec<u16>>();
        let (text, title) = (wide(error), wide("AI Image Detector"));
        unsafe { MessageBoxW(std::ptr::null_mut(), text.as_ptr(), title.as_ptr(), MB_ICONERROR) };
    }
}

/// Smallest side, in pixels, of a region worth classifying.
pub const MIN_SIDE: usize = 128;

fn load_model(path: Option<PathBuf>) -> Result<Classifier, Box<dyn Error>> {
    let path = match path {
        Some(p) => p,
        None => {
            let program = std::env::current_exe()?;
            let near = program.with_file_name("model.onnx");
            // In a Mac app, data has its own folder next to the one with the program.
            let inside = program.parent().and_then(|p| p.parent()).map(|p| p.join("Resources").join("model.onnx"));
            inside.filter(|p| !near.exists() && p.exists()).unwrap_or(near)
        }
    };
    let bytes = std::fs::read(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    Classifier::load(&bytes).map_err(|e| format!("cannot load {}: {e:#}", path.display()).into())
}

fn show(r: &Rect, p: Option<f32>) {
    let p = p.map(|p| format!(",\"p_ai\":{p:.4}")).unwrap_or_default();
    println!("{{\"x\":{},\"y\":{},\"w\":{},\"h\":{}{p}}}", r.x, r.y, r.w, r.h);
}

fn primary_screen() -> Result<(Vec<u8>, usize, usize), Box<dyn Error>> {
    let all = xcap::Monitor::all()?;
    let m = all.iter().find(|m| m.is_primary().unwrap_or(false)).or(all.first()).ok_or("no monitor found")?;
    let img = m.capture_image()?;
    let (w, h) = (img.width() as usize, img.height() as usize);
    Ok((img.into_raw(), w, h))
}

fn open(path: &str) -> Result<(Vec<u8>, usize, usize), Box<dyn Error>> {
    let img = image::ImageReader::open(path)?.with_guessed_format()?.decode()?.into_rgba8();
    let (w, h) = (img.width() as usize, img.height() as usize);
    Ok((img.into_raw(), w, h))
}

fn median_ms(n: usize, mut f: impl FnMut() -> Result<(), Box<dyn Error>>) -> Result<f64, Box<dyn Error>> {
    let mut t = Vec::new();
    for _ in 0..n {
        let s = Instant::now();
        f()?;
        t.push(s.elapsed().as_secs_f64() * 1e3);
    }
    t.sort_by(f64::total_cmp);
    Ok(t[n / 2])
}

/// Take `name VALUE` out of the arguments.
fn option(args: &mut Vec<String>, name: &str) -> Result<Option<String>, &'static str> {
    match args.iter().position(|a| a == name) {
        Some(i) if i + 1 < args.len() => Ok(args.drain(i..i + 2).nth(1)),
        Some(_) => Err(USAGE),
        None => Ok(None),
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let model = option(&mut args, "--model")?.map(PathBuf::from);
    let hotkey = option(&mut args, "--hotkey")?;
    let files = args.get(1..).unwrap_or_default();
    match (args.first().map(String::as_str), files) {
        (Some("--image"), [_, ..]) => {
            let c = load_model(model)?;
            for path in files {
                let (rgba, w, h) = open(path)?;
                let (logit, _) = c.logit(&Frame { rgba: &rgba, w, h }, &Rect { x: 0, y: 0, w, h }, Look::All)?;
                println!("{{\"file\":{path:?},\"p_ai\":{:.4}}}", probability(logit));
            }
        }
        (Some("--screen"), [_]) | (Some("--once"), []) => {
            let c = load_model(model)?;
            let (rgba, w, h) = if files.is_empty() { primary_screen()? } else { open(&files[0])? };
            let f = Frame { rgba: &rgba, w, h };
            for r in find(&f, MIN_SIDE) {
                show(&r, Some(probability(c.logit(&f, &r, Look::All)?.0)));
            }
        }
        (Some("--regions"), [path]) => {
            let (rgba, w, h) = open(path)?;
            find(&Frame { rgba: &rgba, w, h }, MIN_SIDE).iter().for_each(|r| show(r, None));
        }
        (Some("--bench"), [path]) => {
            let c = load_model(model)?;
            let (rgba, w, h) = open(path)?;
            let f = Frame { rgba: &rgba, w, h };
            let found = find(&f, MIN_SIDE);
            let ms = median_ms(30, || Ok(drop(find(&f, MIN_SIDE))))?;
            println!("find images in {w}x{h}: {ms:.1} ms, {} found", found.len());
            let r = found.first().copied().unwrap_or(Rect { x: 0, y: 0, w, h });
            for look in [Look::Few, Look::All] {
                let views = c.logit(&f, &r, look)?.1;
                let ms = median_ms(20, || c.logit(&f, &r, look).map(|_| ()).map_err(Into::into))?;
                println!("classify {}x{} with {views} view(s): {ms:.1} ms", r.w, r.h);
            }
        }
        (None, _) => {
            let keys = hotkey.as_deref().unwrap_or(HOTKEY);
            let keys = keys.parse().map_err(|_| format!("{keys} is not a hotkey; write it like Ctrl+Alt+D or F9"))?;
            let result = load_model(model).and_then(|m| {
                #[cfg(windows)]
                console::leave();
                overlay::run(m, keys)
            });
            #[cfg(windows)]
            if let Err(e) = &result {
                console::complain(&e.to_string());
            }
            result?
        }
        _ => println!("{USAGE}"),
    }
    Ok(())
}
