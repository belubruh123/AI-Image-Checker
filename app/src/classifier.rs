//! Runs the exported network on several views of a screen region.

use crate::regions::{Frame, Rect};
use fast_image_resize::images::{Image, ImageRef};
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use rayon::prelude::*;
use std::sync::Arc;
use tract_onnx::prelude::*;

pub const SIZE: usize = 224;
/// Larger regions are shrunk to this short side, the largest scale seen in training.
const MAX_SHORT: usize = 768;

pub struct Classifier {
    plan: Arc<TypedRunnableModel>,
}

/// How much of a picture to look at. Fewer views cost less.
#[derive(Clone, Copy, Debug)]
pub enum Look {
    /// Every view, up to five.
    All,
    /// Up to three of them: for a large picture the centre, the small view and a corner.
    Few,
    /// A single one, another for each number.
    One(usize),
}

impl Look {
    fn pick<T: Copy>(self, all: &[T]) -> Vec<T> {
        match self {
            Look::All => all.to_vec(),
            Look::Few => all[..all.len().min(3)].to_vec(),
            Look::One(i) => vec![all[i % all.len()]],
        }
    }
}

/// A 224x224 window at (y, x) of the picture resized to h x w.
#[derive(Clone, Copy, Debug, PartialEq)]
struct View {
    h: usize,
    w: usize,
    y: usize,
    x: usize,
}

/// What a picture is judged by: windows at its real size, and the whole picture made smaller. A narrow
/// picture gets an even row of windows instead. Mirrors `views` in training/train.py.
fn views(h: usize, w: usize) -> Vec<View> {
    let (my, mx) = (h - SIZE, w - SIZE);
    if h.min(w) * 2 >= SIZE * 3 {
        let small = |short: usize| {
            let size = |side: usize| (side as f64 * short as f64 / h.min(w) as f64).round() as usize;
            let (h, w) = (size(h), size(w));
            View { h, w, y: (h - SIZE) / 2, x: (w - SIZE) / 2 }
        };
        let at = |y: usize, x: usize| View { h, w, y, x };
        return vec![at(my / 2, mx / 2), small(SIZE * 3 / 2), at(0, 0), at(my, mx), small(SIZE)];
    }
    let n = ((h.max(w) as f32 / SIZE as f32).round() as usize).clamp(1, 5);
    (0..n)
        .map(|i| {
            let a = if n > 1 { i as f32 / (n - 1) as f32 } else { 0.5 };
            let at = |m: usize, long: bool| (m as f32 * if long { a } else { 0.5 }) as usize;
            View { h, w, y: at(my, h > w), x: at(mx, w >= h) }
        })
        .collect()
}

fn resize(rgb: &[u8], (h, w): (usize, usize), (nh, nw): (usize, usize)) -> TractResult<Vec<u8>> {
    let src = ImageRef::new(w as u32, h as u32, rgb, PixelType::U8x3)?;
    let mut dst = Image::new(nw as u32, nh as u32, PixelType::U8x3);
    let filter = if nh < h { FilterType::Box } else { FilterType::Bilinear };
    let options = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(filter));
    Resizer::new().resize(&src, &mut dst, &options)?;
    Ok(dst.into_vec())
}

fn rgb_region(f: &Frame, r: &Rect) -> Vec<u8> {
    let mut out = Vec::with_capacity(r.w * r.h * 3);
    for y in r.y..r.y + r.h {
        let row = &f.rgba[(y * f.w + r.x) * 4..(y * f.w + r.x + r.w) * 4];
        out.extend(row.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]));
    }
    out
}

impl Classifier {
    pub fn load(onnx: &[u8]) -> TractResult<Self> {
        let plan = tract_onnx::onnx()
            .model_for_read(&mut std::io::Cursor::new(onnx))?
            .with_input_fact(0, f32::fact([1, 3, SIZE, SIZE]).into())?
            .into_optimized()?
            .into_runnable()?;
        Ok(Self { plan })
    }

    /// Logit of one view of an h x w picture.
    fn view_logit(&self, rgb: &[u8], (h, w): (usize, usize), v: View) -> TractResult<f32> {
        let small = if (v.h, v.w) == (h, w) { None } else { Some(resize(rgb, (h, w), (v.h, v.w))?) };
        let rgb = small.as_deref().unwrap_or(rgb);
        let input = tract_ndarray::Array4::from_shape_fn((1, 3, SIZE, SIZE), |(_, c, j, i)| {
            rgb[((v.y + j) * v.w + v.x + i) * 3 + c] as f32 / 255.0
        });
        let out = self.plan.run(tvec!(Tensor::from(input).into_tvalue()))?;
        let p = out[0].to_plain_array_view::<f32>()?.iter().copied().next().unwrap_or(0.5).clamp(1e-4, 1.0 - 1e-4);
        Ok((p / (1.0 - p)).ln())
    }

    /// Mean logit over the views of `look`, and their number. Positive means AI-generated.
    pub fn logit(&self, f: &Frame, r: &Rect, look: Look) -> TractResult<(f32, usize)> {
        let mut rgb = rgb_region(f, r);
        let (mut w, mut h) = (r.w, r.h);
        let scale = (SIZE as f32 / w.min(h) as f32).max((MAX_SHORT as f32 / w.min(h) as f32).min(1.0));
        if scale != 1.0 {
            let nw = ((w as f32 * scale).round() as usize).max(SIZE);
            let nh = ((h as f32 * scale).round() as usize).max(SIZE);
            (rgb, w, h) = (resize(&rgb, (h, w), (nh, nw))?, nw, nh);
        }
        let logits = look
            .pick(&views(h, w))
            .into_par_iter()
            .map(|v| self.view_logit(&rgb, (h, w), v))
            .collect::<TractResult<Vec<f32>>>()?;
        Ok((logits.iter().sum::<f32>() / logits.len() as f32, logits.len()))
    }
}

pub fn probability(logit: f32) -> f32 {
    1.0 / (1.0 + (-logit).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn places(h: usize, w: usize) -> Vec<(usize, usize)> {
        views(h, w).iter().map(|v| (v.y, v.x)).collect()
    }

    #[test]
    fn views_match_training() {
        assert_eq!(places(224, 224), [(0, 0)]);
        assert_eq!(places(224, 448), [(0, 0), (0, 224)]);
        assert_eq!(places(300, 224), [(38, 0)]);
        assert_eq!(places(224, 2000).len(), 5);
        // The same numbers as in training/test_data.py.
        assert_eq!(places(768, 1365), [(272, 570), (56, 186), (0, 0), (544, 1141), (0, 87)]);
        let sizes: Vec<_> = views(768, 1365).iter().map(|v| (v.h, v.w)).collect();
        assert_eq!(sizes, [(768, 1365), (336, 597), (768, 1365), (768, 1365), (224, 398)]);
    }

    #[test]
    fn a_quick_look_takes_the_first_three_and_turns_reach_all() {
        let all = views(400, 600);
        assert_eq!(Look::Few.pick(&all), all[..3]);
        assert_eq!(Look::Few.pick(&views(224, 448)).len(), 2);
        let turns: Vec<_> = (0..5).flat_map(|i| Look::One(i).pick(&all)).collect();
        assert_eq!(turns, all);
    }
}
