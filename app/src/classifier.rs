//! Runs the exported network on native-resolution crops of a screen region.

use crate::regions::{Frame, Rect};
use fast_image_resize::{images::Image, FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use rayon::prelude::*;
use std::sync::Arc;
use tract_onnx::prelude::*;

pub const SIZE: usize = 224;
/// Larger regions are shrunk to this short side, the largest scale seen in training.
const MAX_SHORT: usize = 768;

pub struct Classifier {
    plan: Arc<TypedRunnableModel>,
}

/// How much of a picture to look at. Fewer crops cost less; on 480 development images the verdict from
/// `Few` was the one from `All` for 97%.
#[derive(Clone, Copy, Debug)]
pub enum Look {
    /// Up to five crops: the centre and the corners, or an even row along a narrow picture.
    All,
    /// Up to three of them.
    Few,
    /// A single one, another for each number.
    One(usize),
}

impl Look {
    fn pick<T: Copy>(self, all: &[T]) -> Vec<T> {
        match self {
            Look::All => all.to_vec(),
            Look::Few if all.len() > 3 => vec![all[0], all[all.len() / 4], all[all.len() - 1]],
            Look::Few => all.to_vec(),
            Look::One(i) => vec![all[i % all.len()]],
        }
    }
}

/// Crop corners covering an h x w picture. Mirrors `crop_grid` in training/train.py.
fn crop_grid(h: usize, w: usize) -> Vec<(usize, usize)> {
    let (my, mx) = (h - SIZE, w - SIZE);
    if h.min(w) * 2 >= SIZE * 3 {
        return vec![(my / 2, mx / 2), (0, 0), (0, mx), (my, 0), (my, mx)];
    }
    let n = ((h.max(w) as f32 / SIZE as f32).round() as usize).clamp(1, 5);
    (0..n)
        .map(|i| {
            let a = if n > 1 { i as f32 / (n - 1) as f32 } else { 0.5 };
            let at = |m: usize, long: bool| (m as f32 * if long { a } else { 0.5 }) as usize;
            (at(my, h > w), at(mx, w >= h))
        })
        .collect()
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

    /// Calibrated probability that one 224x224 RGB crop is AI-generated.
    fn crop_probability(&self, rgb: &[u8], stride: usize, y: usize, x: usize) -> TractResult<f32> {
        let input = tract_ndarray::Array4::from_shape_fn((1, 3, SIZE, SIZE), |(_, c, j, i)| {
            rgb[((y + j) * stride + x + i) * 3 + c] as f32 / 255.0
        });
        let out = self.plan.run(tvec!(Tensor::from(input).into_tvalue()))?;
        Ok(out[0].to_plain_array_view::<f32>()?.iter().copied().next().unwrap_or(0.5))
    }

    /// Mean logit over the crops of `look`, and their number. Positive means AI-generated.
    pub fn logit(&self, f: &Frame, r: &Rect, look: Look) -> TractResult<(f32, usize)> {
        let mut rgb = rgb_region(f, r);
        let (mut w, mut h) = (r.w, r.h);
        let scale = (SIZE as f32 / w.min(h) as f32).max((MAX_SHORT as f32 / w.min(h) as f32).min(1.0));
        if scale != 1.0 {
            let nw = ((w as f32 * scale).round() as usize).max(SIZE);
            let nh = ((h as f32 * scale).round() as usize).max(SIZE);
            let src = Image::from_vec_u8(w as u32, h as u32, rgb, PixelType::U8x3)?;
            let mut dst = Image::new(nw as u32, nh as u32, PixelType::U8x3);
            let filter = if scale < 1.0 { FilterType::Box } else { FilterType::Bilinear };
            let options = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(filter));
            Resizer::new().resize(&src, &mut dst, &options)?;
            (rgb, w, h) = (dst.into_vec(), nw, nh);
        }
        let logits = look
            .pick(&crop_grid(h, w))
            .into_par_iter()
            .map(|(y, x)| {
                let p = self.crop_probability(&rgb, w, y, x)?.clamp(1e-4, 1.0 - 1e-4);
                Ok((p / (1.0 - p)).ln())
            })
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

    #[test]
    fn grid_matches_training() {
        assert_eq!(crop_grid(224, 224), [(0, 0)]);
        assert_eq!(crop_grid(224, 448), [(0, 0), (0, 224)]);
        assert_eq!(crop_grid(300, 224), [(38, 0)]);
        assert_eq!(crop_grid(224, 2000).len(), 5);
        assert_eq!(crop_grid(400, 600), [(88, 188), (0, 0), (0, 376), (176, 0), (176, 376)]);
    }

    #[test]
    fn a_quick_look_takes_the_centre_and_two_opposite_corners() {
        let all = crop_grid(400, 600);
        assert_eq!(Look::Few.pick(&all), [(88, 188), (0, 0), (176, 376)]);
        assert_eq!(Look::Few.pick(&crop_grid(224, 448)), [(0, 0), (0, 224)]);
        let turns: Vec<_> = (0..5).flat_map(|i| Look::One(i).pick(&all)).collect();
        assert_eq!(turns, all);
        assert_eq!(Look::One(7).pick(&crop_grid(224, 224)), [(0, 0)]);
    }
}
