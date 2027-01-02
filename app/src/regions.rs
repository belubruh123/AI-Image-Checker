//! Finds picture-like rectangles in a screenshot without a neural network.
//!
//! Interface and text blocks are dominated by one exact background colour; photos, renders and
//! video are not, because sensor noise, texture or compression makes neighbouring pixels differ.

use rayon::prelude::*;

const B: usize = 8;
/// Smallest piece, in blocks, that may be cut off a box, such as a half-scrolled thumbnail.
const SLIVER: usize = 4;
/// Most blocks trimmed from each side of a box.
const TRIM: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect {
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
}

impl Rect {
    pub fn area(&self) -> usize {
        self.w * self.h
    }

    fn overlap(&self, o: &Rect) -> usize {
        let w = (self.x + self.w).min(o.x + o.w).saturating_sub(self.x.max(o.x));
        let h = (self.y + self.h).min(o.y + o.h).saturating_sub(self.y.max(o.y));
        w * h
    }

    #[cfg(test)]
    fn iou(&self, o: &Rect) -> f32 {
        let i = self.overlap(o) as f32;
        i / (self.area() + o.area()) as f32 / (1.0 - i / (self.area() + o.area()) as f32)
    }

    fn union(&self, o: &Rect) -> Rect {
        let (x, y) = (self.x.min(o.x), self.y.min(o.y));
        Rect { x, y, w: (self.x + self.w).max(o.x + o.w) - x, h: (self.y + self.h).max(o.y + o.h) - y }
    }
}

/// An RGBA screenshot.
#[derive(Clone, Copy)]
pub struct Frame<'a> {
    pub rgba: &'a [u8],
    pub w: usize,
    pub h: usize,
}

impl Frame<'_> {
    fn px(&self, x: usize, y: usize) -> u32 {
        let i = (y * self.w + x) * 4;
        u32::from_be_bytes([0, self.rgba[i], self.rgba[i + 1], self.rgba[i + 2]])
    }

    /// Share taken by the most common exact colour, and the number of distinct colours.
    fn dominance(&self, colors: &mut [u32]) -> (f32, usize) {
        colors.sort_unstable();
        let (mut best, mut run, mut distinct) = (1, 1, 1);
        for i in 1..colors.len() {
            if colors[i] == colors[i - 1] {
                run += 1;
                best = best.max(run);
            } else {
                run = 1;
                distinct += 1;
            }
        }
        (best as f32 / colors.len() as f32, distinct)
    }

    fn is_picture_block(&self, bx: usize, by: usize) -> bool {
        let mut c = [0u32; B * B];
        for dy in 0..B {
            for dx in 0..B {
                c[dy * B + dx] = self.px(bx * B + dx, by * B + dy);
            }
        }
        let (share, distinct) = self.dominance(&mut c);
        share < 0.25 && distinct >= 14
    }

    /// True when a one-pixel line is almost entirely one colour, so it is not part of a picture.
    fn plain_line(&self, x: usize, y: usize, len: usize, vertical: bool) -> bool {
        self.line_dominance(x, y, len, vertical) > 0.9
    }

    /// Share of a one-pixel line taken by its most common exact colour.
    fn line_dominance(&self, x: usize, y: usize, len: usize, vertical: bool) -> f32 {
        let mut c: Vec<u32> = (0..len)
            .step_by((len / 200).max(1))
            .map(|i| if vertical { self.px(x, y + i) } else { self.px(x + i, y) })
            .collect();
        self.dominance(&mut c).0
    }
}

struct Mask {
    v: Vec<bool>,
    w: usize,
    h: usize,
}

impl Mask {
    fn neighbours(&self, grow: bool) -> Mask {
        let v = (0..self.v.len())
            .into_par_iter()
            .map(|i| {
                let (x, y) = (i % self.w, i / self.w);
                let hit = |x: usize, y: usize| self.v[y * self.w + x] == grow;
                let any = (y.saturating_sub(1)..=(y + 1).min(self.h - 1))
                    .any(|yy| (x.saturating_sub(1)..=(x + 1).min(self.w - 1)).any(|xx| hit(xx, yy)));
                any == grow
            })
            .collect();
        Mask { v, w: self.w, h: self.h }
    }

    fn fill(&self, r: &Rect) -> f32 {
        let n: usize = (r.y..r.y + r.h)
            .map(|y| self.v[y * self.w + r.x..y * self.w + r.x + r.w].iter().filter(|b| **b).count())
            .sum();
        n as f32 / r.area() as f32
    }

    fn components(&self) -> Vec<Rect> {
        let mut seen = vec![false; self.v.len()];
        let (mut out, mut stack) = (Vec::new(), Vec::new());
        for s in 0..self.v.len() {
            if !self.v[s] || seen[s] {
                continue;
            }
            seen[s] = true;
            stack.push(s);
            let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0, 0);
            while let Some(i) = stack.pop() {
                let (x, y) = (i % self.w, i / self.w);
                (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
                let mut visit = |j: usize| {
                    if self.v[j] && !seen[j] {
                        seen[j] = true;
                        stack.push(j);
                    }
                };
                if x > 0 {
                    visit(i - 1);
                }
                if x + 1 < self.w {
                    visit(i + 1);
                }
                if y > 0 {
                    visit(i - self.w);
                }
                if y + 1 < self.h {
                    visit(i + self.w);
                }
            }
            out.push(Rect { x: x0, y: y0, w: x1 - x0 + 1, h: y1 - y0 + 1 });
        }
        out
    }

    /// Cut a box along empty rows or columns, so neighbouring thumbnails become separate boxes.
    fn split(&self, r: Rect, min: usize, out: &mut Vec<Rect>) {
        for vertical in [true, false] {
            let n = if vertical { r.w } else { r.h };
            let line = |i: usize| {
                if vertical { Rect { x: r.x + i, w: 1, ..r } } else { Rect { y: r.y + i, h: 1, ..r } }
            };
            for i in min..n.saturating_sub(min) {
                if self.fill(&line(i)) > 0.04 {
                    continue;
                }
                let (a, b) = if vertical {
                    (Rect { w: i, ..r }, Rect { x: r.x + i + 1, w: r.w - i - 1, ..r })
                } else {
                    (Rect { h: i, ..r }, Rect { y: r.y + i + 1, h: r.h - i - 1, ..r })
                };
                self.split(a, min, out);
                self.split(b, min, out);
                return;
            }
        }
        out.push(r);
    }
}

/// Drop outer rows and columns of blocks that are page rather than picture, such as text touching
/// a thumbnail. One exact colour fills most of a line of text; even a smooth sky varies.
fn trim(f: &Frame, mut r: Rect) -> Rect {
    for _ in 0..TRIM {
        if r.w <= 4 || r.h <= 4 {
            break;
        }
        let page = |x: usize, y: usize, len: usize, vertical: bool| {
            f.line_dominance(x * B + B / 2 * usize::from(vertical), y * B + B / 2 * usize::from(!vertical), len * B, vertical) > 0.5
        };
        let left = page(r.x, r.y, r.h, true);
        let right = page(r.x + r.w - 1, r.y, r.h, true);
        let top = page(r.x, r.y, r.w, false);
        let bottom = page(r.x, r.y + r.h - 1, r.w, false);
        r.x += usize::from(left);
        r.y += usize::from(top);
        r.w -= usize::from(left) + usize::from(right);
        r.h -= usize::from(top) + usize::from(bottom);
    }
    r
}

fn merge_overlapping(mut v: Vec<Rect>) -> Vec<Rect> {
    let mut i = 0;
    while i < v.len() {
        let hit = (i + 1..v.len()).find(|&j| v[i].overlap(&v[j]) * 3 > v[i].area().min(v[j].area()));
        match hit {
            Some(j) => {
                v[i] = v[i].union(&v[j]);
                v.swap_remove(j);
                i = 0;
            }
            None => i += 1,
        }
    }
    v
}

/// Move block-aligned edges to the exact pixel where the picture starts and ends.
fn refine(f: &Frame, r: Rect) -> Rect {
    let (mut x0, mut y0) = (r.x.saturating_sub(B), r.y.saturating_sub(B));
    let (mut x1, mut y1) = ((r.x + r.w + B).min(f.w), (r.y + r.h + B).min(f.h));
    for _ in 0..2 * B {
        if x1 - x0 < 3 * B || y1 - y0 < 3 * B {
            break;
        }
        // Measure along the inner part, so the other margins do not count as picture.
        let (ix, iy, iw, ih) = (x0 + B, y0 + B, x1 - x0 - 2 * B, y1 - y0 - 2 * B);
        x0 += usize::from(f.plain_line(x0, iy, ih, true));
        x1 -= usize::from(f.plain_line(x1 - 1, iy, ih, true));
        y0 += usize::from(f.plain_line(ix, y0, iw, false));
        y1 -= usize::from(f.plain_line(ix, y1 - 1, iw, false));
    }
    Rect { x: x0, y: y0, w: x1 - x0, h: y1 - y0 }
}

/// Picture-like rectangles whose sides are at least `min_side` pixels, largest first.
pub fn find(f: &Frame, min_side: usize) -> Vec<Rect> {
    let (mw, mh) = (f.w / B, f.h / B);
    if mw < 3 || mh < 3 {
        return Vec::new();
    }
    let v = (0..mw * mh).into_par_iter().map(|i| f.is_picture_block(i % mw, i / mw)).collect();
    let raw = Mask { v, w: mw, h: mh };
    let closed = raw.neighbours(true).neighbours(false);
    let min = (min_side / B).max(2);
    let boxes: Vec<Rect> = closed.components().into_iter().filter(|r| r.area() >= 4).collect();
    let mut parts = Vec::new();
    for r in merge_overlapping(boxes) {
        if r.w >= min && r.h >= min {
            raw.split(r, SLIVER, &mut parts); // pieces that are too small are dropped below
        }
    }
    let mut out: Vec<Rect> = parts
        .into_iter()
        .map(|r| trim(f, r))
        .filter(|r| closed.fill(r) >= 0.5)
        .map(|r| refine(f, Rect { x: r.x * B, y: r.y * B, w: r.w * B, h: r.h * B }))
        .filter(|r| r.w >= min_side && r.h >= min_side && r.w.max(r.h) <= 6 * r.w.min(r.h))
        .collect();
    out.sort_by_key(|r| std::cmp::Reverse(r.area()));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn screen(w: usize, h: usize, pictures: &[Rect]) -> Vec<u8> {
        let mut px = vec![245u8; w * h * 4];
        let mut s = 1u32;
        for r in pictures {
            for y in r.y..r.y + r.h {
                for x in r.x..r.x + r.w {
                    for c in 0..3 {
                        s ^= s << 13;
                        s ^= s >> 17;
                        s ^= s << 5;
                        px[(y * w + x) * 4 + c] = ((x + y * (c + 1)) / 6 % 200) as u8 + (s % 24) as u8;
                    }
                }
            }
        }
        px
    }

    fn check(pictures: &[Rect]) {
        let px = screen(1280, 800, pictures);
        let got = find(&Frame { rgba: &px, w: 1280, h: 800 }, 96);
        assert_eq!(got.len(), pictures.len(), "{got:?}");
        for p in pictures {
            assert!(got.iter().any(|g| g.iou(p) > 0.97), "{p:?} not in {got:?}");
        }
    }

    #[test]
    fn finds_exact_edges() {
        check(&[Rect { x: 103, y: 61, w: 517, h: 333 }]);
    }

    #[test]
    fn separates_a_thumbnail_grid() {
        let grid: Vec<Rect> =
            (0..6).map(|i| Rect { x: 40 + i % 3 * 316, y: 50 + i / 3 * 236, w: 300, h: 220 }).collect();
        check(&grid);
    }

    #[test]
    fn ignores_plain_interface() {
        check(&[]);
    }

    #[test]
    fn iou_is_correct() {
        let a = Rect { x: 0, y: 0, w: 10, h: 10 };
        assert!((a.iou(&a) - 1.0).abs() < 1e-5);
        assert!((a.iou(&Rect { x: 5, ..a }) - 1.0 / 3.0).abs() < 1e-5);
        assert_eq!(a.iou(&Rect { x: 20, ..a }), 0.0);
    }
}
