//! One look at the screen: what was found, and whether anything has moved since.

use crate::classifier::{probability, Classifier, Look};
use crate::regions::{find, Frame, Rect};
use crate::MIN_SIDE;
use std::error::Error;

/// Most pictures judged in one scan, the largest first.
const MOST: usize = 16;
/// With more pictures than this, each one gets fewer views, so that the answer comes soon.
const THOROUGH: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Ai,
    Real,
    Unsure,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Found {
    pub rect: Rect,
    /// Chance that the picture is AI-generated.
    pub p: f32,
}

impl Found {
    pub fn verdict(&self) -> Verdict {
        match self.p {
            p if p >= 0.65 => Verdict::Ai,
            p if p <= 0.35 => Verdict::Real,
            _ => Verdict::Unsure,
        }
    }

    pub fn label(&self) -> String {
        match self.verdict() {
            Verdict::Ai => format!("AI {:.0}%", self.p * 100.0),
            Verdict::Real => format!("Real {:.0}%", (1.0 - self.p) * 100.0),
            Verdict::Unsure => format!("Not sure (AI {:.0}%)", self.p * 100.0),
        }
    }

    pub fn color(&self) -> [u8; 3] {
        match self.verdict() {
            Verdict::Ai => [214, 48, 62],
            Verdict::Real => [24, 132, 84],
            Verdict::Unsure => [96, 96, 104],
        }
    }
}

/// Find the pictures in a screenshot and judge each one.
pub fn judge(model: &Classifier, f: &Frame) -> Result<Vec<Found>, Box<dyn Error>> {
    let mut regions = find(f, MIN_SIDE); // largest first
    regions.truncate(MOST);
    let look = if regions.len() > THOROUGH { Look::Few } else { Look::All };
    regions.into_iter().map(|rect| Ok(Found { rect, p: probability(model.logit(f, &rect, look)?.0) })).collect()
}

/// Width of the zone around a picture that its box may cover, in screen pixels.
const BOX: usize = 12;
/// Size of the corner that its tag may cover.
const TAG: (usize, usize) = (420, 64);
/// Distance of the points that are watched around a picture.
const RING: usize = BOX + 4;
/// A colour change of at most this much (0..255) does not count.
const SAME: u8 = 24;
/// Share of the points around or inside a picture that must change to count as movement.
const MOVED: f32 = 0.1;

/// Notices movement by comparing a few thousand points in and around the pictures with the first screenshot.
/// Points that our own boxes and tags may cover are left out.
pub struct Watch {
    size: (usize, usize),
    spots: Vec<Spots>,
}

struct Spots {
    inside: Vec<(usize, [u8; 3])>,
    around: Vec<(usize, [u8; 3])>,
    /// Plays by itself, so only the points around it say whether it has moved.
    video: bool,
}

fn changed(f: &Frame, points: &[(usize, [u8; 3])]) -> bool {
    let n = points.iter().filter(|(p, was)| (0..3).any(|c| f.rgba[p + c].abs_diff(was[c]) > SAME)).count();
    n as f32 > MOVED * points.len() as f32
}

impl Watch {
    pub fn new(f: &Frame, pictures: &[Rect]) -> Self {
        let within = |x: usize, y: usize, r: &Rect, room: usize| {
            x + room >= r.x && x < r.x + r.w + room && y + room >= r.y && y < r.y + r.h + room
        };
        let tagged = |x: usize, y: usize| {
            pictures.iter().any(|r| {
                let (right, bottom) = (r.x + r.w, r.y + r.h);
                x < right && x + TAG.0 >= right && y < bottom && y + TAG.1 >= bottom
            })
        };
        let point = |x: usize, y: usize| {
            let p = (y * f.w + x) * 4;
            (p, [f.rgba[p], f.rgba[p + 1], f.rgba[p + 2]])
        };
        let spots = pictures.iter().map(|r| {
            let (sx, sy) = ((r.w / 40).max(1), (r.h / 40).max(1));
            let inside = (r.y + 2..r.y + r.h - 2)
                .step_by(sy)
                .flat_map(|y| (r.x + 2..r.x + r.w - 2).step_by(sx).map(move |x| (x, y)))
                .filter(|(x, y)| !tagged(*x, *y))
                .filter(|(x, y)| !pictures.iter().any(|o| o != r && within(*x, *y, o, BOX)))
                .map(|(x, y)| point(x, y))
                .collect();
            let (left, top) = (r.x.checked_sub(RING), r.y.checked_sub(RING));
            let (right, bottom) = (Some(r.x + r.w + RING), Some(r.y + r.h + RING));
            let rows = [top, bottom].into_iter().flatten();
            let columns = [left, right].into_iter().flatten();
            let around = rows
                .flat_map(|y| (r.x..r.x + r.w).step_by(4).map(move |x| (x, y)))
                .chain(columns.flat_map(|x| (r.y..r.y + r.h).step_by(4).map(move |y| (x, y))))
                .filter(|(x, y)| *x < f.w && *y < f.h && !tagged(*x, *y))
                .filter(|(x, y)| !pictures.iter().any(|o| within(*x, *y, o, BOX)))
                .map(|(x, y)| point(x, y))
                .collect();
            Spots { inside, around, video: false }
        });
        Self { size: (f.w, f.h), spots: spots.collect() }
    }

    /// Call once, with a screenshot from right after the pictures were judged: those that have changed while
    /// nothing around them has are videos.
    pub fn note_videos(&mut self, f: &Frame) {
        if self.size == (f.w, f.h) {
            for s in &mut self.spots {
                s.video = changed(f, &s.inside);
            }
        }
    }

    /// Whether something in a box moves all the time, as a video or a game does.
    pub fn has_video(&self) -> bool {
        self.spots.iter().any(|s| s.video)
    }

    pub fn moved(&self, f: &Frame) -> bool {
        self.size != (f.w, f.h)
            || self.spots.iter().any(|s| changed(f, &s.around) || (!s.video && changed(f, &s.inside)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: usize = 900;
    const H: usize = 700;

    /// A grey page with two pictures, each with a pattern of its own.
    fn page(at: &[Rect], phase: usize) -> Vec<u8> {
        let mut px = vec![240u8; W * H * 4];
        for (i, r) in at.iter().enumerate() {
            for y in 0..r.h {
                for x in 0..r.w {
                    let v = ((x * 7 + y * 13 + (i + 1) * 31 + phase * 90) % 200) as u8;
                    px[((r.y + y) * W + r.x + x) * 4..][..3].fill(v);
                }
            }
        }
        px
    }

    fn at(dy: usize) -> [Rect; 2] {
        [Rect { x: 60, y: 200 - dy, w: 300, h: 300 }, Rect { x: 400, y: 200 - dy, w: 400, h: 300 }]
    }

    fn frame(rgba: &[u8]) -> Frame<'_> {
        Frame { rgba, w: W, h: H }
    }

    #[test]
    fn our_own_boxes_are_not_movement() {
        let first = page(&at(0), 0);
        let watch = Watch::new(&frame(&first), &at(0));
        let mut shown = first.clone();
        let mut fill = |x0: usize, y0: usize, x1: usize, y1: usize| {
            for y in y0..y1 {
                shown[(y * W + x0) * 4..(y * W + x1) * 4].fill(1);
            }
        };
        for r in at(0) {
            // A thick box, as on a screen with large scaling, and a tag.
            fill(r.x - 9, r.y - 9, r.x + r.w + 9, r.y);
            fill(r.x - 9, r.y + r.h, r.x + r.w + 9, r.y + r.h + 9);
            fill(r.x - 9, r.y, r.x, r.y + r.h);
            fill(r.x + r.w, r.y, r.x + r.w + 9, r.y + r.h);
            fill(r.x + r.w - 290, r.y + r.h - 60, r.x + r.w, r.y + r.h);
        }
        assert!(!watch.moved(&frame(&first)));
        assert!(!watch.moved(&frame(&shown)));
    }

    #[test]
    fn scrolling_or_another_picture_is_movement() {
        let watch = Watch::new(&frame(&page(&at(0), 0)), &at(0));
        for dy in [20, 60, 180] {
            assert!(watch.moved(&frame(&page(&at(dy), 0))), "scrolled by {dy}");
        }
        assert!(watch.moved(&frame(&page(&at(0), 1))));
        assert!(watch.moved(&Frame { rgba: &vec![0; 100 * 100 * 4], w: 100, h: 100 }));
    }

    #[test]
    fn a_playing_video_keeps_its_box_until_it_is_scrolled() {
        let mut watch = Watch::new(&frame(&page(&at(0), 0)), &at(0));
        assert!(!watch.has_video());
        watch.note_videos(&frame(&page(&at(0), 1)));
        assert!(watch.has_video());
        assert!(!watch.moved(&frame(&page(&at(0), 2))));
        assert!(watch.moved(&frame(&page(&at(60), 2))));
    }
}
