//! Follows regions between screenshots: still pictures are classified once, video is averaged.

use crate::classifier::probability;
use crate::regions::{Frame, Rect};

const GRID: usize = 12;
/// Mean thumbnail change (0..255) below which the picture counts as unchanged.
const SAME: f32 = 1.5;
/// Change above which it is a different picture, for example a scene cut or a page scroll.
const CUT: f32 = 28.0;
/// Most views that count towards a video's average.
const MEMORY: f32 = 12.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Ai,
    Real,
    Unsure,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Track {
    pub rect: Rect,
    logit: f32,
    weight: f32,
    looks: usize,
    missed: u8,
    look: [u8; GRID * GRID],
}

impl Track {
    pub fn probability(&self) -> f32 {
        probability(self.logit)
    }

    pub fn verdict(&self) -> Verdict {
        match self.probability() {
            p if p >= 0.65 => Verdict::Ai,
            p if p <= 0.35 => Verdict::Real,
            _ => Verdict::Unsure,
        }
    }
}

/// A tiny grey thumbnail, used only to notice change.
fn look(f: &Frame, r: &Rect) -> [u8; GRID * GRID] {
    std::array::from_fn(|i| {
        let (cw, ch) = ((r.w / GRID).max(1), (r.h / GRID).max(1));
        let (x0, y0) = (r.x + i % GRID * cw, r.y + i / GRID * ch);
        let (mut sum, mut n) = (0u32, 0u32);
        for y in (y0..(y0 + ch).min(f.h)).step_by((ch / 6).max(1)) {
            for x in (x0..(x0 + cw).min(f.w)).step_by((cw / 6).max(1)) {
                let p = (y * f.w + x) * 4;
                sum += (f.rgba[p] as u32 + 2 * f.rgba[p + 1] as u32 + f.rgba[p + 2] as u32) / 4;
                n += 1;
            }
        }
        (sum / n.max(1)) as u8
    })
}

fn change(a: &[u8], b: &[u8]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x.abs_diff(*y) as f32).sum::<f32>() / a.len() as f32
}

#[derive(Default)]
pub struct Tracker {
    tracks: Vec<Track>,
}

impl Tracker {
    /// Match regions to tracks, calling `classify` only for new or changed pictures. It is told how often the
    /// picture was looked at before, and returns the mean logit and the number of views behind it.
    /// Once `budget` views are used, the other regions wait for the next screenshot.
    pub fn update<E>(
        &mut self,
        f: &Frame,
        regions: &[Rect],
        budget: usize,
        mut classify: impl FnMut(&Rect, usize) -> Result<(f32, usize), E>,
    ) -> Result<&[Track], E> {
        let mut old = std::mem::take(&mut self.tracks);
        let mut used = 0;
        let mut pairs: Vec<(&Rect, Option<Track>)> = Vec::with_capacity(regions.len());
        for r in regions {
            let best = old
                .iter()
                .enumerate()
                .map(|(i, t)| (i, t.rect.iou(r)))
                .filter(|(_, iou)| *iou > 0.6)
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(i, _)| i);
            pairs.push((r, best.map(|i| old.swap_remove(i))));
        }
        // New pictures first, then the ones judged least often, so moving video cannot starve others.
        pairs.sort_by(|a, b| {
            let seen = |t: &Option<Track>| t.as_ref().map_or(0.0, |t| t.weight);
            seen(&a.1).total_cmp(&seen(&b.1))
        });
        for (r, known) in pairs {
            let now = look(f, r);
            let moved = known.as_ref().map(|t| change(&t.look, &now));
            if let (Some(t), Some(d)) = (&known, moved) {
                if d < SAME || (used >= budget && d < CUT) {
                    self.tracks.push(Track { rect: *r, missed: 0, ..t.clone() });
                    continue;
                }
            }
            if used >= budget {
                continue;
            }
            let same = known.filter(|_| moved.is_some_and(|d| d < CUT));
            let (logit, views) = classify(r, same.as_ref().map_or(0, |t| t.looks))?;
            used += views;
            let views = views as f32;
            self.tracks.push(match same {
                Some(t) => {
                    let weight = (t.weight + views).min(MEMORY);
                    let logit = t.logit + (logit - t.logit) * views / weight;
                    Track { rect: *r, logit, weight, looks: t.looks + 1, missed: 0, look: now }
                }
                None => Track { rect: *r, logit, weight: views, looks: 1, missed: 0, look: now },
            });
        }
        // Keep a lost region for two screenshots, so one missed detection does not flicker, unless
        // something else is there now.
        let lost = old.into_iter().filter(|t| t.missed < 2 && regions.iter().all(|r| r.iou(&t.rect) < 0.05));
        self.tracks.extend(lost.map(|t| Track { missed: t.missed + 1, ..t }));
        Ok(&self.tracks)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::convert::Infallible;

    const R: Rect = Rect { x: 0, y: 0, w: 120, h: 120 };

    fn run(t: &mut Tracker, level: u8, regions: &[Rect], logit: f32) -> (usize, Vec<Track>) {
        let px = vec![level; 240 * 120 * 4];
        let mut calls = 0;
        let out = t.update(&Frame { rgba: &px, w: 240, h: 120 }, regions, 4, |_, _| {
            calls += 1;
            Ok::<_, Infallible>((logit, 1))
        });
        let tracks = out.unwrap().to_vec();
        (calls, tracks)
    }

    #[test]
    fn still_pictures_are_classified_once() {
        let mut t = Tracker::default();
        assert_eq!(run(&mut t, 100, &[R], 3.0).0, 1);
        assert_eq!(run(&mut t, 100, &[R], -3.0).0, 0);
        assert_eq!(run(&mut t, 100, &[R], -3.0).1[0].verdict(), Verdict::Ai);
    }

    #[test]
    fn video_is_averaged_and_cuts_reset() {
        let mut t = Tracker::default();
        run(&mut t, 100, &[R], 4.0);
        let (calls, v) = run(&mut t, 110, &[R], 0.0);
        assert_eq!(calls, 1);
        assert!((v[0].logit - 2.0).abs() < 1e-5);
        assert_eq!(run(&mut t, 200, &[R], -4.0).1[0].verdict(), Verdict::Real);
    }

    #[test]
    fn a_first_look_with_more_views_counts_for_more() {
        let (mut t, mut looks) = (Tracker::default(), Vec::new());
        for (level, logit, views) in [(100, 4.0, 3), (110, 0.0, 1), (200, -4.0, 3)] {
            let px = vec![level; 240 * 120 * 4];
            t.update(&Frame { rgba: &px, w: 240, h: 120 }, &[R], 9, |_, n| {
                looks.push(n);
                Ok::<_, Infallible>((logit, views))
            })
            .unwrap();
            looks.push((t.tracks[0].logit * 10.0) as usize); // negative becomes 0
        }
        assert_eq!(looks, [0, 40, 1, 30, 0, 0]); // the last one is another picture, so it starts again
    }

    #[test]
    fn lost_regions_expire() {
        let mut t = Tracker::default();
        run(&mut t, 100, &[R], 3.0);
        assert_eq!(run(&mut t, 100, &[], 0.0).1.len(), 1);
        assert_eq!(run(&mut t, 100, &[], 0.0).1.len(), 1);
        assert_eq!(run(&mut t, 100, &[], 0.0).1.len(), 0);
    }

    #[test]
    fn a_lost_region_goes_at_once_when_another_takes_its_place() {
        let mut t = Tracker::default();
        run(&mut t, 100, &[R], 3.0);
        let scrolled = Rect { y: 60, h: 60, ..R };
        let v = run(&mut t, 200, &[scrolled], 0.0).1;
        assert_eq!(v.iter().map(|t| t.rect).collect::<Vec<_>>(), [scrolled]);
    }

    #[test]
    fn changing_pictures_do_not_starve_new_ones() {
        let (mut t, video, new) = (Tracker::default(), R, Rect { x: 120, ..R });
        run(&mut t, 100, &[video], 1.0);
        let px = vec![110; 240 * 120 * 4];
        let mut asked = Vec::new();
        t.update(&Frame { rgba: &px, w: 240, h: 120 }, &[video, new], 1, |r, _| {
            asked.push(*r);
            Ok::<_, Infallible>((1.0, 1))
        })
        .unwrap();
        assert_eq!(asked, [new]);
        assert_eq!(t.tracks.len(), 2);
    }

    #[test]
    fn budget_limits_work_per_screenshot() {
        let px = vec![90; 240 * 120 * 4];
        let (mut t, mut calls) = (Tracker::default(), 0);
        let two = [R, Rect { x: 120, ..R }];
        let f = Frame { rgba: &px, w: 240, h: 120 };
        t.update(&f, &two, 3, |_, _| { calls += 1; Ok::<_, Infallible>((1.0, 3)) }).unwrap();
        assert_eq!((calls, t.tracks.len()), (1, 1));
    }
}
