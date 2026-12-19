//! What the pointers on the stage ask of the view. One pointer drags, or
//! clicks if it stays put; two pinch, the view following their midpoint and
//! scaling with their spread, so that the points under both fingers stay under
//! them. A twist of the fingers is not followed: the view's rotation is the
//! panel's, and a turn by accident would cost a new reference at depth. Mouse,
//! pen and touch alike, from positions alone: plain arithmetic, so it is
//! tested natively.

use rsfractal_mandelbrot::mandelbrot::Mandelbrot;

use crate::geometry::Fit;
use crate::input;

/// How far, in CSS pixels, a press may wander and still be a click.
const CLICK_SLOP: f64 = 4.0;

/// The narrowest pinch, in CSS pixels, whose spread is still read as a zoom:
/// two touches closer than this are about one point, and the ratio of two
/// such spreads is noise that would fling the view in or out.
const MIN_SPREAD: f64 = 8.0;

/// A change to the view, in stage pixels: CSS pixels from the stage's
/// top-left corner.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Step {
    /// Moves what was under the pointer by `(dx, dy)`.
    Pan(f64, f64),
    /// Pans by `pan`, then zooms by `factor` about `about`, which stays put;
    /// a factor below one zooms in.
    Pinch {
        pan: (f64, f64),
        about: (f64, f64),
        factor: f64,
    },
}

impl Step {
    /// Applies the step to a view drawn `fit` in the stage. A stage with no
    /// size yet has no frame to step across, and the view is left alone.
    pub fn apply(self, fit: Fit, m: &mut Mandelbrot) {
        if fit.scale.is_nan() || fit.scale <= 0.0 {
            return;
        }
        match self {
            Self::Pan(dx, dy) => m.pan(dx / fit.scale, dy / fit.scale),
            Self::Pinch { pan, about, factor } => {
                m.pan(pan.0 / fit.scale, pan.1 / fit.scale);
                // Not clamped to the frame, as a wheel's point is: the fingers
                // may be in the letterbox, and what is under them still has
                // to stay there.
                let Some((x, y)) = fit.to_bitmap(about) else {
                    return;
                };
                let factor = input::capped_zoom(m.zoom.x, factor);
                m.zoom_toward(x / m.width.max(1) as f64, y / m.height.max(1) as f64, factor);
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Pointer {
    id: i32,
    at: (f64, f64),
}

/// The pointers down on the stage, and what they have done so far.
#[derive(Debug, Default)]
pub struct Gestures {
    /// At most two, in the order they went down.
    pointers: Vec<Pointer>,
    /// Where a lone press went down, while it can still be a click: until it
    /// wanders past the slop, or a second pointer joins it.
    press: Option<(f64, f64)>,
}

impl Gestures {
    /// A pointer went down at `at`. True when it takes part, and the stage
    /// should capture it: a third is left out.
    pub fn down(&mut self, id: i32, at: (f64, f64)) -> bool {
        if let Some(pointer) = self.pointers.iter_mut().find(|p| p.id == id) {
            // Its release was missed; it starts again from here.
            pointer.at = at;
            self.press = (self.pointers.len() == 1).then_some(at);
            return true;
        }
        if self.pointers.len() >= 2 {
            return false;
        }
        self.pointers.push(Pointer { id, at });
        self.press = (self.pointers.len() == 1).then_some(at);
        true
    }

    /// A pointer moved to `to`: what that does to the view, if anything.
    pub fn moved(&mut self, id: i32, to: (f64, f64)) -> Option<Step> {
        let index = self.pointers.iter().position(|p| p.id == id)?;
        let from = self.pointers[index].at;
        if self.pointers.len() == 1 {
            if let Some(press) = self.press {
                // Still a click: the view waits until the press has wandered
                // past the slop, then catches up all at once.
                if distance(press, to) <= CLICK_SLOP {
                    return None;
                }
                self.press = None;
            }
            self.pointers[index].at = to;
            return Some(Step::Pan(to.0 - from.0, to.1 - from.1));
        }
        let other = self.pointers[1 - index].at;
        self.pointers[index].at = to;
        let (before, after) = (midpoint(from, other), midpoint(to, other));
        let (spread_before, spread_after) = (distance(from, other), distance(to, other));
        let factor = if spread_before >= MIN_SPREAD && spread_after >= MIN_SPREAD {
            spread_before / spread_after
        } else {
            1.0
        };
        Some(Step::Pinch {
            pan: (after.0 - before.0, after.1 - before.1),
            about: after,
            factor,
        })
    }

    /// A pointer was let go: where the click was, if it was one. The pointer
    /// left behind by a pinch drags on from where it is.
    pub fn up(&mut self, id: i32) -> Option<(f64, f64)> {
        let index = self.pointers.iter().position(|p| p.id == id)?;
        self.pointers.remove(index);
        if self.pointers.is_empty() {
            self.press.take()
        } else {
            self.press = None;
            None
        }
    }

    /// Whether a pointer is down, and so a change to the view likely on its
    /// way.
    pub fn pressed(&self) -> bool {
        !self.pointers.is_empty()
    }

    /// A pointer the browser took back, or whose capture was lost: it is
    /// gone, and clicks nothing.
    pub fn cancel(&mut self, id: i32) {
        if let Some(index) = self.pointers.iter().position(|p| p.id == id) {
            self.pointers.remove(index);
            self.press = None;
        }
    }
}

/// The pixel of a frame of `size` drawn `fit` that a click at stage point `at`
/// lands on: `None` in the letterbox beside the frame, where there is nothing
/// to zoom to.
pub fn click_pixel(fit: Fit, at: (f64, f64), (width, height): (usize, usize)) -> Option<(f64, f64)> {
    let (x, y) = fit.to_bitmap(at)?;
    ((0.0..=width as f64).contains(&x) && (0.0..=height as f64).contains(&y)).then_some((x, y))
}

/// A click on pixel `(x, y)` of the view: zooms in on that point, or out with
/// `out` (shift held).
pub fn click(m: &mut Mandelbrot, (x, y): (f64, f64), out: bool) {
    let factor = input::capped_zoom(m.zoom.x, if out { 4.0 } else { 0.25 });
    m.zoom(x as f32, y as f32, factor as f32);
}

/// A wheel's zoom by `factor` about pixel `(x, y)` of the view, which stays
/// under the pointer. A point in the letterbox zooms about the nearest edge.
pub fn wheel(m: &mut Mandelbrot, (x, y): (f64, f64), factor: f64) {
    let (fx, fy) = (x / m.width as f64, y / m.height as f64);
    let factor = input::capped_zoom(m.zoom.x, factor);
    m.zoom_toward(fx.clamp(0.0, 1.0), fy.clamp(0.0, 1.0), factor);
}

fn distance(a: (f64, f64), b: (f64, f64)) -> f64 {
    (a.0 - b.0).hypot(a.1 - b.1)
}

fn midpoint(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    ((a.0 + b.0) / 2.0, (a.1 + b.1) / 2.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_press_that_stays_put_is_a_click_where_it_went_down() {
        let mut g = Gestures::default();
        assert!(!g.pressed());
        assert!(g.down(1, (100.0, 50.0)));
        assert!(g.pressed());
        assert_eq!(g.moved(1, (102.0, 51.0)), None);
        assert_eq!(g.moved(1, (97.5, 49.0)), None);
        assert_eq!(g.up(1), Some((100.0, 50.0)));
        assert!(!g.pressed());
        // Released, it is forgotten: a second release clicks nothing.
        assert_eq!(g.up(1), None);
        assert_eq!(g.moved(1, (0.0, 0.0)), None);
    }

    #[test]
    fn a_drag_catches_up_past_the_slop_and_then_follows() {
        let mut g = Gestures::default();
        g.down(1, (100.0, 50.0));
        assert_eq!(g.moved(1, (103.0, 50.0)), None);
        assert_eq!(g.moved(1, (110.0, 50.0)), Some(Step::Pan(10.0, 0.0)));
        assert_eq!(g.moved(1, (111.0, 48.0)), Some(Step::Pan(1.0, -2.0)));
        // Back where it went down, it is a drag that came back, not a click.
        assert_eq!(g.moved(1, (100.0, 50.0)), Some(Step::Pan(-11.0, 2.0)));
        assert_eq!(g.up(1), None);
    }

    #[test]
    fn two_pointers_pinch_about_their_midpoint() {
        let mut g = Gestures::default();
        g.down(1, (100.0, 100.0));
        g.down(2, (200.0, 100.0));
        // Spreading one finger to twice the span zooms in by half, about the
        // new midpoint, which has moved half as far as the finger.
        assert_eq!(
            g.moved(2, (300.0, 100.0)),
            Some(Step::Pinch {
                pan: (50.0, 0.0),
                about: (200.0, 100.0),
                factor: 0.5
            })
        );
        // Both moving alike, one event each, is a pan of the midpoint: the
        // spread the first event changes, the second puts back.
        let steps = [g.moved(1, (110.0, 120.0)), g.moved(2, (310.0, 120.0))];
        let (mut pan, mut zoom) = ((0.0, 0.0), 1.0);
        for step in steps {
            let Some(Step::Pinch {
                pan: (x, y), factor, ..
            }) = step
            else {
                panic!("two pointers pinch");
            };
            (pan, zoom) = ((pan.0 + x, pan.1 + y), zoom * factor);
        }
        assert_eq!(pan, (10.0, 20.0));
        assert!((zoom - 1.0).abs() < 1e-12, "{zoom}");
        // A pinch is never a click, even once one finger is left.
        assert_eq!(g.up(1), None);
        assert_eq!(g.up(2), None);
    }

    #[test]
    fn the_finger_left_after_a_pinch_drags_on_from_where_it_is() {
        let mut g = Gestures::default();
        g.down(1, (100.0, 100.0));
        g.down(2, (200.0, 100.0));
        g.moved(2, (250.0, 100.0));
        g.up(1);
        // No jump back to where it went down, and no slop to cross again.
        assert_eq!(g.moved(2, (252.0, 101.0)), Some(Step::Pan(2.0, 1.0)));
        assert_eq!(g.up(2), None);
    }

    #[test]
    fn a_third_pointer_is_left_out_and_a_cancelled_one_clicks_nothing() {
        let mut g = Gestures::default();
        assert!(g.down(1, (0.0, 0.0)));
        assert!(g.down(2, (50.0, 0.0)));
        assert!(!g.down(3, (90.0, 90.0)));
        assert_eq!(g.moved(3, (95.0, 90.0)), None);
        assert_eq!(g.up(3), None);

        let mut g = Gestures::default();
        g.down(7, (10.0, 10.0));
        g.cancel(7);
        assert!(!g.pressed());
        assert_eq!(g.up(7), None);
        // One pointer of a pinch cancelled leaves the other dragging.
        g.down(1, (0.0, 0.0));
        g.down(2, (50.0, 0.0));
        g.cancel(2);
        assert_eq!(g.moved(1, (1.0, 0.0)), Some(Step::Pan(1.0, 0.0)));
    }

    #[test]
    fn a_missed_release_restarts_the_press() {
        let mut g = Gestures::default();
        g.down(1, (0.0, 0.0));
        g.moved(1, (40.0, 0.0));
        // The release happened outside the page, unseen.
        assert!(g.down(1, (300.0, 300.0)));
        assert_eq!(g.up(1), Some((300.0, 300.0)));
    }

    #[test]
    fn fingers_too_close_to_measure_pan_without_zooming() {
        let mut g = Gestures::default();
        g.down(1, (100.0, 100.0));
        g.down(2, (101.0, 100.0));
        let Some(Step::Pinch { factor, .. }) = g.moved(2, (130.0, 100.0)) else {
            panic!("two pointers pinch");
        };
        assert_eq!(factor, 1.0);
        let Some(Step::Pinch { factor, .. }) = g.moved(2, (100.5, 100.0)) else {
            panic!("two pointers pinch");
        };
        assert_eq!(factor, 1.0);
    }

    /// A small view, letterboxed in a stage of another shape.
    fn view(rotation: f64) -> (Mandelbrot, Fit) {
        let mut m = Mandelbrot::default();
        m.set_resolution(320, 180);
        m.rotation = rotation;
        (m.position.x, m.position.y) = (-0.75, 0.1);
        (m, Fit::contain((320, 180), (800.0, 600.0)))
    }

    /// The point of the plane under a stage point.
    fn under(m: &Mandelbrot, fit: Fit, at: (f64, f64)) -> (f64, f64) {
        let (x, y) = fit.to_bitmap(at).unwrap();
        let c = m.view_basis(m.width as f64, m.height as f64).at(x as f32, y as f32);
        (c.re as f64, c.im as f64)
    }

    /// The whole point of a pinch: what was under each finger is under it
    /// still, as the fingers spread, close and travel, at any rotation of the
    /// view. Each event moves one finger, so a pinch that travels turns the
    /// pair a little between events; with the turn undone by the other
    /// finger's event, the view lands exactly.
    #[test]
    fn a_pinch_keeps_the_plane_under_both_fingers() {
        for rotation in [0.0, 0.9] {
            let (mut m, fit) = view(rotation);
            let mut g = Gestures::default();
            let (mut a, mut b) = ((300.0, 250.0), (420.0, 330.0));
            g.down(1, a);
            g.down(2, b);
            let (under_a, under_b) = (under(&m, fit, a), under(&m, fit, b));
            // Apart along the line between them, closer, then across together.
            let moves = [
                (2, (480.0, 370.0)),
                (1, (270.0, 230.0)),
                (1, (290.0, 215.0)),
                (2, (500.0, 355.0)),
            ];
            for (id, to) in moves {
                *if id == 1 { &mut a } else { &mut b } = to;
                g.moved(id, to).unwrap().apply(fit, &mut m);
            }
            // The fingers end 1.75 times as far apart, and the view zoomed in
            // as much.
            assert!((m.zoom.x - 2.0 / 1.75).abs() < 1e-9, "{}", m.zoom.x);
            let pixel = 2.0 * m.zoom.x / m.width as f64;
            for (finger, was) in [(a, under_a), (b, under_b)] {
                let now = under(&m, fit, finger);
                let drift = (now.0 - was.0).hypot(now.1 - was.1) / pixel;
                assert!(drift < 0.05, "rotation {rotation}: {drift} pixels off at {finger:?}");
            }
        }
    }

    #[test]
    fn a_pan_moves_the_plane_with_the_pointer() {
        let (mut m, fit) = view(0.3);
        let under_before = under(&m, fit, (400.0, 300.0));
        Step::Pan(-35.0, 12.5).apply(fit, &mut m);
        let now = under(&m, fit, (365.0, 312.5));
        assert!((now.0 - under_before.0).abs() < 1e-5 && (now.1 - under_before.1).abs() < 1e-5);
    }

    /// A click centres the point under it and zooms in on it four times, or
    /// out as far with shift, as far as the widest view.
    #[test]
    fn a_click_zooms_on_the_point_under_it() {
        let (mut m, fit) = view(0.4);
        // The frame fills the stage's width: 2.5 stage pixels a pixel, below
        // a band of 75.
        let at = (100.0, 200.0);
        let pixel = click_pixel(fit, at, (m.width, m.height)).unwrap();
        assert_eq!(pixel, (40.0, 50.0));
        let target = under(&m, fit, at);
        click(&mut m, pixel, false);
        assert_eq!(m.zoom.x, 0.5);
        let centre = under(&m, fit, (400.0, 300.0));
        assert!((centre.0 - target.0).abs() < 1e-5 && (centre.1 - target.1).abs() < 1e-5);
        click(&mut m, pixel, true);
        assert_eq!(m.zoom.x, 2.0);
        for _ in 0..3 {
            click(&mut m, (160.0, 90.0), true);
        }
        assert_eq!(m.zoom.x, input::MAX_HALF_WIDTH);

        // The letterbox, above and below the frame, and the frame's edges.
        let size = (m.width, m.height);
        assert_eq!(click_pixel(fit, (400.0, 50.0), size), None);
        assert_eq!(click_pixel(fit, (400.0, 560.0), size), None);
        assert_eq!(click_pixel(fit, (0.0, 75.0), size), Some((0.0, 0.0)));
        assert_eq!(click_pixel(fit, (800.0, 525.0), size), Some((320.0, 180.0)));
        let unlaid = Fit::contain(size, (0.0, 0.0));
        assert_eq!(click_pixel(unlaid, (0.0, 0.0), size), None);
    }

    /// The wheel zooms about the point under the pointer, which stays there.
    #[test]
    fn the_wheel_zooms_about_the_pointer() {
        let (mut m, fit) = view(-0.7);
        let at = (650.0, 180.0);
        let before = under(&m, fit, at);
        let pixel = fit.to_bitmap(at).unwrap();
        wheel(&mut m, pixel, 0.8);
        assert!((m.zoom.x - 1.6).abs() < 1e-12, "{}", m.zoom.x);
        let after = under(&m, fit, at);
        let drift = (after.0 - before.0).hypot(after.1 - before.1) / (2.0 * m.zoom.x / m.width as f64);
        assert!(drift < 0.05, "{drift} pixels");

        // Over the letterbox, about the edge of the frame nearest the pointer.
        let (mut above, _) = view(0.0);
        let mut edge = above.clone();
        wheel(&mut above, (100.0, -40.0), 0.5);
        wheel(&mut edge, (100.0, 0.0), 0.5);
        assert_eq!((above.position.x, above.position.y), (edge.position.x, edge.position.y));
        // Zooming out stops at the widest view.
        wheel(&mut above, (100.0, 0.0), 1e3);
        assert_eq!(above.zoom.x, input::MAX_HALF_WIDTH);
    }

    #[test]
    fn pinching_out_stops_at_the_widest_view_and_nothing_moves_before_layout() {
        let (mut m, fit) = view(0.0);
        let pinch = Step::Pinch {
            pan: (0.0, 0.0),
            about: (400.0, 300.0),
            factor: 1e6,
        };
        pinch.apply(fit, &mut m);
        assert_eq!(m.zoom.x, input::MAX_HALF_WIDTH);

        let (mut m, _) = view(0.0);
        let before = (m.position.x, m.position.y, m.zoom.x);
        let unlaid = Fit::contain((320, 180), (0.0, 0.0));
        Step::Pan(10.0, 10.0).apply(unlaid, &mut m);
        pinch.apply(unlaid, &mut m);
        assert_eq!((m.position.x, m.position.y, m.zoom.x), before);
    }
}
