//! Where a view's pixels are: in the complex plane, in another view's pixels,
//! and on the page. Plain arithmetic, so it is tested natively.

use dashu::complex::CBig;
use rsfractal_mandelbrot::mandelbrot::Mandelbrot;
use rsfractal_mandelbrot::perturbation::to_f64_parts;

/// What it takes to say where a view's pixels sit in the plane: pixel `p` of a
/// `width × height` view shows `c = centre + pixel·R(rotation)·(p - size/2)`,
/// the map the renderers' bases are built from.
#[derive(Clone, Debug)]
pub struct Geometry {
    centre: (f64, f64),
    /// The exact centre, once the view is deep enough to have one. Two deep
    /// views are told apart by subtracting these: their f64 centres can be
    /// equal while the views are a whole frame apart.
    exact: Option<CBig>,
    half_width: f64,
    rotation: f64,
    pub width: usize,
    pub height: usize,
}

impl Geometry {
    pub fn of(mandelbrot: &Mandelbrot) -> Self {
        let centre = match &mandelbrot.high_precision_position {
            Some(exact) => to_f64_parts(exact).into(),
            None => (mandelbrot.position.x as f64, mandelbrot.position.y as f64),
        };
        Self {
            centre,
            exact: mandelbrot.high_precision_position.clone(),
            half_width: mandelbrot.zoom.x,
            rotation: mandelbrot.rotation,
            width: mandelbrot.width,
            height: mandelbrot.height,
        }
    }

    /// The side of one pixel in the plane. Pixels are square.
    fn pixel(&self) -> f64 {
        2.0 * self.half_width / self.width.max(1) as f64
    }

    fn middle(&self) -> (f64, f64) {
        (self.width as f64 / 2.0, self.height as f64 / 2.0)
    }

    /// `self`'s centre less `other`'s, in the plane.
    fn offset_from(&self, other: &Self) -> (f64, f64) {
        match (&self.exact, &other.exact) {
            (Some(a), Some(b)) => to_f64_parts(&(a - b)).into(),
            _ => (self.centre.0 - other.centre.0, self.centre.1 - other.centre.1),
        }
    }
}

/// `(x, y) ↦ (a·x + c·y + e, b·x + d·y + f)`: CSS's `matrix(a, b, c, d, e, f)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Affine {
    pub a: f64,
    pub b: f64,
    pub c: f64,
    pub d: f64,
    pub e: f64,
    pub f: f64,
}

impl Affine {
    pub const IDENTITY: Self = Self {
        a: 1.0,
        b: 0.0,
        c: 0.0,
        d: 1.0,
        e: 0.0,
        f: 0.0,
    };

    #[cfg(test)]
    pub(crate) fn apply(&self, (x, y): (f64, f64)) -> (f64, f64) {
        (self.a * x + self.c * y + self.e, self.b * x + self.d * y + self.f)
    }

    /// How much the map scales lengths by.
    fn scale(&self) -> f64 {
        (self.a * self.d - self.b * self.c).abs().sqrt()
    }

    pub fn css(&self) -> String {
        let Self { a, b, c, d, e, f } = self;
        format!("matrix({a}, {b}, {c}, {d}, {e}, {f})")
    }
}

/// Pixel coordinates of `from` to the pixel coordinates of `to` that show the
/// same point of the plane: a rotation, a scale and a shift.
pub fn pixel_map(from: &Geometry, to: &Geometry) -> Affine {
    let scale = from.pixel() / to.pixel();
    let (sin, cos) = (from.rotation - to.rotation).sin_cos();
    let (a, b, c, d) = (scale * cos, scale * sin, -scale * sin, scale * cos);
    // Where `from`'s centre lands in `to`'s pixels: the offset between the
    // centres, turned onto `to`'s axes and measured in its pixels.
    let (re, im) = from.offset_from(to);
    let (sin_to, cos_to) = to.rotation.sin_cos();
    let along = (
        (cos_to * re + sin_to * im) / to.pixel(),
        (-sin_to * re + cos_to * im) / to.pixel(),
    );
    let (from_middle, to_middle) = (from.middle(), to.middle());
    Affine {
        a,
        b,
        c,
        d,
        e: to_middle.0 + along.0 - (a * from_middle.0 + c * from_middle.1),
        f: to_middle.1 + along.1 - (b * from_middle.0 + d * from_middle.1),
    }
}

/// Where a `width × height` bitmap lands when drawn `object-fit: contain` in a
/// box of `size`: scaled to fit whole, and centred.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fit {
    pub scale: f64,
    pub origin: (f64, f64),
}

impl Fit {
    pub fn contain((width, height): (usize, usize), size: (f64, f64)) -> Self {
        let (width, height) = (width.max(1) as f64, height.max(1) as f64);
        let scale = (size.0 / width).min(size.1 / height);
        Self {
            scale,
            origin: ((size.0 - width * scale) / 2.0, (size.1 - height * scale) / 2.0),
        }
    }

    /// A point of the box, in bitmap pixels; `None` while the box is empty,
    /// as it is before the page is laid out.
    pub fn to_bitmap(self, (x, y): (f64, f64)) -> Option<(f64, f64)> {
        let point = ((x - self.origin.0) / self.scale, (y - self.origin.1) / self.scale);
        (self.scale > 0.0 && point.0.is_finite() && point.1.is_finite()).then_some(point)
    }
}

/// How far a frame may be stretched or shrunk and still stand in for the view.
/// Past this it is a smear or a speck, and the transform's numbers are beyond
/// what a browser lays out faithfully.
const PREVIEW_SCALE: f64 = 1e4;

/// The transform that makes a canvas holding a frame of `shown`, drawn
/// `object-fit: contain` in a box of `size`, show it where a frame of `view`
/// would be: the old frame follows every pan, zoom and turn at once, until the
/// render of the new view replaces it. `None` when the two are too far apart
/// for the old frame to show anything useful.
pub fn preview(shown: &Geometry, view: &Geometry, size: (f64, f64)) -> Option<Affine> {
    let (from, to) = (
        Fit::contain((shown.width, shown.height), size),
        Fit::contain((view.width, view.height), size),
    );
    // A box point b holds the shown pixel (b - from.origin) / from.scale, which
    // belongs at to.origin + to.scale · map(pixel). Written out rather than
    // composed, so that the unchanged view comes out as exactly no transform.
    let map = pixel_map(shown, view);
    let ratio = to.scale / from.scale;
    let (a, b, c, d) = (ratio * map.a, ratio * map.b, ratio * map.c, ratio * map.d);
    let preview = Affine {
        a,
        b,
        c,
        d,
        e: to.origin.0 + to.scale * map.e - (a * from.origin.0 + c * from.origin.1),
        f: to.origin.1 + to.scale * map.f - (b * from.origin.0 + d * from.origin.1),
    };
    let finite = [a, b, c, d, preview.e, preview.f].iter().all(|v| v.is_finite());
    let reach = size.0.max(size.1) * PREVIEW_SCALE;
    (finite
        && (1.0 / PREVIEW_SCALE..=PREVIEW_SCALE).contains(&preview.scale())
        && preview.e.abs() < reach
        && preview.f.abs() < reach)
        .then_some(preview)
}

/// The canvas's `transform` for a [`preview`]: `None` before the first frame,
/// `Some(None)` when the frame is too far from the view to stand in for it.
/// The frame of the view itself is left untransformed.
pub fn transform(preview: Option<Option<Affine>>) -> String {
    match preview {
        Some(Some(map)) if map != Affine::IDENTITY => map.css(),
        _ => "none".to_string(),
    }
}

/// The canvas's `visibility` for a [`preview`]: hidden while its frame is too
/// far from the view to stand in for it.
pub fn visibility(preview: Option<Option<Affine>>) -> &'static str {
    if matches!(preview, Some(None)) {
        "hidden"
    } else {
        "visible"
    }
}

/// The canvas's `image-rendering`, for the frame on it, of `frame` pixels if
/// there is one, drawn in a box of `size`. Blown up, a frame shows its pixels;
/// shrunk, as a frame larger than the window is, nearest-pixel sampling would
/// alias it, where smooth sampling averages it down.
pub fn image_rendering(frame: Option<(usize, usize)>, size: (f64, f64)) -> &'static str {
    let shrunk = frame.is_some_and(|frame| Fit::contain(frame, size).scale < 1.0);
    if shrunk { "auto" } else { "pixelated" }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rsfractal_mandelbrot::perturbation::complex_from_f64;

    fn view(centre: (f64, f64), half_width: f64, rotation: f64, size: (usize, usize)) -> Mandelbrot {
        let mut m = Mandelbrot::default();
        m.rotation = rotation;
        m.set_resolution(size.0, size.1);
        m.set_zoom(half_width);
        m.position.x = centre.0 as f32;
        m.position.y = centre.1 as f32;
        m
    }

    fn close(a: (f64, f64), b: (f64, f64), tolerance: f64) -> bool {
        (a.0 - b.0).abs() < tolerance && (a.1 - b.1).abs() < tolerance
    }

    #[test]
    fn a_view_maps_onto_itself_unchanged() {
        let g = Geometry::of(&view((-0.5, 0.1), 1.5, 0.7, (320, 180)));
        let map = pixel_map(&g, &g);
        for p in [(0.0, 0.0), (319.0, 179.0), (17.5, 99.25)] {
            assert!(close(map.apply(p), p, 1e-9));
        }
    }

    /// The map is checked against the library's own pixel → plane basis: a
    /// pixel of one view and its image in the other show the same `c`.
    #[test]
    fn mapped_pixels_show_the_same_point_of_the_plane() {
        let pairs = [
            (
                view((-0.5, 0.0), 2.0, 0.0, (320, 180)),
                view((-0.7, 0.2), 0.5, 0.0, (320, 180)),
            ),
            (
                view((-0.5, 0.0), 2.0, 0.3, (320, 180)),
                view((-0.6, -0.1), 1.0, -1.2, (200, 300)),
            ),
            (
                view((0.25, 0.5), 0.1, 2.5, (64, 48)),
                view((0.3, 0.45), 0.4, 0.0, (640, 360)),
            ),
        ];
        for (from, to) in &pairs {
            let map = pixel_map(&Geometry::of(from), &Geometry::of(to));
            let (from_basis, to_basis) = (
                from.view_basis(from.width as f64, from.height as f64),
                to.view_basis(to.width as f64, to.height as f64),
            );
            let pixel = 2.0 * to.zoom.x / to.width as f64;
            for p in [(0.0, 0.0), (10.0, 20.0), (from.width as f64, from.height as f64 / 3.0)] {
                let q = map.apply(p);
                let a = from_basis.at(p.0 as f32, p.1 as f32);
                let b = to_basis.at(q.0 as f32, q.1 as f32);
                // f32 bases: agreement to a small fraction of the coarser pixel.
                let tolerance = 1e-5 + 1e-3 * pixel;
                assert!(
                    close((a.re as f64, a.im as f64), (b.re as f64, b.im as f64), tolerance),
                    "{p:?} → {q:?}: {a} against {b}"
                );
            }
        }
    }

    /// Far below f64's resolution of the centre, the views are told apart by
    /// their exact centres.
    #[test]
    fn deep_views_are_told_apart_exactly() {
        let mut from = view((-0.75, 0.1), 1e-30, 0.0, (100, 100));
        let mut to = from.clone();
        from.high_precision_position = Some(complex_from_f64(-0.75, 0.1, 200));
        // Ten pixels to the right of `from`'s centre.
        let pixel = 2e-30 / 100.0;
        to.high_precision_position = Some(complex_from_f64(-0.75, 0.1, 200) + complex_from_f64(10.0 * pixel, 0.0, 200));
        let map = pixel_map(&Geometry::of(&from), &Geometry::of(&to));
        // `to`'s centre is `from`'s pixel 60, so `from`'s centre is 10 left of it.
        assert!(close(map.apply((50.0, 50.0)), (40.0, 50.0), 1e-6));
    }

    #[test]
    fn contain_letterboxes_on_the_short_side() {
        let wide = Fit::contain((1600, 900), (800.0, 900.0));
        assert_eq!(wide.scale, 0.5);
        assert_eq!(wide.origin, (0.0, 225.0));
        let tall = Fit::contain((100, 100), (300.0, 200.0));
        assert_eq!((tall.scale, tall.origin), (2.0, (50.0, 0.0)));
        assert_eq!(tall.to_bitmap((50.0, 0.0)), Some((0.0, 0.0)));
        assert_eq!(tall.to_bitmap((250.0, 200.0)), Some((100.0, 100.0)));
        // Before the page is laid out, the box has no size to map from.
        assert_eq!(Fit::contain((100, 100), (0.0, 0.0)).to_bitmap((1.0, 1.0)), None);
    }

    #[test]
    fn the_preview_of_the_shown_view_is_no_change() {
        let g = Geometry::of(&view((-0.5, 0.0), 2.0, 0.4, (640, 360)));
        // Exactly: the page leaves out a transform that changes nothing.
        assert_eq!(preview(&g, &g, (1000.0, 700.0)), Some(Affine::IDENTITY));
        assert_eq!(preview(&g, &g, (1000.0 / 3.0, 700.1)), Some(Affine::IDENTITY));
    }

    /// A click re-centres on the pixel it lands on: until the render lands,
    /// the old frame is stretched so that pixel sits in the middle of the box.
    #[test]
    fn the_preview_follows_a_click_zoom() {
        let shown = view((-0.5, 0.0), 2.0, 0.0, (320, 180));
        let mut clicked = shown.clone();
        clicked.zoom(80.0, 45.0, 0.25);
        let size = (640.0, 480.0);
        let map = preview(&Geometry::of(&shown), &Geometry::of(&clicked), size).unwrap();
        // The clicked pixel sits in the box at 2·(80, 45), below a 60 px band.
        let at = map.apply((160.0, 150.0));
        assert!(close(at, (320.0, 240.0), 1e-6), "{at:?}");
        assert!((map.scale() - 4.0).abs() < 1e-9);
    }

    /// Back at the default view from 1e-20, the old frame would be a speck
    /// somewhere off in the plane: there is nothing to show.
    #[test]
    fn a_frame_too_far_from_the_view_is_not_shown() {
        let mut deep = view((-0.75, 0.1), 1e-20, 0.0, (320, 180));
        deep.high_precision_position = Some(complex_from_f64(-0.75, 0.1, 200));
        let home = view((-0.5, 0.0), 2.0, 0.0, (320, 180));
        assert!(preview(&Geometry::of(&deep), &Geometry::of(&home), (640.0, 360.0)).is_none());
        let empty = Geometry::of(&view((0.0, 0.0), 2.0, 0.0, (0, 0)));
        assert!(preview(&empty, &Geometry::of(&home), (0.0, 0.0)).is_none());
    }

    #[test]
    fn the_canvas_is_styled_for_its_preview() {
        let shown = Geometry::of(&view((-0.5, 0.0), 2.0, 0.0, (320, 180)));
        let mut moved = view((-0.5, 0.0), 2.0, 0.0, (320, 180));
        moved.pan(10.0, 0.0);
        let size = (640.0, 360.0);
        let map = preview(&shown, &Geometry::of(&moved), size).unwrap();
        // Ten pixels across, of a frame drawn at twice its size.
        assert_eq!((map.a, map.d, map.e, map.f), (1.0, 1.0, 20.0, 0.0));
        assert_eq!(transform(Some(Some(map))), map.css());
        assert_eq!(visibility(Some(Some(map))), "visible");
        // The view's own frame, and no frame yet.
        let still = Some(preview(&shown, &shown, size));
        assert_eq!((transform(still), visibility(still)), ("none".to_string(), "visible"));
        assert_eq!((transform(None), visibility(None)), ("none".to_string(), "visible"));
        // A frame too far off to show.
        assert_eq!(
            (transform(Some(None)), visibility(Some(None))),
            ("none".to_string(), "hidden")
        );
    }

    #[test]
    fn a_shrunk_frame_is_smoothed_and_a_blown_up_one_shows_its_pixels() {
        assert_eq!(image_rendering(Some((3840, 2160)), (1920.0, 1080.0)), "auto");
        assert_eq!(image_rendering(Some((640, 360)), (1920.0, 1080.0)), "pixelated");
        assert_eq!(image_rendering(Some((1920, 1080)), (1920.0, 1080.0)), "pixelated");
        assert_eq!(image_rendering(None, (1920.0, 1080.0)), "pixelated");
    }

    #[test]
    fn css_lists_the_matrix_in_its_order() {
        let map = Affine {
            a: 1.0,
            b: 2.0,
            c: 3.0,
            d: 4.0,
            e: 5.5,
            f: -6.0,
        };
        assert_eq!(map.css(), "matrix(1, 2, 3, 4, 5.5, -6)");
        assert_eq!(map.apply((1.0, 1.0)), (9.5, 0.0));
    }
}
