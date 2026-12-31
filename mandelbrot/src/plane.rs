//! Points of the plane in f64, as pairs.

#[inline(always)]
pub(crate) fn add(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] + b[0], a[1] + b[1]]
}

#[inline(always)]
pub(crate) fn sub(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

#[inline(always)]
pub(crate) fn times(a: [f64; 2], by: f64) -> [f64; 2] {
    a.map(|part| part * by)
}

#[inline(always)]
pub(crate) fn cmul(p: [f64; 2], q: [f64; 2]) -> [f64; 2] {
    [p[0] * q[0] - p[1] * q[1], p[0] * q[1] + p[1] * q[0]]
}

/// `z² + c`
#[inline(always)]
pub(crate) fn squared_plus(z: [f64; 2], c: [f64; 2]) -> [f64; 2] {
    [(z[0] - z[1]) * (z[0] + z[1]) + c[0], 2.0 * z[0] * z[1] + c[1]]
}

/// `1/v`
#[inline(always)]
pub(crate) fn over(v: [f64; 2]) -> [f64; 2] {
    let norm = norm_sqr_f64(v);
    [v[0] / norm, -v[1] / norm]
}

#[inline(always)]
pub fn norm_sqr_f64([re, im]: [f64; 2]) -> f64 {
    re * re + im * im
}

/// `|v|`, or zero if its square underflows.
#[inline(always)]
pub(crate) fn size(v: [f64; 2]) -> f64 {
    norm_sqr_f64(v).sqrt()
}

/// The size of the larger part.
#[inline(always)]
pub(crate) fn largest([re, im]: [f64; 2]) -> f64 {
    re.abs().max(im.abs())
}
