//! Histogram colouring: colours each escaped pixel by its rank among the frame's
//! smoothed escape counts `μ`, which spreads the palette evenly over the pixels.
//!
//! The CPU and the GPU (`histogram.wgsl`) both find the range of `μ` and count it
//! in bins spaced by `log2(μ - lo + 1)`. The table of ranks is always built from
//! those counts on the CPU, so both colour alike.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use strum::Display;

use crate::float;
use crate::mandelbrot::{EscapeFrame, Mandelbrot, NOT_ESCAPED};

pub const BINS: usize = 4096;

pub const QUANTILES: usize = 1024;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Display, Serialize, Deserialize)]
pub enum HistogramMode {
    #[default]
    Live,
    /// Blended into the last table, so that a zoom's colours don't flicker.
    Smoothed,
    /// The first table is kept.
    Frozen,
}

/// The weight of each new table: a half-life of eight frames.
const SMOOTHING: f64 = 0.083_010_906_028_522_5;

/// Maps -0 to +0, because the GPU's fast math can't tell them apart. Must match
/// `plane_bits` in `common.wgsl`.
pub(crate) fn plane_bits(v: f32) -> u32 {
    if v == 0.0 { 0 } else { v.to_bits() }
}

/// Zero for an empty range. Must match `histogram_scale` in `histogram.wgsl`.
fn bin_scale(lo: f32, hi: f32) -> f32 {
    let top = float::log2(f32::max(hi - lo, 0.0) + 1.0);
    if top > 0.0 {
        BINS as f32 * float::recip(top)
    } else {
        0.0
    }
}

/// Must match `histogram_bin` in `histogram.wgsl`.
fn bin(mu: f32, lo: f32, scale: f32) -> usize {
    let key = float::log2(f32::max(mu - lo, 0.0) + 1.0);
    ((key * scale) as usize).min(BINS - 1)
}

#[derive(Clone, Debug, PartialEq)]
pub struct Bins {
    pub lo: f32,
    pub hi: f32,
    pub counts: Vec<u32>,
}

impl Bins {
    /// Compares `μ` as bits, like the GPU's atomics; non-negative floats sort the same.
    pub fn of(frame: &EscapeFrame) -> Self {
        let mus = || {
            frame
                .escape
                .par_iter()
                .with_min_len(1 << 12)
                .filter(|[n, _]| *n != NOT_ESCAPED)
                .map(|&[n, norm_sq]| Mandelbrot::smoothed(f32::from_bits(norm_sq), n as usize))
        };
        let (lo, hi) = mus()
            .map(|mu| (plane_bits(mu), plane_bits(mu)))
            .reduce_with(|a, b| (a.0.min(b.0), a.1.max(b.1)))
            .map_or((0.0, 0.0), |(lo, hi)| (f32::from_bits(lo), f32::from_bits(hi)));
        let scale = bin_scale(lo, hi);
        let none = || vec![0u32; BINS];
        let counts = mus()
            .fold(none, |mut counts, mu| {
                counts[bin(mu, lo, scale)] += 1;
                counts
            })
            .reduce(none, |mut counts, other| {
                counts.iter_mut().zip(other).for_each(|(count, more)| *count += more);
                counts
            });
        Self { lo, hi, counts }
    }

    /// Reads the GPU's buffer: `!lo` and `hi` as bits (both maxima, so that they can
    /// start from zero), then the bins.
    pub fn from_words(words: &[u32]) -> Self {
        let counts = words[2..2 + BINS].to_vec();
        let any = counts.iter().any(|&c| c != 0);
        Self {
            lo: if any { f32::from_bits(!words[0]) } else { 0.0 },
            hi: if any { f32::from_bits(words[1]) } else { 0.0 },
            counts,
        }
    }
}

/// `μ` at each rank `j / QUANTILES`, and the reciprocal of each gap, or 0 for no gap.
#[derive(Clone, Debug, PartialEq)]
pub struct Quantiles {
    pub q: Vec<f32>,
    pub r: Vec<f32>,
}

impl Quantiles {
    /// `None` if nothing escaped.
    pub fn of(bins: &Bins) -> Option<Self> {
        let total: u64 = bins.counts.iter().map(|&c| c as u64).sum();
        if total == 0 {
            return None;
        }
        let (lo, hi) = (bins.lo as f64, bins.hi as f64);
        let key_per_bin = ((bins.hi - bins.lo).max(0.0) as f64 + 1.0).log2() / BINS as f64;
        let mut q = Vec::with_capacity(QUANTILES + 1);
        let (mut bin, mut below) = (0usize, 0u64);
        for j in 0..=QUANTILES {
            let target = total as f64 * j as f64 / QUANTILES as f64;
            // The first non-empty bin whose top reaches the target.
            while bin + 1 < BINS && (bins.counts[bin] == 0 || ((below + bins.counts[bin] as u64) as f64) < target) {
                below += bins.counts[bin] as u64;
                bin += 1;
            }
            let within = ((target - below as f64) / bins.counts[bin].max(1) as f64).clamp(0.0, 1.0);
            let key = (bin as f64 + within) * key_per_bin;
            q.push((lo + (key.exp2() - 1.0)).clamp(lo, hi) as f32);
        }
        // `rank` compares against the ends, so they must be exact.
        (q[0], q[QUANTILES]) = (bins.lo, bins.hi);
        Some(Self::from_values(q))
    }

    fn from_values(mut q: Vec<f32>) -> Self {
        for j in 1..q.len() {
            q[j] = q[j].max(q[j - 1]);
        }
        let r = q
            .windows(2)
            .map(|pair| {
                let gap = pair[1] - pair[0];
                if gap >= f32::MIN_POSITIVE {
                    (1.0 / gap as f64) as f32
                } else {
                    0.0
                }
            })
            .collect();
        Self { q, r }
    }

    pub fn blend(&self, new: &Self, alpha: f64) -> Self {
        let q = self
            .q
            .iter()
            .zip(&new.q)
            .map(|(&old, &new)| (old as f64 + alpha * (new as f64 - old as f64)) as f32)
            .collect();
        Self::from_values(q)
    }

    /// From 0 to 1. Must match `histogram_rank` in `colour.wgsl`.
    pub fn rank(&self, mu: f32) -> f32 {
        if mu <= self.q[0] {
            return 0.0;
        }
        if mu >= self.q[QUANTILES] {
            return 1.0;
        }
        let mut j = 0;
        let mut step = QUANTILES / 2;
        while step > 0 {
            if self.q[j + step] <= mu {
                j += step;
            }
            step /= 2;
        }
        let along = f32::min((mu - self.q[j]) * self.r[j], 1.0);
        const STEP: f32 = 1.0 / QUANTILES as f32;
        float::fma(along, STEP, j as f32 * STEP)
    }

    /// The layout the colour pass reads.
    pub fn words(&self) -> Vec<f32> {
        self.q.iter().chain(&self.r).copied().collect()
    }
}

#[derive(Clone, Debug, Default)]
pub struct HistogramState {
    table: Option<Quantiles>,
}

impl HistogramState {
    /// Takes a new frame's table and returns the one to colour it with.
    pub fn update(&mut self, new: Option<Quantiles>, mode: HistogramMode) -> Option<&Quantiles> {
        self.table = match (mode, self.table.take(), new) {
            (HistogramMode::Live, _, new) => new,
            (HistogramMode::Smoothed, Some(old), Some(new)) => Some(old.blend(&new, SMOOTHING)),
            (HistogramMode::Frozen, Some(old), _) => Some(old),
            (_, old, new) => new.or(old),
        };
        self.table.as_ref()
    }

    pub fn table(&self) -> Option<&Quantiles> {
        self.table.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(escape: Vec<[u32; 2]>) -> EscapeFrame {
        EscapeFrame {
            width: escape.len(),
            height: 1,
            escape,
            extra: None,
        }
    }

    /// Escapes at `|z|² = 16`, where `log2(log2 |z|)` is 1, so `μ` is the count itself.
    fn frame(counts: &[u32]) -> EscapeFrame {
        row(counts.iter().map(|&n| [n, 16f32.to_bits()]).collect())
    }

    #[test]
    fn a_frames_own_escapes_rank_evenly() {
        // A long tail of deep pixels.
        let escape = (0..20_000u32)
            .map(|i| {
                let v = 10.0 / (1.0 - (i as f64 + 0.5) / 20_000.0).powf(0.7);
                [v as u32, (16f64.powf(1.0 + v.fract()) as f32).to_bits()]
            })
            .collect();
        let frame = row(escape);
        let bins = Bins::of(&frame);
        assert_eq!(bins.counts.iter().sum::<u32>(), 20_000);
        assert!(bins.hi > 100.0 * bins.lo);
        let table = Quantiles::of(&bins).unwrap();
        assert_eq!((table.q[0], table.q[QUANTILES]), (bins.lo, bins.hi));
        assert!(table.q.windows(2).all(|pair| pair[0] <= pair[1]));
        let mut ranks: Vec<f32> = frame
            .escape
            .iter()
            .map(|&[n, norm_sq]| table.rank(Mandelbrot::smoothed(f32::from_bits(norm_sq), n as usize)))
            .collect();
        ranks.sort_by(f32::total_cmp);
        for decile in 1..10 {
            let rank = ranks[decile * 2000] as f64;
            assert!((rank - decile as f64 / 10.0).abs() < 0.03, "decile {decile}: {rank}");
        }
        assert_eq!(table.rank(bins.lo - 1.0), 0.0);
        assert_eq!(table.rank(bins.hi), 1.0);
        assert_eq!(table.rank(bins.hi * 2.0), 1.0);
    }

    #[test]
    fn frames_of_nothing_and_of_one_count_rank_without_dividing() {
        let bins = Bins::of(&row(vec![[NOT_ESCAPED, 0]; 2]));
        assert_eq!((bins.lo, bins.hi), (0.0, 0.0));
        assert!(Quantiles::of(&bins).is_none());
        assert_eq!(bin_scale(5.0, 5.0), 0.0);
        let one = Bins::of(&frame(&[7; 9]));
        assert_eq!((one.lo, one.hi, one.counts[0]), (7.0, 7.0, 9));
        let table = Quantiles::of(&one).unwrap();
        assert!(table.q.iter().all(|&q| q == 7.0) && table.r.iter().all(|&r| r == 0.0));
        assert_eq!(table.rank(7.0), 0.0);
        let mut words = vec![!7f32.to_bits(), 9f32.to_bits()];
        words.extend((0..BINS).map(|i| (i == 3) as u32));
        let read = Bins::from_words(&words);
        assert_eq!((read.lo, read.hi, read.counts[3]), (7.0, 9.0, 1));
        let empty = Bins::from_words(&vec![0; 2 + BINS]);
        assert_eq!((empty.lo, empty.hi), (0.0, 0.0));
        assert_eq!(plane_bits(-0.0), 0);
        assert_eq!(bin(1e9, 0.0, bin_scale(0.0, 10.0)), BINS - 1);
    }

    #[test]
    fn the_modes_keep_the_table_as_they_say() {
        let a = Quantiles::of(&Bins::of(&frame(&[1, 2, 3, 4, 100]))).unwrap();
        let b = Quantiles::of(&Bins::of(&frame(&[50, 60, 70, 80, 90]))).unwrap();
        for mode in [HistogramMode::Live, HistogramMode::Smoothed, HistogramMode::Frozen] {
            let mut state = HistogramState::default();
            assert_eq!(state.update(Some(a.clone()), mode), Some(&a), "{mode}");
            let kept = state.update(Some(b.clone()), mode).cloned().unwrap();
            match mode {
                HistogramMode::Live => assert_eq!(kept, b),
                HistogramMode::Frozen => assert_eq!(kept, a),
                HistogramMode::Smoothed => {
                    assert!(kept.q.windows(2).all(|pair| pair[0] <= pair[1]));
                    for ((&k, &a), &b) in kept.q.iter().zip(&a.q).zip(&b.q) {
                        assert!(a.min(b) <= k && k <= a.max(b));
                    }
                    assert!(kept != a && kept != b);
                }
            }
            let after = state.update(None, mode).cloned();
            assert_eq!(after.is_none(), mode == HistogramMode::Live, "{mode}");
            assert_eq!(state.table(), after.as_ref());
        }
    }
}
