//! Histogram colouring: each escaped pixel coloured by its rank among the
//! frame's escapes, so that the palette is spread evenly over the pixels
//! whatever the spread of their counts — the classic equalisation, over the
//! smoothed count `μ` rather than the whole one, so that it has no steps.
//!
//! It takes the frame in three passes, which both renderers run alike:
//!
//! 1. The range of `μ` over the escaped pixels: as bits, which for a
//!    non-negative f32 order as the values do, so the GPU's atomics find the
//!    same two the CPU does in any order.
//! 2. Integer counts in [`BINS`] bins, spaced by `log2(μ - lo + 1)`, which
//!    spreads a frame's bulk over most of them even where a few deep pixels
//!    stretch the range a hundredfold, and at depth, where `μ` is in the
//!    millions and spans a few hundred, keeps the bins that narrow. Counted
//!    by atomics on the GPU, exact in any order; the key is the same fma-free
//!    arithmetic on both sides (`histogram.wgsl`).
//! 3. A table of [`QUANTILES`] + 1 values of `μ`, at ranks `j / QUANTILES`,
//!    worked out here, on the CPU, from the counts, in f64 — the GPU's are
//!    read back — and handed to both colourings as f32, so they agree to the
//!    bit. A pixel's rank is where its `μ` falls in the table, interpolated:
//!    [`Quantiles::rank`], `histogram_rank` in `colour.wgsl`.
//!
//! Because the table is in units of `μ`, it means the same in every frame:
//! the GUI can blend it from frame to frame ([`HistogramMode::Smoothed`]) or
//! keep one ([`HistogramMode::Frozen`]), as the benchmark flight does, where
//! a live one would recolour the whole frame as each zoom moves the ranks.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use strum::{Display, EnumIter, EnumString};

use crate::float;
use crate::mandelbrot::{EscapeFrame, Mandelbrot, NOT_ESCAPED};

/// The counts' resolution.
pub const BINS: usize = 4096;

/// The table's: ranks a 1024th apart.
pub const QUANTILES: usize = 1024;

/// How the table follows the frames, in the GUI. A still image, and every
/// image the CPU draws on its own, is its own table: Live.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Display, EnumString, EnumIter, Serialize, Deserialize)]
pub enum HistogramMode {
    /// Each frame its own table.
    #[default]
    Live,
    /// Each frame's table blended into the last, [`SMOOTHING`] of the way: a
    /// zoom's colours drift rather than flicker.
    Smoothed,
    /// The table kept as it was, so colour follows `μ` alone: as stable as a
    /// cyclic mapping.
    Frozen,
}

/// How far a smoothed table moves toward each new frame's: a half-life of
/// eight frames.
const SMOOTHING: f64 = 0.083_010_906_028_522_5;

/// `v` as the bits a frame's planes hold, and the range of `μ` is taken over:
/// a zero of either sign as +0, which the GPU's fast math does not tell apart,
/// nor does any colour. `plane_bits` in `common.wgsl`.
pub(crate) fn plane_bits(v: f32) -> u32 {
    if v == 0.0 { 0 } else { v.to_bits() }
}

/// The bins' scale for a range `lo..=hi` of `μ`: bins a key apart, for a key
/// of `log2(max(μ - lo, 0) + 1)`. Zero where the range is empty, so that
/// every pixel lands in the first bin. `histogram_scale` in `histogram.wgsl`.
fn bin_scale(lo: f32, hi: f32) -> f32 {
    let top = float::log2(f32::max(hi - lo, 0.0) + 1.0);
    if top > 0.0 {
        BINS as f32 * crate::stripes::recip(top)
    } else {
        0.0
    }
}

/// The bin `μ` counts in, for a range from `lo` at `scale`: `histogram_bin`
/// in `histogram.wgsl`.
fn bin(mu: f32, lo: f32, scale: f32) -> usize {
    let key = float::log2(f32::max(mu - lo, 0.0) + 1.0);
    ((key * scale) as usize).min(BINS - 1)
}

/// A frame's counts: its range of `μ` and how many escaped pixels fall in
/// each bin over it.
#[derive(Clone, Debug, PartialEq)]
pub struct Bins {
    pub lo: f32,
    pub hi: f32,
    pub counts: Vec<u32>,
}

impl Bins {
    /// The counts of a frame's escapes. Taken in two parallel passes over it,
    /// as the GPU takes them: the range and the counts are exact in any order.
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

    /// The counts as the GPU reads them back: `!lo` and `hi` as bits, which
    /// its atomics find as maxima from a zeroed buffer, then the bins.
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

/// The table a frame's ranks are read from: `μ` at each rank `j /
/// QUANTILES`, and the reciprocal of each gap, zero where there is none.
#[derive(Clone, Debug, PartialEq)]
pub struct Quantiles {
    pub q: Vec<f32>,
    pub r: Vec<f32>,
}

impl Quantiles {
    /// The table of `bins`, or `None` where nothing escaped. The rank `j /
    /// QUANTILES` falls in the bin where the running count passes it, and
    /// within the bin linearly; its key turned back into `μ`.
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
            // The bin the target falls in: the first one counting anything
            // whose top reaches it.
            while bin + 1 < BINS && (bins.counts[bin] == 0 || ((below + bins.counts[bin] as u64) as f64) < target) {
                below += bins.counts[bin] as u64;
                bin += 1;
            }
            let within = ((target - below as f64) / bins.counts[bin].max(1) as f64).clamp(0.0, 1.0);
            let key = (bin as f64 + within) * key_per_bin;
            q.push((lo + (key.exp2() - 1.0)).clamp(lo, hi) as f32);
        }
        // The ends exactly the range, which the rank's tests are against.
        (q[0], q[QUANTILES]) = (bins.lo, bins.hi);
        Some(Self::from_values(q))
    }

    /// A table of these values, put in order, with their gaps' reciprocals.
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

    /// This table moved `alpha` of the way to `new`'s, in `μ`.
    pub fn blend(&self, new: &Self, alpha: f64) -> Self {
        let q = self
            .q
            .iter()
            .zip(&new.q)
            .map(|(&old, &new)| (old as f64 + alpha * (new as f64 - old as f64)) as f32)
            .collect();
        Self::from_values(q)
    }

    /// The rank of `μ`, from 0 to 1: the table searched for the last value
    /// not above it, and the gap to the next interpolated. Below the first
    /// value 0, past the last 1. `histogram_rank` in `colour.wgsl`.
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

    /// The table as the colour pass reads it: the values, then the gaps.
    pub fn words(&self) -> Vec<f32> {
        self.q.iter().chain(&self.r).copied().collect()
    }
}

/// The table a run of frames is coloured with, as [`HistogramMode`] keeps it.
#[derive(Clone, Debug, Default)]
pub struct HistogramState {
    table: Option<Quantiles>,
}

impl HistogramState {
    /// Takes a new frame's table, as `mode` says, and the table to colour it
    /// with: the frame's own, Live; blended into the last, Smoothed; the
    /// last, Frozen, or the frame's own where there is none yet.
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

    /// A frame of these smoothed counts, escaping at `|z|² = 16`, where the
    /// fraction `log2(log2 |z|)` is exactly one, so `μ` is the count itself.
    fn frame(counts: &[u32]) -> EscapeFrame {
        EscapeFrame {
            width: counts.len(),
            height: 1,
            escape: counts.iter().map(|&n| [n, 16f32.to_bits()]).collect(),
            extra: None,
        }
    }

    /// The ranks of a frame's own escapes are spread evenly from 0 to 1,
    /// however unevenly their counts are: a heavy tail of a few deep pixels
    /// stretches the range a thousandfold, and the bulk still fills it.
    #[test]
    fn a_frames_own_escapes_rank_evenly() {
        // Counts and fractions both spread, as a frame's are.
        let escape = (0..20_000u32)
            .map(|i| {
                let v = 10.0 / (1.0 - (i as f64 + 0.5) / 20_000.0).powf(0.7);
                [v as u32, (16f64.powf(1.0 + v.fract()) as f32).to_bits()]
            })
            .collect::<Vec<_>>();
        let frame = EscapeFrame {
            width: escape.len(),
            height: 1,
            escape,
            extra: None,
        };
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

    /// A frame with nothing escaped has no table; one escaping at a single
    /// count has a range of nothing, every pixel in the first bin and a
    /// table with no gap to interpolate across.
    #[test]
    fn frames_of_nothing_and_of_one_count_rank_without_dividing() {
        let none = EscapeFrame {
            width: 2,
            height: 1,
            escape: vec![[NOT_ESCAPED, 0]; 2],
            extra: None,
        };
        let bins = Bins::of(&none);
        assert_eq!((bins.lo, bins.hi), (0.0, 0.0));
        assert!(Quantiles::of(&bins).is_none());
        assert_eq!(bin_scale(5.0, 5.0), 0.0);
        let one = Bins::of(&frame(&[7; 9]));
        assert_eq!((one.lo, one.hi, one.counts[0]), (7.0, 7.0, 9));
        let table = Quantiles::of(&one).unwrap();
        assert!(table.q.iter().all(|&q| q == 7.0) && table.r.iter().all(|&r| r == 0.0));
        assert_eq!(table.rank(7.0), 0.0);
        // As the GPU leaves them: !lo, hi, the bins; and none counted.
        let mut words = vec![!7f32.to_bits(), 9f32.to_bits()];
        words.extend((0..BINS).map(|i| (i == 3) as u32));
        let read = Bins::from_words(&words);
        assert_eq!((read.lo, read.hi, read.counts[3]), (7.0, 9.0, 1));
        let empty = Bins::from_words(&vec![0; 2 + BINS]);
        assert_eq!((empty.lo, empty.hi), (0.0, 0.0));
        assert_eq!(plane_bits(-0.0), 0);
        assert_eq!(bin(1e9, 0.0, bin_scale(0.0, 10.0)), BINS - 1);
    }

    /// Live takes each frame's table; Smoothed moves part of the way to it,
    /// in order still; Frozen keeps the first it was given. Each takes the
    /// first table there is, and a frame with none leaves Live with none.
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
