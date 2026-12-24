//! Code shared by the tools in `src/bin`.
pub mod colour;
pub mod flight;
pub mod png;
pub mod rng;
pub mod state;
pub mod sweep;
pub mod timing;
pub mod truth;

use clap::builder::RangedU64ValueParser;

pub fn at_least_one() -> RangedU64ValueParser<usize> {
    RangedU64ValueParser::new().range(1..)
}
