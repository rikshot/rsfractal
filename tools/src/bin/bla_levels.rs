//! `bla_levels <state>...`: prints how many BLA levels each saved state's reference table has.
use rsfractal_tools::state;

fn main() {
    for state in std::env::args().skip(1) {
        let m = state::ready(&state, None);
        let levels = m
            .active_orbit()
            .map(|o| (o.bla.levels(), o.bla.level0(), o.values.len()));
        println!("{state}: (levels, runs of two, orbit length) = {levels:?}");
    }
}
