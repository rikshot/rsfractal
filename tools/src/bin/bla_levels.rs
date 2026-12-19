use clap::Parser;
use rsfractal_tools::state;

/// Prints how many BLA levels each saved state's reference table has.
#[derive(Parser)]
#[command(verbatim_doc_comment)]
struct Args {
    /// Saved views: a `state.json`, or the directory holding one.
    #[arg(required = true, value_name = "STATE")]
    states: Vec<String>,
}

fn main() {
    for state in Args::parse().states {
        let m = state::ready(&state, None);
        let levels = m
            .active_orbit()
            .map(|o| (o.bla.levels(), o.bla.level0(), o.values.len()));
        println!("{state}: (levels, runs of two, orbit length) = {levels:?}");
    }
}
