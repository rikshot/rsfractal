use clap::Parser;
use rsfractal_tools::state;
use rsfractal_tools::timing::{median_of, time};

/// The median CPU render time of each state, over 21 renders.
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
        let mut pixels = vec![0u8; m.width * m.height * 4];
        let median = median_of(21, || time(|| m.render(&mut pixels)).0);
        print!("{}={median:.1}ms  ", state::name(&state));
    }
    println!();
}
