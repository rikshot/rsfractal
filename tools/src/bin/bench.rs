//! `bench <state>...`: the median CPU render time of each state, over 21 renders.
use rsfractal_tools::state;
use rsfractal_tools::timing::{median_of, time};

fn main() {
    for state in std::env::args().skip(1) {
        let m = state::ready(&state, None);
        let mut pixels = vec![0u8; m.width * m.height * 4];
        let median = median_of(21, || time(|| m.render(&mut pixels)).0);
        print!("{}={median:.1}ms  ", state::name(&state));
    }
    println!();
}
