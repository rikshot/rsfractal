//! The `--by-hand` mode, which times zooming and dragging.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use rsfractal_gpu::device::request_device;
use rsfractal_gpu::{read_back, wgpu};
use rsfractal_viewer::paint;

use crate::bench::{size, summary};
use crate::headless::{Offscreen, fits, load_dump, save_png};
use crate::shell::Shell;

/// Zooms and drags saved views as a user would, without a window, and times it.
///
/// Each view is zoomed in with the wheel, zoomed out again and dragged, 60 frames
/// each, and then held still. A window overlaps a frame's CPU and GPU time, so it is
/// late if either is over 16.7 ms.
#[derive(clap::Args)]
#[command(verbatim_doc_comment)]
pub(crate) struct ByHand {
    #[arg(long, value_name = "WxH", value_parser = size, default_value = "1280x720")]
    size: (usize, usize),
    /// Save the last frame of each movement in DIR, with the exact image beside it.
    #[arg(long, value_name = "DIR")]
    out: Option<PathBuf>,
    /// Saved views: a `state.json`, or a directory holding one.
    #[arg(required = true, value_name = "STATE")]
    states: Vec<String>,
}

const FRAMES: usize = 60;

/// Longer than the viewer waits before it draws the exact frame.
const STILL: Duration = Duration::from_millis(200);

impl ByHand {
    pub(crate) fn run(self) -> Result<()> {
        let (_, device, queue) = request_device(&wgpu::Instance::default(), None);
        fits(&device.limits(), self.size)?;
        for arg in &self.states {
            let (dir, mut view) = load_dump(arg)?;
            view.set_resolution(self.size.0, self.size.1);
            // The window would work it out in the background and draw nothing meanwhile.
            view.update_perturbation_state();
            let mut shell = Shell::default();
            shell.viewer.show(view);
            let size = (self.size.0 as u32, self.size.1 as u32);
            let mut window = Offscreen::new((device.clone(), queue.clone()), size);
            let centre = egui::pos2(size.0 as f32 / 2.0, size.1 as f32 / 2.0);
            window.events.push(egui::Event::PointerMoved(centre));
            for _ in 0..4 {
                frame(&mut window, &mut shell)?;
            }
            println!("{}:", dir.display());
            let button = |pressed, pos| egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: Default::default(),
            };
            for movement in ["in", "out", "drag"] {
                let mut times = Vec::new();
                let mut at = centre;
                if movement == "drag" {
                    window.events.push(button(true, at));
                }
                for _ in 0..FRAMES {
                    window.events.push(match movement {
                        "in" => wheel(10.0),
                        "out" => wheel(-10.0),
                        _ => {
                            at += egui::vec2(5.0, 3.0);
                            egui::Event::PointerMoved(at)
                        }
                    });
                    times.push(frame(&mut window, &mut shell)?);
                }
                let slower: Vec<Duration> = times.iter().map(|&(cpu, gpu)| cpu.max(gpu)).collect();
                let late = slower.iter().filter(|time| time.as_secs_f64() > 1.0 / 60.0).count();
                let worst = slower.iter().max().map_or(0.0, |time| time.as_secs_f64() * 1e3);
                let (cpu, gpu): (Vec<Duration>, Vec<Duration>) = times.into_iter().unzip();
                let ((cpu, _, cpu_p90), (gpu, _, gpu_p90)) = (summary(&cpu), summary(&gpu));
                let shown = self.out.as_ref().map(|_| shown(&mut window)).transpose()?;
                std::thread::sleep(STILL);
                let exact = frame(&mut window, &mut shell)?.1.as_secs_f64() * 1e3;
                println!(
                    "  {movement:4} cpu {cpu:5.1} ms (p90 {cpu_p90:5.1}), gpu {gpu:5.1} ms (p90 {gpu_p90:5.1}), worst {worst:6.1}, \
                     {late:2} of {FRAMES} late; then the exact frame {exact:6.1} ms"
                );
                if let (Some(out), Some(shown)) = (&self.out, shown) {
                    std::fs::create_dir_all(out).with_context(|| format!("creating {}", out.display()))?;
                    let name = dir.file_name().map_or("state".into(), |name| name.to_string_lossy());
                    let view = &shell.viewer.mandelbrot;
                    save_png(&out.join(format!("{name}_{movement}.png")), view, shown)?;
                    let exact = self::shown(&mut window)?;
                    save_png(&out.join(format!("{name}_{movement}_exact.png")), view, exact)?;
                }
                if movement == "drag" {
                    window.events.push(button(false, at));
                }
            }
        }
        Ok(())
    }
}

fn wheel(points: f32) -> egui::Event {
    egui::Event::MouseWheel {
        unit: egui::MouseWheelUnit::Point,
        delta: egui::vec2(0.0, points),
        phase: egui::TouchPhase::Move,
        source: egui::MouseWheelSource::Wheel,
        modifiers: Default::default(),
    }
}

/// The CPU time, and the wait for the GPU after it.
fn frame(window: &mut Offscreen, shell: &mut Shell) -> Result<(Duration, Duration)> {
    let begun = Instant::now();
    window.frame(shell);
    let submitted = Instant::now();
    window
        .device
        .poll(wgpu::PollType::wait_indefinitely())
        .context("waiting for the GPU")?;
    Ok((submitted - begun, submitted.elapsed()))
}

fn shown(window: &mut Offscreen) -> Result<Vec<u8>> {
    let resources = paint::resources(&mut window.renderer);
    let texture = resources.shown().context("no frame was drawn")?;
    Ok(read_back(&window.device, &window.queue, texture))
}

#[cfg(test)]
mod tests {
    use crate::headless::tests::scratch_dir;
    use crate::tests::run;

    #[test]
    fn views_are_moved_by_hand_and_saved() {
        let out = scratch_dir("by_hand");
        let dir = out.to_str().unwrap();
        run(&["--by-hand", "--size", "64x48", "--out", dir, "../tools/states/deep10"]).unwrap();
        for movement in ["in", "out", "drag"] {
            for name in [format!("deep10_{movement}.png"), format!("deep10_{movement}_exact.png")] {
                assert!(out.join(&name).exists(), "{name}");
            }
        }
        assert!(run(&["--by-hand", "--size", "0x48", "../tools/states/deep10"]).is_err());
    }
}
