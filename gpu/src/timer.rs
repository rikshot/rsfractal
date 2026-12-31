//! Times GPU passes with timestamp queries.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use crate::renderer::{buffer, read_buffer};

pub struct GpuTimer {
    queries: wgpu::QuerySet,
    resolved: wgpu::Buffer,
    readback: wgpu::Buffer,
    /// Nanoseconds per timestamp tick.
    period: f64,
    /// Set when a pass has been timed since the last [`Self::read`].
    pending: AtomicBool,
}

impl GpuTimer {
    /// `None` if the device has no timestamp queries.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Self> {
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }
        let buffer = |usage| buffer(device, "timestamps", 2 * wgpu::QUERY_SIZE as u64, usage);
        Some(Self {
            queries: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("timestamps"),
                ty: wgpu::QueryType::Timestamp,
                count: 2,
            }),
            resolved: buffer(wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC),
            readback: buffer(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ),
            period: queue.get_timestamp_period() as f64,
            pending: AtomicBool::new(false),
        })
    }

    pub fn describe(timer: Option<&Self>) -> &'static str {
        match timer {
            Some(_) => "timestamp queries",
            None => "waiting for the queue",
        }
    }

    pub fn writes(&self) -> wgpu::RenderPassTimestampWrites<'_> {
        self.pending.store(true, Ordering::Relaxed);
        wgpu::RenderPassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: Some(1),
        }
    }

    /// For the first of the passes timed together.
    pub(crate) fn begins(&self) -> wgpu::ComputePassTimestampWrites<'_> {
        let writes = self.writes();
        wgpu::ComputePassTimestampWrites {
            query_set: writes.query_set,
            beginning_of_pass_write_index: writes.beginning_of_pass_write_index,
            end_of_pass_write_index: None,
        }
    }

    /// For the last.
    pub(crate) fn ends(&self) -> wgpu::RenderPassTimestampWrites<'_> {
        wgpu::RenderPassTimestampWrites {
            beginning_of_pass_write_index: None,
            ..self.writes()
        }
    }

    fn resolve(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.resolve_query_set(&self.queries, 0..2, &self.resolved, 0);
        encoder.copy_buffer_to_buffer(&self.resolved, 0, &self.readback, 0, self.resolved.size());
    }

    /// From the bytes of `readback`.
    fn elapsed(&self, ticks: &[u8]) -> Duration {
        let [start, end]: [u64; 2] = bytemuck::pod_read_unaligned(ticks);
        Duration::from_nanos((end.saturating_sub(start) as f64 * self.period) as u64)
    }

    /// Waits for the GPU. `None` if nothing was timed since the last read.
    ///
    /// Metal writes a render pass's end timestamp late, so resolving it in the
    /// same command buffer would read the previous frame's.
    pub fn read(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Duration> {
        if !self.pending.swap(false, Ordering::Relaxed) {
            return None;
        }
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("the GPU finishes its work");
        let mut encoder = device.create_command_encoder(&Default::default());
        self.resolve(&mut encoder);
        queue.submit(std::iter::once(encoder.finish()));
        Some(read_buffer(device, &self.readback, |ticks| self.elapsed(ticks)))
    }
}

/// Times the iteration of each frame without waiting for the GPU. Results come a few frames late.
pub(crate) struct Pace {
    slots: Vec<Slot>,
    next: usize,
}

/// What is timed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Timed {
    /// All of a frame of this size.
    Frame((u32, u32)),
    /// So many points of one that reuses the rest.
    Points(usize),
}

struct Slot {
    timer: GpuTimer,
    stage: Stage,
    what: Timed,
    mapped: Arc<AtomicBool>,
}

/// Each step but the last needs the one before to have been submitted.
#[derive(Clone, Copy, PartialEq)]
enum Stage {
    Idle,
    Timed,
    Resolved,
    Mapping,
}

impl Pace {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Self> {
        let slot = |_| {
            Some(Slot {
                timer: GpuTimer::new(device, queue)?,
                stage: Stage::Idle,
                what: Timed::Points(0),
                mapped: Arc::default(),
            })
        };
        Some(Self {
            slots: (0..4).map(slot).collect::<Option<_>>()?,
            next: 0,
        })
    }

    /// Call once per frame, before [`Self::times`]. Returns new results in milliseconds.
    pub(crate) fn advance(&mut self, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder) -> Vec<(f64, Timed)> {
        let _ = device.poll(wgpu::PollType::Poll);
        let mut results = Vec::new();
        for slot in &mut self.slots {
            slot.stage = match slot.stage {
                Stage::Idle => Stage::Idle,
                Stage::Timed => {
                    slot.timer.resolve(encoder);
                    Stage::Resolved
                }
                Stage::Resolved => {
                    let mapped = Arc::clone(&slot.mapped);
                    slot.timer
                        .readback
                        .slice(..)
                        .map_async(wgpu::MapMode::Read, move |_| mapped.store(true, Ordering::Release));
                    Stage::Mapping
                }
                Stage::Mapping if slot.mapped.swap(false, Ordering::Acquire) => {
                    if let Ok(ticks) = slot.timer.readback.slice(..).get_mapped_range() {
                        results.push((slot.timer.elapsed(&ticks).as_secs_f64() * 1e3, slot.what));
                    }
                    slot.timer.readback.unmap();
                    Stage::Idle
                }
                Stage::Mapping => Stage::Mapping,
            };
        }
        results
    }

    /// Times a frame's iteration. `None` if the GPU is far behind.
    pub(crate) fn times(&mut self, what: Timed) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        let next = (self.next + 1) % self.slots.len();
        let slot = &mut self.slots[self.next];
        if slot.stage != Stage::Idle {
            return None;
        }
        self.next = next;
        (slot.stage, slot.what) = (Stage::Timed, what);
        Some(wgpu::ComputePassTimestampWrites {
            end_of_pass_write_index: Some(1),
            ..slot.timer.begins()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::gpu;
    use crate::{FRACTAL_FORMAT, cleared, texture};

    #[test]
    fn the_timer_reads_each_timed_pass_once() {
        let (device, queue) = gpu();
        let Some(timer) = GpuTimer::new(&device, &queue) else {
            return;
        };
        assert_eq!(timer.read(&device, &queue), None);
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT;
        let target = texture(&device, "target", (8, 8), FRACTAL_FORMAT, usage);
        let view = target.create_view(&Default::default());
        let mut encoder = device.create_command_encoder(&Default::default());
        drop(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[cleared(&view, wgpu::Color::BLACK)],
            timestamp_writes: Some(timer.writes()),
            ..Default::default()
        }));
        queue.submit(std::iter::once(encoder.finish()));
        assert!(timer.read(&device, &queue).is_some());
        assert_eq!(timer.read(&device, &queue), None);
    }
}
