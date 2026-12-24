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

    /// For the first of two passes timed together.
    pub(crate) fn begins(&self) -> wgpu::ComputePassTimestampWrites<'_> {
        let writes = self.writes();
        wgpu::ComputePassTimestampWrites {
            query_set: writes.query_set,
            beginning_of_pass_write_index: writes.beginning_of_pass_write_index,
            end_of_pass_write_index: None,
        }
    }

    /// For the second.
    pub(crate) fn ends(&self) -> wgpu::RenderPassTimestampWrites<'_> {
        wgpu::RenderPassTimestampWrites {
            beginning_of_pass_write_index: None,
            ..self.writes()
        }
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
        encoder.resolve_query_set(&self.queries, 0..2, &self.resolved, 0);
        encoder.copy_buffer_to_buffer(&self.resolved, 0, &self.readback, 0, self.resolved.size());
        queue.submit(std::iter::once(encoder.finish()));
        let ticks: [u64; 2] = read_buffer(device, &self.readback, bytemuck::pod_read_unaligned);
        Some(Duration::from_nanos(
            (ticks[1].saturating_sub(ticks[0]) as f64 * self.period) as u64,
        ))
    }
}

/// Times one compute pass per frame without waiting for the GPU. Results come a few frames late.
pub(crate) struct Pace {
    slots: [Slot; 4],
    period: f64,
    next: usize,
}

struct Slot {
    queries: wgpu::QuerySet,
    resolved: wgpu::Buffer,
    readback: wgpu::Buffer,
    stage: Stage,
    points: usize,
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
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }
        let slots = [(); 4].map(|()| {
            let GpuTimer {
                queries,
                resolved,
                readback,
                ..
            } = GpuTimer::new(device, queue).expect("the feature is there");
            Slot {
                queries,
                resolved,
                readback,
                stage: Stage::Idle,
                points: 0,
                mapped: Arc::default(),
            }
        });
        Some(Self {
            slots,
            period: queue.get_timestamp_period() as f64,
            next: 0,
        })
    }

    /// Call once per frame, before [`Self::times`]. Returns the latest result, in milliseconds, and
    /// the points it was for.
    pub(crate) fn advance(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Option<(f64, usize)> {
        let _ = device.poll(wgpu::PollType::Poll);
        let mut latest = None;
        for slot in &mut self.slots {
            slot.stage = match slot.stage {
                Stage::Idle => Stage::Idle,
                Stage::Timed => {
                    encoder.resolve_query_set(&slot.queries, 0..2, &slot.resolved, 0);
                    encoder.copy_buffer_to_buffer(&slot.resolved, 0, &slot.readback, 0, slot.resolved.size());
                    Stage::Resolved
                }
                Stage::Resolved => {
                    let mapped = Arc::clone(&slot.mapped);
                    slot.readback
                        .slice(..)
                        .map_async(wgpu::MapMode::Read, move |_| mapped.store(true, Ordering::Release));
                    Stage::Mapping
                }
                Stage::Mapping if slot.mapped.swap(false, Ordering::Acquire) => {
                    if let Ok(bytes) = slot.readback.slice(..).get_mapped_range() {
                        let [start, end]: [u64; 2] = bytemuck::pod_read_unaligned(&bytes);
                        let ms = end.saturating_sub(start) as f64 * self.period / 1e6;
                        latest = Some((ms, slot.points));
                    }
                    slot.readback.unmap();
                    Stage::Idle
                }
                Stage::Mapping => Stage::Mapping,
            };
        }
        latest
    }

    /// Times a pass that iterates `points`. `None` if the GPU is far behind.
    pub(crate) fn times(&mut self, points: usize) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        let slot = &mut self.slots[self.next];
        if slot.stage != Stage::Idle {
            return None;
        }
        self.next = (self.next + 1) % 4;
        (slot.stage, slot.points) = (Stage::Timed, points);
        Some(wgpu::ComputePassTimestampWrites {
            query_set: &slot.queries,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: Some(1),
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
