//! Timing the GPU: a timer for one render pass, or two.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use crate::renderer::buffer;

/// Brackets one render pass with a pair of GPU timestamps and reads the time
/// between them once the pass has run.
pub struct GpuTimer {
    queries: wgpu::QuerySet,
    resolved: wgpu::Buffer,
    readback: wgpu::Buffer,
    /// Nanoseconds per timestamp tick.
    period: f64,
    /// A pass was given the writes since the last [`Self::read`].
    pending: AtomicBool,
}

impl GpuTimer {
    /// `None` when the device was not given timestamp queries.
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

    /// How a mode with this timer, or without one, says it times the GPU.
    pub fn describe(timer: Option<&Self>) -> &'static str {
        match timer {
            Some(_) => "timestamp queries",
            None => "waiting for the queue",
        }
    }

    /// The writes that bracket the pass being timed.
    pub fn writes(&self) -> wgpu::RenderPassTimestampWrites<'_> {
        self.pending.store(true, Ordering::Relaxed);
        wgpu::RenderPassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: Some(1),
        }
    }

    /// The first of two passes timed together: the writes that open it.
    pub fn begins(&self) -> wgpu::RenderPassTimestampWrites<'_> {
        wgpu::RenderPassTimestampWrites {
            end_of_pass_write_index: None,
            ..self.writes()
        }
    }

    /// The second: the writes that close it.
    pub fn ends(&self) -> wgpu::RenderPassTimestampWrites<'_> {
        wgpu::RenderPassTimestampWrites {
            beginning_of_pass_write_index: None,
            ..self.writes()
        }
    }

    /// The timed pass's duration, once the GPU has finished it; `None` when no
    /// pass was timed since the last read.
    ///
    /// Resolved in a submission of its own, after the pass's has completed:
    /// Metal writes a render pass's closing timestamp late, and a resolve
    /// recorded behind the pass in the same command buffer reads the previous
    /// frame's.
    pub fn read(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Duration> {
        if !self.pending.swap(false, Ordering::Relaxed) {
            return None;
        }
        let wait = || {
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("the GPU finishes its work")
        };
        wait();
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.resolve_query_set(&self.queries, 0..2, &self.resolved, 0);
        encoder.copy_buffer_to_buffer(&self.resolved, 0, &self.readback, 0, self.resolved.size());
        queue.submit(std::iter::once(encoder.finish()));
        let slice = self.readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| ());
        wait();
        let ticks: [u64; 2] = bytemuck::pod_read_unaligned(&slice.get_mapped_range().unwrap());
        self.readback.unmap();
        Some(Duration::from_nanos(
            (ticks[1].saturating_sub(ticks[0]) as f64 * self.period) as u64,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::gpu;
    use crate::{FRACTAL_FORMAT, texture};

    /// A timed pass reads back a duration once, and a timer with nothing
    /// timed reads nothing.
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
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            timestamp_writes: Some(timer.writes()),
            ..Default::default()
        }));
        queue.submit(std::iter::once(encoder.finish()));
        assert!(timer.read(&device, &queue).is_some());
        assert_eq!(timer.read(&device, &queue), None);
    }
}
