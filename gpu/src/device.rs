//! A device to render on.

/// Polls a future to completion on this thread. wgpu's native backends resolve
/// their futures without an executor, so spinning is all this needs. A browser's
/// resolve only once its thread is let go, so there this would never return.
#[cfg(not(target_arch = "wasm32"))]
fn block_on<F: std::future::Future>(f: F) -> F::Output {
    let mut f = std::pin::pin!(f);
    let waker = std::task::Waker::noop();
    let mut cx = std::task::Context::from_waker(waker);
    loop {
        if let std::task::Poll::Ready(v) = f.as_mut().poll(&mut cx) {
            return v;
        }
        std::thread::yield_now();
    }
}

/// The adapter to render with, and a device on it. `surface`, when there is a
/// window, is one the adapter has to be able to present to. An error says what
/// there was none of.
pub async fn request(
    instance: &wgpu::Instance,
    surface: Option<&wgpu::Surface<'_>>,
) -> Result<(wgpu::Adapter, wgpu::Device, wgpu::Queue), String> {
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            compatible_surface: surface,
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        })
        .await
        .map_err(|e| format!("No GPU adapter found: {e}"))?;
    let (device, queue) = with_limits(&adapter, device_limits(&adapter.limits())).await?;
    Ok((adapter, device, queue))
}

/// [`request`], for what cannot go on without.
#[cfg(not(target_arch = "wasm32"))]
pub fn request_device(
    instance: &wgpu::Instance,
    surface: Option<&wgpu::Surface>,
) -> (wgpu::Adapter, wgpu::Device, wgpu::Queue) {
    block_on(request(instance, surface)).unwrap_or_else(|e| panic!("{e}"))
}

/// The defaults, but for texture and buffer sizes, which are the adapter's
/// own: a window or a dump can be larger than the defaults' textures, and a
/// reference orbit and its table are storage buffers as long as the iteration
/// budget — the defaults' 128 MiB binding holds an orbit of only 8 million
/// iterations, where an Apple GPU binds gigabytes. What does not fit even so
/// is drawn on the CPU: see [`crate::MandelbrotRenderer::sync`].
fn device_limits(adapter: &wgpu::Limits) -> wgpu::Limits {
    wgpu::Limits {
        max_buffer_size: adapter.max_buffer_size,
        max_storage_buffer_binding_size: adapter.max_storage_buffer_binding_size,
        ..wgpu::Limits::default().using_resolution(adapter.clone())
    }
}

/// A device on `adapter` with exactly `limits`, and timestamp queries where
/// the adapter has them, for the headless modes to time the GPU with.
async fn with_limits(adapter: &wgpu::Adapter, limits: wgpu::Limits) -> Result<(wgpu::Device, wgpu::Queue), String> {
    adapter
        .request_device(&wgpu::DeviceDescriptor {
            required_limits: limits,
            required_features: adapter.features() & wgpu::Features::TIMESTAMP_QUERY,
            ..Default::default()
        })
        .await
        .map_err(|e| format!("Failed to create device: {e}"))
}

/// [`with_limits`], for tests of what does not fit.
#[cfg(all(any(test, feature = "testing"), not(target_arch = "wasm32")))]
pub(crate) fn device_with_limits(adapter: &wgpu::Adapter, limits: wgpu::Limits) -> (wgpu::Device, wgpu::Queue) {
    block_on(with_limits(adapter, limits)).unwrap_or_else(|e| panic!("{e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The device asks for the adapter's texture and buffer sizes, which are
    /// no smaller than the defaults it asks for otherwise.
    #[test]
    fn the_device_binds_what_the_adapter_can() {
        let (adapter, device, _) = request_device(&wgpu::Instance::default(), None);
        let (limits, defaults) = (device.limits(), wgpu::Limits::default());
        assert_eq!(limits.max_buffer_size, adapter.limits().max_buffer_size);
        assert_eq!(
            limits.max_storage_buffer_binding_size,
            adapter.limits().max_storage_buffer_binding_size
        );
        assert!(limits.max_storage_buffer_binding_size >= defaults.max_storage_buffer_binding_size);
        assert_eq!(
            limits.max_texture_dimension_2d,
            adapter.limits().max_texture_dimension_2d
        );
        assert_eq!(limits.max_bind_groups, defaults.max_bind_groups);
    }
}
