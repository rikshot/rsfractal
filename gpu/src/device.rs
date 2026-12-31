//! Picks a GPU adapter and creates a device on it.

/// Spinning is enough for wgpu's native backends, which need no executor. In a
/// browser this would never return.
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

/// `surface` is one that the adapter must be able to present to.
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

/// [`request`], but blocks, and panics on failure.
#[cfg(not(target_arch = "wasm32"))]
pub fn request_device(
    instance: &wgpu::Instance,
    surface: Option<&wgpu::Surface>,
) -> (wgpu::Adapter, wgpu::Device, wgpu::Queue) {
    block_on(request(instance, surface)).unwrap_or_else(|e| panic!("{e}"))
}

/// The defaults, except that textures and buffers can be as large as the
/// adapter allows: a long reference orbit doesn't fit in the default 128 MiB
/// binding.
fn device_limits(adapter: &wgpu::Limits) -> wgpu::Limits {
    wgpu::Limits {
        max_buffer_size: adapter.max_buffer_size,
        max_storage_buffer_binding_size: adapter.max_storage_buffer_binding_size,
        ..wgpu::Limits::default().using_resolution(adapter.clone())
    }
}

async fn with_limits(adapter: &wgpu::Adapter, limits: wgpu::Limits) -> Result<(wgpu::Device, wgpu::Queue), String> {
    adapter
        .request_device(&wgpu::DeviceDescriptor {
            required_limits: limits,
            // Unused in a browser, where making them can fail.
            required_features: match cfg!(target_arch = "wasm32") {
                true => wgpu::Features::empty(),
                false => adapter.features() & wgpu::Features::TIMESTAMP_QUERY,
            },
            ..Default::default()
        })
        .await
        .map_err(|e| format!("Failed to create device: {e}"))
}

#[cfg(all(any(test, feature = "testing"), not(target_arch = "wasm32")))]
pub(crate) fn device_with_limits(adapter: &wgpu::Adapter, limits: wgpu::Limits) -> (wgpu::Device, wgpu::Queue) {
    block_on(with_limits(adapter, limits)).unwrap_or_else(|e| panic!("{e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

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
