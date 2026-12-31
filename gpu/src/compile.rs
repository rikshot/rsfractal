//! Compiles pipelines without blocking a web page. wgpu can only build them on the spot, and then nothing on the page is
//! drawn until they are done.

use js_sys::Promise;
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::JsFuture;

// wgpu's call is caught twice: first to learn what it asks for, then to hand it the result.
#[wasm_bindgen(inline_js = "
function caught(device, answer, build) {
  device.createComputePipeline = answer;
  try {
    build();
  } finally {
    delete device.createComputePipeline;
  }
}
export function ask(device, build) {
  let asked;
  caught(device, (descriptor) => { asked = descriptor; return {}; }, build);
  return device.createComputePipelineAsync(asked);
}
export function hand(device, pipeline, build) {
  caught(device, () => pipeline, build);
}
")]
extern "C" {
    fn ask(device: &JsValue, build: &mut dyn FnMut()) -> Promise;
    fn hand(device: &JsValue, pipeline: &JsValue, build: &mut dyn FnMut());
}

/// What `build` returns, which must create one compute pipeline. The browser begins at once, not when this is awaited.
pub(crate) fn compute_pipeline(
    device: &wgpu::Device,
    build: impl Fn() -> wgpu::ComputePipeline,
) -> impl Future<Output = wgpu::ComputePipeline> {
    let raw = device.as_webgpu().expect("the only backend");
    let coming = ask(raw, &mut || drop(build()));
    async move {
        let mut built = None;
        if let Ok(pipeline) = JsFuture::from(coming).await {
            hand(raw, &pipeline, &mut || built = Some(build()));
        }
        // On the spot after all, which reports what is wrong with it.
        built.unwrap_or_else(build)
    }
}
