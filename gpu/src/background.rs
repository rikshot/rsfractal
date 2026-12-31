//! Builds pipelines in the background of a web page. wgpu can only build them on the spot, and then nothing on the page
//! is drawn until they are done.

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
export function idle(device) {
  return device.queue.onSubmittedWorkDone();
}
export async function blocks(device, coming) {
  const start = performance.now();
  let answered = Infinity;
  idle(device).then(() => { answered = performance.now() - start; }, () => {});
  await coming;
  const took = performance.now() - start;
  return took > 20 && answered > 0.8 * took;
}
")]
extern "C" {
    fn ask(device: &JsValue, build: &mut dyn FnMut()) -> Promise;
    fn hand(device: &JsValue, pipeline: &JsValue, build: &mut dyn FnMut());
    #[wasm_bindgen(js_name = idle)]
    fn when_idle(device: &JsValue) -> Promise;
    fn blocks(device: &JsValue, coming: &Promise) -> Promise;
}

/// Waits until the GPU has done all it was given.
pub(crate) async fn idle(device: &wgpu::Device) {
    if let Some(raw) = device.as_webgpu() {
        let _ = JsFuture::from(when_idle(raw)).await;
    }
}

/// What `build` returns, which must create one compute pipeline. Also whether the GPU, if it was idle, could do nothing
/// else meanwhile, as in Firefox.
pub(crate) async fn compute_pipeline(
    device: &wgpu::Device,
    build: impl Fn() -> wgpu::ComputePipeline,
) -> (wgpu::ComputePipeline, bool) {
    let Some(raw) = device.as_webgpu() else {
        return (build(), true);
    };
    let coming = ask(raw, &mut || drop(build()));
    let blocks = blocks(raw, &coming);
    let mut built = None;
    if let Ok(pipeline) = JsFuture::from(coming).await {
        hand(raw, &pipeline, &mut || built = Some(build()));
    }
    let blocked = JsFuture::from(blocks).await.is_ok_and(|blocked| blocked.is_truthy());
    // On the spot after all, which reports what is wrong with it.
    (built.unwrap_or_else(build), blocked)
}
