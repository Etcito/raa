//! The trace passes build and record on a device with WebGPU's default limits, even with no
//! SDF content (an inactive trace must never invalidate the frame).
#![cfg(not(target_arch = "wasm32"))]

use std::cell::RefCell;
use std::rc::Rc;

use raa_core::testing::{block_on, skip, software_gpu};
use raa_core::{FrameGraph, OffscreenTarget, wgpu};
use raa_pipeline::Pipeline;
use raa_sdf_trace::TraceFeature;

const SIZE: (u32, u32) = (64, 48);

#[test]
fn trace_passes_fit_the_webgpu_default_limits() {
    let Some(gpu) = software_gpu() else {
        skip(
            "trace_passes_fit_the_webgpu_default_limits",
            "software_gpu returned None",
        );
        return;
    };
    assert_eq!(
        gpu.limits().max_storage_buffers_per_shader_stage,
        wgpu::Limits::default().max_storage_buffers_per_shader_stage,
        "software_gpu must hold the WebGPU default limits"
    );
    let errors = gpu.device().push_error_scope(wgpu::ErrorFilter::Validation);
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let pipeline = Rc::new(RefCell::new(Pipeline::new(&gpu, format, false)));
    let scene = TraceFeature::install(&gpu, &mut pipeline.borrow_mut()).expect("trace install");
    let mut graph = FrameGraph::new(format);
    Pipeline::install(&pipeline, &mut graph);
    graph.compile().expect("compile");
    let output = OffscreenTarget::new(&gpu, SIZE.0, SIZE.1, format);
    for _ in 0..2 {
        let commands = graph.execute(&gpu, output.view(), SIZE).expect("frame");
        gpu.queue().submit([commands]);
    }
    gpu.device()
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("device poll");
    // The empty scene still stamps its dummy volume and dispatches coarse and trace.
    assert!(scene.borrow().volume_layout().is_none(), "no SDF content");
    let error = block_on(errors.pop());
    assert!(error.is_none(), "GPU validation error: {error:?}");
}
