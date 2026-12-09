//! DeviceRequest: optional features are intersected with the adapter's, adapter limits
//! are requested on demand. Skips with the SKIP line when no software adapter is available.

#![cfg(not(target_arch = "wasm32"))]

use raa_core::testing::{block_on, skip};
use raa_core::{DeviceRequest, GpuContext, GpuOptions};

#[test]
fn device_request_intersects_adapter_features() {
    let requested = wgpu::Features::FLOAT32_FILTERABLE | wgpu::Features::RG11B10UFLOAT_RENDERABLE;
    let req = DeviceRequest {
        optional_features: requested,
        adapter_limits: true,
        ..DeviceRequest::default()
    };
    let opts = GpuOptions {
        allow_software: true,
        ..GpuOptions::default()
    };
    let gpu = match block_on(GpuContext::headless_with(&opts, &req)) {
        Ok(gpu) => gpu,
        Err(e) => {
            skip("device_request_intersects_adapter_features", &e.to_string());
            return;
        }
    };
    let adapter_features = gpu.adapter().features();
    let enabled = gpu.features();
    // Only the requested optional features the adapter has may be enabled on top of core.
    assert!(
        (enabled & requested)
            .difference(adapter_features)
            .is_empty(),
        "enabled {enabled:?} not within adapter {adapter_features:?}"
    );
    assert_eq!(enabled & requested, requested & adapter_features);
    assert!(
        enabled.difference(requested & adapter_features).is_empty(),
        "unrequested features enabled: {:?}",
        enabled.difference(requested & adapter_features)
    );
    assert_eq!(gpu.limits(), gpu.adapter().limits());
    eprintln!(
        "device_request: adapter {} ({}), enabled {enabled:?}",
        gpu.summary().device,
        gpu.summary().backend
    );
    // Same as tests/gpu_readback.rs: tearing down an instance that enumerated Mesa's D3D12 GL
    // adapter (WSL) segfaults inside the driver; leak the context at the end of the test.
    std::mem::forget(gpu);
}

/// Every crate's GPU tests run on `testing::software_gpu()`; that device holds exactly the
/// WebGPU default limits (wgpu panics on an uncaptured validation error), so a pipeline that a
/// test creates is a pipeline that fits a device booted with the defaults.
#[test]
fn software_gpu_holds_the_webgpu_default_limits() {
    let Some(gpu) = raa_core::testing::software_gpu() else {
        skip(
            "software_gpu_holds_the_webgpu_default_limits",
            "software_gpu returned None",
        );
        return;
    };
    let defaults = wgpu::Limits::default();
    let limits = gpu.limits();
    assert_eq!(limits.max_storage_buffers_per_shader_stage, 8);
    assert_eq!(limits.max_sampled_textures_per_shader_stage, 16);
    assert_eq!(limits.max_storage_textures_per_shader_stage, 4);
    assert_eq!(limits.max_storage_buffer_binding_size, 128 << 20);
    assert_eq!(limits, defaults, "software_gpu must not raise any limit");
    std::mem::forget(gpu);
}
