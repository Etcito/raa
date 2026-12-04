//! The mesh debris and cloth pipelines build on a device with WebGPU's default limits
//! (`software_gpu` holds exactly `wgpu::Limits::default()`). Their api files are wasm32 only;
//! each pipeline is a compute entry point of one WGSL module with a derived layout
//! (`layout: None`), so the same descriptors are created here from the shader source, one per
//! compute entry point.
#![cfg(not(target_arch = "wasm32"))]

use raa_core::testing::{block_on, skip, software_gpu};

/// Creates every compute entry point of `source` with a derived layout; returns their names.
fn create_all(gpu: &raa_core::GpuContext, label: &str, source: &str) -> Vec<String> {
    let module = naga::front::wgsl::parse_str(source).expect("WGSL parses");
    let device = gpu.device();
    let errors = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let mut names = Vec::new();
    for entry in &module.entry_points {
        if entry.stage != naga::ShaderStage::Compute {
            continue;
        }
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let _pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(&entry.name),
            layout: None,
            module: &shader,
            entry_point: Some(&entry.name),
            compilation_options: Default::default(),
            cache: None,
        });
        let error = block_on(scope.pop());
        assert!(error.is_none(), "{label} `{}`: {error:?}", entry.name);
        names.push(entry.name.clone());
    }
    let error = block_on(errors.pop());
    assert!(error.is_none(), "{label}: {error:?}");
    names
}

fn default_gpu(test: &str) -> Option<raa_core::GpuContext> {
    let Some(gpu) = software_gpu() else {
        skip(test, "software_gpu returned None");
        return None;
    };
    assert_eq!(gpu.limits(), wgpu::Limits::default());
    Some(gpu)
}

#[test]
fn mesh_debris_pipelines_fit_the_webgpu_default_limits() {
    let Some(gpu) = default_gpu("mesh_debris_pipelines_fit_the_webgpu_default_limits") else {
        return;
    };
    let names = create_all(
        &gpu,
        "raa.mesh_debris",
        include_str!("../src/api/mesh_debris.wgsl"),
    );
    for used in ["integrate", "rewrite_vertices"] {
        assert!(names.iter().any(|name| name == used), "{used}");
    }
}

#[test]
fn mesh_cloth_pipelines_fit_the_webgpu_default_limits() {
    let Some(gpu) = default_gpu("mesh_cloth_pipelines_fit_the_webgpu_default_limits") else {
        return;
    };
    let names = create_all(
        &gpu,
        "raa.mesh_cloth",
        include_str!("../src/api/mesh_cloth.wgsl"),
    );
    // m07_mesh_cloth.rs ENTRIES: every one is a compute entry point of the module.
    for used in [
        "begin_frame",
        "begin_step",
        "integrate",
        "solve_cells",
        "solve_seams",
        "support",
        "motion",
        "measure_constraints",
        "end_step",
        "write_positions",
        "write_normals",
        "write_fibers",
        "end_surface",
        "begin_shot",
        "raycast",
        "choose_hit",
        "wake_hit",
        "tear_cells",
        "tear_seams",
        "write_event",
    ] {
        assert!(names.iter().any(|name| name == used), "{used}");
    }
}
