//! The differentiable foliage kernels build and dispatch on a device with WebGPU's default
//! limits (software GPU, SKIP without an adapter): one optimizer generation of a single
//! micro-triangle over one 16x16 reference view runs `foliage.bins.reset`/`foliage.bins.fill`
//! (`encode_bins`), `foliage.raster`, `foliage.gradients` and `foliage.update` in one
//! submission, and `sample_foliage_albedo` builds and dispatches `foliage.appearance` over
//! the renderer's material compute group. Validation is checked inside one error scope.

#![cfg(not(target_arch = "wasm32"))]

use std::cell::RefCell;
use std::rc::Rc;

use raa_core::testing::{block_on, skip, software_gpu};
use raa_core::{GpuContext, wgpu};
use raa_lit::foliage_appearance::sample_foliage_albedo;
use raa_lit::foliage_bins::encode_bins;
use raa_lit::foliage_gradients::encode_gradients;
use raa_lit::foliage_raster::encode_raster;
use raa_lit::foliage_resources::{
    FoliageCompute, FoliageReferences, FoliageSource, MicroTriangle, SourceTriangle,
};
use raa_lit::foliage_sampling::FoliageSample;
use raa_lit::foliage_update::encode_update;
use raa_lit::{LitOptions, LitRenderer};
use raa_pipeline::Pipeline;

const RESOLUTION: u32 = 16;
/// One reference view: the kernels bind the references through explicit D2Array views, so even a
/// one-layer reference (whose default view would be D2) binds.
const VIEWS: u32 = 1;

fn reference(gpu: &GpuContext, label: &str, format: wgpu::TextureFormat) -> wgpu::Texture {
    gpu.device().create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: RESOLUTION,
            height: RESOLUTION,
            depth_or_array_layers: VIEWS,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

fn references(gpu: &GpuContext) -> FoliageReferences {
    let mut view = [0.0f32; 16];
    for i in 0..4 {
        view[i * 5] = 1.0;
    }
    FoliageReferences {
        normal_coverage: reference(gpu, "test.normal", wgpu::TextureFormat::Rgba16Float),
        depth: reference(gpu, "test.depth", wgpu::TextureFormat::Rgba32Float),
        albedo_coverage: reference(gpu, "test.albedo", wgpu::TextureFormat::Rgba8Unorm),
        views: vec![(view, [0.1, 10.0]); VIEWS as usize],
        submission: gpu.queue().submit([]),
    }
}

#[test]
fn foliage_kernels_fit_the_webgpu_default_limits() {
    let test = "foliage_kernels_fit_the_webgpu_default_limits";
    let Some(gpu) = software_gpu() else {
        skip(test, "software_gpu returned None");
        return;
    };
    assert_eq!(
        gpu.limits(),
        wgpu::Limits::default(),
        "software_gpu must hold the WebGPU default limits"
    );
    let errors = gpu.device().push_error_scope(wgpu::ErrorFilter::Validation);

    // Optimizer kernels: bins, raster, gradients and update over one generation.
    let triangle = MicroTriangle {
        p0: [-0.5, -0.5, 0.0],
        p1: [0.5, -0.5, 0.0],
        p2: [0.0, 0.5, 0.0],
        normal: [0.0, 0.0, 1.0],
        opacity: 0.5,
    };
    let work = FoliageCompute::new(&gpu, &[triangle], references(&gpu), 1).expect("generation");
    let mut encoder = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("test.foliage"),
        });
    encode_bins(&gpu, &mut encoder, &work).expect("bins");
    encode_raster(&gpu, &mut encoder, &work).expect("raster");
    encode_gradients(&gpu, &mut encoder, &work).expect("gradients");
    encode_update(&gpu, &mut encoder, &work).expect("update");
    gpu.queue().submit([encoder.finish()]);

    // Appearance: the source material evaluated at one sample (default material 0).
    let pipeline = Rc::new(RefCell::new(Pipeline::new(
        &gpu,
        wgpu::TextureFormat::Rgba8Unorm,
        false,
    )));
    let lit = LitRenderer::new(&gpu, &pipeline, LitOptions::default()).expect("lit renderer");
    let source = FoliageSource {
        triangles: vec![SourceTriangle {
            positions: [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            normals: [[0.0, 0.0, 1.0]; 3],
            uv: [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            material: 0,
            source_tag: 1,
            foliage: true,
        }],
        min: [0.0; 3],
        max: [1.0, 1.0, 0.0],
        root_world: raa_math::Mat4::IDENTITY,
        generation: 1,
    };
    let sample = FoliageSample {
        source_triangle: 0,
        barycentric: [0.25, 0.25, 0.5],
        position: [0.25, 0.5, 0.0],
        normal: [0.0, 0.0, 1.0],
        corners: [[0.0; 3]; 3],
        represented_area: 0.5,
    };
    let albedo = block_on(sample_foliage_albedo(
        &gpu,
        &lit.handle(),
        &source,
        &[sample],
    ))
    .expect("appearance");
    assert_eq!(albedo.len(), 1);
    assert!(albedo[0].iter().all(|c| c.is_finite()), "{albedo:?}");

    gpu.device()
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("device poll");
    let error = block_on(errors.pop());
    assert!(error.is_none(), "GPU validation error: {error:?}");
    // Leaked like the other GPU tests (GL backend crash at device drop on WSL).
    std::mem::forget(work);
    std::mem::forget(lit);
    std::mem::forget(pipeline);
    std::mem::forget(gpu);
}
