//! A posed (instanced skinning) caster builds and records the `shadow.csm` Shadow variant
//! on a device with WebGPU's default limits (software GPU, SKIP without an adapter): groups
//! 0 and the palette group 3 with groups 1 and 2 empty, plus raa-lit's posed prepass and
//! forward variants at the default 4x MSAA with the `csm` slot provider. The pose comes from
//! raa-lit's `SkinViews` with a hand-written rest skin record buffer (joint 0, weight 1).

#![cfg(not(target_arch = "wasm32"))]

use std::cell::RefCell;
use std::rc::Rc;

use raa_core::testing::{block_on, skip, software_gpu};
use raa_core::{FrameGraph, GpuContext, MaterialId, OffscreenTarget, wgpu};
use raa_lit::{
    AttributedMesh, DrawClass, LitOptions, LitRenderer, SKIN_RECORD_STRIDE, SkinViews, SubMesh,
};
use raa_math::{Mat4, Vec3};
use raa_pipeline::Pipeline;
use raa_scene::{RenderList, Scene, Transform};
use raa_shadow::ShadowFeature;

const SIZE: (u32, u32) = (32, 32);
const SURFACE: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// A CCW quad facing +Z, half extent 0.5.
fn quad() -> AttributedMesh {
    let mut m = AttributedMesh::default();
    m.base.positions = vec![
        [-0.5, -0.5, 0.0],
        [0.5, -0.5, 0.0],
        [0.5, 0.5, 0.0],
        [-0.5, 0.5, 0.0],
    ];
    m.base.normals = vec![[0.0, 0.0, 1.0]; 4];
    m.base.indices = vec![0, 1, 2, 0, 2, 3];
    m.submeshes = vec![SubMesh {
        first_index: 0,
        index_count: 6,
        material: None,
    }];
    m
}

/// Rest skin records of `mesh` (64 B per vertex: position, normal, tangent @24, joints u16x4
/// @40, weights @48), every vertex bound to joint 0 with weight 1.
fn skin_records(gpu: &GpuContext, mesh: &AttributedMesh) -> wgpu::Buffer {
    let mut bytes = Vec::new();
    for (p, n) in mesh.base.positions.iter().zip(&mesh.base.normals) {
        let mut record = Vec::with_capacity(SKIN_RECORD_STRIDE as usize);
        for v in p.iter().chain(n).chain(&[1.0, 0.0, 0.0, 1.0]) {
            record.extend_from_slice(&v.to_le_bytes());
        }
        for joint in [0u16; 4] {
            record.extend_from_slice(&joint.to_le_bytes());
        }
        for w in [1.0f32, 0.0, 0.0, 0.0] {
            record.extend_from_slice(&w.to_le_bytes());
        }
        assert_eq!(record.len() as u64, SKIN_RECORD_STRIDE);
        bytes.extend_from_slice(&record);
    }
    let buffer = gpu.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("test.skin-records"),
        size: bytes.len() as u64,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    gpu.queue().write_buffer(&buffer, 0, &bytes);
    buffer
}

#[test]
fn posed_shadow_caster_fits_the_webgpu_default_limits() {
    let test = "posed_shadow_caster_fits_the_webgpu_default_limits";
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
    let pipeline = Rc::new(RefCell::new(Pipeline::new(&gpu, SURFACE, false)));
    let mut lit = LitRenderer::new(&gpu, &pipeline, LitOptions::default()).expect("lit renderer");
    let shadow = ShadowFeature::install(&gpu, &pipeline, &mut lit).expect("shadow feature");

    let mesh_data = quad();
    let lit_id = lit.upload(&gpu, &mesh_data).expect("upload");
    let mesh = lit.submesh_ids(lit_id).expect("sub-meshes")[0];
    let skin = skin_records(&gpu, &mesh_data);
    let mut views = SkinViews::default();
    views.set_pose(&gpu, 1, &skin, &Mat4::IDENTITY.to_cols_array());
    lit.handle().set_skin_views(&views);
    let mut scene = Scene::with_capacity(1, 1);
    let node = scene.add_node(None, Transform::IDENTITY).expect("node");
    let id = scene
        .add_instance(node, mesh, MaterialId(0))
        .expect("instance");
    scene.set_instance_tag(id, 1).expect("tag");
    scene.camera.eye = Vec3::new(0.0, 1.0, 3.0);
    scene.camera.target = Vec3::ZERO;
    scene.camera.set_viewport(SIZE.0, SIZE.1);
    let mut list = RenderList::with_capacity(1);
    let (mut tags, mut slots) = (Vec::new(), Vec::new());
    let mut graph = FrameGraph::new(SURFACE);
    Pipeline::install(&pipeline, &mut graph);
    graph.compile().expect("compile");
    let backbuffer = OffscreenTarget::new(&gpu, SIZE.0, SIZE.1, SURFACE);
    for _ in 0..2 {
        let camera = scene.camera;
        shadow.set_view(
            &camera.view(),
            camera.fov_y_rad,
            camera.aspect,
            camera.near,
            camera.far,
            Vec3::new(-0.4, -1.0, -0.3).normalize_or_zero(),
        );
        views.flush_palette(&gpu);
        lit.prepare(&gpu, &mut scene, &mut list, &mut tags, &mut slots)
            .expect("prepare");
        {
            let handle = lit.handle();
            let draws = handle.draws(DrawClass::Opaque);
            assert_eq!(draws.len(), 1);
            assert!(
                handle.draw_is_posed(draws[0].mesh),
                "the caster draws posed"
            );
        }
        let commands = graph
            .execute(&gpu, backbuffer.view(), SIZE)
            .expect("execute");
        gpu.queue().submit([commands]);
    }
    assert!(
        shadow.cascade_targets().is_some(),
        "the cascades were rendered"
    );
    gpu.device()
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("device poll");
    let error = block_on(errors.pop());
    assert!(error.is_none(), "GPU validation error: {error:?}");
    // Leaked like the other GPU tests (GL backend crash at device drop on WSL).
    std::mem::forget(graph);
    std::mem::forget(lit);
    std::mem::forget(pipeline);
    std::mem::forget(gpu);
}
