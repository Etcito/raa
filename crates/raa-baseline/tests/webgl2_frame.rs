//! The baseline renderer builds and draws on a device holding exactly WebGL2's downlevel limits:
//! a textured, a skinned and a material-function instance, local lights, the sky and particles
//! encode without a validation error, and the lit pixels come out where the geometry is.
#![cfg(not(target_arch = "wasm32"))]

use raa_baseline::{Baseline, BaselineOptions, Camera, Tone};
use raa_core::testing::{block_on, skip};
use raa_core::{DeviceRequest, GpuBackend, GpuContext, GpuOptions};
use raa_lit::{LocalLight, LocalLightKind, SurfaceMaterial};
use raa_mesh::{AttributedMesh, SubMesh};

const SIZE: u32 = 64;

fn webgl2_gpu() -> Option<GpuContext> {
    let req = DeviceRequest {
        backend: GpuBackend::WebGl2,
        ..DeviceRequest::default()
    };
    block_on(GpuContext::headless_with(&GpuOptions::default(), &req)).ok()
}

/// A quad of side 2 facing +z, centred at the origin.
fn quad() -> AttributedMesh {
    let mut m = AttributedMesh::from_mesh(raa_geom::MeshData {
        positions: vec![
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
        ],
        normals: vec![[0.0, 0.0, 1.0]; 4],
        indices: vec![0, 1, 2, 0, 2, 3],
    });
    m.uvs = Some(vec![[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]]);
    m
}

fn read_center(gpu: &GpuContext, texture: &wgpu::Texture) -> [u8; 4] {
    let device = gpu.device();
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 256 * u64::from(SIZE),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(256),
                rows_per_image: Some(SIZE),
            },
        },
        wgpu::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
    );
    gpu.queue().submit([encoder.finish()]);
    buffer.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let data = buffer.slice(..).get_mapped_range().expect("mapped");
    let at = (SIZE / 2) as usize * 256 + (SIZE / 2) as usize * 4;
    [data[at], data[at + 1], data[at + 2], data[at + 3]]
}

#[test]
fn baseline_draws_a_lit_scene_under_webgl2_limits() {
    let name = "baseline_draws_a_lit_scene_under_webgl2_limits";
    let Some(gpu) = webgl2_gpu() else {
        skip(name, "no adapter accepted the WebGL2 limits");
        return;
    };
    assert_eq!(gpu.limits().max_storage_buffers_per_shader_stage, 0);
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let opts = BaselineOptions {
        msaa: 4,
        auto_scale: false,
        ..BaselineOptions::default()
    };
    let mut b = Baseline::new(&gpu, format, true, opts).expect("baseline");

    // A textured standard material, a graph-style function material and an unlit emissive one.
    let tex: Vec<u8> = (0..32 * 32)
        .flat_map(|i| [200, 120 + (i % 7) as u8, 60, 255])
        .collect();
    let texture = b
        .add_texture(&gpu, 32, 32, &tex, true, true)
        .expect("texture");
    b.add_material_function(
        &gpu,
        "test.graph",
        "fn material_main(in: MaterialInput) -> MaterialOutput {
    var o = raa_default_output(in);
    let base = raa_material_data_base(in.record);
    let t = raa_texture_grad(raa_material_word(base), in.uv, dpdx(in.uv), dpdy(in.uv));
    o.base_color = t.rgb * mix(vec3<f32>(1.0), mat_instance_tint.rgb, mat_instance_tint_set);
    o.roughness = raa_material_f32(base + 1u);
    return o;
}
",
    )
    .expect("function");
    let data = b.add_material_data(&[texture, 0.6f32.to_bits()]);
    assert_eq!(b.material_data(data), Some(vec![texture, 0.6f32.to_bits()]));
    let id = b.functions().id_of("test.graph").expect("registered");
    let mut graph = SurfaceMaterial {
        model: raa_lit::SurfaceModel::Function(id),
        ..SurfaceMaterial::default()
    };
    graph.data = data;
    let graph = b.add_material(&gpu, &graph);
    let plain = b.add_material(&gpu, &SurfaceMaterial::default());
    let glow = b.add_material(
        &gpu,
        &SurfaceMaterial {
            emissive: [4.0, 0.2, 0.1],
            ..SurfaceMaterial::default()
        },
    );

    let mut mesh = quad();
    mesh.submeshes = vec![SubMesh {
        first_index: 0,
        index_count: 6,
        material: Some(raa_material::MaterialId(graph)),
    }];
    let quad_mesh = b.add_mesh(&gpu, &mesh, None).expect("mesh");
    let joints: Vec<u16> = [0, 1, 0, 0].repeat(4);
    let weights: Vec<f32> = [0.5, 0.5, 0.0, 0.0].repeat(4);
    let skinned = b
        .add_mesh(&gpu, &quad(), Some((&joints, &weights)))
        .expect("skinned mesh");
    assert_eq!(b.mesh_joints(skinned), 2);

    let root = b
        .add_node(None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])
        .unwrap();
    let wall = b
        .add_node(Some(root), [0.0, 0.0, -3.0], [0.0, 0.0, 0.0, 1.0], [4.0; 3])
        .unwrap();
    let left = b
        .add_node(
            Some(root),
            [-6.0, 0.0, -2.0],
            [0.0, 0.0, 0.0, 1.0],
            [1.0; 3],
        )
        .unwrap();
    let right = b
        .add_node(Some(root), [6.0, 0.0, -2.0], [0.0, 0.0, 0.0, 1.0], [1.0; 3])
        .unwrap();
    let w = b.add_instance(wall, quad_mesh, None).unwrap();
    b.set_tint(w, [1.0, 1.0, 1.0, 1.0], true).unwrap();
    let s = b.add_instance(left, skinned, Some(plain)).unwrap();
    let identity: Vec<f32> = [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ]
    .repeat(2);
    b.set_skin_poses(&[s], &identity).unwrap();
    assert!(b.set_skin_pose(w, &identity).is_err(), "unskinned instance");
    b.add_instance(right, quad_mesh, Some(glow)).unwrap();

    let light = b
        .lights_mut()
        .add(LocalLight {
            kind: LocalLightKind::Point,
            position: [0.0, 0.0, -1.0],
            color: [1.0, 0.9, 0.8],
            intensity: 20.0,
            range: 8.0,
            ..LocalLight::default()
        })
        .unwrap();
    b.attach_light(light, w, [0.0, 0.0, 0.5]).unwrap();
    b.set_ambient([1.0; 3], 0.05);
    b.set_sky(true);
    b.set_sun([0.3, -1.0, 0.2], [1.0; 3], 0.5);
    b.set_tone(Tone::default());
    b.set_camera(Camera {
        eye: [0.0, 0.0, 3.0],
        target: [0.0, 0.0, 0.0],
        ..Camera::default()
    });
    let mut flame = raa_particles::EmitterDesc::for_kind(raa_particles::ParticleKind::Flame);
    flame.position = [0.0, -0.5, -1.0];
    b.add_emitter(flame);
    let mut smoke = raa_particles::EmitterDesc::for_kind(raa_particles::ParticleKind::Smoke);
    smoke.position = [0.5, -0.5, -1.0];
    b.add_emitter(smoke);

    let target = gpu.device().create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    for (frame, scale) in [(0, 1.0), (1, 1.0), (2, 0.5)] {
        b.set_render_scale(scale);
        b.prepare(&gpu, 16.7 * f64::from(frame), (SIZE, SIZE))
            .expect("prepare");
        let mut encoder = gpu.device().create_command_encoder(&Default::default());
        b.record(gpu.device(), &mut encoder, &view);
        gpu.queue().submit([encoder.finish()]);
    }
    let stats = b.stats();
    assert_eq!(stats.gpu_errors, 0, "{:?}", b.first_error());
    assert_eq!(stats.failed_functions, 0, "{:?}", b.first_error());
    assert_eq!(stats.instances_total, 3);
    assert_eq!(stats.lights, 1);
    assert!(stats.light_refs > 0);
    assert!(stats.particles > 0);
    assert_eq!(stats.internal_size, (SIZE / 2, SIZE / 2));
    assert!(stats.draw_calls >= 3, "{stats:?}");
    assert!(stats.shadow_draws > 0, "the sun casts: {stats:?}");
    let px = read_center(&gpu, &target);
    assert!(
        px[0] > 20,
        "the lit textured wall is visible at the centre: {px:?}"
    );
    assert!(px[0] > px[2], "warm texture and light: {px:?}");
}

#[test]
fn baseline_sun_casts_a_shadow() {
    let name = "baseline_sun_casts_a_shadow";
    let Some(gpu) = webgl2_gpu() else {
        skip(name, "no adapter accepted the WebGL2 limits");
        return;
    };
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let opts = BaselineOptions {
        msaa: 1,
        auto_scale: false,
        ..BaselineOptions::default()
    };
    let mut b = Baseline::new(&gpu, format, true, opts).expect("baseline");
    let plain = b.add_material(&gpu, &SurfaceMaterial::default());
    let quad_mesh = b.add_mesh(&gpu, &quad(), None).expect("mesh");
    // A floor facing +y and a small slab 1 m above it, west of the origin; the sun travels
    // east and down, so the slab's shadow falls on the origin (seen from above and south).
    let up = [
        -std::f32::consts::FRAC_1_SQRT_2,
        0.0,
        0.0,
        std::f32::consts::FRAC_1_SQRT_2,
    ];
    let floor = b.add_node(None, [0.0; 3], up, [10.0; 3]).unwrap();
    let slab = b.add_node(None, [-1.0, 1.0, 0.0], up, [0.6; 3]).unwrap();
    b.add_instance(floor, quad_mesh, Some(plain)).unwrap();
    let occluder = b.add_instance(slab, quad_mesh, Some(plain)).unwrap();
    b.set_ambient([1.0; 3], 0.02);
    b.set_sun([1.0, -1.0, 0.0], [1.0; 3], 3.0);
    b.set_tone(Tone::default());
    b.set_camera(Camera {
        eye: [0.0, 6.0, 3.0],
        target: [0.0, 0.0, 0.0],
        ..Camera::default()
    });
    let target = gpu.device().create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    let centre = |b: &mut Baseline| {
        b.prepare(&gpu, 16.7, (SIZE, SIZE)).expect("prepare");
        let mut encoder = gpu.device().create_command_encoder(&Default::default());
        b.record(gpu.device(), &mut encoder, &view);
        gpu.queue().submit([encoder.finish()]);
        read_center(&gpu, &target)
    };
    let shadowed = centre(&mut b);
    assert!(b.stats().shadow_draws > 0, "{:?}", b.stats());
    b.set_visible(occluder, false).unwrap();
    let lit = centre(&mut b);
    assert_eq!(b.stats().gpu_errors, 0, "{:?}", b.first_error());
    assert!(
        u32::from(lit[0]) > u32::from(shadowed[0]) * 2 + 10,
        "the slab shadows the origin: lit {lit:?}, shadowed {shadowed:?}"
    );
}

/// Two unit cubes (36 vertices each, non-indexed), chip 0 at x = -0.6 and chip 1 at x = 0.6, 1 m above the floor.
fn two_cubes() -> (AttributedMesh, Vec<u32>, Vec<f32>) {
    let faces: [([f32; 3], [f32; 3], [f32; 3]); 6] = [
        ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
        ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
        ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        ([0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]),
    ];
    let (mut positions, mut normals, mut owners) = (vec![], vec![], vec![]);
    for (chip, cx) in [-0.6f32, 0.6].into_iter().enumerate() {
        for (n, u, v) in faces {
            for (a, b) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                let p = [0, 1, 2].map(|k| [cx, 1.0, 0.0][k] + (n[k] + u[k] * a + v[k] * b) * 0.25);
                positions.push(p);
                normals.push(n);
                owners.push(chip as u32);
            }
        }
    }
    let indices = (0..positions.len() as u32).collect();
    let mesh = AttributedMesh::from_mesh(raa_geom::MeshData { positions, normals, indices });
    (mesh, owners, vec![-0.6, 1.0, 0.0, 0.3, 0.6, 1.0, 0.0, 0.3])
}

#[test]
fn baseline_mesh_debris_draws_skinned_and_hidden_pipelines_exist_before_reveal() {
    let name = "baseline_mesh_debris_draws_skinned_and_hidden_pipelines_exist_before_reveal";
    let Some(gpu) = webgl2_gpu() else {
        skip(name, "no adapter accepted the WebGL2 limits");
        return;
    };
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let opts = BaselineOptions { msaa: 1, auto_scale: false, ..BaselineOptions::default() };
    let mut b = Baseline::new(&gpu, format, true, opts).expect("baseline");
    let plain = b.add_material(&gpu, &SurfaceMaterial::default());
    let glow = b.add_material(&gpu, &SurfaceMaterial { emissive: [3.0, 1.0, 0.2], ..SurfaceMaterial::default() });
    let (cubes, owners, centers) = two_cubes();
    let mesh = b.add_mesh(&gpu, &cubes, None).expect("mesh");
    let node = b.add_node(None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3]).unwrap();
    let inst = b.add_instance(node, mesh, Some(plain)).unwrap();
    let floor_mesh = b.add_mesh(&gpu, &quad(), None).unwrap();
    // A hidden instance with its own material: its pipeline is created before it is ever shown.
    let hidden = b.add_instance(node, floor_mesh, Some(glow)).unwrap();
    b.set_visible(hidden, false).unwrap();
    let impact = [0.0, 1.0, -0.5, 0.0, 0.0, 1.0, 4.0, 2.0, 0.0, 0.5];
    b.start_mesh_debris(&gpu, mesh, &owners, &centers, &impact, None).expect("start");
    assert!(b.start_mesh_debris(&gpu, mesh, &owners, &centers, &impact, None).is_err(), "started twice");
    assert_eq!(b.mesh_joints(mesh), 2, "one palette joint per chip");
    b.set_camera(Camera { eye: [0.0, 1.5, 4.0], target: [0.0, 0.5, 0.0], ..Camera::default() });
    b.set_sun([0.3, -1.0, 0.2], [1.0; 3], 2.0);
    let target = gpu.device().create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: SIZE, height: SIZE, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    let mut pipelines_before_reveal = 0;
    for frame in 0..60 {
        b.step_mesh_debris(mesh, 1.0 / 30.0).expect("step");
        if frame == 40 {
            pipelines_before_reveal = b.stats().pipelines;
            b.set_visible(hidden, true).unwrap();
        }
        b.prepare(&gpu, 33.3 * f64::from(frame), (SIZE, SIZE)).expect("prepare");
        let mut encoder = gpu.device().create_command_encoder(&Default::default());
        b.record(gpu.device(), &mut encoder, &view);
        gpu.queue().submit([encoder.finish()]);
    }
    let stats = b.stats();
    assert_eq!(stats.gpu_errors, 0, "{:?}", b.first_error());
    assert_eq!((stats.debris_meshes, stats.debris_chips), (1, 2));
    assert!(pipelines_before_reveal > 0);
    assert_eq!(stats.pipelines, pipelines_before_reveal, "revealing the hidden instance compiled no pipeline");
    assert!(b.step_mesh_debris(mesh, 0.5).is_err(), "timestep above 0.1 s");
    assert!(b.activate_mesh_debris(mesh, &[0], &impact).is_err(), "a burst has no resident cells");
    let _ = inst;
}
