//! The baseline renderer under a `BaselineConfig` (S52 WebGL2 render graphs), on wgpu's GL backend with WebGL2 limits:
//! the default config draws what the baseline drew before configs existed, every config field applies at run time
//! without a GPU error, the post chain, MSAA switches, baked lighting and probes change the pixels they should.
#![cfg(not(target_arch = "wasm32"))]
#![allow(clippy::field_reassign_with_default)]

use raa_baseline::config::{AmbientMode, BakedMode, BloomCfg, FxaaCfg, FxaaQuality, GradeCfg, LookSource, Pcf, SkyMode};
use raa_baseline::{BakedProbes, Baseline, BaselineConfig, BaselineOptions, Camera, Fog, Tone};
use raa_core::testing::{block_on, skip};
use raa_core::{DeviceRequest, GpuBackend, GpuContext, GpuOptions};
use raa_lit::{LocalLight, LocalLightKind, SurfaceMaterial};
use raa_mesh::{AttributedMesh, SubMesh};

const W: u32 = 96;
const H: u32 = 64;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

fn webgl2_gpu() -> Option<GpuContext> {
    let req = DeviceRequest {
        backend: GpuBackend::WebGl2,
        ..DeviceRequest::default()
    };
    block_on(GpuContext::headless_with(&GpuOptions::default(), &req)).ok()
}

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

struct Target {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

fn target(gpu: &GpuContext) -> Target {
    let texture = gpu.device().create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: W,
            height: H,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&Default::default());
    Target { texture, view }
}

/// The whole frame, RGBA8 rows of `W` pixels.
fn read(gpu: &GpuContext, t: &Target) -> Vec<u8> {
    let device = gpu.device();
    let row = 256 * W.div_ceil(64);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(row * H),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        t.texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: Some(H),
            },
        },
        wgpu::Extent3d {
            width: W,
            height: H,
            depth_or_array_layers: 1,
        },
    );
    gpu.queue().submit([encoder.finish()]);
    buffer.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let data = buffer.slice(..).get_mapped_range().expect("mapped");
    let mut out = Vec::with_capacity((W * H * 4) as usize);
    for y in 0..H {
        let a = (y * row) as usize;
        out.extend_from_slice(&data[a..a + (W * 4) as usize]);
    }
    out
}

fn frame(gpu: &GpuContext, b: &mut Baseline, t: &Target, now: f64) -> Vec<u8> {
    b.prepare(gpu, now, (W, H)).expect("prepare");
    let mut encoder = gpu.device().create_command_encoder(&Default::default());
    b.record(gpu.device(), &mut encoder, &t.view);
    gpu.queue().submit([encoder.finish()]);
    read(gpu, t)
}

fn px(img: &[u8], x: u32, y: u32) -> [u8; 4] {
    let a = ((y * W + x) * 4) as usize;
    [img[a], img[a + 1], img[a + 2], img[a + 3]]
}

fn differing(a: &[u8], b: &[u8]) -> usize {
    a.chunks(4)
        .zip(b.chunks(4))
        .filter(|(p, q)| p[..3].iter().zip(&q[..3]).any(|(x, y)| x.abs_diff(*y) > 1))
        .count()
}

/// The handles of the test scene.
#[allow(dead_code)]
struct Scene {
    floor: u32,
    wall: u32,
    prop: u32,
    skinned: u32,
    glow: u32,
    quad_mesh: u32,
}

/// A floor, a textured function-material wall, a free-standing prop, a skinned quad, an emissive quad, a point
/// light and a spot light, the sky gradient, the sun, fog and the AgX tone mapping.
fn scene(gpu: &GpuContext, b: &mut Baseline) -> Scene {
    let tex: Vec<u8> = (0..32 * 32)
        .flat_map(|i| [200, 120 + (i % 7) as u8 * 10, 60, 255])
        .collect();
    let texture = b
        .add_texture(gpu, 32, 32, &tex, true, true)
        .expect("texture");
    b.add_material_function(
        gpu,
        "test.graph",
        "fn material_main(in: MaterialInput) -> MaterialOutput {
    var o = raa_default_output(in);
    let base = raa_material_data_base(in.record);
    let t = raa_texture_grad(raa_material_word(base), in.uv, dpdx(in.uv), dpdy(in.uv));
    o.base_color = t.rgb * mix(vec3<f32>(1.0), mat_instance_tint.rgb, mat_instance_tint_set);
    o.roughness = raa_material_f32(base + 1u);
    o.normal = raa_perturb_normal(in.normal, in.tangent, normalize(vec3<f32>(0.3, 0.1, 1.0)));
    return o;
}
",
    )
    .expect("function");
    let data = b.add_material_data(&[texture, 0.45f32.to_bits()]);
    let id = b.functions().id_of("test.graph").expect("registered");
    let mut graph = SurfaceMaterial {
        model: raa_lit::SurfaceModel::Function(id),
        ..SurfaceMaterial::default()
    };
    graph.data = data;
    let graph = b.add_material(gpu, &graph);
    let plain = b.add_material(
        gpu,
        &SurfaceMaterial {
            base_color: [0.7, 0.7, 0.7],
            roughness: 0.35,
            ..SurfaceMaterial::default()
        },
    );
    let metal = b.add_material(
        gpu,
        &SurfaceMaterial {
            base_color: [0.9, 0.6, 0.3],
            metallic: 0.8,
            roughness: 0.25,
            ..SurfaceMaterial::default()
        },
    );
    let glow = b.add_material(
        gpu,
        &SurfaceMaterial {
            emissive: [6.0, 0.4, 0.2],
            ..SurfaceMaterial::default()
        },
    );
    let mut wall_mesh = quad();
    wall_mesh.submeshes = vec![SubMesh {
        first_index: 0,
        index_count: 6,
        material: Some(raa_material::MaterialId(graph)),
    }];
    let wall_mesh = b.add_mesh(gpu, &wall_mesh, None).expect("mesh");
    let quad_mesh = b.add_mesh(gpu, &quad(), None).expect("mesh");
    let joints: Vec<u16> = [0, 1, 0, 0].repeat(4);
    let weights: Vec<f32> = [0.5, 0.5, 0.0, 0.0].repeat(4);
    let skinned_mesh = b
        .add_mesh(gpu, &quad(), Some((&joints, &weights)))
        .expect("skinned mesh");
    let up = [
        -std::f32::consts::FRAC_1_SQRT_2,
        0.0,
        0.0,
        std::f32::consts::FRAC_1_SQRT_2,
    ];
    let id_q = [0.0, 0.0, 0.0, 1.0];
    let floor_n = b.add_node(None, [0.0, -1.0, 0.0], up, [8.0; 3]).unwrap();
    let wall_n = b.add_node(None, [0.0, 0.5, -4.0], id_q, [3.0; 3]).unwrap();
    let prop_n = b.add_node(None, [-1.6, -0.2, -1.5], id_q, [0.6; 3]).unwrap();
    let skin_n = b.add_node(None, [1.6, -0.2, -1.5], id_q, [0.6; 3]).unwrap();
    let glow_n = b.add_node(None, [0.0, 1.8, -3.0], id_q, [0.3; 3]).unwrap();
    let floor = b.add_instance(floor_n, quad_mesh, Some(plain)).unwrap();
    let wall = b.add_instance(wall_n, wall_mesh, None).unwrap();
    b.set_tint(wall, [1.0, 0.9, 0.8, 1.0], true).unwrap();
    let prop = b.add_instance(prop_n, quad_mesh, Some(metal)).unwrap();
    let skinned = b.add_instance(skin_n, skinned_mesh, Some(plain)).unwrap();
    let identity: Vec<f32> = [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ]
    .repeat(2);
    b.set_skin_poses(&[skinned], &identity).unwrap();
    let glow = b.add_instance(glow_n, quad_mesh, Some(glow)).unwrap();
    b.lights_mut()
        .add(LocalLight {
            kind: LocalLightKind::Point,
            position: [0.8, 0.0, -2.5],
            color: [1.0, 0.8, 0.6],
            intensity: 12.0,
            range: 6.0,
            ..LocalLight::default()
        })
        .unwrap();
    b.lights_mut()
        .add(LocalLight {
            kind: LocalLightKind::Spot,
            position: [-1.0, 2.5, -1.0],
            direction: [0.2, -1.0, -0.3],
            color: [0.6, 0.8, 1.0],
            intensity: 30.0,
            range: 8.0,
            angle_deg: 60.0,
            shadows: true,
            ..LocalLight::default()
        })
        .unwrap();
    b.set_ambient([1.0; 3], 0.05);
    b.set_sky(true);
    b.set_sun([0.4, -1.0, -0.3], [1.0, 0.95, 0.9], 2.0);
    b.set_environment(1.0, 0.8);
    b.set_fog(Fog {
        density: 0.02,
        height_falloff: 0.1,
        base_height: 0.0,
        start: 1.0,
        color: [0.8, 0.85, 0.9],
        inscatter: 0.3,
    });
    b.set_tone(Tone::default());
    b.set_camera(Camera {
        eye: [0.0, 1.0, 3.0],
        target: [0.0, 0.0, -2.0],
        ..Camera::default()
    });
    Scene {
        floor,
        wall,
        prop,
        skinned,
        glow,
        quad_mesh,
    }
}

fn engine(gpu: &GpuContext, msaa: u32) -> Baseline {
    let opts = BaselineOptions {
        msaa,
        auto_scale: false,
        ..BaselineOptions::default()
    };
    Baseline::new(gpu, FORMAT, true, opts).expect("baseline")
}

/// Renders the reference views: (name, pixels). Deterministic (no particles, fixed clock).
fn reference_views(gpu: &GpuContext) -> Vec<(String, Vec<u8>)> {
    let mut out = Vec::new();
    for msaa in [1, 4] {
        let mut b = engine(gpu, msaa);
        scene(gpu, &mut b);
        let t = target(gpu);
        frame(gpu, &mut b, &t, 0.0);
        out.push((format!("scene_msaa{msaa}"), frame(gpu, &mut b, &t, 16.0)));
        b.set_tone(Tone {
            mapper: 1,
            exposure_ev: 0.5,
            look: 0,
            dither: false,
        });
        b.set_render_scale(0.5);
        out.push((format!("aces_half_msaa{msaa}"), frame(gpu, &mut b, &t, 32.0)));
        b.set_sky(false);
        b.set_background([0.1, 0.2, 0.3]);
        b.set_render_scale(1.0);
        out.push((format!("flat_msaa{msaa}"), frame(gpu, &mut b, &t, 48.0)));
        assert_eq!(b.stats().gpu_errors, 0, "{:?}", b.first_error());
    }
    out
}

/// With `RAA_BASELINE_REF_DUMP=<dir>` the reference views are written there; with `RAA_BASELINE_REF=<dir>` they are
/// compared with the files there (a render of the renderer before configs existed). Without either: skipped.
#[test]
fn default_config_reference_views() {
    let name = "default_config_reference_views";
    let dump = std::env::var("RAA_BASELINE_REF_DUMP").ok();
    let refdir = std::env::var("RAA_BASELINE_REF").ok();
    if dump.is_none() && refdir.is_none() {
        return;
    }
    let Some(gpu) = webgl2_gpu() else {
        skip(name, "no adapter accepted the WebGL2 limits");
        return;
    };
    let views = reference_views(&gpu);
    if let Some(dir) = dump {
        std::fs::create_dir_all(&dir).unwrap();
        for (n, img) in &views {
            std::fs::write(format!("{dir}/{n}.rgba"), img).unwrap();
        }
    }
    if let Some(dir) = refdir {
        for (n, img) in &views {
            let want = std::fs::read(format!("{dir}/{n}.rgba")).expect("reference file");
            assert_eq!(want.len(), img.len(), "{n}");
            let diff = want.iter().zip(img).filter(|(a, b)| a != b).count();
            assert_eq!(diff, 0, "{n}: {diff} bytes differ from the reference");
        }
    }
}

fn configured(gpu: &GpuContext, cfg: &BaselineConfig) -> (Vec<u8>, raa_baseline::BaselineStats) {
    let mut b = engine(gpu, 4);
    scene(gpu, &mut b);
    let applied = b.set_config(gpu, cfg);
    assert!(applied.needs_new_engine.is_empty(), "{applied:?}");
    let t = target(gpu);
    frame(gpu, &mut b, &t, 0.0);
    let img = frame(gpu, &mut b, &t, 16.0);
    let stats = b.stats();
    assert_eq!(stats.gpu_errors, 0, "{:?}", b.first_error());
    assert_eq!(stats.failed_functions, 0, "{:?}", b.first_error());
    (img, stats)
}

/// With `RAA_BASELINE_CASES=<dir>` the case images are written there (RGBA8, W x H) for a look.
fn dump(name: &str, img: &[u8]) {
    if let Ok(dir) = std::env::var("RAA_BASELINE_CASES") {
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(format!("{dir}/{}.rgba", name.replace([' ', ','], "_")), img).unwrap();
    }
}

fn lit(img: &[u8]) -> bool {
    img.chunks(4).filter(|p| p[0] > 8 || p[1] > 8 || p[2] > 8).count() > img.len() / 8
}

#[test]
fn default_config_at_run_time_draws_what_creation_draws() {
    let name = "default_config_at_run_time_draws_what_creation_draws";
    let Some(gpu) = webgl2_gpu() else {
        skip(name, "no adapter accepted the WebGL2 limits");
        return;
    };
    let t = target(&gpu);
    let mut a = engine(&gpu, 4);
    scene(&gpu, &mut a);
    frame(&gpu, &mut a, &t, 0.0);
    let fresh = frame(&gpu, &mut a, &t, 16.0);
    assert!(lit(&fresh));
    // A different configuration (MSAA 1, post chain, cascades, flat ambient...) then the default again.
    let mut b = engine(&gpu, 4);
    scene(&gpu, &mut b);
    let mut want = BaselineConfig::default();
    want.governor.auto = false;
    assert_eq!(b.config(), want, "the configuration of the creation options");
    assert_eq!(b.creation_config(), want);
    let mut other = BaselineConfig::default();
    other.forward.msaa = 1;
    other.forward.lights_per_cluster = 4;
    other.sun_shadow.cascades = 2;
    other.sun_shadow.size = 1024;
    other.spot_shadow.enabled = true;
    other.ambient.mode = AmbientMode::Flat;
    other.bloom = Some(BloomCfg::default());
    other.fxaa = Some(FxaaCfg::default());
    let applied = b.set_config(&gpu, &other);
    assert!(applied.rebuilt >= 4, "{applied:?}");
    frame(&gpu, &mut b, &t, 0.0);
    let changed = frame(&gpu, &mut b, &t, 16.0);
    assert!(differing(&fresh, &changed) > 100);
    let applied = b.set_config(&gpu, &b.creation_config());
    assert!(applied.needs_new_engine.is_empty(), "{applied:?}");
    frame(&gpu, &mut b, &t, 32.0);
    let back = frame(&gpu, &mut b, &t, 48.0);
    assert_eq!(b.stats().gpu_errors, 0, "{:?}", b.first_error());
    assert_eq!(b.stats().post_passes, 0);
    assert_eq!(differing(&fresh, &back), 0, "the default config draws what creation drew");
    // Creation-time fields are reported, not applied.
    let mut big = BaselineConfig::default();
    big.materials.atlas_size = 2048;
    big.materials.texture_max_side = 512;
    let applied = b.set_config(&gpu, &big);
    assert_eq!(
        applied.needs_new_engine,
        vec!["materials.atlas_size", "materials.texture_max_side"]
    );
    assert_eq!(b.config().materials.atlas_size, 4096);
}

#[test]
fn every_stock_graph_renders() {
    let name = "every_stock_graph_renders";
    let Some(gpu) = webgl2_gpu() else {
        skip(name, "no adapter accepted the WebGL2 limits");
        return;
    };
    let starters = raa_baseline::graph::starters();
    assert!(!starters.is_empty());
    for (graph_name, text) in starters {
        let doc = raa_loader::json::parse(text).expect("json");
        let g = raa_baseline::graph::load(&doc).unwrap_or_else(|e| panic!("{graph_name}: {e:?}"));
        let mut cfg = g.config;
        // The engine of this test keeps its creation atlas (a phone graph asks for a smaller one: a new engine).
        cfg.materials.atlas_size = 4096;
        cfg.materials.texture_max_side = 0;
        let (img, stats) = configured(&gpu, &cfg);
        dump(graph_name, &img);
        assert!(lit(&img), "{graph_name}: black frame");
        assert_eq!(stats.msaa, cfg.forward.msaa, "{graph_name}");
        assert_eq!(stats.fxaa, cfg.fxaa.is_some(), "{graph_name}");
        assert_eq!(stats.bloom_levels > 0, cfg.bloom.is_some(), "{graph_name}");
        assert_eq!(
            stats.shadow_cascades,
            if cfg.sun_shadow.enabled { cfg.sun_shadow.cascades } else { 0 },
            "{graph_name}"
        );
        assert_eq!(stats.spot_shadow, cfg.spot_shadow.enabled, "{graph_name}");
    }
}

#[test]
fn post_chain_renders_and_upscales() {
    let name = "post_chain_renders_and_upscales";
    let Some(gpu) = webgl2_gpu() else {
        skip(name, "no adapter accepted the WebGL2 limits");
        return;
    };
    let (plain, _) = configured(&gpu, &BaselineConfig::default());
    let mut cfg = BaselineConfig::default();
    cfg.bloom = Some(BloomCfg {
        threshold: 0.5,
        intensity: 0.6,
        levels: 4,
        radius: 1.0,
    });
    cfg.grade = Some(GradeCfg {
        saturation: 1.2,
        contrast: 1.1,
        vignette: 0.4,
        ..GradeCfg::default()
    });
    cfg.fxaa = Some(FxaaCfg {
        quality: FxaaQuality::High,
        subpixel: 0.75,
    });
    let (post, stats) = configured(&gpu, &cfg);
    dump("post", &post);
    dump("plain", &plain);
    assert!(lit(&post));
    assert_eq!((stats.bloom_levels, stats.fxaa, stats.grade), (4, true, true), "{stats:?}");
    // bright + 3 down + 3 up + composite + fxaa
    assert_eq!(stats.post_passes, 9, "{stats:?}");
    assert!(differing(&plain, &post) > 200, "the post chain changes the image");
    // The vignette darkens the corners, the bloom brightens around the emissive quad.
    let corner = |img: &[u8]| px(img, 1, 1)[1] as i32 + px(img, W - 2, 1)[1] as i32;
    assert!(corner(&post) < corner(&plain), "vignette");
    // FXAA alone, Low, and the post chain at half render scale (the last pass upscales).
    let mut fx = BaselineConfig::default();
    fx.fxaa = Some(FxaaCfg {
        quality: FxaaQuality::Low,
        subpixel: 0.5,
    });
    fx.forward.msaa = 1;
    let (aa, stats) = configured(&gpu, &fx);
    assert_eq!(stats.post_passes, 1);
    assert!(lit(&aa));
    let mut half = cfg;
    half.governor.render_scale = 0.5;
    half.governor.auto = false;
    let (img, stats) = configured(&gpu, &half);
    assert_eq!(stats.internal_size, (W / 2, H / 2));
    assert!(lit(&img));
}

#[test]
fn msaa_switches_at_run_time() {
    let name = "msaa_switches_at_run_time";
    let Some(gpu) = webgl2_gpu() else {
        skip(name, "no adapter accepted the WebGL2 limits");
        return;
    };
    let t = target(&gpu);
    let mut b = engine(&gpu, 4);
    scene(&gpu, &mut b);
    frame(&gpu, &mut b, &t, 0.0);
    let four = frame(&gpu, &mut b, &t, 16.0);
    assert_eq!(b.stats().msaa, 4);
    let mut cfg = b.config();
    cfg.forward.msaa = 1;
    assert_eq!(b.set_config(&gpu, &cfg).rebuilt, 1);
    let one = frame(&gpu, &mut b, &t, 32.0);
    assert_eq!(b.stats().msaa, 1);
    assert_eq!(b.stats().gpu_errors, 0, "{:?}", b.first_error());
    assert!(lit(&one));
    assert!(differing(&four, &one) > 0, "edges lose their antialiasing");
    cfg.forward.msaa = 4;
    b.set_config(&gpu, &cfg);
    let again = frame(&gpu, &mut b, &t, 48.0);
    assert_eq!(differing(&four, &again), 0);
}

#[test]
fn every_field_applies_without_a_gpu_error() {
    let name = "every_field_applies_without_a_gpu_error";
    let Some(gpu) = webgl2_gpu() else {
        skip(name, "no adapter accepted the WebGL2 limits");
        return;
    };
    let (base, _) = configured(&gpu, &BaselineConfig::default());
    let d = BaselineConfig::default;
    let mut cases: Vec<(&str, BaselineConfig, bool)> = Vec::new();
    let mut c = d();
    c.forward.specular = false;
    cases.push(("specular off", c, true));
    let mut c = d();
    c.materials.normal_maps = false;
    cases.push(("normal maps off", c, true));
    let mut c = d();
    c.materials.mip_bias = 3.0;
    cases.push(("mip bias", c, true));
    let mut c = d();
    c.forward.lights_per_cluster = 1;
    c.forward.max_lights = 1;
    cases.push(("one light", c, true));
    let mut c = d();
    c.sun_shadow.enabled = false;
    cases.push(("no sun shadow", c, true));
    let mut c = d();
    c.sun_shadow.cascades = 2;
    c.sun_shadow.pcf = Pcf::Low;
    cases.push(("two cascades, pcf low", c, true));
    let mut c = d();
    c.sun_shadow.pcf = Pcf::Off;
    c.sun_shadow.size = 512;
    c.sun_shadow.normal_offset = 3.0;
    cases.push(("pcf off, 512", c, true));
    let mut c = d();
    c.spot_shadow.enabled = true;
    cases.push(("spot shadow", c, true));
    let mut c = d();
    c.ambient.mode = AmbientMode::Flat;
    cases.push(("flat ambient", c, true));
    let mut c = d();
    c.ambient.mode = AmbientMode::Sky;
    c.ambient.intensity = 2.0;
    cases.push(("sky ambient", c, true));
    let mut c = d();
    c.ambient.shadowed_share = 1.0;
    c.ambient.specular = 0.0;
    cases.push(("shadowed share", c, true));
    let mut c = d();
    c.sky.mode = SkyMode::Flat;
    cases.push(("flat sky", c, true));
    let mut c = d();
    c.sky.intensity = 0.3;
    cases.push(("dim sky", c, true));
    let mut c = d();
    c.fog.enabled = false;
    cases.push(("no fog", c, true));
    let mut c = d();
    c.fog.source = LookSource::Graph;
    c.fog.fog = Fog {
        density: 0.3,
        height_falloff: 0.0,
        base_height: 0.0,
        start: 0.0,
        color: [0.5, 0.6, 0.7],
        inscatter: 0.0,
    };
    cases.push(("graph fog", c, true));
    let mut c = d();
    c.tone.source = LookSource::Graph;
    c.tone.tone = Tone {
        mapper: 1,
        exposure_ev: 1.0,
        look: 0,
        dither: true,
    };
    cases.push(("graph tone", c, true));
    let mut c = d();
    c.particles.enabled = false;
    cases.push(("no particles", c, false));
    let mut c = d();
    c.governor.render_scale = 0.5;
    c.governor.auto = false;
    cases.push(("render scale", c, true));
    let mut c = d();
    c.baked.mode = BakedMode::All;
    c.baked.probes = false;
    cases.push(("baked all without data", c, false));
    for (what, cfg, changes) in cases {
        let (img, stats) = configured(&gpu, &cfg);
        dump(what, &img);
        assert!(lit(&img), "{what}: black frame");
        let n = differing(&base, &img);
        assert_eq!(n > 0, changes, "{what}: {n} pixels differ");
        match what {
            "two cascades, pcf low" => assert_eq!(stats.shadow_cascades, 2),
            "no sun shadow" => assert_eq!((stats.shadow_cascades, stats.shadow_draws), (0, 0)),
            "spot shadow" => assert!(stats.spot_shadow && stats.spot_shadow_draws > 0, "{stats:?}"),
            "one light" => assert_eq!((stats.lights, stats.lights_per_cluster), (1, 1)),
            "render scale" => assert_eq!(stats.internal_size, (W / 2, H / 2)),
            _ => {}
        }
    }
}

/// RGBM8 of a constant linear light `l` (each channel <= 8) for `n` vertices.
fn rgbm(n: u32, l: [f32; 3]) -> Vec<u8> {
    let m = l.iter().fold(1e-6f32, |a, &b| a.max(b)) / 8.0;
    let a = (m * 255.0).ceil().clamp(1.0, 255.0);
    let scale = 8.0 * a / 255.0;
    (0..n)
        .flat_map(|_| {
            [
                (l[0] / scale * 255.0).round() as u8,
                (l[1] / scale * 255.0).round() as u8,
                (l[2] / scale * 255.0).round() as u8,
                a as u8,
            ]
        })
        .collect()
}

#[test]
fn baked_lighting_changes_its_instance() {
    let name = "baked_lighting_changes_its_instance";
    let Some(gpu) = webgl2_gpu() else {
        skip(name, "no adapter accepted the WebGL2 limits");
        return;
    };
    let t = target(&gpu);
    let mut b = engine(&gpu, 1);
    let s = scene(&gpu, &mut b);
    frame(&gpu, &mut b, &t, 0.0);
    let before = frame(&gpu, &mut b, &t, 16.0);
    let n = b.mesh_vertex_count(s.quad_mesh).expect("mesh");
    assert_eq!(n, 4);
    let e = b
        .set_baked_lighting(s.floor, Some(&[0u8; 12]), None)
        .expect_err("wrong length");
    assert!(format!("{e:?}").contains("api.invalid_argument"), "{e:?}");
    // A strong red indirect light on the floor (mode indirect: the default config).
    b.set_baked_lighting(s.floor, Some(&rgbm(n, [3.0, 0.0, 0.0])), None)
        .unwrap();
    let red = frame(&gpu, &mut b, &t, 32.0);
    dump("baked_red", &red);
    assert_eq!(b.stats().gpu_errors, 0, "{:?}", b.first_error());
    assert_eq!(b.stats().baked_instances, 1);
    let floor = |img: &[u8]| px(img, W / 2, H - 3);
    assert!(
        floor(&red)[0] > floor(&before)[0] + 10 && floor(&red)[1] <= floor(&before)[1] + 2,
        "the floor turns red: {:?} -> {:?}",
        floor(&before),
        floor(&red)
    );
    let top = |img: &[u8]| px(img, W / 2, 2);
    assert_eq!(top(&before), top(&red), "the sky is not baked");
    // Mode all with a dark direct light: no dynamic sun on the floor.
    let mut cfg = b.config();
    cfg.baked.mode = BakedMode::All;
    b.set_config(&gpu, &cfg);
    b.set_baked_lighting(s.floor, Some(&rgbm(n, [0.0, 0.0, 0.0])), Some(&rgbm(n, [0.0, 0.0, 0.0])))
        .unwrap();
    let dark = frame(&gpu, &mut b, &t, 48.0);
    assert!(
        u32::from(floor(&dark)[0]) + u32::from(floor(&dark)[1]) < u32::from(floor(&before)[0]) / 2,
        "baked all replaces the sun and lights: {:?} -> {:?}",
        floor(&before),
        floor(&dark)
    );
    // Mode off: the baked data is ignored; cleared data draws as before.
    cfg.baked.mode = BakedMode::Off;
    b.set_config(&gpu, &cfg);
    let off = frame(&gpu, &mut b, &t, 64.0);
    assert_eq!(b.stats().baked_instances, 0);
    assert_eq!(differing(&before, &off), 0);
    b.set_baked_lighting(s.floor, None, None).unwrap();
    cfg.baked.mode = BakedMode::Indirect;
    b.set_config(&gpu, &cfg);
    let cleared = frame(&gpu, &mut b, &t, 80.0);
    assert_eq!(differing(&before, &cleared), 0);
    assert_eq!(b.stats().gpu_errors, 0, "{:?}", b.first_error());
}

#[test]
fn probes_light_dynamic_instances() {
    let name = "probes_light_dynamic_instances";
    let Some(gpu) = webgl2_gpu() else {
        skip(name, "no adapter accepted the WebGL2 limits");
        return;
    };
    let t = target(&gpu);
    let mut b = engine(&gpu, 1);
    let s = scene(&gpu, &mut b);
    frame(&gpu, &mut b, &t, 0.0);
    let before = frame(&gpu, &mut b, &t, 16.0);
    // A baked floor keeps its baked light; everything else reads a green ambient cube.
    b.set_baked_lighting(s.floor, Some(&rgbm(4, [0.2, 0.2, 0.2])), None)
        .unwrap();
    let cube: Vec<f32> = (0..6).flat_map(|_| [0.0, 2.0, 0.0]).collect();
    assert!(b
        .set_baked_probes(Some(BakedProbes {
            origin: [0.0; 3],
            spacing: [1.0; 3],
            dims: [2, 1, 1],
            cubes: vec![0.0; 5],
        }))
        .is_err());
    b.set_baked_probes(Some(BakedProbes {
        origin: [-4.0, -2.0, -6.0],
        spacing: [8.0, 4.0, 8.0],
        dims: [2, 2, 2],
        cubes: cube.repeat(8),
    }))
    .unwrap();
    frame(&gpu, &mut b, &t, 32.0);
    let green = frame(&gpu, &mut b, &t, 48.0);
    dump("probes_green", &green);
    let stats = b.stats();
    assert_eq!(stats.gpu_errors, 0, "{:?}", b.first_error());
    assert_eq!((stats.baked_instances, stats.probe_instances), (1, 4), "{stats:?}");
    let g = |img: &[u8]| img.chunks(4).map(|p| i64::from(p[1]) - i64::from(p[0])).sum::<i64>();
    assert!(g(&green) > g(&before) + 2000, "the dynamic instances turn green");
    // Probes off in the config: back to the hemisphere on the dynamic instances.
    let mut cfg = b.config();
    cfg.baked.probes = false;
    b.set_config(&gpu, &cfg);
    frame(&gpu, &mut b, &t, 64.0);
    assert_eq!(b.stats().probe_instances, 0);
    b.set_baked_probes(None).unwrap();
}


/// A floor and a slab 1 m above it, west of the origin, seen from above and south; returns the engine, the slab
/// instance and the target.
fn slab_scene(gpu: &GpuContext) -> (Baseline, u32, Target) {
    let mut b = engine(gpu, 1);
    let plain = b.add_material(gpu, &SurfaceMaterial::default());
    let quad_mesh = b.add_mesh(gpu, &quad(), None).expect("mesh");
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
    b.set_tone(Tone::default());
    b.set_camera(Camera {
        eye: [0.0, 6.0, 3.0],
        target: [0.0, 0.0, 0.0],
        ..Camera::default()
    });
    (b, occluder, target(gpu))
}

fn centre(img: &[u8]) -> u32 {
    let p = px(img, W / 2, H / 2);
    u32::from(p[0]) + u32::from(p[1]) + u32::from(p[2])
}

#[test]
fn sun_and_spot_shadows_cast_in_every_mode() {
    let name = "sun_and_spot_shadows_cast_in_every_mode";
    let Some(gpu) = webgl2_gpu() else {
        skip(name, "no adapter accepted the WebGL2 limits");
        return;
    };
    // The sun travels east and down: the slab's shadow falls on the origin.
    for cascades in [1, 2] {
        for pcf in [Pcf::Off, Pcf::Low, Pcf::Medium] {
            let (mut b, occluder, t) = slab_scene(&gpu);
            b.set_sun([1.0, -1.0, 0.0], [1.0; 3], 3.0);
            let mut cfg = b.config();
            cfg.sun_shadow.cascades = cascades;
            cfg.sun_shadow.pcf = pcf;
            b.set_config(&gpu, &cfg);
            let shadowed = frame(&gpu, &mut b, &t, 16.0);
            assert_eq!(b.stats().shadow_cascades, cascades);
            b.set_visible(occluder, false).unwrap();
            let lit = frame(&gpu, &mut b, &t, 32.0);
            assert_eq!(b.stats().gpu_errors, 0, "{:?}", b.first_error());
            assert!(
                centre(&lit) > centre(&shadowed) * 2 + 30,
                "cascades {cascades} {pcf:?}: lit {} shadowed {}",
                centre(&lit),
                centre(&shadowed)
            );
        }
    }
    // A spot straight above the slab, no sun: its map shadows the origin only when the spot shadow is on.
    for (enabled, flagged) in [(false, true), (true, true), (true, false)] {
        let (mut b, occluder, t) = slab_scene(&gpu);
        b.set_sun([1.0, -1.0, 0.0], [1.0; 3], 0.0);
        b.lights_mut()
            .add(LocalLight {
                kind: LocalLightKind::Spot,
                position: [-2.0, 3.0, 0.0],
                direction: [2.0, -3.0, 0.0],
                color: [1.0; 3],
                intensity: 60.0,
                range: 10.0,
                angle_deg: 50.0,
                shadows: flagged,
                ..LocalLight::default()
            })
            .unwrap();
        let mut cfg = b.config();
        cfg.spot_shadow.enabled = enabled;
        b.set_config(&gpu, &cfg);
        let with_slab = frame(&gpu, &mut b, &t, 16.0);
        assert_eq!(b.stats().spot_shadow, enabled);
        b.set_visible(occluder, false).unwrap();
        let without = frame(&gpu, &mut b, &t, 32.0);
        assert_eq!(b.stats().gpu_errors, 0, "{:?}", b.first_error());
        if enabled {
            assert!(
                centre(&without) > centre(&with_slab) * 2 + 30,
                "spot shadow (flag {flagged}): lit {} shadowed {}",
                centre(&without),
                centre(&with_slab)
            );
        } else {
            assert!(
                centre(&without).abs_diff(centre(&with_slab)) <= 3,
                "no spot shadow: {} vs {}",
                centre(&without),
                centre(&with_slab)
            );
        }
    }
}
