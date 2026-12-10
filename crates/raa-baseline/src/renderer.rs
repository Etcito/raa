//! The baseline renderer: scene state (meshes, materials, nodes, instances, lights, emitters) and
//! the one forward pass that draws it under WebGL2 limits. See the crate docs.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use raa_core::{GpuContext, RaaError};
use raa_lit::{
    FLAG_DOUBLE_SIDED, FLAG_NO_SHADOW, FLAG_SHADOW_ONLY, FLAG_TRANSMISSIVE, FLAG_TRANSPARENT,
    FLAG_UNLIT, LightHandle, LocalLightKind, LocalLights, SurfaceMaterial,
};
use raa_math::{Mat4, Quat, Vec3};
use raa_mesh::AttributedMesh;
use raa_particles::EmitterDesc;
use raa_shader::{MaterialFnId, MaterialFnRegistry};

use crate::atlas::Atlas;
use crate::clusters::{self, ClusterDims, ClusterLight, ClusterView};
use crate::particles::{ParticleGpu, Particles};
use crate::shader;

const DATA_WIDTH: u32 = 2048;
const INSTANCE_TEXELS: u32 = 16;
const FRAME_BYTES: u64 = 592;
const LIGHT_BYTES: usize = 64;
const MAX_LIGHTS: usize = 256;
const MATERIAL_BYTES: u64 = 272;
const MATERIAL_DATA_RESERVED: usize = 4;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth24Plus;
const SHADOW_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// Depth the sun's map reaches behind the shaded volume (casters between the sun and the view).
const SHADOW_BACK_M: f32 = 120.0;

fn err(code: &'static str, message: impl Into<String>) -> RaaError {
    RaaError::FrameGraph {
        code,
        message: message.into(),
    }
}

fn unknown(what: &str, handle: u32) -> RaaError {
    err(
        "api.unknown_handle",
        format!("unknown {what} handle {handle}"),
    )
}

/// Creation options.
#[derive(Clone, Copy, Debug)]
pub struct BaselineOptions {
    /// MSAA samples: 1 or 4 (4 falls back to 1 when the format cannot multisample).
    pub msaa: u32,
    /// Atlas side in texels (clamped to the device's 2D limit).
    pub atlas_size: u32,
    /// Light indices per cluster, the cap of the shading loop.
    pub lights_per_cluster: u32,
    /// Live particles in all.
    pub max_particles: u32,
    /// Adapts the render scale (and the light cap) to the frame interval.
    pub auto_scale: bool,
    /// Frame interval the governor keeps under (ms).
    pub frame_budget_ms: f32,
    /// Lowest automatic render scale.
    pub min_scale: f32,
    /// The sun's shadow map side in texels (0 = no sun shadow).
    pub shadow_size: u32,
    /// How far from the camera the sun's shadow reaches (m).
    pub shadow_distance: f32,
    /// Material textures are halved until their longest side is at most this (0 = no cap): a small atlas (phones)
    /// then holds every texture of a level at an even resolution instead of the first ones full size and the rest refused.
    pub texture_max_side: u32,
}

impl Default for BaselineOptions {
    fn default() -> Self {
        BaselineOptions {
            msaa: 4,
            atlas_size: 4096,
            lights_per_cluster: 12,
            max_particles: 4096,
            auto_scale: true,
            frame_budget_ms: 30.0,
            min_scale: 0.5,
            shadow_size: 2048,
            shadow_distance: 45.0,
            texture_max_side: 0,
        }
    }
}

/// Counters of the last prepared frame.
#[derive(Clone, Copy, Debug, Default)]
pub struct BaselineStats {
    /// Draw calls of the sun's shadow pass (0 = no shadow this frame).
    pub shadow_draws: u32,
    pub draw_calls: u32,
    pub triangles: u64,
    pub instances: u32,
    pub instances_total: u32,
    pub lights: u32,
    pub light_refs: u32,
    pub particles: u32,
    pub render_scale: f32,
    pub scale_ceiling: f32,
    pub internal_size: (u32, u32),
    pub msaa: u32,
    pub lights_per_cluster: u32,
    pub frame_ms: f32,
    pub pipelines: u32,
    pub failed_functions: u32,
    pub gpu_errors: u32,
    pub atlas_bytes: u64,
    pub textures_halved: u32,
}

/// A tone mapping as the baseline shades it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tone {
    /// 0 agx, 1 aces, 2 linear.
    pub mapper: u32,
    pub exposure_ev: f32,
    /// 0 none, 1 punchy, 2 golden.
    pub look: u32,
    pub dither: bool,
}

impl Default for Tone {
    fn default() -> Self {
        Tone {
            mapper: 0,
            exposure_ev: 0.0,
            look: 0,
            dither: true,
        }
    }
}

/// Height fog.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Fog {
    pub density: f32,
    pub height_falloff: f32,
    pub base_height: f32,
    pub start: f32,
    pub color: [f32; 3],
    pub inscatter: f32,
}

/// The camera.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub eye: [f32; 3],
    pub target: [f32; 3],
    pub up: [f32; 3],
    pub fov_y_deg: f32,
    pub near: f32,
    pub far: f32,
    /// Orthographic height in metres (None = perspective).
    pub ortho_height: Option<f32>,
}

impl Default for Camera {
    fn default() -> Self {
        Camera {
            eye: [0.0, 2.0, 6.0],
            target: [0.0; 3],
            up: [0.0, 1.0, 0.0],
            fov_y_deg: 60.0,
            near: 0.1,
            far: 200.0,
            ortho_height: None,
        }
    }
}

struct SubMesh {
    first: u32,
    count: u32,
    material: Option<u32>,
}

struct Mesh {
    vertices: wgpu::Buffer,
    colors: wgpu::Buffer,
    skin: Option<wgpu::Buffer>,
    indices: wgpu::Buffer,
    subs: Vec<SubMesh>,
    /// The sub-mesh with the most indices (single-material mode).
    largest: usize,
    center: [f32; 3],
    radius: f32,
    joints: u32,
}

#[derive(Clone)]
struct Material {
    record: [u8; 256],
    function: u32,
    transparent: bool,
    double_sided: bool,
    hidden: bool,
    tint_graph: bool,
    no_shadow: bool,
}

struct Node {
    parent: Option<u32>,
    local: Mat4,
    world: Mat4,
    dirty: bool,
    instances: Vec<u32>,
    children: Vec<u32>,
}

struct Instance {
    node: u32,
    mesh: u32,
    material: Option<u32>,
    object_material: Option<u32>,
    single: Option<bool>,
    visible: bool,
    tint: [f32; 4],
    tint_set: bool,
    params: [[f32; 4]; 4],
    palette: Option<(u32, u32)>,
}

/// A grow-only data texture of `DATA_WIDTH` texels per row with a CPU mirror (texels as `T`).
struct DataTex<T: Copy + Default> {
    label: &'static str,
    format: wgpu::TextureFormat,
    texel_bytes: u32,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    rows: u32,
    data: Vec<T>,
    dirty: Option<(u32, u32)>,
}

impl<T: Copy + Default> DataTex<T> {
    fn new(
        device: &wgpu::Device,
        label: &'static str,
        format: wgpu::TextureFormat,
        texel_bytes: u32,
    ) -> Self {
        let (texture, view) = Self::create(device, label, format, 1);
        DataTex {
            label,
            format,
            texel_bytes,
            texture,
            view,
            rows: 1,
            data: vec![T::default(); DATA_WIDTH as usize],
            dirty: Some((0, 1)),
        }
    }

    fn create(
        device: &wgpu::Device,
        label: &str,
        format: wgpu::TextureFormat,
        rows: u32,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: DATA_WIDTH,
                height: rows,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        (texture, view)
    }

    /// Makes room for `texels`; the CPU mirror grows at once, the texture at the next upload.
    fn reserve(&mut self, texels: usize) {
        if texels > self.data.len() {
            let rows = texels.div_ceil(DATA_WIDTH as usize);
            self.data.resize(rows * DATA_WIDTH as usize, T::default());
        }
    }

    fn mark(&mut self, first: usize, count: usize) {
        if count == 0 {
            return;
        }
        let r0 = (first / DATA_WIDTH as usize) as u32;
        let r1 = (first + count).div_ceil(DATA_WIDTH as usize) as u32;
        self.dirty = Some(match self.dirty {
            Some((a, b)) => (a.min(r0), b.max(r1)),
            None => (r0, r1),
        });
    }

    /// Uploads the dirty rows; returns whether the texture was recreated.
    fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bytes: impl Fn(&[T]) -> Vec<u8>,
    ) -> bool {
        let rows = (self.data.len() / DATA_WIDTH as usize) as u32;
        let mut created = false;
        if rows > self.rows {
            let grown = rows
                .max(self.rows * 2)
                .min(device.limits().max_texture_dimension_2d);
            let (t, v) = Self::create(device, self.label, self.format, grown.max(rows));
            self.texture = t;
            self.view = v;
            self.rows = grown.max(rows);
            self.dirty = Some((0, rows));
            created = true;
        }
        if let Some((r0, r1)) = self.dirty.take() {
            let r1 = r1.min(rows);
            if r1 > r0 {
                let a = r0 as usize * DATA_WIDTH as usize;
                let b = r1 as usize * DATA_WIDTH as usize;
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &self.texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d { x: 0, y: r0, z: 0 },
                        aspect: wgpu::TextureAspect::All,
                    },
                    &bytes(&self.data[a..b]),
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(DATA_WIDTH * self.texel_bytes),
                        rows_per_image: Some(r1 - r0),
                    },
                    wgpu::Extent3d {
                        width: DATA_WIDTH,
                        height: r1 - r0,
                        depth_or_array_layers: 1,
                    },
                );
            }
        }
        created
    }
}

fn f32x4_bytes(texels: &[[f32; 4]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(texels.len() * 16);
    for t in texels {
        for x in t {
            out.extend_from_slice(&x.to_le_bytes());
        }
    }
    out
}

fn u32_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
struct PipelineKey {
    transparent: bool,
    function: u32,
    skinned: bool,
    double_sided: bool,
}

struct Targets {
    size: (u32, u32),
    depth: wgpu::TextureView,
    msaa: Option<wgpu::TextureView>,
    scaled: Option<wgpu::TextureView>,
}

#[derive(Clone, Copy)]
struct DrawItem {
    key: PipelineKey,
    mesh: u32,
    sub: u32,
    material: u32,
    slot: u32,
    depth: f32,
}

struct Batch {
    key: PipelineKey,
    mesh: u32,
    sub: u32,
    material: u32,
    first: u32,
    count: u32,
}

/// Scene and GPU state of the baseline path.
pub struct Baseline {
    opts: BaselineOptions,
    surface_format: wgpu::TextureFormat,
    surface_srgb: bool,
    samples: u32,
    // ---- scene
    fns: MaterialFnRegistry,
    composer: raa_shader::Composer,
    fn_wgsl: HashMap<u32, String>,
    failed_fns: HashSet<u32>,
    meshes: Vec<Option<Mesh>>,
    materials: Vec<Option<Material>>,
    default_material: Material,
    nodes: Vec<Option<Node>>,
    instances: Vec<Option<Instance>>,
    single_material: bool,
    lights: LocalLights,
    attached: HashSet<u32>,
    sun: ([f32; 3], [f32; 3], f32),
    ambient: ([f32; 3], f32),
    environment: (f32, f32),
    fog: Fog,
    tone: Tone,
    background: [f32; 3],
    sky: bool,
    camera: Camera,
    particles: Particles,
    material_words: Vec<u32>,
    material_blocks: HashMap<u32, usize>,
    palette_top: u32,
    // ---- governor
    scale_ceiling: f32,
    scale: f32,
    cap: u32,
    frame_ema: f32,
    window_ms: f32,
    calm_windows: u32,
    // ---- gpu
    gpu_errors: Arc<Mutex<(u32, String)>>,
    frame_ubo: wgpu::Buffer,
    lights_ubo: wgpu::Buffer,
    material_ubo: wgpu::Buffer,
    material_stride: u64,
    material_capacity: u64,
    materials_dirty: bool,
    instance_tex: DataTex<[f32; 4]>,
    palette_tex: DataTex<[f32; 4]>,
    words_tex: DataTex<u32>,
    cluster_tex: wgpu::Texture,
    cluster_view: wgpu::TextureView,
    cluster_dims: ClusterDims,
    cluster_scratch: Vec<u32>,
    atlas: Atlas,
    sampler: wgpu::Sampler,
    group0_layout: wgpu::BindGroupLayout,
    group1_layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    group0: Option<wgpu::BindGroup>,
    group1: Option<wgpu::BindGroup>,
    modules: HashMap<u32, Option<wgpu::ShaderModule>>,
    pipelines: HashMap<PipelineKey, wgpu::RenderPipeline>,
    sky_pipeline: wgpu::RenderPipeline,
    shadow_map: Option<wgpu::TextureView>,
    shadow_dummy: wgpu::TextureView,
    shadow_sampler: wgpu::Sampler,
    group0_shadow: Option<wgpu::BindGroup>,
    shadow_pipelines: HashMap<bool, wgpu::RenderPipeline>,
    shadow_batches: Vec<Batch>,
    shadow_on: bool,
    particle_alpha: wgpu::RenderPipeline,
    particle_add: wgpu::RenderPipeline,
    slot_buffer: wgpu::Buffer,
    slot_capacity: u64,
    particle_buffer: wgpu::Buffer,
    particle_capacity: u64,
    targets: Option<Targets>,
    blitter: wgpu::util::TextureBlitter,
    // ---- per frame
    items: Vec<DrawItem>,
    batches: Vec<Batch>,
    transparent_from: usize,
    slots: Vec<u32>,
    particle_bytes: Vec<u8>,
    particle_alpha_count: u32,
    particle_add_count: u32,
    stats: BaselineStats,
    last_now: Option<f64>,
    time_s: f32,
}

fn tex_entry(binding: u32, sample: wgpu::TextureSampleType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: sample,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn ubo_entry(binding: u32, dynamic: bool, size: u64) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: dynamic,
            min_binding_size: wgpu::BufferSize::new(size),
        },
        count: None,
    }
}

fn uniform_buffer(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn vertex_buffer(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16),
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn cluster_texture(
    device: &wgpu::Device,
    dims: &ClusterDims,
) -> (wgpu::Texture, wgpu::TextureView) {
    let t = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("raa.baseline.clusters"),
        size: wgpu::Extent3d {
            width: dims.width(),
            height: dims.height(),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Uint,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let v = t.create_view(&Default::default());
    (t, v)
}

fn checked_module(
    device: &wgpu::Device,
    label: &str,
    src: &str,
) -> Result<wgpu::ShaderModule, String> {
    shader::validate(src)?;
    Ok(device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(src.into()),
    }))
}

fn blend_alpha() -> wgpu::BlendState {
    wgpu::BlendState::ALPHA_BLENDING
}

fn blend_add() -> wgpu::BlendState {
    wgpu::BlendState {
        color: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        },
        alpha: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::Zero,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        },
    }
}

/// The world transform's affine rows.
fn rows(m: &Mat4) -> [[f32; 4]; 3] {
    let c = &m.cols;
    [0, 1, 2].map(|r| [c[0][r], c[1][r], c[2][r], c[3][r]])
}

fn max_scale(m: &Mat4) -> f32 {
    let c = &m.cols;
    (0..3)
        .map(|i| (c[i][0] * c[i][0] + c[i][1] * c[i][1] + c[i][2] * c[i][2]).sqrt())
        .fold(0.0, f32::max)
}

fn ortho_rh_zo(half_w: f32, half_h: f32, near: f32, far: f32) -> Mat4 {
    let r = 1.0 / (near - far);
    Mat4 {
        cols: [
            [1.0 / half_w, 0.0, 0.0, 0.0],
            [0.0, 1.0 / half_h, 0.0, 0.0],
            [0.0, 0.0, r, 0.0],
            [0.0, 0.0, near * r, 1.0],
        ],
    }
}

fn luma(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

impl Baseline {
    /// Creates the GPU objects. `surface_srgb`: the hardware encodes, so the shaders do not.
    pub fn new(
        gpu: &GpuContext,
        surface_format: wgpu::TextureFormat,
        surface_srgb: bool,
        opts: BaselineOptions,
    ) -> Result<Baseline, RaaError> {
        let device = gpu.device();
        let gpu_errors = Arc::new(Mutex::new((0u32, String::new())));
        {
            let sink = gpu_errors.clone();
            device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| {
                if let Ok(mut s) = sink.lock() {
                    s.0 += 1;
                    if s.1.is_empty() {
                        s.1 = e.to_string();
                    }
                }
            }));
        }
        let mut fns = MaterialFnRegistry::new();
        raa_matfn::register_builtins(&mut fns)
            .map_err(|e| err("material.fn_invalid", e.message))?;
        let limits = device.limits();
        let align = u64::from(limits.min_uniform_buffer_offset_alignment).max(16);
        let material_stride = MATERIAL_BYTES.div_ceil(align) * align;
        let samples = if opts.msaa >= 4
            && gpu
                .adapter()
                .get_texture_format_features(surface_format)
                .flags
                .sample_count_supported(4)
        {
            4
        } else {
            1
        };
        let group0_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("raa.baseline.frame"),
            entries: &[
                ubo_entry(0, false, FRAME_BYTES),
                ubo_entry(1, false, (MAX_LIGHTS * LIGHT_BYTES) as u64),
                tex_entry(2, wgpu::TextureSampleType::Uint),
                tex_entry(3, wgpu::TextureSampleType::Float { filterable: false }),
                tex_entry(4, wgpu::TextureSampleType::Float { filterable: false }),
                tex_entry(5, wgpu::TextureSampleType::Uint),
                tex_entry(6, wgpu::TextureSampleType::Float { filterable: true }),
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                tex_entry(8, wgpu::TextureSampleType::Float { filterable: false }),
                tex_entry(9, wgpu::TextureSampleType::Depth),
                wgpu::BindGroupLayoutEntry {
                    binding: 10,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });
        let group1_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("raa.baseline.material"),
            entries: &[ubo_entry(0, true, MATERIAL_BYTES)],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("raa.baseline"),
            bind_group_layouts: &[Some(&group0_layout), Some(&group1_layout)],
            immediate_size: 0,
        });
        let cluster_dims = ClusterDims {
            columns: 16,
            rows: 9,
            slices: 16,
            cap: opts.lights_per_cluster.clamp(1, 32),
        };
        let (cluster_tex, cluster_view) = cluster_texture(device, &cluster_dims);
        let atlas_size = opts
            .atlas_size
            .clamp(256, limits.max_texture_dimension_2d.max(256));
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("raa.baseline.texture_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let color_target = |blend| {
            Some(wgpu::ColorTargetState {
                format: surface_format,
                blend,
                write_mask: wgpu::ColorWrites::ALL,
            })
        };
        let multisample = wgpu::MultisampleState {
            count: samples,
            ..Default::default()
        };
        let depth_texture = |size: u32, label: &str| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width: size,
                        height: size,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: SHADOW_FORMAT,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&wgpu::TextureViewDescriptor::default())
        };
        let shadow_size = opts.shadow_size.min(limits.max_texture_dimension_2d);
        let shadow_map =
            (shadow_size >= 256).then(|| depth_texture(shadow_size, "raa.baseline.shadow_map"));
        let shadow_dummy = depth_texture(1, "raa.baseline.shadow_placeholder");
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("raa.baseline.shadow_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let sky_src = shader::sky_module();
        let sky_module = checked_module(device, "raa.baseline.sky", &sky_src)
            .map_err(|e| err("baseline.shader", format!("sky: {e}")))?;
        let sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("raa.baseline.sky"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &sky_module,
                entry_point: Some("vs_sky"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample,
            fragment: Some(wgpu::FragmentState {
                module: &sky_module,
                entry_point: Some("fs_sky"),
                compilation_options: Default::default(),
                targets: &[color_target(None)],
            }),
            multiview_mask: None,
            cache: None,
        });
        let particle_src = shader::particle_module();
        let particle_module = checked_module(device, "raa.baseline.particles", &particle_src)
            .map_err(|e| err("baseline.shader", format!("particles: {e}")))?;
        let particle_layout = wgpu::VertexBufferLayout {
            array_stride: 64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4, 2 => Float32x4, 3 => Float32x4],
        };
        let particle_pipeline = |entry: &str, blend| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &particle_module,
                    entry_point: Some("vs_particle"),
                    compilation_options: Default::default(),
                    buffers: &[Some(particle_layout.clone())],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample,
                fragment: Some(wgpu::FragmentState {
                    module: &particle_module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets: &[color_target(Some(blend))],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let particle_alpha = particle_pipeline("fs_particle_alpha", blend_alpha());
        let particle_add = particle_pipeline("fs_particle_add", blend_add());
        let mut default_record = Vec::with_capacity(256);
        SurfaceMaterial::default().write_gpu(&mut default_record);
        let mut record = [0u8; 256];
        record.copy_from_slice(&default_record[..256]);
        let blitter = wgpu::util::TextureBlitterBuilder::new(device, surface_format)
            .sample_type(wgpu::FilterMode::Linear)
            .build();
        let mut b = Baseline {
            opts,
            surface_format,
            surface_srgb,
            samples,
            fns,
            composer: raa_lit::default_composer(),
            fn_wgsl: HashMap::new(),
            failed_fns: HashSet::new(),
            meshes: Vec::new(),
            materials: Vec::new(),
            default_material: Material {
                record,
                function: MaterialFnId::STANDARD.0,
                transparent: false,
                double_sided: false,
                hidden: false,
                tint_graph: false,
                no_shadow: false,
            },
            nodes: Vec::new(),
            instances: Vec::new(),
            single_material: false,
            lights: LocalLights::new(),
            attached: HashSet::new(),
            sun: ([0.0, -1.0, 0.0], [1.0; 3], 0.0),
            ambient: ([1.0; 3], 0.0),
            environment: (1.0, 1.0),
            fog: Fog::default(),
            tone: Tone::default(),
            background: [0.0; 3],
            sky: false,
            camera: Camera::default(),
            particles: Particles::default(),
            material_words: vec![0; MATERIAL_DATA_RESERVED],
            material_blocks: HashMap::new(),
            palette_top: 0,
            scale_ceiling: 1.0,
            scale: 1.0,
            cap: cluster_dims.cap,
            frame_ema: 16.7,
            window_ms: 0.0,
            calm_windows: 0,
            gpu_errors,
            frame_ubo: uniform_buffer(device, "raa.baseline.frame", FRAME_BYTES),
            lights_ubo: uniform_buffer(
                device,
                "raa.baseline.lights",
                (MAX_LIGHTS * LIGHT_BYTES) as u64,
            ),
            material_ubo: uniform_buffer(device, "raa.baseline.materials", material_stride * 64),
            material_stride,
            material_capacity: 64,
            materials_dirty: true,
            instance_tex: DataTex::new(
                device,
                "raa.baseline.instances",
                wgpu::TextureFormat::Rgba32Float,
                16,
            ),
            palette_tex: DataTex::new(
                device,
                "raa.baseline.palette",
                wgpu::TextureFormat::Rgba32Float,
                16,
            ),
            words_tex: DataTex::new(
                device,
                "raa.baseline.material_data",
                wgpu::TextureFormat::R32Uint,
                4,
            ),
            cluster_tex,
            cluster_view,
            cluster_dims,
            cluster_scratch: Vec::new(),
            atlas: Atlas::new(device, atlas_size),
            sampler,
            group0_layout,
            group1_layout,
            pipeline_layout,
            group0: None,
            group1: None,
            modules: HashMap::new(),
            pipelines: HashMap::new(),
            sky_pipeline,
            shadow_map,
            shadow_dummy,
            shadow_sampler,
            group0_shadow: None,
            shadow_pipelines: HashMap::new(),
            shadow_batches: Vec::new(),
            shadow_on: false,
            particle_alpha,
            particle_add,
            slot_buffer: vertex_buffer(device, "raa.baseline.slots", 4096 * 4),
            slot_capacity: 4096,
            particle_buffer: vertex_buffer(device, "raa.baseline.particles", 1024 * 64),
            particle_capacity: 1024,
            targets: None,
            blitter,
            items: Vec::new(),
            batches: Vec::new(),
            transparent_from: 0,
            slots: Vec::new(),
            particle_bytes: Vec::new(),
            particle_alpha_count: 0,
            particle_add_count: 0,
            stats: BaselineStats::default(),
            last_now: None,
            time_s: 0.0,
        };
        b.stats.msaa = samples;
        b.module(device, MaterialFnId::STANDARD.0);
        Ok(b)
    }

    // ------------------------------------------------------------------ materials

    /// The material function registry (built-ins and user functions).
    pub fn functions(&self) -> &MaterialFnRegistry {
        &self.fns
    }

    /// Registers user WGSL under `name` (S11 rules, `material.fn_invalid` / `material.fn_duplicate`).
    /// A function that registers but does not compose with the baseline prelude is drawn with
    /// `raa.standard` (counted in `failed_functions`).
    pub fn add_material_function(
        &mut self,
        gpu: &GpuContext,
        name: &str,
        wgsl: &str,
    ) -> Result<(), RaaError> {
        let id = self
            .fns
            .register_user(name, wgsl, &self.composer)
            .map_err(|e| {
                err(
                    if e.code == raa_shader::ShaderError::FN_DUPLICATE {
                        "material.fn_duplicate"
                    } else {
                        "material.fn_invalid"
                    },
                    e.message,
                )
            })?;
        self.fn_wgsl.insert(id.0, wgsl.to_string());
        self.module(gpu.device(), id.0);
        Ok(())
    }

    fn module(&mut self, device: &wgpu::Device, function: u32) -> Option<&wgpu::ShaderModule> {
        if !self.modules.contains_key(&function) {
            let wgsl = if function == MaterialFnId::STANDARD.0 {
                "fn material_main(in: MaterialInput) -> MaterialOutput {\n    return raa_default_output(in);\n}\n".to_string()
            } else if let Some(w) = self.fn_wgsl.get(&function) {
                w.clone()
            } else if let Some(e) = self.fns.get(MaterialFnId(function)) {
                e.wgsl.clone()
            } else {
                String::new()
            };
            let src = shader::material_module(&wgsl);
            let module = match checked_module(device, "raa.baseline.material", &src) {
                Ok(m) => Some(m),
                Err(e) => {
                    self.failed_fns.insert(function);
                    if let Ok(mut s) = self.gpu_errors.lock() {
                        if s.1.is_empty() {
                            s.1 = format!("material function {function}: {e}");
                        }
                    }
                    None
                }
            };
            self.modules.insert(function, module);
        }
        self.modules.get(&function).and_then(Option::as_ref)
    }

    fn material_from(m: &SurfaceMaterial) -> Material {
        let mut bytes = Vec::with_capacity(256);
        m.write_gpu(&mut bytes);
        let mut record = [0u8; 256];
        record.copy_from_slice(&bytes[..256]);
        let flags = m.gpu_flags();
        let function = u32::from_le_bytes([record[100], record[101], record[102], record[103]]);
        Material {
            record,
            function,
            transparent: flags & (FLAG_TRANSPARENT | FLAG_TRANSMISSIVE) != 0,
            double_sided: flags & FLAG_DOUBLE_SIDED != 0,
            hidden: flags & FLAG_SHADOW_ONLY != 0,
            tint_graph: false,
            no_shadow: flags & (FLAG_NO_SHADOW | FLAG_UNLIT) != 0,
        }
    }

    /// Adds a mapped surface material and returns its handle (1-based).
    pub fn add_material(&mut self, gpu: &GpuContext, m: &SurfaceMaterial) -> u32 {
        let mat = Self::material_from(m);
        let f = mat.function;
        self.materials.push(Some(mat));
        self.materials_dirty = true;
        self.module(gpu.device(), f);
        self.materials.len() as u32
    }

    pub fn set_material(
        &mut self,
        gpu: &GpuContext,
        handle: u32,
        m: &SurfaceMaterial,
    ) -> Result<(), RaaError> {
        let slot = self.material_mut(handle)?;
        let tint_graph = slot.tint_graph;
        *slot = Self::material_from(m);
        slot.tint_graph = tint_graph;
        let f = slot.function;
        self.materials_dirty = true;
        self.module(gpu.device(), f);
        Ok(())
    }

    fn material_mut(&mut self, handle: u32) -> Result<&mut Material, RaaError> {
        self.materials
            .get_mut((handle as usize).wrapping_sub(1))
            .and_then(Option::as_mut)
            .ok_or_else(|| unknown("material", handle))
    }

    pub fn has_material(&self, handle: u32) -> bool {
        self.materials
            .get((handle as usize).wrapping_sub(1))
            .is_some_and(Option::is_some)
    }

    /// S23 tint mode: `graph` materials read the tint themselves (only the opacity multiply stays).
    pub fn set_material_tint_mode(&mut self, handle: u32, graph: bool) -> Result<(), RaaError> {
        self.material_mut(handle)?.tint_graph = graph;
        self.materials_dirty = true;
        Ok(())
    }

    /// Appends a material data block and returns its base word.
    pub fn add_material_data(&mut self, words: &[u32]) -> u32 {
        let base = self.material_words.len();
        self.material_words.extend_from_slice(words);
        self.material_blocks.insert(base as u32, words.len());
        self.words_tex.reserve(self.material_words.len());
        self.words_tex.data[base..base + words.len()].copy_from_slice(words);
        self.words_tex.mark(base, words.len());
        base as u32
    }

    pub fn set_material_data(&mut self, base: u32, words: &[u32]) -> Result<(), RaaError> {
        match self.material_blocks.get(&base) {
            Some(&len) if len == words.len() => {
                let b = base as usize;
                self.material_words[b..b + len].copy_from_slice(words);
                self.words_tex.data[b..b + len].copy_from_slice(words);
                self.words_tex.mark(b, len);
                Ok(())
            }
            Some(&len) => Err(err(
                "material.data_invalid",
                format!("block {base} holds {len} words, got {}", words.len()),
            )),
            None => Err(err(
                "material.data_invalid",
                format!("no material data block at {base}"),
            )),
        }
    }

    pub fn remove_material_data(&mut self, base: u32) -> bool {
        let Some(len) = self.material_blocks.remove(&base) else {
            return false;
        };
        let b = base as usize;
        self.material_words[b..b + len].fill(0);
        self.words_tex.data[b..b + len].fill(0);
        self.words_tex.mark(b, len);
        true
    }

    pub fn material_data(&self, base: u32) -> Option<Vec<u32>> {
        let len = *self.material_blocks.get(&base)?;
        Some(self.material_words[base as usize..base as usize + len].to_vec())
    }

    /// Adds an rgba8 texture to the atlas and returns its id.
    pub fn add_texture(
        &mut self,
        gpu: &GpuContext,
        width: u32,
        height: u32,
        rgba8: &[u8],
        mips: bool,
        srgb: bool,
    ) -> Result<u32, RaaError> {
        let cap = self.opts.texture_max_side;
        let mut data = std::borrow::Cow::Borrowed(rgba8);
        let (mut w, mut h) = (width, height);
        if data.len() == (width as usize) * (height as usize) * 4 {
            while cap >= 16 && w.max(h) > cap && w > 1 && h > 1 {
                let (next, nw, nh) = raa_lit::downsample_rgba8(&data, w, h, srgb);
                data = std::borrow::Cow::Owned(next);
                (w, h) = (nw, nh);
            }
        }
        let (id, created) = self
            .atlas
            .add(gpu.device(), gpu.queue(), w, h, &data, mips, srgb)?;
        if created {
            self.group0 = None;
        }
        Ok(id)
    }

    pub fn remove_texture(&mut self, gpu: &GpuContext, id: u32) -> bool {
        self.atlas.remove(gpu.queue(), id)
    }

    // ------------------------------------------------------------------ meshes

    /// Uploads a mesh (optionally skinned: 4 joints and 4 weights per vertex) and returns its
    /// handle. Sub-mesh materials are baseline material handles.
    pub fn add_mesh(
        &mut self,
        gpu: &GpuContext,
        mesh: &AttributedMesh,
        skin: Option<(&[u16], &[f32])>,
    ) -> Result<u32, RaaError> {
        let m = self.upload_mesh(gpu, mesh, skin)?;
        self.meshes.push(Some(m));
        Ok(self.meshes.len() as u32)
    }

    pub fn update_mesh(
        &mut self,
        gpu: &GpuContext,
        handle: u32,
        mesh: &AttributedMesh,
        skin: Option<(&[u16], &[f32])>,
    ) -> Result<(), RaaError> {
        if !self.has_mesh(handle) {
            return Err(unknown("mesh", handle));
        }
        let m = self.upload_mesh(gpu, mesh, skin)?;
        self.meshes[handle as usize - 1] = Some(m);
        Ok(())
    }

    pub fn remove_mesh(&mut self, handle: u32) -> Result<(), RaaError> {
        self.meshes
            .get_mut((handle as usize).wrapping_sub(1))
            .and_then(Option::take)
            .map(|_| ())
            .ok_or_else(|| unknown("mesh", handle))
    }

    pub fn has_mesh(&self, handle: u32) -> bool {
        self.meshes
            .get((handle as usize).wrapping_sub(1))
            .is_some_and(Option::is_some)
    }

    /// Joints a pose of `mesh` holds (0 for an unskinned mesh).
    pub fn mesh_joints(&self, handle: u32) -> u32 {
        self.meshes
            .get((handle as usize).wrapping_sub(1))
            .and_then(Option::as_ref)
            .map_or(0, |m| m.joints)
    }

    fn upload_mesh(
        &mut self,
        gpu: &GpuContext,
        mesh: &AttributedMesh,
        skin: Option<(&[u16], &[f32])>,
    ) -> Result<Mesh, RaaError> {
        let device = gpu.device();
        let queue = gpu.queue();
        let mut mesh = mesh.clone();
        if mesh.tangents.is_none() && mesh.uvs.is_some() {
            mesh.ensure_tangents();
        }
        let n = mesh.base.positions.len();
        let mut v = Vec::with_capacity(n * 48);
        let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
        for i in 0..n {
            let p = mesh.base.positions[i];
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
            let nn = mesh.base.normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]);
            let uv = mesh
                .uvs
                .as_ref()
                .and_then(|u| u.get(i).copied())
                .unwrap_or([0.0; 2]);
            let t = mesh
                .tangents
                .as_ref()
                .and_then(|t| t.get(i).copied())
                .unwrap_or([1.0, 0.0, 0.0, 1.0]);
            for x in p.iter().chain(nn.iter()).chain(uv.iter()).chain(t.iter()) {
                v.extend_from_slice(&x.to_le_bytes());
            }
        }
        let center = [0, 1, 2].map(|k| if n == 0 { 0.0 } else { 0.5 * (lo[k] + hi[k]) });
        let radius = mesh
            .base
            .positions
            .iter()
            .map(|p| {
                ((p[0] - center[0]).powi(2)
                    + (p[1] - center[1]).powi(2)
                    + (p[2] - center[2]).powi(2))
                .sqrt()
            })
            .fold(0.0, f32::max);
        let colors: Vec<u8> = match &mesh.colors {
            Some(c) => c
                .iter()
                .flat_map(|c| c.iter().flat_map(|x| x.to_le_bytes()))
                .collect(),
            None => std::iter::repeat_n(1.0f32, n * 4)
                .flat_map(f32::to_le_bytes)
                .collect(),
        };
        let vertices = vertex_buffer(device, "raa.baseline.mesh.vertices", v.len() as u64);
        queue.write_buffer(&vertices, 0, &v);
        let color_buffer = vertex_buffer(device, "raa.baseline.mesh.colors", colors.len() as u64);
        queue.write_buffer(&color_buffer, 0, &colors);
        let mut joints = 0;
        let skin_buffer = match skin {
            Some((j, w)) if j.len() == n * 4 && w.len() == n * 4 => {
                let mut s = Vec::with_capacity(n * 24);
                for i in 0..n {
                    for k in 0..4 {
                        let jj = j[i * 4 + k];
                        if w[i * 4 + k] > 0.0 {
                            joints = joints.max(u32::from(jj) + 1);
                        }
                        s.extend_from_slice(&jj.to_le_bytes());
                    }
                    for k in 0..4 {
                        s.extend_from_slice(&w[i * 4 + k].to_le_bytes());
                    }
                }
                joints = joints.max(j.iter().copied().max().map_or(0, |m| u32::from(m) + 1));
                let b = vertex_buffer(device, "raa.baseline.mesh.skin", s.len() as u64);
                queue.write_buffer(&b, 0, &s);
                Some(b)
            }
            Some(_) => {
                return Err(err(
                    "skin.length_mismatch",
                    "joints and weights need 4 entries per vertex",
                ));
            }
            None => None,
        };
        let idx = &mesh.base.indices;
        let indices = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("raa.baseline.mesh.indices"),
            size: (idx.len() as u64 * 4).max(16),
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if !idx.is_empty() {
            queue.write_buffer(&indices, 0, &u32_bytes(idx));
        }
        let mut subs: Vec<SubMesh> = Vec::with_capacity(mesh.submeshes.len());
        for s in &mesh.submeshes {
            subs.push(SubMesh {
                first: s.first_index,
                count: s.index_count,
                material: s.material.map(|m| m.0),
            });
        }
        if subs.is_empty() {
            subs.push(SubMesh {
                first: 0,
                count: idx.len() as u32,
                material: None,
            });
        }
        let largest = subs
            .iter()
            .enumerate()
            .max_by_key(|(i, s)| (s.count, std::cmp::Reverse(*i)))
            .map_or(0, |(i, _)| i);
        Ok(Mesh {
            vertices,
            colors: color_buffer,
            skin: skin_buffer,
            indices,
            subs,
            largest,
            center,
            radius,
            joints,
        })
    }

    // ------------------------------------------------------------------ nodes and instances

    pub fn add_node(
        &mut self,
        parent: Option<u32>,
        t: [f32; 3],
        r: [f32; 4],
        s: [f32; 3],
    ) -> Result<u32, RaaError> {
        if let Some(p) = parent {
            self.node_ref(p)?;
        }
        let local = Mat4::from_trs(
            Vec3::from_array(t),
            Quat::from_array(r),
            Vec3::from_array(s),
        );
        self.nodes.push(Some(Node {
            parent,
            local,
            world: local,
            dirty: true,
            instances: Vec::new(),
            children: Vec::new(),
        }));
        let h = self.nodes.len() as u32;
        if let Some(p) = parent {
            self.nodes[p as usize - 1]
                .as_mut()
                .expect("checked")
                .children
                .push(h);
        }
        Ok(h)
    }

    fn node_ref(&self, h: u32) -> Result<&Node, RaaError> {
        self.nodes
            .get((h as usize).wrapping_sub(1))
            .and_then(Option::as_ref)
            .ok_or_else(|| unknown("node", h))
    }

    pub fn has_node(&self, h: u32) -> bool {
        self.node_ref(h).is_ok()
    }

    pub fn set_node_local(
        &mut self,
        h: u32,
        t: [f32; 3],
        r: [f32; 4],
        s: [f32; 3],
    ) -> Result<(), RaaError> {
        let node = self
            .nodes
            .get_mut((h as usize).wrapping_sub(1))
            .and_then(Option::as_mut)
            .ok_or_else(|| unknown("node", h))?;
        node.local = Mat4::from_trs(
            Vec3::from_array(t),
            Quat::from_array(r),
            Vec3::from_array(s),
        );
        node.dirty = true;
        Ok(())
    }

    /// Removes `h`, its subtree and their instances.
    pub fn remove_node(&mut self, h: u32) -> Result<(), RaaError> {
        self.node_ref(h)?;
        let mut stack = vec![h];
        while let Some(n) = stack.pop() {
            if let Some(node) = self.nodes.get_mut(n as usize - 1).and_then(Option::take) {
                stack.extend(node.children);
                for i in node.instances {
                    self.drop_instance(i);
                }
                if let Some(p) = node.parent {
                    if let Some(parent) =
                        self.nodes.get_mut(p as usize - 1).and_then(Option::as_mut)
                    {
                        parent.children.retain(|&c| c != n);
                    }
                }
            }
        }
        Ok(())
    }

    /// Draws `mesh` at `node`; `material` draws every sub-mesh with it (v0 `addInstance`),
    /// `None` uses each sub-mesh's own material (`addMeshInstance`).
    pub fn add_instance(
        &mut self,
        node: u32,
        mesh: u32,
        material: Option<u32>,
    ) -> Result<u32, RaaError> {
        self.node_ref(node)?;
        if !self.has_mesh(mesh) {
            return Err(unknown("mesh", mesh));
        }
        if let Some(m) = material {
            if !self.has_material(m) {
                return Err(unknown("material", m));
            }
        }
        self.instances.push(Some(Instance {
            node,
            mesh,
            material,
            object_material: None,
            single: None,
            visible: true,
            tint: [1.0; 4],
            tint_set: false,
            params: [[0.0; 4]; 4],
            palette: None,
        }));
        let h = self.instances.len() as u32;
        self.nodes[node as usize - 1]
            .as_mut()
            .expect("checked")
            .instances
            .push(h);
        self.nodes[node as usize - 1]
            .as_mut()
            .expect("checked")
            .dirty = true;
        self.instance_tex
            .reserve(h as usize * INSTANCE_TEXELS as usize);
        Ok(h)
    }

    fn drop_instance(&mut self, h: u32) {
        if self
            .instances
            .get_mut(h as usize - 1)
            .and_then(Option::take)
            .is_some()
            && self.attached.remove(&h)
        {
            self.lights.remove_parent(h);
        }
    }

    pub fn remove_instance(&mut self, h: u32) -> Result<(), RaaError> {
        let node = self.instance(h)?.node;
        if let Some(n) = self
            .nodes
            .get_mut(node as usize - 1)
            .and_then(Option::as_mut)
        {
            n.instances.retain(|&i| i != h);
        }
        self.drop_instance(h);
        Ok(())
    }

    fn instance(&self, h: u32) -> Result<&Instance, RaaError> {
        self.instances
            .get((h as usize).wrapping_sub(1))
            .and_then(Option::as_ref)
            .ok_or_else(|| unknown("instance", h))
    }

    fn instance_mut(&mut self, h: u32) -> Result<&mut Instance, RaaError> {
        self.instances
            .get_mut((h as usize).wrapping_sub(1))
            .and_then(Option::as_mut)
            .ok_or_else(|| unknown("instance", h))
    }

    pub fn has_instance(&self, h: u32) -> bool {
        self.instance(h).is_ok()
    }

    pub fn instance_mesh(&self, h: u32) -> Option<u32> {
        self.instance(h).ok().map(|i| i.mesh)
    }

    pub fn set_visible(&mut self, h: u32, visible: bool) -> Result<(), RaaError> {
        self.instance_mut(h)?.visible = visible;
        Ok(())
    }

    /// Linear rgba tint (`set` false = cleared, the S23 `mat_instance_tint_set` 0).
    pub fn set_tint(&mut self, h: u32, tint: [f32; 4], set: bool) -> Result<(), RaaError> {
        let i = self.instance_mut(h)?;
        i.tint = tint;
        i.tint_set = set;
        self.write_instance(h);
        Ok(())
    }

    pub fn set_instance_params(&mut self, h: u32, params: [[f32; 4]; 4]) -> Result<(), RaaError> {
        self.instance_mut(h)?.params = params;
        self.write_instance(h);
        Ok(())
    }

    pub fn set_instance_material(&mut self, h: u32, material: Option<u32>) -> Result<(), RaaError> {
        if let Some(m) = material {
            if !self.has_material(m) {
                return Err(unknown("material", m));
            }
        }
        self.instance_mut(h)?.object_material = material;
        Ok(())
    }

    pub fn set_single_material(&mut self, on: bool) {
        self.single_material = on;
    }

    pub fn set_instance_single_material(
        &mut self,
        h: u32,
        on: Option<bool>,
    ) -> Result<(), RaaError> {
        self.instance_mut(h)?.single = on;
        Ok(())
    }

    /// Mesh-space column-major joint matrices of `h` (16 floats per joint of its mesh).
    pub fn set_skin_pose(&mut self, h: u32, matrices: &[f32]) -> Result<(), RaaError> {
        let mesh = self.instance(h)?.mesh;
        let joints = self.mesh_joints(mesh);
        if joints == 0 {
            return Err(err(
                "skin.not_skinned",
                format!("instance {h} draws an unskinned mesh"),
            ));
        }
        if matrices.len() != joints as usize * 16 {
            return Err(err(
                "skin.pose_length",
                format!(
                    "instance {h} needs {} floats, got {}",
                    joints * 16,
                    matrices.len()
                ),
            ));
        }
        let base = match self.instance(h)?.palette {
            Some((base, count)) if count == joints => base,
            _ => {
                let base = self.palette_top;
                self.palette_top += joints;
                self.palette_tex.reserve(self.palette_top as usize * 3);
                self.instance_mut(h)?.palette = Some((base, joints));
                self.write_instance(h);
                base
            }
        };
        let first = base as usize * 3;
        for j in 0..joints as usize {
            let m = &matrices[j * 16..j * 16 + 16];
            for r in 0..3 {
                self.palette_tex.data[first + j * 3 + r] = [m[r], m[4 + r], m[8 + r], m[12 + r]];
            }
        }
        self.palette_tex.mark(first, joints as usize * 3);
        Ok(())
    }

    /// Many poses: `matrices` concatenates one slice per instance. Validated before any applies.
    pub fn set_skin_poses(&mut self, instances: &[u32], matrices: &[f32]) -> Result<(), RaaError> {
        let mut total = 0usize;
        for &h in instances {
            let joints = self.mesh_joints(self.instance(h)?.mesh);
            if joints == 0 {
                return Err(err(
                    "skin.not_skinned",
                    format!("instance {h} draws an unskinned mesh"),
                ));
            }
            total += joints as usize * 16;
        }
        if total != matrices.len() {
            return Err(err(
                "skin.pose_length",
                format!("the poses need {total} floats, got {}", matrices.len()),
            ));
        }
        let mut at = 0;
        for &h in instances {
            let n = self.mesh_joints(self.instance(h)?.mesh) as usize * 16;
            self.set_skin_pose(h, &matrices[at..at + n])?;
            at += n;
        }
        Ok(())
    }

    fn write_instance(&mut self, h: u32) {
        let Ok(inst) = self.instance(h) else { return };
        let Some(node) = self
            .nodes
            .get(inst.node as usize - 1)
            .and_then(Option::as_ref)
        else {
            return;
        };
        let r = rows(&node.world);
        let (pbase, pcount) = inst.palette.unwrap_or((0, 0));
        let texels = [
            r[0],
            r[1],
            r[2],
            inst.tint,
            [
                f32::from(u8::from(inst.tint_set)),
                pbase as f32,
                pcount as f32,
                0.0,
            ],
            inst.params[0],
            inst.params[1],
            inst.params[2],
            inst.params[3],
        ];
        let first = (h as usize - 1) * INSTANCE_TEXELS as usize;
        self.instance_tex.reserve(first + INSTANCE_TEXELS as usize);
        self.instance_tex.data[first..first + texels.len()].copy_from_slice(&texels);
        self.instance_tex.mark(first, INSTANCE_TEXELS as usize);
    }

    /// The world transform of instance `h`'s node.
    pub fn instance_world(&self, h: u32) -> Result<Mat4, RaaError> {
        let inst = self.instance(h)?;
        let mut m = self.node_ref(inst.node)?.local;
        let mut p = self.node_ref(inst.node)?.parent;
        while let Some(ph) = p {
            let n = self.node_ref(ph)?;
            m = n.local.mul(&m);
            p = n.parent;
        }
        Ok(m)
    }

    // ------------------------------------------------------------------ lights and environment

    pub fn lights(&self) -> &LocalLights {
        &self.lights
    }

    pub fn lights_mut(&mut self) -> &mut LocalLights {
        &mut self.lights
    }

    /// Attaches a local light to instance `h` at `offset` in the instance's space.
    pub fn attach_light(
        &mut self,
        light: LightHandle,
        h: u32,
        offset: [f32; 3],
    ) -> Result<(), RaaError> {
        let world = self.instance_world(h)?;
        self.lights.attach(light, h, offset, &world)?;
        self.attached.insert(h);
        Ok(())
    }

    pub fn set_sun(&mut self, direction: [f32; 3], color: [f32; 3], intensity: f32) {
        self.sun = (direction, color, intensity);
    }

    pub fn set_ambient(&mut self, color: [f32; 3], intensity: f32) {
        self.ambient = (color, intensity);
    }

    pub fn set_environment(&mut self, diffuse: f32, specular: f32) {
        self.environment = (diffuse, specular);
    }

    pub fn environment(&self) -> (f32, f32) {
        self.environment
    }

    pub fn set_fog(&mut self, fog: Fog) {
        self.fog = fog;
    }

    pub fn fog(&self) -> Fog {
        self.fog
    }

    pub fn set_tone(&mut self, tone: Tone) {
        self.tone = tone;
    }

    pub fn tone(&self) -> Tone {
        self.tone
    }

    pub fn set_background(&mut self, rgb: [f32; 3]) {
        self.background = rgb;
    }

    pub fn set_sky(&mut self, on: bool) {
        self.sky = on;
    }

    pub fn set_camera(&mut self, camera: Camera) {
        self.camera = camera;
    }

    pub fn camera(&self) -> Camera {
        self.camera
    }

    /// The highest render scale (the governor works below it).
    pub fn set_render_scale(&mut self, scale: f32) {
        self.scale_ceiling = scale.clamp(0.25, 1.0);
        self.scale = self.scale.min(self.scale_ceiling);
        if !self.opts.auto_scale {
            self.scale = self.scale_ceiling;
        }
    }

    pub fn set_auto_scale(&mut self, on: bool) {
        self.opts.auto_scale = on;
        if !on {
            self.scale = self.scale_ceiling;
        }
    }

    // ------------------------------------------------------------------ particles

    pub fn add_emitter(&mut self, desc: EmitterDesc) -> u32 {
        self.particles.add(desc)
    }

    pub fn set_emitter(&mut self, id: u32, desc: EmitterDesc) -> Result<(), RaaError> {
        if self.particles.set(id, desc) {
            Ok(())
        } else {
            Err(unknown("emitter", id))
        }
    }

    pub fn remove_emitter(&mut self, id: u32) -> Result<(), RaaError> {
        if self.particles.remove(id) {
            Ok(())
        } else {
            Err(unknown("emitter", id))
        }
    }

    pub fn burst(&mut self, id: u32, count: u32) -> Result<(), RaaError> {
        if self.particles.burst(id, count) {
            Ok(())
        } else {
            Err(unknown("emitter", id))
        }
    }

    pub fn set_flame_jet(&mut self, values: &[f32]) {
        self.particles.set_flame_jet(values);
    }

    pub fn stats(&self) -> BaselineStats {
        let mut s = self.stats;
        if let Ok(e) = self.gpu_errors.lock() {
            s.gpu_errors = e.0;
        }
        s.failed_functions = self.failed_fns.len() as u32;
        s.atlas_bytes = self.atlas.bytes;
        s.textures_halved = self.atlas.halved;
        s
    }

    /// The first GPU or material-function error message, if any.
    pub fn first_error(&self) -> Option<String> {
        self.gpu_errors
            .lock()
            .ok()
            .map(|e| e.1.clone())
            .filter(|s| !s.is_empty())
    }

    // ------------------------------------------------------------------ frame

    fn governor(&mut self, dt_ms: f32) {
        // An interval over 100 ms is not a steady frame (loading, a menu drawn on change, a hidden tab): it says nothing
        // about the frame cost and must not lower the scale for good.
        if !(dt_ms > 0.0 && dt_ms < 100.0) {
            return;
        }
        self.frame_ema = self.frame_ema * 0.9 + dt_ms * 0.1;
        if !self.opts.auto_scale {
            return;
        }
        self.window_ms += dt_ms;
        if self.window_ms < 500.0 {
            return;
        }
        self.window_ms = 0.0;
        let budget = self.opts.frame_budget_ms;
        if self.frame_ema > budget {
            self.calm_windows = 0;
            if self.scale > self.opts.min_scale + 1e-3 {
                self.scale = (self.scale * 0.88).max(self.opts.min_scale);
            } else if self.cap > 4 {
                self.cap -= 2;
            }
        } else if self.frame_ema < budget * 0.7 {
            self.calm_windows += 1;
            if self.calm_windows >= 2 {
                self.calm_windows = 0;
                if self.cap < self.cluster_dims.cap {
                    self.cap += 2;
                } else if self.scale < self.scale_ceiling {
                    self.scale = (self.scale / 0.9).min(self.scale_ceiling);
                }
            }
        } else {
            self.calm_windows = 0;
        }
    }

    fn update_nodes(&mut self) {
        let n = self.nodes.len();
        let mut changed = vec![false; n];
        let mut touched: Vec<u32> = Vec::new();
        for i in 0..n {
            let Some(node) = self.nodes[i].as_ref() else {
                continue;
            };
            let parent_changed = node.parent.is_some_and(|p| changed[p as usize - 1]);
            if !(node.dirty || parent_changed) {
                continue;
            }
            let world = match node
                .parent
                .and_then(|p| self.nodes[p as usize - 1].as_ref())
            {
                Some(p) => p.world.mul(&node.local),
                None => node.local,
            };
            let node = self.nodes[i].as_mut().expect("live");
            node.world = world;
            node.dirty = false;
            changed[i] = true;
            touched.extend_from_slice(&node.instances);
        }
        for h in touched {
            self.write_instance(h);
            if self.attached.contains(&h) {
                if let Ok(inst) = self.instance(h) {
                    let world = self.nodes[inst.node as usize - 1].as_ref().map(|n| n.world);
                    if let Some(world) = world {
                        let _ = self.lights.update_parent(h, &world);
                    }
                }
            }
        }
    }

    fn view_proj(&self, aspect: f32) -> (Mat4, Mat4) {
        let c = &self.camera;
        let view = Mat4::look_at_rh(
            Vec3::from_array(c.eye),
            Vec3::from_array(c.target),
            Vec3::from_array(c.up),
        );
        let proj = match c.ortho_height {
            Some(h) => ortho_rh_zo(0.5 * h * aspect, 0.5 * h, c.near, c.far),
            None => Mat4::perspective_rh_zo(c.fov_y_deg.to_radians(), aspect, c.near, c.far),
        };
        (view, proj)
    }

    fn resolve_material(&self, inst: &Instance, mesh: &Mesh, sub: usize) -> Option<u32> {
        if inst.material.is_some() {
            return inst.material;
        }
        if inst.single.unwrap_or(self.single_material) {
            return inst.object_material.or(mesh.subs[mesh.largest].material);
        }
        mesh.subs[sub].material
    }

    fn material_index(&self, handle: Option<u32>) -> (u32, &Material) {
        match handle.and_then(|h| {
            self.materials
                .get(h as usize - 1)
                .and_then(Option::as_ref)
                .map(|m| (h, m))
        }) {
            Some(found) => found,
            None => (0, &self.default_material),
        }
    }

    fn ensure_pipeline(&mut self, device: &wgpu::Device, key: PipelineKey) -> Option<PipelineKey> {
        if self.pipelines.contains_key(&key) {
            return Some(key);
        }
        let function = if self.module(device, key.function).is_some() {
            key.function
        } else {
            MaterialFnId::STANDARD.0
        };
        let key = PipelineKey { function, ..key };
        if self.pipelines.contains_key(&key) {
            return Some(key);
        }
        let module = self.module(device, function)?.clone();
        let base_layout = wgpu::VertexBufferLayout {
            array_stride: 48,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2, 3 => Float32x4],
        };
        let color_layout = wgpu::VertexBufferLayout {
            array_stride: 16,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![4 => Float32x4],
        };
        let slot_layout = wgpu::VertexBufferLayout {
            array_stride: 4,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &wgpu::vertex_attr_array![7 => Uint32],
        };
        let skin_layout = wgpu::VertexBufferLayout {
            array_stride: 24,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![5 => Uint16x4, 6 => Float32x4],
        };
        let mut buffers = vec![Some(base_layout), Some(color_layout), Some(slot_layout)];
        if key.skinned {
            buffers.push(Some(skin_layout));
        }
        let blend = key.transparent.then(blend_alpha);
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("raa.baseline.forward"),
            layout: Some(&self.pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some(if key.skinned {
                    "vs_skinned"
                } else {
                    "vs_static"
                }),
                compilation_options: Default::default(),
                buffers: &buffers,
            },
            primitive: wgpu::PrimitiveState {
                cull_mode: if key.double_sided {
                    None
                } else {
                    Some(wgpu::Face::Back)
                },
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(!key.transparent),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: self.samples,
                ..Default::default()
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: self.surface_format,
                    blend,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        self.pipelines.insert(key, pipeline);
        Some(key)
    }

    /// The depth-only pipeline of the sun's shadow map (the standard module's `vs_shadow*`; vertex material functions do
    /// not displace casters).
    fn ensure_shadow_pipeline(&mut self, device: &wgpu::Device, skinned: bool) -> bool {
        if self.shadow_pipelines.contains_key(&skinned) {
            return true;
        }
        let Some(module) = self.module(device, MaterialFnId::STANDARD.0).cloned() else {
            return false;
        };
        let base_layout = wgpu::VertexBufferLayout {
            array_stride: 48,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2, 3 => Float32x4],
        };
        let color_layout = wgpu::VertexBufferLayout {
            array_stride: 16,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![4 => Float32x4],
        };
        let slot_layout = wgpu::VertexBufferLayout {
            array_stride: 4,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &wgpu::vertex_attr_array![7 => Uint32],
        };
        let skin_layout = wgpu::VertexBufferLayout {
            array_stride: 24,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![5 => Uint16x4, 6 => Float32x4],
        };
        let mut buffers = vec![Some(base_layout), Some(color_layout), Some(slot_layout)];
        if skinned {
            buffers.push(Some(skin_layout));
        }
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("raa.baseline.shadow"),
            layout: Some(&self.pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some(if skinned {
                    "vs_shadow_skinned"
                } else {
                    "vs_shadow"
                }),
                compilation_options: Default::default(),
                buffers: &buffers,
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: SHADOW_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: None,
            multiview_mask: None,
            cache: None,
        });
        self.shadow_pipelines.insert(skinned, pipeline);
        true
    }

    /// The sun's orthographic shadow matrix over the camera's first `shadow_distance` metres (a bounding sphere, so it does
    /// not swim when the camera turns; its centre snapped to texels), the normal offset in metres, and the light basis
    /// (right, up, forward) with the snapped centre in light space and the sphere radius, for caster culling.
    fn sun_shadow_fit(
        &self,
        view: &Mat4,
        aspect: f32,
    ) -> Option<(Mat4, f32, [[f32; 3]; 3], [f32; 3], f32)> {
        let size = self.opts.shadow_size as f32;
        let (d, _, i) = self.sun;
        let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if self.shadow_map.is_none() || !(i > 0.0) || !(l > 1e-6) || -d[1] / l < 0.02 {
            return None;
        }
        let f = d.map(|x| x / l);
        let up0 = if f[1].abs() > 0.99 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let cross = |a: [f32; 3], b: [f32; 3]| {
            [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ]
        };
        let norm = |a: [f32; 3]| {
            let n = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt().max(1e-9);
            a.map(|x| x / n)
        };
        let right = norm(cross(f, up0));
        let up = cross(right, f);
        let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        // The view-space sub-frustum [near, far'] -> world corners -> bounding sphere.
        let cam = view.inverse()?;
        let far = self.opts.shadow_distance.max(1.0).min(self.camera.far);
        let near = self.camera.near.max(0.01).min(far * 0.5);
        let (tx, ty) = match self.camera.ortho_height {
            Some(h) => (0.5 * h * aspect, 0.5 * h),
            None => {
                let t = (self.camera.fov_y_deg.to_radians() * 0.5).tan();
                (t * aspect, t)
            }
        };
        let mut corners = Vec::with_capacity(8);
        for z in [near, far] {
            let k = if self.camera.ortho_height.is_some() {
                1.0
            } else {
                z
            };
            for (sx, sy) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
                corners.push(cam.transform_point(Vec3::new(sx * tx * k, sy * ty * k, -z)));
            }
        }
        let n = corners.len() as f32;
        let c = corners.iter().fold([0.0f32; 3], |a, p| {
            [a[0] + p.x / n, a[1] + p.y / n, a[2] + p.z / n]
        });
        let r = corners
            .iter()
            .map(|p| ((p.x - c[0]).powi(2) + (p.y - c[1]).powi(2) + (p.z - c[2]).powi(2)).sqrt())
            .fold(0.0f32, f32::max)
            .max(1.0);
        let texel = 2.0 * r / size;
        let snap = |v: f32| (v / texel).floor() * texel;
        let (cx, cy, cz) = (snap(dot(c, right)), snap(dot(c, up)), dot(c, f));
        let z0 = cz - r - SHADOW_BACK_M;
        let depth = 2.0 * r + SHADOW_BACK_M;
        let m = Mat4 {
            cols: [
                [right[0] / r, up[0] / r, f[0] / depth, 0.0],
                [right[1] / r, up[1] / r, f[1] / depth, 0.0],
                [right[2] / r, up[2] / r, f[2] / depth, 0.0],
                [-cx / r, -cy / r, -z0 / depth, 1.0],
            ],
        };
        Some((m, texel * 1.5, [right, up, f], [cx, cy, cz], r))
    }

    fn ensure_targets(&mut self, device: &wgpu::Device, surface: (u32, u32)) {
        let size = (
            ((surface.0 as f32 * self.scale).round() as u32).clamp(1, surface.0.max(1)),
            ((surface.1 as f32 * self.scale).round() as u32).clamp(1, surface.1.max(1)),
        );
        if self
            .targets
            .as_ref()
            .is_some_and(|t| t.size == size && t.scaled.is_some() == (size != surface))
        {
            return;
        }
        let tex = |label: &str, format, samples: u32, usage| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width: size.0,
                        height: size.1,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: samples,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let depth = tex(
            "raa.baseline.depth",
            DEPTH_FORMAT,
            self.samples,
            wgpu::TextureUsages::RENDER_ATTACHMENT,
        );
        let msaa = (self.samples > 1).then(|| {
            tex(
                "raa.baseline.msaa",
                self.surface_format,
                self.samples,
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            )
        });
        let scaled = (size != surface).then(|| {
            tex(
                "raa.baseline.scaled",
                self.surface_format,
                1,
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            )
        });
        self.targets = Some(Targets {
            size,
            depth,
            msaa,
            scaled,
        });
    }

    /// CPU work and uploads of one frame (`now_ms` the host clock, `surface` the canvas size).
    pub fn prepare(
        &mut self,
        gpu: &GpuContext,
        now_ms: f64,
        surface: (u32, u32),
    ) -> Result<(), RaaError> {
        let device = gpu.device();
        let queue = gpu.queue();
        let dt_ms = self.last_now.map_or(16.7, |t| (now_ms - t) as f32);
        self.last_now = Some(now_ms);
        self.time_s = (now_ms / 1000.0) as f32;
        self.governor(dt_ms);
        self.update_nodes();
        self.ensure_targets(device, surface);
        let size = self.targets.as_ref().map_or(surface, |t| t.size);
        let aspect = surface.0.max(1) as f32 / surface.1.max(1) as f32;
        let (view, proj) = self.view_proj(aspect);
        let view_proj = proj.mul(&view);
        let inv_view_proj = view_proj.inverse().unwrap_or(Mat4::IDENTITY);
        let eye = self.camera.eye;
        // Frustum planes (Gribb-Hartmann) for sphere culling, depth [0, 1].
        let m = view_proj.cols;
        let row = |r: usize| [m[0][r], m[1][r], m[2][r], m[3][r]];
        let (r0, r1, r2, r3) = (row(0), row(1), row(2), row(3));
        let mut planes = [
            [0, 1, 2, 3].map(|k| r3[k] + r0[k]),
            [0, 1, 2, 3].map(|k| r3[k] - r0[k]),
            [0, 1, 2, 3].map(|k| r3[k] + r1[k]),
            [0, 1, 2, 3].map(|k| r3[k] - r1[k]),
            r2,
            [0, 1, 2, 3].map(|k| r3[k] - r2[k]),
        ];
        for p in &mut planes {
            let l = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt().max(1e-12);
            for x in p.iter_mut() {
                *x /= l;
            }
        }
        let forward = {
            let f = [0, 1, 2].map(|k| self.camera.target[k] - eye[k]);
            let l = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt().max(1e-9);
            f.map(|x| x / l)
        };

        // ---- the sun's shadow volume
        let fit = self.sun_shadow_fit(&view, aspect);
        self.shadow_on = fit.is_some();
        let mut casters: Vec<(bool, u32, u32, u32)> = Vec::new();

        // ---- draw list
        let mut items = std::mem::take(&mut self.items);
        items.clear();
        let mut triangles = 0u64;
        let mut visible = 0u32;
        let mut wanted: Vec<PipelineKey> = Vec::new();
        for (i, inst) in self.instances.iter().enumerate() {
            let Some(inst) = inst else { continue };
            if !inst.visible {
                continue;
            }
            let Some(mesh) = self
                .meshes
                .get(inst.mesh as usize - 1)
                .and_then(Option::as_ref)
            else {
                continue;
            };
            let Some(node) = self
                .nodes
                .get(inst.node as usize - 1)
                .and_then(Option::as_ref)
            else {
                continue;
            };
            let w = &node.world;
            let c = w.transform_point(Vec3::from_array(mesh.center));
            let r = mesh.radius * max_scale(w) * if mesh.skin.is_some() { 1.5 } else { 1.0 };
            let skinned = mesh.skin.is_some() && inst.palette.is_some();
            if let Some((_, _, basis, lc, lr)) = &fit {
                let d = |a: [f32; 3]| a[0] * c.x + a[1] * c.y + a[2] * c.z;
                let inside = (d(basis[0]) - lc[0]).abs() < lr + r
                    && (d(basis[1]) - lc[1]).abs() < lr + r
                    && d(basis[2]) > lc[2] - lr - SHADOW_BACK_M - r
                    && d(basis[2]) < lc[2] + lr + r;
                if inside {
                    for (s, sub) in mesh.subs.iter().enumerate() {
                        if sub.count == 0 {
                            continue;
                        }
                        let (_, mat) = self.material_index(self.resolve_material(inst, mesh, s));
                        if !mat.transparent && !mat.no_shadow {
                            casters.push((skinned, inst.mesh, s as u32, i as u32 + 1));
                        }
                    }
                }
            }
            if planes
                .iter()
                .any(|p| p[0] * c.x + p[1] * c.y + p[2] * c.z + p[3] < -r)
            {
                continue;
            }
            visible += 1;
            let depth = (c.x - eye[0]) * forward[0]
                + (c.y - eye[1]) * forward[1]
                + (c.z - eye[2]) * forward[2];
            for (s, sub) in mesh.subs.iter().enumerate() {
                if sub.count == 0 {
                    continue;
                }
                let (mi, mat) = self.material_index(self.resolve_material(inst, mesh, s));
                if mat.hidden {
                    continue;
                }
                let key = PipelineKey {
                    transparent: mat.transparent,
                    function: mat.function,
                    skinned,
                    double_sided: mat.double_sided,
                };
                if !self.pipelines.contains_key(&key) {
                    wanted.push(key);
                }
                triangles += u64::from(sub.count / 3);
                items.push(DrawItem {
                    key,
                    mesh: inst.mesh,
                    sub: s as u32,
                    material: mi,
                    slot: i as u32 + 1,
                    depth,
                });
            }
        }
        wanted.sort();
        wanted.dedup();
        let mut remap: HashMap<PipelineKey, PipelineKey> = HashMap::new();
        for key in wanted {
            if let Some(actual) = self.ensure_pipeline(device, key) {
                if actual != key {
                    remap.insert(key, actual);
                }
            }
        }
        for it in &mut items {
            if let Some(k) = remap.get(&it.key) {
                it.key = *k;
            }
        }
        items.sort_by(|a, b| {
            a.key
                .transparent
                .cmp(&b.key.transparent)
                .then_with(|| {
                    if a.key.transparent {
                        b.depth.total_cmp(&a.depth)
                    } else {
                        std::cmp::Ordering::Equal
                    }
                })
                .then(a.key.cmp(&b.key))
                .then(a.material.cmp(&b.material))
                .then(a.mesh.cmp(&b.mesh))
                .then(a.sub.cmp(&b.sub))
        });
        self.batches.clear();
        self.slots.clear();
        self.transparent_from = usize::MAX;
        for it in &items {
            // The instance texture holds slot - 1 (handles are 1-based).
            self.slots.push(it.slot - 1);
            let n = self.slots.len() as u32;
            if let Some(b) = self.batches.last_mut() {
                if b.key == it.key
                    && b.mesh == it.mesh
                    && b.sub == it.sub
                    && b.material == it.material
                {
                    b.count += 1;
                    continue;
                }
            }
            if it.key.transparent && self.transparent_from == usize::MAX {
                self.transparent_from = self.batches.len();
            }
            self.batches.push(Batch {
                key: it.key,
                mesh: it.mesh,
                sub: it.sub,
                material: it.material,
                first: n - 1,
                count: 1,
            });
        }
        self.items = items;
        self.shadow_batches.clear();
        if self.shadow_on {
            let mut ok = [false; 2];
            for skinned in [false, true] {
                ok[usize::from(skinned)] = self.ensure_shadow_pipeline(device, skinned);
            }
            casters.retain(|c| ok[usize::from(c.0)]);
            casters.sort_unstable();
            for &(skinned, mesh, sub, slot) in &casters {
                self.slots.push(slot - 1);
                let n = self.slots.len() as u32;
                if let Some(b) = self.shadow_batches.last_mut() {
                    if b.key.skinned == skinned && b.mesh == mesh && b.sub == sub {
                        b.count += 1;
                        continue;
                    }
                }
                self.shadow_batches.push(Batch {
                    key: PipelineKey {
                        transparent: false,
                        function: 0,
                        skinned,
                        double_sided: true,
                    },
                    mesh,
                    sub,
                    material: 0,
                    first: n - 1,
                    count: 1,
                });
            }
        }
        if self.slots.len() as u64 > self.slot_capacity {
            self.slot_capacity = (self.slots.len() as u64).next_power_of_two();
            self.slot_buffer = vertex_buffer(device, "raa.baseline.slots", self.slot_capacity * 4);
        }
        if !self.slots.is_empty() {
            queue.write_buffer(&self.slot_buffer, 0, &u32_bytes(&self.slots));
        }

        // ---- lights and clusters
        let mut cluster_lights: Vec<ClusterLight> = Vec::new();
        let mut light_bytes = vec![0u8; MAX_LIGHTS * LIGHT_BYTES];
        let mut count = 0usize;
        for (_, _, l) in self.lights.world_lights() {
            if count >= MAX_LIGHTS {
                break;
            }
            let radiance = luma(l.color) * l.intensity;
            if !(radiance > 0.0) || !(l.range > 0.0) {
                continue;
            }
            let kind = match l.kind {
                LocalLightKind::Point | LocalLightKind::Area => 0.0,
                LocalLightKind::Spot => 1.0,
                LocalLightKind::Directional => 2.0,
            };
            let words = [
                l.position[0],
                l.position[1],
                l.position[2],
                l.range,
                l.color[0] * l.intensity,
                l.color[1] * l.intensity,
                l.color[2] * l.intensity,
                1.0 / (l.range * l.range),
                l.direction[0],
                l.direction[1],
                l.direction[2],
                (l.angle_deg.to_radians() * 0.5).cos(),
                (l.effective_inner_angle_deg().to_radians() * 0.5).cos(),
                kind,
                0.0,
                0.0,
            ];
            for (k, w) in words.iter().enumerate() {
                light_bytes[count * LIGHT_BYTES + k * 4..count * LIGHT_BYTES + k * 4 + 4]
                    .copy_from_slice(&w.to_le_bytes());
            }
            cluster_lights.push(ClusterLight {
                index: count as u32,
                position: l.position,
                range: l.range,
                directional: matches!(l.kind, LocalLightKind::Directional),
                radiance,
            });
            count += 1;
        }
        queue.write_buffer(&self.lights_ubo, 0, &light_bytes);
        let mut dims = self.cluster_dims;
        dims.cap = self.cap.min(self.cluster_dims.cap);
        let half = match self.camera.ortho_height {
            Some(h) => [0.5 * h * aspect, 0.5 * h],
            None => {
                let t = (self.camera.fov_y_deg.to_radians() * 0.5).tan();
                [t * aspect, t]
            }
        };
        let cview = ClusterView {
            view: view.cols,
            half,
            ortho: self.camera.ortho_height.is_some(),
            near: self.camera.near.max(0.01),
            far: self.camera.far,
        };
        // The texture keeps the full cap's layout; a lowered cap only fills fewer rows.
        let full = self.cluster_dims;
        let mut scratch = std::mem::take(&mut self.cluster_scratch);
        let refs = clusters::build(&full, &cview, &mut cluster_lights, &mut scratch);
        if dims.cap < full.cap {
            let w = full.width() as usize;
            for s in 0..full.slices as usize {
                let base = s * (full.cap as usize + 1) * w;
                for c in &mut scratch[base..base + w] {
                    *c = (*c).min(dims.cap);
                }
            }
        }
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.cluster_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &u32_bytes(&scratch),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(full.width() * 4),
                rows_per_image: Some(full.height()),
            },
            wgpu::Extent3d {
                width: full.width(),
                height: full.height(),
                depth_or_array_layers: 1,
            },
        );
        self.cluster_scratch = scratch;

        // ---- particles
        let amb = [0, 1, 2].map(|k| self.ambient.0[k] * self.ambient.1 + 0.02);
        self.particles.frame(
            dt_ms / 1000.0,
            self.time_s,
            self.opts.max_particles as usize,
            amb,
        );
        self.particle_bytes.clear();
        for p in self
            .particles
            .alpha
            .iter()
            .chain(self.particles.additive.iter())
        {
            ParticleGpu::write(p, &mut self.particle_bytes);
        }
        self.particle_alpha_count = self.particles.alpha.len() as u32;
        self.particle_add_count = self.particles.additive.len() as u32;
        let pcount = u64::from(self.particle_alpha_count + self.particle_add_count);
        if pcount > self.particle_capacity {
            self.particle_capacity = pcount.next_power_of_two();
            self.particle_buffer = vertex_buffer(
                device,
                "raa.baseline.particles",
                self.particle_capacity * 64,
            );
        }
        if pcount > 0 {
            queue.write_buffer(&self.particle_buffer, 0, &self.particle_bytes);
        }

        // ---- frame uniform
        let mut f: Vec<f32> = Vec::with_capacity(128);
        for mm in [&view_proj, &view, &proj, &inv_view_proj] {
            f.extend_from_slice(&mm.to_cols_array());
        }
        let (sd, sc, si) = self.sun;
        let sl = (sd[0] * sd[0] + sd[1] * sd[1] + sd[2] * sd[2])
            .sqrt()
            .max(1e-9);
        let sky = self.sky_colors();
        let env_diffuse = self.environment.0;
        // Hemisphere ambient (no GI, no AO on this path): the sky's share is halved for the sky a surface does not see and
        // desaturated (the full engine's bounce light greys it), and the sunlit ground bounces a little warm light upward.
        let flat = [0, 1, 2].map(|k| self.ambient.0[k] * self.ambient.1);
        let sky_l = luma(sky.3);
        let sky_amb = [0, 1, 2].map(|k| (sky_l + (sky.3[k] - sky_l) * 0.35) * env_diffuse * 0.32);
        let sun_e = si * (-sd[1] / sl).max(0.0);
        let bounce = [0, 1, 2].map(|k| sc[k] * sun_e * 0.035 * [1.0, 0.93, 0.82][k]);
        let ambient = [0, 1, 2].map(|k| flat[k] + sky_amb[k] + bounce[k] * 0.4);
        let ambient_down = [0, 1, 2].map(|k| flat[k] * 0.6 + sky_amb[k] * 0.2 + bounce[k]);
        let mut tone_flags = 0u32;
        if !self.surface_srgb {
            tone_flags |= 1;
        }
        if self.tone.dither {
            tone_flags |= 2;
        }
        let clip_scale = clusters::slice_scale(&full, cview.near, cview.far);
        f.extend_from_slice(&[eye[0], eye[1], eye[2], self.time_s]);
        f.extend_from_slice(&[sd[0] / sl, sd[1] / sl, sd[2] / sl, 0.0]);
        f.extend_from_slice(&[sc[0] * si, sc[1] * si, sc[2] * si, si]);
        f.extend_from_slice(&[ambient[0], ambient[1], ambient[2], 1.0]);
        f.extend_from_slice(&[
            size.0 as f32,
            size.1 as f32,
            1.0 / size.0 as f32,
            1.0 / size.1 as f32,
        ]);
        f.extend_from_slice(&[
            cview.near,
            cview.far,
            clip_scale,
            self.environment.1.min(1.0),
        ]);
        let mut bytes: Vec<u8> = f.iter().flat_map(|x| x.to_le_bytes()).collect();
        for u in [full.columns, full.rows, full.slices, dims.cap] {
            bytes.extend_from_slice(&u.to_le_bytes());
        }
        let mut g: Vec<f32> = Vec::with_capacity(40);
        g.extend_from_slice(&[
            self.tone.exposure_ev.exp2(),
            self.tone.mapper as f32,
            self.tone.look as f32,
            tone_flags as f32,
        ]);
        g.extend_from_slice(&[
            self.fog.density,
            self.fog.height_falloff,
            self.fog.base_height,
            self.fog.start,
        ]);
        g.extend_from_slice(&[
            self.fog.color[0],
            self.fog.color[1],
            self.fog.color[2],
            self.fog.inscatter,
        ]);
        g.extend_from_slice(&[
            self.background[0],
            self.background[1],
            self.background[2],
            if self.sky { 1.0 } else { 0.0 },
        ]);
        g.extend_from_slice(&[sky.0[0], sky.0[1], sky.0[2], 0.0]);
        g.extend_from_slice(&[sky.1[0], sky.1[1], sky.1[2], 0.0]);
        g.extend_from_slice(&[sky.2[0], sky.2[1], sky.2[2], 0.0]);
        g.extend_from_slice(&[0.0, self.atlas.levels() as f32, 0.0, 0.0]);
        g.extend_from_slice(&[ambient_down[0], ambient_down[1], ambient_down[2], 0.0]);
        match &fit {
            Some((m, offset, ..)) => {
                g.extend_from_slice(&m.to_cols_array());
                g.extend_from_slice(&[1.0, 1.0 / self.opts.shadow_size as f32, *offset, 0.0]);
            }
            None => {
                g.extend_from_slice(&Mat4::IDENTITY.to_cols_array());
                g.extend_from_slice(&[0.0; 4]);
            }
        }
        bytes.extend(g.iter().flat_map(|x| x.to_le_bytes()));
        debug_assert_eq!(bytes.len() as u64, FRAME_BYTES);
        queue.write_buffer(&self.frame_ubo, 0, &bytes);

        // ---- materials
        let needed = self.materials.len() as u64 + 1;
        if needed > self.material_capacity {
            self.material_capacity = needed.next_power_of_two();
            self.material_ubo = uniform_buffer(
                device,
                "raa.baseline.materials",
                self.material_stride * self.material_capacity,
            );
            self.group1 = None;
            self.materials_dirty = true;
        }
        if self.materials_dirty {
            let stride = self.material_stride as usize;
            let mut buf = vec![0u8; stride * needed as usize];
            let write = |buf: &mut [u8], i: usize, m: &Material| {
                buf[i * stride..i * stride + 256].copy_from_slice(&m.record);
                buf[i * stride + 260..i * stride + 264]
                    .copy_from_slice(&u32::from(m.tint_graph).to_le_bytes());
            };
            write(&mut buf, 0, &self.default_material);
            for (i, m) in self.materials.iter().enumerate() {
                if let Some(m) = m {
                    write(&mut buf, i + 1, m);
                }
            }
            queue.write_buffer(&self.material_ubo, 0, &buf);
            self.materials_dirty = false;
        }

        // ---- data textures
        let mut rebind = self.instance_tex.upload(device, queue, f32x4_bytes);
        rebind |= self.palette_tex.upload(device, queue, f32x4_bytes);
        rebind |= self.words_tex.upload(device, queue, u32_bytes);
        if rebind {
            self.group0 = None;
        }
        if self.group0.is_none() {
            self.group0 = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("raa.baseline.frame"),
                layout: &self.group0_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.frame_ubo.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.lights_ubo.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&self.cluster_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&self.instance_tex.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(&self.palette_tex.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(&self.words_tex.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::TextureView(&self.atlas.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: wgpu::BindingResource::TextureView(&self.atlas.rects_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: wgpu::BindingResource::TextureView(
                            self.shadow_map.as_ref().unwrap_or(&self.shadow_dummy),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: wgpu::BindingResource::Sampler(&self.shadow_sampler),
                    },
                ],
            }));
            // The shadow pass writes the map: its group holds the placeholder instead.
            self.group0_shadow = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("raa.baseline.frame.shadow"),
                layout: &self.group0_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.frame_ubo.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.lights_ubo.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&self.cluster_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&self.instance_tex.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(&self.palette_tex.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(&self.words_tex.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::TextureView(&self.atlas.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: wgpu::BindingResource::TextureView(&self.atlas.rects_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: wgpu::BindingResource::TextureView(&self.shadow_dummy),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: wgpu::BindingResource::Sampler(&self.shadow_sampler),
                    },
                ],
            }));
        }
        if self.group1.is_none() {
            self.group1 = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("raa.baseline.material"),
                layout: &self.group1_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.material_ubo,
                        offset: 0,
                        size: wgpu::BufferSize::new(MATERIAL_BYTES),
                    }),
                }],
            }));
        }
        let _ = self.atlas.size();
        self.stats = BaselineStats {
            draw_calls: self.batches.len() as u32
                + 1
                + u32::from(self.particle_alpha_count > 0)
                + u32::from(self.particle_add_count > 0),
            triangles,
            instances: visible,
            instances_total: self.instances.iter().flatten().count() as u32,
            lights: count as u32,
            light_refs: refs,
            particles: pcount as u32,
            render_scale: self.scale,
            scale_ceiling: self.scale_ceiling,
            internal_size: size,
            msaa: self.samples,
            lights_per_cluster: dims.cap,
            frame_ms: self.frame_ema,
            pipelines: self.pipelines.len() as u32,
            shadow_draws: self.shadow_batches.len() as u32,
            ..BaselineStats::default()
        };
        Ok(())
    }

    /// Sky zenith, horizon, ground and the average sky radiance (ambient term), from the sun.
    fn sky_colors(&self) -> ([f32; 3], [f32; 3], [f32; 3], [f32; 3]) {
        if !self.sky {
            return ([0.0; 3], [0.0; 3], [0.0; 3], [0.0; 3]);
        }
        let (d, c, i) = self.sun;
        let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-9);
        let elevation = -d[1] / l;
        let day = ((elevation + 0.1) / 0.4).clamp(0.0, 1.0);
        let day = day * day * (3.0 - 2.0 * day);
        let sun = (luma(c) * i).max(0.0);
        let night_zenith = [0.0006, 0.0009, 0.0018];
        let night_horizon = [0.0012, 0.0015, 0.0022];
        let day_zenith = [0.18, 0.34, 0.75].map(|x| x * sun * 0.35);
        let day_horizon = [0.55, 0.62, 0.72].map(|x| x * sun * 0.35);
        let warm = 1.0 - ((elevation - 0.05) / 0.25).clamp(0.0, 1.0);
        let dusk = [1.0, 0.55, 0.3].map(|x| x * sun * 0.25 * warm);
        let mix = |a: [f32; 3], b: [f32; 3]| [0, 1, 2].map(|k| a[k] + (b[k] - a[k]) * day);
        let zenith = mix(night_zenith, day_zenith);
        let horizon = [0, 1, 2].map(|k| mix(night_horizon, day_horizon)[k] + dusk[k] * day);
        let ground = horizon.map(|x| x * 0.3);
        let average = [0, 1, 2].map(|k| 0.5 * zenith[k] + 0.35 * horizon[k] + 0.15 * ground[k]);
        (zenith, horizon, ground, average)
    }

    /// Records the frame into `encoder`, presenting into `backbuffer` (the surface size).
    pub fn record(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        backbuffer: &wgpu::TextureView,
    ) {
        let (Some(targets), Some(group0), Some(group1)) =
            (&self.targets, &self.group0, &self.group1)
        else {
            return;
        };
        if let (true, Some(map), Some(group0_shadow)) =
            (self.shadow_on, &self.shadow_map, &self.group0_shadow)
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("raa.baseline.shadow"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: map,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, Some(group0_shadow), &[]);
            pass.set_bind_group(1, Some(group1), &[0]);
            for b in &self.shadow_batches {
                let (Some(pipeline), Some(mesh)) = (
                    self.shadow_pipelines.get(&b.key.skinned),
                    self.meshes
                        .get(b.mesh as usize - 1)
                        .and_then(Option::as_ref),
                ) else {
                    continue;
                };
                let sub = &mesh.subs[b.sub as usize];
                pass.set_pipeline(pipeline);
                pass.set_vertex_buffer(0, mesh.vertices.slice(..));
                pass.set_vertex_buffer(1, mesh.colors.slice(..));
                pass.set_vertex_buffer(2, self.slot_buffer.slice(u64::from(b.first) * 4..));
                if b.key.skinned {
                    let Some(skin) = &mesh.skin else { continue };
                    pass.set_vertex_buffer(3, skin.slice(..));
                }
                pass.set_index_buffer(mesh.indices.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(sub.first..sub.first + sub.count, 0, 0..b.count);
            }
        }
        let target = targets.scaled.as_ref().unwrap_or(backbuffer);
        let (view, resolve) = match &targets.msaa {
            Some(m) => (m, Some(target)),
            None => (target, None),
        };
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("raa.baseline.forward"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: resolve,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: if resolve.is_some() {
                            wgpu::StoreOp::Discard
                        } else {
                            wgpu::StoreOp::Store
                        },
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, Some(group0), &[]);
            pass.set_vertex_buffer(2, self.slot_buffer.slice(..));
            let stride = self.material_stride;
            let draw_batch = |pass: &mut wgpu::RenderPass<'_>, b: &Batch| {
                let (Some(pipeline), Some(mesh)) = (
                    self.pipelines.get(&b.key),
                    self.meshes
                        .get(b.mesh as usize - 1)
                        .and_then(Option::as_ref),
                ) else {
                    return;
                };
                let sub = &mesh.subs[b.sub as usize];
                pass.set_pipeline(pipeline);
                pass.set_bind_group(1, Some(group1), &[(u64::from(b.material) * stride) as u32]);
                pass.set_vertex_buffer(0, mesh.vertices.slice(..));
                pass.set_vertex_buffer(1, mesh.colors.slice(..));
                pass.set_vertex_buffer(2, self.slot_buffer.slice(u64::from(b.first) * 4..));
                if b.key.skinned {
                    if let Some(skin) = &mesh.skin {
                        pass.set_vertex_buffer(3, skin.slice(..));
                    }
                }
                pass.set_index_buffer(mesh.indices.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(sub.first..sub.first + sub.count, 0, 0..b.count);
            };
            let split = self.transparent_from.min(self.batches.len());
            for b in &self.batches[..split] {
                draw_batch(&mut pass, b);
            }
            // The sky (or the flat background) fills every pixel the geometry left at depth 1.
            pass.set_pipeline(&self.sky_pipeline);
            pass.set_bind_group(1, Some(group1), &[0]);
            pass.draw(0..3, 0..1);
            for b in &self.batches[split..] {
                draw_batch(&mut pass, b);
            }
            if self.particle_alpha_count > 0 {
                pass.set_pipeline(&self.particle_alpha);
                pass.set_bind_group(1, Some(group1), &[0]);
                pass.set_vertex_buffer(0, self.particle_buffer.slice(..));
                pass.draw(0..6, 0..self.particle_alpha_count);
            }
            if self.particle_add_count > 0 {
                pass.set_pipeline(&self.particle_add);
                pass.set_bind_group(1, Some(group1), &[0]);
                pass.set_vertex_buffer(
                    0,
                    self.particle_buffer
                        .slice(u64::from(self.particle_alpha_count) * 64..),
                );
                pass.draw(0..6, 0..self.particle_add_count);
            }
        }
        if let Some(scaled) = &targets.scaled {
            self.blitter.copy(device, encoder, scaled, backbuffer);
        }
    }
}
