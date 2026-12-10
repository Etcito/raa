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
use crate::config::{AmbientMode, BakedMode, BaselineConfig, LookSource, Pcf, SkyMode};
use crate::particles::{ParticleGpu, Particles};
use crate::post::PostChain;
use crate::shader;
use crate::shadow_merge::{self, MemberState, MergedDraw, ShadowMerge, ShadowSource};

const DATA_WIDTH: u32 = 2048;
const INSTANCE_TEXELS: u32 = 16;
const FRAME_BYTES: u64 = 832;
const LIGHT_BYTES: usize = 64;
const MAX_LIGHTS: usize = 256;
const MATERIAL_BYTES: u64 = 272;
const MATERIAL_DATA_RESERVED: usize = 4;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth24Plus;
const SHADOW_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// Depth the sun's map reaches behind the shaded volume (casters between the sun and the view).
const SHADOW_BACK_M: f32 = 120.0;
/// Shadow pipelines: the sun's (far) cascade, the near cascade, the spot light's map.
const SHADOW_SUN: u8 = 0;
const SHADOW_NEAR: u8 = 1;
const SHADOW_SPOT: u8 = 2;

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

impl BaselineOptions {
    /// The creation options a configuration sets (a WebGL2 render graph's `gl.*` settings).
    pub fn from_config(cfg: &BaselineConfig) -> Self {
        BaselineOptions {
            msaa: cfg.forward.msaa,
            atlas_size: cfg.materials.atlas_size,
            lights_per_cluster: cfg.forward.lights_per_cluster,
            max_particles: cfg.particles.max_particles,
            auto_scale: cfg.governor.auto,
            frame_budget_ms: cfg.governor.frame_budget_ms,
            min_scale: cfg.governor.min_scale,
            shadow_size: if cfg.sun_shadow.enabled {
                cfg.sun_shadow.size
            } else {
                0
            },
            shadow_distance: cfg.sun_shadow.distance,
            texture_max_side: cfg.materials.texture_max_side,
        }
    }

    /// The configuration of these options: `BaselineConfig::default()` with the option fields replaced (what the
    /// renderer runs before any `set_config`, and what clearing a render graph returns to).
    pub fn to_config(&self) -> BaselineConfig {
        let mut cfg = BaselineConfig::default();
        cfg.forward.msaa = if self.msaa >= 4 { 4 } else { 1 };
        cfg.materials.atlas_size = self.atlas_size;
        cfg.materials.texture_max_side = self.texture_max_side;
        cfg.forward.lights_per_cluster = self.lights_per_cluster.clamp(1, 32);
        cfg.particles.max_particles = self.max_particles;
        cfg.governor.auto = self.auto_scale;
        cfg.governor.frame_budget_ms = self.frame_budget_ms;
        cfg.governor.min_scale = self.min_scale;
        cfg.sun_shadow.enabled = self.shadow_size >= 256;
        if cfg.sun_shadow.enabled {
            cfg.sun_shadow.size = self.shadow_size;
        }
        cfg.sun_shadow.distance = self.shadow_distance;
        cfg
    }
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
    /// Post passes recorded this frame (0 = the forward pass writes the backbuffer or the scaled target).
    pub post_passes: u32,
    /// Bloom downsample levels (0 = no bloom).
    pub bloom_levels: u32,
    pub fxaa: bool,
    pub grade: bool,
    /// Sun shadow cascades drawn this frame (0 = no sun shadow).
    pub shadow_cascades: u32,
    /// The spot light shadow map was drawn this frame.
    pub spot_shadow: bool,
    /// Draw calls of the spot shadow pass.
    pub spot_shadow_draws: u32,
    /// Instances drawn with baked lighting.
    pub baked_instances: u32,
    /// Instances lit by the baked probe grid's ambient cubes.
    pub probe_instances: u32,
    /// Meshes with CPU rigid debris, and their released chips.
    pub debris_meshes: u32,
    pub debris_chips: u32,
    /// Draws of hidden instances on the null row so far (`prime_reps`).
    pub primed_draws: u32,
    /// Merged static shadow caster cells (S52.4) and the instances they hold.
    pub shadow_merged_cells: u32,
    pub shadow_merged_members: u32,
    /// Merged cells built since the engine started, and merged members drawn per instance this frame (moved or hidden).
    pub shadow_merged_rebuilds: u32,
    pub shadow_merged_gaps: u32,
}

/// What [`Baseline::set_config`] did.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ConfigApplied {
    /// Fields that differ from the engine's creation and only a new engine applies (`materials.atlas_size`,
    /// `materials.texture_max_side`); everything else applied.
    pub needs_new_engine: Vec<&'static str>,
    /// GPU resource groups rebuilt (render targets and pipelines for MSAA, shadow maps, the cluster table, the post chain).
    pub rebuilt: u32,
}

/// A baked probe grid (gl.baked probes): one ambient cube per probe, linear, in the units of the baked vertex light.
#[derive(Clone, Debug, PartialEq)]
pub struct BakedProbes {
    pub origin: [f32; 3],
    pub spacing: [f32; 3],
    pub dims: [u32; 3],
    /// dims[0] x dims[1] x dims[2] x 18 floats: +X, -X, +Y, -Y, +Z, -Z rgb per probe, probe x + nx * (y + ny * z).
    pub cubes: Vec<f32>,
}

impl BakedProbes {
    /// The trilinear ambient cube at `p` (clamped to the grid), 6 rgb.
    fn sample(&self, p: [f32; 3]) -> [[f32; 3]; 6] {
        let mut i0 = [0usize; 3];
        let mut i1 = [0usize; 3];
        let mut f = [0.0f32; 3];
        for k in 0..3 {
            let n = self.dims[k].max(1) as usize;
            let g = ((p[k] - self.origin[k]) / self.spacing[k]).clamp(0.0, (n - 1) as f32);
            let g = if g.is_finite() { g } else { 0.0 };
            i0[k] = (g.floor() as usize).min(n - 1);
            i1[k] = (i0[k] + 1).min(n - 1);
            f[k] = g - i0[k] as f32;
        }
        let (nx, ny) = (self.dims[0] as usize, self.dims[1] as usize);
        let mut out = [[0.0f32; 3]; 6];
        for corner in 0..8 {
            let pick = |k: usize| if corner >> k & 1 == 1 { (i1[k], f[k]) } else { (i0[k], 1.0 - f[k]) };
            let ((x, wx), (y, wy), (z, wz)) = (pick(0), pick(1), pick(2));
            let w = wx * wy * wz;
            if w <= 0.0 {
                continue;
            }
            let base = (x + nx * (y + ny * z)) * 18;
            for (face, o) in out.iter_mut().enumerate() {
                for (c, v) in o.iter_mut().enumerate() {
                    *v += self.cubes[base + face * 3 + c] * w;
                }
            }
        }
        out
    }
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
    vertex_count: u32,
    /// Generation of the geometry (a merged shadow cell holds a copy of it: S52.4).
    uid: u64,
    /// The CPU positions and indices merged shadow cells are built from (unskinned meshes, within `SOURCE_BYTES_CAP`).
    shadow_src: Option<Arc<ShadowSource>>,
}

/// The buffers of one merged shadow cell (world positions, 12 bytes a vertex; u32 indices).
struct MergedGpu {
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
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
    /// Per-vertex baked light (RGBM8 vertex buffers of the mesh's vertex count when set).
    baked: Option<BakedLight>,
    /// The ambient cube of a probe-lit instance (+X, -X, +Y, -Y, +Z, -Z), and the key it was sampled for.
    probe: Option<[[f32; 3]; 6]>,
    probe_key: Option<([u32; 3], u64)>,
}

struct BakedLight {
    has_indirect: bool,
    has_direct: bool,
    indirect: Option<wgpu::Buffer>,
    direct: Option<wgpu::Buffer>,
    /// Bytes set since the last frame (uploaded by `prepare`: the setter has no GPU context).
    pending: Option<(Option<Vec<u8>>, Option<Vec<u8>>)>,
    vertex_count: u32,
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
    /// Reads the baked vertex light (locations 8 and 9).
    baked: bool,
}

struct Targets {
    size: (u32, u32),
    depth: wgpu::TextureView,
    msaa: Option<wgpu::TextureView>,
    scaled: Option<wgpu::TextureView>,
    /// The post chain draws the output (no `scaled` target: its LDR target takes the forward pass).
    post: bool,
}

#[derive(Clone, Copy)]
struct DrawItem {
    key: PipelineKey,
    mesh: u32,
    sub: u32,
    material: u32,
    slot: u32,
    depth: f32,
    /// The instance handle of a baked draw (its own vertex buffers: never batched with another instance), else 0.
    bake: u32,
}

struct Batch {
    key: PipelineKey,
    mesh: u32,
    sub: u32,
    material: u32,
    first: u32,
    count: u32,
    bake: u32,
}

/// Scene and GPU state of the baseline path.
pub struct Baseline {
    opts: BaselineOptions,
    /// The configuration in force (`set_config`; at creation the options' configuration).
    cfg: BaselineConfig,
    /// The configuration of the creation options (what clearing a render graph returns to).
    created: BaselineConfig,
    /// The host's `set_render_scale` ceiling and `set_auto_scale` (None until the host calls it: the config decides).
    host_scale: f32,
    host_auto: Option<bool>,
    surface_format: wgpu::TextureFormat,
    surface_srgb: bool,
    samples: u32,
    // ---- scene
    fns: MaterialFnRegistry,
    composer: raa_shader::Composer,
    fn_wgsl: HashMap<u32, String>,
    failed_fns: HashSet<u32>,
    meshes: Vec<Option<Mesh>>,
    /// The interleaved vertices of the latest unskinned meshes (`startMeshDebris` reads its rest geometry here: the
    /// GPU copy cannot be read back under WebGL2). Bounded by `RETAINED_MESHES` / `RETAINED_BYTES`.
    retained: std::collections::VecDeque<(u32, Vec<f32>)>,
    /// CPU rigid debris of meshes (crate::debris), keyed by mesh handle, with the mesh's interleaved vertices.
    debris: HashMap<u32, crate::debris::CpuDebris>,
    /// Instances whose pipelines are created at the next prepare even when hidden or culled (`key_scan_all`: every
    /// instance): revealing an instance or turning towards it never compiles a pipeline mid-play (a GL link can take
    /// 100+ ms on ANGLE).
    key_scan: Vec<u32>,
    key_scan_all: bool,
    /// (pipeline key, mesh) pairs the forward pass has drawn, and one hidden instance (handle, sub, material index) of
    /// each pair not drawn yet: that instance is drawn once on a null instance row (a zero transform, no fragment), so
    /// the GL driver links the program and makes the mesh's buffers resident before the instance is revealed (ANGLE does
    /// this at the first draw: a 150-220 ms stall measured on Windows Chrome when a hidden debris mesh was first shown).
    drawn_keys: HashSet<(PipelineKey, u32)>,
    prime_reps: HashMap<(PipelineKey, u32), (u32, u32, u32, bool)>,
    primed_draws: u32,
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
    /// The side of one sun cascade in the map (the map is `cascades` sides wide).
    sun_size: u32,
    sun_cascades: u32,
    shadow_dummy: wgpu::TextureView,
    shadow_sampler: wgpu::Sampler,
    group0_shadow: Option<wgpu::BindGroup>,
    shadow_pipelines: HashMap<(bool, u8), wgpu::RenderPipeline>,
    shadow_batches: Vec<Batch>,
    shadow_near_batches: Vec<Batch>,
    shadow_on: bool,
    near_on: bool,
    spot_map: Option<(wgpu::TextureView, u32)>,
    spot_batches: Vec<Batch>,
    spot_on: bool,
    /// Merged static shadow casters (crate::shadow_merge), the world-position shadow pipelines that draw them (by
    /// `which`), this frame's merged draws per shadow map, pipelines not drawn yet (one degenerate draw links them) and
    /// the three-vertex buffer of that draw.
    shadow_merge: ShadowMerge<MergedGpu>,
    merged_pipelines: HashMap<u8, wgpu::RenderPipeline>,
    merged_draws: [Vec<MergedDraw>; 3],
    merged_prime: [bool; 3],
    prime_vertices: wgpu::Buffer,
    mesh_uid: u64,
    shadow_src_bytes: usize,
    probes: Option<BakedProbes>,
    probes_gen: u64,
    post: Option<PostChain>,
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

fn solver_identity() -> [f32; 16] {
    [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
}

/// Floats of one interleaved vertex: position, normal, uv, tangent.
const VERTEX_FLOATS: usize = 12;
/// Meshes whose rest vertices stay readable for `start_mesh_debris`, and their total bytes.
const RETAINED_MESHES: usize = 64;
const RETAINED_BYTES: usize = 48 << 20;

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

/// A bounding sphere (`c`, `r`) meets a sun shadow volume (`Baseline::sun_shadow_fit`: its basis, light-space centre
/// and radius; casters up to `SHADOW_BACK_M` towards the sun).
fn in_sun_volume(fit: &Option<(Mat4, f32, [[f32; 3]; 3], [f32; 3], f32)>, c: [f32; 3], r: f32) -> bool {
    fit.as_ref().is_some_and(|(_, _, basis, lc, lr)| {
        let d = |a: [f32; 3]| a[0] * c[0] + a[1] * c[1] + a[2] * c[2];
        (d(basis[0]) - lc[0]).abs() < lr + r
            && (d(basis[1]) - lc[1]).abs() < lr + r
            && d(basis[2]) > lc[2] - lr - SHADOW_BACK_M - r
            && d(basis[2]) < lc[2] + lr + r
    })
}

/// A bounding sphere meets the shadow-casting spot's range.
fn in_spot_volume(fit: &Option<(Mat4, u32, [f32; 3], f32, f32)>, c: [f32; 3], r: f32) -> bool {
    fit.as_ref().is_some_and(|(_, _, p, range, _)| {
        (c[0] - p[0]).powi(2) + (c[1] - p[1]).powi(2) + (c[2] - p[2]).powi(2) < (range + r).powi(2)
    })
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

/// A depth map the shadow passes render and the forward pass samples with a comparison sampler.
fn depth_map(device: &wgpu::Device, width: u32, height: u32, label: &str) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SHADOW_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&wgpu::TextureViewDescriptor::default())
}

/// The sun's map: `cascades` squares of `size` side by side (each clamped so the map fits the device), or none when
/// `size` < 256. Returns the map and the side of one cascade.
fn sun_map(device: &wgpu::Device, size: u32, cascades: u32) -> (Option<wgpu::TextureView>, u32) {
    let max = device.limits().max_texture_dimension_2d;
    let side = size.min(max / cascades.max(1));
    if side < 256 {
        return (None, side);
    }
    (
        Some(depth_map(device, side * cascades, side, "raa.baseline.shadow_map")),
        side,
    )
}

/// The sky and particle pipelines (rebuilt when the MSAA sample count changes).
fn fixed_pipelines(
    device: &wgpu::Device,
    pipeline_layout: &wgpu::PipelineLayout,
    surface_format: wgpu::TextureFormat,
    samples: u32,
) -> Result<(wgpu::RenderPipeline, wgpu::RenderPipeline, wgpu::RenderPipeline), RaaError> {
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
    let sky_src = shader::sky_module();
    let sky_module = checked_module(device, "raa.baseline.sky", &sky_src)
        .map_err(|e| err("baseline.shader", format!("sky: {e}")))?;
    let sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("raa.baseline.sky"),
        layout: Some(pipeline_layout),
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
            layout: Some(pipeline_layout),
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
    Ok((sky_pipeline, particle_alpha, particle_add))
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
        for b in crate::liquids::BASELINE_BUILTINS {
            fns.register_builtin(b.name, b.wgsl)
                .map_err(|e| err("material.fn_invalid", e.message))?;
        }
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
                tex_entry(11, wgpu::TextureSampleType::Depth),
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
        let depth_texture = |size: u32, label: &str| depth_map(device, size, size, label);
        let sun_cascades = opts.to_config().sun_shadow.cascades.clamp(1, 2);
        let (shadow_map, sun_size) = sun_map(device, opts.shadow_size, sun_cascades);
        let shadow_dummy = depth_texture(1, "raa.baseline.shadow_placeholder");
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("raa.baseline.shadow_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let (sky_pipeline, particle_alpha, particle_add) =
            fixed_pipelines(device, &pipeline_layout, surface_format, samples)?;
        let mut default_record = Vec::with_capacity(256);
        SurfaceMaterial::default().write_gpu(&mut default_record);
        let mut record = [0u8; 256];
        record.copy_from_slice(&default_record[..256]);
        let blitter = wgpu::util::TextureBlitterBuilder::new(device, surface_format)
            .sample_type(wgpu::FilterMode::Linear)
            .build();
        let created = opts.to_config();
        let mut b = Baseline {
            opts,
            cfg: created,
            created,
            host_scale: 1.0,
            host_auto: None,
            surface_format,
            surface_srgb,
            samples,
            fns,
            composer: raa_lit::default_composer(),
            fn_wgsl: HashMap::new(),
            failed_fns: HashSet::new(),
            meshes: Vec::new(),
            retained: std::collections::VecDeque::new(),
            debris: HashMap::new(),
            key_scan: Vec::new(),
            key_scan_all: false,
            drawn_keys: HashSet::new(),
            prime_reps: HashMap::new(),
            primed_draws: 0,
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
            sun_size,
            sun_cascades,
            shadow_dummy,
            shadow_sampler,
            group0_shadow: None,
            shadow_pipelines: HashMap::new(),
            shadow_batches: Vec::new(),
            shadow_near_batches: Vec::new(),
            shadow_on: false,
            near_on: false,
            spot_map: None,
            spot_batches: Vec::new(),
            spot_on: false,
            shadow_merge: ShadowMerge::default(),
            merged_pipelines: HashMap::new(),
            merged_draws: [Vec::new(), Vec::new(), Vec::new()],
            merged_prime: [false; 3],
            prime_vertices: vertex_buffer(device, "raa.baseline.shadow_prime", 36),
            mesh_uid: 0,
            shadow_src_bytes: 0,
            probes: None,
            probes_gen: 0,
            post: None,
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
        let before = (slot.function, slot.transparent, slot.double_sided, slot.hidden);
        *slot = Self::material_from(m);
        slot.tint_graph = tint_graph;
        let f = slot.function;
        // A change of pipeline key (function, blending, sides, hidden) re-checks every instance's pipelines.
        self.key_scan_all |= before != (slot.function, slot.transparent, slot.double_sided, slot.hidden);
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
        let (mut m, v) = self.upload_mesh(gpu, mesh, skin, None)?;
        self.account_source(&mut m, None);
        self.meshes.push(Some(m));
        let handle = self.meshes.len() as u32;
        self.retain(handle, v);
        Ok(handle)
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
        // The buffers are rewritten in place when they are large enough: a new GL buffer is made resident at its first
        // draw (ANGLE), a 50-200 ms stall for a large mesh, where an in-place write is not.
        let prev = self.meshes[handle as usize - 1].take();
        let (mut m, v) = match self.upload_mesh(gpu, mesh, skin, prev.as_ref()) {
            Ok(r) => r,
            Err(e) => {
                self.meshes[handle as usize - 1] = prev;
                return Err(e);
            }
        };
        self.account_source(&mut m, prev.as_ref());
        self.meshes[handle as usize - 1] = Some(m);
        self.debris.remove(&handle);
        self.retained.retain(|(h, _)| *h != handle);
        self.retain(handle, v);
        // New buffers (or a new skin) are primed again for the hidden instances of the mesh.
        self.drawn_keys.retain(|(_, m)| *m != handle);
        let users: Vec<u32> = self
            .instances
            .iter()
            .enumerate()
            .filter(|(_, i)| i.as_ref().is_some_and(|i| i.mesh == handle))
            .map(|(h, _)| h as u32 + 1)
            .collect();
        self.key_scan.extend(users);
        Ok(())
    }

    pub fn remove_mesh(&mut self, handle: u32) -> Result<(), RaaError> {
        self.debris.remove(&handle);
        self.drawn_keys.retain(|(_, m)| *m != handle);
        self.retained.retain(|(h, _)| *h != handle);
        let removed = self
            .meshes
            .get_mut((handle as usize).wrapping_sub(1))
            .and_then(Option::take)
            .ok_or_else(|| unknown("mesh", handle))?;
        self.shadow_src_bytes -= removed.shadow_src.as_ref().map_or(0, |s| s.bytes());
        Ok(())
    }

    /// Keeps `m`'s shadow source within `SOURCE_BYTES_CAP` (`prev` the mesh it replaces).
    fn account_source(&mut self, m: &mut Mesh, prev: Option<&Mesh>) {
        self.shadow_src_bytes -= prev.and_then(|p| p.shadow_src.as_ref()).map_or(0, |s| s.bytes());
        let bytes = m.shadow_src.as_ref().map_or(0, |s| s.bytes());
        if self.shadow_src_bytes + bytes > shadow_merge::SOURCE_BYTES_CAP {
            m.shadow_src = None;
        } else {
            self.shadow_src_bytes += bytes;
        }
    }

    pub fn has_mesh(&self, handle: u32) -> bool {
        self.meshes
            .get((handle as usize).wrapping_sub(1))
            .is_some_and(Option::is_some)
    }

    /// Vertices of `mesh` (the length a baked light buffer of an instance of it must have, in RGBM8 texels), or None.
    pub fn mesh_vertex_count(&self, handle: u32) -> Option<u32> {
        self.meshes
            .get((handle as usize).wrapping_sub(1))
            .and_then(Option::as_ref)
            .map(|m| m.vertex_count)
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
        prev: Option<&Mesh>,
    ) -> Result<(Mesh, Option<Vec<f32>>), RaaError> {
        let device = gpu.device();
        let queue = gpu.queue();
        // `prev`'s buffer when it is at least `size` bytes (vertex streams must match exactly: a draw reads them whole).
        let reuse = |b: Option<&wgpu::Buffer>, size: u64, exact: bool| {
            b.filter(|b| if exact { b.size() == size.max(16) } else { b.size() >= size.max(16) }).cloned()
        };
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
        let vertices = reuse(prev.map(|m| &m.vertices), v.len() as u64, true)
            .unwrap_or_else(|| vertex_buffer(device, "raa.baseline.mesh.vertices", v.len() as u64));
        queue.write_buffer(&vertices, 0, &v);
        let color_buffer = reuse(prev.map(|m| &m.colors), colors.len() as u64, true)
            .unwrap_or_else(|| vertex_buffer(device, "raa.baseline.mesh.colors", colors.len() as u64));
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
                let b = reuse(prev.and_then(|m| m.skin.as_ref()), s.len() as u64, true)
                    .unwrap_or_else(|| vertex_buffer(device, "raa.baseline.mesh.skin", s.len() as u64));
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
        let indices = reuse(prev.map(|m| &m.indices), idx.len() as u64 * 4, false).unwrap_or_else(|| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("raa.baseline.mesh.indices"),
                size: (idx.len() as u64 * 4).max(16),
                usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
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
        let shadow_src = if skin_buffer.is_none() {
            ShadowSource::new(
                &mesh.base.positions,
                idx,
                subs.iter().map(|s| (s.first, s.count)).collect(),
            )
            .map(Arc::new)
        } else {
            None
        };
        self.mesh_uid += 1;
        let retained = (skin_buffer.is_none() && v.len() <= RETAINED_BYTES / 2).then(|| {
            v.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
        });
        Ok((
            Mesh {
                vertices,
                colors: color_buffer,
                skin: skin_buffer,
                indices,
                subs,
                largest,
                center,
                radius,
                joints,
                vertex_count: n as u32,
                uid: self.mesh_uid,
                shadow_src,
            },
            retained,
        ))
    }

    fn retain(&mut self, handle: u32, vertices: Option<Vec<f32>>) {
        let Some(vertices) = vertices else { return };
        self.retained.push_back((handle, vertices));
        let mut bytes: usize = self.retained.iter().map(|(_, v)| v.len() * 4).sum();
        while self.retained.len() > RETAINED_MESHES || bytes > RETAINED_BYTES {
            let Some((_, v)) = self.retained.pop_front() else { break };
            bytes -= v.len() * 4;
        }
    }

    // ------------------------------------------------------------------ mesh debris (CPU, crate::debris)

    /// Starts rigid debris on `mesh` (an unskinned mesh added just before: its rest vertices must still be retained),
    /// with the full engine's `startMeshDebris` arguments and refusals. The mesh becomes a rigidly skinned mesh (each
    /// vertex bound to its chip with weight 1); a step writes one joint per chip into the palette of every instance that
    /// draws it, so the vertices are never rewritten. Internal faces of unbroken resident cells stay drawn (they lie inside
    /// the solid; the full engine collapses them to save overdraw).
    pub fn start_mesh_debris(
        &mut self,
        gpu: &GpuContext,
        mesh: u32,
        owners: &[u32],
        centers: &[f32],
        impact: &[f32],
        neighbors: Option<&[u32]>,
    ) -> Result<(), RaaError> {
        let m = self
            .meshes
            .get((mesh as usize).wrapping_sub(1))
            .and_then(Option::as_ref)
            .ok_or_else(|| unknown("mesh", mesh))?;
        if m.skin.is_some() {
            return Err(err("api.invalid_argument", "startMeshDebris requires an unskinned addMesh mesh"));
        }
        if self.debris.contains_key(&mesh) {
            return Err(err("api.invalid_argument", "mesh debris already started"));
        }
        let vertices = self
            .retained
            .iter()
            .find(|(h, _)| *h == mesh)
            .map(|(_, v)| v)
            .ok_or_else(|| err("api.invalid_argument", "missing mesh rest positions"))?;
        let positions: Vec<[f32; 3]> = vertices.chunks_exact(VERTEX_FLOATS).map(|v| [v[0], v[1], v[2]]).collect();
        let normals: Vec<[f32; 3]> = vertices.chunks_exact(VERTEX_FLOATS).map(|v| [v[3], v[4], v[5]]).collect();
        let solver = crate::debris::CpuDebris::new(&positions, &normals, owners, centers, impact, neighbors)?;
        self.retained.retain(|(h, _)| *h != mesh);
        let mut skin = Vec::with_capacity(owners.len() * 24);
        for &chip in owners {
            skin.extend_from_slice(&(chip as u16).to_le_bytes());
            skin.extend_from_slice(&[0; 6]);
            skin.extend_from_slice(&1.0f32.to_le_bytes());
            skin.extend_from_slice(&[0; 12]);
        }
        let buffer = vertex_buffer(gpu.device(), "raa.baseline.mesh.debris_skin", skin.len() as u64);
        gpu.queue().write_buffer(&buffer, 0, &skin);
        let (lo, hi) = solver.bounds();
        let m = self.meshes[mesh as usize - 1].as_mut().expect("checked above");
        m.skin = Some(buffer);
        self.shadow_src_bytes -= m.shadow_src.take().map_or(0, |s| s.bytes());
        m.joints = solver.chips() as u32;
        m.center = [0, 1, 2].map(|k| 0.5 * (lo[k] + hi[k]));
        // The skinned draw path pads the radius by 1.5: the travel box already bounds every pose.
        m.radius = 0.5 * ((hi[0] - lo[0]).powi(2) + (hi[1] - lo[1]).powi(2) + (hi[2] - lo[2]).powi(2)).sqrt() / 1.5;
        self.debris.insert(mesh, solver);
        self.key_scan_all = true;
        // Every instance draws skinned at the rest pose from now on (the same pipeline as once the chips move).
        let targets: Vec<u32> = self
            .instances
            .iter()
            .enumerate()
            .filter(|(_, i)| i.as_ref().is_some_and(|i| i.mesh == mesh))
            .map(|(h, _)| h as u32 + 1)
            .collect();
        for h in targets {
            self.debris_rest_palette(h)?;
        }
        Ok(())
    }

    /// Gives instance `h` of a debris mesh a palette at the rest pose (identity per chip), when it has none yet.
    fn debris_rest_palette(&mut self, h: u32) -> Result<(), RaaError> {
        let mesh = self.instance(h)?.mesh;
        let Some(joints) = self.debris.get(&mesh).map(|s| s.chips()) else { return Ok(()) };
        if self.instance(h)?.palette.is_some_and(|(_, count)| count == joints as u32) {
            return Ok(());
        }
        let first = self.palette_base(h, joints as u32)? as usize * 3;
        let m = solver_identity();
        for j in 0..joints {
            for r in 0..3 {
                self.palette_tex.data[first + j * 3 + r] = [m[r], m[4 + r], m[8 + r], m[12 + r]];
            }
        }
        self.palette_tex.mark(first, joints * 3);
        Ok(())
    }

    /// Queues `cells` of resident local debris for release at the next step.
    pub fn activate_mesh_debris(&mut self, mesh: u32, cells: &[u32], impact: &[f32]) -> Result<(), RaaError> {
        let solver = self
            .debris
            .get_mut(&mesh)
            .filter(|s| s.localized())
            .ok_or_else(|| err("api.invalid_argument", "mesh has no resident local debris"))?;
        solver.activate(cells, impact)
    }

    /// Advances the debris of `mesh` by `dt_seconds` and writes the chips' poses into the palettes of its instances.
    pub fn step_mesh_debris(&mut self, mesh: u32, dt_seconds: f32) -> Result<(), RaaError> {
        if !self.has_mesh(mesh) {
            return Err(unknown("mesh", mesh));
        }
        if !dt_seconds.is_finite() || !(0.0..=0.1).contains(&dt_seconds) {
            return Err(err("api.invalid_argument", "debris timestep must be finite and in [0, 0.1] seconds"));
        }
        let solver = self
            .debris
            .get_mut(&mesh)
            .ok_or_else(|| err("api.invalid_argument", "mesh debris has not started"))?;
        let changed = solver.step(dt_seconds)?;
        let instances: Vec<u32> = self
            .instances
            .iter()
            .enumerate()
            .filter(|(_, i)| i.as_ref().is_some_and(|i| i.mesh == mesh && i.palette.is_none()))
            .map(|(h, _)| h as u32 + 1)
            .collect();
        if changed.is_empty() && instances.is_empty() {
            return Ok(());
        }
        let solver = &self.debris[&mesh];
        let joints = solver.chips();
        // A new instance gets every chip; otherwise only the chips that moved are written.
        let all: Vec<u32>;
        let chips = if instances.is_empty() {
            &changed
        } else {
            all = (0..joints as u32).collect();
            &all
        };
        let poses: Vec<(usize, [f32; 16])> = chips.iter().map(|&c| (c as usize, solver.chip_matrix(c as usize))).collect();
        let targets: Vec<u32> = self
            .instances
            .iter()
            .enumerate()
            .filter(|(_, i)| i.as_ref().is_some_and(|i| i.mesh == mesh))
            .map(|(h, _)| h as u32 + 1)
            .collect();
        for h in targets {
            let fresh = self.instance(h)?.palette.is_none_or(|(_, count)| count != joints as u32);
            let base = self.palette_base(h, joints as u32)?;
            let first = base as usize * 3;
            let write = |data: &mut [[f32; 4]], j: usize, m: &[f32; 16]| {
                for r in 0..3 {
                    data[first + j * 3 + r] = [m[r], m[4 + r], m[8 + r], m[12 + r]];
                }
            };
            if fresh {
                for j in 0..joints {
                    write(&mut self.palette_tex.data, j, &solver_identity());
                }
            }
            for (j, m) in &poses {
                write(&mut self.palette_tex.data, *j, m);
            }
            self.palette_tex.mark(first, joints * 3);
        }
        Ok(())
    }

    /// Meshes with running debris and their released chips (stats).
    pub fn debris_counts(&self) -> (u32, u32) {
        (
            self.debris.len() as u32,
            self.debris.values().map(|s| s.active_chips() as u32).sum(),
        )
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
            baked: None,
            probe: None,
            probe_key: None,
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
        self.key_scan.push(h);
        self.debris_rest_palette(h)?;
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
        self.key_scan.push(h);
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
        self.key_scan.push(h);
        Ok(())
    }

    pub fn set_single_material(&mut self, on: bool) {
        self.single_material = on;
        self.key_scan_all = true;
    }

    pub fn set_instance_single_material(
        &mut self,
        h: u32,
        on: Option<bool>,
    ) -> Result<(), RaaError> {
        self.instance_mut(h)?.single = on;
        self.key_scan.push(h);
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
        let base = self.palette_base(h, joints)?;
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

    /// The first palette row of instance `h` for `joints` joints (allocated on first use).
    fn palette_base(&mut self, h: u32, joints: u32) -> Result<u32, RaaError> {
        Ok(match self.instance(h)?.palette {
            Some((base, count)) if count == joints => base,
            _ => {
                let base = self.palette_top;
                self.palette_top += joints;
                self.palette_tex.reserve(self.palette_top as usize * 3);
                self.instance_mut(h)?.palette = Some((base, joints));
                self.write_instance(h);
                self.key_scan.push(h);
                base
            }
        })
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
            [
                f32::from(u8::from(inst.baked.as_ref().is_some_and(|b| b.has_indirect))),
                f32::from(u8::from(inst.baked.as_ref().is_some_and(|b| b.has_direct))),
                f32::from(u8::from(inst.probe.is_some())),
                0.0,
            ],
        ];
        let cube = inst.probe.unwrap_or([[0.0; 3]; 6]).map(|c| [c[0], c[1], c[2], 0.0]);
        let first = (h as usize - 1) * INSTANCE_TEXELS as usize;
        self.instance_tex.reserve(first + INSTANCE_TEXELS as usize);
        self.instance_tex.data[first..first + texels.len()].copy_from_slice(&texels);
        self.instance_tex.data[first + texels.len()..first + texels.len() + 6].copy_from_slice(&cube);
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

    /// The highest render scale (the governor works below it); the effective ceiling is the lower of this and the
    /// configuration's `governor.render_scale`.
    pub fn set_render_scale(&mut self, scale: f32) {
        self.host_scale = scale.clamp(0.25, 1.0);
        self.update_ceiling();
    }

    /// The host's governor switch; it wins over the configuration's `governor.auto` once called.
    pub fn set_auto_scale(&mut self, on: bool) {
        self.host_auto = Some(on);
        self.opts.auto_scale = on;
        self.update_ceiling();
    }

    fn auto_scale(&self) -> bool {
        self.host_auto.unwrap_or(self.cfg.governor.auto)
    }

    fn update_ceiling(&mut self) {
        self.scale_ceiling = self
            .host_scale
            .min(self.cfg.governor.render_scale.clamp(0.25, 1.0));
        self.scale = self.scale.min(self.scale_ceiling);
        if !self.auto_scale() {
            self.scale = self.scale_ceiling;
        }
    }

    // ------------------------------------------------------------------ configuration (WebGL2 render graphs)

    /// The configuration in force.
    pub fn config(&self) -> BaselineConfig {
        self.cfg
    }

    /// The configuration of the creation options (what clearing a render graph returns to: a phone engine keeps its
    /// smaller atlas, MSAA and caps).
    pub fn creation_config(&self) -> BaselineConfig {
        self.created
    }

    /// Applies `cfg` at run time: everything but `materials.atlas_size` and `materials.texture_max_side`, which keep
    /// their creation values and are reported in `needs_new_engine` when they differ. MSAA rebuilds the targets and
    /// pipelines, the light cap the cluster table, the shadow settings their maps, the post nodes the post chain.
    pub fn set_config(&mut self, gpu: &GpuContext, cfg: &BaselineConfig) -> ConfigApplied {
        self.key_scan_all = true;
        let device = gpu.device();
        let mut out = ConfigApplied::default();
        let mut cfg = *cfg;
        if cfg.materials.atlas_size != self.created.materials.atlas_size {
            out.needs_new_engine.push("materials.atlas_size");
        }
        if cfg.materials.texture_max_side != self.created.materials.texture_max_side {
            out.needs_new_engine.push("materials.texture_max_side");
        }
        cfg.materials.atlas_size = self.created.materials.atlas_size;
        cfg.materials.texture_max_side = self.created.materials.texture_max_side;
        cfg.forward.msaa = if cfg.forward.msaa >= 4 { 4 } else { 1 };
        cfg.forward.lights_per_cluster = cfg.forward.lights_per_cluster.clamp(1, 32);
        cfg.forward.max_lights = cfg.forward.max_lights.clamp(1, MAX_LIGHTS as u32);
        cfg.sun_shadow.size = cfg.sun_shadow.size.clamp(256, 8192);
        cfg.sun_shadow.cascades = cfg.sun_shadow.cascades.clamp(1, 2);
        cfg.sun_shadow.distance = cfg.sun_shadow.distance.max(1.0);
        cfg.spot_shadow.size = cfg.spot_shadow.size.clamp(64, 4096);
        cfg.governor.render_scale = cfg.governor.render_scale.clamp(0.25, 1.0);
        cfg.governor.min_scale = cfg.governor.min_scale.clamp(0.25, 1.0);
        cfg.governor.light_cap_floor = cfg.governor.light_cap_floor.max(1);
        if let Some(b) = &mut cfg.bloom {
            b.levels = b.levels.clamp(2, 5);
        }

        // MSAA: targets, forward, sky and particle pipelines.
        let samples = if cfg.forward.msaa >= 4
            && gpu
                .adapter()
                .get_texture_format_features(self.surface_format)
                .flags
                .sample_count_supported(4)
        {
            4
        } else {
            1
        };
        if samples != self.samples {
            match fixed_pipelines(device, &self.pipeline_layout, self.surface_format, samples) {
                Ok((sky, alpha, add)) => {
                    self.samples = samples;
                    self.sky_pipeline = sky;
                    self.particle_alpha = alpha;
                    self.particle_add = add;
                    self.pipelines.clear();
                    self.targets = None;
                    out.rebuilt += 1;
                }
                Err(e) => self.note_error(format!("msaa {samples}: {e}")),
            }
        }
        // The cluster table keeps the cap's layout.
        let cap = cfg.forward.lights_per_cluster;
        if cap != self.cluster_dims.cap {
            self.cluster_dims.cap = cap;
            let (t, v) = cluster_texture(device, &self.cluster_dims);
            self.cluster_tex = t;
            self.cluster_view = v;
            self.cap = cap;
            self.group0 = None;
            out.rebuilt += 1;
        }
        self.cap = self.cap.clamp(cfg.governor.light_cap_floor.min(cap), cap);
        // The sun's map.
        let sun_size = if cfg.sun_shadow.enabled {
            cfg.sun_shadow.size
        } else {
            0
        };
        let cascades = cfg.sun_shadow.cascades;
        let current = if self.shadow_map.is_some() {
            self.opts.shadow_size
        } else {
            0
        };
        if sun_size != current || (sun_size > 0 && cascades != self.sun_cascades) {
            let (map, side) = sun_map(device, sun_size, cascades);
            self.shadow_map = map;
            self.sun_size = side;
            self.sun_cascades = cascades;
            self.group0 = None;
            out.rebuilt += 1;
        }
        self.sun_cascades = cascades;
        // The spot light's map.
        let spot = cfg.spot_shadow.enabled.then(|| {
            cfg.spot_shadow
                .size
                .min(device.limits().max_texture_dimension_2d)
        });
        if spot != self.spot_map.as_ref().map(|m| m.1) {
            self.spot_map = spot.map(|size| {
                (
                    depth_map(device, size, size, "raa.baseline.spot_shadow_map"),
                    size,
                )
            });
            self.group0 = None;
            out.rebuilt += 1;
        }
        // The post chain.
        let post = cfg.bloom.is_some() || cfg.grade.is_some() || cfg.fxaa.is_some();
        if post && self.post.is_none() {
            match PostChain::new(device, self.surface_format) {
                Ok(p) => {
                    self.post = Some(p);
                    out.rebuilt += 1;
                }
                Err(e) => self.note_error(format!("post chain: {e}")),
            }
        } else if !post && self.post.is_some() {
            self.post = None;
            out.rebuilt += 1;
        }
        if cfg.baked != self.cfg.baked {
            self.probes_gen += 1;
        }
        self.opts.msaa = cfg.forward.msaa;
        self.opts.lights_per_cluster = cap;
        self.opts.max_particles = cfg.particles.max_particles;
        self.opts.frame_budget_ms = cfg.governor.frame_budget_ms;
        self.opts.min_scale = cfg.governor.min_scale;
        self.opts.shadow_size = sun_size;
        self.opts.shadow_distance = cfg.sun_shadow.distance;
        self.cfg = cfg;
        self.opts.auto_scale = self.auto_scale();
        self.update_ceiling();
        out
    }

    fn note_error(&self, message: String) {
        if let Ok(mut s) = self.gpu_errors.lock() {
            if s.1.is_empty() {
                s.1 = message;
            }
        }
    }

    // ------------------------------------------------------------------ baked lighting (gl.baked)

    /// Per-vertex RGBM8 light of `instance`'s mesh (`vertex_count * 4` bytes each; `L = rgb / 255 * a / 255 * 8`, linear):
    /// `indirect` replaces the dynamic ambient (mode indirect and all), `direct` the sun and local lights (mode all).
    /// Both None clears it. A baked instance is drawn in its own batch.
    pub fn set_baked_lighting(
        &mut self,
        instance: u32,
        indirect: Option<&[u8]>,
        direct: Option<&[u8]>,
    ) -> Result<(), RaaError> {
        let mesh = self.instance(instance)?.mesh;
        self.key_scan.push(instance);
        let vertices = self.mesh_vertex_count(mesh).unwrap_or(0);
        for (name, data) in [("indirect", indirect), ("direct", direct)] {
            if let Some(d) = data {
                if d.len() != vertices as usize * 4 {
                    return Err(err(
                        "api.invalid_argument",
                        format!(
                            "baked {name} light of instance {instance}: {} bytes, the mesh has {vertices} vertices ({} bytes of RGBM8)",
                            d.len(),
                            vertices as usize * 4
                        ),
                    ));
                }
            }
        }
        let baked = (indirect.is_some() || direct.is_some()).then(|| BakedLight {
            has_indirect: indirect.is_some(),
            has_direct: direct.is_some(),
            indirect: None,
            direct: None,
            pending: Some((indirect.map(<[u8]>::to_vec), direct.map(<[u8]>::to_vec))),
            vertex_count: vertices,
        });
        let inst = self.instance_mut(instance)?;
        inst.baked = baked;
        inst.probe_key = None;
        self.write_instance(instance);
        Ok(())
    }

    /// The baked probe grid (None clears it): with `baked.probes` on, every instance that is not drawn baked takes its
    /// ambient from the grid's trilinear ambient cube at its bounds centre, sampled on the CPU when it moves.
    pub fn set_baked_probes(&mut self, grid: Option<BakedProbes>) -> Result<(), RaaError> {
        if let Some(g) = &grid {
            let count = g.dims.iter().map(|&d| d as usize).product::<usize>();
            let bad = g.dims.contains(&0)
                || g.cubes.len() != count * 18
                || !g.spacing.iter().all(|s| s.is_finite() && *s > 0.0)
                || !g.origin.iter().all(|o| o.is_finite())
                || !g.cubes.iter().all(|c| c.is_finite());
            if bad {
                return Err(err(
                    "api.invalid_argument",
                    format!(
                        "baked probes: dims {:?} (each >= 1) need {} finite cube floats (18 per probe), got {}; spacing must be positive",
                        g.dims,
                        count * 18,
                        g.cubes.len()
                    ),
                ));
            }
        }
        self.probes = grid;
        self.probes_gen += 1;
        Ok(())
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
        (s.debris_meshes, s.debris_chips) = self.debris_counts();
        s.primed_draws = self.primed_draws;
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
        if !self.auto_scale() {
            return;
        }
        self.window_ms += dt_ms;
        if self.window_ms < 500.0 {
            return;
        }
        self.window_ms = 0.0;
        let budget = self.cfg.governor.frame_budget_ms;
        let min_scale = self.cfg.governor.min_scale.min(self.scale_ceiling);
        let floor = self.cfg.governor.light_cap_floor.max(1);
        if self.frame_ema > budget {
            self.calm_windows = 0;
            if self.scale > min_scale + 1e-3 {
                self.scale = (self.scale * 0.88).max(min_scale);
            } else if self.cap > floor {
                self.cap = self.cap.saturating_sub(2).max(floor);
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

    /// Creates the pipelines of the instances queued in `key_scan` (all of them after `key_scan_all`), visible or not,
    /// in the view or not. A skinned mesh counts as drawn skinned (its palette may come later).
    fn prepare_hidden_pipelines(&mut self, device: &wgpu::Device, baked_on: bool) {
        if !self.key_scan_all && self.key_scan.is_empty() {
            return;
        }
        let handles: Vec<u32> = if std::mem::take(&mut self.key_scan_all) {
            self.key_scan.clear();
            (1..=self.instances.len() as u32).collect()
        } else {
            let mut h = std::mem::take(&mut self.key_scan);
            h.sort_unstable();
            h.dedup();
            h
        };
        let mut wanted: Vec<PipelineKey> = Vec::new();
        for h in handles {
            let Some(inst) = self.instances.get(h as usize - 1).and_then(Option::as_ref) else { continue };
            let Some(mesh) = self.meshes.get(inst.mesh as usize - 1).and_then(Option::as_ref) else { continue };
            let baked = baked_on
                && inst.baked.as_ref().is_some_and(|b| {
                    b.vertex_count == mesh.vertex_count && (b.indirect.is_some() || b.direct.is_some())
                });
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
                    skinned: mesh.skin.is_some(),
                    double_sided: mat.double_sided,
                    baked,
                };
                if !self.pipelines.contains_key(&key) {
                    wanted.push(key);
                }
                if !self.drawn_keys.contains(&(key, inst.mesh)) {
                    let caster = !mat.transparent && !mat.no_shadow;
                    self.prime_reps.entry((key, inst.mesh)).or_insert((h, s as u32, mi, caster));
                }
            }
        }
        wanted.sort();
        wanted.dedup();
        for key in wanted {
            self.ensure_pipeline(device, key);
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
        let indirect_layout = wgpu::VertexBufferLayout {
            array_stride: 4,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![8 => Unorm8x4],
        };
        let direct_layout = wgpu::VertexBufferLayout {
            array_stride: 4,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![9 => Unorm8x4],
        };
        let mut buffers = vec![Some(base_layout), Some(color_layout), Some(slot_layout)];
        if key.skinned {
            buffers.push(Some(skin_layout));
        }
        if key.baked {
            buffers.push(Some(indirect_layout));
            buffers.push(Some(direct_layout));
        }
        let blend = key.transparent.then(blend_alpha);
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("raa.baseline.forward"),
            layout: Some(&self.pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some(match (key.skinned, key.baked) {
                    (false, false) => "vs_static",
                    (true, false) => "vs_skinned",
                    (false, true) => "vs_static_baked",
                    (true, true) => "vs_skinned_baked",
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

    /// The depth-only pipeline of a shadow map (`which`: the sun's far cascade, its near cascade or the spot's map; the
    /// standard module's `vs_shadow*`; vertex material functions do not displace casters). Its vertex input is only what
    /// the shadow entry points read (position, slot, and the skin of a skinned caster): every attribute costs GL calls
    /// at each draw under WebGL2. With the unskinned pipeline comes the world-position pipeline of merged casters.
    fn ensure_shadow_pipeline(&mut self, device: &wgpu::Device, skinned: bool, which: u8) -> bool {
        if !skinned && !self.merged_pipelines.contains_key(&which) {
            if let Some(p) = self.merged_shadow_pipeline(device, which) {
                self.merged_pipelines.insert(which, p);
                self.merged_prime[usize::from(which)] = true;
            }
        }
        if self.shadow_pipelines.contains_key(&(skinned, which)) {
            return true;
        }
        let Some(module) = self.module(device, MaterialFnId::STANDARD.0).cloned() else {
            return false;
        };
        let base_layout = wgpu::VertexBufferLayout {
            array_stride: 48,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x3],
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
        let mut buffers = vec![Some(base_layout), Some(slot_layout)];
        if skinned {
            buffers.push(Some(skin_layout));
        }
        let pipeline = self.shadow_pipeline_with(
            device,
            &module,
            match (which, skinned) {
                (SHADOW_NEAR, false) => "vs_shadow_near",
                (SHADOW_NEAR, true) => "vs_shadow_near_skinned",
                (SHADOW_SPOT, false) => "vs_shadow_spot",
                (SHADOW_SPOT, true) => "vs_shadow_spot_skinned",
                (_, false) => "vs_shadow",
                (_, true) => "vs_shadow_skinned",
            },
            &buffers,
        );
        self.shadow_pipelines.insert((skinned, which), pipeline);
        true
    }

    /// The shadow pipeline of merged casters (world positions, 12 bytes a vertex): the same state as the per-instance
    /// one, so the map holds the same depths.
    fn merged_shadow_pipeline(&mut self, device: &wgpu::Device, which: u8) -> Option<wgpu::RenderPipeline> {
        let module = self.module(device, MaterialFnId::STANDARD.0).cloned()?;
        let layout = wgpu::VertexBufferLayout {
            array_stride: 12,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x3],
        };
        let entry = match which {
            SHADOW_NEAR => "vs_shadow_near_world",
            SHADOW_SPOT => "vs_shadow_spot_world",
            _ => "vs_shadow_world",
        };
        Some(self.shadow_pipeline_with(device, &module, entry, &[Some(layout)]))
    }

    fn shadow_pipeline_with(
        &self,
        device: &wgpu::Device,
        module: &wgpu::ShaderModule,
        entry: &str,
        buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
    ) -> wgpu::RenderPipeline {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("raa.baseline.shadow"),
            layout: Some(&self.pipeline_layout),
            vertex: wgpu::VertexState {
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                buffers,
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
        })
    }

    /// The sun's orthographic shadow matrix over the camera's first `shadow_distance` metres (a bounding sphere, so it does
    /// not swim when the camera turns; its centre snapped to texels), the normal offset in metres, and the light basis
    /// (right, up, forward) with the snapped centre in light space and the sphere radius, for caster culling.
    fn sun_shadow_fit(
        &self,
        view: &Mat4,
        aspect: f32,
        distance: f32,
    ) -> Option<(Mat4, f32, [[f32; 3]; 3], [f32; 3], f32)> {
        let size = self.sun_size as f32;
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
        let far = distance.max(1.0).min(self.camera.far);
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
        Some((
            m,
            texel * self.cfg.sun_shadow.normal_offset,
            [right, up, f],
            [cx, cy, cz],
            r,
        ))
    }

    fn ensure_targets(&mut self, device: &wgpu::Device, surface: (u32, u32)) {
        let size = (
            ((surface.0 as f32 * self.scale).round() as u32).clamp(1, surface.0.max(1)),
            ((surface.1 as f32 * self.scale).round() as u32).clamp(1, surface.1.max(1)),
        );
        let post = self.post.is_some();
        // With the post chain its LDR target takes the forward pass and its last pass upscales.
        let scaled_wanted = !post && size != surface;
        if !self.targets.as_ref().is_some_and(|t| {
            t.size == size && t.post == post && t.scaled.is_some() == scaled_wanted
        }) {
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
            let scaled = scaled_wanted.then(|| {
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
                post,
            });
        }
        if let Some(p) = &mut self.post {
            p.ensure(device, size, surface, &self.cfg);
        }
    }

    /// Groups shadow casters `(skinned, mesh, sub, slot)` into instanced batches, their slots appended to `slots`.
    fn shadow_batches_of(casters: &mut [(bool, u32, u32, u32)], slots: &mut Vec<u32>, out: &mut Vec<Batch>) {
        out.clear();
        casters.sort_unstable();
        for &(skinned, mesh, sub, slot) in casters.iter() {
            slots.push(slot - 1);
            let n = slots.len() as u32;
            if let Some(b) = out.last_mut() {
                if b.key.skinned == skinned && b.mesh == mesh && b.sub == sub {
                    b.count += 1;
                    continue;
                }
            }
            out.push(Batch {
                key: PipelineKey {
                    transparent: false,
                    function: 0,
                    skinned,
                    double_sided: true,
                    baked: false,
                },
                mesh,
                sub,
                material: 0,
                first: n - 1,
                count: 1,
                bake: 0,
            });
        }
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
        let cfg = self.cfg;

        // ---- baked light uploads (the setter has no GPU context)
        for inst in self.instances.iter_mut().flatten() {
            if let Some(b) = &mut inst.baked {
                if let Some((indirect, direct)) = b.pending.take() {
                    let upload = |bytes: Vec<u8>, label: &str| {
                        let buffer = vertex_buffer(device, label, bytes.len() as u64);
                        queue.write_buffer(&buffer, 0, &bytes);
                        buffer
                    };
                    b.indirect = indirect.map(|d| upload(d, "raa.baseline.baked.indirect"));
                    b.direct = direct.map(|d| upload(d, "raa.baseline.baked.direct"));
                }
            }
        }
        let baked_on = cfg.baked.mode != BakedMode::Off;
        self.prepare_hidden_pipelines(device, baked_on);

        // ---- baked probes: the ambient cube of every instance not drawn baked, sampled when it moves
        let probes_on = cfg.baked.probes && self.probes.is_some();
        let mut probe_instances = 0u32;
        {
            let generation = self.probes_gen;
            let mut touched: Vec<u32> = Vec::new();
            let (instances, meshes, nodes, probes) =
                (&mut self.instances, &self.meshes, &self.nodes, &self.probes);
            for (i, inst) in instances.iter_mut().enumerate() {
                let Some(inst) = inst else { continue };
                let want = probes_on && !(baked_on && inst.baked.is_some());
                let mut key = None;
                let mut centre = [0.0f32; 3];
                if want {
                    if let (Some(mesh), Some(node)) = (
                        meshes.get(inst.mesh as usize - 1).and_then(Option::as_ref),
                        nodes.get(inst.node as usize - 1).and_then(Option::as_ref),
                    ) {
                        let c = node.world.transform_point(Vec3::from_array(mesh.center));
                        centre = [c.x, c.y, c.z];
                        key = Some((centre.map(f32::to_bits), generation));
                    }
                }
                if key != inst.probe_key {
                    inst.probe_key = key;
                    inst.probe = match (key, probes) {
                        (Some(_), Some(grid)) => Some(grid.sample(centre)),
                        _ => None,
                    };
                    touched.push(i as u32 + 1);
                }
                if inst.probe.is_some() {
                    probe_instances += 1;
                }
            }
            for h in touched {
                self.write_instance(h);
            }
        }

        // ---- lights (the nearest/strongest `max_lights`; the spot shadow picks its light among them)
        let mut cluster_lights: Vec<ClusterLight> = Vec::new();
        let mut light_bytes = vec![0u8; MAX_LIGHTS * LIGHT_BYTES];
        let max_lights = (cfg.forward.max_lights as usize).clamp(1, MAX_LIGHTS);
        let mut candidates: Vec<raa_lit::LocalLight> = self
            .lights
            .world_lights()
            .map(|(_, _, l)| l)
            .filter(|l| luma(l.color) * l.intensity > 0.0 && l.range > 0.0)
            .collect();
        if candidates.len() > max_lights {
            let importance = |l: &raa_lit::LocalLight| {
                if matches!(l.kind, LocalLightKind::Directional) {
                    return f32::MAX;
                }
                let d2 = (0..3).map(|k| (l.position[k] - eye[k]).powi(2)).sum::<f32>();
                luma(l.color) * l.intensity / d2.max(1.0)
            };
            candidates.sort_by(|a, b| importance(b).total_cmp(&importance(a)));
            candidates.truncate(max_lights);
        }
        let mut count = 0usize;
        // (score, index, light) of the spot that casts the spot shadow.
        let mut spot_pick: Option<(bool, f32, usize, raa_lit::LocalLight)> = None;
        for l in &candidates {
            let radiance = luma(l.color) * l.intensity;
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
            if cfg.spot_shadow.enabled && matches!(l.kind, LocalLightKind::Spot) {
                let d2 = (0..3).map(|k| (l.position[k] - eye[k]).powi(2)).sum::<f32>();
                if d2.sqrt() <= cfg.spot_shadow.max_distance {
                    // Lights flagged to cast shadows first, then the strongest at the camera.
                    let score = radiance / d2.max(1.0);
                    let better = spot_pick
                        .as_ref()
                        .is_none_or(|p| (l.shadows, score) > (p.0, p.1));
                    if better {
                        spot_pick = Some((l.shadows, score, count, *l));
                    }
                }
            }
            count += 1;
        }
        queue.write_buffer(&self.lights_ubo, 0, &light_bytes);

        // ---- shadow volumes
        let fit = self.sun_shadow_fit(&view, aspect, cfg.sun_shadow.distance);
        let near_fit = if fit.is_some() && self.sun_cascades > 1 {
            self.sun_shadow_fit(&view, aspect, cfg.sun_shadow.distance * 0.25)
        } else {
            None
        };
        self.shadow_on = fit.is_some();
        self.near_on = near_fit.is_some();
        // The spot's perspective map: (world -> clip, index, position, range, texel size per metre of distance).
        let spot_fit = match (&self.spot_map, &spot_pick) {
            (Some((_, map_size)), Some((_, _, index, l))) => {
                let dl = (l.direction[0].powi(2) + l.direction[1].powi(2) + l.direction[2].powi(2)).sqrt();
                (dl > 1e-6).then(|| {
                    let dir = l.direction.map(|x| x / dl);
                    let up = if dir[1].abs() > 0.99 {
                        [1.0, 0.0, 0.0]
                    } else {
                        [0.0, 1.0, 0.0]
                    };
                    let pos = Vec3::from_array(l.position);
                    let v = Mat4::look_at_rh(
                        pos,
                        Vec3::new(pos.x + dir[0], pos.y + dir[1], pos.z + dir[2]),
                        Vec3::from_array(up),
                    );
                    let fov = (l.angle_deg + 4.0).clamp(10.0, 170.0).to_radians();
                    let near = (l.range * 0.01).max(0.05);
                    let p = Mat4::perspective_rh_zo(fov, 1.0, near, l.range.max(near * 2.0));
                    (
                        p.mul(&v),
                        *index as u32,
                        l.position,
                        l.range,
                        2.0 * (fov * 0.5).tan() / *map_size as f32,
                    )
                })
            }
            _ => None,
        };
        self.spot_on = spot_fit.is_some();
        let mut casters: Vec<(bool, u32, u32, u32)> = Vec::new();
        let mut near_casters: Vec<(bool, u32, u32, u32)> = Vec::new();
        let mut spot_casters: Vec<(bool, u32, u32, u32)> = Vec::new();
        // Merged static casters (S52.4): only while a shadow map exists.
        let merge_on = self.shadow_map.is_some() || self.spot_map.is_some();
        let mut merge = std::mem::take(&mut self.shadow_merge);
        if merge_on {
            merge.begin_frame();
        } else {
            merge.clear();
        }

        // ---- draw list
        let mut items = std::mem::take(&mut self.items);
        items.clear();
        let mut triangles = 0u64;
        let mut visible = 0u32;
        let mut baked_instances = 0u32;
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
            let cc = [c.x, c.y, c.z];
            let in_sun = in_sun_volume(&fit, cc, r);
            let in_near = in_sun && in_sun_volume(&near_fit, cc, r);
            let in_spot = in_spot_volume(&spot_fit, cc, r);
            // An unchanged unskinned caster is drawn from its merged cell (its per-instance shadow draws are skipped).
            let mut merged = false;
            if merge_on && mesh.skin.is_none() {
                if let Some(src) = &mesh.shadow_src {
                    let mut mask = 0u64;
                    for (s, sub) in mesh.subs.iter().enumerate() {
                        if sub.count == 0 {
                            continue;
                        }
                        let (_, mat) = self.material_index(self.resolve_material(inst, mesh, s));
                        if !mat.transparent && !mat.no_shadow {
                            mask |= 1u64 << s;
                        }
                    }
                    if mask != 0 {
                        merged = merge.visit(i, MemberState::new(&w.cols, mesh.uid, mask), cc, src);
                    }
                }
            }
            if (in_sun || in_spot) && !merged {
                for (s, sub) in mesh.subs.iter().enumerate() {
                    if sub.count == 0 {
                        continue;
                    }
                    let (_, mat) = self.material_index(self.resolve_material(inst, mesh, s));
                    if !mat.transparent && !mat.no_shadow {
                        let caster = (skinned, inst.mesh, s as u32, i as u32 + 1);
                        if in_sun {
                            casters.push(caster);
                        }
                        if in_near {
                            near_casters.push(caster);
                        }
                        if in_spot {
                            spot_casters.push(caster);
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
            let baked = baked_on
                && inst.baked.as_ref().is_some_and(|b| {
                    b.vertex_count == mesh.vertex_count
                        && (b.indirect.is_some() || b.direct.is_some())
                });
            baked_instances += u32::from(baked);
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
                    baked,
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
                    bake: if baked { i as u32 + 1 } else { 0 },
                });
            }
        }
        // Keys never drawn yet: one draw of a hidden instance of each on the null row (see `prime_reps`).
        for it in &items {
            self.drawn_keys.insert((it.key, it.mesh));
        }
        let primes: Vec<((PipelineKey, u32), (u32, u32, u32, bool))> = self
            .prime_reps
            .drain()
            .filter(|(pair, _)| !self.drawn_keys.contains(pair))
            .collect();
        let mut primed = false;
        for ((key, mesh), (h, sub, material, caster)) in primes {
            let alive = self.has_mesh(mesh) && self.instance(h).is_ok_and(|i| i.mesh == mesh);
            // A skinned mesh is drawn skinned once its instance has a palette: wait for it.
            if !alive || (key.skinned && self.instance(h).is_ok_and(|i| i.palette.is_none())) {
                if alive {
                    self.prime_reps.insert((key, mesh), (h, sub, material, caster));
                }
                continue;
            }
            if !self.pipelines.contains_key(&key) {
                wanted.push(key);
            }
            self.drawn_keys.insert((key, mesh));
            self.primed_draws += 1;
            primed = true;
            if caster {
                // The shadow passes draw it too (their programs and input layouts are separate).
                let c = (key.skinned, mesh, sub, self.instances.len() as u32 + 1);
                casters.push(c);
                near_casters.push(c);
                spot_casters.push(c);
            }
            items.push(DrawItem {
                key,
                mesh,
                sub,
                material,
                slot: self.instances.len() as u32 + 1,
                depth: 0.0,
                bake: if key.baked { h } else { 0 },
            });
        }
        if primed {
            let first = self.instances.len() * INSTANCE_TEXELS as usize;
            self.instance_tex.reserve(first + INSTANCE_TEXELS as usize);
            self.instance_tex.data[first..first + INSTANCE_TEXELS as usize].fill([0.0; 4]);
            self.instance_tex.mark(first, INSTANCE_TEXELS as usize);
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
                .then(a.bake.cmp(&b.bake))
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
                    && b.bake == it.bake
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
                bake: it.bake,
            });
        }
        self.items = items;
        self.shadow_batches.clear();
        self.shadow_near_batches.clear();
        self.spot_batches.clear();
        for (on, which, list) in [
            (self.shadow_on, SHADOW_SUN, &mut casters),
            (self.near_on, SHADOW_NEAR, &mut near_casters),
            (self.spot_on, SHADOW_SPOT, &mut spot_casters),
        ] {
            if !on {
                continue;
            }
            let mut ok = [false; 2];
            for skinned in [false, true] {
                ok[usize::from(skinned)] = self.ensure_shadow_pipeline(device, skinned, which);
            }
            list.retain(|c| ok[usize::from(c.0)]);
            let mut out = Vec::new();
            Self::shadow_batches_of(list, &mut self.slots, &mut out);
            match which {
                SHADOW_SUN => self.shadow_batches = out,
                SHADOW_NEAR => self.shadow_near_batches = out,
                _ => self.spot_batches = out,
            }
        }
        // ---- merged static casters: budgeted cell rebuilds, then each map's cells
        if merge_on {
            merge.end_frame(shadow_merge::BUILD_VERTICES_PER_FRAME, |data, prev| {
                let upload = |b: Option<wgpu::Buffer>, bytes: &[u8], usage: wgpu::BufferUsages, label: &str| {
                    let b = b.filter(|b| b.size() >= bytes.len() as u64).unwrap_or_else(|| {
                        // Headroom: a rebuilt cell usually grows by a member or two (a new GL buffer costs a residency
                        // stall at its first draw on ANGLE; an in-place write does not).
                        let size = ((bytes.len() as u64 * 5 / 4).max(256) + 3) & !3;
                        device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some(label),
                            size,
                            usage: usage | wgpu::BufferUsages::COPY_DST,
                            mapped_at_creation: false,
                        })
                    });
                    queue.write_buffer(&b, 0, bytes);
                    b
                };
                let (pv, pi) = prev.map_or((None, None), |g| (Some(g.vertices), Some(g.indices)));
                let positions: Vec<u8> = data.positions.iter().flat_map(|x| x.to_le_bytes()).collect();
                MergedGpu {
                    vertices: upload(pv, &positions, wgpu::BufferUsages::VERTEX, "raa.baseline.shadow_merged.vertices"),
                    indices: upload(pi, &u32_bytes(data.indices), wgpu::BufferUsages::INDEX, "raa.baseline.shadow_merged.indices"),
                }
            });
        }
        for (k, on) in [(SHADOW_SUN, self.shadow_on), (SHADOW_NEAR, self.near_on), (SHADOW_SPOT, self.spot_on)] {
            let mut out = std::mem::take(&mut self.merged_draws[usize::from(k)]);
            out.clear();
            if merge_on && on && self.merged_pipelines.contains_key(&k) {
                match k {
                    SHADOW_SUN => merge.draws(|c, r| in_sun_volume(&fit, c, r), &mut out),
                    SHADOW_NEAR => merge.draws(|c, r| in_sun_volume(&fit, c, r) && in_sun_volume(&near_fit, c, r), &mut out),
                    _ => merge.draws(|c, r| in_spot_volume(&spot_fit, c, r), &mut out),
                }
            }
            self.merged_draws[usize::from(k)] = out;
        }
        let (merged_cells, merged_members, merged_rebuilds, merged_gaps) = merge.counts();
        self.shadow_merge = merge;
        if self.slots.len() as u64 > self.slot_capacity {
            self.slot_capacity = (self.slots.len() as u64).next_power_of_two();
            self.slot_buffer = vertex_buffer(device, "raa.baseline.slots", self.slot_capacity * 4);
        }
        if !self.slots.is_empty() {
            queue.write_buffer(&self.slot_buffer, 0, &u32_bytes(&self.slots));
        }

        // ---- clusters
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
        if cfg.particles.enabled {
            self.particles.frame(
                dt_ms / 1000.0,
                self.time_s,
                cfg.particles.max_particles as usize,
                amb,
                cfg.particles.density.clamp(0.0, 1.0),
            );
        } else {
            self.particles.alpha.clear();
            self.particles.additive.clear();
        }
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

        // ---- the look in force: the host's setters or the graph's own values
        let tone = match cfg.tone.source {
            LookSource::Level => self.tone,
            LookSource::Graph => cfg.tone.tone,
        };
        let fog = match (cfg.fog.enabled, cfg.fog.source) {
            (false, _) => Fog {
                density: 0.0,
                ..self.fog
            },
            (true, LookSource::Level) => self.fog,
            (true, LookSource::Graph) => cfg.fog.fog,
        };
        let sky_on = match cfg.sky.mode {
            SkyMode::Level => self.sky,
            SkyMode::Gradient => true,
            SkyMode::Flat => false,
        };

        // ---- frame uniform
        let mut f: Vec<f32> = Vec::with_capacity(128);
        for mm in [&view_proj, &view, &proj, &inv_view_proj] {
            f.extend_from_slice(&mm.to_cols_array());
        }
        let (sd, sc, si) = self.sun;
        let sl = (sd[0] * sd[0] + sd[1] * sd[1] + sd[2] * sd[2])
            .sqrt()
            .max(1e-9);
        let sky = self.legacy_sky(sky_on);
        let (zenith, horizon, ground, exponent) = self.sky_colors(sky_on);
        let env_diffuse = self.environment.0;
        let a = cfg.ambient;
        // Hemisphere ambient (no GI, no AO on this path): the sky's share is halved for the sky a surface does not see and
        // desaturated (the full engine's bounce light greys it), and the sunlit ground bounces a little warm light upward.
        let flat = [0, 1, 2].map(|k| self.ambient.0[k] * self.ambient.1);
        let sky_l = luma(sky.3);
        let sky_amb = [0, 1, 2]
            .map(|k| (sky_l + (sky.3[k] - sky_l) * a.sky_saturation) * env_diffuse * a.sky_share);
        let sun_e = si * (-sd[1] / sl).max(0.0);
        let bounce = [0, 1, 2].map(|k| sc[k] * sun_e * a.ground_bounce * [1.0, 0.93, 0.82][k]);
        let (ambient, ambient_down) = match a.mode {
            AmbientMode::Flat => {
                let f = flat.map(|x| x * a.intensity);
                (f, f)
            }
            AmbientMode::Hemisphere | AmbientMode::Sky => (
                [0, 1, 2].map(|k| (flat[k] + sky_amb[k] + bounce[k] * 0.4) * a.intensity),
                [0, 1, 2].map(|k| (flat[k] * 0.6 + sky_amb[k] * 0.2 + bounce[k]) * a.intensity),
            ),
        };
        let mut tone_flags = 0u32;
        if !self.surface_srgb {
            tone_flags |= 1;
        }
        if tone.dither {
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
        let sky_k = cfg.sky.intensity.max(0.0);
        let mut g: Vec<f32> = Vec::with_capacity(160);
        g.extend_from_slice(&[
            tone.exposure_ev.exp2(),
            tone.mapper as f32,
            tone.look as f32,
            tone_flags as f32,
        ]);
        g.extend_from_slice(&[fog.density, fog.height_falloff, fog.base_height, fog.start]);
        g.extend_from_slice(&[fog.color[0], fog.color[1], fog.color[2], fog.inscatter]);
        g.extend_from_slice(&[
            self.background[0] * sky_k,
            self.background[1] * sky_k,
            self.background[2] * sky_k,
            if sky_on { 1.0 } else { 0.0 },
        ]);
        g.extend_from_slice(&[zenith[0] * sky_k, zenith[1] * sky_k, zenith[2] * sky_k, exponent]);
        g.extend_from_slice(&[horizon[0] * sky_k, horizon[1] * sky_k, horizon[2] * sky_k, 0.0]);
        g.extend_from_slice(&[ground[0] * sky_k, ground[1] * sky_k, ground[2] * sky_k, 0.0]);
        g.extend_from_slice(&[cfg.materials.mip_bias, self.atlas.levels() as f32, 0.0, 0.0]);
        g.extend_from_slice(&[ambient_down[0], ambient_down[1], ambient_down[2], 0.0]);
        let width = (self.sun_size * self.sun_cascades.max(1)).max(1) as f32;
        match &fit {
            Some((m, offset, ..)) => {
                g.extend_from_slice(&m.to_cols_array());
                g.extend_from_slice(&[1.0, 1.0 / width, *offset, 0.0]);
            }
            None => {
                g.extend_from_slice(&Mat4::IDENTITY.to_cols_array());
                g.extend_from_slice(&[0.0; 4]);
            }
        }
        let pcf = match cfg.sun_shadow.pcf {
            Pcf::Medium => 0.0,
            Pcf::Low => 1.0,
            Pcf::Off => 2.0,
        };
        let (near_m, near_offset) = near_fit
            .as_ref()
            .map_or((Mat4::IDENTITY, 0.0), |(m, offset, ..)| (*m, *offset));
        g.extend_from_slice(&[
            if self.near_on { 2.0 } else { 1.0 },
            1.0 / self.sun_size.max(1) as f32,
            pcf,
            near_offset,
        ]);
        g.extend_from_slice(&near_m.to_cols_array());
        match &spot_fit {
            Some((m, index, _, _, texel)) => {
                g.extend_from_slice(&[1.0, *index as f32, *texel, cfg.sun_shadow.normal_offset]);
                let size = self.spot_map.as_ref().map_or(1, |s| s.1).max(1);
                g.extend_from_slice(&[1.0 / size as f32, 0.0, 0.0, 0.0]);
                g.extend_from_slice(&m.to_cols_array());
            }
            None => {
                g.extend_from_slice(&[0.0; 8]);
                g.extend_from_slice(&Mat4::IDENTITY.to_cols_array());
            }
        }
        let mut shading_flags = 0u32;
        if !cfg.forward.specular {
            shading_flags |= 1;
        }
        if !cfg.materials.normal_maps {
            shading_flags |= 2;
        }
        let mode = match a.mode {
            AmbientMode::Flat => 0.0,
            AmbientMode::Hemisphere => 1.0,
            AmbientMode::Sky => 2.0,
        };
        g.extend_from_slice(&[mode, a.shadowed_share, a.specular, shading_flags as f32]);
        // Mode sky samples the background gradient: its share is rescaled so the ambient keeps the energy of the 2338bbaa
        // sky the shares were tuned on (the physical sky is darker at the zenith; only its colour comes through).
        let physical_average = luma([0, 1, 2].map(|k| 0.5 * zenith[k] + 0.35 * horizon[k] + 0.15 * ground[k]));
        let energy = if physical_average > 1e-6 { luma(sky.3) / physical_average } else { 1.0 };
        let sky_share = if sky_k > 0.0 {
            a.sky_share * env_diffuse * a.intensity * energy / sky_k
        } else {
            0.0
        };
        g.extend_from_slice(&[
            flat[0] * a.intensity,
            flat[1] * a.intensity,
            flat[2] * a.intensity,
            sky_share,
        ]);
        g.extend_from_slice(&[
            bounce[0] * a.intensity,
            bounce[1] * a.intensity,
            bounce[2] * a.intensity,
            a.sky_saturation,
        ]);
        let baked_mode = match cfg.baked.mode {
            BakedMode::Off => 0.0,
            BakedMode::Indirect => 1.0,
            BakedMode::All => 2.0,
        };
        g.extend_from_slice(&[
            baked_mode,
            cfg.baked.intensity,
            if probes_on { 1.0 } else { 0.0 },
            0.0,
        ]);
        bytes.extend(g.iter().flat_map(|x| x.to_le_bytes()));
        debug_assert_eq!(bytes.len() as u64, FRAME_BYTES);
        queue.write_buffer(&self.frame_ubo, 0, &bytes);

        // ---- post chain parameters
        if let Some(p) = &mut self.post {
            p.write_params(queue, &cfg, tone.dither, self.surface_srgb, surface);
        }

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
            // The shadow passes write the maps: their group holds the placeholder instead.
            for shadow_pass in [false, true] {
                let sun = match (&self.shadow_map, shadow_pass) {
                    (Some(map), false) => map,
                    _ => &self.shadow_dummy,
                };
                let spot = match (&self.spot_map, shadow_pass) {
                    (Some((map, _)), false) => map,
                    _ => &self.shadow_dummy,
                };
                let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(if shadow_pass {
                        "raa.baseline.frame.shadow"
                    } else {
                        "raa.baseline.frame"
                    }),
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
                            resource: wgpu::BindingResource::TextureView(sun),
                        },
                        wgpu::BindGroupEntry {
                            binding: 10,
                            resource: wgpu::BindingResource::Sampler(&self.shadow_sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 11,
                            resource: wgpu::BindingResource::TextureView(spot),
                        },
                    ],
                });
                if shadow_pass {
                    self.group0_shadow = Some(group);
                } else {
                    self.group0 = Some(group);
                }
            }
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
        let (post_passes, bloom_levels) = self.post.as_ref().map_or((0, 0), PostChain::counts);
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
            shadow_draws: (self.shadow_batches.len()
                + self.shadow_near_batches.len()
                + self.merged_draws[usize::from(SHADOW_SUN)].len()
                + self.merged_draws[usize::from(SHADOW_NEAR)].len()) as u32,
            post_passes,
            bloom_levels,
            fxaa: self.post.is_some() && cfg.fxaa.is_some(),
            grade: self.post.is_some() && cfg.grade.is_some(),
            shadow_cascades: if self.shadow_on {
                1 + u32::from(self.near_on)
            } else {
                0
            },
            spot_shadow: self.spot_on,
            spot_shadow_draws: (self.spot_batches.len() + self.merged_draws[usize::from(SHADOW_SPOT)].len()) as u32,
            shadow_merged_cells: merged_cells,
            shadow_merged_members: merged_members,
            shadow_merged_rebuilds: merged_rebuilds,
            shadow_merged_gaps: merged_gaps,
            baked_instances,
            probe_instances,
            ..BaselineStats::default()
        };
        Ok(())
    }

    /// The 2338bbaa sky (zenith, horizon, ground and the average radiance), from the sun (zero without the sky). Only the
    /// ambient terms read it now (their shares were tuned on it); the background is `sky_colors`.
    fn legacy_sky(&self, sky_on: bool) -> ([f32; 3], [f32; 3], [f32; 3], [f32; 3]) {
        if !sky_on {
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

    /// The sky background: the full engine's physical sky (raa-sky, Hillaire 2020) reduced to zenith, horizon and ground
    /// (`atmosphere.rs`) times the sun's intensity, as `raa_physical_sky_clear` scales its sky-view table by the daylight
    /// intensity; the fourth value is the gradient's blend exponent (zero colours without the sky).
    fn sky_colors(&self, sky_on: bool) -> ([f32; 3], [f32; 3], [f32; 3], f32) {
        if !sky_on {
            return ([0.0; 3], [0.0; 3], [0.0; 3], 0.5);
        }
        let (d, _, i) = self.sun;
        let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-9);
        let g = crate::atmosphere::physical_gradient(-d[1] / l);
        let i = i.max(0.0);
        // The night floor of the 2338bbaa sky (the full engine adds a faint night glow and the stars).
        let floor = |c: [f32; 3], n: [f32; 3]| [0, 1, 2].map(|k| (c[k] * i).max(n[k]));
        (
            floor(g.zenith, [0.0006, 0.0009, 0.0018]),
            floor(g.horizon, [0.0012, 0.0015, 0.0022]),
            floor(g.ground, [0.0004, 0.0005, 0.0007]),
            g.exponent,
        )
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
        // The pipeline, vertex and index buffers are set only when they change (wgpu-hal's GLES backend re-specifies
        // every attribute of a pipeline at each `set_pipeline`, and those of a buffer at each `set_vertex_buffer`).
        let primes = self.merged_prime;
        let draw_shadow = |pass: &mut wgpu::RenderPass<'_>, batches: &[Batch], which: u8| {
            let mut bound: Option<bool> = None;
            let mut mesh_at = 0u32;
            for b in batches {
                let (Some(pipeline), Some(mesh)) = (
                    self.shadow_pipelines.get(&(b.key.skinned, which)),
                    self.meshes
                        .get(b.mesh as usize - 1)
                        .and_then(Option::as_ref),
                ) else {
                    continue;
                };
                if b.key.skinned && mesh.skin.is_none() {
                    continue;
                }
                let sub = &mesh.subs[b.sub as usize];
                if bound != Some(b.key.skinned) {
                    pass.set_pipeline(pipeline);
                    bound = Some(b.key.skinned);
                    mesh_at = 0;
                }
                if mesh_at != b.mesh {
                    pass.set_vertex_buffer(0, mesh.vertices.slice(..));
                    if let (true, Some(skin)) = (b.key.skinned, &mesh.skin) {
                        pass.set_vertex_buffer(2, skin.slice(..));
                    }
                    pass.set_index_buffer(mesh.indices.slice(..), wgpu::IndexFormat::Uint32);
                    mesh_at = b.mesh;
                }
                pass.set_vertex_buffer(1, self.slot_buffer.slice(u64::from(b.first) * 4..));
                pass.draw_indexed(sub.first..sub.first + sub.count, 0, 0..b.count);
            }
            // Merged static casters (S52.4): world positions, one draw per run of valid members of a cell.
            let merged = &self.merged_draws[usize::from(which)];
            let prime = primes[usize::from(which)];
            if let (false, Some(pipeline)) = (merged.is_empty() && !prime, self.merged_pipelines.get(&which)) {
                pass.set_pipeline(pipeline);
                let mut cell_at = u32::MAX;
                for d in merged {
                    let Some(cell) = self.shadow_merge.cell(d.cell) else { continue };
                    if cell_at != d.cell {
                        pass.set_vertex_buffer(0, cell.gpu.vertices.slice(..));
                        pass.set_index_buffer(cell.gpu.indices.slice(..), wgpu::IndexFormat::Uint32);
                        cell_at = d.cell;
                    }
                    pass.draw_indexed(d.first..d.first + d.count, 0, 0..1);
                }
                if merged.is_empty() {
                    // A new pipeline is linked by its first draw (ANGLE): one degenerate triangle at load, not when the
                    // first cell is built mid-play.
                    pass.set_vertex_buffer(0, self.prime_vertices.slice(..));
                    pass.draw(0..3, 0..1);
                }
            }
        };
        let depth_pass = |encoder: &mut wgpu::CommandEncoder, label: &'static str, map: &wgpu::TextureView| {
            encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(label),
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
            })
            .forget_lifetime()
        };
        if let (true, Some(map), Some(group0_shadow)) =
            (self.shadow_on, &self.shadow_map, &self.group0_shadow)
        {
            let mut pass = depth_pass(encoder, "raa.baseline.shadow", map);
            pass.set_bind_group(0, Some(group0_shadow), &[]);
            pass.set_bind_group(1, Some(group1), &[0]);
            if self.sun_cascades > 1 {
                // Far cascade on the right half, near cascade on the left.
                let side = self.sun_size as f32;
                pass.set_viewport(side, 0.0, side, side, 0.0, 1.0);
                draw_shadow(&mut pass, &self.shadow_batches, SHADOW_SUN);
                if self.near_on {
                    pass.set_viewport(0.0, 0.0, side, side, 0.0, 1.0);
                    draw_shadow(&mut pass, &self.shadow_near_batches, SHADOW_NEAR);
                }
            } else {
                draw_shadow(&mut pass, &self.shadow_batches, SHADOW_SUN);
            }
        }
        if let (true, Some((map, _)), Some(group0_shadow)) =
            (self.spot_on, &self.spot_map, &self.group0_shadow)
        {
            let mut pass = depth_pass(encoder, "raa.baseline.spot_shadow", map);
            pass.set_bind_group(0, Some(group0_shadow), &[]);
            pass.set_bind_group(1, Some(group1), &[0]);
            draw_shadow(&mut pass, &self.spot_batches, SHADOW_SPOT);
        }
        // Each map's merged pipeline has drawn once now (degenerate prime or real cells).
        for (k, on) in [(SHADOW_SUN, self.shadow_on), (SHADOW_NEAR, self.shadow_on && self.near_on && self.sun_cascades > 1), (SHADOW_SPOT, self.spot_on)] {
            if on && self.merged_pipelines.contains_key(&k) {
                self.merged_prime[usize::from(k)] = false;
            }
        }
        let post_target = self.post.as_ref().and_then(PostChain::ldr);
        let target = post_target.unwrap_or_else(|| targets.scaled.as_ref().unwrap_or(backbuffer));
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
            // (pipeline, material offset, mesh) bound: set again only when they change.
            let draw_batch = |pass: &mut wgpu::RenderPass<'_>, b: &Batch, st: &mut (Option<PipelineKey>, Option<u32>, u32)| {
                let (Some(pipeline), Some(mesh)) = (
                    self.pipelines.get(&b.key),
                    self.meshes
                        .get(b.mesh as usize - 1)
                        .and_then(Option::as_ref),
                ) else {
                    return;
                };
                let baked = if b.key.baked {
                    let light = self
                        .instances
                        .get((b.bake as usize).wrapping_sub(1))
                        .and_then(Option::as_ref)
                        .and_then(|i| i.baked.as_ref());
                    match light.map(|l| (l.indirect.as_ref(), l.direct.as_ref())) {
                        // A missing half reads the other buffer (its flag keeps it unused).
                        Some((Some(i), d)) => Some((i, d.unwrap_or(i))),
                        Some((None, Some(d))) => Some((d, d)),
                        _ => return,
                    }
                } else {
                    None
                };
                let sub = &mesh.subs[b.sub as usize];
                if st.0 != Some(b.key) {
                    pass.set_pipeline(pipeline);
                    *st = (Some(b.key), st.1, 0);
                }
                let offset = (u64::from(b.material) * stride) as u32;
                if st.1 != Some(offset) {
                    pass.set_bind_group(1, Some(group1), &[offset]);
                    st.1 = Some(offset);
                }
                if st.2 != b.mesh {
                    pass.set_vertex_buffer(0, mesh.vertices.slice(..));
                    pass.set_vertex_buffer(1, mesh.colors.slice(..));
                    if b.key.skinned {
                        if let Some(skin) = &mesh.skin {
                            pass.set_vertex_buffer(3, skin.slice(..));
                        }
                    }
                    pass.set_index_buffer(mesh.indices.slice(..), wgpu::IndexFormat::Uint32);
                    st.2 = b.mesh;
                }
                pass.set_vertex_buffer(2, self.slot_buffer.slice(u64::from(b.first) * 4..));
                let next = if b.key.skinned { 4 } else { 3 };
                if let Some((indirect, direct)) = baked {
                    pass.set_vertex_buffer(next, indirect.slice(..));
                    pass.set_vertex_buffer(next + 1, direct.slice(..));
                }
                pass.draw_indexed(sub.first..sub.first + sub.count, 0, 0..b.count);
            };
            let split = self.transparent_from.min(self.batches.len());
            let mut st = (None, None, 0);
            for b in &self.batches[..split] {
                draw_batch(&mut pass, b, &mut st);
            }
            // The sky (or the flat background) fills every pixel the geometry left at depth 1.
            pass.set_pipeline(&self.sky_pipeline);
            pass.set_bind_group(1, Some(group1), &[0]);
            pass.draw(0..3, 0..1);
            let mut st = (None, None, 0);
            for b in &self.batches[split..] {
                draw_batch(&mut pass, b, &mut st);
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
        if let Some(post) = &self.post {
            post.record(encoder, backbuffer);
        } else if let Some(scaled) = &targets.scaled {
            self.blitter.copy(device, encoder, scaled, backbuffer);
        }
    }
}
