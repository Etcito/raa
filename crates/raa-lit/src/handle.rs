//! The state the lit renderer shares with its passes and contributors through
//! [`LitHandle`]: the mesh store, the draw lists, the group-0 buffers (S10 `FrameGpu`,
//! `SurfaceMaterialGpu` array, `InstanceExtraGpu` array, the persistent instance records,
//! the material texture atlas, its sampler and rects, the material data words) with their
//! layout and bind group, the compacted u32 instance id stream, the shader composer and
//! material functions, and the cache of render pipelines per shader variant and
//! [`PipelineSpec`].

use std::cell::{Cell, Ref, RefCell};
use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::num::NonZeroU64;
use std::rc::Rc;
use std::sync::Arc;

use raa_core::{GpuContext, MaterialId, MeshId, RaaError, UniformCache};
use raa_math::{Aabb, Mat4, Vec3};
use raa_mesh::AttributedMesh;
use raa_scene::{InstanceIndex, RenderList, frustum_planes};
use raa_shader::{
    ComposeOptions, Composer, ImpostorStage, MaterialFnId, MaterialFnRegistry, PassKind,
    ShaderError, SlotProvider, TintMode, VariantKey,
};

use crate::area_shadow::MAX_HERO_LIGHTS;
use crate::area_stochastic::AreaStochasticFrame;
use crate::extras::{INSTANCE_EXTRA_GPU_SIZE, InstanceExtra};
use crate::foliage_bindings::{FoliagePipelineCache, FoliagePipelineKey};
use crate::foliage_resources::{FoliageResources, FoliageSource, SourceTriangle};
use crate::frame::FRAME_GPU_SIZE;
use crate::instance_store::InstanceStore;
use crate::library::SurfaceLibrary;
use crate::lod::{LodLevel, LodParams, LodRegistry, shadow_level};
use crate::material::{DrawClass, SURFACE_MATERIAL_GPU_SIZE, SurfaceMaterial};
use crate::material_data::MaterialData;
use crate::meshes::{INSTANCE_SLOT, LitMeshId, MeshStore, STREAM0_SLOT, STREAM1_SLOT};
use crate::prep::{INSTANCE_GPU_SIZE, LitDraw, MaterialClass};
use crate::renderer::{InstanceFrameStats, NO_CAMERA_LEVEL};
use crate::select::{IdPrep, SelectInput};
use crate::slots::default_slot_providers;
use crate::textures::{TEXTURE_RECT_SIZE, TexelData, TextureAtlas, TextureOptions};

/// Stride of S10 vertex stream 0 (S1 Vertex: position, normal).
pub(crate) const STREAM0_STRIDE: u64 = 24;
/// Stride of S10 vertex stream 1 (uv, tangent, colour).
const STREAM1_STRIDE: u64 = 40;

const STREAM0_ATTRIBUTES: [wgpu::VertexAttribute; 2] =
    wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3];

/// Stride of the compacted u32 instance id stream (S1 vertex slot 1).
const ID_STRIDE: u64 = 4;
const PREVIOUS_RECORD_BYTES: usize = 64;

/// Shadow id sections after the camera: 4 CSM cascades plus [`MAX_HERO_LIGHTS`] hero layers.
/// The extra layers are the area heroes followed by the local maps (`MAX_SHADOW_EXTRA_LAYERS`).
pub(crate) const SHADOW_SECTIONS: usize = 4 + crate::MAX_SHADOW_EXTRA_LAYERS;
const _: () = assert!(SHADOW_SECTIONS == 20);

/// The compacted instance id stream: one u32 slot per instance, read by
/// `@builtin(instance_index)` and resolved with `raa_instance(id)`.
const INSTANCE_ATTRIBUTES: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![2 => Uint32];

const STREAM1_ATTRIBUTES: [wgpu::VertexAttribute; 3] =
    wgpu::vertex_attr_array![10 => Float32x2, 11 => Float32x4, 12 => Float32x4];

/// Posed variants (instanced skinning) read the same id stream; the palette base comes
/// from the persistent instance record (group 0 binding 7).
const POSED_INSTANCE_ATTRIBUTES: [wgpu::VertexAttribute; 1] = INSTANCE_ATTRIBUTES;

/// Posed variants read uv and colour from stream 1; the rest tangent comes from slot 3.
const POSED_STREAM1_ATTRIBUTES: [wgpu::VertexAttribute; 2] = [
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x2,
        offset: 0,
        shader_location: 10,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 24,
        shader_location: 12,
    },
];

/// Slot 3 of posed variants: the mesh's 64-byte rest skin records (tangent @24, joints
/// u16x4 @40, weights f32x4 @48).
const SKIN_RECORD_ATTRIBUTES: [wgpu::VertexAttribute; 3] = [
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 24,
        shader_location: 11,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Uint16x4,
        offset: 40,
        shader_location: 13,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 48,
        shader_location: 14,
    },
];

/// Vertex slot of the rest skin records in posed variants.
pub(crate) const SKIN_SLOT: u32 = 3;

/// Stages that read group 0 (the vertex stage reads materials and extras too).
const FRAME_VISIBILITY: wgpu::ShaderStages = wgpu::ShaderStages::VERTEX_FRAGMENT;

/// Fixed-function state of a lit render pipeline beside its shader variant. Together with
/// the [`VariantKey`] and the slots hash it keys the pipeline cache of [`LitHandle::pipeline_for`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct PipelineSpec {
    /// Colour targets in location order (`None` leaves a location without a target).
    pub color_targets: Vec<Option<wgpu::ColorTargetState>>,
    /// Depth state; `None` for a pass without a depth attachment.
    pub depth: Option<wgpu::DepthStencilState>,
    /// Culled face (`Some(Back)` for lit draws, `None` for DOUBLE_SIDED materials).
    pub cull: Option<wgpu::Face>,
    /// Alpha-to-coverage (fur shells).
    pub alpha_to_coverage: bool,
    /// Layout of group 2, private to the pass that binds it.
    pub extra_layout: Option<wgpu::BindGroupLayout>,
}

/// What decides whether a virtualized-geometry instance can leave the lit draw lists
/// (S31/S32): its pose and deformation, draw class, vertex function and colour stream.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct InstanceShape {
    /// The tag has a posed skin draw.
    pub skinned: bool,
    /// The tag's `InstanceExtra` squash or jiggle differ from the S10 defaults.
    pub deformed: bool,
    /// Class of the material.
    pub class: DrawClass,
    /// The material's function defines `material_vertex`.
    pub vertex_fn: bool,
    /// The sub-mesh's lit mesh was uploaded or updated with a colour stream.
    pub has_colors: bool,
}

/// The vertex buffers of every lit pipeline, in slot order: S10 stream 0 at
/// [`STREAM0_SLOT`] (locations 0-1), the compacted u32 instance id stream at
/// [`INSTANCE_SLOT`] (location 2, step Instance) and S10 stream 1 at [`STREAM1_SLOT`]
/// (locations 10-12).
fn vertex_buffer_layouts() -> [Option<wgpu::VertexBufferLayout<'static>>; 3] {
    [
        Some(wgpu::VertexBufferLayout {
            array_stride: STREAM0_STRIDE,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &STREAM0_ATTRIBUTES,
        }),
        Some(wgpu::VertexBufferLayout {
            array_stride: ID_STRIDE,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &INSTANCE_ATTRIBUTES,
        }),
        Some(wgpu::VertexBufferLayout {
            array_stride: STREAM1_STRIDE,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &STREAM1_ATTRIBUTES,
        }),
    ]
}

/// The vertex buffers of a billboard bake draw: stream 0, the bake's own instance id
/// stream (step Instance) and stream 1, matching the standard lit vertex layouts.
pub(crate) fn bake_vertex_buffer_layouts() -> Vec<Option<wgpu::VertexBufferLayout<'static>>> {
    vertex_buffer_layouts().to_vec()
}

/// The vertex buffers of posed variants: stream 0 (rest), the id stream, stream 1
/// without its tangent and the rest skin records in slot 3.
fn posed_vertex_buffer_layouts() -> [Option<wgpu::VertexBufferLayout<'static>>; 4] {
    [
        Some(wgpu::VertexBufferLayout {
            array_stride: STREAM0_STRIDE,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &STREAM0_ATTRIBUTES,
        }),
        Some(wgpu::VertexBufferLayout {
            array_stride: ID_STRIDE,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &POSED_INSTANCE_ATTRIBUTES,
        }),
        Some(wgpu::VertexBufferLayout {
            array_stride: STREAM1_STRIDE,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &POSED_STREAM1_ATTRIBUTES,
        }),
        Some(wgpu::VertexBufferLayout {
            array_stride: crate::skin_views::SKIN_RECORD_STRIDE,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &SKIN_RECORD_ATTRIBUTES,
        }),
    ]
}

/// Group 3 of posed variants: the joint palette, read-only storage (vertex stage).
fn palette_layout_entries() -> [wgpu::BindGroupLayoutEntry; 1] {
    [wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: wgpu::ShaderStages::VERTEX,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: NonZeroU64::new(crate::skin_views::PALETTE_MATRIX_BYTES),
        },
        count: None,
    }]
}

/// S10 group 0: binding 0 `FrameGpu` uniform (`FRAME_GPU_SIZE`), binding 1 `array<SurfaceMaterialGpu>`
/// and binding 2 `array<InstanceExtraGpu>`, both read-only storage; 3, 4, 5 the material
/// texture atlas, its sampler and rects; 6 the material data words (read-only storage);
/// 7 the persistent instance records; 8 the previous affine records (vertex-only storage);
/// 9 the array of pages for exact-size material textures.
pub(crate) fn frame_layout_entries() -> [wgpu::BindGroupLayoutEntry; 10] {
    let read_only = wgpu::BufferBindingType::Storage { read_only: true };
    [
        buffer_entry(0, wgpu::BufferBindingType::Uniform, FRAME_GPU_SIZE),
        buffer_entry(1, read_only, SURFACE_MATERIAL_GPU_SIZE),
        buffer_entry(2, read_only, INSTANCE_EXTRA_GPU_SIZE),
        wgpu::BindGroupLayoutEntry {
            binding: 3,
            visibility: FRAME_VISIBILITY,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 4,
            visibility: FRAME_VISIBILITY,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        },
        buffer_entry(5, read_only, TEXTURE_RECT_SIZE),
        buffer_entry(6, read_only, 4),
        buffer_entry(7, read_only, INSTANCE_GPU_SIZE),
        wgpu::BindGroupLayoutEntry {
            visibility: wgpu::ShaderStages::VERTEX,
            ..buffer_entry(8, read_only, PREVIOUS_RECORD_BYTES)
        },
        wgpu::BindGroupLayoutEntry {
            binding: 9,
            visibility: FRAME_VISIBILITY,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2Array,
                multisampled: false,
            },
            count: None,
        },
    ]
}

/// A buffer of `size` bytes with `usage | COPY_DST`.
fn buffer(
    gpu: &GpuContext,
    label: &'static str,
    size: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    gpu.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: usage | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn buffer_entry(
    binding: u32,
    ty: wgpu::BufferBindingType,
    min_size: usize,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: FRAME_VISIBILITY,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: NonZeroU64::new(min_size as u64),
        },
        count: None,
    }
}

/// A shader refusal as a [`RaaError`], keeping its code (`shader.*`, `material.fn_*`).
fn shader_error(e: ShaderError) -> RaaError {
    RaaError::FrameGraph {
        code: e.code,
        message: e.message,
    }
}

/// Refuses `render.invalid_msaa` unless `msaa` is 1 or 4 (S10 MSAA).
fn check_msaa(msaa: u32) -> Result<(), RaaError> {
    if msaa == 1 || msaa == 4 {
        Ok(())
    } else {
        Err(RaaError::FrameGraph {
            code: "render.invalid_msaa",
            message: format!("msaa must be 1 or 4 samples, got {msaa}"),
        })
    }
}

/// What one draw loop has already set on its render pass: the pipelines it resolved, by
/// variant key (posed bit included) and spec address, and the bound pipeline, vertex
/// streams and index buffer. A draw loop of many sub-meshes then skips the hashed
/// [`PipelineCache`] lookup and every WebGPU call that would rebind the same object.
///
/// A memo lives for ONE pass recording: the specs it keys by address must outlive it and
/// stay in place, and every vertex/index binding of the tracked slots on that pass must go
/// through it ([`LitHandle::bind_selected_mesh_memo`], [`DrawMemo::set_pipeline`]).
#[derive(Default)]
pub struct DrawMemo {
    pipelines: Vec<(VariantKey, usize, wgpu::RenderPipeline)>,
    bound: Option<wgpu::RenderPipeline>,
    stream0: Option<wgpu::Buffer>,
    stream1: Option<wgpu::Buffer>,
    ids: Option<wgpu::Buffer>,
    index: Option<wgpu::Buffer>,
}

impl DrawMemo {
    pub fn new() -> Self {
        Self::default()
    }

    /// The pipeline resolved for (`key`, `spec`) in this memo, else `resolve()` remembered.
    fn pipeline(
        &mut self,
        key: VariantKey,
        spec: &PipelineSpec,
        resolve: impl FnOnce() -> Result<wgpu::RenderPipeline, RaaError>,
    ) -> Result<wgpu::RenderPipeline, RaaError> {
        let address = std::ptr::from_ref(spec) as usize;
        if let Some((_, _, pipeline)) = self
            .pipelines
            .iter()
            .find(|(k, a, _)| *k == key && *a == address)
        {
            return Ok(pipeline.clone());
        }
        let pipeline = resolve()?;
        self.pipelines.push((key, address, pipeline.clone()));
        Ok(pipeline)
    }

    /// `pass.set_pipeline(pipeline)` unless it is already the bound pipeline.
    /// Forgets the bound pipeline after a draw set one outside the memo (foliage).
    pub fn forget_pipeline(&mut self) {
        self.bound = None;
    }

    pub fn set_pipeline(
        &mut self,
        pass: &mut wgpu::RenderPass<'_>,
        pipeline: &wgpu::RenderPipeline,
    ) {
        if self.bound.as_ref() != Some(pipeline) {
            pass.set_pipeline(pipeline);
            self.bound = Some(pipeline.clone());
        }
    }

    /// Sets vertex slot `slot` to the whole of `buffer` unless `held` already is it.
    fn vertex(
        held: &mut Option<wgpu::Buffer>,
        pass: &mut wgpu::RenderPass<'_>,
        slot: u32,
        buffer: &wgpu::Buffer,
    ) {
        if held.as_ref() != Some(buffer) {
            pass.set_vertex_buffer(slot, buffer.slice(..));
            *held = Some(buffer.clone());
        }
    }
}

/// Refuses `foliage.invalid` for a non-finite or singular source transform and returns its
/// inverse-transpose normal matrix (the one [`Mat4::normal_matrix`] gives, checked first so
/// a singular transform is never silently replaced by the identity).
fn source_normal_matrix(m: &Mat4, name: &str) -> Result<[[f32; 4]; 3], RaaError> {
    if !m.cols.iter().flatten().all(|v| v.is_finite()) {
        return Err(foliage_invalid(format!("{name} is not finite")));
    }
    if m.inverse().is_none() {
        return Err(foliage_invalid(format!("{name} is singular")));
    }
    Ok(m.normal_matrix())
}

/// Source position `index` transformed into source-root metres.
fn source_position(source: &AttributedMesh, index: u32, m: &Mat4) -> Result<[f32; 3], RaaError> {
    let position = source
        .base
        .positions
        .get(index as usize)
        .copied()
        .ok_or_else(|| foliage_invalid(format!("source index {index} is out of range")))?;
    if !position.iter().all(|v| v.is_finite()) {
        return Err(foliage_invalid(format!(
            "source position {index} is not finite"
        )));
    }
    Ok(m.transform_point(Vec3::from_array(position)).to_array())
}

/// Source shading normal `index` through `normal_matrix` and renormalised.
fn source_normal(
    source: &AttributedMesh,
    index: u32,
    normal_matrix: [[f32; 4]; 3],
) -> Result<[f32; 3], RaaError> {
    let normal = source
        .base
        .normals
        .get(index as usize)
        .copied()
        .ok_or_else(|| foliage_invalid(format!("source normal {index} is out of range")))?;
    if !normal.iter().all(|v| v.is_finite()) {
        return Err(foliage_invalid(format!(
            "source normal {index} is not finite"
        )));
    }
    let v = Vec3::from_array(normal);
    let t = Vec3::new(
        normal_matrix[0][0] * v.x + normal_matrix[1][0] * v.y + normal_matrix[2][0] * v.z,
        normal_matrix[0][1] * v.x + normal_matrix[1][1] * v.y + normal_matrix[2][1] * v.z,
        normal_matrix[0][2] * v.x + normal_matrix[1][2] * v.y + normal_matrix[2][2] * v.z,
    );
    Ok(t.normalize_or_zero().to_array())
}

/// Source UV `index`, `[0, 0]` when the mesh carries none.
fn source_uv(source: &AttributedMesh, index: u32) -> Result<[f32; 2], RaaError> {
    let uv = source
        .uvs
        .as_ref()
        .and_then(|uvs| uvs.get(index as usize))
        .copied()
        .unwrap_or([0.0, 0.0]);
    if !uv.iter().all(|v| v.is_finite()) {
        return Err(foliage_invalid(format!("source UV {index} is not finite")));
    }
    Ok(uv)
}

/// Refuses `foliage.invalid` with `message`.
fn foliage_invalid(message: impl Into<String>) -> RaaError {
    RaaError::FrameGraph {
        code: "foliage.invalid",
        message: message.into(),
    }
}

/// Hash of `spec` (std SipHash with fixed keys: equal specs hash equal within a process).
fn spec_hash(spec: &PipelineSpec) -> u64 {
    let mut h = DefaultHasher::new();
    spec.hash(&mut h);
    h.finish()
}

/// Key of one cached pipeline: variant, spec hash and the slots hash it was composed with.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
struct CacheKey {
    variant: VariantKey,
    spec: u64,
    slots: u64,
}

/// Built values by [`CacheKey`]. The spec is stored beside each value and compared on a
/// lookup, so two specs with one hash never share a value. A lookup with a slots hash other
/// than the current one empties the cache first: every variant composed with the old slot
/// winners is stale.
#[derive(Debug)]
pub(crate) struct PipelineCache<T> {
    slots: u64,
    entries: HashMap<CacheKey, (PipelineSpec, T)>,
}

impl<T: Clone> PipelineCache<T> {
    pub(crate) fn new() -> Self {
        PipelineCache {
            slots: 0,
            entries: HashMap::new(),
        }
    }

    /// Drops every value (the slot providers changed).
    pub(crate) fn clear(&mut self) {
        self.entries.clear();
    }

    /// Number of cached values.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    /// The value cached for (`variant`, `spec`, `slots`), else `build()` stored and
    /// returned. A failed build stores nothing.
    pub(crate) fn get_or_build<E>(
        &mut self,
        variant: VariantKey,
        spec: &PipelineSpec,
        slots: u64,
        build: impl FnOnce() -> Result<T, E>,
    ) -> Result<T, E> {
        if slots != self.slots {
            self.entries.clear();
            self.slots = slots;
        }
        let key = CacheKey {
            variant,
            spec: spec_hash(spec),
            slots,
        };
        if let Some((stored, value)) = self.entries.get(&key)
            && stored == spec
        {
            return Ok(value.clone());
        }
        let value = build()?;
        self.entries.insert(key, (spec.clone(), value.clone()));
        Ok(value)
    }
}

/// What the renderer, its passes and contributors share (`Rc<RefCell<LitShared>>`). The
/// renderer mutates it in its own methods (uploads, prepare); passes and contributors read
/// it through [`LitHandle`], which only ever borrows it immutably, so a held
/// [`LitHandle::draws`] never blocks [`LitHandle::pipeline_for`] (the cache has its own cell).
#[allow(dead_code, reason = "built and driven by LitRenderer")]
pub(crate) struct LitShared {
    msaa: u32,
    /// Octahedral impostors: the shared atlas, the instance batch and its draws.
    pub(crate) impostors: crate::impostor::system::ImpostorSystem,
    pub(crate) skin_source: crate::skin_views::SkinDrawSource,
    bound_skin: Cell<bool>,
    /// Pipeline warm-up: the camera selects every instance (no frustum test), so a frame
    /// requests the variant of every material of the scene ([`LitHandle::set_select_all`]).
    pub(crate) select_all: Cell<bool>,
    pub(crate) meshes: MeshStore,
    pub(crate) editor: crate::editor::EditorState,
    /// The camera and cascade id sections and their draw lists.
    pub(crate) select: IdPrep,
    /// The persistent instance and extras records by stable scene slot.
    pub(crate) store: InstanceStore,
    pub(crate) lods: LodRegistry,
    pub(crate) lod_options: LodParams,
    /// Cascade caster selection parameters; threshold_px is in shadow-map texels and the
    /// per-tag bias is added to `bias`.
    pub(crate) shadow_lod_options: LodParams,
    /// Camera hysteresis by stable slot; NO_CAMERA_LEVEL means no previous selection.
    pub(crate) levels: Vec<u8>,
    /// Shadow hysteresis by stable slot and caster list (`slot * 8 + list`);
    /// NO_CAMERA_LEVEL means no previous selection.
    pub(crate) shadow_levels: Vec<u8>,
    /// Hero shadow-map view-projections, slot `h` = shadow-array layer `4 + h`; all `None`
    /// until the renderer's prepare writes them.
    pub(crate) area_heroes: [Option<Mat4>; MAX_HERO_LIGHTS],
    /// Number of hero shadow-map layers selected this frame (0 when none).
    pub(crate) area_hero_capacity: u32,
    /// Own shadow-map view-projections of the point/spot lights with `shadowMode: 'map'`
    /// (`local_map.rs`); local layer `i` is shadow-array layer `4 + area_hero_capacity + i`.
    pub(crate) local_maps: [Option<Mat4>; crate::MAX_LOCAL_MAP_LAYERS],
    /// Layers the local maps hold (0 without a map light).
    pub(crate) local_map_capacity: u32,
    /// Mid-tier stochastic shadow frame written by the renderer's prepare (empty until then).
    pub(crate) area_stochastic: AreaStochasticFrame,
    pub(crate) lod_bias: HashMap<u32, i8>,
    pub(crate) stats: InstanceFrameStats,
    /// True when the latest `LitRenderer::prepare` saw the enabled pipeline entry `taa`
    /// (S43): the prepass then carries `VARIANT_FLAG_MOTION_DEFORM` and the frame is jittered.
    pub(crate) temporal_consumer: bool,
    /// True when the latest `LitRenderer::prepare` saw an enabled pipeline entry that may read
    /// the prepass `normal`, `material` or `motion` target (anything but the depth-only readers
    /// of `renderer::DEPTH_ONLY_READERS`). False: the prepass draws its depth-only variants.
    pub(crate) gbuffer_consumer: bool,
    /// `LitRenderer::set_prepass_depth_only_when_unread` (default off).
    pub(crate) prepass_auto_depth_only: bool,
    /// Forward lightingOutput "layers" / "layers-signals" / "layers-interlaced" (camera
    /// forward only); set by `LitRenderer::set_forward_layers`.
    pub(crate) forward_layers: crate::passes::ForwardLayers,
    /// The S10 NDC jitter of viewport 0 in the latest `LitRenderer::prepare` ([0, 0] without a
    /// temporal consumer).
    pub(crate) camera_jitter: [f32; 2],
    pub(crate) materials: SurfaceLibrary,
    pub(crate) fns: MaterialFnRegistry,
    /// S23 tint mode per material; a material absent from the map is `multiply`.
    tint_modes: RefCell<HashMap<MaterialId, TintMode>>,
    composer: Composer,
    /// `composer.slots_hash()`, updated by [`LitShared::add_slot`].
    slots_hash: u64,
    /// Compacted u32 instance ids, 9 sections of `max_instances` (camera + 4 cascades +
    /// 4 hero layers).
    pub(crate) id_buffer: wgpu::Buffer,
    /// The id bytes last written to `id_buffer` by `upload` (camera section) and by the cascade selection
    /// (cascade sections), so a frame whose visible set did not change skips the writes. `id_buffer` is
    /// never recreated and only these two sites write it, each with its offset in the comparison.
    ids_camera_written: UniformCache,
    ids_cascades_written: UniformCache,
    pub(crate) planar_reflection: Option<crate::PlanarReflection>,
    pub(crate) planar_view: Option<crate::planar_reflection::PlanarView>,
    /// `FrameGpu`, `FRAME_GPU_SIZE` bytes.
    frame_buffer: wgpu::Buffer,
    /// Forward preview uniform while a lighting contribution is selected.
    pub(crate) lighting_view_frame: Option<wgpu::Buffer>,
    /// Base group identifies all shared resources, including atlas and instance buffer replacements.
    pub(crate) lighting_view_groups: Option<(wgpu::BindGroup, wgpu::BindGroup)>,
    /// `SurfaceMaterialGpu` array, `max_materials` x 256 B.
    material_buffer: wgpu::Buffer,
    /// Persistent S1 instance records, group-0 binding 7.
    pub(crate) instance_storage: wgpu::Buffer,
    /// S10 affine history, group 0 binding 8, keyed by the same scene slots.
    previous_storage: wgpu::Buffer,
    /// `InstanceExtraGpu` array, one record per slot.
    extras_buffer: wgpu::Buffer,
    /// The frame snapshot the cascade selection reads (index, list, tags, slots).
    pub(crate) index: InstanceIndex,
    pub(crate) items: RenderList,
    pub(crate) item_tags: Vec<u32>,
    pub(crate) item_slots: Vec<u32>,
    /// Reusable cascade frustum result (instance slots) and its per-slot bitset.
    pub(crate) caster_slots: Vec<u32>,
    pub(crate) caster_bits: Vec<u64>,
    /// The slots of the virtualized members that are live this frame (mirrored from
    /// [`VirtualSet`](crate::VirtualSet) by `prepare`); they are left out of the camera and
    /// cascade caster selections.
    pub(crate) virtual_bits: Vec<u64>,
    /// Tags whose `InstanceExtra` squash or jiggle differs from the S10 defaults, mirrored
    /// on `set_instance_extra`/`clear_instance_extra` so eligibility is answerable before
    /// the frame's prepare.
    pub(crate) deformed_tags: HashMap<u32, bool>,
    /// Whether each uploaded lit mesh carried a colour stream, mirrored on
    /// `upload`/`update`/`remove` for [`LitHandle::instance_eligibility`].
    pub(crate) mesh_colors: HashMap<LitMeshId, bool>,
    /// Advances whenever the instance or material storage buffer is (re)created, so
    /// callers rebuild their bind groups.
    storage_generation: u64,
    /// Material classes the cascade selection validates against, rebuilt in place.
    pub(crate) caster_materials: Vec<MaterialClass>,
    /// Scratch of `SurfaceLibrary::write_gpu_all`, preallocated for `max_materials`.
    material_bytes: Vec<u8>,
    /// Material textures, group-0 bindings 3 (atlas), 4 (sampler) and 5 (rects).
    textures: TextureAtlas,
    /// Material data words, group-0 binding 6.
    data: MaterialData,
    frame_layout: wgpu::BindGroupLayout,
    pub(crate) frame_bind_group: wgpu::BindGroup,
    /// The group-1 layout of `raa_pipeline::LightingResources`.
    lighting_layout: wgpu::BindGroupLayout,
    /// The S44 opaque group-1 layout: the full set without the opaque colour and depth (9, 10).
    /// The fullscreen VG kinds lay out group 1 with it so their fragment stage keeps 15
    /// sampled textures (S38/S44).
    opaque_lighting_layout: wgpu::BindGroupLayout,
    /// The transparent group-1 layout: the full set without the spherical/DDGI data (21). The
    /// Transparent kind lays out group 1 with it so that, with the three OIT storage buffers
    /// of group 2, its fragment stage keeps the WebGPU default of 8 storage buffers.
    transparent_lighting_layout: wgpu::BindGroupLayout,
    /// The exact fragment-only group 2 of m7-foliage-resources, shared by every foliage
    /// pipeline and compatible with each [`FoliageResources`] bind group (wgpu pools equal
    /// layouts).
    foliage_layout: wgpu::BindGroupLayout,
    /// The actual entry identity of `foliage_layout`, part of every foliage pipeline cache key.
    foliage_layout_id: u64,
    /// The immutable foliage generation of each material, installed by
    /// [`LitHandle::set_foliage`] and bound per draw by [`LitHandle::bind_foliage`].
    foliage: HashMap<MaterialId, Rc<FoliageResources>>,
    /// Foliage pipelines by mode, actual group-2 layout identity, variant and spec.
    foliage_pipelines: RefCell<FoliagePipelineCache<Arc<wgpu::RenderPipeline>>>,
    pipelines: RefCell<PipelineCache<wgpu::RenderPipeline>>,
    /// Composed WGSL by canonical variant; cleared with the pipeline cache.
    composed: RefCell<HashMap<VariantKey, String>>,
    /// The first function id registered with the same source, per function id. A
    /// registration id is not shader state, so equal sources reuse one variant.
    canonical_fns: RefCell<HashMap<MaterialFnId, MaterialFnId>>,
    /// Group 3 of posed variants and its bind group over the palette (by generation).
    palette_layout: wgpu::BindGroupLayout,
    palette_group: Option<(u64, wgpu::BindGroup)>,
    modules: RefCell<HashMap<String, wgpu::ShaderModule>>,
    content_pipelines: RefCell<HashMap<(String, PipelineSpec), wgpu::RenderPipeline>>,
}

#[allow(dead_code, reason = "built and driven by LitRenderer")]
impl LitShared {
    /// Creates the group-0 buffers (sized for `max_instances` and `max_materials`, at least
    /// one record each), the group-0 layout and bind group, an empty mesh store and draw
    /// lists, the registry with `raa.standard` and a composer with the default slot
    /// providers (S11, priority 0). `lighting_layout` is the group-1 layout of the pipeline's
    /// `LightingResources`; `opaque_lighting_layout` is its S44 opaque set (without bindings
    /// 9 and 10), which the fullscreen VG kinds use; `transparent_lighting_layout` is its set
    /// without binding 21, which the Transparent kind uses. Refuses `render.invalid_msaa`
    /// unless `msaa` is 1 or 4.
    pub(crate) fn new(
        gpu: &GpuContext,
        lighting_layout: &wgpu::BindGroupLayout,
        opaque_lighting_layout: &wgpu::BindGroupLayout,
        transparent_lighting_layout: &wgpu::BindGroupLayout,
        max_instances: u32,
        max_materials: u32,
        msaa: u32,
    ) -> Result<Self, RaaError> {
        check_msaa(msaa)?;
        let mut composer = Composer::new();
        for p in default_slot_providers() {
            composer.add_slot(p).map_err(shader_error)?;
        }
        // raa-pipeline drops binding 21 from the transparent group 1 below 9 fragment storage
        // buffers (LightingResources::transparent_set): the Transparent module must not read it.
        composer.set_transparent_probes(
            gpu.device().limits().max_storage_buffers_per_shader_stage >= 9,
        );
        let instances = u64::from(max_instances.max(1));
        let materials = u64::from(max_materials.max(1));
        let store = InstanceStore::new(max_instances.max(1));
        let instance_bytes = store.instance_bytes().len().max(INSTANCE_GPU_SIZE) as u64;
        let extra_bytes = store.extra_bytes().len().max(INSTANCE_EXTRA_GPU_SIZE) as u64;
        let storage = wgpu::BufferUsages::STORAGE;
        let id_buffer = buffer(
            gpu,
            "raa.lit.ids",
            instances * 9 * ID_STRIDE,
            wgpu::BufferUsages::VERTEX,
        );
        let frame_buffer = buffer(
            gpu,
            "raa.lit.frame",
            FRAME_GPU_SIZE as u64,
            wgpu::BufferUsages::UNIFORM,
        );
        let material_buffer = buffer(
            gpu,
            "raa.lit.materials",
            materials * SURFACE_MATERIAL_GPU_SIZE as u64,
            storage,
        );
        let instance_storage = buffer(gpu, "raa.lit.instance_records", instance_bytes, storage);
        let extras_buffer = buffer(gpu, "raa.lit.extras", extra_bytes, storage);
        let previous_storage = buffer(
            gpu,
            "raa.lit.previous_records",
            store.previous_bytes().len() as u64,
            storage,
        );
        write_prefix(gpu.queue(), &previous_storage, store.previous_bytes());
        let frame_layout =
            gpu.device()
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("raa.lit.frame_layout"),
                    entries: &frame_layout_entries(),
                });
        let palette_layout =
            gpu.device()
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("raa.lit.skin_palette_layout"),
                    entries: &palette_layout_entries(),
                });
        let foliage_layout =
            gpu.device()
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("raa.lit.foliage_layout"),
                    entries: &crate::foliage_resources::foliage_layout_entries(),
                });
        let foliage_layout_id = crate::foliage_bindings::layout_identity(
            &crate::foliage_resources::foliage_layout_entries(),
        );
        let textures = TextureAtlas::new(gpu);
        let data = MaterialData::new(gpu);
        let frame_bind_group = create_frame_bind_group(
            gpu,
            &frame_layout,
            [
                &frame_buffer,
                &material_buffer,
                &extras_buffer,
                &instance_storage,
                &previous_storage,
            ],
            &textures,
            &data,
        );
        Ok(LitShared {
            msaa,
            skin_source: Default::default(),
            bound_skin: Cell::new(false),
            select_all: Cell::new(false),
            meshes: MeshStore::new(),
            editor: crate::editor::EditorState::default(),
            select: IdPrep::new(max_instances, max_materials),
            lods: LodRegistry::new(),
            lod_options: LodParams::default(),
            shadow_lod_options: LodParams::default(),
            levels: vec![NO_CAMERA_LEVEL; store.capacity() as usize],
            shadow_levels: vec![NO_CAMERA_LEVEL; store.capacity() as usize * SHADOW_SECTIONS],
            area_heroes: [None; MAX_HERO_LIGHTS],
            area_hero_capacity: 0,
            local_maps: [None; crate::MAX_LOCAL_MAP_LAYERS],
            local_map_capacity: 0,
            area_stochastic: AreaStochasticFrame::empty(),
            lod_bias: HashMap::new(),
            stats: InstanceFrameStats::default(),
            temporal_consumer: false,
            gbuffer_consumer: true,
            prepass_auto_depth_only: false,
            forward_layers: crate::passes::ForwardLayers::Off,
            camera_jitter: [0.0; 2],
            store,
            materials: SurfaceLibrary::new(),
            fns: MaterialFnRegistry::new(),
            tint_modes: RefCell::new(HashMap::new()),
            slots_hash: composer.slots_hash(),
            impostors: Default::default(),
            composer,
            id_buffer,
            ids_camera_written: UniformCache::new(),
            ids_cascades_written: UniformCache::new(),
            frame_buffer,
            lighting_view_frame: None,
            lighting_view_groups: None,
            material_buffer,
            instance_storage,
            previous_storage,
            extras_buffer,
            index: InstanceIndex::new(),
            items: RenderList::default(),
            item_tags: Vec::new(),
            item_slots: Vec::new(),
            caster_slots: Vec::new(),
            caster_bits: Vec::new(),
            virtual_bits: Vec::new(),
            deformed_tags: HashMap::new(),
            mesh_colors: HashMap::new(),
            storage_generation: 0,
            caster_materials: Vec::with_capacity(materials as usize),
            material_bytes: Vec::with_capacity(materials as usize * SURFACE_MATERIAL_GPU_SIZE),
            textures,
            data,
            frame_layout,
            frame_bind_group,
            planar_reflection: None,
            planar_view: None,
            lighting_layout: lighting_layout.clone(),
            opaque_lighting_layout: opaque_lighting_layout.clone(),
            transparent_lighting_layout: transparent_lighting_layout.clone(),
            foliage_layout,
            foliage_layout_id,
            foliage: HashMap::new(),
            foliage_pipelines: RefCell::new(FoliagePipelineCache::new()),
            pipelines: RefCell::new(PipelineCache::new()),
            composed: RefCell::new(HashMap::new()),
            canonical_fns: RefCell::new(HashMap::new()),
            palette_layout,
            palette_group: None,
            modules: RefCell::new(HashMap::new()),
            content_pipelines: RefCell::new(HashMap::new()),
        })
    }

    /// MSAA sample count of the forward pass.
    pub(crate) fn msaa(&self) -> u32 {
        self.msaa
    }

    /// The slot providers and their winners.
    pub(crate) fn composer(&self) -> &Composer {
        &self.composer
    }

    /// Installs a slot provider (`shader.slot_conflict` on an equal priority, nothing
    /// changed) and clears the pipeline cache.
    pub(crate) fn add_slot(&mut self, p: SlotProvider) -> Result<(), RaaError> {
        self.composer.add_slot(p).map_err(shader_error)?;
        self.slots_hash = self.composer.slots_hash();
        self.pipelines.get_mut().clear();
        self.composed.get_mut().clear();
        self.modules.get_mut().clear();
        self.content_pipelines.get_mut().clear();
        self.foliage_pipelines.get_mut().clear();
        self.impostors.clear_pipelines();
        Ok(())
    }

    /// Registers a user material function (S11 rules, checked against the current slots);
    /// refusals keep their `material.fn_*` / `shader.*` code.
    pub(crate) fn register_user_fn(
        &mut self,
        name: &str,
        wgsl: &str,
    ) -> Result<MaterialFnId, RaaError> {
        self.fns
            .register_user(name, wgsl, &self.composer)
            .map_err(shader_error)
    }

    /// Adds a material texture to the atlas and returns its `raa_texture` id; group 0 is
    /// bound again when the atlas texture is created (first add). Refusals (nothing
    /// changes): `texture.invalid`, `texture.atlas_full`.
    pub(crate) fn add_texture(
        &mut self,
        gpu: &GpuContext,
        width: u32,
        height: u32,
        data: TexelData<'_>,
        options: TextureOptions,
    ) -> Result<u32, RaaError> {
        let (id, changed) = self.textures.add(gpu, width, height, data, options)?;
        if changed {
            self.rebind_material_textures(gpu);
        }
        Ok(id)
    }

    pub(crate) fn add_paged_texture(
        &mut self,
        gpu: &GpuContext,
        width: u32,
        height: u32,
        data: TexelData<'_>,
        options: TextureOptions,
    ) -> Result<u32, RaaError> {
        let (id, changed) = self.textures.add_paged(gpu, width, height, data, options)?;
        if changed {
            self.rebind_material_textures(gpu);
        }
        Ok(id)
    }

    fn rebind_material_textures(&mut self, gpu: &GpuContext) {
        self.frame_bind_group = create_frame_bind_group(
            gpu,
            &self.frame_layout,
            [
                &self.frame_buffer,
                &self.material_buffer,
                &self.extras_buffer,
                &self.instance_storage,
                &self.previous_storage,
            ],
            &self.textures,
            &self.data,
        );
    }

    /// Adds a block of material data words and returns its base; group 0 is bound again
    /// when the buffer grows. Refusals (nothing changes): `material.data_invalid`,
    /// `material.data_full`.
    pub(crate) fn add_material_data(
        &mut self,
        gpu: &GpuContext,
        words: &[u32],
    ) -> Result<u32, RaaError> {
        let (base, grown) = self.data.add(gpu, words)?;
        if grown {
            self.frame_bind_group = create_frame_bind_group(
                gpu,
                &self.frame_layout,
                [
                    &self.frame_buffer,
                    &self.material_buffer,
                    &self.extras_buffer,
                    &self.instance_storage,
                    &self.previous_storage,
                ],
                &self.textures,
                &self.data,
            );
        }
        Ok(base)
    }

    /// Overwrites the block at `base` (same length); `material.data_invalid` otherwise.
    pub(crate) fn set_material_data(
        &mut self,
        gpu: &GpuContext,
        base: u32,
        words: &[u32],
    ) -> Result<(), RaaError> {
        self.data.set(gpu, base, words)
    }

    /// Frees the block at `base`; an unknown base does nothing. Returns whether it was live.
    pub(crate) fn remove_material_data(&mut self, gpu: &GpuContext, base: u32) -> bool {
        self.data.remove(gpu, base)
    }

    /// The material data store (placement, capacity, host copy of the blocks).
    pub(crate) fn material_data(&self) -> &MaterialData {
        &self.data
    }

    /// Removes texture `id`; an unknown or removed id does nothing. Returns whether it was
    /// live.
    pub(crate) fn remove_texture(&mut self, gpu: &GpuContext, id: u32) -> bool {
        let (freed, changed) = self.textures.remove(gpu, id);
        if changed {
            self.rebind_material_textures(gpu);
        }
        freed
    }

    pub(crate) fn trace_texture_atlas(&self) -> wgpu::TextureView {
        self.textures.srgb_view().clone()
    }

    pub(crate) fn texture_content(&self, id: u32) -> Option<(crate::textures::AtlasRect, u64)> {
        self.textures.texture_content(id)
    }

    /// The atlas packing (rects of the live textures).
    pub(crate) fn texture_packer(&self) -> &crate::textures::ShelfPacker {
        self.textures.packer()
    }

    /// Mirrors whether tag `tag` carries extras whose squash or jiggle differ from the S10
    /// defaults; `None` clears it. [`LitHandle::instance_eligibility`] reads this.
    pub(crate) fn mirror_instance_extra(&mut self, tag: u32, extra: Option<&InstanceExtra>) {
        let deformed = extra.is_some_and(|x| {
            let defaults = InstanceExtra::default();
            x.squash != defaults.squash || x.jiggle != defaults.jiggle
        });
        if deformed {
            self.deformed_tags.insert(tag, true);
        } else {
            self.deformed_tags.remove(&tag);
        }
    }

    /// Mirrors whether the uploaded lit mesh `id` carried a colour stream.
    pub(crate) fn set_mesh_colors(&mut self, id: LitMeshId, has_colors: bool) {
        self.mesh_colors.insert(id, has_colors);
    }

    /// Forgets the colour stream of lit mesh `id`.
    pub(crate) fn remove_mesh_colors(&mut self, id: LitMeshId) {
        self.mesh_colors.remove(&id);
    }

    pub(crate) fn camera_group(&self, gpu: &GpuContext, frame: &wgpu::Buffer) -> wgpu::BindGroup {
        create_frame_bind_group(
            gpu,
            &self.frame_layout,
            [
                frame,
                &self.material_buffer,
                &self.extras_buffer,
                &self.instance_storage,
                &self.previous_storage,
            ],
            &self.textures,
            &self.data,
        )
    }

    /// Writes the frame's `FrameGpu`, the changed instance and extras pages, the compacted
    /// id stream and, when the library changed, every material record. A grown store
    /// re-creates its GPU buffers and the frame bind group first.
    pub(crate) fn upload(&mut self, gpu: &GpuContext, frame: &[u8; FRAME_GPU_SIZE]) {
        let queue = gpu.queue();
        queue.write_buffer(&self.frame_buffer, 0, frame);
        self.ensure_store_buffers(gpu);
        self.store
            .upload(queue, &self.instance_storage, &self.extras_buffer);
        self.store.upload_previous(queue, &self.previous_storage);
        let ids = self.select.id_bytes();
        let n = ids.len().min(self.id_buffer.size() as usize);
        if let Some(head) = ids.get(..n).filter(|head| !head.is_empty()) {
            self.ids_camera_written
                .write(queue, &self.id_buffer, 0, head);
        }
        if self.materials.is_dirty() {
            self.materials.write_gpu_all(&mut self.material_bytes);
            write_prefix(queue, &self.material_buffer, &self.material_bytes);
        }
    }

    /// Handoff: `InstanceStore::ensure_previous(&mut self) -> bool`,
    /// `InstanceStore::previous_bytes(&self) -> &[u8]`, and
    /// `InstanceStore::upload_previous(&mut self, queue: &wgpu::Queue, buffer: &wgpu::Buffer) -> u64`
    /// in `crates/raa-lit/src/instance_store.rs` attach the previous mirror to binding 8.
    /// Keys remain scene-instance slots, one per submesh. InstanceStore::ensure already
    /// grows that mirror, so byte length also detects growth consumed by that call.
    /// Re-creates the instance and extras buffers, and the frame bind group over them,
    /// when the store grew past their size.
    fn ensure_store_buffers(&mut self, gpu: &GpuContext) {
        let instances = self.store.instance_bytes().len().max(INSTANCE_GPU_SIZE) as u64;
        let extras = self.store.extra_bytes().len().max(INSTANCE_EXTRA_GPU_SIZE) as u64;
        let previous_grew = self.store.ensure_previous();
        let previous = self.store.previous_bytes().len() as u64;
        let previous_grew = previous_grew || self.previous_storage.size() != previous;
        if previous_grew {
            self.previous_storage = buffer(
                gpu,
                "raa.lit.previous_records",
                previous,
                wgpu::BufferUsages::STORAGE,
            );
        }
        if !previous_grew
            && self.instance_storage.size() == instances
            && self.extras_buffer.size() == extras
        {
            return;
        }
        let storage = wgpu::BufferUsages::STORAGE;
        self.instance_storage = buffer(gpu, "raa.lit.instance_records", instances, storage);
        self.storage_generation = self.storage_generation.wrapping_add(1);
        self.extras_buffer = buffer(gpu, "raa.lit.extras", extras, storage);
        self.frame_bind_group = create_frame_bind_group(
            gpu,
            &self.frame_layout,
            [
                &self.frame_buffer,
                &self.material_buffer,
                &self.extras_buffer,
                &self.instance_storage,
                &self.previous_storage,
            ],
            &self.textures,
            &self.data,
        );
    }

    /// Re-creates the palette bind group when the skin palette buffer was (re)created.
    pub(crate) fn sync_palette_group(&mut self, gpu: &GpuContext) {
        let Some((buffer, generation)) = self.skin_source.palette() else {
            self.palette_group = None;
            return;
        };
        if self
            .palette_group
            .as_ref()
            .is_some_and(|(g, _)| *g == generation)
        {
            return;
        }
        let group = gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("raa.lit.skin_palette"),
            layout: &self.palette_layout,
            entries: &[whole(0, &buffer)],
        });
        self.palette_group = Some((generation, group));
    }

    /// Whether posed draws can bind the palette this frame.
    pub(crate) fn palette_ready(&self) -> bool {
        self.palette_group.is_some()
    }

    /// The local-space bounds of sub-mesh `mesh`, `None` when the id is not uploaded or
    /// has no bounds. Read by the billboard bake to frame every submitted draw.
    pub(crate) fn mesh_bounds(&self, mesh: MeshId) -> Option<Aabb> {
        let sub = self.meshes.submesh(mesh)?;
        self.meshes.info(sub.lit).map(|info| info.bounds)
    }

    /// A group 0 over `buffers` (frame, materials, extras, instance records, previous
    /// records) with this renderer's frame layout, texture atlas and material data, so a
    /// bake renders with isolated uniform/instance state but the existing atlas bindings.
    pub(crate) fn bake_frame_bind_group(
        &self,
        gpu: &GpuContext,
        buffers: [&wgpu::Buffer; 5],
    ) -> wgpu::BindGroup {
        create_frame_bind_group(gpu, &self.frame_layout, buffers, &self.textures, &self.data)
    }

    /// Binds `ids` (the bake's own compacted instance id stream) and sub-mesh `mesh` into
    /// `pass`, returning its index count. The bake never touches the prepared camera ids.
    pub(crate) fn bake_bind_mesh(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        mesh: MeshId,
        ids: &wgpu::Buffer,
    ) -> Result<u32, RaaError> {
        let (g, first, count) = self.meshes.resolve(mesh)?;
        pass.set_vertex_buffer(STREAM0_SLOT, g.stream0.slice(..));
        pass.set_vertex_buffer(INSTANCE_SLOT, ids.slice(..));
        pass.set_vertex_buffer(STREAM1_SLOT, g.stream1.slice(..));
        let start = u64::from(first) * 4;
        let end = start + u64::from(count) * 4;
        let indices = if count == 0 {
            g.index.slice(..)
        } else {
            g.index.slice(start..end)
        };
        pass.set_index_buffer(indices, wgpu::IndexFormat::Uint32);
        Ok(count)
    }

    /// Submits the billboard copies into the installed atlas and updates group 0 before
    /// returning an owned GPU-completion future. No atlas borrow survives submission.
    pub(crate) fn submit_billboard_publication(
        &mut self,
        gpu: &GpuContext,
        targets: &mut crate::BillboardTargets,
    ) -> Result<
        (
            crate::billboard_targets::BillboardAtlasImages,
            impl std::future::Future<Output = Result<(), RaaError>> + 'static + use<>,
        ),
        RaaError,
    > {
        let publication = targets.submit_publish(gpu, &mut self.textures);
        self.frame_bind_group = create_frame_bind_group(
            gpu,
            &self.frame_layout,
            [
                &self.frame_buffer,
                &self.material_buffer,
                &self.extras_buffer,
                &self.instance_storage,
                &self.previous_storage,
            ],
            &self.textures,
            &self.data,
        );
        publication
    }

    /// Mirrors the editor overlay state into the skin draw source (the skin pass builds
    /// overlay geometry only for tags whose outline or wireframe is on).
    pub(crate) fn sync_skin_overlays(&self) {
        use crate::editor::WireframeMode;
        let e = &self.editor;
        self.skin_source.set_overlay_requests(
            e.global != WireframeMode::Off,
            e.wire.iter().map(|(&t, &m)| (t, m != WireframeMode::Off)),
            e.outlines.keys().copied(),
        );
    }

    /// The rest skin records and palette bind group a draw of instance `tag` binds when it
    /// is drawn posed; `None` draws rest (no tag, no pose, skinning disabled or no palette).
    pub(crate) fn posed_binding(
        &self,
        tag: Option<u32>,
    ) -> Option<(wgpu::Buffer, wgpu::BindGroup)> {
        let (_, group) = self.palette_group.as_ref()?;
        let skin = self.skin_source.skin_buffer(tag?)?;
        Some((skin, group.clone()))
    }

    /// The first function id registered with the same WGSL as `id`. Registration ids are
    /// not shader source, so equal functions share one composed variant and one pipeline.
    fn canonical_fn(&self, id: MaterialFnId) -> MaterialFnId {
        if let Some(&canonical) = self.canonical_fns.borrow().get(&id) {
            return canonical;
        }
        let Some(entry) = self.fns.get(id) else {
            return id;
        };
        let end = id.0.min(self.fns.len() as u32);
        let canonical = (0..end)
            .map(MaterialFnId)
            .find(|&other| self.fns.get(other).is_some_and(|e| e.wgsl == entry.wgsl))
            .unwrap_or(id);
        self.canonical_fns.borrow_mut().insert(id, canonical);
        canonical
    }

    /// The composed WGSL of `key`, composed once per canonical variant and reused by every
    /// [`PipelineSpec`] of that variant until the slot providers change.
    fn composed_source(&self, key: &VariantKey) -> Result<String, RaaError> {
        if let Some(wgsl) = self.composed.borrow().get(key) {
            return Ok(wgsl.clone());
        }
        let tint_mode = TintMode::from_variant_flags(key.flags);
        let wgsl = if tint_mode == TintMode::Multiply {
            self.composer.compose(&self.fns, key)
        } else {
            self.composer
                .compose_with(&self.fns, key, &ComposeOptions { tint_mode })
        }
        .map_err(shader_error)?;
        // A posed variant rewrites the composed pass section itself, so composer rewrites
        // of the entry points (tint mode `graph`) keep their skinning. Matching the raw
        // pass source missed them and silently reused the rest pipeline: graph-tinted
        // skinned meshes drew in rest pose.
        let wgsl = if key.flags & crate::skin_draw::POSED != 0 {
            crate::skin_draw::posed_module(&wgsl).ok_or_else(|| RaaError::FrameGraph {
                code: "shader.validate",
                message: format!(
                    "pass {:?}: the composed entry points have no vs_main to skin",
                    key.pass
                ),
            })?
        } else {
            wgsl
        };
        self.composed.borrow_mut().insert(*key, wgsl.clone());
        Ok(wgsl)
    }

    /// The cached pipeline of (`key`, `spec`, current slots), composed and built on a miss.
    fn pipeline_for(
        &self,
        gpu: &GpuContext,
        key: VariantKey,
        spec: &PipelineSpec,
    ) -> Result<wgpu::RenderPipeline, RaaError> {
        check_msaa(key.msaa)?;
        let key = VariantKey {
            material_fn: self.canonical_fn(key.material_fn),
            ..key
        };
        self.pipelines
            .borrow_mut()
            .get_or_build(key, spec, self.slots_hash, || {
                self.build_pipeline(gpu, &key, spec)
            })
    }

    /// Builds the render pipeline of `key` and `spec`: composes/validates its WGSL (shared
    /// by every spec of the variant), with the layouts [group 0, group 1 (lighting),
    /// `spec.extra_layout`]. The fullscreen VG kinds use the S44 opaque group-1 layout
    /// (`opaque_lighting_layout`) instead of the full one. Shadow variants leave group 1
    /// empty: that pass renders the shadow map group 1 samples and reads groups 0 and 2 only.
    /// The fullscreen VG kinds bind no vertex buffer (their `vs_main` reads `vertex_index`).
    fn build_pipeline(
        &self,
        gpu: &GpuContext,
        key: &VariantKey,
        spec: &PipelineSpec,
    ) -> Result<wgpu::RenderPipeline, RaaError> {
        if DEFERRABLE.with(|d| d.get())
            && !self.composed.borrow().contains_key(key)
            && !raa_core::take_variant_build()
        {
            return Err(deferred_variant());
        }
        let wgsl = self.composed_source(key)?;
        // Full source equality guards the hash lookup. Registration ids are not shader state.
        let content_key = (wgsl.clone(), spec.clone());
        if let Some(pipeline) = self.content_pipelines.borrow().get(&content_key) {
            return Ok(pipeline.clone());
        }
        let device = gpu.device();
        let mut modules = self.modules.borrow_mut();
        let module = if let Some(module) = modules.get(&wgsl) {
            module.clone()
        } else {
            // On the asynchronous frame path the browser validates the module off this thread: a
            // refused module fails its pipeline's asynchronous creation (logged, counted, its
            // draws skipped). naga's parse and validation of a 100-180 KB variant here held
            // the frame for tens of milliseconds per variant.
            if !raa_core::skip_module_validation() {
                Composer::validate(&wgsl).map_err(shader_error)?;
            }
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("raa.lit.variant"),
                source: wgpu::ShaderSource::Wgsl(wgsl.clone().into()),
            });
            modules.insert(wgsl, module.clone());
            module
        };
        drop(modules);
        let shadow = key.pass == PassKind::Shadow;
        let fullscreen = matches!(key.pass, PassKind::VgGbuffer | PassKind::VgShade);
        let posed = !fullscreen && key.flags & crate::skin_draw::POSED != 0;
        let lighting = if fullscreen {
            &self.opaque_lighting_layout
        } else if key.pass == PassKind::Transparent {
            &self.transparent_lighting_layout
        } else {
            &self.lighting_layout
        };
        let mut groups = vec![Some(&self.frame_layout), (!shadow).then_some(lighting)];
        if let Some(extra) = &spec.extra_layout {
            groups.push(Some(extra));
        } else if posed {
            groups.push(None);
        }
        if posed {
            groups.push(Some(&self.palette_layout));
        }
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("raa.lit.pipeline_layout"),
            bind_group_layouts: &groups,
            immediate_size: 0,
        });
        let buffers = if fullscreen {
            Vec::new()
        } else if posed {
            posed_vertex_buffer_layouts().to_vec()
        } else {
            vertex_buffer_layouts().to_vec()
        };
        let fragment = (!shadow).then(|| wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &spec.color_targets,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("raa.lit.pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &buffers,
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: spec.cull,
                ..Default::default()
            },
            depth_stencil: spec.depth.clone(),
            multisample: wgpu::MultisampleState {
                count: key.msaa,
                mask: !0,
                alpha_to_coverage_enabled: spec.alpha_to_coverage,
            },
            fragment,
            multiview_mask: None,
            cache: None,
        });
        self.content_pipelines
            .borrow_mut()
            .insert(content_key, pipeline.clone());
        Ok(pipeline)
    }

    /// The foliage pipeline of the canonical `key` and `spec` for `mode`: composed with
    /// `Composer::compose_foliage`, validated, and built with the layouts [group 0, the S44
    /// opaque group 1 (GI retained), the foliage group 2]. The complete layout is validated
    /// before any pipeline is allocated; the cache is keyed by the mode and the actual group-2
    /// layout identity beside the variant and spec hash.
    fn pipeline_for_foliage(
        &self,
        gpu: &GpuContext,
        key: VariantKey,
        spec: &PipelineSpec,
        mode: u32,
    ) -> Result<Arc<wgpu::RenderPipeline>, RaaError> {
        check_msaa(key.msaa)?;
        crate::foliage_bindings::validate_foliage_layouts()?;
        let key = VariantKey {
            material_fn: self.canonical_fn(key.material_fn),
            ..key
        };
        let cache_key =
            FoliagePipelineKey::from_parts(mode, self.foliage_layout_id, key, spec_hash(spec));
        self.foliage_pipelines
            .borrow_mut()
            .get_or_build(cache_key, spec, self.slots_hash, || {
                self.build_foliage_pipeline(gpu, &key, spec, mode)
            })
    }

    /// Composes, validates and builds one foliage render pipeline (see
    /// [`pipeline_for_foliage`](Self::pipeline_for_foliage)).
    fn build_foliage_pipeline(
        &self,
        gpu: &GpuContext,
        key: &VariantKey,
        spec: &PipelineSpec,
        mode: u32,
    ) -> Result<Arc<wgpu::RenderPipeline>, RaaError> {
        let wgsl = self
            .composer
            .compose_foliage(&self.fns, key, mode)
            .map_err(shader_error)?;
        Composer::validate(&wgsl).map_err(shader_error)?;
        let device = gpu.device();
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("raa.lit.foliage.variant"),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("raa.lit.foliage.pipeline_layout"),
            bind_group_layouts: &[
                Some(&self.frame_layout),
                Some(&self.opaque_lighting_layout),
                Some(&self.foliage_layout),
            ],
            immediate_size: 0,
        });
        let buffers = vertex_buffer_layouts();
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("raa.lit.foliage.pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &buffers,
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: spec.cull,
                ..Default::default()
            },
            depth_stencil: spec.depth.clone(),
            multisample: wgpu::MultisampleState {
                count: key.msaa,
                mask: !0,
                alpha_to_coverage_enabled: spec.alpha_to_coverage,
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &spec.color_targets,
            }),
            multiview_mask: None,
            cache: None,
        });
        Ok(Arc::new(pipeline))
    }
}

/// The group-0 bind group: `buffers` (frame, materials, extras, instance records) at
/// bindings 0..3, 7 and 8, atlas entries 3..6 and 9, and the material data words at 6.
fn create_frame_bind_group(
    gpu: &GpuContext,
    layout: &wgpu::BindGroupLayout,
    buffers: [&wgpu::Buffer; 5],
    textures: &TextureAtlas,
    data: &MaterialData,
) -> wgpu::BindGroup {
    let [frame, materials, extras, instances, previous] = buffers;
    let [atlas, sampler, rects, pages] = textures.bind_entries();
    gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("raa.lit.frame_bind_group"),
        layout,
        entries: &[
            whole(0, frame),
            whole(1, materials),
            whole(2, extras),
            whole(7, instances),
            whole(8, previous),
            atlas,
            sampler,
            rects,
            pages,
            data.bind_entry(),
        ],
    })
}

fn whole(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

/// The group-0 layout of the foliage appearance compute pipeline: bindings 0-7 and 9 of
/// `frame_layout_entries` with `COMPUTE` visibility. Binding 8 (the vertex-only previous
/// records) is left out so the compute group keeps six storage buffers.
fn compute_frame_layout(gpu: &GpuContext) -> wgpu::BindGroupLayout {
    let entries: Vec<_> = frame_layout_entries()
        .into_iter()
        .filter(|entry| entry.binding != 8)
        .map(|entry| wgpu::BindGroupLayoutEntry {
            visibility: wgpu::ShaderStages::COMPUTE,
            ..entry
        })
        .collect();
    gpu.device()
        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("raa.lit.compute_frame_layout"),
            entries: &entries,
        })
}

/// A compute group 0 over the renderer's live frame, material, extras and instance buffers,
/// its current material textures and data (bindings 0-7 and 9 of `frame_layout_entries`).
fn create_material_compute_group(
    gpu: &GpuContext,
    layout: &wgpu::BindGroupLayout,
    buffers: [&wgpu::Buffer; 4],
    textures: &TextureAtlas,
    data: &MaterialData,
) -> wgpu::BindGroup {
    let [frame, materials, extras, instances] = buffers;
    let [atlas, sampler, rects, pages] = textures.bind_entries();
    gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("raa.lit.material_compute_group"),
        layout,
        entries: &[
            whole(0, frame),
            whole(1, materials),
            whole(2, extras),
            atlas,
            sampler,
            rects,
            pages,
            data.bind_entry(),
            whole(7, instances),
        ],
    })
}

/// Writes the part of `bytes` that fits `buffer` at offset 0 (nothing when empty).
fn write_prefix(queue: &wgpu::Queue, buffer: &wgpu::Buffer, bytes: &[u8]) {
    let n = bytes.len().min(buffer.size() as usize);
    if let Some(head) = bytes.get(..n)
        && !head.is_empty()
    {
        queue.write_buffer(buffer, 0, head);
    }
}

/// The five culling planes of one shadow cascade: its frustum without the near plane,
/// in the order left, right, bottom, top, far. Casters between the sun and the
/// cascade box would be clipped by an orthographic near plane, so they are kept.
pub(crate) fn cascade_planes(view_proj: Mat4) -> [[f32; 4]; 5] {
    let [left, right, bottom, top, _near, far] = frustum_planes(view_proj);
    [left, right, bottom, top, far]
}

/// The level mesh of cascade `cascade` for a rest instance in `slot` (level 0 when the
/// slot has no previous selection or the mesh has no chain).
fn cascade_mesh(
    lods: &LodRegistry,
    levels: &[u8],
    cascade: usize,
    slot: u32,
    mesh: MeshId,
) -> MeshId {
    let index = slot as usize * SHADOW_SECTIONS + cascade;
    let level = levels.get(index).copied().unwrap_or(NO_CAMERA_LEVEL);
    lods.chain(mesh)
        .and_then(|chain| chain.get(level as usize))
        .map_or(mesh, |level| level.mesh)
}

/// Computes one cascade's shadow hysteresis level per stable slot before `IdPrep` reads
/// them (its level lookup is an immutable `Fn`). A posed tag drops its previous level:
/// its draw binds the full mesh's rest skin records.
#[allow(clippy::too_many_arguments)]
fn cascade_levels(
    list: &RenderList,
    tags: &[u32],
    slots: &[u32],
    cascade: usize,
    lods: &LodRegistry,
    levels: &mut [u8],
    bias: &HashMap<u32, i8>,
    options: &LodParams,
    texel_world: f32,
    skinned: &dyn Fn(u32) -> Option<crate::skin_views::SkinDraw>,
) {
    for ((item, &tag), &slot) in list.items.iter().zip(tags).zip(slots) {
        let Some(level) = levels.get_mut(slot as usize * SHADOW_SECTIONS + cascade) else {
            continue;
        };
        if skinned(tag).is_some() {
            *level = NO_CAMERA_LEVEL;
            continue;
        }
        let Some(chain) = lods.chain(item.mesh) else {
            *level = NO_CAMERA_LEVEL;
            continue;
        };
        let world = &item.world;
        let scales: [f32; 3] = std::array::from_fn(|i| {
            let c = world.cols[i];
            Vec3::new(c[0], c[1], c[2]).length()
        });
        let world_scale = if scales.iter().all(|scale| scale.is_finite()) {
            scales.into_iter().fold(0.0, f32::max)
        } else {
            f32::NAN
        };
        let params = LodParams {
            bias: options.bias + f32::from(bias.get(&tag).copied().unwrap_or(0)),
            ..*options
        };
        let prev = (*level != NO_CAMERA_LEVEL).then_some(*level as usize);
        *level = shadow_level(chain, world_scale, texel_world, prev, &params) as u8;
    }
}

/// The GPU buffers of one lit sub-mesh and the range it draws in the index buffer (S10).
#[derive(Clone, Debug)]
pub struct LitMeshStorage {
    /// S10 stream 0 (24 B per vertex: position xyz, normal xyz), `VERTEX | STORAGE`.
    pub stream0: wgpu::Buffer,
    /// u32 triangle-list indices, `INDEX | STORAGE`.
    pub index: wgpu::Buffer,
    /// First index of the sub-mesh in `index`.
    pub first_index: u32,
    /// Index count of the sub-mesh.
    pub index_count: u32,
    /// Vertex count of the lit mesh.
    pub vertex_count: u32,
    /// Changes whenever the lit mesh's buffers are recreated by upload or update.
    pub key: u64,
}

/// Shared view of the lit renderer for passes and contributors (an `Rc` to the renderer's
/// state; clones share it). Every method borrows the state immutably.
#[derive(Clone)]
pub struct LitHandle {
    pub(crate) shared: Rc<RefCell<LitShared>>,
}

impl LitHandle {
    #[allow(dead_code, reason = "created by LitRenderer::handle")]
    pub(crate) fn new(shared: Rc<RefCell<LitShared>>) -> Self {
        LitHandle { shared }
    }

    /// The camera draws of `class` in submission order (transparent: back to front).
    /// Instances `first_instance..first_instance + instance_count` index the compacted id
    /// stream (`@builtin(instance_index)`), whose ids address the instance records.
    pub fn draws(&self, class: DrawClass) -> Ref<'_, [LitDraw]> {
        self.camera_draws(class)
    }

    /// The camera draws of `class`; shadows draw their own cascade sections through
    /// [`cascade_draws`](Self::cascade_draws).
    pub fn camera_draws(&self, class: DrawClass) -> Ref<'_, [LitDraw]> {
        Ref::map(self.shared.borrow(), |s| s.select.draws(class))
    }

    /// The caster draws of list `0..8` for `class`: lists 0 to 3 are the sun cascades and
    /// lists 4 to 7 the hero layers. Empty for Transparent, a list `>= 8` or a list that
    /// was not selected this frame.
    pub fn cascade_draws(&self, cascade: usize, class: DrawClass) -> Ref<'_, [LitDraw]> {
        Ref::map(self.shared.borrow(), |s| {
            s.select.cascade_draws(cascade, class)
        })
    }

    /// The hero shadow-map view-projections the renderer's prepare wrote: hero slot `h` is
    /// shadow-array layer `4 + h`. `[None; MAX_HERO_LIGHTS]` while the shared state is busy
    /// or before any prepare.
    ///
    /// Handoff: card 'raa-shadow: hero shadow-map layers rendered by shadow.csm' calls
    /// [`LitHandle::area_hero_targets`], [`LitHandle::area_hero_capacity`] and
    /// [`LitHandle::select_casters`] with `matrices` of up to 8 entries (the 4 sun cascades,
    /// then up to 4 hero view-projections from [`hero_view_proj`](crate::hero_view_proj)).
    /// Today these accessors copy `LitShared::area_heroes` and
    /// `LitShared::area_hero_capacity`, which stay all-`None`/0 until the renderer's
    /// prepare writes them, and `select_casters` fills caster lists 0 to 7 for the matrices
    /// it receives.
    pub fn area_hero_targets(&self) -> [Option<Mat4>; MAX_HERO_LIGHTS] {
        self.shared
            .try_borrow()
            .map_or([None; MAX_HERO_LIGHTS], |s| s.area_heroes)
    }

    /// World bounds of every bounded instance of the scene the last prepare snapshotted
    /// (the instance index's root); `None` without bounded instances or while the shared
    /// state is busy. The sun shadow uses it to cover the whole scene.
    pub fn scene_bounds(&self) -> Option<raa_math::Aabb> {
        self.shared.try_borrow().ok()?.index.root_bounds()
    }

    /// Every extra shadow-array layer `shadow.csm` renders after the cascades: the area-light
    /// heroes (slots `0..area_hero_capacity`), then the local maps of the point/spot lights with
    /// `shadowMode: 'map'`. Layer `4 + i` for entry `i`; `None` entries stay unrendered.
    pub fn shadow_extra_targets(&self) -> [Option<Mat4>; crate::MAX_SHADOW_EXTRA_LAYERS] {
        let mut out = [None; crate::MAX_SHADOW_EXTRA_LAYERS];
        if let Ok(s) = self.shared.try_borrow() {
            let area = (s.area_hero_capacity as usize).min(MAX_HERO_LIGHTS);
            out[..area].copy_from_slice(&s.area_heroes[..area]);
            let local = (s.local_map_capacity as usize).min(crate::MAX_LOCAL_MAP_LAYERS);
            out[area..area + local].copy_from_slice(&s.local_maps[..local]);
        }
        out
    }

    /// The number of extra layers [`LitHandle::shadow_extra_targets`] describes (area hero
    /// capacity plus local map capacity).
    pub fn shadow_extra_capacity(&self) -> u32 {
        self.shared.try_borrow().map_or(0, |s| {
            s.area_hero_capacity.min(MAX_HERO_LIGHTS as u32)
                + s.local_map_capacity.min(crate::MAX_LOCAL_MAP_LAYERS as u32)
        })
    }

    /// The number of hero shadow-map layers the renderer's prepare selected; 0 while the
    /// shared state is busy or before any prepare.
    pub fn area_hero_capacity(&self) -> u32 {
        self.shared.try_borrow().map_or(0, |s| s.area_hero_capacity)
    }

    /// The mid-tier area-stochastic frame the renderer's prepare wrote for the prepared view;
    /// [`AreaStochasticFrame::empty`] while the shared state is busy or before any prepare.
    ///
    /// Handoff: card 'raa-gi: AreaShadowPart and the gi.area-shadow feature pass (order 43) publishing the mask' calls [`LitHandle::area_stochastic`]; today it returns a copy of
    /// `LitShared.area_stochastic` (the 80-byte slot table, its per-slot generations and the
    /// occupied slot count), or the empty frame when the shared state is borrowed.
    pub fn area_stochastic(&self) -> AreaStochasticFrame {
        self.shared
            .try_borrow()
            .map_or(AreaStochasticFrame::empty(), |s| s.area_stochastic)
    }

    /// The world boxes of the casters that changed since the snapshot in `previous` (indexed by
    /// instance slot): the old and the new box of every moved, added or removed bounded
    /// instance, plus the box of every skinned instance (its pose may move without changing its
    /// bounds), appended to `out`. `previous` becomes this frame's snapshot; `scratch` is reused
    /// storage. The virtual shadow map invalidates the pages under these boxes.
    pub fn caster_changes(
        &self,
        previous: &mut Vec<Option<raa_math::Aabb>>,
        scratch: &mut Vec<Option<raa_math::Aabb>>,
        out: &mut Vec<raa_math::Aabb>,
    ) {
        let Ok(s) = self.shared.try_borrow() else {
            return;
        };
        let capacity = (s.store.capacity() as usize).max(previous.len());
        scratch.clear();
        scratch.resize(capacity, None);
        let skins = s.skin_source.0.borrow();
        let has_palette = s.palette_ready();
        for (i, &slot) in s.item_slots.iter().enumerate() {
            let Some(bounds) = s.index.bounds(slot).flatten() else {
                continue;
            };
            if let Some(entry) = scratch.get_mut(slot as usize) {
                *entry = Some(bounds);
            }
            let tag = s.item_tags.get(i).copied().unwrap_or(0);
            if has_palette && skins.draw(tag).is_some() {
                out.push(bounds);
            }
        }
        // Impostor casters are not scene instances: their own changes.
        s.impostors.drain_shadow_changes(out);
        previous.resize(capacity, None);
        for (old, new) in previous.iter().zip(scratch.iter()) {
            if old != new {
                out.extend(old.iter().chain(new.iter()).copied());
            }
        }
        std::mem::swap(previous, scratch);
    }

    /// Selects the casters of up to 8 caster lists from the frame snapshot
    /// [`LitRenderer::prepare`] left in the shared state, writes their compacted id sections
    /// after the camera section and records the id counts of lists 0 to 3 in the frame
    /// stats.
    ///
    /// Caster lists 0 to 3 come from the cascade matrices: `matrices[i]` is cascade `i`'s
    /// orthographic view-projection. Caster lists 4 to 7 come from hero view-projections:
    /// `matrices[4 + h]` is hero slot `h`'s perspective matrix
    /// ([`hero_view_proj`](crate::hero_view_proj)), rendered to shadow-array layer `4 + h`.
    /// For every list, `texel_world` is `2 / (resolution * |matrices[i].cols[0][0]|)`.
    /// Casters are the rest instances passing that list's frustum without its near plane (a
    /// reusable query result and bitset); posed instances are always selected. The level
    /// mesh comes from [`shadow_level`] with the tag's bias.
    ///
    /// Called by the shadow feature's prepare, after [`LitRenderer::prepare`] and before the
    /// frame graph records, so the matrix list and the shared snapshot are one frame.
    pub fn select_casters(
        &self,
        gpu: &GpuContext,
        matrices: &[Mat4],
        resolution: u32,
    ) -> Result<(), RaaError> {
        let mut guard = self.shared.borrow_mut();
        let s: &mut LitShared = &mut guard;

        // The material classes the cascade validation reads (rebuilt in place).
        s.caster_materials.clear();
        for id in 0..s.materials.len() as u32 {
            if let Some(m) = s.materials.get(MaterialId(id)) {
                s.caster_materials.push(MaterialClass::of(m));
            }
        }

        let capacity = s.store.capacity() as usize;
        s.shadow_levels
            .resize(capacity * SHADOW_SECTIONS, NO_CAMERA_LEVEL);
        let words = capacity.div_ceil(64).max(1);
        if s.caster_bits.len() != words {
            s.caster_bits.resize(words, 0);
        }

        let source = s.skin_source.clone();
        let skins = source.0.borrow();
        let has_palette = s.palette_ready();
        let skinned = |tag: u32| has_palette.then(|| skins.draw(tag)).flatten();
        let meshes = &s.meshes;
        let known_mesh = |m: MeshId| meshes.submesh(m).is_some();
        let class_handled = |_: DrawClass| true;

        for (cascade, matrix) in matrices.iter().take(SHADOW_SECTIONS).enumerate() {
            let planes = cascade_planes(*matrix);
            s.index.query_frustum(&planes, &mut s.caster_slots);
            s.caster_bits.fill(0);
            for &slot in &s.caster_slots {
                let slot = slot as usize;
                if let Some(word) = s.caster_bits.get_mut(slot / 64) {
                    *word |= 1u64 << (slot % 64);
                }
            }
            // Pipeline warm-up (set_select_all): every caster, so the Shadow variants of draws outside
            // the warm-up camera's cascades (a Play copy's props at the spawn) compile in the hidden
            // frames, not at the first visible frame of the game.
            if s.select_all.get() {
                s.caster_bits.fill(u64::MAX);
            }
            let texel_world = if resolution == 0 {
                0.0
            } else {
                2.0 / (resolution as f32 * matrix.cols[0][0].abs())
            };
            cascade_levels(
                &s.items,
                &s.item_tags,
                &s.item_slots,
                cascade,
                &s.lods,
                &mut s.shadow_levels,
                &s.lod_bias,
                &s.shadow_lod_options,
                texel_world,
                &skinned,
            );
            let bits = &s.caster_bits;
            let virtual_bits = &s.virtual_bits;
            // raa-vg draws its members into the cascade layers only: a hero layer (list 4 and
            // up) has no virtualized caster pass, so its list keeps the members, or a
            // virtualized instance never casts an area-light hero shadow.
            let virtual_drawn_elsewhere = (cascade as u32) < crate::HERO_LAYER_BASE;
            let selected = |i: usize| -> bool {
                let Some(item) = s.items.items.get(i) else {
                    return false;
                };
                if s.lods.is_level(item.mesh) {
                    return false;
                }
                let slot = s.item_slots.get(i).copied().unwrap_or(u32::MAX) as usize;
                if virtual_drawn_elsewhere && crate::virtual_set::slot_member(virtual_bits, slot) {
                    return false;
                }
                let tag = s.item_tags.get(i).copied().unwrap_or(0);
                if skinned(tag).is_some() {
                    return true;
                }
                bits.get(slot / 64)
                    .is_some_and(|word| word & (1u64 << (slot % 64)) != 0)
            };
            let level_mesh = |slot: u32, mesh: MeshId| {
                cascade_mesh(&s.lods, &s.shadow_levels, cascade, slot, mesh)
            };
            let input = SelectInput {
                list: &s.items,
                tags: &s.item_tags,
                slots: &s.item_slots,
                selected: &selected,
                materials: &s.caster_materials,
                // Caster draws are not sorted, so their view depth is never read.
                view: Mat4::IDENTITY,
                known_mesh: &known_mesh,
                class_handled: &class_handled,
                level_mesh: &level_mesh,
            };
            let before = s.select.id_count();
            s.select.prepare_cascade(cascade, &input, &skinned)?;
            if let Some(count) = s.stats.cascades.get_mut(cascade) {
                *count = s.select.id_count() - before;
            }
        }

        // The camera section is already uploaded at offset 0; write only the cascades.
        let start = s.select.camera_count() as usize * ID_STRIDE as usize;
        let bytes = &s.select.id_bytes()[start..];
        if !bytes.is_empty() {
            s.ids_cascades_written
                .write(gpu.queue(), &s.id_buffer, start as u64, bytes);
        }
        Ok(())
    }

    /// Sets the vertex buffers of sub-mesh `mesh` and the id stream (stream 0 at slot 0,
    /// ids at slot 1, stream 1 at slot 2) and binds the index buffer starting at
    /// the sub-mesh's first index ([`submesh_range`](Self::submesh_range)), so
    /// `draw_indexed(0..count, 0, first..first + n)` draws exactly the sub-mesh. Returns
    /// `count`, the sub-mesh's index count. Unknown ids give `render.unknown_mesh`.
    pub fn bind_mesh(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        mesh: MeshId,
    ) -> Result<u32, RaaError> {
        self.bind_selected_mesh(pass, mesh, None)
    }

    pub(crate) fn bind_selected_mesh(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        mesh: MeshId,
        capture: Option<&crate::planar_reflection::PlanarView>,
    ) -> Result<u32, RaaError> {
        let s = self.shared.borrow();
        let (selection, ids) =
            capture.map_or((&s.select, &s.id_buffer), |view| (&view.select, &view.ids));
        let (mesh, tag) = selection.mesh_binding(mesh);
        let (g, first, count) = s.meshes.resolve(mesh)?;
        let posed = s.posed_binding(tag);
        s.bound_skin.set(posed.is_some());
        pass.set_vertex_buffer(STREAM0_SLOT, g.stream0.slice(..));
        if let Some((skin, palette)) = &posed {
            // Instanced skinning: rest skin records in slot 3, the palette in group 3.
            pass.set_vertex_buffer(SKIN_SLOT, skin.slice(..));
            pass.set_bind_group(crate::skin_draw::PALETTE_GROUP, palette, &[]);
        }
        pass.set_vertex_buffer(INSTANCE_SLOT, ids.slice(..));
        pass.set_vertex_buffer(STREAM1_SLOT, g.stream1.slice(..));
        let start = u64::from(first) * 4;
        let end = start + u64::from(count) * 4;
        let indices = if count == 0 {
            g.index.slice(..)
        } else {
            g.index.slice(start..end)
        };
        pass.set_index_buffer(indices, wgpu::IndexFormat::Uint32);
        Ok(count)
    }

    /// [`bind_mesh`](Self::bind_mesh) through `memo`; see
    /// [`bind_selected_mesh_memo`](Self::bind_selected_mesh_memo). Returns the sub-mesh's
    /// index range in its lit mesh's whole index buffer (empty: skip the draw).
    pub fn bind_mesh_memo(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        mesh: MeshId,
        memo: &mut DrawMemo,
    ) -> Result<std::ops::Range<u32>, RaaError> {
        self.bind_selected_mesh_memo(pass, mesh, None, memo)
    }

    /// [`bind_selected_mesh`](Self::bind_selected_mesh) through `memo`: the same streams
    /// and ids, but the WHOLE index buffer of the lit mesh, and only the bindings that differ
    /// from what `memo` holds on `pass`. Returns the sub-mesh's index range in that buffer
    /// (`first..first + count`); empty when the sub-mesh has no indices (skip the draw).
    pub(crate) fn bind_selected_mesh_memo(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        mesh: MeshId,
        capture: Option<&crate::planar_reflection::PlanarView>,
        memo: &mut DrawMemo,
    ) -> Result<std::ops::Range<u32>, RaaError> {
        let s = self.shared.borrow();
        let (selection, ids) =
            capture.map_or((&s.select, &s.id_buffer), |view| (&view.select, &view.ids));
        let (mesh, tag) = selection.mesh_binding(mesh);
        let (g, first, count) = s.meshes.resolve(mesh)?;
        let posed = s.posed_binding(tag);
        s.bound_skin.set(posed.is_some());
        DrawMemo::vertex(&mut memo.stream0, pass, STREAM0_SLOT, &g.stream0);
        if let Some((skin, palette)) = &posed {
            // Instanced skinning: rest skin records in slot 3, the palette in group 3.
            pass.set_vertex_buffer(SKIN_SLOT, skin.slice(..));
            pass.set_bind_group(crate::skin_draw::PALETTE_GROUP, palette, &[]);
        }
        DrawMemo::vertex(&mut memo.ids, pass, INSTANCE_SLOT, ids);
        DrawMemo::vertex(&mut memo.stream1, pass, STREAM1_SLOT, &g.stream1);
        if memo.index.as_ref() != Some(&g.index) {
            pass.set_index_buffer(g.index.slice(..), wgpu::IndexFormat::Uint32);
            memo.index = Some(g.index.clone());
        }
        Ok(first..first.saturating_add(count))
    }

    /// [`pipeline_for`](Self::pipeline_for) remembered in `memo` (the posed bit of the last
    /// [`bind_selected_mesh_memo`](Self::bind_selected_mesh_memo) is part of the key).
    pub fn pipeline_memo(
        &self,
        gpu: &GpuContext,
        key: VariantKey,
        spec: &PipelineSpec,
        memo: &mut DrawMemo,
    ) -> Result<wgpu::RenderPipeline, RaaError> {
        let s = self.shared.borrow();
        let mut key = key;
        if s.bound_skin.get() && !matches!(key.pass, PassKind::VgGbuffer | PassKind::VgShade) {
            key.flags |= crate::skin_draw::POSED;
        }
        memo.pipeline(key, spec, || s.pipeline_for(gpu, key, spec))
    }

    /// [`pipeline_memo`](Self::pipeline_memo), or `None` when the variant is new and this
    /// frame's variant budget is spent ([`raa_core::take_variant_build`]): the caller skips
    /// the draw and counts it ([`raa_core::note_deferred_draw`]); a later frame composes it.
    pub fn pipeline_memo_deferred(
        &self,
        gpu: &GpuContext,
        key: VariantKey,
        spec: &PipelineSpec,
        memo: &mut DrawMemo,
    ) -> Result<Option<wgpu::RenderPipeline>, RaaError> {
        deferrable(|| self.pipeline_memo(gpu, key, spec, memo))
    }

    /// [`pipeline_for_draw_memo`](Self::pipeline_for_draw_memo), or `None` like
    /// [`pipeline_memo_deferred`](Self::pipeline_memo_deferred).
    pub fn pipeline_for_draw_memo_deferred(
        &self,
        gpu: &GpuContext,
        mesh: MeshId,
        key: VariantKey,
        spec: &PipelineSpec,
        memo: &mut DrawMemo,
    ) -> Result<Option<wgpu::RenderPipeline>, RaaError> {
        deferrable(|| self.pipeline_for_draw_memo(gpu, mesh, key, spec, memo))
    }

    /// [`pipeline_for_draw`](Self::pipeline_for_draw) remembered in `memo`.
    pub fn pipeline_for_draw_memo(
        &self,
        gpu: &GpuContext,
        mesh: MeshId,
        key: VariantKey,
        spec: &PipelineSpec,
        memo: &mut DrawMemo,
    ) -> Result<wgpu::RenderPipeline, RaaError> {
        let s = self.shared.borrow();
        let mut key = key;
        if s.posed_binding(s.select.mesh_binding(mesh).1).is_some() {
            key.flags |= crate::skin_draw::POSED;
        }
        memo.pipeline(key, spec, || s.pipeline_for(gpu, key, spec))
    }

    /// `(first_index, index_count)` of sub-mesh `mesh` in its lit mesh's index buffer;
    /// `(0, 0)` when unknown.
    pub fn submesh_range(&self, mesh: MeshId) -> (u32, u32) {
        let s = self.shared.borrow();
        s.meshes
            .submesh_range(s.select.mesh_binding(mesh).0)
            .unwrap_or((0, 0))
    }

    /// The immutable source-root triangles of `draws` for `generation`.
    ///
    /// Every tuple is `(mesh, material, source_tag, model_to_root, foliage)` in input draw
    /// order; the triangles of each sub-mesh follow their ascending source index. Source
    /// positions go to source-root through `model_to_root` and source shading normals
    /// through its inverse transpose, so they stay independent of proxy geometry. Empty
    /// draws give no triangles and zero bounds; unknown or removed mesh ids, non-finite or
    /// singular transforms and malformed triangles give `foliage.invalid`. The retained
    /// sources live beside the GPU buffers and only an upload, update or removal replaces
    /// them, so an intervening pass cannot invalidate a snapshot.
    ///
    /// Handoff: 'Evaluate unlit source appearance for foliage baking' calls
    /// [`LitHandle::foliage_source`], which today returns the retained source-root
    /// triangles, bounds, `root_world` and `generation` of the ordered draw tuples.
    /// Handoff: 'Publish completed foliage assets in the renderer' calls
    /// [`LitHandle::foliage_source`] with the ordered mesh/material/tag/transform/foliage
    /// tuples and receives the same immutable source snapshot for its generation.
    /// Handoff: 'Expose asynchronous foliage preparation to JavaScript' calls
    /// [`LitHandle::foliage_source`] after resolving the descriptor's source instance
    /// handles, keeping its source draw materials separate from the compiled LOD1 material.
    pub fn foliage_source(
        &self,
        draws: &[(MeshId, MaterialId, u32, Mat4, bool)],
        root_world: Mat4,
        generation: u32,
    ) -> Result<FoliageSource, RaaError> {
        if draws.is_empty() {
            return Ok(FoliageSource {
                triangles: Vec::new(),
                min: [0.0; 3],
                max: [0.0; 3],
                root_world,
                generation,
            });
        }
        source_normal_matrix(&root_world, "root_world")?;
        let s = self.shared.borrow();
        // The snapshot is reserved once at its exact size, fallibly: growing it by pushes
        // held the old and the doubled list at once (up to three times the snapshot), and
        // a refused growth aborted the wasm module instead of returning an error.
        let total = draws.iter().fold(0usize, |sum, draw| {
            let count = s.meshes.source(draw.0).map_or(0, |(_, _, count)| count);
            sum.saturating_add(count as usize / 3)
        });
        // 108 B per `SourceTriangle`: 281 808 720 B for the 2 609 340-triangle sample tree.
        crate::foliage_bake::report_foliage_stage(
            "source snapshot",
            total.saturating_mul(std::mem::size_of::<SourceTriangle>()),
            total,
        );
        let mut triangles: Vec<SourceTriangle> = Vec::new();
        triangles.try_reserve_exact(total).map_err(|_| {
            foliage_invalid(format!(
                "foliage source of {total} triangles needs {} bytes the heap cannot hold",
                total.saturating_mul(std::mem::size_of::<SourceTriangle>())
            ))
        })?;
        let mut bounds = Aabb::EMPTY;
        for &(mesh, material, source_tag, model_to_root, foliage) in draws {
            let normal_matrix = source_normal_matrix(&model_to_root, "model_to_root")?;
            let (source, first, count) = s
                .meshes
                .source(mesh)
                .ok_or_else(|| foliage_invalid(format!("mesh {} is not uploaded", mesh.0)))?;
            let start = first as usize;
            let end = start
                .checked_add(count as usize)
                .filter(|&end| end <= source.base.indices.len())
                .ok_or_else(|| {
                    foliage_invalid(format!(
                        "mesh {} range {start}..+{count} leaves its index buffer",
                        mesh.0
                    ))
                })?;
            let indices = &source.base.indices[start..end];
            if !indices.len().is_multiple_of(3) {
                return Err(foliage_invalid(format!(
                    "mesh {} sub-mesh index count {count} is not a multiple of 3",
                    mesh.0
                )));
            }
            for triangle in indices.as_chunks::<3>().0 {
                let index = [triangle[0], triangle[1], triangle[2]];
                let positions = [
                    source_position(source, index[0], &model_to_root)?,
                    source_position(source, index[1], &model_to_root)?,
                    source_position(source, index[2], &model_to_root)?,
                ];
                for position in positions {
                    bounds.include(Vec3::from_array(position));
                }
                triangles.push(SourceTriangle {
                    positions,
                    normals: [
                        source_normal(source, index[0], normal_matrix)?,
                        source_normal(source, index[1], normal_matrix)?,
                        source_normal(source, index[2], normal_matrix)?,
                    ],
                    uv: [
                        source_uv(source, index[0])?,
                        source_uv(source, index[1])?,
                        source_uv(source, index[2])?,
                    ],
                    material: material.0,
                    source_tag,
                    foliage,
                });
            }
        }
        let (min, max) = if triangles.is_empty() {
            ([0.0; 3], [0.0; 3])
        } else {
            (bounds.min.to_array(), bounds.max.to_array())
        };
        Ok(FoliageSource {
            triangles,
            min,
            max,
            root_world,
            generation,
        })
    }

    /// The buffers of sub-mesh `mesh` with its range and lit mesh vertex count; `None` for
    /// an unknown or removed id. Resolves the given id itself, never the LOD selection.
    /// The key changes whenever the lit mesh's buffers are recreated by upload or update.
    pub fn mesh_storage(&self, mesh: MeshId) -> Option<LitMeshStorage> {
        let s = self.shared.borrow();
        let (g, first, count) = s.meshes.resolve(s.select.mesh_binding(mesh).0).ok()?;
        Some(LitMeshStorage {
            stream0: g.stream0.clone(),
            index: g.index.clone(),
            first_index: first,
            index_count: count,
            vertex_count: g.vertex_count(),
            key: g.key(),
        })
    }

    /// Clears `out` and copies the detail chain of `full` (the full mesh first at error 0,
    /// then the coarser levels by increasing error), returning `true`. Without a chain
    /// `out` stays empty and it returns `false`.
    pub fn lod_chain_into(&self, full: MeshId, out: &mut Vec<LodLevel>) -> bool {
        out.clear();
        let s = self.shared.borrow();
        match s.lods.chain(full) {
            Some(chain) => {
                out.extend_from_slice(chain);
                true
            }
            None => false,
        }
    }

    /// The compacted u32 instance id stream (4 B per id, camera section first).
    pub fn id_buffer(&self) -> wgpu::Buffer {
        self.shared.borrow().id_buffer.clone()
    }

    pub(crate) fn planar_view(&self) -> Option<Ref<'_, crate::planar_reflection::PlanarView>> {
        Ref::filter_map(self.shared.borrow(), |s| {
            s.planar_view.as_ref().filter(|view| view.ready())
        })
        .ok()
    }

    /// The persistent slot of `instance` (its scene index) while that slot is below the
    /// instance store capacity; `None` past it.
    pub fn instance_slot(&self, instance: raa_scene::InstanceId) -> Option<u32> {
        let slot = instance.to_bits() as u32;
        (slot < self.shared.borrow().store.capacity()).then_some(slot)
    }

    /// The persistent S1 instance records (S10 group-0 binding 7), one per scene slot.
    pub fn instance_storage(&self) -> wgpu::Buffer {
        self.shared.borrow().instance_storage.clone()
    }

    /// The `SurfaceMaterialGpu` array (S10 group-0 binding 1).
    pub fn material_storage(&self) -> wgpu::Buffer {
        self.shared.borrow().material_buffer.clone()
    }

    /// The slot-indexed `InstanceExtraGpu` array (S10 group-0 binding 2).
    pub fn extras_storage(&self) -> wgpu::Buffer {
        self.shared.borrow().extras_buffer.clone()
    }

    /// Advances whenever the instance or material storage buffer is (re)created, so a
    /// caller holding a bind group over them knows when to rebuild it.
    pub fn storage_generation(&self) -> u64 {
        self.shared.borrow().storage_generation
    }

    /// Row 0..2 of slot's `RaaPreviousInstanceGpu` when its history is valid (the record's
    /// `previous_valid` is 1); `None` otherwise or past the record range.
    pub fn previous_instance_row(&self, slot: u32) -> Option<[[f32; 4]; 3]> {
        let s = self.shared.borrow();
        let bytes = s.store.previous_bytes();
        let start = (slot as usize).checked_mul(64)?;
        let record = bytes.get(start..start + 64)?;
        let valid = u32::from_le_bytes(record.get(48..52)?.try_into().ok()?);
        if valid == 0 {
            return None;
        }
        let mut rows = [[0.0f32; 4]; 3];
        for (row, out) in rows.iter_mut().enumerate() {
            for (col, value) in out.iter_mut().enumerate() {
                let offset = row * 16 + col * 4;
                *value = f32::from_le_bytes(record.get(offset..offset + 4)?.try_into().ok()?);
            }
        }
        Some(rows)
    }

    /// The function of material `material`: its [`SurfaceModel::Function`] id, or
    /// [`MaterialFnId::STANDARD`] for flat, standard and unknown ids.
    pub fn material_fn_of(&self, material: MaterialId) -> MaterialFnId {
        let s = self.shared.borrow();
        s.materials
            .get(material)
            .map_or(MaterialFnId::STANDARD, |m| MaterialClass::of(m).material_fn)
    }

    /// Whether scene tag `tag` drawing sub-mesh `mesh` with `material` can stay on the
    /// forward path (S31/S32). Answerable before the frame's prepare: the renderer mirrors
    /// the deformation and colour-stream state into the shared state.
    pub fn instance_eligibility(
        &self,
        tag: u32,
        mesh: MeshId,
        material: MaterialId,
    ) -> InstanceShape {
        let s = self.shared.borrow();
        let class = s
            .materials
            .get(material)
            .map_or(DrawClass::Opaque, |m| MaterialClass::of(m).class);
        let material_fn = s
            .materials
            .get(material)
            .map_or(MaterialFnId::STANDARD, |m| MaterialClass::of(m).material_fn);
        let vertex_fn = s.fns.get(material_fn).is_some_and(|entry| entry.has_vertex);
        let has_colors = s
            .meshes
            .submesh(mesh)
            .and_then(|record| s.mesh_colors.get(&record.lit))
            .copied()
            .unwrap_or(false);
        let skinned = s.palette_ready() && s.skin_source.draw(tag).is_some();
        InstanceShape {
            skinned,
            deformed: s.deformed_tags.get(&tag).copied().unwrap_or(false),
            class,
            vertex_fn,
            has_colors,
        }
    }

    /// The S10 group-0 layout: `FrameGpu` uniform (`FRAME_GPU_SIZE`), `array<SurfaceMaterialGpu>`,
    /// `array<InstanceExtraGpu>` and `array<RaaInstanceGpu>` read-only storage, then the
    /// material texture atlas (`texture_2d<f32>`), its filtering sampler and
    /// `array<vec4<f32>>` rects, and the material data words.
    pub fn frame_layout(&self) -> wgpu::BindGroupLayout {
        self.shared.borrow().frame_layout.clone()
    }

    /// The group-1 lighting layout of the lit pipelines (the bake binds the pipeline's
    /// lighting resources to it).
    pub(crate) fn lighting_layout(&self) -> wgpu::BindGroupLayout {
        self.shared.borrow().lighting_layout.clone()
    }

    /// A group 0 over the bake's own buffers and this renderer's atlas bindings.
    pub(crate) fn bake_frame_bind_group(
        &self,
        gpu: &GpuContext,
        buffers: [&wgpu::Buffer; 5],
    ) -> wgpu::BindGroup {
        self.shared.borrow().bake_frame_bind_group(gpu, buffers)
    }

    /// Binds sub-mesh `mesh` and the bake's id stream into `pass`; returns its index count.
    pub(crate) fn bake_bind_mesh(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        mesh: MeshId,
        ids: &wgpu::Buffer,
    ) -> Result<u32, RaaError> {
        self.shared.borrow().bake_bind_mesh(pass, mesh, ids)
    }

    /// The local-space bounds of sub-mesh `mesh` (used by the billboard bake framing).
    pub(crate) fn mesh_bounds(&self, mesh: MeshId) -> Option<Aabb> {
        self.shared.borrow().mesh_bounds(mesh)
    }

    /// A clone of the renderer's S10 `FrameGpu` uniform buffer: `FRAME_GPU_SIZE` (768) bytes,
    /// usage UNIFORM | COPY_DST. It is created once in `LitShared::new`, rewritten by every
    /// [`LitRenderer::prepare`] (one per viewport, before that viewport's submission) and
    /// never replaced, so a binding to it always sees the latest frame's `camera_jitter`
    /// and `temporal` lanes (S43).
    ///
    /// Handoff: card 'raa-js: install TAA (m31) and give each viewport its own TAA history'
    /// takes `LitHandle::frame_buffer`, which today returns a clone of that live 768-byte
    /// `FrameGpu` uniform buffer; the card passes it to `raa_taa::TaaFeature::install`.
    /// Handoff: card 'raa-taa: software-GPU frame test with the lit renderer' takes
    /// `LitHandle::frame_buffer` for the same `raa_taa::TaaFeature::install`; today it
    /// returns that same live `FrameGpu` uniform buffer after the last prepare.
    pub fn frame_buffer(&self) -> wgpu::Buffer {
        self.shared.borrow().frame_buffer.clone()
    }

    /// True when the latest [`LitRenderer::prepare`] saw the enabled pipeline entry `taa`
    /// (S43); the prepass then adds `raa_shader::VARIANT_FLAG_MOTION_DEFORM` to its keys.
    /// Pipeline warm-up: while on, the camera selection of each prepare skips the frustum
    /// test (every non-virtual instance is drawn), so one frame builds the forward, prepass
    /// and shadow variants of every material in the scene, on screen or not.
    pub fn set_select_all(&self, on: bool) {
        self.shared.borrow().select_all.set(on);
    }

    /// Whether [`set_select_all`](Self::set_select_all) is on.
    pub fn select_all(&self) -> bool {
        self.shared.borrow().select_all.get()
    }

    pub(crate) fn temporal_consumer(&self) -> bool {
        self.shared.borrow().temporal_consumer
    }

    pub(crate) fn gbuffer_consumer(&self) -> bool {
        self.shared.borrow().gbuffer_consumer
    }

    /// The forward layers mode of the camera forward pass.
    pub(crate) fn forward_layers(&self) -> crate::passes::ForwardLayers {
        self.shared.borrow().forward_layers
    }

    /// The S10 NDC jitter the latest [`LitRenderer::prepare`] gave the projection of the frame
    /// ([0, 0] when no temporal consumer is enabled): screen passes that rebuild positions from
    /// the depth target take it off before the unjittered inverse projection.
    pub fn camera_jitter_ndc(&self) -> [f32; 2] {
        self.shared
            .try_borrow()
            .map_or([0.0; 2], |s| s.camera_jitter)
    }

    /// The group-0 bind group over the renderer's frame, material and extras buffers and the
    /// texture atlas. It is replaced when the first texture creates the atlas: fetch it for
    /// each frame rather than keeping it.
    pub fn frame_bind_group(&self) -> wgpu::BindGroup {
        self.shared.borrow().frame_bind_group.clone()
    }

    /// Group 0 for the displayed direct-only or indirect-only lighting view.
    /// A combined-lighting capture uses the ordinary frame group.
    pub fn lighting_view_group(&self, gpu: &GpuContext) -> Option<wgpu::BindGroup> {
        let mut shared = self.shared.borrow_mut();
        let frame = shared.lighting_view_frame.as_ref()?;
        if let Some((base, view)) = &shared.lighting_view_groups
            && base == &shared.frame_bind_group
        {
            return Some(view.clone());
        }
        let view = shared.camera_group(gpu, frame);
        shared.lighting_view_groups = Some((shared.frame_bind_group.clone(), view.clone()));
        Some(view)
    }

    /// The WGSL source of material function `id`, after the canonical-id mapping the
    /// pipeline cache uses (`canonical_fn`): a clone of the registry entry's
    /// source, or `None` when `id` is unknown. No borrow of the shared state outlives it.
    ///
    /// Handoff: cards 'Assemble stochastic foliage and its volume' and 'Run differentiable
    /// foliage optimization' reach this method only through `sample_foliage_albedo`
    /// (`crates/raa-lit/src/foliage_appearance.rs`); it gives that compute pass the source
    /// material function of its native generation.
    pub fn material_fn_source(&self, id: MaterialFnId) -> Option<String> {
        let s = self.shared.borrow();
        s.fns
            .get(s.canonical_fn(id))
            .map(|entry| entry.wgsl.clone())
    }

    /// The compute-visible group 0 of the foliage appearance pipeline: a new layout with
    /// bindings 0-7 and 9 of `frame_layout_entries` at `COMPUTE` visibility (binding 8, the
    /// vertex-only previous records, is left out) and a bind group over the renderer's live
    /// frame, material, extras and instance buffers, its current texture atlas and material
    /// data. Fetch the pair again for each submission: the atlas can replace its bindings.
    ///
    /// Handoff: cards 'Assemble stochastic foliage and its volume' and 'Run differentiable
    /// foliage optimization' reach this method only through `sample_foliage_albedo`
    /// (`crates/raa-lit/src/foliage_appearance.rs`); it binds the renderer's live material
    /// resources to that compute pass.
    pub fn material_compute_group(
        &self,
        gpu: &GpuContext,
    ) -> (wgpu::BindGroupLayout, wgpu::BindGroup) {
        let s = self.shared.borrow();
        let layout = compute_frame_layout(gpu);
        let group = create_material_compute_group(
            gpu,
            &layout,
            [
                &s.frame_buffer,
                &s.material_buffer,
                &s.extras_buffer,
                &s.instance_storage,
            ],
            &s.textures,
            &s.data,
        );
        (layout, group)
    }

    /// The render pipeline of shader variant `key` with the fixed-function state `spec`:
    /// composed by raa-shader (material function, slot winners, pass entry points),
    /// validated with naga and built with the layouts [group 0, group 1 lighting,
    /// `spec.extra_layout`] (shadow variants leave group 1 empty) and the vertex buffers of
    /// [`bind_mesh`](Self::bind_mesh). Cached by (key, spec hash, slots hash); a function
    /// whose WGSL equals an earlier registration reuses that function's variant, and
    /// installing a slot provider clears the cache. Refusals: `render.invalid_msaa` (key
    /// msaa not 1 or 4) and the raa-shader codes (`shader.unknown_fn`,
    /// `shader.slot_missing`, `shader.parse`, `shader.validate`).
    pub fn pipeline_for(
        &self,
        gpu: &GpuContext,
        key: VariantKey,
        spec: &PipelineSpec,
    ) -> Result<wgpu::RenderPipeline, RaaError> {
        let s = self.shared.borrow();
        let mut key = key;
        if s.bound_skin.get() && !matches!(key.pass, PassKind::VgGbuffer | PassKind::VgShade) {
            key.flags |= crate::skin_draw::POSED;
        }
        s.pipeline_for(gpu, key, spec)
    }

    /// The pipeline of a draw of prepared binding `mesh`: the posed (instanced skinning)
    /// variant when [`bind_mesh`](Self::bind_mesh) binds that draw posed, else the rest
    /// variant. Unlike [`pipeline_for`](Self::pipeline_for) it does not depend on the last
    /// bound mesh, so it can be resolved before any draw is bound (fur plans in prepare).
    pub fn pipeline_for_draw(
        &self,
        gpu: &GpuContext,
        mesh: MeshId,
        key: VariantKey,
        spec: &PipelineSpec,
    ) -> Result<wgpu::RenderPipeline, RaaError> {
        let s = self.shared.borrow();
        let mut key = key;
        if s.posed_binding(s.select.mesh_binding(mesh).1).is_some() {
            key.flags |= crate::skin_draw::POSED;
        }
        s.pipeline_for(gpu, key, spec)
    }

    /// Whether a draw of prepared binding `mesh` is drawn posed (instanced skinning).
    pub fn draw_is_posed(&self, mesh: MeshId) -> bool {
        let s = self.shared.borrow();
        s.posed_binding(s.select.mesh_binding(mesh).1).is_some()
    }

    /// Instances of the one impostor draw a `stage` pass would record (0: no draw).
    pub fn impostor_instances(&self, stage: ImpostorStage) -> u32 {
        self.shared.borrow().impostors.instance_count(stage)
    }

    /// Records the single instanced draw of every impostor placement of the prepared view.
    /// The caller has bound group 0 and, for the camera stages, the S44 opaque lighting
    /// group 1. `flags` are the pass's forward variant flags.
    pub(crate) fn record_impostors(
        &self,
        gpu: &GpuContext,
        pass: &mut wgpu::RenderPass<'_>,
        stage: ImpostorStage,
        msaa: u32,
        flags: u32,
        spec: &PipelineSpec,
    ) -> Result<(), RaaError> {
        let s = self.shared.borrow();
        s.impostors.record(
            gpu,
            pass,
            (stage, msaa, flags),
            spec,
            crate::impostor::system::PipelineParts {
                composer: &s.composer,
                fns: &s.fns,
                frame_layout: &s.frame_layout,
                lighting_layout: &s.opaque_lighting_layout,
            },
        )
    }

    /// Records the shadow-casting impostor placements into a depth-only caster pass with
    /// one instanced draw. The caller has bound group 0 and its caster group 2;
    /// `spec.extra_layout` is that group's layout. Binds group 3 and vertex slot 0, so it
    /// follows the mesh casters.
    pub fn record_impostor_casters(
        &self,
        gpu: &GpuContext,
        pass: &mut wgpu::RenderPass<'_>,
        spec: &PipelineSpec,
    ) -> Result<(), RaaError> {
        if self.impostor_instances(ImpostorStage::Shadow) == 0 {
            return Ok(());
        }
        self.shared.borrow().impostors.count_shadow_layer();
        self.record_impostors(gpu, pass, ImpostorStage::Shadow, 1, 0, spec)
    }

    /// Installs (`Some`) or clears (`None`) the immutable foliage resource generation of
    /// `material`. The association keeps an `Rc` of the generation; a detach removes the
    /// entry before the caller drops its own reference, so no pipeline or draw can resolve a
    /// released asset.
    ///
    /// Handoff: 'Publish completed foliage assets in the renderer' calls
    /// [`LitHandle::set_foliage`] with `Some(completed immutable generation)` after GPU
    /// completion and with `None` before releasing that asset; today it stores or removes the
    /// `MaterialId`-keyed `Rc<FoliageResources>` association and returns `Ok(())`. This is the
    /// association entry point the earlier handoff on `FoliageResources::new`
    /// (`crates/raa-lit/src/foliage_resources.rs:301`) names for that card.
    pub fn set_foliage(
        &self,
        material: MaterialId,
        resources: Option<Rc<FoliageResources>>,
    ) -> Result<(), RaaError> {
        let mut s = self.shared.borrow_mut();
        match resources {
            Some(resources) => {
                s.foliage.insert(material, resources);
            }
            None => {
                s.foliage.remove(&material);
            }
        }
        Ok(())
    }

    /// The mode rank (m7-foliage-resources: spom 0 to differentiable 5) of the generation
    /// associated with `material`, or `None` when the material has no foliage resources.
    pub fn foliage_mode(&self, material: MaterialId) -> Option<u32> {
        self.shared
            .borrow()
            .foliage
            .get(&material)
            .map(|resources| resources.params().mode)
    }

    /// The cached foliage render pipeline of `material` for variant `key` and `spec`:
    /// composed by `Composer::compose_foliage` for the material's mode and built with the
    /// layouts [group 0, the S44 opaque group 1 (GI, weather and local lights retained), the
    /// m7-foliage-resources group 2]. The complete groups 0+1+2 are validated against the
    /// fragment limits (16 sampled textures, 8 storage buffers) before any pipeline is
    /// allocated, and the cache is keyed by mode and the actual group-2 layout identity
    /// beside the variant and spec hash. A material without a generation returns
    /// `foliage.invalid`; a posed (skinned) draw is refused, because foliage is rest-only.
    pub fn pipeline_for_foliage(
        &self,
        gpu: &GpuContext,
        mesh: MeshId,
        key: VariantKey,
        spec: &PipelineSpec,
        material: MaterialId,
    ) -> Result<Arc<wgpu::RenderPipeline>, RaaError> {
        let s = self.shared.borrow();
        if s.posed_binding(s.select.mesh_binding(mesh).1).is_some() {
            return Err(foliage_invalid(format!(
                "material {} draws a posed foliage mesh {mesh:?}, which foliage never does",
                material.0
            )));
        }
        let mode = s.foliage.get(&material).map_or_else(
            || {
                Err(foliage_invalid(format!(
                    "material {} has no foliage resources",
                    material.0
                )))
            },
            |resources| Ok(resources.params().mode),
        )?;
        s.pipeline_for_foliage(gpu, key, spec, mode)
    }

    /// Binds the immutable group 2 of `material`'s foliage generation into `pass` (group 1
    /// stays the pass's complete opaque lighting group, bound once per pass). A material
    /// without a generation returns `foliage.invalid` and binds nothing.
    ///
    /// Handoff: 'Draw foliage in the opaque prepass and forward pass' calls
    /// [`LitHandle::bind_foliage`] and [`LitHandle::pipeline_for_foliage`] while recording a
    /// foliage material in both passes; today `bind_foliage` binds group 2 from the retained
    /// `FoliageResources`, and `pipeline_for_foliage` returns the cached pipeline whose group 1
    /// is the S44 opaque layout and whose group 2 is the m7-foliage-resources layout.
    pub fn bind_foliage<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        material: MaterialId,
    ) -> Result<(), RaaError> {
        let s = self.shared.borrow();
        let resources = s.foliage.get(&material).ok_or_else(|| {
            foliage_invalid(format!("material {} has no foliage resources", material.0))
        })?;
        pass.set_bind_group(2, resources.bind_group(), &[]);
        Ok(())
    }

    /// Stores the S23 tint mode of material `id` (`multiply` by default). Draws of a
    /// material in `graph` mode carry [`material_variant_flags`](Self::material_variant_flags)
    /// in their [`VariantKey`], so their pipelines compose without the post-material tint
    /// colour multiply; the variants of the other mode stay cached.
    pub fn set_material_tint_mode(&self, id: MaterialId, mode: TintMode) {
        let s = self.shared.borrow();
        let mut modes = s.tint_modes.borrow_mut();
        if mode == TintMode::Multiply {
            modes.remove(&id);
        } else {
            modes.insert(id, mode);
        }
    }

    /// The S23 tint mode of material `id` (`multiply` when never set).
    pub fn material_tint_mode(&self, id: MaterialId) -> TintMode {
        let s = self.shared.borrow();
        let mode = s.tint_modes.borrow().get(&id).copied();
        mode.unwrap_or_default()
    }

    /// The [`VariantKey::flags`] bits a draw of material `id` adds to its material flags:
    /// [`raa_shader::VARIANT_FLAG_TINT_GRAPH`] in tint mode `graph`, 0 otherwise.
    pub fn material_variant_flags(&self, id: MaterialId) -> u32 {
        self.material_tint_mode(id).variant_flag()
    }

    /// Connect the skin pass's live views before preparing draws. Bind each mesh before
    /// requesting its pipeline so the auxiliary tangent layout matches that draw.
    pub fn set_skin_views(&self, views: &crate::SkinViews) {
        let mut s = self.shared.borrow_mut();
        s.skin_source = views.draw_source();
        s.palette_group = None;
        s.sync_skin_overlays();
    }

    /// MSAA sample count of the forward pass (1 or 4).
    pub fn msaa(&self) -> u32 {
        self.shared.borrow().msaa()
    }

    /// A copy of material `id` of the library, if it exists.
    pub fn material_record(&self, id: MaterialId) -> Option<SurfaceMaterial> {
        self.shared.borrow().materials.get(id).cloned()
    }
}

thread_local! {
    /// Set while a draw resolves its pipeline through a `*_deferred` method.
    static DEFERRABLE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

const DEFERRED_VARIANT: &str = "pipeline.deferred_variant";

fn deferred_variant() -> RaaError {
    RaaError::FrameGraph {
        code: DEFERRED_VARIANT,
        message: "new material variant left for a later frame (variant budget spent)".into(),
    }
}

/// Runs `resolve` with new variants subject to the frame's budget; a deferred variant is `None`.
fn deferrable(
    resolve: impl FnOnce() -> Result<wgpu::RenderPipeline, RaaError>,
) -> Result<Option<wgpu::RenderPipeline>, RaaError> {
    let previous = DEFERRABLE.with(|d| d.replace(true));
    let result = resolve();
    DEFERRABLE.with(|d| d.set(previous));
    match result {
        Ok(pipeline) => Ok(Some(pipeline)),
        Err(RaaError::FrameGraph {
            code: DEFERRED_VARIANT,
            ..
        }) => Ok(None),
        Err(error) => Err(error),
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    fn key(pass: PassKind, msaa: u32) -> VariantKey {
        VariantKey {
            material_fn: MaterialFnId::STANDARD,
            pass,
            msaa,
            flags: 0,
        }
    }

    fn forward_spec() -> PipelineSpec {
        PipelineSpec {
            color_targets: vec![Some(wgpu::ColorTargetState {
                format: raa_pipeline::HDR_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            depth: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            cull: Some(wgpu::Face::Back),
            alpha_to_coverage: false,
            extra_layout: None,
        }
    }

    /// Looks up (`k`, `spec`, `slots`) and counts the builds in `builds`; the built value
    /// is the build number.
    fn lookup(
        cache: &mut PipelineCache<u32>,
        builds: &Cell<u32>,
        k: VariantKey,
        spec: &PipelineSpec,
        slots: u64,
    ) -> u32 {
        let got: Result<u32, ()> = cache.get_or_build(k, spec, slots, || {
            builds.set(builds.get() + 1);
            Ok(builds.get())
        });
        got.expect("build succeeds")
    }

    #[test]
    fn same_key_and_spec_hit_the_cache() {
        let mut cache = PipelineCache::new();
        let builds = Cell::new(0);
        let k = key(PassKind::Forward, 4);
        let first = lookup(&mut cache, &builds, k, &forward_spec(), 7);
        let again = lookup(&mut cache, &builds, k, &forward_spec().clone(), 7);
        assert_eq!((first, again, builds.get(), cache.len()), (1, 1, 1, 1));
    }

    #[test]
    fn other_key_or_spec_misses() {
        let mut cache = PipelineCache::new();
        let builds = Cell::new(0);
        let spec = forward_spec();
        lookup(&mut cache, &builds, key(PassKind::Forward, 4), &spec, 7);
        lookup(&mut cache, &builds, key(PassKind::Forward, 1), &spec, 7);
        lookup(&mut cache, &builds, key(PassKind::Prepass, 4), &spec, 7);
        let flagged = VariantKey {
            flags: crate::FLAG_DOUBLE_SIDED,
            ..key(PassKind::Forward, 4)
        };
        lookup(&mut cache, &builds, flagged, &spec, 7);
        let double_sided = PipelineSpec {
            cull: None,
            ..forward_spec()
        };
        lookup(
            &mut cache,
            &builds,
            key(PassKind::Forward, 4),
            &double_sided,
            7,
        );
        let coverage = PipelineSpec {
            alpha_to_coverage: true,
            ..forward_spec()
        };
        lookup(&mut cache, &builds, key(PassKind::Forward, 4), &coverage, 7);
        assert_eq!((builds.get(), cache.len()), (6, 6));
        // Every one of them is now a hit.
        lookup(&mut cache, &builds, key(PassKind::Forward, 1), &spec, 7);
        lookup(&mut cache, &builds, key(PassKind::Forward, 4), &coverage, 7);
        assert_eq!(builds.get(), 6);
    }

    #[test]
    fn slots_change_misses_and_clears_the_cache() {
        let mut cache = PipelineCache::new();
        let builds = Cell::new(0);
        let k = key(PassKind::Forward, 4);
        let spec = forward_spec();
        lookup(&mut cache, &builds, k, &spec, 7);
        lookup(&mut cache, &builds, key(PassKind::Prepass, 1), &spec, 7);
        assert_eq!(cache.len(), 2);
        assert_eq!(lookup(&mut cache, &builds, k, &spec, 8), 3);
        assert_eq!(cache.len(), 1, "entries of the old slots are dropped");
        assert_eq!(lookup(&mut cache, &builds, k, &spec, 8), 3);
        // Back to the old slots: composed again, not served from a stale entry.
        assert_eq!(lookup(&mut cache, &builds, k, &spec, 7), 4);
        cache.clear();
        assert_eq!(lookup(&mut cache, &builds, k, &spec, 7), 5);
    }

    #[test]
    fn failed_build_is_not_cached() {
        let mut cache: PipelineCache<u32> = PipelineCache::new();
        let k = key(PassKind::Forward, 4);
        let spec = forward_spec();
        let err = cache.get_or_build(k, &spec, 7, || Err(check_msaa(2).unwrap_err()));
        assert_eq!(err.unwrap_err().code(), "render.invalid_msaa");
        assert_eq!(cache.len(), 0);
        let builds = Cell::new(0);
        assert_eq!(lookup(&mut cache, &builds, k, &spec, 7), 1);
    }

    #[test]
    fn equal_specs_hash_equal() {
        assert_eq!(
            spec_hash(&forward_spec()),
            spec_hash(&forward_spec().clone())
        );
        assert_ne!(
            spec_hash(&forward_spec()),
            spec_hash(&PipelineSpec::default())
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn live_handle_reuses_equal_sources_and_keeps_distinct_render_states() {
        let Some(gpu) = raa_core::testing::software_gpu() else {
            raa_core::testing::skip("content_cache", "no adapter");
            return;
        };
        let lighting = raa_pipeline::LightingResources::new(&gpu);
        let mut shared = LitShared::new(
            &gpu,
            lighting.layout(),
            lighting.opaque_layout(),
            lighting.transparent_layout(),
            1,
            1,
            4,
        )
        .unwrap();
        let source = shared.fns.get(MaterialFnId::STANDARD).unwrap().wgsl.clone()
            + "\nfn probe_unused() -> f32 { return 1.0; }\n";
        let a = shared.register_user_fn("first", &source).unwrap();
        let b = shared.register_user_fn("second", &source).unwrap();
        assert_ne!(a, b, "registration state keeps both names");
        let shared = Rc::new(RefCell::new(shared));
        let live = LitHandle::new(Rc::clone(&shared));
        let spec = forward_spec();
        let variant = |material_fn| VariantKey {
            material_fn,
            ..key(PassKind::Forward, 4)
        };
        let first = live.pipeline_for(&gpu, variant(a), &spec).unwrap();
        let second = live.pipeline_for(&gpu, variant(b), &spec).unwrap();
        assert_eq!(first, second);
        assert_eq!(shared.borrow().pipelines.borrow().len(), 1, "one variant");
        assert_eq!(shared.borrow().composed.borrow().len(), 1);
        assert_eq!(shared.borrow().modules.borrow().len(), 1);
        assert_eq!(shared.borrow().content_pipelines.borrow().len(), 1);
        let again = live.pipeline_for(&gpu, variant(b), &spec).unwrap();
        assert_eq!(again, first);
        assert_eq!(
            shared.borrow().composed.borrow().len(),
            1,
            "a repeat composes nothing"
        );
        let other = live
            .pipeline_for(
                &gpu,
                variant(b),
                &PipelineSpec {
                    cull: None,
                    ..spec.clone()
                },
            )
            .unwrap();
        assert_ne!(first, other, "the cull state stays a distinct pipeline");
        assert_eq!(
            shared.borrow().composed.borrow().len(),
            1,
            "both specs share the source"
        );
        assert_eq!(shared.borrow().modules.borrow().len(), 1);
        assert_eq!(shared.borrow().content_pipelines.borrow().len(), 2);
        let spaced = live
            .pipeline_for(&gpu, key(PassKind::Forward, 1), &spec)
            .unwrap();
        assert_ne!(first, spaced, "another MSAA count stays distinct");
        assert_eq!(shared.borrow().composed.borrow().len(), 2);
        assert_eq!(shared.borrow().modules.borrow().len(), 2);
    }

    /// Expected stride, step mode and (location, offset) of one vertex buffer.
    type ExpectedBuffer = (u64, wgpu::VertexStepMode, &'static [(u32, u64)]);

    #[test]
    fn vertex_buffers_follow_s10() {
        assert_eq!((STREAM0_SLOT, INSTANCE_SLOT, STREAM1_SLOT), (0, 1, 2));
        let layouts = vertex_buffer_layouts();
        let expect: [ExpectedBuffer; 3] = [
            (24, wgpu::VertexStepMode::Vertex, &[(0, 0), (1, 12)]),
            (4, wgpu::VertexStepMode::Instance, &[(2, 0)]),
            (
                40,
                wgpu::VertexStepMode::Vertex,
                &[(10, 0), (11, 8), (12, 24)],
            ),
        ];
        for (layout, (stride, step, attrs)) in layouts.iter().zip(expect) {
            let layout = layout.as_ref().expect("every slot has a layout");
            assert_eq!((layout.array_stride, layout.step_mode), (stride, step));
            let got: Vec<(u32, u64)> = layout
                .attributes
                .iter()
                .map(|a| (a.shader_location, a.offset))
                .collect();
            assert_eq!(got, attrs);
        }
        assert_eq!(INSTANCE_ATTRIBUTES[0].format, wgpu::VertexFormat::Uint32);
    }

    #[test]
    fn frame_layout_follows_s10_group0() {
        let entries = frame_layout_entries();
        let (buffers, rest) = entries.split_at(3);
        let (textures, data) = rest.split_at(3);
        let sizes: Vec<(u32, bool, Option<u64>)> = buffers
            .iter()
            .map(|e| match e.ty {
                wgpu::BindingType::Buffer {
                    ty,
                    min_binding_size,
                    ..
                } => (
                    e.binding,
                    ty == wgpu::BufferBindingType::Uniform,
                    min_binding_size.map(NonZeroU64::get),
                ),
                _ => panic!("group 0 bindings 0..3 are buffers"),
            })
            .collect();
        assert_eq!(
            sizes,
            [
                (0, true, Some(FRAME_GPU_SIZE as u64)),
                (1, false, Some(256)),
                (2, false, Some(128))
            ]
        );
        for e in buffers.iter().skip(1) {
            assert!(matches!(
                e.ty,
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    ..
                }
            ));
        }
        // Material textures: atlas, filtering sampler, read-only rects of 16 B.
        assert_eq!(
            textures.iter().map(|e| e.binding).collect::<Vec<_>>(),
            [3, 4, 5]
        );
        assert!(matches!(
            textures[0].ty,
            wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            }
        ));
        assert!(matches!(
            textures[1].ty,
            wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)
        ));
        assert!(matches!(
            textures[2].ty,
            wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                min_binding_size: Some(n),
                ..
            } if n.get() == 16
        ));
        // Material data words (binding 6) and the instance records (binding 7): read-only
        // storage, both stages.
        assert_eq!(data.len(), 4);
        assert_eq!(data[3].binding, 9);
        assert!(matches!(
            data[3].ty,
            wgpu::BindingType::Texture {
                view_dimension: wgpu::TextureViewDimension::D2Array,
                ..
            }
        ));
        assert_eq!((data[0].binding, data[1].binding), (6, 7));
        for (entry, min) in data.iter().zip([4, 128]) {
            assert_eq!(entry.visibility, wgpu::ShaderStages::VERTEX_FRAGMENT);
            assert!(matches!(
                entry.ty,
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    min_binding_size: Some(n),
                    ..
                } if n.get() == min
            ));
        }
    }

    #[test]
    fn previous_storage_is_vertex_only_and_preserves_stage_budgets() {
        let entries = frame_layout_entries();
        let previous = entries[8];
        assert_eq!(
            (previous.binding, previous.visibility),
            (8, wgpu::ShaderStages::VERTEX)
        );
        assert!(matches!(previous.ty, wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            min_binding_size: Some(n), has_dynamic_offset: false,
        } if n.get() == 64));
        for posed in [false, true] {
            let palette = palette_layout_entries();
            let all = entries
                .iter()
                .chain(palette.iter().take(usize::from(posed)));
            let count = |stage| {
                all.clone()
                    .filter(|e| {
                        e.visibility.contains(stage)
                            && matches!(
                                e.ty,
                                wgpu::BindingType::Buffer {
                                    ty: wgpu::BufferBindingType::Storage { .. },
                                    ..
                                }
                            )
                    })
                    .count()
            };
            assert_eq!(count(wgpu::ShaderStages::VERTEX), 6 + usize::from(posed));
            assert_eq!(count(wgpu::ShaderStages::FRAGMENT), 5);
            // OIT adds three fragment storage buffers; posed palettes add none there.
            assert_eq!(count(wgpu::ShaderStages::FRAGMENT) + 3, 8);
        }
    }

    #[test]
    fn shader_refusals_keep_their_code() {
        let composer = Composer::new();
        let reg = MaterialFnRegistry::new();
        let missing = composer
            .compose(&reg, &key(PassKind::Forward, 4))
            .map_err(shader_error)
            .unwrap_err();
        assert_eq!(missing.code(), "shader.slot_missing");
        assert!(!missing.message().is_empty());
        let unknown = VariantKey {
            material_fn: MaterialFnId(99),
            ..key(PassKind::Forward, 4)
        };
        let err = composer.compose(&reg, &unknown).map_err(shader_error);
        assert_eq!(err.unwrap_err().code(), "shader.unknown_fn");
        let bad = Composer::validate("fn broken(").map_err(shader_error);
        assert_eq!(bad.unwrap_err().code(), "shader.parse");
    }

    #[test]
    fn msaa_must_be_1_or_4() {
        assert!(check_msaa(1).is_ok() && check_msaa(4).is_ok());
        for n in [0, 2, 8] {
            let err = check_msaa(n).unwrap_err();
            assert_eq!(err.code(), "render.invalid_msaa");
            assert!(err.message().contains(&n.to_string()));
        }
    }

    #[test]
    fn cascade_planes_keep_casters_between_the_sun_and_the_cascade_box() {
        use raa_math::{Aabb, Vec4};
        // Cascade box: x/y in [-1, 1], view depth 1..3 (the view looks down -Z).
        let view_proj = Mat4::from_cols(
            Vec4::new(1.0, 0.0, 0.0, 0.0),
            Vec4::new(0.0, 1.0, 0.0, 0.0),
            Vec4::new(0.0, 0.0, -0.5, 0.0),
            Vec4::new(0.0, 0.0, -0.5, 1.0),
        );
        let boxed = |min: [f32; 3], max: [f32; 3]| {
            Some(Aabb {
                min: Vec3::new(min[0], min[1], min[2]),
                max: Vec3::new(max[0], max[1], max[2]),
            })
        };
        let mut index = InstanceIndex::new();
        // Between the sun and the near plane (z -0.6..-0.4), inside x/y.
        index.insert(0, boxed([-0.1, -0.1, -0.6], [0.1, 0.1, -0.4]));
        // At the box depth but outside its x extent.
        index.insert(1, boxed([1.9, -0.1, -2.1], [2.1, 0.1, -1.9]));
        // Inside the cascade box.
        index.insert(2, boxed([-0.1, -0.1, -2.1], [0.1, 0.1, -1.9]));

        // The full frustum clips the caster in front of the box.
        let mut all = Vec::new();
        index.query_frustum(&frustum_planes(view_proj), &mut all);
        assert!(!all.contains(&0));
        assert!(all.contains(&2));

        // Cascades drop only the near plane.
        let mut casters = Vec::new();
        index.query_frustum(&cascade_planes(view_proj), &mut casters);
        assert!(casters.contains(&0), "casters between sun and box stay");
        assert!(casters.contains(&2));
        assert!(!casters.contains(&1), "outside the cascade x extent");
    }

    #[test]
    fn cascade_levels_follow_the_shadow_options_not_the_camera_ones() {
        use crate::lod::{LodLevel, camera_level};
        use raa_scene::RenderItem;

        let mut lods = LodRegistry::new();
        lods.set(
            MeshId(0),
            &[LodLevel {
                mesh: MeshId(1),
                error: 2.0,
            }],
        )
        .unwrap();
        let list = RenderList {
            items: vec![RenderItem {
                mesh: MeshId(0),
                material: MaterialId(0),
                world: Mat4::IDENTITY,
            }],
            batches: Vec::new(),
        };
        let tags = [7u32];
        let slots = [0u32];
        let bias = HashMap::new();
        let camera = LodParams {
            bias: 3.0,
            ..LodParams::default()
        };
        let shadow = LodParams::default();
        // One world unit per texel: the level's error (2 texels) is above the shadow
        // threshold (1 texel) but below the camera bias +3 threshold (8 texels).
        let mut shadow_levels = vec![NO_CAMERA_LEVEL; SHADOW_SECTIONS];
        cascade_levels(
            &list,
            &tags,
            &slots,
            0,
            &lods,
            &mut shadow_levels,
            &bias,
            &shadow,
            1.0,
            &|_| None,
        );
        assert_eq!(shadow_levels[0], 0, "shadow options keep level 0");
        let chain = lods.chain(MeshId(0)).unwrap();
        assert_eq!(
            shadow_level(chain, 1.0, 1.0, None, &shadow),
            0,
            "the cascade level follows the shadow options"
        );
        assert_eq!(
            camera_level(chain, 1.0, 1.0, 1.0, None, &camera),
            1,
            "the camera options would pick the coarser level"
        );
    }

    /// The S32 `vg.shade` group-2 layout, reproduced from
    /// crates/raa-lit/tests/virtual_set.rs: three FRAGMENT textures (the third a two-layer
    /// array) and the 16-byte dynamic uniform.
    #[cfg(not(target_arch = "wasm32"))]
    fn vg_shade_extra_layout(gpu: &GpuContext) -> wgpu::BindGroupLayout {
        let texture =
            |binding: u32,
             sample_type: wgpu::TextureSampleType,
             view_dimension: wgpu::TextureViewDimension| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type,
                    view_dimension,
                    multisampled: false,
                },
                count: None,
            };
        let unfilterable = wgpu::TextureSampleType::Float { filterable: false };
        gpu.device()
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("test.vg_shade.group2"),
                entries: &[
                    texture(
                        0,
                        wgpu::TextureSampleType::Uint,
                        wgpu::TextureViewDimension::D2,
                    ),
                    texture(1, unfilterable, wgpu::TextureViewDimension::D2),
                    texture(2, unfilterable, wgpu::TextureViewDimension::D2Array),
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: true,
                            min_binding_size: wgpu::BufferSize::new(16),
                        },
                        count: None,
                    },
                ],
            })
    }

    /// S44: the fullscreen `VgShade` pipeline is laid out with group 0 (the material atlas and
    /// texture pages), the opaque group-1 set (11 sampled textures, 2 samplers, 7 uniforms)
    /// and its three group-2 textures: 16 fragment sampled textures, so it builds with no
    /// validation error on a device with the WebGPU default limits.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn fullscreen_vg_shade_pipeline_uses_the_opaque_lighting_layout() {
        let test = "fullscreen_vg_shade_pipeline_uses_the_opaque_lighting_layout";
        let Some(gpu) = raa_core::testing::software_gpu() else {
            raa_core::testing::skip(test, "software_gpu returned None");
            return;
        };
        let lighting = raa_pipeline::LightingResources::new(&gpu);
        let shared = LitShared::new(
            &gpu,
            lighting.layout(),
            lighting.opaque_layout(),
            lighting.transparent_layout(),
            1,
            1,
            4,
        )
        .expect("LitShared");
        let spec = PipelineSpec {
            cull: None,
            extra_layout: Some(vg_shade_extra_layout(&gpu)),
            ..forward_spec()
        };
        let scope = gpu.device().push_error_scope(wgpu::ErrorFilter::Validation);
        let pipeline = shared.pipeline_for(&gpu, key(PassKind::VgShade, 4), &spec);
        let error = raa_core::testing::block_on(scope.pop());
        assert!(error.is_none(), "VG shade pipeline validation: {error:?}");
        pipeline.expect("VG shade pipeline");
    }

    // [vertex, fragment] x [sampled textures, samplers, storage buffers, storage textures,
    // uniform buffers] of the lit pipeline layouts (lit_layouts_fit_the_webgpu_default_limits).
    #[cfg(not(target_arch = "wasm32"))]
    const LIT_GROUP0_COUNTS: [[u32; 5]; 2] = [[2, 1, 6, 0, 1], [2, 1, 5, 0, 1]];
    #[cfg(not(target_arch = "wasm32"))]
    const LIT_FORWARD_COUNTS: [[u32; 5]; 2] = [[9, 3, 6, 0, 4], [15, 3, 6, 0, 8]];
    #[cfg(not(target_arch = "wasm32"))]
    const LIT_TRANSPARENT_COUNTS: [[u32; 5]; 2] = [[9, 3, 6, 0, 4], [15, 3, 5, 0, 8]];
    #[cfg(not(target_arch = "wasm32"))]
    const LIT_VG_SHADE_COUNTS: [[u32; 5]; 2] = [[7, 3, 6, 0, 4], [16, 3, 6, 0, 9]];
    #[cfg(not(target_arch = "wasm32"))]
    const LIT_IMPOSTOR_COUNTS: [[u32; 5]; 2] = [[7, 3, 7, 0, 4], [15, 4, 7, 0, 8]];
    #[cfg(not(target_arch = "wasm32"))]
    const LIT_FOLIAGE_COUNTS: [[u32; 5]; 2] = [[7, 3, 6, 0, 4], [16, 4, 6, 0, 10]];

    /// Every per-stage binding count of the real group layouts of the lit passes, measured by
    /// wgpu's own validation on a device with the WebGPU default limits
    /// (`raa_core::testing::stage_bindings_used`): sampled textures, samplers, storage buffers,
    /// storage textures and uniform buffers in the vertex and fragment stages, each pinned and
    /// within its default limit. Since 68acbe7d group 0 carries two fragment textures (the
    /// material atlas and the texture pages); the impostor atlas group carries two (albedo, and
    /// normal/surface/emissive as layers of one array).
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn lit_layouts_fit_the_webgpu_default_limits() {
        use raa_core::testing::{StageBinding, stage_bindings_used};
        let test = "lit_layouts_fit_the_webgpu_default_limits";
        let Some(gpu) = raa_core::testing::software_gpu() else {
            raa_core::testing::skip(test, "software_gpu returned None");
            return;
        };
        let defaults = wgpu::Limits::default();
        assert_eq!(gpu.limits(), defaults);
        let lighting = raa_pipeline::LightingResources::new(&gpu);
        let device = gpu.device();
        let frame = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("test.frame"),
            entries: &frame_layout_entries(),
        });
        let foliage = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("test.foliage"),
            entries: &crate::foliage_resources::foliage_layout_entries(),
        });
        let vg = vg_shade_extra_layout(&gpu);
        let impostor = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("test.impostor"),
            entries: &crate::impostor::system::atlas_layout_entries(),
        });
        // Per case: [vertex, fragment] counts of sampled textures, samplers, storage buffers,
        // storage textures (fragment only: write-only storage is refused in the vertex stage)
        // and uniform buffers, in StageBinding::ALL order.
        type Counts = [[u32; 5]; 2];
        let cases: [(&str, Vec<&wgpu::BindGroupLayout>, Counts); 6] = [
            ("group 0", vec![&frame], LIT_GROUP0_COUNTS),
            (
                "forward",
                vec![&frame, lighting.layout()],
                LIT_FORWARD_COUNTS,
            ),
            (
                "transparent",
                vec![&frame, lighting.transparent_layout()],
                LIT_TRANSPARENT_COUNTS,
            ),
            (
                "vg.shade",
                vec![&frame, lighting.opaque_layout(), &vg],
                LIT_VG_SHADE_COUNTS,
            ),
            (
                "impostor prepass/forward",
                vec![&frame, lighting.opaque_layout(), &impostor],
                LIT_IMPOSTOR_COUNTS,
            ),
            (
                "foliage",
                vec![&frame, lighting.opaque_layout(), &foliage],
                LIT_FOLIAGE_COUNTS,
            ),
        ];
        let stages = [wgpu::ShaderStages::VERTEX, wgpu::ShaderStages::FRAGMENT];
        let mut failures = Vec::new();
        for (label, groups, expected) in &cases {
            for (s, stage) in stages.iter().enumerate() {
                for (k, kind) in StageBinding::ALL.iter().enumerate() {
                    if *kind == StageBinding::StorageTexture && s == 0 {
                        continue;
                    }
                    let used = stage_bindings_used(&gpu, groups, *kind, *stage);
                    let limit = kind.limit(&defaults);
                    eprintln!("{label} {stage:?} {kind:?}: {used:?} of {limit}");
                    if used != Some(expected[s][k]) || expected[s][k] > limit {
                        failures.push(format!(
                            "{label} {stage:?} {kind:?}: {used:?}, pinned {} ({} {limit})",
                            expected[s][k],
                            kind.limit_name()
                        ));
                    }
                }
            }
        }
        assert!(
            crate::foliage_bindings::FoliageLayoutCounts::complete().textures
                == LIT_FOLIAGE_COUNTS[1][0]
        );
        assert!(failures.is_empty(), "{failures:#?}");
    }
}
