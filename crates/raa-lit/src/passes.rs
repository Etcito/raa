//! The two feature passes of the lit renderer (S12), registered by [`LitRenderer::new`]
//! through [`install_passes`]:
//!
//! - `prepass` (order 30, required): the Opaque and Fur draws, single sample, with the
//!   `Prepass` shader variants into the pipeline targets `depth` (Depth32Float, Less,
//!   cleared to 1.0), `normal`, `material` and `motion` (Rgba16Float, cleared to zero).
//! - `forward` (order 60, required): the Opaque and Fur draws with the `Forward` variants
//!   into an MSAA HDR_FORMAT colour target and an MSAA Depth32Float target (cleared to 1.0)
//!   of `LitOptions::msaa` samples, created on resize, then the enabled forward contributors
//!   by order; the colour is cleared to the background (as HDR) and resolved into
//!   `hdr.dst()`, then the chain swaps. With 1 sample the pass renders straight into
//!   `hdr.dst()` (no MSAA colour, no resolve) with a single-sample depth of its own.
//!   The camera recording shades each visible opaque sample once: it first draws the
//!   ordinary (non-foliage) draws depth-only with their `Prepass` variants
//!   (`VARIANT_FLAG_DEPTH_ONLY`: the fragment skips the material unless it can discard) at
//!   the pass's sample count (Less, written), then shades them with depth Equal and no depth
//!   write, so a hidden fragment never runs the lighting. Both variants mark the clip
//!   position `@invariant`, so their depths are bit-identical. Foliage draws (fragment depth
//!   from their own surface resolve) are drawn afterwards with Less, as before; the
//!   contributors see the same depth as before.
//!
//! Both passes bind group 0 (the renderer's frame bind group) and group 1 (the pipeline's
//! lighting resources) once, then draw each prepared draw with the variant of its material
//! function, culling back faces unless the material is DOUBLE_SIDED. The pipelines come from
//! the [`LitHandle`] cache and the two [`PipelineSpec`]s of a pass are built once, so a warm
//! frame allocates nothing.
//!
//! M7 foliage is additive: a draw whose material has an associated foliage generation draws
//! through the foliage pipeline of [`LitHandle::pipeline_for_foliage`] and binds that
//! generation's group 2 with [`LitHandle::bind_foliage`], in both the prepass and the forward
//! pass. Ordinary draws keep the unchanged pipeline and lighting path.
//!
//! [`LitRenderer::new`]: crate::LitRenderer::new

use std::cell::RefCell;
use std::rc::Rc;

use raa_core::{GpuContext, RaaError};
use raa_pipeline::{
    FeaturePass, HDR_FORMAT, ImageDesc, ImageDim, LightingResources, Pipeline, PrepareCtx,
    RecordCtx, Targets,
};
use raa_shader::{
    ImpostorStage, LIGHT_GPU_SIZE, MAX_LOCAL_LIGHTS, PassKind, VARIANT_FLAG_DEPTH_ONLY,
    VARIANT_FLAG_FORWARD_LAYER_INTERLACED, VARIANT_FLAG_FORWARD_LAYER_SIGNALS,
    VARIANT_FLAG_FORWARD_LAYERS, VARIANT_FLAG_NO_AREA_LIGHTS, VariantKey,
};

use crate::handle::{DrawMemo, LitHandle, PipelineSpec};
use crate::material::{DrawClass, FLAG_DIFFUSE_TRANSMISSION, FLAG_DOUBLE_SIDED};
use crate::planar_reflection::{PlanarTargets, PlanarView};
use crate::renderer::{Contributors, pipeline_busy};

/// Name of the prepass in the pipeline (S12).
pub(crate) const PREPASS_NAME: &str = "prepass";
/// Default order of the prepass (S12).
pub(crate) const PREPASS_ORDER: u32 = 30;
/// Name of the forward pass in the pipeline (S12).
pub(crate) const FORWARD_NAME: &str = "forward";
/// Default order of the forward pass (S12).
pub(crate) const FORWARD_ORDER: u32 = 60;

const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// S12 `normal` target: view-space normal xyz, roughness.
const NORMAL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// S12 `material` target: F0 rgb sRGB-encoded, metallic.
const MATERIAL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
/// S12 `motion` target: signed UV displacement xy, history reject z, Rgba16Float.
const MOTION_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// The classes both passes draw, in order: opaque, then fur (drawn as opaque base).
const DRAWN_CLASSES: [DrawClass; 2] = [DrawClass::Opaque, DrawClass::Fur];

/// Material flags that select a pipeline (cull mode), kept in the variant key.
const VARIANT_FLAGS: u32 = FLAG_DOUBLE_SIDED;

/// Material flags that select a forward-only shader variant: diffuse transmission compiles the
/// back-lighting term of `opaque_lighting.wgsl` (tested there as `RAA_VARIANT_FLAGS`), so every
/// other draw keeps the uber-shader without it. The prepass never carries them.
const FORWARD_VARIANT_FLAGS: u32 = FLAG_DIFFUSE_TRANSMISSION;

/// Forward lightingOutput "layers" / "layers-signals" / "layers-interlaced" (camera forward
/// only; see raa-shader `opaque_layers.wgsl` for the per-pixel identity). The opaque draws write the HDR chain
/// (`color` = d0, alpha s in Signals) and the extra Rgba16Float targets of
/// [`ForwardLayers::PORTS`] in one pass; the forward contributors (sky background, opaque
/// particles, fur shells, VG shade, planar reflection composite) then draw into `layerEm` only.
/// MSAA forward passes refuse the three modes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ForwardLayers {
    /// The ordinary forward pass (one colour target).
    #[default]
    Off,
    /// `color` (d0), `layerKd`, `layerS0`, `layerEm`: no sun shadow, screen AO or probe GI read.
    Layers,
    /// Layers plus the signals: `color.a` = s, `layerKd.a` = a, `layerE` = (e, w) and the
    /// recomposition residual `layerR`.
    Signals,
    /// "layers-interlaced": the layers every frame (`layerKd`, `layerS0`, `layerEm`,
    /// `layerE`) and the signals of Signals only at the phase pixel of each 2x2 block on an R
    /// frame (raa-pipeline `LightingInterlace`); every other pixel, every G frame pixel and the
    /// cleared (sky / contributor-only) pixels hold -1 in `color.a`, `layerKd.a` and
    /// `layerE.a` (`layerE.rgb` = 0). No residual.
    Interlaced,
}

impl ForwardLayers {
    /// The ports published after `color`, at colour locations 1.. (Layers: the first three).
    pub const PORTS: [&'static str; 5] = ["layerKd", "layerS0", "layerEm", "layerE", "layerR"];
    /// Index of `layerEm` in [`ForwardLayers::PORTS`]: the contributors' target.
    const EM: usize = 2;

    /// The number of colour targets after location 0.
    pub fn extra_targets(self) -> usize {
        match self {
            ForwardLayers::Off => 0,
            ForwardLayers::Layers => 3,
            ForwardLayers::Interlaced => 4,
            ForwardLayers::Signals => 5,
        }
    }

    /// The lightingOutput value of the mode, as the graph Settings name it.
    pub fn output_name(self) -> &'static str {
        match self {
            ForwardLayers::Off => "combined",
            ForwardLayers::Layers => "layers",
            ForwardLayers::Signals => "layers-signals",
            ForwardLayers::Interlaced => "layers-interlaced",
        }
    }

    /// The device limits the mode needs (`1 + extra_targets` Rgba16Float colour targets of 8
    /// bytes per sample): a `core.limit` refusal naming the first one `limits` lacks. "layers"
    /// fits the WebGPU defaults (32 bytes); "layers-interlaced" needs 40 and "layers-signals"
    /// 48, so on a default-limits device they are refused here (when the Setting is applied)
    /// instead of failing every forward recording.
    pub fn check_limits(self, limits: &wgpu::Limits) -> Result<(), RaaError> {
        if self == ForwardLayers::Off {
            return Ok(());
        }
        let targets = 1 + self.extra_targets() as u64;
        raa_core::require_limits(
            &format!("the \"{}\" forward output", self.output_name()),
            &[
                (
                    "maxColorAttachments",
                    targets,
                    u64::from(limits.max_color_attachments),
                ),
                (
                    "maxColorAttachmentBytesPerSample",
                    8 * targets,
                    u64::from(limits.max_color_attachment_bytes_per_sample),
                ),
            ],
        )
    }

    /// The raa-shader variant bits of the mode.
    pub fn variant_flags(self) -> u32 {
        match self {
            ForwardLayers::Off => 0,
            ForwardLayers::Layers => VARIANT_FLAG_FORWARD_LAYERS,
            ForwardLayers::Signals => {
                VARIANT_FLAG_FORWARD_LAYERS | VARIANT_FLAG_FORWARD_LAYER_SIGNALS
            }
            ForwardLayers::Interlaced => {
                VARIANT_FLAG_FORWARD_LAYERS | VARIANT_FLAG_FORWARD_LAYER_INTERLACED
            }
        }
    }
}

/// Registers the `prepass` and `forward` feature passes of `lit` in `pipeline`; `forward`
/// records the enabled `contributors`. Refusals (nothing added): `pipeline.duplicate_pass`
/// when either name is taken, `pipeline.busy`.
pub(crate) fn install_passes(
    pipeline: &Rc<RefCell<Pipeline>>,
    lit: LitHandle,
    contributors: Contributors,
) -> Result<(), RaaError> {
    let mut p = pipeline.try_borrow_mut().map_err(|_| pipeline_busy())?;
    if let Some(taken) = p.passes().into_iter().find(|info| {
        info.name == PREPASS_NAME || info.name == FORWARD_NAME || info.name == "editor"
    }) {
        return Err(RaaError::FrameGraph {
            code: "pipeline.duplicate_pass",
            message: format!(
                "the pipeline already has an entry `{}`: one lit renderer per pipeline",
                taken.name
            ),
        });
    }
    let msaa = lit.msaa();
    p.add(Box::new(Prepass::new(lit.clone())))?;
    p.add(Box::new(ForwardPass::new(lit.clone(), contributors, msaa)))?;
    p.add(Box::new(crate::editor::EditorPass::new(lit)))?;
    Ok(())
}

/// Depth32Float, written, compare Less (S12).
fn depth_state() -> wgpu::DepthStencilState {
    wgpu::DepthStencilState {
        format: DEPTH_FORMAT,
        depth_write_enabled: Some(true),
        depth_compare: Some(wgpu::CompareFunction::Less),
        stencil: wgpu::StencilState::default(),
        bias: wgpu::DepthBiasState::default(),
    }
}

/// Depth32Float, read only, compare Equal: the forward shading over its depth pre-draw.
fn depth_equal_state() -> wgpu::DepthStencilState {
    wgpu::DepthStencilState {
        depth_write_enabled: Some(false),
        depth_compare: Some(wgpu::CompareFunction::Equal),
        ..depth_state()
    }
}

/// An opaque colour target of `format` (no blending).
fn color_target(format: wgpu::TextureFormat) -> Option<wgpu::ColorTargetState> {
    Some(wgpu::ColorTargetState {
        format,
        blend: None,
        write_mask: wgpu::ColorWrites::ALL,
    })
}

/// The two pipeline specs of a pass: back faces culled, and DOUBLE_SIDED (no culling).
struct Specs {
    culled: PipelineSpec,
    double_sided: PipelineSpec,
}

impl Specs {
    fn new(color_targets: Vec<Option<wgpu::ColorTargetState>>) -> Specs {
        Specs::with_depth(color_targets, depth_state())
    }

    fn with_depth(
        color_targets: Vec<Option<wgpu::ColorTargetState>>,
        depth: wgpu::DepthStencilState,
    ) -> Specs {
        let culled = PipelineSpec {
            color_targets,
            depth: Some(depth),
            cull: Some(wgpu::Face::Back),
            alpha_to_coverage: false,
            extra_layout: None,
        };
        let double_sided = PipelineSpec {
            cull: None,
            ..culled.clone()
        };
        Specs {
            culled,
            double_sided,
        }
    }

    /// The spec for a draw whose material has `flags`.
    fn get(&self, flags: u32) -> &PipelineSpec {
        if flags & FLAG_DOUBLE_SIDED != 0 {
            &self.double_sided
        } else {
            &self.culled
        }
    }
}

#[derive(Clone, Copy)]
enum DrawSource<'a> {
    Camera(u32),
    Reflection(&'a PlanarView),
}

/// The pipeline a prepared draw records with: the unchanged ordinary material variant, or
/// the additive foliage pipeline of the material's associated generation.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum DrawPipeline {
    Ordinary,
    Foliage,
}

/// Which draws of the drawn classes one [`draw_lit`] call records.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Draws {
    /// Every draw.
    All,
    /// The ordinary draws only (forward depth pre-draw and depth-equal shading).
    Ordinary,
    /// The foliage draws only (forward, after the depth-equal shading).
    Foliage,
}

/// Selects the pipeline of one draw from its material's foliage mode: a material with an
/// associated generation draws through the additive foliage pipeline (and binds its group
/// 2), an ordinary material keeps the unchanged S10 path.
fn select_pipeline(foliage_mode: Option<u32>) -> DrawPipeline {
    if foliage_mode.is_some() {
        DrawPipeline::Foliage
    } else {
        DrawPipeline::Ordinary
    }
}

/// Draws every Opaque and Fur draw of `lit` into `pass` (groups 0 and 1 bound by the caller): per
/// draw the `kind` variant of its material function at `msaa` samples, its sub-mesh
/// ([`LitHandle::bind_mesh`]) and its instances
/// `first_instance..first_instance + instance_count`. A draw whose material has an
/// associated foliage generation takes the additive foliage pipeline, binds the S44 opaque
/// group 1 and that generation's group 2 ([`LitHandle::bind_foliage`]); every other draw
/// keeps the ordinary pipeline and the caller's group 1. The caller's full group 1 is
/// restored after a foliage draw (only then), so a scene without foliage binds exactly as before.
/// `draws` filters ordinary/foliage draws; `surface` (camera forward and its depth pre-draw)
/// skips the surfaces of wireframe-only instances in editor surface-edges mode.
#[allow(clippy::too_many_arguments)]
fn draw_lit<'a>(
    gpu: &GpuContext,
    pass: &mut wgpu::RenderPass<'a>,
    lit: &'a LitHandle,
    lighting: &LightingResources,
    kind: PassKind,
    msaa: u32,
    specs: &Specs,
    source: DrawSource<'_>,
    draws: Draws,
    surface: bool,
) -> Result<(), RaaError> {
    let (capture, extra_flags) = match source {
        DrawSource::Camera(flags) => (None, flags),
        DrawSource::Reflection(view) => (Some(view), 0),
    };
    // One memo per pass recording: repeated sub-meshes of a lit mesh, pipelines and the id
    // stream are bound once, and the hashed pipeline cache is consulted once per variant.
    let mut memo = DrawMemo::new();
    let surface = surface && capture.is_none();
    let edges_only = surface && lit.surface_edges_only();
    // Set by a foliage draw (opaque group 1 + group 2 bound, pipeline outside the memo).
    let mut foliage_bound = false;
    for class in DRAWN_CLASSES {
        let camera_draws;
        let list = if let Some(view) = capture {
            view.select.draws(class)
        } else {
            camera_draws = lit.camera_draws(class);
            &camera_draws
        };
        for d in list {
            if d.instance_count == 0 {
                continue;
            }
            let foliage = select_pipeline(lit.foliage_mode(d.material)) == DrawPipeline::Foliage;
            if (draws == Draws::Ordinary && foliage) || (draws == Draws::Foliage && !foliage) {
                continue;
            }
            let indices = lit.bind_selected_mesh_memo(pass, d.mesh, capture, &mut memo)?;
            if indices.is_empty() {
                continue;
            }
            let gpu_flags = lit.material_record(d.material).map_or(0, |m| m.gpu_flags());
            let flags = gpu_flags & VARIANT_FLAGS;
            let forward_flags = if kind == PassKind::Forward {
                gpu_flags & FORWARD_VARIANT_FLAGS
            } else {
                0
            };
            let key = VariantKey {
                material_fn: d.material_fn,
                pass: kind,
                msaa,
                flags: flags | forward_flags | lit.material_variant_flags(d.material) | extra_flags,
            };
            if foliage {
                let pipeline =
                    lit.pipeline_for_foliage(gpu, d.mesh, key, specs.get(flags), d.material)?;
                pass.set_pipeline(&pipeline);
                memo.forget_pipeline();
                pass.set_bind_group(1, lighting.opaque_bind_group(), &[]);
                lit.bind_foliage(pass, d.material)?;
                foliage_bound = true;
            } else {
                if foliage_bound {
                    pass.set_bind_group(1, lighting.bind_group(), &[]);
                    foliage_bound = false;
                }
                let Some(pipeline) =
                    lit.pipeline_memo_deferred(gpu, key, specs.get(flags), &mut memo)?
                else {
                    raa_core::note_deferred_draw();
                    continue;
                };
                memo.set_pipeline(pass, &pipeline);
            }
            let instances = d.first_instance..d.first_instance.saturating_add(d.instance_count);
            if surface {
                lit.draw_surface_instances_with(pass, indices, instances, edges_only);
            } else {
                pass.draw_indexed(indices, 0, instances);
            }
        }
    }
    if foliage_bound {
        pass.set_bind_group(1, lighting.bind_group(), &[]);
    }
    Ok(())
}

/// The one instanced draw of all impostor placements. Their atlas takes group 2 and the
/// pipeline the opaque lighting layout; the caller's lighting group 1 is restored.
#[allow(clippy::too_many_arguments)]
fn draw_impostors(
    gpu: &GpuContext,
    pass: &mut wgpu::RenderPass<'_>,
    lit: &LitHandle,
    lighting: &LightingResources,
    stage: ImpostorStage,
    msaa: u32,
    flags: u32,
    spec: &PipelineSpec,
) -> Result<(), RaaError> {
    if lit.impostor_instances(stage) == 0 {
        return Ok(());
    }
    pass.set_bind_group(1, lighting.opaque_bind_group(), &[]);
    lit.record_impostors(gpu, pass, stage, msaa, flags, spec)?;
    pass.set_bind_group(1, lighting.bind_group(), &[]);
    Ok(())
}

/// [`VARIANT_FLAG_NO_AREA_LIGHTS`] when no light record of this frame is an area light (kind 3
/// at byte 52 of `LightGpu`), else 0. Records past the active count are also scanned, so a
/// stale area record only keeps the full variant. Switching between the two variants compiles
/// the other pipeline once per material function; it is cached afterwards.
fn area_free_flag(lighting: &raa_pipeline::LightingResources) -> u32 {
    let has_area = (0..MAX_LOCAL_LIGHTS as u32).any(|i| {
        lighting
            .local_light_record(i)
            .is_some_and(|record: &[u8; LIGHT_GPU_SIZE]| {
                u32::from_le_bytes([record[52], record[53], record[54], record[55]]) == 3
            })
    });
    if has_area {
        0
    } else {
        VARIANT_FLAG_NO_AREA_LIGHTS
    }
}

/// The `prepass` feature pass; see the module docs.
struct Prepass {
    lit: LitHandle,
    specs: Specs,
}

impl Prepass {
    fn new(lit: LitHandle) -> Prepass {
        Prepass {
            lit,
            specs: Specs::new(vec![
                color_target(NORMAL_FORMAT),
                color_target(MATERIAL_FORMAT),
                color_target(MOTION_FORMAT),
            ]),
        }
    }
}

/// A cleared, stored colour attachment of `view`.
fn cleared(
    view: &wgpu::TextureView,
    color: wgpu::Color,
) -> Option<wgpu::RenderPassColorAttachment<'_>> {
    Some(wgpu::RenderPassColorAttachment {
        view,
        depth_slice: None,
        resolve_target: None,
        ops: wgpu::Operations {
            load: wgpu::LoadOp::Clear(color),
            store: wgpu::StoreOp::Store,
        },
    })
}

/// A depth attachment of `view` cleared to 1.0.
fn cleared_depth(
    view: &wgpu::TextureView,
    store: wgpu::StoreOp,
) -> wgpu::RenderPassDepthStencilAttachment<'_> {
    wgpu::RenderPassDepthStencilAttachment {
        view,
        depth_ops: Some(wgpu::Operations {
            load: wgpu::LoadOp::Clear(1.0),
            store,
        }),
        stencil_ops: None,
    }
}

impl FeaturePass for Prepass {
    fn name(&self) -> &str {
        PREPASS_NAME
    }

    fn order(&self) -> u32 {
        PREPASS_ORDER
    }

    fn required(&self) -> bool {
        true
    }

    /// Publishes the four G-buffer targets under their S55 ports (`depth`, `normal`,
    /// `material`, `motion`) at the frame's size; the prepass writes them in `record`.
    fn prepare(&mut self, ctx: &mut PrepareCtx<'_>) -> Result<(), RaaError> {
        let targets = ctx.targets;
        let (width, height) = targets.size();
        let rows = [
            ("depth", targets.depth(), DEPTH_FORMAT),
            ("normal", targets.normal(), NORMAL_FORMAT),
            ("material", targets.material(), MATERIAL_FORMAT),
            ("motion", targets.motion(), MOTION_FORMAT),
        ];
        for (port, view, format) in rows {
            let desc = ImageDesc::new(ImageDim::D2, format, width, height, 1, 1);
            ctx.resources.publish(PREPASS_NAME, port, view, desc);
        }
        Ok(())
    }

    fn record(&mut self, ctx: &mut RecordCtx<'_>) -> Result<(), RaaError> {
        let targets = ctx.targets;
        let frame = self.lit.frame_bind_group();
        let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("raa.lit.prepass"),
            color_attachments: &[
                cleared(targets.normal(), wgpu::Color::TRANSPARENT),
                cleared(targets.material(), wgpu::Color::TRANSPARENT),
                cleared(targets.motion(), wgpu::Color::TRANSPARENT),
            ],
            depth_stencil_attachment: Some(cleared_depth(targets.depth(), wgpu::StoreOp::Store)),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_bind_group(0, &frame, &[]);
        pass.set_bind_group(1, ctx.lighting.bind_group(), &[]);
        // No enabled entry reads normal, material or motion: the depth-only variants (zeros
        // written, the cleared value), so the materials' full evaluation never compiles here.
        let extra_flags = if !self.lit.gbuffer_consumer() {
            VARIANT_FLAG_DEPTH_ONLY
        } else if self.lit.temporal_consumer() {
            raa_shader::VARIANT_FLAG_MOTION_DEFORM
        } else {
            0
        };
        draw_lit(
            ctx.gpu,
            &mut pass,
            &self.lit,
            ctx.lighting,
            PassKind::Prepass,
            1,
            &self.specs,
            DrawSource::Camera(extra_flags),
            Draws::All,
            false,
        )?;
        draw_impostors(
            ctx.gpu,
            &mut pass,
            &self.lit,
            ctx.lighting,
            ImpostorStage::Prepass,
            1,
            0,
            &self.specs.culled,
        )
    }
}

/// The forward pass's own surface-sized attachments.
struct ForwardTargets {
    /// MSAA HDR_FORMAT colour, resolved into `hdr.dst()`; `None` with 1 sample.
    color: Option<wgpu::TextureView>,
    /// Depth32Float with the pass's sample count.
    depth: wgpu::TextureView,
}

/// The targets are destroyed explicitly when replaced (resize) or dropped: wgpu's WebGPU
/// backend does not destroy a dropped texture, so without this every resize kept the
/// previous MSAA colour and depth (about 240 MB at 3440 x 1440) until a JS garbage
/// collection. Work already submitted still completes (GPUTexture.destroy semantics).
impl Drop for ForwardTargets {
    fn drop(&mut self) {
        if let Some(color) = &self.color {
            color.texture().destroy();
        }
        self.depth.texture().destroy();
    }
}

/// A render attachment texture of `size` and `samples`, returned as its default view.
fn attachment(
    gpu: &GpuContext,
    label: &str,
    size: (u32, u32),
    format: wgpu::TextureFormat,
    samples: u32,
) -> wgpu::TextureView {
    gpu.device()
        .create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: size.0.max(1),
                height: size.1.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: samples,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        })
        .create_view(&wgpu::TextureViewDescriptor::default())
}

/// Packs opaque depth without using another per-stage sampled texture slot.
struct ScreenShadowDepth {
    pipeline: wgpu::ComputePipeline,
    output: Option<wgpu::TextureView>,
    inputs: Option<(wgpu::TextureView, wgpu::TextureView, wgpu::BindGroup)>,
}

impl ScreenShadowDepth {
    fn new(gpu: &GpuContext) -> Self {
        let module = gpu
            .device()
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("raa.lit.screen_shadow_depth"),
                source: wgpu::ShaderSource::Wgsl(
                    include_str!("wgsl/screen_shadow_depth.wgsl").into(),
                ),
            });
        let pipeline = gpu
            .device()
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("raa.lit.screen_shadow_depth"),
                layout: None,
                module: &module,
                entry_point: Some("pack_depth"),
                compilation_options: Default::default(),
                cache: None,
            });
        Self {
            pipeline,
            output: None,
            inputs: None,
        }
    }

    fn prepare(&mut self, gpu: &GpuContext, depth: &wgpu::TextureView, contact: wgpu::TextureView) {
        if self
            .inputs
            .as_ref()
            .is_some_and(|(d, c, _)| d == depth && c == &contact)
        {
            return;
        }
        let size = depth.texture().size();
        if self
            .output
            .as_ref()
            .is_none_or(|view| view.texture().size() != size)
        {
            self.output = Some(
                gpu.device()
                    .create_texture(&wgpu::TextureDescriptor {
                        label: Some("raa.lit.screen_shadow_depth"),
                        size,
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: wgpu::TextureFormat::Rgba16Float,
                        usage: wgpu::TextureUsages::STORAGE_BINDING
                            | wgpu::TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                    })
                    .create_view(&wgpu::TextureViewDescriptor::default()),
            );
        }
        let view = self.output.as_ref().expect("screen shadow output");
        let entries = [depth, &contact, view].map(wgpu::BindingResource::TextureView);
        let entries: Vec<_> = entries
            .into_iter()
            .enumerate()
            .map(|(binding, resource)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource,
            })
            .collect();
        let group = gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("raa.lit.screen_shadow_depth"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        self.inputs = Some((depth.clone(), contact, group));
    }

    fn record(&self, encoder: &mut wgpu::CommandEncoder, size: (u32, u32)) {
        let (_, _, group) = self.inputs.as_ref().expect("screen shadow input bindings");
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("raa.lit.screen_shadow_depth"),
            ..Default::default()
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, group, &[]);
        pass.dispatch_workgroups(size.0.div_ceil(8), size.1.div_ceil(8), 1);
    }
}

/// The `forward` feature pass; see the module docs.
struct ForwardPass {
    lit: LitHandle,
    contributors: Contributors,
    msaa: u32,
    specs: Specs,
    /// Camera depth pre-draw (colour write mask empty, Less, written) and depth-equal shading.
    depth_specs: Specs,
    equal_specs: Specs,
    /// Created by `resize` (before the first prepare and on every size change).
    targets: Option<ForwardTargets>,
    reflection: Option<PlanarTargets>,
    combined_lighting: Option<wgpu::TextureView>,
    screen_shadow: Option<ScreenShadowDepth>,
    /// The specs of ForwardLayers::Layers (4 targets), ::Signals (6) and ::Interlaced (5).
    layer_specs: Specs,
    signal_specs: Specs,
    interlaced_specs: Specs,
    /// The ForwardLayers::PORTS targets (single sample, HDR_FORMAT) of the current mode and size.
    layers: Vec<wgpu::TextureView>,
}

impl ForwardPass {
    fn new(lit: LitHandle, contributors: Contributors, msaa: u32) -> ForwardPass {
        ForwardPass {
            lit,
            contributors,
            msaa,
            specs: Specs::new(vec![color_target(HDR_FORMAT)]),
            // Same attachment state as the pass (WebGPU), nothing written: the Prepass
            // fragment's location 0 (normal, f32) is a valid output for the HDR target.
            depth_specs: Specs::new(vec![Some(wgpu::ColorTargetState {
                format: HDR_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::empty(),
            })]),
            equal_specs: Specs::with_depth(vec![color_target(HDR_FORMAT)], depth_equal_state()),
            targets: None,
            reflection: None,
            combined_lighting: None,
            screen_shadow: None,
            layer_specs: Specs::new(vec![color_target(HDR_FORMAT); 4]),
            signal_specs: Specs::new(vec![color_target(HDR_FORMAT); 6]),
            interlaced_specs: Specs::new(vec![color_target(HDR_FORMAT); 5]),
            layers: Vec::new(),
        }
    }

    fn drop_layers(&mut self) {
        for view in self.layers.drain(..) {
            view.texture().destroy();
        }
    }

    /// Creates the layer targets of `mode` at `size` unless they exist.
    fn ensure_layers(&mut self, gpu: &GpuContext, mode: ForwardLayers, size: (u32, u32)) {
        let n = mode.extra_targets();
        if self.layers.len() == n
            && self.layers.first().is_none_or(|v| {
                let t = v.texture();
                (t.width(), t.height()) == (size.0.max(1), size.1.max(1))
            })
        {
            return;
        }
        self.drop_layers();
        for port in &ForwardLayers::PORTS[..n] {
            let texture = gpu.device().create_texture(&wgpu::TextureDescriptor {
                label: Some(&format!("raa.lit.forward.{port}")),
                size: wgpu::Extent3d {
                    width: size.0.max(1),
                    height: size.1.max(1),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HDR_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            self.layers.push(texture.create_view(&Default::default()));
        }
    }

    /// The layers recording: the opaque draws of the `mode` variants into `destination` (d0)
    /// and the layer targets, depth stored; then the reflection composite and the enabled
    /// contributors into `layerEm` over that depth.
    fn record_layers(
        &self,
        ctx: &mut RecordCtx<'_>,
        own: &ForwardTargets,
        destination: &wgpu::TextureView,
        frame: &wgpu::BindGroup,
        reflection: Option<&PlanarView>,
        mode: ForwardLayers,
    ) -> Result<(), RaaError> {
        let opaque_black = wgpu::Color {
            r: 0.0,
            g: 0.0,
            b: 0.0,
            a: 1.0,
        };
        // Interlaced: the signal alphas of a pixel no opaque draw covers say "no sample".
        let no_sample = wgpu::Color {
            r: 0.0,
            g: 0.0,
            b: 0.0,
            a: -1.0,
        };
        let interlaced = mode == ForwardLayers::Interlaced;
        let background = background_clear(ctx.lighting.env().background);
        let n = mode.extra_targets();
        let mut attachments: [Option<wgpu::RenderPassColorAttachment<'_>>; 6] = Default::default();
        attachments[0] = cleared(
            destination,
            if interlaced { no_sample } else { opaque_black },
        );
        for (i, view) in self.layers[..n].iter().enumerate() {
            let clear = match ForwardLayers::PORTS[i] {
                "layerEm" => background,
                "layerE" if interlaced => no_sample,
                "layerE" => wgpu::Color::TRANSPARENT,
                "layerKd" if interlaced => no_sample,
                _ => opaque_black,
            };
            attachments[i + 1] = cleared(view, clear);
        }
        let specs = match mode {
            ForwardLayers::Signals => &self.signal_specs,
            ForwardLayers::Interlaced => &self.interlaced_specs,
            _ => &self.layer_specs,
        };
        {
            let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("raa.lit.forward.layers"),
                color_attachments: &attachments[..=n],
                depth_stencil_attachment: Some(cleared_depth(&own.depth, wgpu::StoreOp::Store)),
                ..Default::default()
            });
            pass.set_bind_group(0, frame, &[]);
            pass.set_bind_group(1, ctx.lighting.bind_group(), &[]);
            draw_lit(
                ctx.gpu,
                &mut pass,
                &self.lit,
                ctx.lighting,
                PassKind::Forward,
                self.msaa,
                specs,
                DrawSource::Camera(area_free_flag(ctx.lighting) | mode.variant_flags()),
                Draws::All,
                true,
            )?;
            draw_impostors(
                ctx.gpu,
                &mut pass,
                &self.lit,
                ctx.lighting,
                ImpostorStage::Forward,
                self.msaa,
                area_free_flag(ctx.lighting) | mode.variant_flags(),
                &specs.culled,
            )?;
        }
        let em = &self.layers[ForwardLayers::EM];
        let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("raa.lit.forward.layers.contributors"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: em,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &own.depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        pass.set_bind_group(0, frame, &[]);
        pass.set_bind_group(1, ctx.lighting.bind_group(), &[]);
        if let (Some(view), Some(targets)) = (reflection, self.reflection.as_ref()) {
            targets.composite(ctx.gpu, &mut pass, &self.lit, view);
            pass.set_bind_group(0, frame, &[]);
            pass.set_bind_group(1, ctx.lighting.bind_group(), &[]);
        }
        let slots = self
            .contributors
            .try_borrow()
            .map_err(|_| pipeline_busy())?;
        for slot in slots.iter().filter(|s| s.enabled.get()) {
            slot.contributor.record(&mut pass, &self.lit)?;
            pass.set_bind_group(1, ctx.lighting.bind_group(), &[]);
        }
        Ok(())
    }

    fn prepare_screen_shadow_depth(&mut self, ctx: &mut PrepareCtx<'_>) {
        let active = ctx
            .lighting
            .local_lights_bytes()
            .chunks_exact(raa_shader::LIGHT_GPU_SIZE)
            .any(|record| record[60..64] == raa_shader::SCREEN_SPACE_SHADOW_TAG.to_le_bytes());
        let sources = active
            .then(|| {
                Some((
                    ctx.resources.get(PREPASS_NAME, "depth")?,
                    ctx.lighting.slot_view(8)?,
                ))
            })
            .flatten();
        let Some((depth, contact)) = sources else {
            if ctx.lighting.has_contact_with_screen_depth() {
                ctx.lighting.set_contact_with_screen_depth(None);
                ctx.lighting.upload(ctx.gpu);
            }
            return;
        };
        let shadow = self
            .screen_shadow
            .get_or_insert_with(|| ScreenShadowDepth::new(ctx.gpu));
        shadow.prepare(ctx.gpu, &depth.view, contact);
        ctx.lighting
            .set_contact_with_screen_depth(shadow.output.clone());
        // Forward contributors such as VG cache the current lighting group during prepare.
        ctx.lighting.upload(ctx.gpu);
    }

    fn record_reflection(
        &mut self,
        ctx: &mut RecordCtx<'_>,
        view: &PlanarView,
    ) -> Result<(), RaaError> {
        if self
            .reflection
            .as_ref()
            .is_none_or(|targets| targets.size != ctx.size)
        {
            self.reflection = Some(PlanarTargets::new(ctx.gpu, ctx.size, self.msaa));
        }
        let targets = self.reflection.as_ref().expect("reflection targets");
        let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("raa.lit.planar.capture"),
            color_attachments: &[cleared(&targets.color, wgpu::Color::TRANSPARENT)],
            depth_stencil_attachment: Some(cleared_depth(&targets.depth, wgpu::StoreOp::Discard)),
            ..Default::default()
        });
        pass.set_bind_group(0, view.frame_group(), &[]);
        pass.set_bind_group(1, ctx.lighting.bind_group(), &[]);
        draw_lit(
            ctx.gpu,
            &mut pass,
            &self.lit,
            ctx.lighting,
            PassKind::Forward,
            1,
            &self.specs,
            DrawSource::Reflection(view),
            Draws::All,
            false,
        )?;
        draw_impostors(
            ctx.gpu,
            &mut pass,
            &self.lit,
            ctx.lighting,
            ImpostorStage::Forward,
            1,
            0,
            &self.specs.culled,
        )
    }

    fn record_camera(
        &self,
        ctx: &mut RecordCtx<'_>,
        own: &ForwardTargets,
        destination: &wgpu::TextureView,
        frame: &wgpu::BindGroup,
        reflection: Option<&PlanarView>,
    ) -> Result<(), RaaError> {
        let clear = wgpu::LoadOp::Clear(background_clear(ctx.lighting.env().background));
        let color = match &own.color {
            Some(samples) => wgpu::RenderPassColorAttachment {
                view: samples,
                depth_slice: None,
                resolve_target: Some(destination),
                ops: wgpu::Operations {
                    load: clear,
                    store: wgpu::StoreOp::Discard,
                },
            },
            None => wgpu::RenderPassColorAttachment {
                view: destination,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: clear,
                    store: wgpu::StoreOp::Store,
                },
            },
        };
        let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("raa.lit.forward"),
            color_attachments: &[Some(color)],
            depth_stencil_attachment: Some(cleared_depth(&own.depth, wgpu::StoreOp::Discard)),
            ..Default::default()
        });
        pass.set_bind_group(0, frame, &[]);
        pass.set_bind_group(1, ctx.lighting.bind_group(), &[]);
        // Depth pre-draw: the ordinary draws' depth-only Prepass variants (same clip position;
        // the material runs only when it can discard) at this pass's sample count, no colour
        // written.
        draw_lit(
            ctx.gpu,
            &mut pass,
            &self.lit,
            ctx.lighting,
            PassKind::Prepass,
            self.msaa,
            &self.depth_specs,
            DrawSource::Camera(VARIANT_FLAG_DEPTH_ONLY),
            Draws::Ordinary,
            true,
        )?;
        let flags = area_free_flag(ctx.lighting);
        draw_lit(
            ctx.gpu,
            &mut pass,
            &self.lit,
            ctx.lighting,
            PassKind::Forward,
            self.msaa,
            &self.equal_specs,
            DrawSource::Camera(flags),
            Draws::Ordinary,
            true,
        )?;
        draw_lit(
            ctx.gpu,
            &mut pass,
            &self.lit,
            ctx.lighting,
            PassKind::Forward,
            self.msaa,
            &self.specs,
            DrawSource::Camera(flags),
            Draws::Foliage,
            true,
        )?;
        draw_impostors(
            ctx.gpu,
            &mut pass,
            &self.lit,
            ctx.lighting,
            ImpostorStage::Forward,
            self.msaa,
            flags,
            &self.specs.culled,
        )?;
        if let (Some(view), Some(targets)) = (reflection, self.reflection.as_ref()) {
            targets.composite(ctx.gpu, &mut pass, &self.lit, view);
            pass.set_bind_group(0, frame, &[]);
            pass.set_bind_group(1, ctx.lighting.bind_group(), &[]);
        }
        let slots = self
            .contributors
            .try_borrow()
            .map_err(|_| pipeline_busy())?;
        for slot in slots.iter().filter(|s| s.enabled.get()) {
            slot.contributor.record(&mut pass, &self.lit)?;
            // Later contributors see the full lighting group even after sky bound its own.
            pass.set_bind_group(1, ctx.lighting.bind_group(), &[]);
        }
        Ok(())
    }
}

/// The display-referred background rgb of `EnvGpu` as the HDR clear colour (alpha 1).
fn background_clear(background: [f32; 4]) -> wgpu::Color {
    wgpu::Color {
        r: f64::from(background[0]),
        g: f64::from(background[1]),
        b: f64::from(background[2]),
        a: 1.0,
    }
}

impl FeaturePass for ForwardPass {
    fn name(&self) -> &str {
        FORWARD_NAME
    }

    fn order(&self) -> u32 {
        FORWARD_ORDER
    }

    fn required(&self) -> bool {
        true
    }

    fn resize(&mut self, gpu: &GpuContext, targets: &Targets) {
        let size = targets.size();
        let color = (self.msaa > 1)
            .then(|| attachment(gpu, "raa.lit.forward.color", size, HDR_FORMAT, self.msaa));
        let depth = attachment(gpu, "raa.lit.forward.depth", size, DEPTH_FORMAT, self.msaa);
        self.targets = Some(ForwardTargets { color, depth });
        if let Some(combined) = self.combined_lighting.take() {
            combined.texture().destroy();
        }
        self.drop_layers();
    }

    /// Prepares the enabled contributors in order.
    fn prepare(&mut self, ctx: &mut PrepareCtx<'_>) -> Result<(), RaaError> {
        self.prepare_screen_shadow_depth(ctx);
        let mut slots = self
            .contributors
            .try_borrow_mut()
            .map_err(|_| pipeline_busy())?;
        for slot in slots.iter_mut().filter(|s| s.enabled.get()) {
            slot.contributor.prepare(&self.lit, ctx)?;
        }
        Ok(())
    }

    fn record(&mut self, ctx: &mut RecordCtx<'_>) -> Result<(), RaaError> {
        if let Some(shadow) = self
            .screen_shadow
            .as_ref()
            .filter(|_| ctx.lighting.has_contact_with_screen_depth())
        {
            shadow.record(ctx.encoder, ctx.targets.size());
        }
        // Before the planar view: that Ref borrows the shared state for the rest of the record,
        // and lighting_view_group borrows it mutably (a ready planar mirror panicked here).
        let lighting_view = self.lit.lighting_view_group(ctx.gpu);
        let lit = self.lit.clone();
        let reflection = lit.planar_view();
        if let Some(view) = reflection.as_deref() {
            self.record_reflection(ctx, view)?;
        }
        if self.targets.is_none() {
            return Err(RaaError::Resource(format!(
                "{FORWARD_NAME}: record ran before resize created its targets"
            )));
        }
        let hdr = ctx.targets.hdr();
        let (width, height) = ctx.targets.size();
        let desc = ImageDesc::new(ImageDim::D2, HDR_FORMAT, width, height, 1, 1);
        let frame = self.lit.frame_bind_group();
        let mode = self.lit.forward_layers();
        if mode != ForwardLayers::Off {
            if self.msaa > 1 {
                return Err(RaaError::FrameGraph {
                    code: "forward.layers_msaa",
                    message: format!(
                        "{FORWARD_NAME}: lightingOutput \"layers\", \"layers-signals\" and \
                         \"layers-interlaced\" need msaa 1 (the forward pass has {} samples)",
                        self.msaa
                    ),
                });
            }
            mode.check_limits(&ctx.gpu.device().limits())?;
            if let Some(combined) = self.combined_lighting.take() {
                combined.texture().destroy();
            }
            self.ensure_layers(ctx.gpu, mode, (width, height));
            let own = self.targets.as_ref().expect("forward targets");
            self.record_layers(ctx, own, hdr.dst(), &frame, reflection.as_deref(), mode)?;
            hdr.swap();
            ctx.resources
                .publish(FORWARD_NAME, "color", hdr.src(), desc);
            for (port, view) in ForwardLayers::PORTS.iter().zip(&self.layers) {
                ctx.resources.publish(FORWARD_NAME, port, view, desc);
            }
            return Ok(());
        }
        if !self.layers.is_empty() {
            self.drop_layers();
        }
        let own = self.targets.as_ref().expect("forward targets");
        if let Some(preview) = lighting_view {
            if self.combined_lighting.is_none() {
                let combined = ctx.gpu.device().create_texture(&wgpu::TextureDescriptor {
                    label: Some("raa.lit.forward.combined-lighting"),
                    size: wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: HDR_FORMAT,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                });
                self.combined_lighting = Some(combined.create_view(&Default::default()));
            }
            let combined = self
                .combined_lighting
                .as_ref()
                .expect("combined lighting target");
            self.record_camera(ctx, own, combined, &frame, reflection.as_deref())?;
            ctx.resources
                .publish(FORWARD_NAME, "combined-lighting", combined, desc);
            self.record_camera(ctx, own, hdr.dst(), &preview, None)?;
        } else {
            if let Some(combined) = self.combined_lighting.take() {
                combined.texture().destroy();
            }
            // Off its pass schedule (LightingInterlace::skip_forward) the scene colour is not
            // rendered: the HDR chain advances with a stale image that `taa` replaces by its
            // reprojected history.
            if !ctx.lighting.interlace().skip_forward {
                self.record_camera(ctx, own, hdr.dst(), &frame, reflection.as_deref())?;
            }
        }
        hdr.swap();
        ctx.resources
            .publish(FORWARD_NAME, "color", hdr.src(), desc);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// "layers" (4 targets, 32 bytes) fits the WebGPU defaults; "layers-interlaced" (40) and
    /// "layers-signals" (48) are refused with a `core.limit` naming the limit and both values.
    #[test]
    fn forward_layers_name_the_color_attachment_limit_they_exceed() {
        let defaults = wgpu::Limits::default();
        assert!(ForwardLayers::Off.check_limits(&defaults).is_ok());
        assert!(ForwardLayers::Layers.check_limits(&defaults).is_ok());
        let refusal = |mode: ForwardLayers| mode.check_limits(&defaults).unwrap_err().to_string();
        assert_eq!(
            refusal(ForwardLayers::Interlaced),
            "core.limit: the \"layers-interlaced\" forward output needs \
             maxColorAttachmentBytesPerSample ≥ 40, the device has 32"
        );
        assert_eq!(
            refusal(ForwardLayers::Signals),
            "core.limit: the \"layers-signals\" forward output needs \
             maxColorAttachmentBytesPerSample ≥ 48, the device has 32"
        );
        let wide = wgpu::Limits {
            max_color_attachment_bytes_per_sample: 64,
            ..defaults
        };
        assert!(ForwardLayers::Signals.check_limits(&wide).is_ok());
    }

    #[test]
    fn specs_cull_back_faces_unless_double_sided() {
        let specs = Specs::new(vec![color_target(HDR_FORMAT)]);
        assert_eq!(specs.get(0).cull, Some(wgpu::Face::Back));
        assert_eq!(
            specs.get(crate::FLAG_TRANSPARENT).cull,
            Some(wgpu::Face::Back)
        );
        assert_eq!(specs.get(FLAG_DOUBLE_SIDED).cull, None);
        assert_eq!(specs.get(FLAG_DOUBLE_SIDED | crate::FLAG_FUR).cull, None);
        for spec in [&specs.culled, &specs.double_sided] {
            let depth = spec.depth.as_ref().expect("depth state");
            assert_eq!(depth.format, wgpu::TextureFormat::Depth32Float);
            assert_eq!(depth.depth_compare, Some(wgpu::CompareFunction::Less));
            assert_eq!(depth.depth_write_enabled, Some(true));
            assert!(!spec.alpha_to_coverage && spec.extra_layout.is_none());
        }
    }

    #[test]
    fn prepass_writes_the_s12_normal_material_and_motion_targets() {
        let pass = Specs::new(vec![
            color_target(NORMAL_FORMAT),
            color_target(MATERIAL_FORMAT),
            color_target(MOTION_FORMAT),
        ]);
        let formats: Vec<_> = pass
            .culled
            .color_targets
            .iter()
            .map(|t| t.as_ref().map(|t| t.format))
            .collect();
        assert_eq!(
            formats,
            [
                Some(wgpu::TextureFormat::Rgba16Float),
                Some(wgpu::TextureFormat::Rgba8Unorm),
                Some(wgpu::TextureFormat::Rgba16Float)
            ]
        );
    }

    #[test]
    fn foliage_association_selects_the_additive_pipeline() {
        assert_eq!(select_pipeline(None), DrawPipeline::Ordinary);
        for mode in [0, 1, 2, 3, 4, 5] {
            assert_eq!(select_pipeline(Some(mode)), DrawPipeline::Foliage);
        }
    }

    #[test]
    fn screen_shadow_depth_pack_validates() {
        raa_shader::Composer::validate(include_str!("wgsl/screen_shadow_depth.wgsl"))
            .expect("current depth and sun-mask packing WGSL");
    }

    #[test]
    fn pass_names_and_orders_follow_s12() {
        assert_eq!((PREPASS_NAME, PREPASS_ORDER), ("prepass", 30));
        assert_eq!((FORWARD_NAME, FORWARD_ORDER), ("forward", 60));
    }

    #[test]
    fn background_clears_as_hdr_with_opaque_alpha() {
        let c = background_clear([0.05, 0.06, 0.08, 0.0]);
        assert_eq!(
            [c.r as f32, c.g as f32, c.b as f32, c.a as f32],
            [0.05, 0.06, 0.08, 1.0]
        );
    }
}
