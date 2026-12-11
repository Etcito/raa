//! `FogFeature::install` and the `FogHandle`: the `fog` render pass (S12, order 68) and the
//! `height` Fog slot provider.
//!
//! The pass writes the handle's description into the lighting's `EnvGpu` fog fields
//! (`FogDesc::write_env`) when it changed or after re-enabling, so the env upload stays
//! change-driven; transparent, fur and blended particle shading read the same fields
//! through `raa_slot_fog`. Each frame it draws a fullscreen triangle from hdr.src() into
//! hdr.dst() (group 0 = the lit frame, 1 = lighting, 2 = depth, hdr.src() and a sampler)
//! and swaps. Disabling writes the `clear` description, so the slot becomes identity;
//! re-enabling rewrites the handle's description at the next prepare.
//!
//! Sky integration: the fog pass stays the only scene aerial-perspective pass (no second
//! aerial pass). It owns only the `EnvGpu` fog/fog_color/aerial fields and never binds,
//! restores or caches environment resources: it reads group 1 as currently published. The
//! shader samples the filtered environment only while an accepted IBL publication is bound
//! (`EnvSh.info.w`); after `IblHandle::invalidate` / `clear_env` (sky.env disabled, model
//! or source replaced) it falls back to the flat ambient, so a stale environment cannot
//! leak into fog. Sun inscatter crosses the S11 `raa_directional_radiance` boundary once.
//! Background pixels (physical or legacy sky, or the flat colour) receive only the
//! horizon-weighted height fog; transparent, fur and particle shading reuse the same slot.

use std::cell::RefCell;
use std::rc::Rc;

use raa_core::wgpu;
use raa_core::{GpuContext, RaaError};
use raa_lit::{LitHandle, LitRenderer};
use raa_pipeline::{
    EnvGpu, FeaturePass, HDR_FORMAT, ImageDesc, ImageDim, LightingResources, Pipeline, PrepareCtx,
    RecordCtx, Targets,
};

use crate::desc::FogDesc;
use crate::shaders::{fog_pass_source, slot_provider};

/// S12 name of the pass.
const NAME: &str = "fog";
/// S12 order of the pass (after `ssr`, before `sunshafts`).
const ORDER: u32 = 68;

fn refusal(code: &'static str, message: &str) -> RaaError {
    RaaError::FrameGraph {
        code,
        message: message.to_string(),
    }
}

/// Same refusal as raa-lit's for a pipeline borrowed while a frame executes.
fn pipeline_busy() -> RaaError {
    refusal(
        "pipeline.busy",
        "the pipeline is borrowed (called while a frame executes)",
    )
}

/// `pipeline.busy` for the shared fog state (only reachable by a re-entrant call).
fn state_busy() -> RaaError {
    refusal(
        "pipeline.busy",
        "the fog state is borrowed (re-entrant call while a frame executes)",
    )
}

/// State shared by the pass and every clone of a `FogHandle`.
struct FogState {
    sources: [f32; crate::fluid::LANES],
    legacy: [f32; 20],
    legacy_reset: bool,
    settings: [f32; 24],
    wake: [f32; 8],
    jet: [f32; 11],
    reset: bool,
    desc: FogDesc,
}

type SharedFog = Rc<RefCell<FogState>>;

/// Writes `desc` into `env` unless it is the description last written (`written`).
/// Returns true when the env was written (and so marked changed by `env_mut`).
fn sync_env<'e>(
    desc: FogDesc,
    written: &mut Option<FogDesc>,
    env: impl FnOnce() -> &'e mut EnvGpu,
) -> bool {
    if *written == Some(desc) {
        return false;
    }
    desc.write_env(env());
    *written = Some(desc);
    true
}

/// The env of a disabled pass: the `clear` description (density 0, aerial 0).
fn disable_env(env: &mut EnvGpu) {
    FogDesc::default().write_env(env);
}

/// Pass enable/disable: disabling writes the `clear` description; either way the written
/// description is forgotten so the next enabled prepare writes the handle's one again.
fn toggle_env<'e>(
    enabled: bool,
    written: &mut Option<FogDesc>,
    env: impl FnOnce() -> &'e mut EnvGpu,
) {
    if !enabled {
        disable_env(env());
    }
    *written = None;
}

fn layout_entry(binding: u32, ty: wgpu::BindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty,
        count: None,
    }
}

/// Private group 2: depth (texture_depth_2d), hdr.src() and a filtering sampler.
fn create_private_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("raa-fog.private_layout"),
        entries: &[
            layout_entry(
                0,
                wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
            ),
            layout_entry(
                1,
                wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
            ),
            layout_entry(
                2,
                wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            ),
        ],
    })
}

fn create_pipeline(
    device: &wgpu::Device,
    layouts: [&wgpu::BindGroupLayout; 3],
) -> wgpu::RenderPipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("raa-fog.fog_pass"),
        source: wgpu::ShaderSource::Wgsl(fog_pass_source().into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("raa-fog.fog_pass"),
        bind_group_layouts: &layouts.map(Some),
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("raa-fog.fog_pass"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: HDR_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

/// The private bind group reading one texture of the HDR chain.
struct HdrGroup {
    texture: wgpu::Texture,
    group: wgpu::BindGroup,
}

/// The `fog` render pass.
struct FogPass {
    fluid: Option<crate::fluid::Fluid>,
    legacy_fluid: Option<crate::legacy_fluid::Fluid>,
    jet: Option<crate::jet::Jet>,
    dt: f32,
    state: SharedFog,
    lit: LitHandle,
    private_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    /// The description last written into the env (None: write at the next prepare).
    written: Option<FogDesc>,
    /// One group per texture of the HDR chain (A and B), built in resize.
    groups: Vec<HdrGroup>,
    bound_group: Option<HdrGroup>,
}

impl FogPass {
    fn hdr_group(
        &self,
        device: &wgpu::Device,
        targets: &Targets,
        texture: &wgpu::Texture,
        view: &wgpu::TextureView,
    ) -> HdrGroup {
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("raa-fog.private"),
            layout: &self.private_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(targets.depth()),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        HdrGroup {
            texture: texture.clone(),
            group,
        }
    }
}

impl FeaturePass for FogPass {
    fn name(&self) -> &str {
        NAME
    }

    fn order(&self) -> u32 {
        ORDER
    }

    /// Drops the bind groups over the frame targets, which would keep replaced targets alive;
    /// `resize` rebuilds them.
    fn release(&mut self, _gpu: &GpuContext) {
        self.groups.clear();
        if let Some(fluid) = &mut self.legacy_fluid {
            fluid.resize();
        }
        if let Some(fluid) = &mut self.fluid {
            fluid.resize();
        }
        if let Some(jet) = &mut self.jet {
            jet.resize();
        }
        self.bound_group = None;
    }

    /// Rebuilds the private bind group of both HDR chain textures over the new depth.
    fn resize(&mut self, gpu: &GpuContext, targets: &Targets) {
        self.bound_group = None;
        if let Some(fluid) = &mut self.legacy_fluid {
            fluid.resize();
        }
        if let Some(fluid) = &mut self.fluid {
            fluid.resize();
        }
        if let Some(jet) = &mut self.jet {
            jet.resize();
        }
        let device = gpu.device();
        let hdr = targets.hdr();
        self.groups = vec![
            self.hdr_group(device, targets, hdr.src_texture(), hdr.src()),
            self.hdr_group(device, targets, hdr.dst_texture(), hdr.dst()),
        ];
    }

    /// Disabling writes the `clear` description (the slot becomes identity); either way the
    /// next enabled prepare writes the handle's description again.
    /// Environment resources are not touched: they belong to sky.env/IBL publication.
    fn set_enabled(&mut self, enabled: bool, lighting: &mut LightingResources) {
        toggle_env(enabled, &mut self.written, || lighting.env_mut());
    }

    /// Writes the description into the env fog fields when it changed (or after enabling).
    fn prepare(&mut self, ctx: &mut PrepareCtx<'_>) -> Result<(), RaaError> {
        self.dt = ctx.dt_s.clamp(0.0, 0.05);
        let desc = self.state.try_borrow().map_err(|_| state_busy())?.desc;
        let lighting = &mut *ctx.lighting;
        sync_env(desc, &mut self.written, || lighting.env_mut());
        Ok(())
    }

    /// Fullscreen draw from hdr.src() into hdr.dst(), then swap.
    fn record(&mut self, ctx: &mut RecordCtx<'_>) -> Result<(), RaaError> {
        let hdr = ctx.targets.hdr();
        let src = hdr.src_texture();
        let private = if let Some(group) = self.groups.iter().find(|g| g.texture == *src) {
            group
        } else if hdr.is_bound() {
            if self.bound_group.as_ref().is_none_or(|g| g.texture != *src) {
                self.bound_group =
                    Some(self.hdr_group(ctx.gpu.device(), ctx.targets, src, hdr.src()));
            }
            self.bound_group
                .as_ref()
                .ok_or_else(|| RaaError::Resource("fog: missing bound HDR group".to_owned()))?
        } else {
            return Err(RaaError::Resource(
                "fog: the HDR source is not a texture the pass was resized for".to_owned(),
            ));
        };
        let frame = self.lit.frame_bind_group();
        let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("raa-fog"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: hdr.dst(),
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &frame, &[]);
        pass.set_bind_group(1, ctx.lighting.base_bind_group(), &[]);
        pass.set_bind_group(2, &private.group, &[]);
        pass.draw(0..3, 0..1);
        drop(pass);
        let mut state = self.state.try_borrow_mut().map_err(|_| state_busy())?;
        if state.legacy_reset {
            self.legacy_fluid = None;
            state.legacy_reset = false;
        }
        if state.legacy.chunks_exact(4).any(|s| s[3] > 0.0) {
            self.legacy_fluid
                .get_or_insert_with(|| {
                    raa_core::per_frame_pipelines(|| {
                        crate::legacy_fluid::Fluid::new(ctx.gpu, &self.lit)
                    })
                })
                .record(ctx, &self.lit, &state.legacy, self.dt);
        }
        if state.reset {
            self.fluid = None;
            state.reset = false;
        }
        if state.sources[..20].chunks_exact(4).any(|s| s[3] > 0.0) {
            self.fluid
                .get_or_insert_with(|| {
                    raa_core::per_frame_pipelines(|| crate::fluid::Fluid::new(ctx.gpu, &self.lit))
                })
                .record(
                    ctx,
                    &self.lit,
                    &state.sources,
                    &state.settings,
                    &state.wake,
                    self.dt,
                );
        }
        // The jet keeps its compiled pipelines and its 3D fields across bursts. A fresh
        // burst clears and injects on the same first step. The fields' pipelines are per-frame
        // work: a step skipped while they compile only delays the burst (fresh fields are zero).
        if state.jet[3] > 0.0 || state.jet[10] > 0.0 {
            self.jet
                .get_or_insert_with(|| {
                    raa_core::per_frame_pipelines(|| crate::jet::Jet::new(ctx.gpu, &self.lit))
                })
                .record(ctx, &self.lit, &state.jet, self.dt);
        } else if let Some(jet) = &mut self.jet {
            jet.idle();
        }
        // Both draws write the fog destination. Explicit graph wiring keeps src and dst
        // fixed until after_record, while the default chain advances here.
        hdr.swap();
        let (width, height) = ctx.targets.size();
        ctx.resources.publish(
            NAME,
            "color",
            ctx.targets.hdr().src(),
            ImageDesc::new(ImageDim::D2, HDR_FORMAT, width, height, 1, 1),
        );
        Ok(())
    }
}

/// Installs height fog and aerial perspective on a pipeline and its lit renderer.
pub struct FogFeature;

impl FogFeature {
    /// Adds the `Fog` slot provider `height` (priority 10) to `lit`, builds the fog pass
    /// pipeline (layout [lit frame, base lighting, private depth + hdr + sampler]) and adds the
    /// FeaturePass `fog` (order 68) with the `clear` description. The pass reads only the
    /// environment cube, the linear sampler and the env/weather uniforms of group 1, all in
    /// `LightingResources::base_layout` (0..=13, 15, 16): with the full group 1 (13 textures)
    /// beside group 0 (the material atlas and texture pages) and its own depth and HDR
    /// textures it would need 17 fragment sampled textures, over the WebGPU default of 16.
    ///
    /// Refusals (nothing installed): `pipeline.busy` when the pipeline is borrowed,
    /// `pipeline.duplicate_pass` when `fog` is already installed, the `add_slot` refusal.
    pub fn install(
        gpu: &GpuContext,
        pipeline: &Rc<RefCell<Pipeline>>,
        lit: &mut LitRenderer,
    ) -> Result<FogHandle, RaaError> {
        let mut p = pipeline.try_borrow_mut().map_err(|_| pipeline_busy())?;
        if p.passes().iter().any(|info| info.name == NAME) {
            return Err(refusal(
                "pipeline.duplicate_pass",
                "the pass `fog` is already installed",
            ));
        }
        lit.add_slot(slot_provider())?;
        let device = gpu.device();
        let handle = lit.handle();
        let frame_layout = handle.frame_layout();
        let private_layout = create_private_layout(device);
        let render = create_pipeline(
            device,
            [&frame_layout, p.lighting().base_layout(), &private_layout],
        );
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("raa-fog.linear_clamp"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let state = Rc::new(RefCell::new(FogState {
            desc: FogDesc::default(),
            sources: [0.0; crate::fluid::LANES],
            legacy: [0.0; 20],
            legacy_reset: false,
            settings: crate::fluid::DEFAULT_SETTINGS,
            wake: [0.0; 8],
            jet: [0.0; 11],
            reset: false,
        }));
        p.add(Box::new(FogPass {
            fluid: None,
            legacy_fluid: None,
            jet: None,
            dt: 0.0,
            state: state.clone(),
            lit: handle,
            private_layout,
            pipeline: render,
            sampler,
            written: None,
            groups: Vec::new(),
            bound_group: None,
        }))?;
        Ok(FogHandle { state })
    }
}

/// Access to the installed fog (clones share one state).
#[derive(Clone)]
pub struct FogHandle {
    state: SharedFog,
}

impl FogHandle {
    /// Drives the original gas solver independently of the cinematic domains.
    pub fn set_legacy_fluid_sources(&self, values: &[f32]) -> Result<(), RaaError> {
        if values.len() > 20
            || !values.len().is_multiple_of(4)
            || values.iter().any(|v| !v.is_finite())
            || values.chunks_exact(4).any(|s| !(0.0..=4.0).contains(&s[3]))
        {
            return Err(refusal(
                "post.invalid",
                "expected up to five xyz/strength tuples for the classic gas solver",
            ));
        }
        let mut state = self.state.try_borrow_mut().map_err(|_| state_busy())?;
        state.legacy.fill(0.0);
        state.legacy[..values.len()].copy_from_slice(values);
        state.legacy_reset |= values.chunks_exact(4).all(|s| s[3] == 0.0);
        Ok(())
    }

    /// Parameters are grouped into reaction, transport, forces, optical and ground controls.
    pub fn set_fluid_settings(&self, values: &[f32]) -> Result<(), RaaError> {
        let mut settings = crate::fluid::DEFAULT_SETTINGS;
        if !values.is_empty() {
            if ![20, 24].contains(&values.len())
                || values[..20]
                    .iter()
                    .any(|v| !v.is_finite() || *v < 0.0 || *v > 1000.0)
                || values[1] < 0.01
                || ![0.0, 2.0, 4.0, 6.0].contains(&values[11])
                || (values.len() == 24
                    && (values[23] != 1.0
                        || values[20..23].iter().any(|v| !v.is_finite() || *v <= 0.0)))
            {
                return Err(refusal(
                    "post.invalid",
                    "fluid graph expects 20 valid settings, optionally followed by three finite positive box dimensions and a box flag of 1",
                ));
            }
            settings[..values.len()].copy_from_slice(values);
        }
        self.state
            .try_borrow_mut()
            .map_err(|_| state_busy())?
            .settings = settings;
        Ok(())
    }
    /// World centre/radius and linear velocity/strength of the moving ground obstacle.
    pub fn set_fluid_wake(&self, values: &[f32]) -> Result<(), RaaError> {
        let mut wake = [0.0; 8];
        if !values.is_empty() {
            if values.len() != 8
                || values.iter().any(|v| !v.is_finite())
                || values[3] < 0.0
                || values[7] < 0.0
            {
                return Err(refusal(
                    "post.invalid",
                    "expected a finite wake centre/radius and velocity/strength",
                ));
            }
            wake.copy_from_slice(values);
        }
        self.state.try_borrow_mut().map_err(|_| state_busy())?.wake = wake;
        Ok(())
    }

    /// A directional weapon jet `[origin xyz, feed, direction xyz, length, half width, seed, alpha]`.
    /// The feed is the injected fuel and alpha is the visible opacity, so a release can stop
    /// feeding while the existing flame tapers. Empty disables it; the 3D fields are released
    /// when both are zero, while the compiled pipelines stay for the next burst.
    pub fn set_flame_jet(&self, values: &[f32]) -> Result<(), RaaError> {
        let mut jet = [0.0; 11];
        if !values.is_empty() {
            if values.len() != 11 {
                return Err(refusal(
                    "post.invalid",
                    "expected origin xyz, feed, direction xyz, length, half width, seed and alpha",
                ));
            }
            let direction_length =
                (values[4] * values[4] + values[5] * values[5] + values[6] * values[6]).sqrt();
            if values.iter().any(|v| !v.is_finite())
                || !(0.0..=4.0).contains(&values[3])
                || !(direction_length > 1e-6)
                || !(0.3..=8.0).contains(&values[7])
                || !(0.02..=2.0).contains(&values[8])
                || values[9] < 0.0
                || values[9] > 1_000_000.0
                || !(0.0..=1.0).contains(&values[10])
            {
                return Err(refusal(
                    "post.invalid",
                    "expected origin xyz, feed, direction xyz, length, half width, seed and alpha",
                ));
            }
            jet.copy_from_slice(values);
        }
        self.state.try_borrow_mut().map_err(|_| state_busy())?.jet = jet;
        Ok(())
    }

    /// World-space centres and injection strengths for a ground vent and up to four flames.
    pub fn set_fluid_sources(&self, values: &[f32]) -> Result<(), RaaError> {
        if (values.len() > 20 && values.len() != crate::fluid::LANES)
            || !values.len().is_multiple_of(4)
            || values.iter().any(|v| !v.is_finite())
            || values.chunks_exact(4).any(|s| !(0.0..=4.0).contains(&s[3]))
        {
            return Err(refusal(
                "post.invalid",
                "expected up to five world xyz/strength sources, optionally followed by 8 relative xyz/radius anchors per flame",
            ));
        }
        let mut state = self.state.try_borrow_mut().map_err(|_| state_busy())?;
        state.sources.fill(0.0);
        state.sources[..values.len()].copy_from_slice(values);
        state.reset |= values[..values.len().min(20)]
            .chunks_exact(4)
            .all(|s| s[3] == 0.0);
        Ok(())
    }

    /// Replaces the description after `FogDesc::validate` (`post.invalid`; the stored
    /// description is unchanged on refusal). `pipeline.busy` on a re-entrant call.
    pub fn set(&self, d: FogDesc) -> Result<(), RaaError> {
        d.validate()?;
        self.state.try_borrow_mut().map_err(|_| state_busy())?.desc = d;
        Ok(())
    }

    /// A copy of the current description (`clear` until set).
    pub fn get(&self) -> FogDesc {
        self.state
            .try_borrow()
            .map(|st| st.desc)
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handle_set_refuses_invalid_and_keeps_desc() {
        let handle = FogHandle {
            state: Rc::new(RefCell::new(FogState {
                desc: FogDesc::default(),
                sources: [0.0; crate::fluid::LANES],
                legacy: [0.0; 20],
                legacy_reset: false,
                settings: crate::fluid::DEFAULT_SETTINGS,
                wake: [0.0; 8],
                jet: [0.0; 11],
                reset: false,
            })),
        };
        let haze = FogDesc::preset("haze").unwrap();
        handle.set(haze).unwrap();
        let bad = FogDesc {
            density: -0.5,
            ..haze
        };
        let err = handle.set(bad).unwrap_err();
        assert_eq!(err.code(), "post.invalid");
        assert_eq!(handle.get(), haze);
        assert_eq!(handle.clone().get(), haze);
    }

    #[test]
    fn fluid_settings_accept_optional_box_and_preserve_existing_state_on_refusal() {
        let mut settings = crate::fluid::DEFAULT_SETTINGS;
        let handle = FogHandle {
            state: Rc::new(RefCell::new(FogState {
                desc: FogDesc::default(),
                sources: [0.0; crate::fluid::LANES],
                legacy: [0.0; 20],
                legacy_reset: false,
                settings,
                wake: [0.0; 8],
                jet: [0.0; 11],
                reset: false,
            })),
        };
        settings[20..24].copy_from_slice(&[3.0, 2.5, 6.0, 1.0]);
        handle.set_fluid_settings(&settings).unwrap();
        assert_eq!(handle.state.borrow().settings, settings);
        let mut invalid = settings;
        invalid[21] = f32::NAN;
        assert!(handle.set_fluid_settings(&invalid).is_err());
        assert_eq!(handle.state.borrow().settings, settings);
        handle.set_fluid_settings(&settings[..20]).unwrap();
        assert_eq!(&handle.state.borrow().settings[20..24], &[0.0; 4]);
    }

    #[test]
    fn flame_jet_validates_and_disable_clears_its_state() {
        let handle = FogHandle {
            state: Rc::new(RefCell::new(FogState {
                desc: FogDesc::default(),
                sources: [0.0; crate::fluid::LANES],
                legacy: [0.0; 20],
                legacy_reset: false,
                settings: crate::fluid::DEFAULT_SETTINGS,
                wake: [0.0; 8],
                jet: [0.0; 11],
                reset: false,
            })),
        };
        handle
            .set_flame_jet(&[0.0, 1.0, 2.0, 1.0, 0.0, 0.0, 1.0, 3.0, 0.5, 7.0, 1.0])
            .unwrap();
        assert_eq!(handle.state.borrow().jet[7], 3.0);
        assert!(handle.set_flame_jet(&[0.0; 9]).is_err(), "short input");
        assert!(
            handle
                .set_flame_jet(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 3.0, 0.5, 7.0, 1.0])
                .is_err(),
            "zero direction"
        );
        assert_eq!(handle.state.borrow().jet[7], 3.0, "a refusal keeps the jet");
        handle.set_flame_jet(&[]).unwrap();
        assert_eq!(handle.state.borrow().jet, [0.0; 11]);
    }

    #[test]
    fn env_is_written_only_on_change_and_disable_leaves_density_zero() {
        let mut env = EnvGpu::default();
        let mut written = None;
        let haze = FogDesc::preset("haze").unwrap();
        assert!(sync_env(haze, &mut written, || &mut env));
        assert_eq!(env.fog[0], haze.density);
        assert!(!sync_env(haze, &mut written, || &mut env), "unchanged desc");
        // disabling: `clear` in the env and a rewrite on the next enabled prepare
        toggle_env(false, &mut written, || &mut env);
        assert_eq!(env.fog[0], 0.0);
        assert_eq!(env.aerial[0], 0.0);
        assert_eq!(env.fog_color[3], 0.0);
        assert!(sync_env(haze, &mut written, || &mut env));
        assert_eq!(
            env.aerial,
            [haze.aerial_strength, haze.aerial_distance_m, 0.0, 0.0]
        );
    }

    #[test]
    fn disable_reenable_cycles_restore_the_current_desc_once() {
        let mut env = EnvGpu::default();
        let mut written = None;
        let haze = FogDesc::preset("haze").unwrap();
        let snow = FogDesc::preset("snow").unwrap();
        assert!(sync_env(haze, &mut written, || &mut env));
        for desc in [haze, snow, haze] {
            toggle_env(false, &mut written, || &mut env);
            assert_eq!(env.fog[0], 0.0, "disabled fog is identity");
            assert_eq!(env.aerial[0], 0.0, "disabled aerial is identity");
            // re-enabling writes nothing itself (the env keeps `clear` until prepare) ...
            toggle_env(true, &mut written, || -> &mut EnvGpu {
                panic!("enabling must not touch the env")
            });
            assert_eq!(env.fog[0], 0.0);
            // ... and the next prepare writes the description current at that time, once.
            assert!(sync_env(desc, &mut written, || &mut env));
            assert_eq!(env.fog[0], desc.density);
            assert_eq!(env.fog_color[3], desc.inscatter);
            assert!(!sync_env(desc, &mut written, || &mut env));
        }
        // enabling an enabled pass also forces one rewrite (env edited by someone else).
        toggle_env(true, &mut written, || -> &mut EnvGpu { unreachable!() });
        assert!(sync_env(haze, &mut written, || &mut env));
    }

    #[test]
    fn fog_writes_only_its_env_fields_and_leaves_sky_lanes() {
        let mut env = EnvGpu {
            zenith: [0.1, 0.2, 0.9, 1.0],
            horizon: [0.9, 0.6, 0.3, 1.0],
            background: [0.05, 0.06, 0.08, 1.0],
            ..EnvGpu::default()
        };
        let before = env.clone();
        let mut written = None;
        assert!(sync_env(
            FogDesc::preset("jungle").unwrap(),
            &mut written,
            || &mut env
        ));
        toggle_env(false, &mut written, || &mut env);
        let restore = |e: &EnvGpu| EnvGpu {
            fog: before.fog,
            fog_color: before.fog_color,
            aerial: before.aerial,
            ..e.clone()
        };
        assert_eq!(restore(&env), before, "sky/background lanes are not fog's");
    }

    #[cfg(not(target_arch = "wasm32"))]
    mod gpu {
        use std::cell::RefCell;
        use std::rc::Rc;

        use raa_core::testing::{block_on, skip, software_gpu};
        use raa_core::{FrameGraph, OffscreenTarget, wgpu};
        use raa_lit::{LitOptions, LitRenderer};
        use raa_pipeline::Pipeline;

        use super::super::*;

        const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
        const SIZE: u32 = 32;

        #[test]
        fn clear_fog_frame_without_geometry_validates() {
            let test = "clear_fog_frame_without_geometry_validates";
            let Some(gpu) = software_gpu() else {
                skip(test, "software_gpu returned None");
                return;
            };
            let errors = gpu.device().push_error_scope(wgpu::ErrorFilter::Validation);
            let pipeline = Rc::new(RefCell::new(Pipeline::new(&gpu, FORMAT, false)));
            let mut lit = LitRenderer::new(&gpu, &pipeline, LitOptions::default()).unwrap();
            let handle = FogFeature::install(&gpu, &pipeline, &mut lit).unwrap();
            handle.set(FogDesc::preset("clear").unwrap()).unwrap();
            let again = FogFeature::install(&gpu, &pipeline, &mut lit)
                .err()
                .unwrap();
            assert_eq!(again.code(), "pipeline.duplicate_pass");
            let target = OffscreenTarget::new(&gpu, SIZE, SIZE, FORMAT);
            let mut graph = FrameGraph::new(FORMAT);
            Pipeline::install(&pipeline, &mut graph);
            graph.compile().unwrap();
            let commands = graph.execute(&gpu, target.view(), (SIZE, SIZE)).unwrap();
            gpu.queue().submit([commands]);
            gpu.device()
                .poll(wgpu::PollType::wait_indefinitely())
                .unwrap();
            let error = block_on(errors.pop());
            assert!(error.is_none(), "GPU validation error: {error:?}");
            assert_eq!(pipeline.borrow().lighting().env().fog[0], 0.0);
            // Leaked like the other GPU tests (GL backend crash at device drop on WSL).
            std::mem::forget(handle);
            std::mem::forget(lit);
            std::mem::forget(graph);
            std::mem::forget(target);
            std::mem::forget(pipeline);
            std::mem::forget(gpu);
        }

        /// The gas volumes create their pipelines on their first active frame: the classic
        /// solver (`fluid.advection` step, `fluid.volume` draw), the cinematic domains
        /// (`step`/`relax`/`project` on `pyro.fields`, `fluid.volume` draw) and the flame jet
        /// (`step`/`relax`/`project` on `jet.fields`, `jet.volume` draw). All three, active in
        /// the same frames at the default MSAA, build and record on a device with WebGPU's
        /// default limits; turning them off again keeps the frame valid.
        #[test]
        fn gas_volume_pipelines_fit_the_webgpu_default_limits() {
            let test = "gas_volume_pipelines_fit_the_webgpu_default_limits";
            let Some(gpu) = software_gpu() else {
                skip(test, "software_gpu returned None");
                return;
            };
            assert_eq!(
                gpu.limits(),
                wgpu::Limits::default(),
                "software_gpu must hold the WebGPU default limits"
            );
            let pipeline = Rc::new(RefCell::new(Pipeline::new(&gpu, FORMAT, false)));
            let mut lit = LitRenderer::new(&gpu, &pipeline, LitOptions::default()).unwrap();
            let handle = FogFeature::install(&gpu, &pipeline, &mut lit).unwrap();
            handle.set(FogDesc::preset("haze").unwrap()).unwrap();
            // One classic source, a ground vent plus one flame, and a feeding jet.
            handle
                .set_legacy_fluid_sources(&[0.0, 0.0, -3.0, 1.0])
                .unwrap();
            handle
                .set_fluid_sources(&[0.0, 0.0, -3.0, 1.0, 0.5, 0.5, -3.0, 1.0])
                .unwrap();
            handle
                .set_flame_jet(&[0.0, 0.0, -2.0, 1.0, 0.0, 0.0, -1.0, 2.0, 0.3, 7.0, 1.0])
                .unwrap();
            let target = OffscreenTarget::new(&gpu, SIZE, SIZE, FORMAT);
            let mut graph = FrameGraph::new(FORMAT);
            Pipeline::install(&pipeline, &mut graph);
            graph.compile().unwrap();
            for k in 0..2 {
                let error = frame(&gpu, &mut graph, &target);
                assert!(
                    error.is_none(),
                    "frame {k}: GPU validation error: {error:?}"
                );
            }
            handle.set_legacy_fluid_sources(&[]).unwrap();
            handle.set_fluid_sources(&[]).unwrap();
            handle.set_flame_jet(&[]).unwrap();
            let error = frame(&gpu, &mut graph, &target);
            assert!(
                error.is_none(),
                "idle frame: GPU validation error: {error:?}"
            );
            std::mem::forget(handle);
            std::mem::forget(lit);
            std::mem::forget(graph);
            std::mem::forget(target);
            std::mem::forget(pipeline);
            std::mem::forget(gpu);
        }

        /// One frame; returns the validation error, if any.
        fn frame(
            gpu: &GpuContext,
            graph: &mut FrameGraph,
            target: &OffscreenTarget,
        ) -> Option<wgpu::Error> {
            let errors = gpu.device().push_error_scope(wgpu::ErrorFilter::Validation);
            let commands = graph.execute(gpu, target.view(), (SIZE, SIZE)).unwrap();
            gpu.queue().submit([commands]);
            gpu.device()
                .poll(wgpu::PollType::wait_indefinitely())
                .unwrap();
            block_on(errors.pop())
        }

        /// A 1x1 six-layer cube standing for an accepted filtered environment publication.
        fn published_cube(gpu: &GpuContext) -> wgpu::TextureView {
            let texture = gpu.device().create_texture(&wgpu::TextureDescriptor {
                label: Some("raa-fog.test.env"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 6,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            texture.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::Cube),
                ..Default::default()
            })
        }

        #[test]
        fn disable_reenable_and_cleared_environment_frames_validate() {
            let test = "disable_reenable_and_cleared_environment_frames_validate";
            let Some(gpu) = software_gpu() else {
                skip(test, "software_gpu returned None");
                return;
            };
            let pipeline = Rc::new(RefCell::new(Pipeline::new(&gpu, FORMAT, false)));
            let mut lit = LitRenderer::new(&gpu, &pipeline, LitOptions::default()).unwrap();
            let handle = FogFeature::install(&gpu, &pipeline, &mut lit).unwrap();
            let haze = FogDesc::preset("haze").unwrap();
            handle.set(haze).unwrap();
            let target = OffscreenTarget::new(&gpu, SIZE, SIZE, FORMAT);
            let mut graph = FrameGraph::new(FORMAT);
            Pipeline::install(&pipeline, &mut graph);
            graph.compile().unwrap();
            let fog = |p: &Rc<RefCell<Pipeline>>| p.borrow().lighting().env().fog[0];

            assert!(frame(&gpu, &mut graph, &target).is_none());
            assert_eq!(fog(&pipeline), haze.density);
            // Disable: identity fog, kept across frames; order 68 is preserved.
            pipeline.borrow_mut().set_enabled(NAME, false).unwrap();
            assert_eq!(fog(&pipeline), 0.0);
            assert!(frame(&gpu, &mut graph, &target).is_none());
            assert_eq!(fog(&pipeline), 0.0);
            let info = pipeline.borrow().passes();
            let info = info.iter().find(|i| i.name == NAME).unwrap();
            assert_eq!(info.order, ORDER);
            // Re-enable: the current description is written at the next prepare.
            pipeline.borrow_mut().set_enabled(NAME, true).unwrap();
            assert!(frame(&gpu, &mut graph, &target).is_none());
            assert_eq!(fog(&pipeline), haze.density);
            // A published environment, then a cleared one (IBL invalidated): fog keeps its
            // fields, binds whatever is published and every frame stays valid.
            let cube = published_cube(&gpu);
            let sh = [[0.0; 4]; 9];
            pipeline
                .borrow_mut()
                .lighting_mut()
                .set_env(cube, sh, [1.0, 1.0, 0.0, 1.0]);
            assert!(frame(&gpu, &mut graph, &target).is_none());
            pipeline.borrow_mut().lighting_mut().clear_env();
            assert!(frame(&gpu, &mut graph, &target).is_none());
            assert_eq!(fog(&pipeline), haze.density);
            // Disabling with a cleared environment and re-enabling also stays valid.
            pipeline.borrow_mut().set_enabled(NAME, false).unwrap();
            pipeline.borrow_mut().set_enabled(NAME, true).unwrap();
            assert!(frame(&gpu, &mut graph, &target).is_none());
            assert_eq!(fog(&pipeline), haze.density);
            std::mem::forget(handle);
            std::mem::forget(lit);
            std::mem::forget(graph);
            std::mem::forget(target);
            std::mem::forget(pipeline);
            std::mem::forget(gpu);
        }
    }
}
