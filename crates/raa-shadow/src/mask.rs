//! The owned pass `shadow.csm#mask` (S12 order 46: after the prepass, `ao.gtao` and
//! `shadow.contact`, before `forward`): the sun shadow (CSM or VSM, the kernel of the Shadow
//! slot) resolved once per pixel from the prepass depth and normal into a screen-space mask.
//!
//! The mask replaces the lighting's group-1 binding 8 (the contact texture) by a texture of the
//! same format holding, per pixel, (contact, sun visibility, view depth, 2); the contact value is
//! copied from the contact pass's texture, so everything else that reads binding 8 keeps working.
//! The Shadow slot (`wgsl/csm.wgsl`) takes the stored visibility for a fragment whose view depth
//! equals the stored one and runs its own kernel for any other fragment (blended, foliage, MSAA
//! edge samples of another surface). See `wgsl/mask.wgsl` for the passes.
//!
//! Decimation (both are `ShadowDesc` fields, graph params of `pass.shadow.csm`):
//! * `mask_scale` 2: the resolve runs at half resolution (one texel per 2 x 2 pixels) and a full
//!   resolution compose pass upsamples it with a depth-aware 2 x 2 filter.
//! * `mask_period` P: every P-th frame resolves; the frames between reproject the visibility of the
//!   last resolved frame through its stored view-projection and resolve only the pixels that moved
//!   on their own, were disoccluded or find no matching history.

use std::num::NonZeroU64;

use raa_core::{GpuContext, RaaError};
use raa_lit::LitHandle;
use raa_math::Vec3;
use raa_pipeline::{FeaturePass, LightingResources, PrepareCtx, RecordCtx};
use raa_shader::{CLOUD_SHADOW_WGSL, PRELUDE_WGSL};

use super::{SHADOW_GPU_SIZE, SharedShadow, state_busy};
use crate::provider::CSM_WGSL;

/// S12 name of the pass.
const NAME: &str = "shadow.csm#mask";
/// S12 order of the pass (after `shadow.contact` 45, before `forward` 50).
const ORDER: u32 = 46;
/// The mask WGSL, appended to the prelude, the cloud shadow and the shadow provider.
const MASK_WGSL: &str = include_str!("wgsl/mask.wgsl");
/// `RaaMaskParams` bytes.
const PARAMS_SIZE: u64 = 32;
/// Bytes of the history camera buffer (8 x vec4).
const HIST_CAM_SIZE: u64 = 128;
/// `FrameGpu` bytes (S10).
const FRAME_GPU_SIZE: u64 = 768;
/// Workgroup edge.
const WORKGROUP: u32 = 8;
/// The lighting group-1 binding the mask takes over.
const CONTACT_SLOT: u32 = 8;

/// The module source of the three entries.
pub(crate) fn mask_wgsl() -> String {
    format!("{PRELUDE_WGSL}\n{CLOUD_SHADOW_WGSL}\n{CSM_WGSL}\n{MASK_WGSL}")
}

fn tex_entry(binding: u32, sample: wgpu::TextureSampleType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: sample,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn float_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    tex_entry(binding, wgpu::TextureSampleType::Float { filterable: false })
}

fn storage_tex_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format: wgpu::TextureFormat::Rgba16Float,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

fn uniform_entry(binding: u32, size: u64) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: NonZeroU64::new(size),
        },
        count: None,
    }
}

fn storage_buffer_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: NonZeroU64::new(HIST_CAM_SIZE),
        },
        count: None,
    }
}

/// The frame-sized textures: C (current LR), H (history LR) and B (the full-resolution output).
struct MaskTextures {
    surface: (u32, u32),
    mask: (u32, u32),
    scale: u32,
    _c: wgpu::Texture,
    _h: wgpu::Texture,
    _b: wgpu::Texture,
    c: wgpu::TextureView,
    h: wgpu::TextureView,
    b: wgpu::TextureView,
}

impl MaskTextures {
    fn new(device: &wgpu::Device, surface: (u32, u32), scale: u32) -> Self {
        let surface = (surface.0.max(1), surface.1.max(1));
        let mask = (surface.0.div_ceil(scale), surface.1.div_ceil(scale));
        let make = |label: &str, size: (u32, u32)| {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: size.0,
                    height: size.1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            (texture, view)
        };
        let (_c, c) = make("raa-shadow.mask.current", mask);
        let (_h, h) = make("raa-shadow.mask.history", mask);
        let (_b, b) = make("raa-shadow.mask", surface);
        MaskTextures {
            surface,
            mask,
            scale,
            _c,
            _h,
            _b,
            c,
            h,
            b,
        }
    }
}

/// The inputs the bind groups were built from.
#[derive(PartialEq)]
struct GroupKey {
    depth: wgpu::TextureView,
    normal: wgpu::TextureView,
    motion: wgpu::TextureView,
    contact: wgpu::TextureView,
    map: wgpu::TextureView,
    textures: wgpu::TextureView,
}

struct MaskGroups {
    key: GroupKey,
    shadow: wgpu::BindGroup,
    resolve: wgpu::BindGroup,
    reproject: wgpu::BindGroup,
    compose: wgpu::BindGroup,
}

/// GPU objects of the mask: pipelines, layouts, uniforms.
struct MaskGpu {
    resolve: wgpu::ComputePipeline,
    reproject: wgpu::ComputePipeline,
    compose: wgpu::ComputePipeline,
    shadow_layout: wgpu::BindGroupLayout,
    resolve_layout: wgpu::BindGroupLayout,
    reproject_layout: wgpu::BindGroupLayout,
    compose_layout: wgpu::BindGroupLayout,
    frame_group: wgpu::BindGroup,
    sampler: wgpu::Sampler,
    shadow_uniform: wgpu::Buffer,
    params: wgpu::Buffer,
    hist_cam: wgpu::Buffer,
}

impl MaskGpu {
    fn new(gpu: &GpuContext, lit: &LitHandle) -> Self {
        let device = gpu.device();
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("raa-shadow.mask"),
            source: wgpu::ShaderSource::Wgsl(mask_wgsl().into()),
        });
        let layout = |label: &str, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries,
            })
        };
        let frame_layout = layout(
            "raa-shadow.mask.frame",
            &[uniform_entry(0, FRAME_GPU_SIZE)],
        );
        let shadow_layout = layout(
            "raa-shadow.mask.shadow",
            &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                uniform_entry(2, SHADOW_GPU_SIZE as u64),
            ],
        );
        let depth = tex_entry(0, wgpu::TextureSampleType::Depth);
        let resolve_layout = layout(
            "raa-shadow.mask.resolve",
            &[
                depth,
                float_entry(1),
                float_entry(2),
                uniform_entry(4, PARAMS_SIZE),
                storage_tex_entry(7),
                storage_tex_entry(8),
                storage_tex_entry(9),
                storage_buffer_entry(10),
            ],
        );
        let reproject_layout = layout(
            "raa-shadow.mask.reproject",
            &[
                depth,
                float_entry(1),
                float_entry(2),
                float_entry(3),
                uniform_entry(4, PARAMS_SIZE),
                float_entry(5),
                storage_tex_entry(7),
                storage_tex_entry(9),
                storage_buffer_entry(10),
            ],
        );
        let compose_layout = layout(
            "raa-shadow.mask.compose",
            &[
                depth,
                float_entry(1),
                float_entry(2),
                uniform_entry(4, PARAMS_SIZE),
                float_entry(6),
                storage_tex_entry(9),
            ],
        );
        let pipeline = |label: &str, entry: &str, l2: &wgpu::BindGroupLayout| {
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(&frame_layout), Some(&shadow_layout), Some(l2)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };
        let resolve = pipeline("raa-shadow.mask.resolve", "mask_resolve", &resolve_layout);
        let reproject = pipeline(
            "raa-shadow.mask.reproject",
            "mask_reproject",
            &reproject_layout,
        );
        let compose = pipeline("raa-shadow.mask.compose", "mask_compose", &compose_layout);
        let buffer = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let shadow_uniform = buffer(
            "raa-shadow.mask.shadow",
            SHADOW_GPU_SIZE as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let params = buffer(
            "raa-shadow.mask.params",
            PARAMS_SIZE,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let hist_cam = buffer(
            "raa-shadow.mask.hist-cam",
            HIST_CAM_SIZE,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("raa-shadow.mask.cmp"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let frame_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("raa-shadow.mask.frame"),
            layout: &frame_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: lit.frame_buffer().as_entire_binding(),
            }],
        });
        MaskGpu {
            resolve,
            reproject,
            compose,
            shadow_layout,
            resolve_layout,
            reproject_layout,
            compose_layout,
            frame_group,
            sampler,
            shadow_uniform,
            params,
            hist_cam,
        }
    }

    fn groups(&self, device: &wgpu::Device, key: GroupKey, t: &MaskTextures) -> MaskGroups {
        fn tex(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry {
                binding,
                resource: wgpu::BindingResource::TextureView(view),
            }
        }
        fn buf(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry {
                binding,
                resource: b.as_entire_binding(),
            }
        }
        let shadow = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("raa-shadow.mask.shadow"),
            layout: &self.shadow_layout,
            entries: &[
                tex(0, &key.map),
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                buf(2, &self.shadow_uniform),
            ],
        });
        let resolve = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("raa-shadow.mask.resolve"),
            layout: &self.resolve_layout,
            entries: &[
                tex(0, &key.depth),
                tex(1, &key.normal),
                tex(2, &key.contact),
                buf(4, &self.params),
                tex(7, &t.c),
                tex(8, &t.h),
                tex(9, &t.b),
                buf(10, &self.hist_cam),
            ],
        });
        let reproject = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("raa-shadow.mask.reproject"),
            layout: &self.reproject_layout,
            entries: &[
                tex(0, &key.depth),
                tex(1, &key.normal),
                tex(2, &key.contact),
                tex(3, &key.motion),
                buf(4, &self.params),
                tex(5, &t.h),
                tex(7, &t.c),
                tex(9, &t.b),
                buf(10, &self.hist_cam),
            ],
        });
        let compose = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("raa-shadow.mask.compose"),
            layout: &self.compose_layout,
            entries: &[
                tex(0, &key.depth),
                tex(1, &key.normal),
                tex(2, &key.contact),
                buf(4, &self.params),
                tex(6, &t.c),
                tex(9, &t.b),
            ],
        });
        MaskGroups {
            key,
            shadow,
            resolve,
            reproject,
            compose,
        }
    }
}

/// What a frame does, decided in `prepare`.
#[derive(Copy, Clone, PartialEq, Eq)]
enum Frame {
    Resolve,
    Reproject,
}

/// The owned pass `shadow.csm#mask`.
pub(crate) struct MaskPass {
    state: SharedShadow,
    lit: LitHandle,
    gpu: Option<MaskGpu>,
    textures: Option<MaskTextures>,
    groups: Option<MaskGroups>,
    /// The view the lighting held at binding 8 before the mask took it (the contact output or
    /// the dummy), the mask's contact input and what it restores.
    contact_src: Option<wgpu::TextureView>,
    /// This frame's work (`None`: the mask is off or has no inputs).
    frame: Option<Frame>,
    /// The history H holds a resolved frame.
    history: bool,
    /// Frames since the last resolve.
    since_resolve: u32,
    last_sun: Option<Vec3>,
    last_scale: u32,
}

impl MaskPass {
    pub(crate) fn new(state: SharedShadow, lit: LitHandle) -> Self {
        MaskPass {
            state,
            lit,
            gpu: None,
            textures: None,
            groups: None,
            contact_src: None,
            frame: None,
            history: false,
            since_resolve: 0,
            last_sun: None,
            last_scale: 0,
        }
    }

    /// Gives binding 8 back to the contact view and forgets the frame's work.
    fn deactivate(&mut self, lighting: &mut LightingResources) {
        self.frame = None;
        self.history = false;
        if let (Some(t), Some(src)) = (self.textures.as_ref(), self.contact_src.take())
            && lighting.slot_view(CONTACT_SLOT).as_ref() == Some(&t.b)
        {
            let _ = lighting.set_slot_view(CONTACT_SLOT, src);
        }
    }
}

impl FeaturePass for MaskPass {
    fn name(&self) -> &str {
        NAME
    }

    fn order(&self) -> u32 {
        ORDER
    }

    fn resize(&mut self, _gpu: &GpuContext, _targets: &raa_pipeline::Targets) {
        self.textures = None;
        self.groups = None;
        self.history = false;
    }

    fn release(&mut self, _gpu: &GpuContext) {
        self.textures = None;
        self.groups = None;
        self.history = false;
    }

    fn set_enabled(&mut self, enabled: bool, lighting: &mut LightingResources) {
        if !enabled {
            self.deactivate(lighting);
        }
    }

    fn invalidate_history(&mut self) {
        self.history = false;
    }

    fn prepare(&mut self, ctx: &mut PrepareCtx<'_>) -> Result<(), RaaError> {
        self.frame = None;
        let (desc, map, uniform, sun, camera) = {
            let st = self.state.try_borrow().map_err(|_| state_busy())?;
            (
                st.desc,
                st.map_view.clone(),
                st.uniform,
                st.sun_dir,
                st.view.is_some() && st.bound,
            )
        };
        let Some(map) = map.filter(|_| desc.mask && camera) else {
            self.deactivate(ctx.lighting);
            return Ok(());
        };
        let gpu = self
            .gpu
            .get_or_insert_with(|| MaskGpu::new(ctx.gpu, &self.lit));
        let device = ctx.gpu.device();
        let surface = ctx.targets.size();
        if self
            .textures
            .as_ref()
            .is_none_or(|t| t.surface != (surface.0.max(1), surface.1.max(1)) || t.scale != desc.mask_scale)
        {
            self.textures = Some(MaskTextures::new(device, surface, desc.mask_scale));
            self.groups = None;
            self.history = false;
        }
        let Some(textures) = self.textures.as_ref() else {
            return Ok(());
        };
        // Binding 8 holds the contact output (or its dummy) until the mask takes it over; any
        // other view seen there later (the contact pass bound again) is the new contact input.
        let held = ctx.lighting.slot_view(CONTACT_SLOT);
        if held.as_ref() != Some(&textures.b) {
            self.contact_src = held;
        }
        let Some(contact) = self.contact_src.clone() else {
            return Ok(());
        };
        let key = GroupKey {
            depth: ctx.targets.depth_input(ctx.resources, NAME),
            normal: ctx.targets.normal_input(ctx.resources, NAME),
            motion: ctx.targets.motion_input(ctx.resources, NAME),
            contact,
            map,
            textures: textures.b.clone(),
        };
        if self.groups.as_ref().is_none_or(|g| g.key != key) {
            self.groups = Some(gpu.groups(device, key, textures));
            // The history textures are the same, but the inputs changed: resolve afresh.
            self.history = false;
        }
        let sun_moved = self.last_sun != Some(sun);
        self.last_sun = Some(sun);
        let period = desc.mask_period.max(1);
        let resolve = !self.history
            || period == 1
            || self.since_resolve + 1 >= period
            || sun_moved
            || self.last_scale != desc.mask_scale;
        self.last_scale = desc.mask_scale;
        if resolve {
            self.since_resolve = 0;
            self.history = true;
        } else {
            self.since_resolve += 1;
        }
        self.frame = Some(if resolve {
            Frame::Resolve
        } else {
            Frame::Reproject
        });
        let queue = ctx.gpu.queue();
        queue.write_buffer(&gpu.shadow_uniform, 0, &uniform);
        let mut params = [0u8; PARAMS_SIZE as usize];
        let words = [
            textures.surface.0 as f32,
            textures.surface.1 as f32,
            textures.mask.0 as f32,
            textures.mask.1 as f32,
        ];
        for (chunk, v) in params[..16].chunks_exact_mut(4).zip(words) {
            chunk.copy_from_slice(&v.to_le_bytes());
        }
        for (chunk, v) in params[16..].chunks_exact_mut(4).zip([desc.mask_scale, 1, desc.mask_period, 0]) {
            chunk.copy_from_slice(&v.to_le_bytes());
        }
        queue.write_buffer(&gpu.params, 0, &params);
        if held_is_not(&ctx.lighting.slot_view(CONTACT_SLOT), &textures.b) {
            ctx.lighting
                .set_slot_view(CONTACT_SLOT, textures.b.clone())?;
        }
        Ok(())
    }

    fn record(&mut self, ctx: &mut RecordCtx<'_>) -> Result<(), RaaError> {
        let (Some(frame), Some(gpu), Some(textures), Some(groups)) = (
            self.frame,
            self.gpu.as_ref(),
            self.textures.as_ref(),
            self.groups.as_ref(),
        ) else {
            return Ok(());
        };
        let (mw, mh) = textures.mask;
        let (sw, sh) = textures.surface;
        {
            let mut pass = ctx
                .encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("raa-shadow.mask.lr"),
                    timestamp_writes: None,
                });
            pass.set_pipeline(match frame {
                Frame::Resolve => &gpu.resolve,
                Frame::Reproject => &gpu.reproject,
            });
            pass.set_bind_group(0, &gpu.frame_group, &[]);
            pass.set_bind_group(1, &groups.shadow, &[]);
            pass.set_bind_group(
                2,
                match frame {
                    Frame::Resolve => &groups.resolve,
                    Frame::Reproject => &groups.reproject,
                },
                &[],
            );
            pass.dispatch_workgroups(mw.div_ceil(WORKGROUP), mh.div_ceil(WORKGROUP), 1);
        }
        if textures.scale == 1 {
            return Ok(());
        }
        let mut pass = ctx
            .encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("raa-shadow.mask.compose"),
                timestamp_writes: None,
            });
        pass.set_pipeline(&gpu.compose);
        pass.set_bind_group(0, &gpu.frame_group, &[]);
        pass.set_bind_group(1, &groups.shadow, &[]);
        pass.set_bind_group(2, &groups.compose, &[]);
        pass.dispatch_workgroups(sw.div_ceil(WORKGROUP), sh.div_ceil(WORKGROUP), 1);
        Ok(())
    }
}

fn held_is_not(held: &Option<wgpu::TextureView>, mine: &wgpu::TextureView) -> bool {
    held.as_ref() != Some(mine)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_module_validates() {
        if let Err(e) = raa_shader::Composer::validate(&mask_wgsl()) {
            panic!("{}: {}", e.code, e.message);
        }
    }
}
