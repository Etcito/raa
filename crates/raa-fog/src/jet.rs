//! Directional gas jet for a weapon flame. It reuses the bounded Eulerian
//! transport of `fluid.rs` (semi-Lagrangian advection, pressure projection and
//! a depth-clipped volume pass) but keeps its own oriented local domain: +z is
//! the nozzle direction. The 3D fields are allocated on the first active frame
//! (a load-time warm-up burst) and then kept: an idle jet only arms the reset of
//! its next burst, so nothing is created on the GPU while a Play runs.
use raa_core::{GpuContext, wgpu};
use raa_lit::LitHandle;
use raa_pipeline::{HDR_FORMAT, RecordCtx};

const CELLS: wgpu::Extent3d = wgpu::Extent3d {
    width: 96,
    height: 48,
    depth_or_array_layers: 80,
};
const UNIFORM_FLOATS: usize = 24;
const PRESSURE_STEPS: usize = 4;

pub(crate) struct Jet {
    field: Option<[wgpu::TextureView; 2]>,
    step: wgpu::ComputePipeline,
    step_groups: Option<[wgpu::BindGroup; 2]>,
    step_layout: wgpu::BindGroupLayout,
    relax: wgpu::ComputePipeline,
    project: wgpu::ComputePipeline,
    draw: wgpu::RenderPipeline,
    /// The draw's group-1 layout, kept: `get_bind_group_layout` on a pipeline still compiling
    /// would build it a second time, synchronously.
    draw_private: wgpu::BindGroupLayout,
    draw_groups: Option<[wgpu::BindGroup; 2]>,
    controls: wgpu::Buffer,
    sampler: wgpu::Sampler,
    index: usize,
    started: bool,
}

fn binding(binding: u32, resource: wgpu::BindingResource<'_>) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding, resource }
}

fn volume_shader() -> String {
    let frame = raa_shader::PRELUDE_WGSL
        .split("struct SurfaceMaterialGpu")
        .next()
        .expect("frame prelude");
    format!(
        "{frame}\n@group(0) @binding(0) var<uniform> raa_frame: FrameGpu;\n{}\n{}",
        include_str!("wgsl/jet_draw.wgsl"),
        include_str!("wgsl/jet_bounds.wgsl")
    )
}

impl Jet {
    pub(crate) fn new(gpu: &GpuContext, lit: &LitHandle) -> Self {
        let device = gpu.device();
        let controls = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("jet.controls"),
            size: (UNIFORM_FLOATS * 4) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("jet.advection"),
            source: wgpu::ShaderSource::Wgsl(include_str!("wgsl/jet_step.wgsl").into()),
        });
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("jet.fields"),
            entries: &[
                entry(
                    0,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                ),
                entry(
                    1,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                ),
                entry(
                    2,
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                ),
                entry(
                    3,
                    wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D3,
                    },
                ),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("jet.fields"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |name: &'static str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let step = pipeline("step");
        let relax = pipeline("relax");
        let project = pipeline("project");
        let draw_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("jet.volume"),
            source: wgpu::ShaderSource::Wgsl(volume_shader().into()),
        });
        let fragment = wgpu::ShaderStages::FRAGMENT;
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: if binding == 0 {
                wgpu::ShaderStages::VERTEX_FRAGMENT
            } else {
                fragment
            },
            ty,
            count: None,
        };
        let draw_private = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("jet.volume"),
            entries: &[
                entry(
                    0,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                ),
                entry(
                    1,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                ),
                entry(
                    2,
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                ),
                entry(
                    3,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                ),
            ],
        });
        let draw_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("jet.volume"),
            bind_group_layouts: &[Some(&lit.frame_layout()), Some(&draw_private)],
            immediate_size: 0,
        });
        let draw = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("jet.volume"),
            layout: Some(&draw_layout),
            vertex: wgpu::VertexState {
                module: &draw_module,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &draw_module,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::COLOR,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        Self {
            field: None,
            step,
            step_groups: None,
            step_layout: layout,
            relax,
            project,
            draw,
            draw_private,
            draw_groups: None,
            controls,
            sampler,
            index: 0,
            started: false,
        }
    }

    /// Keeps the compiled pipelines and the 3D fields across bursts; creates the
    /// fields and their step bind groups once, on the first active frame.
    fn ensure_fields(&mut self, gpu: &GpuContext) {
        if self.field.is_some() {
            return;
        }
        let device = gpu.device();
        let field = std::array::from_fn(|_| {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("jet.velocity-heat-density-pressure"),
                size: CELLS,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
                view_formats: &[],
            });
            texture.create_view(&Default::default())
        });
        let step_groups = std::array::from_fn(|i| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("jet.step"),
                layout: &self.step_layout,
                entries: &[
                    binding(0, self.controls.as_entire_binding()),
                    binding(1, wgpu::BindingResource::TextureView(&field[i])),
                    binding(2, wgpu::BindingResource::Sampler(&self.sampler)),
                    binding(3, wgpu::BindingResource::TextureView(&field[1 - i])),
                ],
            })
        });
        self.field = Some(field);
        self.step_groups = Some(step_groups);
        self.draw_groups = None;
        self.index = 0;
        self.started = false;
    }

    /// The weapon stopped streaming: keeps the fields and bind groups and arms the
    /// reset (the first step of a burst reads zeros, so stale cells are never seen).
    pub(crate) fn idle(&mut self) {
        self.started = false;
    }

    pub(crate) fn resize(&mut self) {
        self.draw_groups = None;
    }

    pub(crate) fn record(
        &mut self,
        ctx: &mut RecordCtx<'_>,
        lit: &LitHandle,
        values: &[f32; 11],
        dt: f32,
    ) {
        let strength = values[3].clamp(0.0, 4.0);
        let display = values[10].clamp(0.0, 1.0);
        if strength <= 0.0 && display <= 0.0 {
            return;
        }
        self.ensure_fields(ctx.gpu);
        let mut forward = [values[4], values[5], values[6]];
        let direction_length =
            (forward[0] * forward[0] + forward[1] * forward[1] + forward[2] * forward[2]).sqrt();
        if !(direction_length > 1e-6) {
            return;
        }
        for axis in &mut forward {
            *axis /= direction_length;
        }
        let length = values[7].clamp(0.3, 8.0);
        let half_width = values[8].clamp(0.02, 2.0);
        let seed = values[9].max(0.0);
        let world_up = [0.0f32, 1.0, 0.0];
        let mut right = [
            forward[1] * world_up[2] - forward[2] * world_up[1],
            forward[2] * world_up[0] - forward[0] * world_up[2],
            forward[0] * world_up[1] - forward[1] * world_up[0],
        ];
        let mut right_length =
            (right[0] * right[0] + right[1] * right[1] + right[2] * right[2]).sqrt();
        if right_length < 1e-4 {
            right = [
                forward[1] * 0.0 - forward[2] * 0.0,
                forward[2] * 1.0 - forward[0] * 0.0,
                forward[0] * 0.0 - forward[1] * 1.0,
            ];
            right_length = (right[0] * right[0] + right[1] * right[1] + right[2] * right[2]).sqrt();
        }
        for axis in &mut right {
            *axis /= right_length.max(1e-6);
        }
        let up = [
            right[1] * forward[2] - right[2] * forward[1],
            right[2] * forward[0] - right[0] * forward[2],
            right[0] * forward[1] - right[1] * forward[0],
        ];
        let local_up = [
            world_up[0] * right[0] + world_up[1] * right[1] + world_up[2] * right[2],
            world_up[0] * up[0] + world_up[1] * up[1] + world_up[2] * up[2],
            world_up[0] * forward[0] + world_up[1] * forward[1] + world_up[2] * forward[2],
        ];
        let mut words = [0.0f32; UNIFORM_FLOATS];
        words[0..3].copy_from_slice(&values[0..3]);
        words[3] = strength;
        words[4..7].copy_from_slice(&forward);
        words[7] = length;
        words[8..11].copy_from_slice(&right);
        words[11] = half_width;
        words[12..15].copy_from_slice(&up);
        words[15] = seed;
        words[16] = dt;
        words[17] = ctx.time_s;
        words[18] = if self.started { 0.0 } else { 1.0 };
        words[19] = display;
        words[20..23].copy_from_slice(&local_up);
        self.started = true;
        let mut bytes = [0u8; UNIFORM_FLOATS * 4];
        for (out, value) in bytes.chunks_exact_mut(4).zip(words) {
            out.copy_from_slice(&value.to_le_bytes());
        }
        ctx.gpu.queue().write_buffer(&self.controls, 0, &bytes);

        let field = self.field.as_ref().expect("jet fields were just created");
        let step_groups = self
            .step_groups
            .as_ref()
            .expect("jet step groups were just created");
        let mut pass = ctx
            .encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("jet.step"),
                timestamp_writes: None,
            });
        pass.set_pipeline(&self.step);
        pass.set_bind_group(0, &step_groups[self.index], &[]);
        pass.dispatch_workgroups(12, 12, 20);
        let mut current = 1 - self.index;
        for _ in 0..PRESSURE_STEPS {
            pass.set_pipeline(&self.relax);
            pass.set_bind_group(0, &step_groups[current], &[]);
            pass.dispatch_workgroups(12, 12, 20);
            current = 1 - current;
        }
        pass.set_pipeline(&self.project);
        pass.set_bind_group(0, &step_groups[current], &[]);
        pass.dispatch_workgroups(12, 12, 20);
        current = 1 - current;
        drop(pass);
        self.index = current;

        let groups = self.draw_groups.get_or_insert_with(|| {
            std::array::from_fn(|i| {
                ctx.gpu
                    .device()
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("jet.volume"),
                        layout: &self.draw_private,
                        entries: &[
                            binding(0, self.controls.as_entire_binding()),
                            binding(1, wgpu::BindingResource::TextureView(&field[i])),
                            binding(2, wgpu::BindingResource::Sampler(&self.sampler)),
                            binding(3, wgpu::BindingResource::TextureView(ctx.targets.depth())),
                        ],
                    })
            })
        });
        let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("jet.depth-clipped-volume"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: ctx.targets.hdr().dst(),
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.draw);
        pass.set_bind_group(0, &lit.frame_bind_group(), &[]);
        pass.set_bind_group(1, &groups[self.index], &[]);
        pass.draw(0..6, 0..1);
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn jet_compute_and_depth_composite_pass_webgpu_validation() {
        for source in [include_str!("wgsl/jet_step.wgsl"), &super::volume_shader()] {
            raa_shader::Composer::validate(source).expect("valid jet shader");
        }
    }
}
