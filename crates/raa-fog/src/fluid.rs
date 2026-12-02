//! Bounded Eulerian gas domains. Textures and pipelines are created on first use.
use raa_core::{GpuContext, wgpu};
use raa_lit::LitHandle;
use raa_pipeline::{HDR_FORMAT, RecordCtx};

pub(crate) const LANES: usize = 148;
const UNIFORM_FLOATS: usize = 200;
pub(crate) const DEFAULT_SETTINGS: [f32; 24] = [
    1.0, 1.08, 2.8, 1.2, 0.95, 1.65, 0.7, 115.0, 13.0, 23.0, 0.42, 2.0, 1.0, 3.0, 2.0, 8.0, 2.1,
    0.26, 1.0, 3.6, 0.0, 0.0, 0.0, 0.0,
];
const CELLS: wgpu::Extent3d = wgpu::Extent3d {
    width: 128,
    height: 96,
    depth_or_array_layers: 193,
};

pub(crate) struct Fluid {
    field: [wgpu::TextureView; 2],
    step: wgpu::ComputePipeline,
    step_groups: [wgpu::BindGroup; 2],
    relax: wgpu::ComputePipeline,
    project: wgpu::ComputePipeline,
    previous_centres: [[f32; 3]; 4],
    previous_ground_box: Option<[f32; 6]>,
    draw: wgpu::RenderPipeline,
    /// The draw's group-1 layout, kept: `get_bind_group_layout` on a pipeline still compiling
    /// would build it a second time, synchronously.
    draw_private: wgpu::BindGroupLayout,
    draw_groups: Option<[wgpu::BindGroup; 2]>,
    controls: wgpu::Buffer,
    sampler: wgpu::Sampler,
    detail: wgpu::TextureView,
    index: usize,
    previous_mask: u32,
}

fn binding(binding: u32, resource: wgpu::BindingResource<'_>) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding, resource }
}

/// Tileable, filtered subcell turbulence for extinction and flame-front shading.
fn detail_volume(gpu: &GpuContext) -> wgpu::TextureView {
    let size = wgpu::Extent3d {
        width: 32,
        height: 32,
        depth_or_array_layers: 32,
    };
    let texture = gpu.device().create_texture(&wgpu::TextureDescriptor {
        label: Some("fluid.subcell-turbulence"),
        size,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        mip_level_count: 1,
        sample_count: 1,
        view_formats: &[],
    });
    let mut seed = 0x1b37e053u32;
    let mut data = vec![0u8; 32 * 32 * 32 * 4];
    for byte in &mut data {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        *byte = (seed >> 24) as u8;
    }
    gpu.queue().write_texture(
        texture.as_image_copy(),
        &data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(128),
            rows_per_image: Some(32),
        },
        size,
    );
    texture.create_view(&Default::default())
}

fn volume_shader() -> String {
    let frame = raa_shader::PRELUDE_WGSL
        .split("struct SurfaceMaterialGpu")
        .next()
        .expect("frame prelude");
    format!(
        "{frame}\n@group(0) @binding(0) var<uniform> raa_frame: FrameGpu;\n{}\n{}",
        include_str!("wgsl/fluid_draw.wgsl"),
        include_str!("wgsl/fluid_bounds.wgsl")
    )
}

impl Fluid {
    pub(crate) fn new(gpu: &GpuContext, lit: &LitHandle) -> Self {
        let device = gpu.device();
        let field = std::array::from_fn(|_| {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("fluid.velocity-heat-density-pressure"),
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
        let controls = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fluid.sources"),
            size: (UNIFORM_FLOATS * 4) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            // The solver clamps each atlas domain to texel centres; the detail volume tiles.
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fluid.advection"),
            source: wgpu::ShaderSource::Wgsl(include_str!("wgsl/fluid_step.wgsl").into()),
        });
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pyro.fields"),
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
            label: Some("pyro.fields"),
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
        let step_groups = std::array::from_fn(|i| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("fluid.step"),
                layout: &layout,
                entries: &[
                    binding(0, controls.as_entire_binding()),
                    binding(1, wgpu::BindingResource::TextureView(&field[i])),
                    binding(2, wgpu::BindingResource::Sampler(&sampler)),
                    binding(3, wgpu::BindingResource::TextureView(&field[1 - i])),
                ],
            })
        });
        let draw_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fluid.volume"),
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
        let detail = detail_volume(gpu);
        let draw_private = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid.volume"),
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
                    4,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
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
            label: Some("fluid.volume"),
            bind_group_layouts: &[Some(&lit.frame_layout()), Some(&draw_private)],
            immediate_size: 0,
        });
        let draw = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("fluid.volume"),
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
            field,
            step,
            step_groups,
            relax,
            project,
            previous_centres: [[0.0; 3]; 4],
            previous_ground_box: None,
            draw,
            draw_private,
            draw_groups: None,
            controls,
            sampler,
            detail,
            index: 0,
            previous_mask: 0,
        }
    }

    pub(crate) fn resize(&mut self) {
        self.draw_groups = None;
    }
    pub(crate) fn record(
        &mut self,
        ctx: &mut RecordCtx<'_>,
        lit: &LitHandle,
        sources: &[f32; LANES],
        settings: &[f32; 24],
        wake: &[f32; 8],
        dt: f32,
    ) {
        let groups = self.draw_groups.get_or_insert_with(|| {
            std::array::from_fn(|i| {
                ctx.gpu
                    .device()
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("fluid.volume"),
                        layout: &self.draw_private,
                        entries: &[
                            binding(0, self.controls.as_entire_binding()),
                            binding(1, wgpu::BindingResource::TextureView(&self.field[i])),
                            binding(2, wgpu::BindingResource::Sampler(&self.sampler)),
                            binding(3, wgpu::BindingResource::TextureView(ctx.targets.depth())),
                            binding(4, wgpu::BindingResource::TextureView(&self.detail)),
                        ],
                    })
            })
        });
        let roots = &sources[..20];
        let mask = roots
            .chunks_exact(4)
            .enumerate()
            .fold(0u32, |mask, (i, s)| mask | (u32::from(s[3] > 0.0) << i));
        let mut reset = mask & !self.previous_mask;
        let ground_box = (settings[23] == 1.0).then(|| {
            [
                roots[0],
                roots[1],
                roots[2],
                settings[20],
                settings[21],
                settings[22],
            ]
        });
        if ground_box != self.previous_ground_box {
            reset |= mask & 1;
            self.previous_ground_box = ground_box;
        }
        let mut words = [0.0f32; UNIFORM_FLOATS];
        words[..20].copy_from_slice(roots);
        words[20] = dt;
        words[21] = ctx.time_s;
        words[24..152].copy_from_slice(&sources[20..]);
        for (i, src) in roots[4..].chunks_exact(4).enumerate() {
            let centre = &mut self.previous_centres[i];
            let mut dist_sq = 0.0;
            for axis in 0..3 {
                let shift = src[axis] - centre[axis];
                words[152 + i * 4 + axis] = shift;
                dist_sq += shift * shift;
                centre[axis] = src[axis];
            }
            if dist_sq > 2.25 {
                reset |= 1 << (i + 1);
            }
        }
        words[22] = reset as f32;
        words[168..188].copy_from_slice(&settings[..20]);
        words[188..196].copy_from_slice(wake);
        words[196..200].copy_from_slice(&settings[20..]);
        self.previous_mask = mask;
        let mut bytes = [0u8; UNIFORM_FLOATS * 4];
        for (out, v) in bytes.chunks_exact_mut(4).zip(words) {
            out.copy_from_slice(&v.to_le_bytes());
        }
        ctx.gpu.queue().write_buffer(&self.controls, 0, &bytes);
        let mut pass = ctx
            .encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fluid.step"),
                timestamp_writes: None,
            });
        pass.set_pipeline(&self.step);
        pass.set_bind_group(0, &self.step_groups[self.index], &[]);
        let slots = roots.chunks_exact(4).rposition(|s| s[3] > 0.0).unwrap_or(0) as u32;
        let depth = (1 + slots * 48).div_ceil(4);
        pass.dispatch_workgroups(16, if slots == 0 { 16 } else { 24 }, depth);
        let iterations = settings[11] as u32;
        let rows = if slots == 0 { 16 } else { 24 };
        // Advection wrote to the opposite field. Each Jacobi dispatch updates pressure
        // only; the last dispatch subtracts the gradient of the Nth (not N−1th) pressure.
        let mut current = 1 - self.index;
        for _ in 0..iterations {
            pass.set_pipeline(&self.relax);
            pass.set_bind_group(0, &self.step_groups[current], &[]);
            pass.dispatch_workgroups(16, rows, depth);
            current = 1 - current;
        }
        if iterations > 0 {
            pass.set_pipeline(&self.project);
            pass.set_bind_group(0, &self.step_groups[current], &[]);
            pass.dispatch_workgroups(16, rows, depth);
            current = 1 - current;
        }
        drop(pass);
        self.index = current;
        let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("fluid.depth-clipped-volume"),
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
    fn fluid_compute_and_depth_composite_pass_webgpu_validation() {
        for source in [
            include_str!("wgsl/fluid_step.wgsl"),
            &super::volume_shader(),
        ] {
            raa_shader::Composer::validate(source).expect("valid fluid shader");
        }
    }
}
