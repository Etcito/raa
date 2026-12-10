//! The post chain of the baseline path (S52, WebGL2 graph nodes `gl.bloom`, `gl.grade`, `gl.fxaa`): when a
//! configuration holds any of them, the forward pass draws into an LDR target in the surface format (the tone mapping
//! stays inline: display-referred post, PS3-style) and fragment passes follow: bloom (bright pass + 13-tap downsamples
//! at half resolution and below, tent upsamples added back), a composite pass (bloom added, grade, vignette) and FXAA
//! 3.11 last. The last pass writes the backbuffer at its size, so it also does the render-scale upscale. Without these
//! nodes the chain does not exist (the forward pass keeps its direct path, zero extra cost).

use crate::config::{BaselineConfig, FxaaQuality};
use crate::shader;

/// One pass's uniform record (five vec4).
const POST_BYTES: u64 = 80;
/// The bloom chain holds display values in 8 bits (every WebGL2 device renders to it).
const BLOOM_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Bright,
    Down,
    Up,
    Composite,
    Fxaa,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Out {
    Bloom(usize),
    Ping,
    Backbuffer,
}

struct Pass {
    kind: Kind,
    out: Out,
    group: wgpu::BindGroup,
    /// Texel size of the pass's source.
    src_texel: [f32; 2],
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Key {
    internal: (u32, u32),
    surface: (u32, u32),
    levels: u32,
    composite: bool,
    fxaa: bool,
}

struct Targets {
    key: Key,
    ldr: wgpu::TextureView,
    ping: Option<wgpu::TextureView>,
    bloom: Vec<wgpu::TextureView>,
    passes: Vec<Pass>,
}

/// The post chain: pipelines, its uniform slots and the targets of the current sizes.
pub(crate) struct PostChain {
    surface_format: wgpu::TextureFormat,
    layout: wgpu::BindGroupLayout,
    ubo: wgpu::Buffer,
    stride: u64,
    slots: u64,
    sampler: wgpu::Sampler,
    dummy: wgpu::TextureView,
    bright: wgpu::RenderPipeline,
    down: wgpu::RenderPipeline,
    up: wgpu::RenderPipeline,
    composite: wgpu::RenderPipeline,
    fxaa: wgpu::RenderPipeline,
    targets: Option<Targets>,
}

fn texture(
    device: &wgpu::Device,
    label: &str,
    size: (u32, u32),
    format: wgpu::TextureFormat,
) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: size.0.max(1),
                height: size.1.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

/// Bloom levels for an image of `size`: the requested count (2..=5), fewer when the smallest level would be under 2 px.
fn bloom_levels(requested: u32, size: (u32, u32)) -> u32 {
    let mut levels = requested.clamp(2, 5);
    while levels > 1 && (size.0.min(size.1) >> levels) < 2 {
        levels -= 1;
    }
    levels
}

fn level_size(size: (u32, u32), level: usize) -> (u32, u32) {
    (
        (size.0 >> (level + 1)).max(1),
        (size.1 >> (level + 1)).max(1),
    )
}

impl PostChain {
    pub(crate) fn new(
        device: &wgpu::Device,
        surface_format: wgpu::TextureFormat,
    ) -> Result<PostChain, String> {
        let src = shader::post_module();
        shader::validate(&src)?;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("raa.baseline.post"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let tex = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("raa.baseline.post"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(POST_BYTES),
                    },
                    count: None,
                },
                tex(1),
                tex(2),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("raa.baseline.post"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let additive = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent::REPLACE,
        };
        let pipeline = |entry: &str, format, blend| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_post"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let align = u64::from(device.limits().min_uniform_buffer_offset_alignment).max(16);
        let stride = POST_BYTES.div_ceil(align) * align;
        let slots = 16;
        Ok(PostChain {
            surface_format,
            ubo: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("raa.baseline.post"),
                size: stride * slots,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            stride,
            slots,
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("raa.baseline.post"),
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            dummy: texture(device, "raa.baseline.post.placeholder", (1, 1), BLOOM_FORMAT),
            bright: pipeline("fs_bloom_bright", BLOOM_FORMAT, None),
            down: pipeline("fs_bloom_down", BLOOM_FORMAT, None),
            up: pipeline("fs_bloom_up", BLOOM_FORMAT, Some(additive)),
            composite: pipeline("fs_composite", surface_format, None),
            fxaa: pipeline("fs_fxaa", surface_format, None),
            layout,
            targets: None,
        })
    }

    /// (Re)creates the targets and passes for an `internal` forward image shown at `surface`.
    pub(crate) fn ensure(
        &mut self,
        device: &wgpu::Device,
        internal: (u32, u32),
        surface: (u32, u32),
        cfg: &BaselineConfig,
    ) {
        let key = Key {
            internal,
            surface,
            levels: cfg.bloom.map_or(0, |b| bloom_levels(b.levels, internal)),
            composite: cfg.bloom.is_some() || cfg.grade.is_some(),
            fxaa: cfg.fxaa.is_some(),
        };
        if self.targets.as_ref().is_some_and(|t| t.key == key) {
            return;
        }
        let ldr = texture(device, "raa.baseline.post.ldr", internal, self.surface_format);
        let ping = (key.composite && key.fxaa)
            .then(|| texture(device, "raa.baseline.post.ping", internal, self.surface_format));
        let bloom: Vec<wgpu::TextureView> = (0..key.levels as usize)
            .map(|i| texture(device, "raa.baseline.post.bloom", level_size(internal, i), BLOOM_FORMAT))
            .collect();
        let group = |src: &wgpu::TextureView, aux: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("raa.baseline.post"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &self.ubo,
                            offset: 0,
                            size: wgpu::BufferSize::new(POST_BYTES),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(src),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(aux),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                ],
            })
        };
        let texel = |s: (u32, u32)| [1.0 / s.0.max(1) as f32, 1.0 / s.1.max(1) as f32];
        let mut passes = Vec::new();
        let n = bloom.len();
        if n > 0 {
            passes.push(Pass {
                kind: Kind::Bright,
                out: Out::Bloom(0),
                group: group(&ldr, &self.dummy),
                src_texel: texel(internal),
            });
            for i in 1..n {
                passes.push(Pass {
                    kind: Kind::Down,
                    out: Out::Bloom(i),
                    group: group(&bloom[i - 1], &self.dummy),
                    src_texel: texel(level_size(internal, i - 1)),
                });
            }
            for i in (0..n - 1).rev() {
                passes.push(Pass {
                    kind: Kind::Up,
                    out: Out::Bloom(i),
                    group: group(&bloom[i + 1], &self.dummy),
                    src_texel: texel(level_size(internal, i + 1)),
                });
            }
        }
        if key.composite {
            passes.push(Pass {
                kind: Kind::Composite,
                out: if key.fxaa { Out::Ping } else { Out::Backbuffer },
                group: group(&ldr, bloom.first().unwrap_or(&self.dummy)),
                src_texel: texel(internal),
            });
        }
        if key.fxaa {
            passes.push(Pass {
                kind: Kind::Fxaa,
                out: Out::Backbuffer,
                group: group(ping.as_ref().unwrap_or(&ldr), &self.dummy),
                src_texel: texel(internal),
            });
        }
        if passes.len() as u64 > self.slots {
            self.slots = (passes.len() as u64).next_power_of_two();
            self.ubo = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("raa.baseline.post"),
                size: self.stride * self.slots,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            // The groups bind the old buffer: build them again on the next call.
            self.targets = None;
            return self.ensure(device, internal, surface, cfg);
        }
        self.targets = Some(Targets {
            key,
            ldr,
            ping,
            bloom,
            passes,
        });
    }

    /// The target the forward pass draws into.
    pub(crate) fn ldr(&self) -> Option<&wgpu::TextureView> {
        self.targets.as_ref().map(|t| &t.ldr)
    }

    /// (passes, bloom levels) of the current chain.
    pub(crate) fn counts(&self) -> (u32, u32) {
        self.targets
            .as_ref()
            .map_or((0, 0), |t| (t.passes.len() as u32, t.key.levels))
    }

    /// Writes every pass's uniform record for `cfg` (`dither`: the tone mapping's; `srgb`: the surface format encodes).
    pub(crate) fn write_params(
        &mut self,
        queue: &wgpu::Queue,
        cfg: &BaselineConfig,
        dither: bool,
        srgb: bool,
        surface: (u32, u32),
    ) {
        let Some(t) = &self.targets else { return };
        let bloom = cfg.bloom.unwrap_or_default();
        let grade = cfg.grade.unwrap_or_default();
        let fxaa = cfg.fxaa.unwrap_or_default();
        let mut base = 0u32;
        if cfg.bloom.is_some() && t.key.levels > 0 {
            base |= 1;
        }
        if cfg.grade.is_some() {
            base |= 2;
        }
        if dither {
            base |= 4;
        }
        if srgb {
            base |= 8;
        }
        let (edge, edge_min) = match fxaa.quality {
            FxaaQuality::High => (0.125, 0.0625),
            FxaaQuality::Low => (0.166, 0.0833),
        };
        let aspect = surface.0.max(1) as f32 / surface.1.max(1) as f32;
        let mut bytes = vec![0u8; (self.stride as usize) * t.passes.len()];
        for (i, p) in t.passes.iter().enumerate() {
            let flags = base | if p.out == Out::Backbuffer { 16 } else { 0 };
            let threshold = bloom.threshold.max(0.0);
            let values = [
                p.src_texel[0],
                p.src_texel[1],
                threshold,
                (threshold * 0.5).max(1e-3),
                bloom.intensity / t.key.levels.max(1) as f32,
                bloom.radius.max(0.0),
                flags as f32,
                fxaa.subpixel.clamp(0.0, 1.0),
                grade.saturation,
                grade.contrast,
                grade.lift,
                grade.vignette.clamp(0.0, 1.0),
                grade.gain[0],
                grade.gain[1],
                grade.gain[2],
                grade.vignette_radius.clamp(0.0, 1.0),
                edge,
                edge_min,
                if fxaa.quality == FxaaQuality::High {
                    1.0
                } else {
                    0.0
                },
                aspect,
            ];
            let at = i * self.stride as usize;
            for (k, v) in values.iter().enumerate() {
                bytes[at + k * 4..at + k * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        queue.write_buffer(&self.ubo, 0, &bytes);
    }

    /// Records the chain after the forward pass; the last pass writes `backbuffer`.
    pub(crate) fn record(&self, encoder: &mut wgpu::CommandEncoder, backbuffer: &wgpu::TextureView) {
        let Some(t) = &self.targets else { return };
        for (i, p) in t.passes.iter().enumerate() {
            let view = match p.out {
                Out::Bloom(level) => &t.bloom[level],
                Out::Ping => t.ping.as_ref().unwrap_or(&t.ldr),
                Out::Backbuffer => backbuffer,
            };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(match p.kind {
                    Kind::Bright => "raa.baseline.bloom_bright",
                    Kind::Down => "raa.baseline.bloom_down",
                    Kind::Up => "raa.baseline.bloom_up",
                    Kind::Composite => "raa.baseline.composite",
                    Kind::Fxaa => "raa.baseline.fxaa",
                }),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: if p.kind == Kind::Up {
                            wgpu::LoadOp::Load
                        } else {
                            wgpu::LoadOp::Clear(wgpu::Color::BLACK)
                        },
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(match p.kind {
                Kind::Bright => &self.bright,
                Kind::Down => &self.down,
                Kind::Up => &self.up,
                Kind::Composite => &self.composite,
                Kind::Fxaa => &self.fxaa,
            });
            pass.set_bind_group(0, Some(&p.group), &[(i as u64 * self.stride) as u32]);
            pass.draw(0..3, 0..1);
        }
    }
}
