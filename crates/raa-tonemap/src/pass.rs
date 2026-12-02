//! The `tonemap` feature pass (S12, order 200, required): a fullscreen triangle that reads
//! the HDR chain's source, the depth target and the env uniform and writes the backbuffer.

use std::collections::HashMap;

use raa_core::{GpuContext, RaaError, UniformCache};
use raa_pipeline::{FeaturePass, Pipeline, PrepareCtx, RecordCtx, Targets};

use crate::{SourceCapture, ToneMapping, TonemapControl, TonemapSource};

/// WGSL of the display transform (vertex `vs_main`, fragment `fs_main`; group 0: params,
/// hdr source, depth, EnvGpu).
pub const TONEMAP_WGSL: &str = include_str!("tonemap.wgsl");

/// Name of the pass in the pipeline (S12).
pub const TONEMAP_NAME: &str = "tonemap";
/// Default order of the pass (S12): after every other pass.
pub const TONEMAP_ORDER: u32 = 200;

/// Size in bytes of the pass's own uniform: `exposure: vec4<f32>` and `flags: vec4<u32>`.
const PARAMS_SIZE: usize = 32;
/// Size in bytes of the S10 `EnvGpu` uniform.
const ENV_SIZE: u64 = 256;

/// The bind group of the last frame with the textures it was built for.
struct Bound {
    hdr: wgpu::Texture,
    depth: wgpu::TextureView,
    group: wgpu::BindGroup,
}

/// Fullscreen tone mapping pass; created with its [`TonemapControl`] by [`TonemapPass::new`].
pub struct TonemapPass {
    control: TonemapControl,
    surface_is_srgb: bool,
    module: wgpu::ShaderModule,
    layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    params: wgpu::Buffer,
    env: wgpu::Buffer,
    /// What was last written to `params` and `env` (this pass is their only writer): unchanged frames skip the writes.
    params_written: UniformCache,
    env_written: UniformCache,
    /// One render pipeline per backbuffer format.
    pipelines: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    bound: Option<Bound>,
}

fn params_bytes(
    settings: &ToneMapping,
    surface_is_srgb: bool,
    output_size: (u32, u32),
) -> [u8; PARAMS_SIZE] {
    let mut out = [0u8; PARAMS_SIZE];
    let words = [
        settings.exposure_scale().to_bits(),
        settings.exposure_ev.to_bits(),
        (output_size.0 as f32).to_bits(),
        (output_size.1 as f32).to_bits(),
        settings.mapper.gpu_index(),
        settings.look.gpu_index(),
        u32::from(settings.dither),
        u32::from(surface_is_srgb),
    ];
    for (chunk, word) in out.as_chunks_mut::<4>().0.iter_mut().zip(words) {
        chunk.copy_from_slice(&word.to_le_bytes());
    }
    out
}

fn layout_entry(binding: u32, ty: wgpu::BindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty,
        count: None,
    }
}

fn uniform(min_size: u64) -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Uniform,
        has_dynamic_offset: false,
        min_binding_size: wgpu::BufferSize::new(min_size),
    }
}

impl TonemapPass {
    /// Builds the pass for `pipeline`'s surface and returns it with the control that edits its
    /// settings (TONEMAP_DEFAULT until set). The caller adds the pass to the pipeline.
    pub fn new(gpu: &GpuContext, pipeline: &Pipeline) -> (TonemapPass, TonemapControl) {
        let device = gpu.device();
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("raa.tonemap.wgsl"),
            source: wgpu::ShaderSource::Wgsl(TONEMAP_WGSL.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("raa.tonemap.layout"),
            entries: &[
                layout_entry(0, uniform(PARAMS_SIZE as u64)),
                layout_entry(
                    1,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                ),
                layout_entry(
                    2,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                ),
                layout_entry(3, uniform(ENV_SIZE)),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("raa.tonemap.pipeline_layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let buffer = |label, size| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let control = TonemapControl::default();
        let mut pass = TonemapPass {
            control: control.clone(),
            surface_is_srgb: pipeline.surface_is_srgb(),
            module,
            layout,
            pipeline_layout,
            params: buffer("raa.tonemap.params", PARAMS_SIZE as u64),
            env: buffer("raa.tonemap.env", ENV_SIZE),
            params_written: UniformCache::new(),
            env_written: UniformCache::new(),
            pipelines: HashMap::new(),
            bound: None,
        };
        pass.ensure_pipeline(gpu, pipeline.surface_format());
        (pass, control)
    }

    fn ensure_pipeline(&mut self, gpu: &GpuContext, format: wgpu::TextureFormat) {
        if self.pipelines.contains_key(&format) {
            return;
        }
        let pipeline = gpu
            .device()
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("raa.tonemap.pipeline"),
                layout: Some(&self.pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &self.module,
                    entry_point: Some("vs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &self.module,
                    entry_point: Some("fs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            });
        self.pipelines.insert(format, pipeline);
    }

    fn ensure_bind_group(
        &mut self,
        gpu: &GpuContext,
        hdr: &wgpu::TextureView,
        depth: wgpu::TextureView,
    ) {
        let hdr_texture = hdr.texture();
        if let Some(bound) = &self.bound
            && bound.hdr == *hdr_texture
            && bound.depth == depth
        {
            return;
        }
        let group = gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("raa.tonemap.bind_group"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(hdr),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&depth),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.env.as_entire_binding(),
                },
            ],
        });
        self.bound = Some(Bound {
            hdr: hdr_texture.clone(),
            depth,
            group,
        });
    }
}

impl TonemapPass {
    /// Apply the existing display transform to presentation-only HDR and target depth.
    pub fn record_external(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        hdr: &wgpu::TextureView,
        depth: wgpu::TextureView,
        env: &raa_pipeline::EnvGpu,
        output: &wgpu::TextureView,
    ) {
        let size = output.texture().size();
        let format = output.texture().format();
        self.env_written
            .write(gpu.queue(), &self.env, 0, &env.to_bytes());
        self.params_written.write(
            gpu.queue(),
            &self.params,
            0,
            &params_bytes(
                &self.control.get(),
                format.is_srgb(),
                (size.width, size.height),
            ),
        );
        self.ensure_pipeline(gpu, format);
        self.ensure_bind_group(gpu, hdr, depth);
        draw(
            encoder,
            output,
            &self.pipelines[&format],
            self.bound.as_ref().expect("tonemap binding"),
        );
    }
}

fn draw(
    encoder: &mut wgpu::CommandEncoder,
    output: &wgpu::TextureView,
    pipeline: &wgpu::RenderPipeline,
    bound: &Bound,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("raa.tonemap"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: output,
            resolve_target: None,
            depth_slice: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, &bound.group, &[]);
    pass.draw(0..3, 0..1);
}

fn capture_source(ctx: &mut RecordCtx<'_>, bound: &Bound) -> Option<TonemapSource> {
    use wgpu::{TextureFormat as F, TextureUsages as U};
    let depth = bound.depth.texture();
    let size = ctx.backbuffer.texture().size();
    for (texture, format) in [(&bound.hdr, F::Rgba16Float), (depth, F::Depth32Float)] {
        if texture.size() != size
            || texture.dimension() != wgpu::TextureDimension::D2
            || texture.format() != format
            || texture.sample_count() != 1
            || texture.mip_level_count() != 1
            || !texture.usage().contains(U::COPY_SRC)
        {
            return None;
        }
    }
    let mut copy = |source: &wgpu::Texture, label| {
        let texture = ctx.gpu.device().create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: source.format(),
            usage: U::COPY_DST | U::TEXTURE_BINDING,
            view_formats: &[],
        });
        ctx.encoder
            .copy_texture_to_texture(source.as_image_copy(), texture.as_image_copy(), size);
        texture
    };
    Some(TonemapSource {
        hdr: copy(&bound.hdr, "raa prediction real HDR"),
        depth: copy(depth, "raa prediction real depth"),
    })
}

impl FeaturePass for TonemapPass {
    fn name(&self) -> &str {
        TONEMAP_NAME
    }

    fn order(&self) -> u32 {
        TONEMAP_ORDER
    }

    fn required(&self) -> bool {
        true
    }

    fn resize(&mut self, _gpu: &GpuContext, _targets: &Targets) {
        self.bound = None;
    }

    fn prepare(&mut self, ctx: &mut PrepareCtx<'_>) -> Result<(), RaaError> {
        self.env_written.write(
            ctx.gpu.queue(),
            &self.env,
            0,
            &ctx.lighting.env().to_bytes(),
        );
        Ok(())
    }

    fn record(&mut self, ctx: &mut RecordCtx<'_>) -> Result<(), RaaError> {
        let output = ctx.backbuffer.texture();
        let settings = self.control.get();
        self.params_written.write(
            ctx.gpu.queue(),
            &self.params,
            0,
            &params_bytes(
                &settings,
                self.surface_is_srgb,
                (output.width(), output.height()),
            ),
        );
        self.ensure_pipeline(ctx.gpu, ctx.backbuffer_format);
        self.ensure_bind_group(
            ctx.gpu,
            ctx.targets.hdr().src(),
            ctx.targets.depth_input(ctx.resources, TONEMAP_NAME),
        );
        let (Some(pipeline), Some(bound)) = (
            self.pipelines.get(&ctx.backbuffer_format),
            self.bound.as_ref(),
        ) else {
            return Err(RaaError::Resource(
                "tonemap: pipeline or bind group missing at record".to_owned(),
            ));
        };
        let requested = matches!(*self.control.source.borrow(), SourceCapture::Requested);
        if requested && let Some(source) = capture_source(ctx, bound) {
            *self.control.source.borrow_mut() = SourceCapture::Recorded(source);
        }
        draw(ctx.encoder, ctx.backbuffer, pipeline, bound);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Look, ToneMapper};
    use raa_pipeline::ResourceTable;

    #[test]
    fn depth_input_changes_bind_group_cache_key() {
        let Some(gpu) = raa_core::testing::software_gpu() else {
            raa_core::testing::skip(
                "depth_input_changes_bind_group_cache_key",
                "no software adapter",
            );
            return;
        };
        let pipeline = Pipeline::new(&gpu, wgpu::TextureFormat::Rgba8Unorm, false);
        let (mut pass, _) = TonemapPass::new(&gpu, &pipeline);
        let targets = Targets::new(&gpu, (8, 8));
        let resources = ResourceTable::new();
        let texture = gpu.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("test.tonemap.depth"),
            size: wgpu::Extent3d {
                width: 8,
                height: 8,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        pass.ensure_bind_group(
            &gpu,
            targets.hdr().src(),
            targets.depth_input(&resources, TONEMAP_NAME),
        );
        let first = pass.bound.as_ref().unwrap();
        assert_eq!(first.depth, *targets.depth());
        let first_group = first.group.clone();
        resources.bind_input(
            "tonemap",
            "depth",
            raa_pipeline::PublishedImage {
                view: view.clone(),
                desc: raa_pipeline::ImageDesc::new(
                    raa_pipeline::ImageDim::D2,
                    wgpu::TextureFormat::Depth32Float,
                    8,
                    8,
                    1,
                    1,
                ),
            },
        );
        pass.ensure_bind_group(
            &gpu,
            targets.hdr().src(),
            targets.depth_input(&resources, TONEMAP_NAME),
        );
        let bound = pass.bound.as_ref().unwrap();
        assert_eq!(bound.depth, view);
        assert_ne!(bound.group, first_group);
        let bound_group = bound.group.clone();
        pass.ensure_bind_group(
            &gpu,
            targets.hdr().src(),
            targets.depth_input(&resources, TONEMAP_NAME),
        );
        assert_eq!(pass.bound.as_ref().unwrap().group, bound_group);
        resources.clear();
        pass.ensure_bind_group(
            &gpu,
            targets.hdr().src(),
            targets.depth_input(&resources, TONEMAP_NAME),
        );
        let restored = pass.bound.as_ref().unwrap();
        assert_eq!(restored.depth, *targets.depth());
        assert_ne!(restored.group, bound_group);
    }

    #[test]
    fn params_bytes_pack_exposure_mapper_look_dither_and_srgb() {
        let s = ToneMapping {
            mapper: ToneMapper::Aces,
            exposure_ev: 2.0,
            look: Look::Golden,
            dither: false,
        };
        let b = params_bytes(&s, true, (137, 89));
        let word =
            |i: usize| u32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]);
        assert_eq!(f32::from_bits(word(0)), 4.0);
        assert_eq!(f32::from_bits(word(1)), 2.0);
        assert_eq!(f32::from_bits(word(2)), 137.0);
        assert_eq!(f32::from_bits(word(3)), 89.0);
        assert_eq!([word(4), word(5), word(6), word(7)], [1, 2, 0, 1]);
    }
}

#[cfg(test)]
mod views_tests {
    use super::*;
    use crate::ToneMapper;
    use raa_core::testing::{skip, software_gpu};
    use raa_core::{FrameGraph, OffscreenTarget};
    use raa_pipeline::ResourceTable;
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;

    // Camera-dependent scene signal followed by a temporal post effect. Each bank
    // retains its history and targets: a shared bank would mix colours on frame two.
    struct CameraPost {
        camera: Rc<Cell<[f64; 3]>>,
        history: [f64; 3],
        texture: Option<wgpu::Texture>,
        resized: Rc<Cell<u32>>,
        dropped: Rc<Cell<u32>>,
    }
    impl Drop for CameraPost {
        fn drop(&mut self) {
            self.dropped.set(self.dropped.get() + 1);
        }
    }
    impl FeaturePass for CameraPost {
        fn name(&self) -> &str {
            "test.camera_post"
        }
        fn order(&self) -> u32 {
            100
        }
        fn resize(&mut self, _: &GpuContext, targets: &Targets) {
            self.texture = Some(targets.depth_texture().clone());
            self.history = [0.0; 3];
            self.resized.set(self.resized.get() + 1);
        }
        fn record(&mut self, ctx: &mut RecordCtx<'_>) -> Result<(), RaaError> {
            assert_eq!(self.texture.as_ref(), Some(ctx.targets.depth_texture()));
            let eye = self.camera.get();
            for (h, c) in self.history.iter_mut().zip(eye) {
                *h = (*h + c) * 0.5;
            }
            let [r, g, b] = self.history;
            let depth = ctx.targets.depth_attachment_input(ctx.resources, "tonemap");
            {
                let _pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("test.camera_post"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: ctx.targets.hdr().dst(),
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color { r, g, b, a: 1.0 }),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &depth,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(0.5),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
            }
            ctx.targets.hdr().swap();
            Ok(())
        }
    }

    fn run_views(count: usize) {
        let Some(gpu) = software_gpu() else {
            skip("view_composite", "no adapter");
            return;
        };
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let output = OffscreenTarget::new(&gpu, 16, 16, format);
        let camera = Rc::new(Cell::new([0.0; 3]));
        let eyes = [
            [0.8, 0.0, 0.0],
            [0.0, 0.8, 0.0],
            [0.0, 0.0, 0.8],
            [0.4, 0.4, 0.0],
        ];
        let rects = if count == 2 {
            vec![[0, 0, 8, 16], [8, 0, 8, 16]]
        } else {
            vec![[0, 0, 8, 8], [8, 0, 8, 8], [0, 8, 8, 8], [8, 8, 8, 8]]
        };
        let mut p = Pipeline::new(&gpu, format, false);
        let dropped = Rc::new(Cell::new(0));
        let make = |resized| CameraPost {
            camera: camera.clone(),
            history: [0.0; 3],
            texture: None,
            resized,
            dropped: dropped.clone(),
        };
        p.add(Box::new(make(Rc::new(Cell::new(0))))).unwrap();
        let (tonemap, control) = TonemapPass::new(&gpu, &p);
        control
            .set(ToneMapping {
                mapper: ToneMapper::Linear,
                dither: false,
                ..ToneMapping::default()
            })
            .unwrap();
        p.add(Box::new(tonemap)).unwrap();
        p.set_view_rects(&rects);
        let resizes: Vec<_> = (0..count).map(|_| Rc::new(Cell::new(0))).collect();
        for (i, resized) in resizes.iter().enumerate() {
            let mut bank = Pipeline::new(&gpu, format, false);
            bank.add(Box::new(make(resized.clone()))).unwrap();
            p.set_view_passes(i, &mut bank);
        }
        let p = Rc::new(RefCell::new(p));
        let weak = Rc::downgrade(&p);
        let seen = Rc::new(RefCell::new(Vec::new()));
        let seen_callback = seen.clone();
        p.borrow_mut().set_view_prepare(Box::new(move |_, i, size| {
            // Like LitRenderer, the uploader may inspect the pipeline without a
            // RefCell collision. It must see this view's target size.
            assert_eq!(
                weak.upgrade().unwrap().borrow().targets().unwrap().size(),
                size
            );
            camera.set(eyes[i]);
            seen_callback.borrow_mut().push(i);
            Ok(())
        }));
        let mut graph = FrameGraph::new(format);
        Pipeline::install(&p, &mut graph);
        graph.compile().unwrap();
        for frame in 0..2 {
            gpu.queue()
                .submit([graph.execute(&gpu, output.view(), (16, 16)).unwrap()]);
            let pixels = output.read_rgba8(&gpu).unwrap();
            for (i, [x, y, w, h]) in rects.iter().copied().enumerate() {
                let factor = if frame == 0 { 0.5 } else { 0.75 };
                let expected = eyes[i]
                    .map(|v| (crate::curves::srgb_oetf((v * factor) as f32) * 255.0).round() as u8);
                for py in y..y + h {
                    for px in x..x + w {
                        let offset = ((py * 16 + px) * 4) as usize;
                        for c in 0..3 {
                            assert!(
                                pixels[offset + c].abs_diff(expected[c]) <= 1,
                                "view {i}, frame {frame}, pixel ({px},{py}): {:?} expected {expected:?}",
                                &pixels[offset..offset + 4]
                            );
                        }
                    }
                }
            }
        }
        assert_eq!(
            &*seen.borrow(),
            &(0..count).chain(0..count).collect::<Vec<_>>()
        );
        assert!(
            resizes.iter().all(|n| n.get() == 1),
            "post history must survive view switches"
        );
        // Removing all but the first view keeps its targets and history. A changed
        // rectangle, including position alone, invalidates that view's target bank.
        p.borrow_mut().set_view_rects(&rects[..1]);
        assert_eq!(
            dropped.get(),
            count as u32 - 1,
            "removed views release their pass banks"
        );
        gpu.queue()
            .submit([graph.execute(&gpu, output.view(), (16, 16)).unwrap()]);
        assert_eq!(resizes[0].get(), 1);
        p.borrow_mut().set_view_rects(&[[1, 1, 6, 6]]);
        gpu.queue()
            .submit([graph.execute(&gpu, output.view(), (16, 16)).unwrap()]);
        assert_eq!(resizes[0].get(), 2);
        let pixels = output.read_rgba8(&gpu).unwrap();
        assert_eq!(
            &pixels[..4],
            &[0, 0, 0, 255],
            "uncovered canvas is cleared each frame"
        );
    }

    #[test]
    fn two_views_preserve_earlier_output_and_separate_history() {
        run_views(2);
    }
    #[test]
    fn four_views_preserve_earlier_output_and_separate_history() {
        run_views(4);
    }

    #[test]
    fn full_canvas_composite_matches_legacy_pixels() {
        let Some(gpu) = software_gpu() else {
            skip("single_view", "no adapter");
            return;
        };
        let render = |composite: bool, format: wgpu::TextureFormat| {
            let output = OffscreenTarget::new(&gpu, 16, 16, format);
            let mut pipeline = Pipeline::new(&gpu, format, format.is_srgb());
            pipeline
                .add(Box::new(CameraPost {
                    camera: Rc::new(Cell::new([0.8, 0.2, 0.1])),
                    history: [0.0; 3],
                    texture: None,
                    resized: Rc::new(Cell::new(0)),
                    dropped: Rc::new(Cell::new(0)),
                }))
                .unwrap();
            let (pass, _) = TonemapPass::new(&gpu, &pipeline);
            pipeline.add(Box::new(pass)).unwrap();
            if composite {
                pipeline.set_view_rects(&[[0, 0, 16, 16]]);
            }
            let pipeline = Rc::new(RefCell::new(pipeline));
            let mut graph = FrameGraph::new(format);
            Pipeline::install(&pipeline, &mut graph);
            graph.compile().unwrap();
            gpu.queue()
                .submit([graph.execute(&gpu, output.view(), (16, 16)).unwrap()]);
            output.read_rgba8(&gpu).unwrap()
        };
        for format in [
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Rgba8UnormSrgb,
        ] {
            assert_eq!(render(false, format), render(true, format));
        }
    }
}
