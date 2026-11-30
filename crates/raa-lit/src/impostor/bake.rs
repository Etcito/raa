//! The read-back of one impostor bake. The renderer ([`LitRenderer::bake_impostor`]) draws
//! and copies every view synchronously with the billboard bake's source submission; this
//! module owns the staging buffers and turns them into [`ImpostorData`] when mapped.
//!
//! [`LitRenderer::bake_impostor`]: crate::LitRenderer::bake_impostor

use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};

use raa_core::{GpuContext, MaterialId, RaaError};
use raa_math::Mat4;
use raa_scene::{Camera, Scene};
use raa_shader::Composer;

use raa_impostor::asset::{BakeBuilder, ImpostorData, RawView, capture};
use raa_impostor::grid::ViewGrid;

use super::system::{ImpostorInfo, ImpostorPlacement, ImpostorStats};
use super::{bake_failed, check_bake, invalid, lift};
use crate::LitRenderer;
use crate::frame::{FRAME_GPU_SIZE, FrameParams, write_frame_gpu};
use crate::renderer::BakeSet;

/// The inputs of one impostor bake.
#[derive(Clone, Debug)]
pub struct ImpostorBakeInput {
    /// Scene tags of the complete submitted draw groups.
    pub tags: Vec<u32>,
    /// World transform of the source object frame.
    pub root_world: Mat4,
    pub grid: u32,
    pub resolution: u32,
    /// Replaces every source draw's material in the bake's private records.
    pub material: Option<MaterialId>,
}

/// Formats of the four bake targets, in location order.
pub(crate) const BAKE_FORMATS: [wgpu::TextureFormat; 4] = [
    wgpu::TextureFormat::Rgba8Unorm,
    wgpu::TextureFormat::Rgba8Unorm,
    wgpu::TextureFormat::Rgba8Unorm,
    wgpu::TextureFormat::Rgba16Float,
];
pub(crate) const BAKE_TEXEL_BYTES: [u32; 4] = [4, 4, 4, 8];
/// Largest staging buffer of one batch of views.
const BATCH_BYTES: u64 = 64 << 20;

/// Staging bytes of one view (every row is already 256-byte aligned).
pub(crate) fn readback_bytes(resolution: u32) -> u64 {
    u64::from(resolution).pow(2) * u64::from(BAKE_TEXEL_BYTES.iter().sum::<u32>())
}

pub(crate) fn views_per_batch(resolution: u32) -> usize {
    (BATCH_BYTES / readback_bytes(resolution)).max(1) as usize
}

/// The scene camera of [`capture`].
fn capture_camera(center: [f32; 3], radius: f32, v: [f32; 3]) -> Camera {
    let c = capture(center, radius, v);
    Camera {
        eye: raa_math::Vec3::from_array(c.eye),
        target: raa_math::Vec3::from_array(center),
        up: raa_math::Vec3::from_array(c.up),
        fov_y_rad: 60.0_f32.to_radians(),
        near: c.near,
        far: c.far,
        aspect: 1.0,
        ortho_height: Some(c.side),
    }
}

#[derive(Default)]
struct MapState {
    result: Option<bool>,
    waker: Option<Waker>,
}

struct Mapped(Arc<Mutex<MapState>>);

impl Future for Mapped {
    type Output = bool;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<bool> {
        let mut state = self.0.lock().unwrap_or_else(|e| e.into_inner());
        match state.result {
            Some(ok) => Poll::Ready(ok),
            None => {
                state.waker = Some(cx.waker().clone());
                Poll::Pending
            }
        }
    }
}

fn map(gpu: &GpuContext, buffer: &wgpu::Buffer) -> Mapped {
    let state = Arc::new(Mutex::new(MapState::default()));
    let signal = Arc::clone(&state);
    buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| {
        let mut s = signal.lock().unwrap_or_else(|e| e.into_inner());
        s.result = Some(r.is_ok());
        if let Some(waker) = s.waker.take() {
            waker.wake();
        }
    });
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = gpu.device().poll(wgpu::PollType::wait_indefinitely());
    }
    #[cfg(target_arch = "wasm32")]
    let _ = gpu;
    Mapped(state)
}

fn half(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = i32::from((bits >> 10) & 31);
    let mantissa = f32::from(bits & 1023);
    sign * match exponent {
        0 => mantissa * 2f32.powi(-24),
        31 => 0.0,
        e => (1.0 + mantissa / 1024.0) * 2f32.powi(e - 15),
    }
}

/// The staging buffers of a submitted bake. Dropping it destroys them.
pub(crate) struct ImpostorReadback {
    pub grid: ViewGrid,
    pub resolution: u32,
    pub center: [f32; 3],
    pub radius: f32,
    /// One buffer per batch of [`views_per_batch`] views.
    pub batches: Vec<wgpu::Buffer>,
}

impl Drop for ImpostorReadback {
    fn drop(&mut self) {
        for b in &self.batches {
            b.destroy();
        }
    }
}

impl ImpostorReadback {
    /// Maps one batch at a time and builds the asset. Runs outside any frame.
    pub(crate) async fn finish(self, gpu: GpuContext) -> Result<ImpostorData, RaaError> {
        let res = self.resolution;
        let texels = (res * res) as usize;
        let per_batch = views_per_batch(res);
        let view_bytes = readback_bytes(res) as usize;
        let mut builder = BakeBuilder::new(self.grid.clone(), res, self.radius);
        for (batch, buffer) in self.batches.iter().enumerate() {
            let mapped = map(&gpu, buffer).await;
            gpu.ensure_live()?;
            if !mapped {
                return Err(bake_failed("the impostor read-back could not be mapped"));
            }
            {
                let data = buffer
                    .slice(..)
                    .get_mapped_range()
                    .map_err(|e| bake_failed(format!("the impostor read-back failed: {e}")))?;
                for (slot, view) in data.chunks_exact(view_bytes).enumerate() {
                    let (albedo, rest) = view.split_at(texels * 4);
                    let (normal, rest) = rest.split_at(texels * 4);
                    let (surface, emissive) = rest.split_at(texels * 4);
                    let emissive: Vec<[f32; 3]> = emissive
                        .chunks_exact(8)
                        .map(|t| {
                            std::array::from_fn(|i| {
                                half(u16::from_le_bytes([t[i * 2], t[i * 2 + 1]]))
                            })
                        })
                        .collect();
                    let raw = RawView {
                        albedo,
                        normal,
                        surface,
                        emissive: &emissive,
                    };
                    builder
                        .add_view(batch * per_batch + slot, raw)
                        .map_err(lift)?;
                }
            }
            buffer.unmap();
        }
        builder.finish(self.center).map_err(lift)
    }
}

impl LitRenderer {
    /// Captures one fixed pose of the source draws of `input.tags` from every unique view
    /// of the grid and resolves to the CPU asset after the single read-back. All rendering
    /// is submitted before this returns, through the billboard bake's private source
    /// submission (hidden sources included; scene, camera and bindings untouched). The
    /// future owns its buffers and borrows neither the renderer nor the scene.
    pub fn bake_impostor(
        &mut self,
        gpu: &GpuContext,
        scene: &mut Scene,
        input: ImpostorBakeInput,
    ) -> impl Future<Output = Result<ImpostorData, RaaError>> + 'static + use<> {
        let submitted = self.submit_impostor(gpu, scene, input);
        let gpu = gpu.clone();
        async move {
            let (readback, validation) = submitted?;
            if let Some(e) = validation.await {
                gpu.ensure_live()?;
                return Err(bake_failed(format!(
                    "impostor capture: GPU validation: {e}"
                )));
            }
            readback.finish(gpu).await
        }
    }

    #[allow(clippy::type_complexity)]
    fn submit_impostor(
        &mut self,
        gpu: &GpuContext,
        scene: &mut Scene,
        input: ImpostorBakeInput,
    ) -> Result<
        (
            ImpostorReadback,
            impl Future<Output = Option<wgpu::Error>> + 'static + use<>,
        ),
        RaaError,
    > {
        let grid = check_bake(input.grid, input.resolution)?;
        gpu.ensure_live()?;
        if input.tags.is_empty() {
            return Err(invalid("a bake needs at least one source draw"));
        }
        let mut tags = input.tags.clone();
        tags.sort_unstable();
        tags.dedup();
        let root_inverse = input
            .root_world
            .inverse()
            .ok_or_else(|| invalid("the source root frame is not invertible"))?;
        if let Some(material) = input.material
            && self.materials().get(material).is_none()
        {
            return Err(invalid(format!("material {} is unknown", material.0)));
        }
        let set = self
            .bake_sources(scene, &tags, root_inverse)
            .map_err(|m| invalid(format!("impostor {m}")))?;
        let center = set.bounds.center().to_array();
        // The half diagonal holds the bounds from every direction; the margin keeps
        // silhouettes off the tile border. Empty texels are cropped by the packing.
        let radius = set.bounds.diagonal() * 0.5 * 1.02;
        if !radius.is_finite() || radius <= 0.0 || !center.iter().all(|c| c.is_finite()) {
            return Err(invalid("the source bounds are empty"));
        }
        let scope = gpu.device().push_error_scope(wgpu::ErrorFilter::Validation);
        let rendered = self.render_impostor_views(gpu, scene, &input, &set, &grid, center, radius);
        // Pop before returning: later frames must stay outside this scope.
        let validation = scope.pop();
        Ok((
            ImpostorReadback {
                grid,
                resolution: input.resolution,
                center,
                radius,
                batches: rendered?,
            },
            validation,
        ))
    }

    /// One submission per view (each has its own camera uniform contents), each copying
    /// the four targets into its slot of a batch staging buffer.
    #[allow(clippy::too_many_arguments)]
    fn render_impostor_views(
        &mut self,
        gpu: &GpuContext,
        scene: &Scene,
        input: &ImpostorBakeInput,
        set: &BakeSet,
        grid: &ViewGrid,
        center: [f32; 3],
        radius: f32,
    ) -> Result<Vec<wgpu::Buffer>, RaaError> {
        let res = input.resolution;
        let draws = self.bake_draws(
            gpu,
            set,
            input.material,
            Composer::compose_impostor_bake,
            &BAKE_FORMATS,
        )?;
        let handle = self.handle();
        let texture = |format, usage| {
            gpu.device().create_texture(&wgpu::TextureDescriptor {
                label: Some("raa.lit.impostor_bake.target"),
                size: wgpu::Extent3d {
                    width: res,
                    height: res,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let colors = BAKE_FORMATS.map(|format| {
            texture(
                format,
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            )
        });
        let depth = texture(
            wgpu::TextureFormat::Depth32Float,
            wgpu::TextureUsages::RENDER_ATTACHMENT,
        );
        let color_views = std::array::from_fn::<_, 4, _>(|i| {
            colors[i].create_view(&wgpu::TextureViewDescriptor::default())
        });
        let depth_view = depth.create_view(&wgpu::TextureViewDescriptor::default());
        let per_batch = views_per_batch(res);
        let view_bytes = readback_bytes(res);
        let mut batches = Vec::new();
        let mut result = Ok(());
        'batches: for chunk in grid.directions.chunks(per_batch) {
            let staging = gpu.device().create_buffer(&wgpu::BufferDescriptor {
                label: Some("raa.lit.impostor_bake.readback"),
                size: view_bytes * chunk.len() as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            for (slot, &direction) in chunk.iter().enumerate() {
                let mut frame_scene = Scene::new();
                frame_scene.camera = capture_camera(center, radius, direction);
                frame_scene.light = scene.light;
                frame_scene.ambient = scene.ambient;
                let mut frame_bytes = [0u8; FRAME_GPU_SIZE];
                if let Err(e) = write_frame_gpu(
                    &mut frame_bytes,
                    &frame_scene,
                    &FrameParams {
                        viewport: (res, res),
                        msaa: 1,
                        ..FrameParams::default()
                    },
                ) {
                    result = Err(e);
                    break 'batches;
                }
                gpu.queue()
                    .write_buffer(&draws.buffers.frame, 0, &frame_bytes);
                let mut encoder = gpu.device().create_command_encoder(&Default::default());
                {
                    let attachments = std::array::from_fn::<_, 4, _>(|i| {
                        Some(wgpu::RenderPassColorAttachment {
                            view: &color_views[i],
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                store: wgpu::StoreOp::Store,
                            },
                        })
                    });
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("raa.lit.impostor_bake.view"),
                        color_attachments: &attachments,
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &depth_view,
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Clear(1.0),
                                store: wgpu::StoreOp::Discard,
                            }),
                            stencil_ops: None,
                        }),
                        ..Default::default()
                    });
                    if let Err(e) = draws.record(&handle, &mut pass) {
                        result = Err(e);
                    }
                }
                if result.is_err() {
                    break 'batches;
                }
                let mut offset = view_bytes * slot as u64;
                for (color, bytes) in colors.iter().zip(BAKE_TEXEL_BYTES) {
                    encoder.copy_texture_to_buffer(
                        color.as_image_copy(),
                        wgpu::TexelCopyBufferInfo {
                            buffer: &staging,
                            layout: wgpu::TexelCopyBufferLayout {
                                offset,
                                bytes_per_row: Some(res * bytes),
                                rows_per_image: Some(res),
                            },
                        },
                        wgpu::Extent3d {
                            width: res,
                            height: res,
                            depth_or_array_layers: 1,
                        },
                    );
                    offset += u64::from(res * res * bytes);
                }
                gpu.queue().submit([encoder.finish()]);
            }
            batches.push(staging);
        }
        // Destruction waits for the submitted work.
        for t in colors.iter().chain(std::iter::once(&depth)) {
            t.destroy();
        }
        result.map(|()| batches)
    }

    // ---- resident impostors ----

    /// Makes a baked asset resident in the shared atlas, all or nothing, within
    /// `budget_bytes` for this asset and the global atlas cap (`impostor.budget`).
    pub fn publish_impostor(
        &mut self,
        gpu: &GpuContext,
        data: &ImpostorData,
        budget_bytes: u64,
    ) -> Result<u32, RaaError> {
        self.impostor_system(|s| s.publish(gpu, data, budget_bytes))
    }

    /// Frees the asset's atlas blocks (and the atlas with the last asset).
    pub fn release_impostor(&mut self, gpu: &GpuContext, id: u32) -> bool {
        self.impostor_system(|s| s.release(gpu, id))
    }

    /// Installs the visible placements of the view about to be recorded. Each pass then
    /// draws all of them with one instanced draw. Uploads only on change.
    pub fn set_impostor_placements(&mut self, gpu: &GpuContext, placements: &[ImpostorPlacement]) {
        self.impostor_system(|s| s.set_placements(gpu, placements));
    }

    /// Caps the bytes of all atlas pages (default 256 MiB).
    pub fn set_impostor_atlas_budget(&mut self, bytes: u64) -> Result<(), RaaError> {
        self.impostor_system(|s| s.set_budget(bytes))
    }

    pub fn impostor_info(&mut self, id: u32) -> Option<ImpostorInfo> {
        self.impostor_system(|s| s.info(id))
    }

    pub fn impostor_stats(&mut self) -> ImpostorStats {
        self.impostor_system(|s| s.stats())
    }
}
