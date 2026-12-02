//! The browser frame loop (wasm32): [`WebRuntime`] and [`RuntimeOptions`].

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::task::{Poll, Waker};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};

use raa_core::{
    AdapterSummary, CanvasSurface, DeviceRequest, FrameGraph, GpuContext, GpuOptions, RaaError,
};
use wasm_bindgen::JsValue;

use crate::presentation::{PredictionKey, PresentTarget, Selection, select};
use crate::stats::CpuRing;
use crate::{FrameCounters, FrameInput, FrameStats, WebApp};

/// Bit pattern meaning "first frame not done yet" (a NaN, which `performance.now()` never is).
const FIRST_FRAME_UNSET: u64 = u64::MAX;

/// How [`WebRuntime::new`] sets up the canvas and the statistics.
#[derive(Clone, Copy, Debug)]
pub struct RuntimeOptions {
    /// Canvas backing width in pixels, written to the canvas before the surface is created.
    pub width: u32,
    /// Canvas backing height in pixels.
    pub height: u32,
    pub gpu: GpuOptions,
    /// Number of recent frames the CPU-ms median and p95 are computed over.
    pub stats_window: usize,
    /// Cumulative allocation count, set by `alloc-count` builds.
    pub alloc_probe: Option<fn() -> u64>,
}

impl Default for RuntimeOptions {
    fn default() -> Self {
        RuntimeOptions {
            width: 1280,
            height: 720,
            gpu: GpuOptions::default(),
            stats_window: 300,
            alloc_probe: None,
        }
    }
}

/// CPU-side timings for one frame attempt, relative to the window's performance time origin.
/// A missing timestamp means that the attempt did not reach that step.
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameTiming {
    /// The window's performance time origin in milliseconds since the Unix epoch.
    pub time_origin_ms: f64,
    pub render_start_ms: f64,
    pub acquire_start_ms: Option<f64>,
    pub acquire_end_ms: Option<f64>,
    /// The final surface submission. A graph may issue earlier intermediate submissions.
    pub submit_start_ms: Option<f64>,
    pub submit_end_ms: Option<f64>,
    /// The zero-based runtime frame index assigned on surface submission.
    pub frame_index: Option<u64>,
    /// When the runtime selected this real frame for the canvas handoff.
    pub present_selected_ms: Option<f64>,
    /// When the handoff returned to the runtime. The browser controls scanout.
    pub present_returned_ms: Option<f64>,
}

struct RetainedReal {
    retired: bool,
    target: PresentTarget,
    frame: u64,
    texture: wgpu::Texture,
    ready: Arc<AtomicBool>,
}

const PREDICTION_PENDING: u8 = 0;
const PREDICTION_USABLE: u8 = 1;
const PREDICTION_REJECTED: u8 = 2;

/// CPU clock timestamps for one submission attempt and its asynchronous validation.
#[derive(Clone, Copy, Debug)]
pub struct PredictionTiming {
    pub cutoff_ms: f64,
    pub deadline_ms: f64,
    pub reserve_ms: f64,
    pub checked_ms: f64,
    pub recorded_ms: Option<f64>,
    pub submitted_ms: Option<f64>,
    pub status: &'static str,
}

pub struct PredictionCompletion {
    status: AtomicU8,
    ready_at: AtomicU64,
    waiters: Mutex<Vec<Waker>>,
}

impl PredictionCompletion {
    fn new() -> Self {
        Self {
            status: AtomicU8::new(PREDICTION_PENDING),
            ready_at: AtomicU64::new(FIRST_FRAME_UNSET),
            waiters: Mutex::new(Vec::new()),
        }
    }

    fn complete(&self, status: u8) {
        if let Some(performance) = web_sys::window().and_then(|window| window.performance()) {
            self.ready_at.store(performance.now().to_bits(), Ordering::Relaxed);
        }
        self.status.store(status, Ordering::Release);
        let waiters = std::mem::take(&mut *self.waiters.lock().expect("prediction completion waiters"));
        for waiter in waiters { waiter.wake(); }
    }

    fn status(&self) -> u8 { self.status.load(Ordering::Acquire) }

    pub fn validated_ms(&self) -> Option<f64> {
        let bits = self.ready_at.load(Ordering::Acquire);
        (bits != FIRST_FRAME_UNSET).then_some(f64::from_bits(bits))
    }

    pub async fn usable(&self) -> bool {
        std::future::poll_fn(|cx| {
            let mut waiters = self.waiters.lock().expect("prediction completion waiters");
            match self.status() {
                PREDICTION_PENDING => {
                    if !waiters.iter().any(|waiter| waiter.will_wake(cx.waker())) {
                        waiters.push(cx.waker().clone());
                    }
                    Poll::Pending
                }
                status => Poll::Ready(status == PREDICTION_USABLE),
            }
        }).await
    }
}

struct RetainedPrediction {
    retired: bool,
    key: PredictionKey,
    source_id: u64,
    texture: wgpu::Texture,
    completion: Arc<PredictionCompletion>,
    deadline_ms: f64,
}

/// Owns the GPU context, the canvas surface, the frame graph and the application, and runs
/// one frame per [`WebRuntime::frame`] call.
pub struct WebRuntime {
    // Unconfigure the canvas before dropping the context destroys its dedicated device.
    surface: CanvasSurface,
    gpu: GpuContext,
    graph: FrameGraph,
    app: Box<dyn WebApp>,
    performance: web_sys::Performance,
    alloc_probe: Option<fn() -> u64>,
    frame: u64,
    last_now_ms: Option<f64>,
    counters: FrameCounters,
    allocs_last_frame: Option<u64>,
    cpu_ms: CpuRing,
    /// Percentile scratch, preallocated to the ring capacity. A `RefCell` so that `stats`
    /// takes `&self`; it is borrowed only inside `stats`, which never re-enters itself.
    scratch: RefCell<Vec<f64>>,
    /// `performance.now()` when frame 0's work is done, as f64 bits (FIRST_FRAME_UNSET until
    /// then). wgpu requires the `on_submitted_work_done` callback to be `Send`, which rules
    /// out `Rc<Cell<Option<f64>>>`; an `Arc<AtomicU64>` is the Send equivalent without unsafe.
    first_frame_bits: Arc<AtomicU64>,
    present_blitter: Option<wgpu::util::TextureBlitter>,
    pending_real: Option<RetainedReal>,
    ready_real: Option<RetainedReal>,
    prediction: Option<RetainedPrediction>,
    prediction_timing: Option<PredictionTiming>,
    overlay: Option<Box<dyn crate::PresentOverlay>>,
}

impl WebRuntime {
    /// Sizes the canvas to `opts.width` x `opts.height`, creates the GPU context, the surface
    /// and the frame graph, lets the app add its passes, and compiles the graph.
    /// Uses the default [`DeviceRequest`] (no optional features, default limits).
    pub async fn new(
        canvas: web_sys::HtmlCanvasElement,
        app: Box<dyn WebApp>,
        opts: RuntimeOptions,
    ) -> Result<WebRuntime, RaaError> {
        Self::new_with(canvas, app, opts, &DeviceRequest::default()).await
    }

    /// [`WebRuntime::new`] with the device created through
    /// [`GpuContext::for_canvas_with`]: a core adapter, `req.optional_features` intersected
    /// with the adapter's features and, when `req.adapter_limits`, the adapter's limits.
    pub async fn new_with(
        canvas: web_sys::HtmlCanvasElement,
        mut app: Box<dyn WebApp>,
        opts: RuntimeOptions,
        req: &DeviceRequest,
    ) -> Result<WebRuntime, RaaError> {
        let performance = web_sys::window()
            .and_then(|window| window.performance())
            .ok_or_else(|| {
                RaaError::Unsupported("window.performance is unavailable".to_string())
            })?;
        canvas.set_width(opts.width.max(1));
        canvas.set_height(opts.height.max(1));
        let (gpu, surface) = GpuContext::for_canvas_with(canvas, &opts.gpu, req).await?;
        let mut graph = FrameGraph::new(surface.format());
        app.init(
            &gpu,
            &mut graph,
            surface.size(),
            surface.format(),
            surface.is_srgb(),
        )?;
        graph.compile()?;
        Ok(WebRuntime {
            gpu,
            surface,
            graph,
            app,
            performance,
            alloc_probe: opts.alloc_probe,
            frame: 0,
            last_now_ms: None,
            counters: FrameCounters::default(),
            allocs_last_frame: None,
            cpu_ms: CpuRing::new(opts.stats_window),
            scratch: RefCell::new(Vec::with_capacity(opts.stats_window)),
            first_frame_bits: Arc::new(AtomicU64::new(FIRST_FRAME_UNSET)),
            present_blitter: None,
            pending_real: None,
            ready_real: None,
            prediction: None,
            prediction_timing: None,
            overlay: None,
        })
    }

    /// One frame: app update, acquire, graph execute, submit, present. Records the CPU ms
    /// (`performance.now()` delta) in the ring and, with an alloc probe, the allocation count
    /// of the frame. Allocates nothing itself after warm-up, except the frame-0 callback.
    pub fn frame(&mut self, now_ms: f64) -> Result<(), RaaError> {
        self.run_frame(now_ms, None)
    }

    /// Starts an observation before the host prepares a scene invocation.
    pub fn start_frame_timing(&self) -> FrameTiming {
        FrameTiming {
            render_start_ms: self.performance.now(),
            time_origin_ms: self.performance.time_origin(),
            ..FrameTiming::default()
        }
    }

    /// Runs the usual frame path and fills a fresh observation, including on failure.
    pub fn frame_with_timing(
        &mut self,
        now_ms: f64,
        timing: &mut FrameTiming,
    ) -> Result<(), RaaError> {
        self.run_frame(now_ms, Some(timing))
    }

    fn run_frame(
        &mut self,
        now_ms: f64,
        mut timing: Option<&mut FrameTiming>,
    ) -> Result<(), RaaError> {
        // A lost device cannot record or present a frame; refuse before any upload or pipeline
        // work touches wgpu (which would panic on a destroyed device).
        self.gpu.ensure_live()?;
        let allocs_before = self.alloc_probe.map(|probe| probe());
        let t0 = self.performance.now();
        self.clear_retained_frames();
        self.update(now_ms)?;
        if let Some(timing) = &mut timing {
            timing.acquire_start_ms = Some(self.performance.now());
        }
        let acquired = self.surface.acquire(&self.gpu);
        if let Some(timing) = &mut timing {
            timing.acquire_end_ms = Some(self.performance.now());
        }
        let frame = acquired?;
        let commands = self
            .graph
            .execute(&self.gpu, &frame.view, self.surface.size())?;
        let overlay = self.encode_overlay(&frame.view);
        self.submit(
            std::iter::once(commands).chain(overlay),
            timing.as_deref_mut(),
        );
        if let Some(timing) = &mut timing {
            timing.present_selected_ms = Some(self.performance.now());
        }
        frame.present();
        let presented_ms = self.performance.now();
        if let Some(timing) = timing {
            timing.present_returned_ms = Some(presented_ms);
        }
        self.cpu_ms.push(presented_ms - t0);
        if let (Some(probe), Some(before)) = (self.alloc_probe, allocs_before) {
            self.allocs_last_frame = Some(probe().saturating_sub(before));
        }
        Ok(())
    }

    /// Installs (or removes) the overlay drawn over every presented frame.
    pub fn set_present_overlay(&mut self, overlay: Option<Box<dyn crate::PresentOverlay>>) {
        self.overlay = overlay;
    }

    /// The surface's texture format (the overlay's present pass targets it).
    pub fn surface_format(&self) -> wgpu::TextureFormat {
        self.surface.format()
    }

    /// The overlay draws of this frame, recorded into their own command buffer.
    fn encode_overlay(&mut self, view: &wgpu::TextureView) -> Option<wgpu::CommandBuffer> {
        let overlay = self.overlay.as_mut()?;
        let mut encoder =
            self.gpu
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("raa-ui-overlay"),
                });
        overlay.encode(&mut encoder, view, self.surface.size());
        Some(encoder.finish())
    }

    pub fn supports_split_presentation(&self) -> bool {
        self.surface.supports_copy_dst()
            || matches!(
                self.surface.format(),
                wgpu::TextureFormat::Bgra8Unorm
                    | wgpu::TextureFormat::Bgra8UnormSrgb
                    | wgpu::TextureFormat::Rgba8Unorm
                    | wgpu::TextureFormat::Rgba8UnormSrgb
            )
    }

    /// Warm the fallback path on surfaces which cannot be copy destinations.
    pub fn prepare_split_presentation(&mut self) {
        if self.supports_split_presentation()
            && !self.surface.supports_copy_dst()
            && self.present_blitter.is_none()
        {
            self.present_blitter = Some(wgpu::util::TextureBlitter::new(
                self.gpu.device(),
                self.surface.format(),
            ));
        }
    }

    /// Produce a real frame without acquiring a drawable. Bound the backlog to one
    /// unfinished image. The caller checks capacity before opening a scene invocation.
    pub fn can_produce_real(&mut self) -> bool {
        self.promote_real();
        self.supports_split_presentation() && self.pending_real.is_none()
    }

    pub fn clear_retained_frames(&mut self) {
        // Keep unfinished queue fences for admission, while retiring their contents.
        if let Some(pending) = &mut self.pending_real {
            pending.retired = true;
        }
        self.ready_real = None;
        if let Some(prediction) = &mut self.prediction {
            prediction.retired = true;
        }
    }

    fn promote_real(&mut self) {
        if self
            .pending_real
            .as_ref()
            .is_some_and(|real| real.ready.load(Ordering::Acquire))
        {
            self.ready_real = self.pending_real.take().filter(|real| !real.retired);
        }
    }

    pub fn produce_real(&mut self, now_ms: f64, target: PresentTarget) -> Result<u64, RaaError> {
        self.gpu.ensure_live()?;
        if !self.can_produce_real() {
            return Err(RaaError::Unsupported(
                "retained real production is unavailable".into(),
            ));
        }
        if self.ready_real.as_ref().is_some_and(|real| {
            target.revision < real.target.revision
                || (target.revision == real.target.revision && target < real.target)
        }) {
            return Err(RaaError::Unsupported(
                "real frame target moves backward".into(),
            ));
        }
        self.prepare_split_presentation();
        self.update(now_ms)?;
        let (width, height) = self.surface.size();
        let texture = self.gpu.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("raa-retained-real"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.surface.format(),
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let commands = self.graph.execute(&self.gpu, &view, (width, height))?;
        let frame = self.frame;
        self.submit([commands], None);
        let ready = Arc::new(AtomicBool::new(false));
        let completed = Arc::clone(&ready);
        self.gpu
            .queue()
            .on_submitted_work_done(move || completed.store(true, Ordering::Release));
        self.pending_real = Some(RetainedReal {
            retired: false,
            target,
            frame,
            texture,
            ready,
        });
        Ok(frame)
    }

    /// Last completed real submission usable as a prediction source for this target.
    pub fn prediction_source(&mut self, target: PresentTarget) -> Option<u64> {
        self.promote_real();
        self.ready_real
            .as_ref()
            .filter(|real| target != real.target && target.includes(real.target))
            .map(|real| real.frame)
    }

    /// Submit presentation-only work prepared on this runtime's device. The renderer
    /// owns admission measurements and must supply a fully resolved, HUD-free image.
    /// The deadline is on the window performance clock.
    pub fn submit_prediction(
        &mut self,
        key: PredictionKey,
        source_id: u64,
        deadline_ms: f64,
        measured_cost_ms: f64,
        texture: wgpu::Texture,
        commands: wgpu::CommandBuffer,
    ) -> Result<bool, RaaError> {
        if !self.admit_prediction(&key, source_id, deadline_ms, measured_cost_ms)? {
            return Ok(false);
        }
        if texture.size() != self.presentation_extent()
            || texture.dimension() != wgpu::TextureDimension::D2
            || texture.sample_count() != 1
            || texture.format() != self.surface.format()
            || !texture
                .usage()
                .contains(if self.surface.supports_copy_dst() {
                    wgpu::TextureUsages::COPY_SRC
                } else {
                    wgpu::TextureUsages::TEXTURE_BINDING
                })
        {
            return Ok(false);
        }
        self.enqueue_prediction(key, source_id, deadline_ms, texture, commands, None);
        Ok(true)
    }

    /// Record bounded prediction work only after admission. A four-byte map-read
    /// buffer must contain zero for a complete image. Pending or failed validation
    /// leaves the real-frame fallback available.
    pub fn record_checked_prediction(
        &mut self,
        key: PredictionKey,
        source_id: u64,
        deadline_ms: f64,
        measured_cost_ms: f64,
        record: impl FnOnce(
            &GpuContext,
            &wgpu::Texture,
        ) -> Result<(wgpu::CommandBuffer, wgpu::Buffer), RaaError>,
    ) -> Result<bool, RaaError> {
        let status = self.prediction_admission(&key, source_id, deadline_ms, measured_cost_ms)?;
        let mut timing = PredictionTiming {
            cutoff_ms: key.cutoff_ms,
            deadline_ms,
            reserve_ms: measured_cost_ms,
            checked_ms: self.performance.now(),
            recorded_ms: None,
            submitted_ms: None,
            status,
        };
        self.prediction_timing = Some(timing);
        if status != "eligible" { return Ok(false); }
        let texture = self.gpu.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("raa prediction display"),
            size: self.presentation_extent(),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.surface.format(),
            usage: wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let (commands, validation) = record(&self.gpu, &texture)?;
        if validation.size() != 4 || !validation.usage().contains(wgpu::BufferUsages::MAP_READ) {
            return Err(RaaError::Unsupported(
                "prediction validation requires a four-byte MAP_READ buffer".into(),
            ));
        }
        let recorded = self.performance.now();
        timing.recorded_ms = Some(recorded);
        if recorded + measured_cost_ms >= deadline_ms {
            timing.status = "budget-after-record";
            self.prediction_timing = Some(timing);
            return Ok(false);
        }
        self.enqueue_prediction(
            key,
            source_id,
            deadline_ms,
            texture,
            commands,
            Some(validation),
        );
        timing.submitted_ms = Some(self.performance.now());
        timing.status = "submitted";
        self.prediction_timing = Some(timing);
        Ok(true)
    }

    fn presentation_extent(&self) -> wgpu::Extent3d {
        let (width, height) = self.surface.size();
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        }
    }

    fn admit_prediction(
        &mut self, key: &PredictionKey, source_id: u64, deadline_ms: f64, measured_cost_ms: f64,
    ) -> Result<bool, RaaError> {
        Ok(self.prediction_admission(key, source_id, deadline_ms, measured_cost_ms)? == "eligible")
    }

    fn prediction_admission(
        &mut self, key: &PredictionKey, source_id: u64, deadline_ms: f64, measured_cost_ms: f64,
    ) -> Result<&'static str, RaaError> {
        self.gpu.ensure_live()?;
        self.promote_real();
        let now = self.performance.now();
        if self.pending_real.is_some() { return Ok("pending-real"); }
        if self.prediction.as_ref().is_some_and(|p| p.completion.status() == PREDICTION_PENDING) {
            return Ok("pending-prediction");
        }
        if !(0.0..=now).contains(&key.cutoff_ms) || !deadline_ms.is_finite()
            || !measured_cost_ms.is_finite() || measured_cost_ms <= 0.0
        { return Ok("invalid-clock"); }
        if now + measured_cost_ms >= deadline_ms { return Ok("budget-before-record"); }
        if !self.ready_real.as_ref().is_some_and(|source| {
            source.frame == source_id && source.target != key.target && key.target.includes(source.target)
        }) { return Ok("source-mismatch"); }
        Ok("eligible")
    }

    pub fn prediction_completion(&self, key: &PredictionKey) -> Option<Arc<PredictionCompletion>> {
        self.prediction.as_ref().filter(|p| !p.retired && &p.key == key).map(|p| Arc::clone(&p.completion))
    }

    pub fn prediction_timing(&self) -> Option<(PredictionTiming, Option<f64>)> {
        let timing = self.prediction_timing?;
        let validated_ms = self.prediction.as_ref()
            .filter(|p| timing.status == "submitted" && p.key.cutoff_ms == timing.cutoff_ms)
            .and_then(|p| p.completion.validated_ms());
        Some((timing, validated_ms))
    }

    fn enqueue_prediction(
        &mut self,
        key: PredictionKey,
        source_id: u64,
        deadline_ms: f64,
        texture: wgpu::Texture,
        commands: wgpu::CommandBuffer,
        validation: Option<wgpu::Buffer>,
    ) {
        let completion = Arc::new(PredictionCompletion::new());
        let completed = Arc::clone(&completion);
        self.gpu.queue().submit([commands]);
        if let Some(buffer) = validation {
            let readback = buffer.clone();
            buffer
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |result| {
                    let usable = result.is_ok() && {
                        let usable = readback
                            .slice(..)
                            .get_mapped_range()
                            .is_ok_and(|bytes| *bytes == [0; 4]);
                        readback.unmap();
                        usable
                    };
                    completed.complete(if usable { PREDICTION_USABLE } else { PREDICTION_REJECTED });
                });
        } else {
            self.gpu.queue().on_submitted_work_done(move || {
                completed.complete(PREDICTION_USABLE)
            });
        }
        self.prediction = Some(RetainedPrediction {
            retired: false,
            key,
            source_id,
            texture,
            completion,
            deadline_ms,
        });
    }

    /// Select without waiting for the queue. Presentation never executes the graph.
    /// An empty selection leaves the canvas alone.
    pub fn present_ready(
        &mut self,
        target: PresentTarget,
        request: Option<&PredictionKey>,
    ) -> Result<Option<(u64, bool)>, RaaError> {
        self.gpu.ensure_live()?;
        self.promote_real();
        let now = self.performance.now();
        let candidate = self.prediction.as_ref().filter(|prediction| {
            !prediction.retired
                && now <= prediction.deadline_ms
                && prediction.completion.status() == PREDICTION_USABLE
        });
        let real = self.ready_real.as_ref();
        let (id, texture, predicted) = match select(
            target,
            real.map(|real| (real.target, real.frame)),
            request.filter(|key| (0.0..=now).contains(&key.cutoff_ms)),
            candidate.map(|p| (&p.key, p.source_id)),
        ) {
            Selection::Real => {
                let real = real.expect("real selection");
                (real.frame, &real.texture, false)
            }
            Selection::Prediction => {
                let prediction = candidate.expect("prediction selection");
                (prediction.source_id, &prediction.texture, true)
            }
            Selection::Hold => return Ok(None),
        };
        let frame = self.surface.acquire(&self.gpu)?;
        let mut encoder =
            self.gpu
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("raa-present-real"),
                });
        if let Some(blitter) = &self.present_blitter {
            blitter.copy(
                self.gpu.device(),
                &mut encoder,
                &texture.create_view(&wgpu::TextureViewDescriptor::default()),
                &frame.view,
            );
        } else {
            encoder.copy_texture_to_texture(
                texture.as_image_copy(),
                frame.texture().as_image_copy(),
                texture.size(),
            );
        }
        if let Some(overlay) = &mut self.overlay {
            overlay.encode(&mut encoder, &frame.view, self.surface.size());
        }
        self.gpu.queue().submit([encoder.finish()]);
        frame.present();
        Ok(Some((id, predicted)))
    }

    /// Presents a frame holding only the overlay over a flat colour: nothing of the graph runs (a host's loading screen while the
    /// scene's pipelines compile). Without an overlay the surface is just cleared.
    pub fn present_overlay_only(&mut self, clear: [f64; 4]) -> Result<(), RaaError> {
        self.gpu.ensure_live()?;
        let frame = self.surface.acquire(&self.gpu)?;
        let mut encoder = self
            .gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("raa-present-overlay-only"),
            });
        {
            let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("raa-overlay-only-clear"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &frame.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: clear[0],
                            g: clear[1],
                            b: clear[2],
                            a: clear[3],
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        }
        if let Some(overlay) = &mut self.overlay {
            overlay.encode(&mut encoder, &frame.view, self.surface.size());
        }
        self.gpu.queue().submit([encoder.finish()]);
        frame.present();
        Ok(())
    }

    /// Resizes the surface (zero sizes clamp to 1) and tells the app; graph targets follow
    /// the new size at the next execute.
    pub fn resize(&mut self, width: u32, height: u32) {
        self.clear_retained_frames();
        self.surface.resize(&self.gpu, width, height);
        self.app.resize(&self.gpu, self.surface.size());
    }

    /// Frame count, first-frame time, CPU-ms median/p95 over the ring (computed in the
    /// preallocated scratch held in a `RefCell`), last counters and last allocation count.
    pub fn stats(&self) -> FrameStats {
        // Invariant: `scratch` is borrowed nowhere else and `stats` does not re-enter.
        let (cpu_ms_median, cpu_ms_p95) = self.cpu_ms.percentiles(&mut self.scratch.borrow_mut());
        let bits = self.first_frame_bits.load(Ordering::Relaxed);
        FrameStats {
            frames: self.frame,
            first_frame_ms: (bits != FIRST_FRAME_UNSET).then_some(f64::from_bits(bits)),
            cpu_ms_median,
            cpu_ms_p95,
            counters: self.counters,
            allocs_last_frame: self.allocs_last_frame,
        }
    }

    pub fn adapter(&self) -> &AdapterSummary {
        self.gpu.summary()
    }

    pub fn gpu(&self) -> &GpuContext {
        &self.gpu
    }

    pub fn app_mut(&mut self) -> &mut dyn WebApp {
        self.app.as_mut()
    }

    /// Runs `app.update` with the frame clock before surface acquisition.
    fn update(&mut self, now_ms: f64) -> Result<(), RaaError> {
        let dt_ms = self.last_now_ms.map_or(0.0, |last| now_ms - last);
        self.last_now_ms = Some(now_ms);
        let input = FrameInput {
            frame: self.frame,
            now_ms,
            dt_ms,
            size: self.surface.size(),
        };
        self.counters = self.app.update(&self.gpu, &input)?;
        Ok(())
    }

    /// Submits the frame's commands; on frame 0 registers the first-frame callback.
    fn submit<I: IntoIterator<Item = wgpu::CommandBuffer>>(
        &mut self,
        commands: I,
        mut timing: Option<&mut FrameTiming>,
    ) {
        if let Some(timing) = &mut timing {
            timing.submit_start_ms = Some(self.performance.now());
        }
        self.gpu.queue().submit(commands);
        if let Some(timing) = timing {
            timing.submit_end_ms = Some(self.performance.now());
            timing.frame_index = Some(self.frame);
        }
        self.graph.notify_submitted();
        if self.frame == 0 {
            let first = Arc::clone(&self.first_frame_bits);
            self.gpu.queue().on_submitted_work_done(move || {
                if let Some(performance) = web_sys::window().and_then(|w| w.performance()) {
                    first.store(performance.now().to_bits(), Ordering::Relaxed);
                }
            });
        }
        self.frame += 1;
    }
}

impl WebRuntime {
    /// Renders one frame with the same steps as [`WebRuntime::frame`], copies the backbuffer
    /// to a MAP_READ buffer before presenting, and returns `raa_core::non_empty` against
    /// CLEAR_COLOR quantised to the canvas encoding. When the surface texture lacks COPY_SRC,
    /// the graph also executes into an offscreen target of the surface format, which is the
    /// one copied. The frame counts in `frames` but not in the CPU-ms ring. Supports 8-bit
    /// RGBA/BGRA canvas formats (`core.unsupported` otherwise); a mapping failure gives
    /// `core.gpu`.
    pub async fn probe_non_empty(&mut self, now_ms: f64) -> Result<bool, RaaError> {
        self.gpu.ensure_live()?;
        self.clear_retained_frames();
        let format = self.surface.format();
        let swap_red_blue = match format {
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb => true,
            wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Rgba8UnormSrgb => false,
            other => {
                return Err(RaaError::Unsupported(format!(
                    "probe_non_empty supports 8-bit RGBA/BGRA canvas formats, not {other:?}"
                )));
            }
        };
        let (width, height) = self.surface.size();
        let row_bytes = width as usize * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize;
        let padded_row = row_bytes.div_ceil(align) * align;
        let extent = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };

        self.update(now_ms)?;
        let frame = self.surface.acquire(&self.gpu)?;
        let commands = self
            .graph
            .execute(&self.gpu, &frame.view, (width, height))?;
        let offscreen = if self.surface.supports_copy_src() {
            None
        } else {
            let texture = self.gpu.device().create_texture(&wgpu::TextureDescriptor {
                label: Some("raa-web-probe"),
                size: extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            let offscreen_commands = self.graph.execute(&self.gpu, &view, (width, height))?;
            Some((texture, offscreen_commands))
        };
        let buffer = self.gpu.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("raa-web-probe-readback"),
            size: (padded_row * height as usize) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder =
            self.gpu
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("raa-web-probe-readback"),
                });
        let source = offscreen
            .as_ref()
            .map_or(frame.texture(), |(texture, _)| texture);
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: source,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row as u32),
                    rows_per_image: Some(height),
                },
            },
            extent,
        );
        let copy = encoder.finish();
        let offscreen_commands = offscreen.map(|(_, commands)| commands);
        self.submit(
            std::iter::once(commands)
                .chain(offscreen_commands)
                .chain(std::iter::once(copy)),
            None,
        );
        // The copy is submitted, so presenting (and the texture expiring at the await) is safe.
        frame.present();

        let mut pixels = read_rows(&buffer, row_bytes, padded_row, height).await?;
        if swap_red_blue {
            for px in pixels.as_chunks_mut::<4>().0 {
                px.swap(0, 2);
            }
        }
        let clear = crate::quantise_color(raa_core::CLEAR_COLOR, format.is_srgb());
        Ok(raa_core::non_empty(&pixels, clear))
    }
}

/// Copies the first layer of a single-sample linear texture in queue order.
pub async fn read_capture_texture(
    gpu: &GpuContext,
    texture: &wgpu::Texture,
) -> Result<Vec<u8>, RaaError> {
    let (texel_bytes, aspect) = match texture.format() {
        wgpu::TextureFormat::Rgba32Float => (16, wgpu::TextureAspect::All),
        wgpu::TextureFormat::Rgba16Float => (8, wgpu::TextureAspect::All),
        wgpu::TextureFormat::R32Float => (4, wgpu::TextureAspect::All),
        // G-buffer planes (prepass normal / material) for dataset captures.
        wgpu::TextureFormat::Rgba8Unorm => (4, wgpu::TextureAspect::All),
        wgpu::TextureFormat::Rg16Float => (4, wgpu::TextureAspect::All),
        wgpu::TextureFormat::Depth32Float => (4, wgpu::TextureAspect::DepthOnly),
        format => {
            return Err(RaaError::Unsupported(format!(
                "offline capture format {format:?}"
            )));
        }
    };
    if texture.sample_count() != 1 || !texture.usage().contains(wgpu::TextureUsages::COPY_SRC) {
        return Err(RaaError::Unsupported(
            "offline capture requires a single-sample COPY_SRC texture".into(),
        ));
    }
    let width = texture.width();
    let height = texture.height();
    let row = width * texel_bytes;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let pitch = row.div_ceil(align) * align;
    let buffer = gpu.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("raa-offline-capture"),
        size: u64::from(pitch) * u64::from(height),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("raa-offline-capture"),
        });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(pitch),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    gpu.queue().submit([encoder.finish()]);
    read_rows(&buffer, row as usize, pitch as usize, height).await
}

/// Reads an already submitted, mappable capture buffer.
pub async fn read_capture_buffer(buffer: &wgpu::Buffer) -> Result<Vec<u8>, RaaError> {
    let bytes = buffer.size() as usize;
    read_rows(buffer, bytes, bytes, 1).await
}

async fn read_rows(
    buffer: &wgpu::Buffer,
    row_bytes: usize,
    padded_row: usize,
    height: u32,
) -> Result<Vec<u8>, RaaError> {
    map_read(buffer).await?;
    let mut pixels = Vec::with_capacity(row_bytes * height as usize);
    {
        let mapped = buffer
            .slice(..)
            .get_mapped_range()
            .map_err(|e| RaaError::Gpu(format!("mapped range unavailable: {e}")))?;
        for row in mapped.chunks_exact(padded_row) {
            // Invariant: padded_row >= row_bytes.
            pixels.extend_from_slice(&row[..row_bytes]);
        }
    }
    buffer.unmap();
    Ok(pixels)
}

/// Maps `buffer` for reading and waits for it through a JS Promise resolved by the
/// `map_async` callback (a oneshot without extra dependencies).
async fn map_read(buffer: &wgpu::Buffer) -> Result<(), RaaError> {
    let mut resolve_slot = None;
    let promise = js_sys::Promise::new(&mut |resolve, _reject| resolve_slot = Some(resolve));
    let Some(resolve) = resolve_slot else {
        return Err(RaaError::Gpu("Promise executor did not run".to_string()));
    };
    let outcome = Rc::new(Cell::new(None));
    let slot = Rc::clone(&outcome);
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            slot.set(Some(result));
            // Calling a Promise's resolve function does not throw; nothing to report from here.
            let _ = resolve.call0(&JsValue::UNDEFINED);
        });
    wasm_bindgen_futures::JsFuture::from(promise)
        .await
        .map_err(|e| RaaError::Gpu(format!("buffer map promise rejected: {e:?}")))?;
    match outcome.take() {
        Some(Ok(())) => Ok(()),
        Some(Err(e)) => Err(RaaError::Gpu(format!("buffer map failed: {e}"))),
        None => Err(RaaError::Gpu(
            "buffer map callback was never called".to_string(),
        )),
    }
}
