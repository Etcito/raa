//! The baseline renderer as a `raa-web` application: one frame-graph pass that draws into the
//! backbuffer, sharing the renderer with the host through an `Rc<RefCell<..>>`.

use std::cell::RefCell;
use std::rc::Rc;

use raa_core::{
    BACKBUFFER, FrameGraph, GpuContext, PassBuilder, PrepareContext, RaaError, RecordContext,
    RenderPass,
};
use raa_web::{FrameCounters, FrameInput, WebApp};

use crate::renderer::{Baseline, BaselineOptions};

/// The renderer shared by the host API, the app and the pass (created in [`WebApp::init`]).
pub type SharedBaseline = Rc<RefCell<Option<Baseline>>>;

/// The `WebApp` of the baseline path.
pub struct BaselineApp {
    shared: SharedBaseline,
    opts: BaselineOptions,
    now_ms: Rc<RefCell<f64>>,
}

impl BaselineApp {
    pub fn new(shared: SharedBaseline, opts: BaselineOptions) -> Self {
        BaselineApp {
            shared,
            opts,
            now_ms: Rc::new(RefCell::new(0.0)),
        }
    }
}

impl WebApp for BaselineApp {
    fn init(
        &mut self,
        gpu: &GpuContext,
        graph: &mut FrameGraph,
        _size: (u32, u32),
        surface_format: wgpu::TextureFormat,
        surface_is_srgb: bool,
    ) -> Result<(), RaaError> {
        *self.shared.borrow_mut() = Some(Baseline::new(
            gpu,
            surface_format,
            surface_is_srgb,
            self.opts,
        )?);
        graph.add_pass(Box::new(BaselinePass {
            shared: self.shared.clone(),
            now_ms: self.now_ms.clone(),
        }));
        Ok(())
    }

    fn update(&mut self, _gpu: &GpuContext, input: &FrameInput) -> Result<FrameCounters, RaaError> {
        *self.now_ms.borrow_mut() = input.now_ms;
        let s = self.shared.borrow();
        let st = s.as_ref().map(Baseline::stats).unwrap_or_default();
        Ok(FrameCounters {
            instances: st.instances,
            draw_calls: st.draw_calls,
            triangles: st.triangles,
        })
    }
}

/// The one pass: prepares (CPU, uploads) and records the forward frame into the backbuffer.
pub struct BaselinePass {
    shared: SharedBaseline,
    now_ms: Rc<RefCell<f64>>,
}

impl RenderPass for BaselinePass {
    fn name(&self) -> &str {
        "baseline.forward"
    }

    fn declare(&self, builder: &mut PassBuilder) {
        builder.write(BACKBUFFER);
    }

    fn prepare(&mut self, ctx: &PrepareContext<'_>) -> Result<(), RaaError> {
        let now = *self.now_ms.borrow();
        match self.shared.borrow_mut().as_mut() {
            Some(b) => b.prepare(ctx.gpu, now, ctx.size),
            None => Ok(()),
        }
    }

    fn record(&mut self, ctx: &mut RecordContext<'_>) -> Result<(), RaaError> {
        let view = ctx.view(BACKBUFFER)?;
        if let Some(b) = self.shared.borrow_mut().as_mut() {
            b.record(ctx.gpu.device(), ctx.encoder, view);
        }
        Ok(())
    }
}
