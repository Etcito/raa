//! The UI brick API (`docs/ui-stream.md`): resources and frame command buffers in, drawn over the
//! presented frame. `uiInit` at load (creates the pipelines), `uiSetAsset` / `uiAtlasRect` when
//! assets or glyphs change, `uiSubmitFrame` once per UI frame (the brick keeps drawing the last
//! submitted frame at every present until `uiClear`).
use crate::convert::{INVALID_ARGUMENT, api_error};
use crate::engine::js_err;
use crate::engine::Engine;
use js_sys::{Object, Reflect};
use raa_core::{GpuContext, RaaError};
use raa_ui::{SharedUi, UiBrick};
use raa_web::FrameInput;
use wasm_bindgen::prelude::*;
use crate::baseline::BaselineEngine;

use crate::engine::InstallCtx;
use crate::state::EngineState;

pub(crate) fn install(_: &mut InstallCtx<'_>) -> Result<(), RaaError> {
    Ok(())
}
pub(crate) fn frame(_: &mut EngineState, _: &GpuContext, _: &FrameInput) -> Result<(), RaaError> {
    Ok(())
}

fn stream_error(e: raa_ui_stream::StreamError) -> JsValue {
    js_err(&api_error(INVALID_ARGUMENT, format!("ui stream: {e}")))
}

fn not_init() -> JsValue {
    js_err(&api_error(INVALID_ARGUMENT, "uiInit() has not been called"))
}

/// The methods below are shared by `Engine` and `BaselineEngine` (crate::baseline): both hold
/// `ui`, `ui_core` and `live_runtime()`.
macro_rules! ui_brick_api {
    ($ty:ident) => {
#[wasm_bindgen]
impl $ty {
    /// Creates the UI brick (pipelines, pools) and installs it as the overlay of every
    /// presented frame. Call at load, not during play. Idempotent.
    #[wasm_bindgen(js_name = uiInit)]
    pub fn ui_init(&mut self) -> Result<(), JsValue> {
        if self.ui.is_some() {
            return Ok(());
        }
        let runtime = self.live_runtime()?;
        let brick = UiBrick::new(
            runtime.gpu().device(),
            runtime.gpu().queue(),
            runtime.surface_format(),
        );
        let shared = std::rc::Rc::new(std::cell::RefCell::new(brick));
        runtime.set_present_overlay(Some(Box::new(SharedUi(shared.clone()))));
        self.ui = Some(shared);
        Ok(())
    }

    /// Removes the overlay and frees the brick's GPU resources.
    #[wasm_bindgen(js_name = uiDispose)]
    pub fn ui_dispose(&mut self) -> Result<(), JsValue> {
        if self.ui.take().is_some() {
            self.live_runtime()?.set_present_overlay(None);
        }
        Ok(())
    }

    /// Adds or replaces an asset block (`ASSET` section of the stream contract); returns its handle.
    #[wasm_bindgen(js_name = uiSetAsset)]
    pub fn ui_set_asset(&mut self, block: &[u32]) -> Result<u32, JsValue> {
        self.live_runtime()?;
        let ui = self.ui.as_ref().ok_or_else(not_init)?;
        ui.borrow_mut().set_asset(block).map_err(stream_error)
    }

    #[wasm_bindgen(js_name = uiReleaseAsset)]
    pub fn ui_release_asset(&mut self, handle: u32) -> Result<bool, JsValue> {
        let ui = self.ui.as_ref().ok_or_else(not_init)?;
        Ok(ui.borrow_mut().release_asset(handle))
    }

    /// Uploads a dirty rect `[page, x, y, w, h]` of the MSDF atlas with its RGBA8 bytes.
    #[wasm_bindgen(js_name = uiAtlasRect)]
    pub fn ui_atlas_rect(&mut self, rect: &[u32], bytes: &[u8]) -> Result<(), JsValue> {
        self.live_runtime()?;
        let ui = self.ui.as_ref().ok_or_else(not_init)?;
        ui.borrow_mut().atlas_rect(rect, bytes).map_err(stream_error)
    }

    /// Stages the frame command buffer drawn at every present from now on.
    #[wasm_bindgen(js_name = uiSubmitFrame)]
    pub fn ui_submit_frame(&mut self, words: &[u32]) -> Result<(), JsValue> {
        self.live_runtime()?;
        let ui = self.ui.as_ref().ok_or_else(not_init)?;
        ui.borrow_mut().submit_frame(words).map_err(stream_error)
    }

    /// Whether every pipeline created so far is compiled (always true without `setAsyncPipelines`). The brick's pipelines are
    /// created in `uiInit`; with async pipelines a draw using a still-compiling one is skipped, so a host awaits this at load.
    #[wasm_bindgen(js_name = uiPipelinesReady)]
    pub fn ui_pipelines_ready(&self) -> bool {
        wgpu::webgpu::async_pipelines::stats().pending == 0
    }

    /// Presents one frame with only the UI over a flat colour `[r, g, b]` (0..1, linear): the graph does not run. For a loading
    /// screen that must keep moving while the scene's pipelines compile.
    #[wasm_bindgen(js_name = uiPresentOnly)]
    pub fn ui_present_only(&mut self, r: f64, g: f64, b: f64) -> Result<(), JsValue> {
        self.live_runtime()?
            .present_overlay_only([r, g, b, 1.0])
            .map_err(|e| crate::engine::js_err(&e))
    }

    /// Stops drawing the UI until the next `uiSubmitFrame`.
    #[wasm_bindgen(js_name = uiClear)]
    pub fn ui_clear(&mut self) -> Result<(), JsValue> {
        let ui = self.ui.as_ref().ok_or_else(not_init)?;
        ui.borrow_mut().clear_frame();
        Ok(())
    }

    /// `{framesSubmitted, framesDrawn, draws, missingAssets, bufferGrowths, targetRecreations}`.
    #[wasm_bindgen(js_name = uiStats)]
    pub fn ui_stats(&self) -> Result<JsValue, JsValue> {
        let ui = self.ui.as_ref().ok_or_else(not_init)?;
        let s = ui.borrow().stats();
        let o = Object::new();
        for (k, v) in [
            ("framesSubmitted", s.frames_submitted as f64),
            ("framesDrawn", s.frames_drawn as f64),
            ("draws", f64::from(s.draws)),
            ("missingAssets", f64::from(s.missing_assets)),
            ("bufferGrowths", s.buffer_growths as f64),
            ("targetRecreations", s.target_recreations as f64),
        ] {
            Reflect::set(&o, &k.into(), &v.into()).expect("fresh object");
        }
        Ok(o.into())
    }
}
    };
}
ui_brick_api!(Engine);
ui_brick_api!(BaselineEngine);
