//! The frame-time quality governor (crate `raa-governor`) for JS: `new QualityGovernor({targetMs, levels, ...})`, then one
//! `push(frameMs)` per frame, which answers the new ladder level when it changes (else -1). It needs no engine: a game's
//! settings host owns it and applies what a level means (render scale, option steps) through the engine's setters.
use crate::engine::InstallCtx;
use crate::state::EngineState;
use js_sys::{Object, Reflect};
use raa_core::{GpuContext, RaaError};
use raa_governor::{Decision, Governor, GovernorConfig};
use raa_web::FrameInput;
use wasm_bindgen::prelude::*;

pub(crate) fn install(_: &mut InstallCtx<'_>) -> Result<(), RaaError> {
    Ok(())
}
pub(crate) fn frame(_: &mut EngineState, _: &GpuContext, _: &FrameInput) -> Result<(), RaaError> {
    Ok(())
}

fn num(o: &JsValue, key: &str) -> Option<f64> {
    Reflect::get(o, &JsValue::from_str(key)).ok().and_then(|v| v.as_f64())
}

fn clamp_u(v: f64, max: f64) -> f64 {
    if v.is_finite() { v.round().clamp(0.0, max) } else { 0.0 }
}

/// Frame-time governor: steps a quality ladder (0 = cheapest) to hold a frame budget, with hysteresis and no oscillation.
#[wasm_bindgen(js_name = QualityGovernor)]
pub struct QualityGovernor {
    inner: Governor,
}

#[wasm_bindgen(js_class = QualityGovernor)]
impl QualityGovernor {
    /// `{targetMs, levels, min?, max?, start?, window?, downPermille?, upPermille?, upWindows?, settleWindows?,
    /// probeWindows?, retryGainPermille?, emergencyMs?, emergencyFrames?}`; defaults: window 30, down 950, up 720, upWindows 3,
    /// settle 1, probe 6, retry 150, fast descent after 2 frames above max(1.5 x budget, 33.3 ms) (emergencyMs 0 = off), the
    /// whole ladder starting at the top.
    #[wasm_bindgen(constructor)]
    pub fn new(options: JsValue) -> Result<QualityGovernor, JsValue> {
        let target = num(&options, "targetMs").ok_or_else(|| JsValue::from_str("QualityGovernor: targetMs is required"))?;
        let levels = num(&options, "levels").ok_or_else(|| JsValue::from_str("QualityGovernor: levels is required"))?;
        if !(target.is_finite() && target > 0.0) {
            return Err(JsValue::from_str("QualityGovernor: targetMs must be a positive number"));
        }
        let mut cfg = GovernorConfig::for_target((target * 1000.0).round() as u32, clamp_u(levels, 255.0) as u8);
        let u8_of = |k: &str, d: u8| num(&options, k).map(|v| clamp_u(v, 255.0) as u8).unwrap_or(d);
        let u16_of = |k: &str, d: u16| num(&options, k).map(|v| clamp_u(v, 65535.0) as u16).unwrap_or(d);
        cfg.min = u8_of("min", cfg.min);
        cfg.max = u8_of("max", cfg.max);
        cfg.start = u8_of("start", cfg.max);
        cfg.window = u16_of("window", cfg.window);
        cfg.down_permille = u16_of("downPermille", cfg.down_permille);
        cfg.up_permille = u16_of("upPermille", cfg.up_permille);
        cfg.up_windows = u8_of("upWindows", cfg.up_windows);
        cfg.settle_windows = u8_of("settleWindows", cfg.settle_windows);
        cfg.probe_windows = u8_of("probeWindows", cfg.probe_windows);
        cfg.retry_gain_permille = u16_of("retryGainPermille", cfg.retry_gain_permille);
        if let Some(ms) = num(&options, "emergencyMs") {
            cfg.emergency_us = if ms.is_finite() && ms > 0.0 { (ms * 1000.0).round().min(u32::MAX as f64) as u32 } else { 0 };
        }
        cfg.emergency_frames = u8_of("emergencyFrames", cfg.emergency_frames);
        let inner = Governor::new(cfg).map_err(|e| JsValue::from_str(&format!("QualityGovernor: {e}")))?;
        Ok(QualityGovernor { inner })
    }

    /// One frame's GPU-bound time in ms; the new level when it changes, else -1.
    pub fn push(&mut self, frame_ms: f64) -> i32 {
        let us = if frame_ms.is_finite() { (frame_ms * 1000.0).round().clamp(0.0, u32::MAX as f64) as u32 } else { 0 };
        match self.inner.push(us) {
            Decision::Hold => -1,
            Decision::Down(l) | Decision::Up(l) => l as i32,
        }
    }

    #[wasm_bindgen(getter)]
    pub fn level(&self) -> u32 {
        self.inner.level() as u32
    }

    /// The host sets the level (a preset change): the window restarts, recorded failures stay.
    #[wasm_bindgen(js_name = setLevel)]
    pub fn set_level(&mut self, level: u32) {
        self.inner.set_level(level.min(255) as u8)
    }

    /// A new scene: the level is set and the recorded failures are forgotten.
    pub fn reset(&mut self, level: u32) {
        self.inner.reset(level.min(255) as u8)
    }

    /// `{p90Ms, windows, stepsDown, stepsUp, failures, overBudget, level}`.
    pub fn stats(&self) -> Object {
        let s = self.inner.stats();
        let o = Object::new();
        let set = |k: &str, v: JsValue| {
            let _ = Reflect::set(&o, &JsValue::from_str(k), &v);
        };
        set("p90Ms", JsValue::from_f64(s.p90_us as f64 / 1000.0));
        set("windows", JsValue::from_f64(s.windows as f64));
        set("stepsDown", JsValue::from_f64(s.steps_down as f64));
        set("stepsUp", JsValue::from_f64(s.steps_up as f64));
        set("failures", JsValue::from_f64(s.failures as f64));
        set("overBudget", JsValue::from_bool(s.over_budget));
        set("emergencies", JsValue::from_f64(s.emergencies as f64));
        set("level", JsValue::from_f64(self.inner.level() as f64));
        o
    }
}
