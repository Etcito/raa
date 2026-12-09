//! The UI runtime API: uaa's `createUi` in Rust (`raa-ui-core`) feeding the UI brick inside the wasm, so a UI frame never
//! crosses the JS boundary (no per-frame copy of the command buffer). The host keeps the DOM events and the asset/font fetches.
//! `uiCoreCreate` (document, assets, fonts) -> per frame `uiCoreBind` / `uiCoreUpdate` / `uiCoreRender`.
use crate::convert::{api_error, INVALID_ARGUMENT};
use crate::engine::{js_err, Engine, InstallCtx};
use crate::state::EngineState;
use js_sys::{Array, Float64Array, Object, Reflect, Uint8Array};
use raa_core::{GpuContext, RaaError};
use raa_ui::UiBrick;
use raa_ui_core::asset_types::UiAsset;
use raa_ui_core::common::UaaError;
use raa_ui_core::doc_types::{NavDir, WidgetType};
use raa_ui_core::fonts::font_from_bytes;
use raa_ui_core::layout::{SafeArea, Viewport};
use raa_ui_core::lower::{LowerError, LowerSink};
use raa_ui_core::ui::{Fonts, PointerPhase, PropsPatch, UiCore, UiEvent, UiInput, UiOptions};
use raa_ui_core::validate_asset::parse_ui_asset_text;
use raa_ui_core::validate_doc::load_ui_doc_text;
use raa_web::FrameInput;
use std::collections::HashMap;
use wasm_bindgen::prelude::*;
use crate::baseline::BaselineEngine;

pub(crate) fn install(_: &mut InstallCtx<'_>) -> Result<(), RaaError> {
    Ok(())
}
pub(crate) fn frame(_: &mut EngineState, _: &GpuContext, _: &FrameInput) -> Result<(), RaaError> {
    Ok(())
}

fn bad(msg: impl Into<String>) -> JsValue {
    js_err(&api_error(INVALID_ARGUMENT, msg))
}

fn uaa(e: &UaaError) -> JsValue {
    let msg = format!("{}: {}", e.code.as_str(), e);
    js_err(&api_error(INVALID_ARGUMENT, msg))
}

fn lower(e: &LowerError) -> JsValue {
    match e {
        LowerError::Uaa(u) => uaa(u),
        LowerError::Stream(s) => bad(format!("ui stream: {s}")),
    }
}

fn get(o: &JsValue, k: &str) -> JsValue {
    Reflect::get(o, &k.into()).unwrap_or(JsValue::UNDEFINED)
}

fn num(o: &JsValue, k: &str, default: f64) -> f64 {
    get(o, k).as_f64().unwrap_or(default)
}

fn viewport_of(o: &JsValue) -> Result<Viewport, JsValue> {
    let width = get(o, "width").as_f64().ok_or_else(|| bad("viewport.width must be a number"))?;
    let height = get(o, "height").as_f64().ok_or_else(|| bad("viewport.height must be a number"))?;
    let pixel_ratio = num(o, "pixelRatio", 1.0);
    let s = get(o, "safeArea");
    let safe_area = if s.is_object() {
        SafeArea { top: num(&s, "top", 0.0), right: num(&s, "right", 0.0), bottom: num(&s, "bottom", 0.0), left: num(&s, "left", 0.0) }
    } else {
        SafeArea { top: 0.0, right: 0.0, bottom: 0.0, left: 0.0 }
    };
    Ok(Viewport { width, height, pixel_ratio, safe_area })
}

/// The sink of the core inside the wasm: asset blocks and atlas rects go straight into the brick.
struct BrickSink<'a> {
    brick: &'a mut UiBrick,
    error: Option<raa_ui_stream::StreamError>,
}

impl LowerSink for BrickSink<'_> {
    fn set_asset(&mut self, block: &[u32]) {
        if let Err(e) = self.brick.set_asset(block) {
            self.error.get_or_insert(e);
        }
    }
    fn atlas_rect(&mut self, rect: [u32; 5], bytes: &[u8]) {
        if let Err(e) = self.brick.atlas_rect(&rect, bytes) {
            self.error.get_or_insert(e);
        }
    }
    fn image_texture(&mut self, id: u32, width: u32, height: u32, mips: u32) {
        self.brick.image_texture(id, width, height, mips);
    }
    fn image_level(&mut self, id: u32, level: u32, bytes: &[u8]) {
        if let Err(e) = self.brick.image_level(id, level, bytes) {
            self.error.get_or_insert(e);
        }
    }
}

fn not_created() -> JsValue {
    bad("uiCoreCreate() has not been called")
}

fn event_object(e: &UiEvent) -> JsValue {
    let o = Object::new();
    let set = |k: &str, v: JsValue| {
        Reflect::set(&o, &k.into(), &v).expect("fresh object");
    };
    let opt = |v: &Option<String>| v.as_deref().map_or(JsValue::NULL, JsValue::from_str);
    match e {
        UiEvent::Action { screen, widget, action } => {
            set("kind", "action".into());
            set("screen", screen.as_str().into());
            set("widget", widget.as_str().into());
            set("action", action.as_str().into());
        }
        UiEvent::Back { screen } => {
            set("kind", "back".into());
            set("screen", screen.as_str().into());
        }
        UiEvent::Focus { screen, widget } => {
            set("kind", "focus".into());
            set("screen", screen.as_str().into());
            set("widget", opt(widget));
        }
        UiEvent::Screen { from, to } => {
            set("kind", "screen".into());
            set("from", opt(from));
            set("to", to.as_str().into());
        }
        UiEvent::Change { screen, widget, action, value, code } => {
            set("kind", "change".into());
            set("screen", screen.as_str().into());
            set("widget", widget.as_str().into());
            set("action", action.as_str().into());
            set("value", (*value).into());
            if let Some(code) = code {
                set("code", code.as_str().into());
            }
        }
        UiEvent::Capture { screen, widget, action, on } => {
            set("kind", "capture".into());
            set("screen", screen.as_str().into());
            set("widget", widget.as_str().into());
            set("action", action.as_str().into());
            set("on", (*on).into());
        }
    }
    o.into()
}

fn type_name(t: WidgetType) -> &'static str {
    t.as_str()
}

/// The Brotli-compressed stream of a WOFF2 file: inflate it (`DecompressionStream('brotli')`) and pass the result as
/// `decompressed` of the font entry of `uiCoreCreate`.
#[wasm_bindgen(js_name = uiWoff2Stream)]
pub fn ui_woff2_stream(bytes: &[u8]) -> Result<Uint8Array, JsValue> {
    let s = raa_ui_core::woff2::woff2_compressed_stream(bytes).map_err(|e| uaa(&e))?;
    Ok(Uint8Array::from(s.as_slice()))
}

/// The methods below are shared by `Engine` and `BaselineEngine` (crate::baseline): both hold
/// `ui`, `ui_core` and `live_runtime()`.
macro_rules! ui_core_api {
    ($ty:ident) => {
#[wasm_bindgen]
impl $ty {
    /// Creates the UI runtime from a validated document text, the asset texts (`.ui.json`) it lists and the fonts.
    /// `config`: `{doc: string, assets: string[], fonts: {family, weight, bytes: Uint8Array, decompressed?: Uint8Array}[],
    /// viewport: {width, height, pixelRatio, safeArea?}, nowMs?, atlasRangePx?}`. `atlasRangePx` (default 16) is the single
    /// MSDF range setting: 16 keeps outlines up to about 3 px clean, 8 is the old renderer's value.
    /// Initialises the brick when needed. Replaces a previous runtime.
    #[wasm_bindgen(js_name = uiCoreCreate)]
    pub fn ui_core_create(&mut self, config: JsValue) -> Result<(), JsValue> {
        self.ui_init()?;
        let mut assets: HashMap<String, UiAsset> = HashMap::new();
        for a in Array::from(&get(&config, "assets")).iter() {
            let text = a.as_string().ok_or_else(|| bad("assets must be an array of .ui.json texts"))?;
            let asset = parse_ui_asset_text(&text).map_err(|e| uaa(&e))?;
            assets.insert(asset.id.clone(), asset);
        }
        let doc_text = get(&config, "doc").as_string().ok_or_else(|| bad("doc must be the text of a .ui-doc.json"))?;
        let doc = load_ui_doc_text(&doc_text, &assets).map_err(|e| uaa(&e))?;
        let mut fonts = Fonts::default();
        for f in Array::from(&get(&config, "fonts")).iter() {
            let family = get(&f, "family").as_string();
            let weight = get(&f, "weight").as_f64().map(|w| w as u32);
            let bytes = Uint8Array::new(&get(&f, "bytes")).to_vec();
            let sfnt = if raa_ui_core::woff2::is_woff2(&bytes) {
                let inflated = get(&f, "decompressed");
                if inflated.is_undefined() {
                    return Err(bad("a WOFF2 font needs `decompressed` (inflate uiWoff2Stream(bytes))"));
                }
                let inflated = Uint8Array::new(&inflated).to_vec();
                raa_ui_core::woff2::decode_woff2(&bytes, &move |_| Ok(inflated.clone())).map_err(|e| uaa(&e))?
            } else {
                bytes
            };
            fonts.insert(font_from_bytes(&sfnt, family.as_deref(), weight).map_err(|e| uaa(&e))?);
        }
        let viewport = viewport_of(&get(&config, "viewport"))?;
        let mut opts = UiOptions::default();
        let images = get(&config, "images");
        if !images.is_undefined() && !images.is_null() {
            for im in Array::from(&images).iter() {
                let file = get(&im, "file").as_string().ok_or_else(|| bad("images[].file must be a string"))?;
                let width = get(&im, "width").as_f64().unwrap_or(0.0) as usize;
                let height = get(&im, "height").as_f64().unwrap_or(0.0) as usize;
                let rgba = Uint8Array::new(&get(&im, "rgba")).to_vec();
                if width == 0 || height == 0 || rgba.len() != width * height * 4 {
                    return Err(bad(format!("images[] '{file}': rgba must be width * height * 4 bytes")));
                }
                opts.images.insert(file, raa_ui_core::common::ImageData { width, height, rgba });
            }
        }
        if let Some(r) = get(&config, "atlasRangePx").as_f64() {
            opts.atlas_range_px = r;
        }
        if let Some(b) = get(&config, "glyphBudget").as_f64() {
            opts.glyph_budget = if b.is_finite() { Some(b.max(0.0) as usize) } else { None };
        }
        if let Some(c) = get(&config, "warmCharset").as_string() {
            opts.warm_charset = c;
        }
        self.ui_core = Some(UiCore::new(&doc, assets, fonts, viewport, num(&config, "nowMs", 0.0), opts).map_err(|e| uaa(&e))?);
        Ok(())
    }

    #[wasm_bindgen(js_name = uiCoreDestroy)]
    pub fn ui_core_destroy(&mut self) {
        if let Some(mut c) = self.ui_core.take() {
            c.destroy();
        }
        if let Some(ui) = &self.ui {
            ui.borrow_mut().clear_frame();
        }
    }

    /// After a GPU device loss: `uiDispose()`, `uiInit()` on the new device, then this re-sends the resident assets and atlas pages
    /// from the runtime's CPU mirrors (nothing is regenerated) and submits the current frame again.
    #[wasm_bindgen(js_name = uiCoreReplay)]
    pub fn ui_core_replay(&mut self) -> Result<(), JsValue> {
        self.live_runtime()?;
        let core = self.ui_core.as_mut().ok_or_else(not_created)?;
        let ui = self.ui.as_ref().ok_or_else(not_created)?;
        let mut brick = ui.borrow_mut();
        let mut sink = BrickSink { brick: &mut brick, error: None };
        core.replay(&mut sink);
        if let Some(e) = sink.error {
            return Err(bad(format!("ui stream: {e}")));
        }
        let changed = core.render(&mut sink).map_err(|e| lower(&e))?;
        if let Some(e) = sink.error {
            return Err(bad(format!("ui stream: {e}")));
        }
        if changed {
            brick.submit_frame(core.frame()).map_err(|e| bad(format!("ui stream: {e}")))?;
        }
        Ok(())
    }

    /// Makes the next `uiCoreRender` lower and submit again (after `uiClear`, or a resize of the canvas the host handles itself).
    #[wasm_bindgen(js_name = uiCoreInvalidate)]
    pub fn ui_core_invalidate(&mut self) -> Result<(), JsValue> {
        self.ui_core.as_mut().ok_or_else(not_created)?.invalidate();
        Ok(())
    }

    /// Load-time warm-up, to await before the first frame: every asset of the document is prepared and uploaded, every
    /// MSDF glyph of the document's texts (plus `warmCharset` for every font) is generated and uploaded. Returns
    /// `{assets, glyphs, pages}`. The host then waits for `uiPipelinesReady()` (async pipeline mode) before it starts drawing.
    /// Queues the glyphs of the listed screens for [`Self::ui_core_warm_step`] (the order given; screens already queued or warmed are skipped).
    #[wasm_bindgen(js_name = uiCoreWarmEnqueue)]
    pub fn ui_core_warm_enqueue(&mut self, screens: Array) -> Result<(), JsValue> {
        let core = self.ui_core.as_mut().ok_or_else(not_created)?;
        let ids: Vec<String> = screens.iter().filter_map(|v| v.as_string()).collect();
        core.warm_enqueue(Some(&ids));
        Ok(())
    }

    /// Prepares up to `max_glyphs` queued glyphs and uploads them; returns the glyphs still queued (0 = nothing left).
    #[wasm_bindgen(js_name = uiCoreWarmStep)]
    pub fn ui_core_warm_step(&mut self, max_glyphs: u32) -> Result<u32, JsValue> {
        self.live_runtime()?;
        let core = self.ui_core.as_mut().ok_or_else(not_created)?;
        let ui = self.ui.as_ref().ok_or_else(not_created)?;
        let mut brick = ui.borrow_mut();
        let mut sink = BrickSink { brick: &mut brick, error: None };
        let left = core
            .warm_step(&mut sink, max_glyphs as usize)
            .map_err(|e| lower(&e))?;
        if let Some(e) = sink.error {
            return Err(bad(format!("ui stream: {e}")));
        }
        Ok(left as u32)
    }

    #[wasm_bindgen(js_name = uiCoreWarmup)]
    pub fn ui_core_warmup(&mut self, screens: Option<Array>) -> Result<JsValue, JsValue> {
        self.live_runtime()?;
        let core = self.ui_core.as_mut().ok_or_else(not_created)?;
        let ui = self.ui.as_ref().ok_or_else(not_created)?;
        let mut brick = ui.borrow_mut();
        let mut sink = BrickSink { brick: &mut brick, error: None };
        let ids: Option<Vec<String>> = screens.map(|a| a.iter().filter_map(|v| v.as_string()).collect());
        let r = core
            .warmup_screens(&mut sink, ids.as_deref())
            .map_err(|e| lower(&e))?;
        if let Some(e) = sink.error {
            return Err(bad(format!("ui stream: {e}")));
        }
        let o = Object::new();
        for (k, v) in [("assets", r.assets), ("glyphs", r.glyphs), ("pages", r.pages)] {
            Reflect::set(&o, &k.into(), &(v as f64).into()).expect("fresh object");
        }
        Ok(o.into())
    }

    /// Lowers the current screen and hands the frame to the brick (drawn at every present from now on). Allocation-light:
    /// nothing crosses the JS boundary.
    #[wasm_bindgen(js_name = uiCoreRender)]
    pub fn ui_core_render(&mut self) -> Result<bool, JsValue> {
        // A lost device refuses with a typed `core.gpu` instead of panicking inside wgpu.
        self.live_runtime()?;
        let core = self.ui_core.as_mut().ok_or_else(not_created)?;
        let ui = self.ui.as_ref().ok_or_else(not_created)?;
        let mut brick = ui.borrow_mut();
        let mut sink = BrickSink { brick: &mut brick, error: None };
        // A frame whose inputs did not change is not lowered again: the brick keeps drawing the one it has.
        let changed = core.render(&mut sink).map_err(|e| lower(&e))?;
        if let Some(e) = sink.error {
            return Err(bad(format!("ui stream: {e}")));
        }
        if changed {
            brick.submit_frame(core.frame()).map_err(|e| bad(format!("ui stream: {e}")))?;
        }
        Ok(changed)
    }

    #[wasm_bindgen(js_name = uiCoreUpdate)]
    pub fn ui_core_update(&mut self, now_ms: f64) -> Result<(), JsValue> {
        self.ui_core.as_mut().ok_or_else(not_created)?.update(now_ms);
        Ok(())
    }

    /// `viewport`: `{width, height, pixelRatio, safeArea?}` in CSS px.
    #[wasm_bindgen(js_name = uiCoreResize)]
    pub fn ui_core_resize(&mut self, viewport: JsValue) -> Result<(), JsValue> {
        let v = viewport_of(&viewport)?;
        self.ui_core.as_mut().ok_or_else(not_created)?.resize(v);
        Ok(())
    }

    #[wasm_bindgen(js_name = uiCoreShow)]
    pub fn ui_core_show(&mut self, screen: &str, animate: bool) -> Result<(), JsValue> {
        self.ui_core.as_mut().ok_or_else(not_created)?.show(screen, animate).map_err(|e| uaa(&e))
    }

    /// Merges runtime props into a widget: `{text?: string | Record<slotId, string>, value?, disabled?, visible?, opacity?, fill?}`.
    #[wasm_bindgen(js_name = uiCoreSet)]
    pub fn ui_core_set(&mut self, widget: &str, props: JsValue) -> Result<(), JsValue> {
        let mut p = PropsPatch::default();
        let t = get(&props, "text");
        if let Some(s) = t.as_string() {
            p.text = Some(s);
        } else if t.is_object() {
            let o: &Object = t.unchecked_ref();
            p.slot_text = Some(
                Object::entries(o)
                    .iter()
                    .map(|e| {
                        let e = Array::from(&e);
                        (e.get(0).as_string().unwrap_or_default(), e.get(1).as_string().unwrap_or_default())
                    })
                    .collect(),
            );
        }
        p.value = get(&props, "value").as_f64();
        p.disabled = get(&props, "disabled").as_bool();
        p.visible = get(&props, "visible").as_bool();
        p.opacity = get(&props, "opacity").as_f64();
        p.fill = get(&props, "fill").as_string();
        self.ui_core.as_mut().ok_or_else(not_created)?.set(widget, p).map_err(|e| uaa(&e))
    }

    /// Pushes the values the document binds to (`uiCoreValueNames()` order, row 0). A push without changes allocates nothing.
    #[wasm_bindgen(js_name = uiCoreBind)]
    pub fn ui_core_bind(&mut self, values: &Float64Array, rows: JsValue) -> Result<(), JsValue> {
        let v = values.to_vec();
        let rows = if rows.is_object() {
            let o: &Object = rows.unchecked_ref();
            Some(
                Object::entries(o)
                    .iter()
                    .map(|e| {
                        let e = Array::from(&e);
                        (e.get(0).as_string().unwrap_or_default(), e.get(1).as_f64().unwrap_or(0.0))
                    })
                    .collect::<HashMap<String, f64>>(),
            )
        } else {
            None
        };
        self.ui_core.as_mut().ok_or_else(not_created)?.bind(&v, rows.as_ref());
        Ok(())
    }

    /// Value names the last push had no slot for (they read as 0).
    #[wasm_bindgen(js_name = uiCoreUnbound)]
    pub fn ui_core_unbound(&self) -> Result<Array, JsValue> {
        Ok(self.ui_core.as_ref().ok_or_else(not_created)?.unbound_values().iter().map(|s| JsValue::from_str(s)).collect())
    }

    #[wasm_bindgen(js_name = uiCoreValueNames)]
    pub fn ui_core_value_names(&self) -> Result<Array, JsValue> {
        Ok(self.ui_core.as_ref().ok_or_else(not_created)?.value_names().iter().map(|s| JsValue::from_str(s)).collect())
    }

    /// `kind`: 'nav' (`arg` = up|down|left|right), 'activate' (`arg` = down|up), 'back', 'pointer' (`arg` = move|down|up|leave;
    /// x, y in CSS px), 'capture' (`arg` = the key code a capturing keycapture widget receives, '' cancels).
    #[wasm_bindgen(js_name = uiCoreInput)]
    pub fn ui_core_input(&mut self, kind: &str, arg: &str, x: f64, y: f64) -> Result<(), JsValue> {
        if kind == "capture" {
            self.ui_core.as_mut().ok_or_else(not_created)?.capture(arg);
            return Ok(());
        }
        let input = match kind {
            "nav" => UiInput::Nav(match arg {
                "up" => NavDir::Up,
                "down" => NavDir::Down,
                "left" => NavDir::Left,
                "right" => NavDir::Right,
                o => return Err(bad(format!("unknown nav direction '{o}'"))),
            }),
            "activate" => UiInput::Activate { down: arg == "down" },
            "back" => UiInput::Back,
            "pointer" => UiInput::Pointer {
                phase: match arg {
                    "move" => PointerPhase::Move,
                    "down" => PointerPhase::Down,
                    "up" => PointerPhase::Up,
                    "leave" => PointerPhase::Leave,
                    o => return Err(bad(format!("unknown pointer phase '{o}'"))),
                },
                x,
                y,
            },
            o => return Err(bad(format!("unknown input kind '{o}'"))),
        };
        self.ui_core.as_mut().ok_or_else(not_created)?.input(input);
        Ok(())
    }

    /// The events since the last call: `{kind: 'action'|'back'|'focus'|'screen'|'change'|'capture', ...}`.
    #[wasm_bindgen(js_name = uiCoreEvents)]
    pub fn ui_core_events(&mut self) -> Result<Array, JsValue> {
        Ok(self.ui_core.as_mut().ok_or_else(not_created)?.take_events().iter().map(event_object).collect())
    }

    #[wasm_bindgen(js_name = uiCoreScreen)]
    pub fn ui_core_screen(&self) -> Result<String, JsValue> {
        Ok(self.ui_core.as_ref().ok_or_else(not_created)?.screen_id().to_string())
    }

    #[wasm_bindgen(js_name = uiCoreFocused)]
    pub fn ui_core_focused(&self) -> Result<Option<String>, JsValue> {
        Ok(self.ui_core.as_ref().ok_or_else(not_created)?.focused().map(str::to_string))
    }

    /// The keycapture widget waiting for a key (after its `capture` event with `on: true`), or undefined.
    #[wasm_bindgen(js_name = uiCoreCapturing)]
    pub fn ui_core_capturing(&self) -> Result<Option<String>, JsValue> {
        Ok(self.ui_core.as_ref().ok_or_else(not_created)?.capturing().map(str::to_string))
    }

    #[wasm_bindgen(js_name = uiCoreStateOf)]
    pub fn ui_core_state_of(&self, widget: &str) -> Result<String, JsValue> {
        let s = self.ui_core.as_ref().ok_or_else(not_created)?.state_of(widget).map_err(|e| uaa(&e))?;
        Ok(s.as_str().to_string())
    }

    /// `[x, y, w, h]` in CSS px, or undefined when hidden or on another screen.
    #[wasm_bindgen(js_name = uiCoreRect)]
    pub fn ui_core_rect(&self, widget: &str) -> Result<Option<Vec<f64>>, JsValue> {
        let r = self.ui_core.as_ref().ok_or_else(not_created)?.rect_of(widget).map_err(|e| uaa(&e))?;
        Ok(r.map(|r| vec![r.x, r.y, r.w, r.h]))
    }

    /// The topmost widget at a point in CSS px (the editor's picking).
    #[wasm_bindgen(js_name = uiCoreHit)]
    pub fn ui_core_hit(&self, x: f64, y: f64) -> Result<Option<String>, JsValue> {
        Ok(self.ui_core.as_ref().ok_or_else(not_created)?.hit_test(x, y))
    }

    /// The laid-out widgets of the current screen in paint order, `{id, type, x, y, w, h}` in CSS px: the data of the
    /// editor's Layers panel and selection handles (multiply by the pixel ratio for canvas px).
    #[wasm_bindgen(js_name = uiCoreElements)]
    pub fn ui_core_elements(&self) -> Result<Array, JsValue> {
        let core = self.ui_core.as_ref().ok_or_else(not_created)?;
        Ok(core
            .elements()
            .into_iter()
            .map(|(id, t, r)| {
                let o = Object::new();
                for (k, v) in [("id", JsValue::from_str(&id)), ("type", type_name(t).into()), ("x", r.x.into()), ("y", r.y.into()), ("w", r.w.into()), ("h", r.h.into())] {
                    Reflect::set(&o, &k.into(), &v).expect("fresh object");
                }
                JsValue::from(o)
            })
            .collect())
    }
}
    };
}
ui_core_api!(Engine);
ui_core_api!(BaselineEngine);
