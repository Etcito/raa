//! Port of uaa `src/runtime/ui.ts` (`createUi`): the UI host state (screens, focus, display states, events, animation time),
//! the draw list and the lowering to the UI stream, in one object the wasm glue wraps. TypeScript keeps only the DOM events.
use crate::anim::{
    AnimContext, AnimDirection, AnimSample, IDENTITY_SAMPLE, ViewportSize, anim_done,
    combine_samples, sample_anim,
};
use crate::asset_types::{UiAsset, UiStateName};
use crate::bind::{BIND_RELAYOUT, BindSource, Binder, WidgetProps, create_binder};
use crate::common::{UaaError, UaaErrorCode};
use crate::doc_types::{
    AnimSpec, NavDir, Screen, UiDoc, Widget, WidgetType, from_json, slider_snap, stepper_index,
    stepper_step,
};
use crate::draw_list::{DrawListInput, DrawScratch, FontLookup, ScreenTables};
use crate::fast_hash::{FastMap, FastSet};
use crate::focus::{WidgetFlags, doc_disabled, initial_focus, is_focusable, next_focus};
use crate::fonts::{Font, UiFont};
use crate::layout::{LayoutResult, Rect, Viewport, layout_screen};
use crate::lower::{ATLAS_RANGE_PX, LowerError, LowerSink, Lowerer};
use raa_ui_stream::{FrameLayout, FrameWriter};
use std::collections::HashMap;

/// The registry of loaded fonts (uaa `FontRegistry.get`).
#[derive(Default)]
pub struct Fonts {
    /// family -> (weight, font): a lookup by `&str` allocates nothing.
    fonts: FastMap<String, Vec<(u32, Font)>>,
}

impl Fonts {
    pub fn insert(&mut self, font: Font) {
        let list = self.fonts.entry(font.family().to_string()).or_default();
        list.retain(|(w, _)| *w != font.weight());
        list.push((font.weight(), font));
    }
    pub fn len(&self) -> usize {
        self.fonts.values().map(Vec::len).sum()
    }
    pub fn is_empty(&self) -> bool {
        self.fonts.is_empty()
    }
}

impl FontLookup for Fonts {
    fn get(&self, family: &str, weight: u32) -> Option<&dyn UiFont> {
        self.fonts
            .get(family)?
            .iter()
            .find(|(w, _)| *w == weight)
            .map(|(_, f)| f as &dyn UiFont)
    }
}

/// What [`UiCore::warmup`] prepared.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WarmupReport {
    pub assets: usize,
    pub glyphs: usize,
    pub pages: usize,
}

/// Events the host drains with [`UiCore::take_events`].
#[derive(Debug, Clone, PartialEq)]
pub enum UiEvent {
    Action {
        screen: String,
        widget: String,
        action: String,
    },
    Back {
        screen: String,
    },
    Focus {
        screen: String,
        widget: Option<String>,
    },
    Screen {
        from: Option<String>,
        to: String,
    },
    /// An option widget (toggle, stepper, slider, keycapture) asks the host for a new value: the toggle's 0 or 1, the
    /// stepper's option index, the slider's snapped value, or 0 and the captured `code` of a keycapture.
    Change {
        screen: String,
        widget: String,
        action: String,
        value: f64,
        code: Option<String>,
    },
    /// A keycapture widget starts (on) or stops waiting for a key.
    Capture {
        screen: String,
        widget: String,
        action: String,
        on: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PointerPhase {
    Move,
    Down,
    Up,
    Leave,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum UiInput {
    Nav(NavDir),
    Activate { down: bool },
    Back,
    Pointer { phase: PointerPhase, x: f64, y: f64 },
}

/// Runtime overrides of one widget (`ui.set`): only the fields given change.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PropsPatch {
    pub text: Option<String>,
    pub slot_text: Option<Vec<(String, String)>>,
    pub value: Option<f64>,
    pub disabled: Option<bool>,
    pub visible: Option<bool>,
    pub opacity: Option<f64>,
    pub fill: Option<String>,
}

/// The documented options of the UI core: one place for every setting the hosts expose.
#[derive(Debug, Clone, PartialEq)]
pub struct UiOptions {
    /// The MSDF atlas distance range in px of the 48 px em bitmaps (8 or 16). 16 keeps outlines of up to about 3 px clear of the
    /// shader's range / 2 clamp (a clamped outline fills the whole glyph quad); 8 is the old renderer's value.
    pub atlas_range_px: f64,
    /// The frame buffer capacities (the fixed size of the zero-copy buffer).
    pub frame: FrameLayout,
    /// New MSDF glyphs generated per frame at most (None = unlimited). A glyph met over the budget is drawn by a following frame, so
    /// text the warm-up did not cover never costs one big block (a generation is about 1 to 4 ms).
    pub glyph_budget: Option<usize>,
    /// Characters generated at warm-up for every font of the document besides the texts of the document itself: the digits and
    /// symbols of bound labels. Extend it for text a game sets at runtime.
    pub warm_charset: String,
    /// The decoded images of the document's `image` widgets by their `file`.
    pub images: HashMap<String, crate::common::ImageData>,
}

impl Default for UiOptions {
    fn default() -> Self {
        Self {
            atlas_range_px: ATLAS_RANGE_PX,
            glyph_budget: Some(2),
            warm_charset: "0123456789 .,:;!?/%+-x()".to_string(),
            images: HashMap::new(),
            frame: FrameLayout {
                max_batches: 1024,
                max_instances: 4096,
                max_glyphs: 8192,
                max_paints: 256,
            },
        }
    }
}

#[derive(Clone)]
struct ActiveAnim {
    widget: String,
    /// Which spec of the document it is (identity in uaa): 0 screen enter, 1 screen exit, 2..5 widget enter, exit, focus, press.
    origin: u8,
    spec: AnimSpec,
    start_ms: f64,
    direction: AnimDirection,
}

pub struct UiCore {
    doc: UiDoc,
    assets: FastMap<String, UiAsset>,
    fonts: Fonts,
    images: FastMap<String, crate::common::ImageData>,
    viewport: Viewport,
    now: f64,
    destroyed: bool,
    /// Per screen: widget id -> child-index path.
    index: Vec<FastMap<String, Vec<usize>>>,
    known: FastSet<String>,
    current: usize,
    /// Ids of the current screen's widgets in document order.
    widget_ids: Vec<String>,
    flags: FastMap<String, WidgetFlags>,
    layout: LayoutResult,
    focused: Option<String>,
    hovered: Option<String>,
    pressed: Option<String>,
    /// The keycapture widget waiting for a key.
    capturing: Option<String>,
    /// The slider a pointer press drags, and the last value it reported.
    dragging: Option<String>,
    drag_value: f64,
    anims: Vec<ActiveAnim>,
    pending_to: Option<usize>,
    own_props: FastMap<String, WidgetProps>,
    binder: Option<Binder>,
    bind_names: Vec<String>,
    events: Vec<UiEvent>,
    lowerer: Lowerer,
    frame: Vec<u32>,
    frame_layout: FrameLayout,
    frame_used: usize,
    /// Something the frame shows changed since the last render.
    dirty: bool,
    tables: ScreenTables,
    own_flags: Vec<WidgetFlags>,
    states: FastMap<String, UiStateName>,
    sample_map: FastMap<String, Option<AnimSample>>,
    scratch: DrawScratch,
    warm_charset: String,
    /// Screens whose glyphs are queued or prepared, and the glyphs still to prepare per (family, weight).
    warm_queued: FastSet<usize>,
    warm_queue: std::collections::VecDeque<(String, u32, Vec<char>)>,
}

fn walk<'a>(ws: &'a [Widget], out: &mut Vec<&'a Widget>) {
    for w in ws {
        out.push(w);
        walk(&w.children, out);
    }
}

fn index_screen(ws: &[Widget], path: &mut Vec<usize>, out: &mut FastMap<String, Vec<usize>>) {
    for (i, w) in ws.iter().enumerate() {
        path.push(i);
        out.insert(w.id.clone(), path.clone());
        index_screen(&w.children, path, out);
        path.pop();
    }
}

fn find<'a>(screen: &'a Screen, path: &[usize]) -> &'a Widget {
    let mut ws = &screen.widgets;
    let mut w = &ws[path[0]];
    for &i in &path[1..] {
        ws = &w.children;
        w = &ws[i];
    }
    w
}

fn contains(r: &Rect, x: f64, y: f64) -> bool {
    x >= r.x && x < r.x + r.w && y >= r.y && y < r.y + r.h
}

fn err_ref(path: &str, msg: String) -> UaaError {
    UaaError::new(UaaErrorCode::UiDocRef, path, msg)
}

impl UiCore {
    /// `doc` must already be validated (`validate_doc::load_ui_doc`); the assets are the loaded ones the document lists.
    pub fn new(
        doc_json: &serde_json::Value,
        assets: HashMap<String, UiAsset>,
        fonts: Fonts,
        viewport: Viewport,
        now_ms: f64,
        opts: UiOptions,
    ) -> Result<Self, UaaError> {
        let doc = from_json(doc_json);
        let mut index = Vec::new();
        let mut known = FastSet::default();
        for s in &doc.screens {
            let mut m = FastMap::default();
            index_screen(&s.widgets, &mut Vec::new(), &mut m);
            known.extend(m.keys().cloned());
            index.push(m);
        }
        let current = doc
            .screens
            .iter()
            .position(|s| s.id == doc.start)
            .ok_or_else(|| err_ref(&doc.start, format!("unknown screen '{}'", doc.start)))?;
        for s in &doc.screens {
            let mut all = Vec::new();
            fn collect<'a>(
                ws: &'a [crate::doc_types::Widget],
                out: &mut Vec<&'a crate::doc_types::Widget>,
            ) {
                for w in ws {
                    out.push(w);
                    collect(&w.children, out);
                }
            }
            collect(&s.widgets, &mut all);
            for w in all {
                if let (WidgetType::Image, Some(file)) = (w.kind, &w.file)
                    && !opts.images.contains_key(file)
                {
                    return Err(err_ref(
                        &w.id,
                        format!(
                            "the image widget '{}' needs the file '{file}' in `images`",
                            w.id
                        ),
                    ));
                }
            }
        }
        let binder = create_binder(&doc, HashMap::new());
        let bind_names = binder
            .as_ref()
            .map(|b| b.names().to_vec())
            .unwrap_or_default();
        let layout = layout_screen(&doc, &doc.screens[current], &viewport, &[]);
        let frame_layout = opts.frame;
        let mut ui = Self {
            doc,
            assets: assets.into_iter().collect(),
            fonts,
            images: opts.images.clone().into_iter().collect(),
            viewport,
            now: now_ms,
            destroyed: false,
            index,
            known,
            current,
            widget_ids: Vec::new(),
            flags: FastMap::default(),
            layout,
            focused: None,
            hovered: None,
            pressed: None,
            capturing: None,
            dragging: None,
            drag_value: 0.0,
            anims: Vec::new(),
            pending_to: None,
            own_props: FastMap::default(),
            binder,
            bind_names,
            events: Vec::new(),
            lowerer: Lowerer::new(opts.atlas_range_px),
            frame: vec![0; frame_layout.words()],
            frame_layout,
            frame_used: 0,
            dirty: true,
            tables: ScreenTables::default(),
            own_flags: Vec::new(),
            states: FastMap::default(),
            sample_map: FastMap::default(),
            scratch: DrawScratch::default(),
            warm_charset: opts.warm_charset.clone(),
            warm_queued: FastSet::default(),
            warm_queue: std::collections::VecDeque::new(),
        };
        ui.lowerer.set_glyph_budget(opts.glyph_budget);
        ui.enter_screen(current, true);
        Ok(ui)
    }

    fn props_map(&self) -> &FastMap<String, WidgetProps> {
        self.binder.as_ref().map_or(&self.own_props, |b| b.props())
    }

    fn props_map_mut(&mut self) -> &mut FastMap<String, WidgetProps> {
        match &mut self.binder {
            Some(b) => b.props_mut(),
            None => &mut self.own_props,
        }
    }

    fn screen(&self) -> &Screen {
        &self.doc.screens[self.current]
    }

    fn widget(&self, id: &str) -> Option<&Widget> {
        let path = self.index[self.current].get(id)?;
        Some(find(self.screen(), path))
    }

    fn require_widget(&self, id: &str) -> Result<(), UaaError> {
        if self.known.contains(id) {
            Ok(())
        } else {
            Err(err_ref(id, format!("unknown widget '{id}'")))
        }
    }

    /// Flags from props or the doc; relayout = the visibility changed (or the screen or viewport did).
    fn refresh(&mut self, relayout: bool) {
        // The own flags per widget, in `widget_ids` order, into a retained vector (no allocation unless the screen is new).
        self.own_flags.clear();
        let mut any_hidden = false;
        {
            let props = self.binder.as_ref().map_or(&self.own_props, |b| b.props());
            for id in &self.widget_ids {
                let w = self.widget(id).expect("widget");
                let p = props.get(id);
                let f = WidgetFlags {
                    visible: p.and_then(|p| p.visible).unwrap_or(true),
                    disabled: p.and_then(|p| p.disabled).unwrap_or(doc_disabled(w)),
                };
                any_hidden |= !f.visible;
                self.own_flags.push(f);
            }
        }
        if relayout {
            let hidden: Vec<String> = if any_hidden {
                self.widget_ids
                    .iter()
                    .zip(&self.own_flags)
                    .filter(|(_, f)| !f.visible)
                    .map(|(id, _)| id.clone())
                    .collect()
            } else {
                Vec::new()
            };
            self.layout = layout_screen(
                &self.doc,
                &self.doc.screens[self.current],
                &self.viewport,
                &hidden,
            );
        }
        for (id, f) in self.widget_ids.iter().zip(&self.own_flags) {
            let flags = WidgetFlags {
                visible: f.visible && self.layout.rects.has(id),
                disabled: f.disabled,
            };
            match self.flags.get_mut(id.as_str()) {
                Some(slot) => *slot = flags,
                None => {
                    self.flags.insert(id.clone(), flags);
                }
            }
        }
        if self
            .hovered
            .as_ref()
            .is_some_and(|h| !self.layout.rects.has(h))
        {
            self.hovered = None;
        }
        if self
            .pressed
            .as_ref()
            .is_some_and(|h| !self.layout.rects.has(h))
        {
            self.pressed = None;
        }
    }

    fn focusable(&self, id: &str) -> bool {
        match (self.widget(id), self.flags.get(id)) {
            (Some(w), Some(f)) => is_focusable(w, *f),
            _ => false,
        }
    }

    fn play(
        &mut self,
        widget: &str,
        origin: u8,
        spec: Option<&AnimSpec>,
        direction: AnimDirection,
    ) {
        let Some(spec) = spec else { return };
        if !self.layout.rects.has(widget) {
            return;
        }
        self.anims
            .retain(|a| a.widget != widget || a.origin != origin);
        self.anims.push(ActiveAnim {
            widget: widget.to_string(),
            origin,
            spec: spec.clone(),
            start_ms: self.now,
            direction,
        });
    }

    /// screen.enter / screen.exit on the top-level widgets, plus every widget's anim.enter / anim.exit.
    fn play_screen(&mut self, enter: bool) {
        let direction = if enter {
            AnimDirection::In
        } else {
            AnimDirection::Out
        };
        let screen = self.doc.screens[self.current].clone_header();
        let spec = if enter { screen.enter } else { screen.exit };
        for id in &screen.top {
            self.play(id, if enter { 0 } else { 1 }, spec.as_ref(), direction);
        }
        let ids = self.widget_ids.clone();
        for id in &ids {
            let spec = self.widget(id).and_then(|w| {
                if enter {
                    w.anim.enter.clone()
                } else {
                    w.anim.exit.clone()
                }
            });
            self.play(id, if enter { 2 } else { 3 }, spec.as_ref(), direction);
        }
    }

    /// Fills `sample_map` with the combined sample of every widget with an active animation (None for the others).
    fn fill_samples(&mut self) {
        for v in self.sample_map.values_mut() {
            *v = None;
        }
        for a in &self.anims {
            let Some(rect) = self.layout.rects.get(&a.widget) else {
                continue;
            };
            let ctx = AnimContext {
                rect: *rect,
                viewport: ViewportSize {
                    width: self.viewport.width,
                    height: self.viewport.height,
                },
            };
            let s = sample_anim(&a.spec, self.now - a.start_ms, &ctx, a.direction);
            if let Some(slot) = self.sample_map.get_mut(&a.widget) {
                let prev = slot.unwrap_or(IDENTITY_SAMPLE);
                *slot = Some(combine_samples(prev, s));
            }
        }
    }

    fn exits_done(&self) -> bool {
        self.anims
            .iter()
            .all(|a| a.direction == AnimDirection::In || anim_done(&a.spec, self.now - a.start_ms))
    }

    fn enter_screen(&mut self, to: usize, animate: bool) {
        if self.capturing.is_some() {
            self.end_capture();
        }
        self.dragging = None;
        self.current = to;
        self.pending_to = None;
        self.anims.clear();
        self.hovered = None;
        self.pressed = None;
        let mut all = Vec::new();
        walk(&self.doc.screens[to].widgets, &mut all);
        self.widget_ids = all.iter().map(|w| w.id.clone()).collect();
        self.tables = ScreenTables::new(&self.doc.screens[to]);
        self.flags.clear();
        self.states.clear();
        self.sample_map.clear();
        for id in &self.widget_ids {
            self.states.insert(id.clone(), UiStateName::Normal);
            self.sample_map.insert(id.clone(), None);
        }
        self.refresh(true);
        self.focused = initial_focus(&self.doc.screens[to], &self.flags);
        if animate {
            self.play_screen(true);
        }
    }

    fn switch_to(&mut self, to: usize, animate: bool) {
        let from = self.doc.screens[self.current].id.clone();
        self.enter_screen(to, animate);
        let id = self.doc.screens[to].id.clone();
        self.events.push(UiEvent::Screen {
            from: Some(from),
            to: id.clone(),
        });
        self.events.push(UiEvent::Focus {
            screen: id,
            widget: self.focused.clone(),
        });
    }

    /// The topmost widget (the last in paint order) whose rect contains the point (CSS px).
    pub fn hit_test(&self, x: f64, y: f64) -> Option<String> {
        self.layout
            .order
            .iter()
            .rev()
            .find(|id| self.layout.rects.get(id).is_some_and(|r| contains(r, x, y)))
            .cloned()
    }

    fn display_state(&self, id: &str) -> UiStateName {
        let (Some(w), Some(f)) = (self.widget(id), self.flags.get(id)) else {
            return UiStateName::Normal;
        };
        if f.disabled {
            UiStateName::Disabled
        } else if self.pressed.as_deref() == Some(id) {
            UiStateName::Pressed
        } else if self.focused.as_deref() == Some(id) && is_focusable(w, *f) {
            UiStateName::Focus
        } else if self.hovered.as_deref() == Some(id) {
            UiStateName::Hover
        } else {
            UiStateName::Normal
        }
    }

    fn set_focus(&mut self, id: &str) {
        self.focused = Some(id.to_string());
        let spec = self.widget(id).and_then(|w| w.anim.focus.clone());
        self.play(id, 4, spec.as_ref(), AnimDirection::In);
        self.events.push(UiEvent::Focus {
            screen: self.screen().id.clone(),
            widget: Some(id.to_string()),
        });
    }

    /// The `change` event of an option widget (the host applies the value).
    fn change(&mut self, widget: &str, action: String, value: f64, code: Option<String>) {
        self.events.push(UiEvent::Change {
            screen: self.screen().id.clone(),
            widget: widget.to_string(),
            action,
            value,
            code,
        });
    }

    /// Stops the key capture in progress (event capture off, on the current screen).
    fn end_capture(&mut self) {
        let Some(id) = self.capturing.take() else {
            return;
        };
        let action = self
            .widget(&id)
            .filter(|w| w.kind == WidgetType::KeyCapture)
            .and_then(|w| w.action.clone())
            .unwrap_or_default();
        self.events.push(UiEvent::Capture {
            screen: self.screen().id.clone(),
            widget: id,
            action,
            on: false,
        });
    }

    fn value_of(&self, id: &str) -> Option<f64> {
        self.props_map().get(id).and_then(|p| p.value)
    }

    /// Left or right on a focused toggle, stepper or slider: emits its next value. False for other widgets (they navigate).
    fn step_option(&mut self, id: &str, delta: i32) -> bool {
        if !self.focusable(id) {
            return false;
        }
        let Some(w) = self.widget(id) else {
            return false;
        };
        let (kind, n, wrap) = (w.kind, w.options.len(), w.wrap);
        let (min, max, step) = (
            w.min.unwrap_or(0.0),
            w.max.unwrap_or(1.0),
            w.step.unwrap_or(1.0),
        );
        let action = w.action.clone().unwrap_or_default();
        let v = self.value_of(id);
        match kind {
            WidgetType::Toggle => {
                let next = if v.unwrap_or(0.0) != 0.0 { 0.0 } else { 1.0 };
                self.change(id, action, next, None);
                true
            }
            WidgetType::Stepper => {
                let at = stepper_index(v, n);
                let next = stepper_step(at, n, delta, wrap);
                if next != at {
                    self.change(id, action, next as f64, None);
                }
                true
            }
            WidgetType::Slider => {
                let cur = v.unwrap_or(min);
                let next = slider_snap(min, max, step, cur + delta as f64 * step);
                if next != cur {
                    self.change(id, action, next, None);
                }
                true
            }
            _ => false,
        }
    }

    /// The snapped slider value under the pointer, emitted when it differs from the last one of this drag.
    fn drag(&mut self, id: &str, x: f64) {
        let Some(r) = self.layout.rects.get(id).copied() else {
            return;
        };
        let Some(w) = self.widget(id) else { return };
        let (min, max, step) = (
            w.min.unwrap_or(0.0),
            w.max.unwrap_or(1.0),
            w.step.unwrap_or(1.0),
        );
        let action = w.action.clone().unwrap_or_default();
        let f = if r.w > 0.0 { (x - r.x) / r.w } else { 0.0 };
        let f = if f < 0.0 {
            0.0
        } else if f > 1.0 {
            1.0
        } else {
            f
        };
        let v = slider_snap(min, max, step, min + f * (max - min));
        if v == self.drag_value {
            return;
        }
        self.drag_value = v;
        self.change(id, action, v, None);
    }

    /// Fires the widget and plays its press anim: a button's action; a toggle's flip; a stepper's next option (with a pointer
    /// x, the left third steps back and the right third forward, clamped unless `wrap`); a keycapture starts capturing. A
    /// slider does nothing on activate.
    fn fire(&mut self, id: &str, x: Option<f64>) {
        if !self.focusable(id) {
            return;
        }
        let Some(w) = self.widget(id) else { return };
        let (kind, n, wrap) = (w.kind, w.options.len(), w.wrap);
        let action = w.action.clone();
        let spec = w.anim.press.clone();
        let v = self.value_of(id);
        match kind {
            WidgetType::Slider => {}
            WidgetType::Toggle => {
                self.play(id, 5, spec.as_ref(), AnimDirection::In);
                let next = if v.unwrap_or(0.0) != 0.0 { 0.0 } else { 1.0 };
                self.change(id, action.unwrap_or_default(), next, None);
            }
            WidgetType::Stepper => {
                self.play(id, 5, spec.as_ref(), AnimDirection::In);
                let at = stepper_index(v, n);
                let r = self.layout.rects.get(id).copied();
                let next = match (x, r) {
                    (Some(x), Some(r)) if x < r.x + r.w / 3.0 => stepper_step(at, n, -1, wrap),
                    (Some(x), Some(r)) if x >= r.x + 2.0 * r.w / 3.0 => {
                        stepper_step(at, n, 1, wrap)
                    }
                    _ => stepper_step(at, n, 1, true),
                };
                if next != at {
                    self.change(id, action.unwrap_or_default(), next as f64, None);
                }
            }
            WidgetType::KeyCapture => {
                self.play(id, 5, spec.as_ref(), AnimDirection::In);
                self.capturing = Some(id.to_string());
                self.events.push(UiEvent::Capture {
                    screen: self.screen().id.clone(),
                    widget: id.to_string(),
                    action: action.unwrap_or_default(),
                    on: true,
                });
            }
            _ => {
                let Some(action) = action else { return };
                self.play(id, 5, spec.as_ref(), AnimDirection::In);
                self.events.push(UiEvent::Action {
                    screen: self.screen().id.clone(),
                    widget: id.to_string(),
                    action,
                });
            }
        }
    }

    fn pointer(&mut self, phase: PointerPhase, x: f64, y: f64) {
        if phase == PointerPhase::Leave {
            self.hovered = None;
            self.pressed = None;
            self.dragging = None;
            return;
        }
        let hit = self.hit_test(x, y);
        self.hovered = hit.clone();
        // While a key is captured, presses and clicks are swallowed (hover still follows the pointer).
        if self.capturing.is_some() {
            return;
        }
        match phase {
            PointerPhase::Down => {
                if let Some(h) = hit.filter(|h| self.focusable(h)) {
                    self.pressed = Some(h.clone());
                    if self.focused.as_deref() != Some(&h) {
                        self.set_focus(&h);
                    }
                    let slider_min = self
                        .widget(&h)
                        .filter(|w| w.kind == WidgetType::Slider)
                        .map(|w| w.min.unwrap_or(0.0));
                    if let Some(min) = slider_min {
                        self.dragging = Some(h.clone());
                        self.drag_value = self.value_of(&h).unwrap_or(min);
                        self.drag(&h, x);
                    }
                }
            }
            PointerPhase::Move => {
                if let Some(d) = self.dragging.clone()
                    && self.pressed.as_deref() == Some(&d)
                    && self
                        .widget(&d)
                        .is_some_and(|w| w.kind == WidgetType::Slider)
                {
                    self.drag(&d, x);
                }
            }
            PointerPhase::Up => {
                let was = self.pressed.take();
                self.dragging = None;
                if let Some(w) = was
                    && hit.as_deref() == Some(&w)
                {
                    self.fire(&w, Some(x));
                }
            }
            _ => {}
        }
    }

    // ---- the Ui interface ----

    pub fn screen_id(&self) -> &str {
        &self.screen().id
    }

    /// Plays the old screen's exit anims, then switches and plays the enter anims (animate: false = instant).
    pub fn show(&mut self, screen_id: &str, animate: bool) -> Result<(), UaaError> {
        let to = self
            .doc
            .screens
            .iter()
            .position(|s| s.id == screen_id)
            .ok_or_else(|| err_ref(screen_id, format!("unknown screen '{screen_id}'")))?;
        if to == self.pending_to.unwrap_or(self.current) {
            return Ok(());
        }
        self.dirty = true;
        if !animate {
            self.switch_to(to, false);
            return Ok(());
        }
        if self.pending_to.is_some() {
            self.pending_to = Some(to);
            return Ok(());
        }
        self.pending_to = Some(to);
        self.play_screen(false);
        if self.exits_done() {
            self.switch_to(to, true);
        }
        Ok(())
    }

    /// Merges props into the widget's runtime props (keyed by widget id, on every screen).
    pub fn set(&mut self, widget_id: &str, p: PropsPatch) -> Result<(), UaaError> {
        self.require_widget(widget_id)?;
        let had = self.props_map().get(widget_id).cloned();
        let before = had.as_ref().and_then(|h| h.visible).unwrap_or(true);
        let mut next = had.unwrap_or_default();
        if p.text.is_some() {
            next.text = p.text;
        }
        if let Some(st) = p.slot_text {
            next.slot_text = st;
        }
        if p.value.is_some() {
            next.value = p.value;
        }
        if p.disabled.is_some() {
            next.disabled = p.disabled;
        }
        if p.visible.is_some() {
            next.visible = p.visible;
        }
        if p.opacity.is_some() {
            next.opacity = p.opacity;
        }
        if p.fill.is_some() {
            next.fill = p.fill;
        }
        self.dirty = true;
        let after = next.visible.unwrap_or(true);
        self.props_map_mut().insert(widget_id.to_string(), next);
        if self.widget(widget_id).is_some() {
            self.refresh(before != after);
        }
        Ok(())
    }

    /// Pushes the named values the document binds to; `values[row * names.len() + slot]`.
    pub fn bind(&mut self, values: &[f64], rows: Option<&HashMap<String, f64>>) {
        if self.destroyed {
            return;
        }
        let Some(binder) = &mut self.binder else {
            return;
        };
        let src = BindSource {
            names: &self.bind_names,
            values,
            rows,
        };
        let mask = binder.apply(&src, self.now);
        if mask != 0 || binder.take_changed() {
            self.dirty = true;
        }
        if mask != 0 {
            self.refresh(mask & BIND_RELAYOUT != 0);
        }
    }

    pub fn value_names(&self) -> &[String] {
        &self.bind_names
    }

    pub fn unbound_values(&self) -> Vec<String> {
        self.binder
            .as_ref()
            .map(|b| b.missing().to_vec())
            .unwrap_or_default()
    }

    pub fn input(&mut self, e: UiInput) {
        if self.destroyed || self.pending_to.is_some() {
            return;
        }
        let before = (
            self.hovered.clone(),
            self.pressed.clone(),
            self.focused.clone(),
        );
        match e {
            UiInput::Nav(_) if self.capturing.is_some() => {}
            // Left and right on a focused toggle, stepper or slider change its value instead of moving the focus.
            UiInput::Nav(dir @ (NavDir::Left | NavDir::Right))
                if self
                    .focused
                    .clone()
                    .filter(|f| self.layout.rects.has(f))
                    .is_some_and(|f| {
                        self.step_option(&f, if dir == NavDir::Left { -1 } else { 1 })
                    }) => {}
            UiInput::Nav(dir) => {
                let from = self.focused.clone().filter(|f| self.layout.rects.has(f));
                let next = next_focus(
                    self.screen(),
                    &self.layout,
                    &self.flags,
                    from.as_deref(),
                    dir,
                );
                if let Some(n) = next
                    && self.focused.as_deref() != Some(&n)
                {
                    self.set_focus(&n);
                }
            }
            UiInput::Activate { .. } if self.capturing.is_some() => {}
            UiInput::Activate { down } => {
                if down {
                    self.pressed = self.focused.clone().filter(|f| self.focusable(f));
                } else {
                    let was = self.pressed.take();
                    if let Some(w) = was
                        && self.focused.as_deref() == Some(&w)
                    {
                        self.fire(&w, None);
                    }
                }
            }
            // Back while a key is captured cancels the capture (no back event).
            UiInput::Back if self.capturing.is_some() => self.end_capture(),
            UiInput::Back => {
                let screen = self.screen().id.clone();
                self.events.push(UiEvent::Back { screen });
            }
            UiInput::Pointer { phase, x, y } => self.pointer(phase, x, y),
        }
        if before
            != (
                self.hovered.clone(),
                self.pressed.clone(),
                self.focused.clone(),
            )
            || !self.events.is_empty()
        {
            self.dirty = true;
        }
    }

    /// The key a capturing keycapture widget receives (uaa `{ kind: 'capture', code }`): a non-empty code emits `Change` with
    /// value 0 and the code, then `Capture` off; an empty code cancels (`Capture` off only). Ignored when nothing captures.
    pub fn capture(&mut self, code: &str) {
        if self.destroyed || self.pending_to.is_some() {
            return;
        }
        let Some(id) = self.capturing.clone() else {
            return;
        };
        let action = self
            .widget(&id)
            .filter(|w| w.kind == WidgetType::KeyCapture)
            .map(|w| w.action.clone().unwrap_or_default());
        if !code.is_empty()
            && let Some(action) = action
        {
            self.change(&id, action, 0.0, Some(code.to_string()));
        }
        self.end_capture();
        self.dirty = true;
    }

    /// The keycapture widget waiting for a key.
    pub fn capturing(&self) -> Option<&str> {
        self.capturing.as_deref()
    }

    /// Advances the animation time and ends a finished screen transition.
    pub fn update(&mut self, now_ms: f64) {
        if self.destroyed {
            return;
        }
        self.now = now_ms;
        if self.pending_to.is_some() || !self.anims.is_empty() {
            self.dirty = true;
        }
        if let Some(to) = self.pending_to {
            if self.exits_done() {
                self.switch_to(to, true);
            }
            return;
        }
        let now = self.now;
        self.anims.retain(|a| !anim_done(&a.spec, now - a.start_ms));
    }

    pub fn resize(&mut self, v: Viewport) {
        self.dirty = true;
        self.viewport = v;
        self.refresh(true);
    }

    pub fn focused(&self) -> Option<&str> {
        self.focused.as_deref()
    }

    pub fn state_of(&self, widget_id: &str) -> Result<UiStateName, UaaError> {
        self.require_widget(widget_id)?;
        Ok(self.display_state(widget_id))
    }

    /// The widget's rect in CSS px; None when hidden or not on the current screen.
    pub fn rect_of(&self, widget_id: &str) -> Result<Option<Rect>, UaaError> {
        self.require_widget(widget_id)?;
        Ok(self.layout.rects.get(widget_id).copied())
    }

    /// The laid-out widgets of the current screen in paint order: id, widget type and rect in CSS px (the editor's Layers panel
    /// and selection handles; multiply by the pixel ratio for canvas px).
    pub fn elements(&self) -> Vec<(String, WidgetType, Rect)> {
        self.layout
            .order
            .iter()
            .filter_map(|id| {
                Some((
                    id.clone(),
                    self.widget(id)?.kind,
                    *self.layout.rects.get(id)?,
                ))
            })
            .collect()
    }

    pub fn take_events(&mut self) -> Vec<UiEvent> {
        std::mem::take(&mut self.events)
    }

    pub fn viewport(&self) -> Viewport {
        self.viewport
    }

    /// Re-sends the resident assets and atlas pages to a new sink (after a device loss the host disposes the brick, creates a new
    /// one and calls this, then renders): the runtime keeps its state, only the GPU side is rebuilt.
    pub fn replay(&mut self, sink: &mut dyn LowerSink) {
        self.lowerer.replay(sink);
        self.dirty = true;
    }

    /// Load-time warm-up: makes every asset of the document resident (grid preparation and upload), generates the MSDF glyphs of
    /// every text the document shows plus the `warm_charset` for every font it uses, and uploads the atlas rects. Call it once
    /// at load (awaited by the host, together with the pipeline readiness); afterwards a frame only generates a glyph the
    /// warm-up did not cover, within the per-frame budget.
    pub fn warmup(&mut self, sink: &mut dyn LowerSink) -> Result<WarmupReport, LowerError> {
        self.warmup_screens(sink, None)
    }

    /// Like [`Self::warmup`] for the listed screens only (None = every screen): their glyphs and images are prepared now, the
    /// other screens' stay unprepared (a frame generates a missing glyph itself) until [`Self::warm_enqueue`] and
    /// [`Self::warm_step`] prepare them in small steps. Every asset of the document is always prepared.
    pub fn warmup_screens(
        &mut self,
        sink: &mut dyn LowerSink,
        screens: Option<&[String]>,
    ) -> Result<WarmupReport, LowerError> {
        let mut report = WarmupReport::default();
        for id in &self.doc.assets {
            if let Some(asset) = self.assets.get(id) {
                self.lowerer.ensure_asset(asset, sink);
                report.assets += 1;
            }
        }
        self.warm_enqueue(screens);
        let before = self.lowerer.atlas().glyph_count();
        self.warm_work(usize::MAX)?;
        report.glyphs += self.lowerer.atlas().glyph_count() - before;
        self.warm_images(screens)?;
        self.lowerer.upload_pages(sink);
        report.pages = self.lowerer.atlas().page_count();
        self.dirty = true;
        Ok(report)
    }

    fn screen_order(&self, screens: Option<&[String]>) -> Vec<usize> {
        match screens {
            None => (0..self.doc.screens.len()).collect(),
            Some(ids) => ids
                .iter()
                .filter_map(|id| self.doc.screens.iter().position(|s| &s.id == id))
                .collect(),
        }
    }

    /// Queues the glyphs of the listed screens (None = all) that are not queued or prepared yet, in the given order.
    pub fn warm_enqueue(&mut self, screens: Option<&[String]>) {
        for index in self.screen_order(screens) {
            if !self.warm_queued.insert(index) {
                continue;
            }
            for ((family, weight), text) in self.warm_texts(index) {
                let mut chars: Vec<char> = Vec::new();
                for ch in text.chars().chain(self.warm_charset.chars()) {
                    if !chars.contains(&ch) {
                        chars.push(ch);
                    }
                }
                self.warm_queue.push_back((family, weight, chars));
            }
        }
    }

    /// Glyphs still queued.
    pub fn warm_queue_len(&self) -> usize {
        self.warm_queue.iter().map(|(_, _, c)| c.len()).sum()
    }

    /// Prepares up to `max_glyphs` queued glyphs and uploads what changed; returns the glyphs still queued.
    pub fn warm_step(
        &mut self,
        sink: &mut dyn LowerSink,
        max_glyphs: usize,
    ) -> Result<usize, LowerError> {
        self.warm_work(max_glyphs)?;
        self.lowerer.upload_pages(sink);
        self.dirty = true;
        Ok(self.warm_queue_len())
    }

    fn warm_work(&mut self, mut left: usize) -> Result<(), LowerError> {
        while left > 0 {
            let Some(entry) = self.warm_queue.front_mut() else {
                break;
            };
            let take = entry.2.len().min(left);
            let batch: String = entry.2.drain(..take).collect();
            let (family, weight) = (entry.0.clone(), entry.1);
            if entry.2.is_empty() {
                self.warm_queue.pop_front();
            }
            left -= take;
            if let Some(font) = self.fonts.get(&family, weight) {
                self.lowerer.warm_glyphs(font, &batch)?;
            }
        }
        Ok(())
    }

    /// The texts a screen shows per (family, weight): labels, binding formats and the slot texts of its asset states.
    fn warm_texts(&self, screen_index: usize) -> Vec<((String, u32), String)> {
        let mut texts: Vec<((String, u32), String)> = Vec::new();
        fn add(texts: &mut Vec<((String, u32), String)>, family: &str, weight: u32, text: &str) {
            if let Some((_, t)) = texts
                .iter_mut()
                .find(|((f, w), _)| f == family && *w == weight)
            {
                t.push_str(text);
            } else {
                texts.push(((family.to_string(), weight), text.to_string()));
            }
        }
        let mut all = Vec::new();
        walk(&self.doc.screens[screen_index].widgets, &mut all);
        for w in all {
            // `uppercase` applies to a label's text and to the text slots of a button or badge.
            let up = |s: &str| {
                if w.uppercase == Some(true) {
                    s.to_uppercase()
                } else {
                    s.to_string()
                }
            };
            if let Some(f) = &w.font {
                // The label's own text and the literal characters of its binding format.
                add(
                    &mut texts,
                    &f.family,
                    f.weight as u32,
                    &up(w.text.as_deref().unwrap_or("")),
                );
                if let Some(fmt) = w.bind.as_ref().and_then(|b| b.format.as_deref()) {
                    add(&mut texts, &f.family, f.weight as u32, &up(fmt));
                }
            }
            // The texts an option widget shows in its slot `label`: on/off, the option labels and arrows, the capture prompt.
            let mut extra = String::new();
            for t in [&w.on_text, &w.off_text, &w.capture_text]
                .into_iter()
                .flatten()
            {
                extra.push_str(t);
            }
            for (label, _) in &w.options {
                extra.push_str(label);
            }
            if w.kind == WidgetType::Stepper {
                extra.push_str("<>");
            }
            let asset_ids = [w.asset.as_deref(), w.track.as_deref(), w.fill.as_deref()];
            for id in asset_ids.into_iter().flatten() {
                let Some(asset) = self.assets.get(id) else {
                    continue;
                };
                for list in &asset.states {
                    for slot in &list.text_slots {
                        let doc_text = w
                            .slot_text
                            .iter()
                            .find(|(k, _)| *k == slot.id)
                            .map_or("", |(_, t)| t.as_str());
                        add(
                            &mut texts,
                            &slot.font.family,
                            slot.font.weight,
                            &up(doc_text),
                        );
                        if !extra.is_empty() {
                            add(&mut texts, &slot.font.family, slot.font.weight, &up(&extra));
                        }
                    }
                }
            }
        }
        texts
    }

    /// The images of the `image` widgets of the listed screens (None = all) are uploaded with the glyphs.
    fn warm_images(&mut self, screens: Option<&[String]>) -> Result<(), LowerError> {
        let mut files: Vec<String> = Vec::new();
        for index in self.screen_order(screens) {
            let mut all = Vec::new();
            walk(&self.doc.screens[index].widgets, &mut all);
            for w in all {
                if let Some(f) = &w.file
                    && w.kind == WidgetType::Image
                    && !files.contains(f)
                {
                    files.push(f.clone());
                }
            }
        }
        for f in files {
            if let Some(img) = self.images.get(&f) {
                self.lowerer.warm_image(&f, img)?;
            }
        }
        Ok(())
    }

    /// Forces the next [`Self::render`] to lower again (after the host cleared the brick).
    pub fn invalidate(&mut self) {
        self.dirty = true;
    }

    /// Lowers the current draw list into the fixed frame buffer; the used words are [`Self::frame`]. A frame whose inputs did
    /// not change since the last render is not lowered again: it allocates nothing and returns `false` (the frame buffer and the
    /// brick still hold the same frame).
    pub fn render(&mut self, sink: &mut dyn LowerSink) -> Result<bool, LowerError> {
        if self.destroyed {
            return Err(
                UaaError::new(UaaErrorCode::RendererState, "", "render after destroy").into(),
            );
        }
        if !self.dirty && self.frame_used > 0 {
            return Ok(false);
        }
        for i in 0..self.widget_ids.len() {
            let st = self.display_state(&self.widget_ids[i]);
            if let Some(slot) = self.states.get_mut(self.widget_ids[i].as_str()) {
                *slot = st;
            }
        }
        self.fill_samples();
        let v = self.viewport;
        let mut w = FrameWriter::begin(
            &mut self.frame,
            self.frame_layout,
            [v.width as f32, v.height as f32],
            v.pixel_ratio as f32,
        )?;
        let input = DrawListInput {
            doc: &self.doc,
            screen: &self.doc.screens[self.current],
            tables: &self.tables,
            layout: &self.layout,
            assets: &self.assets,
            fonts: &self.fonts,
            images: &self.images,
            states: &self.states,
            props: self.binder.as_ref().map_or(&self.own_props, |b| b.props()),
            anims: &self.sample_map,
            viewport: v,
            capturing: self.capturing.as_deref(),
        };
        self.lowerer
            .lower(&input, &mut self.scratch, &v, &mut w, sink)?;
        self.frame_used = w.finish();
        // Glyphs over the per-frame budget were skipped: the next render draws more of them.
        self.dirty = self.lowerer.take_deferred();
        Ok(true)
    }

    /// The frame buffer (always `frame_layout().words()` long; valid after [`Self::render`]).
    pub fn frame(&self) -> &[u32] {
        &self.frame[..self.frame_used]
    }

    pub fn frame_ptr(&self) -> *const u32 {
        self.frame.as_ptr()
    }

    pub fn frame_layout(&self) -> FrameLayout {
        self.frame_layout
    }

    pub fn lowerer(&self) -> &Lowerer {
        &self.lowerer
    }

    pub fn destroy(&mut self) {
        self.destroyed = true;
        self.anims.clear();
    }
}

/// The parts of a screen the animation start needs, without borrowing the document.
struct ScreenHeader {
    enter: Option<AnimSpec>,
    exit: Option<AnimSpec>,
    top: Vec<String>,
}

trait CloneHeader {
    fn clone_header(&self) -> ScreenHeader;
}

impl CloneHeader for Screen {
    fn clone_header(&self) -> ScreenHeader {
        ScreenHeader {
            enter: self.enter.clone(),
            exit: self.exit.clone(),
            top: self.widgets.iter().map(|w| w.id.clone()).collect(),
        }
    }
}
