//! Port of the types of uaa `src/doc/types.ts` and a trusted builder from already validated JSON
//! (the validator works on raw `serde_json::Value`; this module never validates).
use crate::common::Vec2;
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NavDir {
    Up,
    Down,
    Left,
    Right,
}
impl NavDir {
    pub const ALL: [NavDir; 4] = [Self::Up, Self::Down, Self::Left, Self::Right];
    pub fn index(self) -> usize {
        self as usize
    }
}
impl From<NavDir> for String {
    fn from(d: NavDir) -> Self {
        ["up", "down", "left", "right"][d.index()].to_string()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnimKind {
    Pop,
    Bounce,
    Slide,
    Fade,
}
impl AnimKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pop => "pop",
            Self::Bounce => "bounce",
            Self::Slide => "slide",
            Self::Fade => "fade",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnimFrom {
    Left,
    Right,
    Top,
    Bottom,
}
impl AnimFrom {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Left => "left",
            Self::Right => "right",
            Self::Top => "top",
            Self::Bottom => "bottom",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct AnimSpec {
    pub kind: AnimKind,
    pub duration: Option<f64>,
    pub delay: Option<f64>,
    pub from: Option<AnimFrom>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RectSpec {
    pub anchor_min: Vec2,
    pub anchor_max: Vec2,
    pub offset_min: Vec2,
    pub offset_max: Vec2,
    pub pivot: Option<Vec2>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct PartialRectSpec {
    pub anchor_min: Option<Vec2>,
    pub anchor_max: Option<Vec2>,
    pub offset_min: Option<Vec2>,
    pub offset_max: Option<Vec2>,
    pub pivot: Option<Vec2>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct WidgetAnims {
    pub enter: Option<AnimSpec>,
    pub exit: Option<AnimSpec>,
    pub focus: Option<AnimSpec>,
    pub press: Option<AnimSpec>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FontSpec {
    pub family: String,
    pub weight: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BindCondition {
    pub value: Option<String>,
    pub scope: Option<String>,
    /// Another value: the tests then read value / of (0 when `of` is not positive).
    pub of: Option<String>,
    pub equals: Option<f64>,
    pub min: Option<f64>,
    pub max: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BindTimed {
    pub hold_ms: f64,
    pub fade_ms: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BindOpacity {
    pub scale: f64,
}

/// `bind.transform`: a draw transform driven by the value (uaa `BindTransform`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BindTransform {
    pub scale_base: f64,
    pub scale_per: f64,
    pub offset: Option<Vec2>,
    pub place: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BindSpec {
    pub value: Option<String>,
    pub max: Option<String>,
    pub scope: Option<String>,
    pub format: Option<String>,
    pub hidden_when_zero: bool,
    pub visible_when: Option<BindCondition>,
    pub opacity: Option<BindOpacity>,
    pub low_below: Option<f64>,
    pub low_fill: Option<String>,
    pub lit: bool,
    pub timed: Option<BindTimed>,
    pub transform: Option<BindTransform>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WidgetType {
    Button,
    Panel,
    Badge,
    Icon,
    Label,
    Progress,
    List,
    Group,
    Image,
    /// Version 4 option widgets: the value lives in the host, the widget emits `change` events.
    Toggle,
    Stepper,
    Slider,
    KeyCapture,
}
impl WidgetType {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Button => "button",
            Self::Panel => "panel",
            Self::Badge => "badge",
            Self::Icon => "icon",
            Self::Label => "label",
            Self::Progress => "progress",
            Self::List => "list",
            Self::Group => "group",
            Self::Image => "image",
            Self::Toggle => "toggle",
            Self::Stepper => "stepper",
            Self::Slider => "slider",
            Self::KeyCapture => "keycapture",
        }
    }

    /// The version 4 option widgets (toggle, stepper, slider, keycapture): focusable like a button.
    pub fn is_option(self) -> bool {
        matches!(self, Self::Toggle | Self::Stepper | Self::Slider | Self::KeyCapture)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageFit {
    Cover,
    Contain,
    Stretch,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DocAlign {
    Left,
    Center,
    Right,
}
impl DocAlign {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Left => "left",
            Self::Center => "center",
            Self::Right => "right",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ListDirection {
    Vertical,
    Horizontal,
}
impl ListDirection {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Vertical => "vertical",
            Self::Horizontal => "horizontal",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct LabelOutline {
    pub width: f64,
    pub color: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LabelShadow {
    pub offset: Vec2,
    pub blur: f64,
    pub color: String,
    pub opacity: f64,
}

/// One widget: the common fields plus every type-specific field as an `Option` (or a default).
#[derive(Debug, Clone, PartialEq)]
pub struct Widget {
    pub id: String,
    pub kind: WidgetType,
    pub rect: RectSpec,
    pub portrait: Option<PartialRectSpec>,
    pub landscape: Option<PartialRectSpec>,
    pub visible: Option<bool>,
    /// `false` means the widget ignores the safe area (the TS default is `true`).
    pub safe_area: bool,
    pub anim: WidgetAnims,
    pub nav: [Option<String>; 4],
    pub bind: Option<BindSpec>,
    pub children: Vec<Widget>,

    // button / panel / badge / icon
    pub asset: Option<String>,
    // button / badge: text slot id -> text
    pub slot_text: Vec<(String, String)>,
    // button / badge (a badge may carry an action at runtime)
    pub action: Option<String>,
    // button
    pub disabled: Option<bool>,

    // label
    pub text: Option<String>,
    pub font: Option<FontSpec>,
    pub size: Option<f64>,
    pub color: Option<String>,
    pub align: Option<DocAlign>,
    pub outline: Option<LabelOutline>,
    pub shadow: Option<LabelShadow>,
    /// Letter-spacing in em (added after every glyph advance).
    pub tracking: Option<f64>,
    /// Draw the text in upper case.
    pub uppercase: Option<bool>,

    /// group / list / panel: everything inside is cut at this widget's rectangle (a scissor).
    pub clip: Option<bool>,

    // image (version 3)
    pub file: Option<String>,
    pub fit: Option<ImageFit>,
    pub anchor: Option<Vec2>,
    pub tint: Option<String>,
    pub opacity: Option<f64>,

    // progress
    pub track: Option<String>,
    pub fill: Option<String>,
    pub value: Option<f64>,

    // list
    pub direction: Option<ListDirection>,
    pub spacing: Option<f64>,
    pub item_size: Option<Vec2>,
    pub columns: Option<f64>,
    /// list, and stepper (index steps wrap around the options).
    pub wrap: bool,

    // toggle (version 4): the slot `label` text for a bound value != 0 / == 0
    pub on_text: Option<String>,
    pub off_text: Option<String>,
    // stepper (version 4): (label, host value) per option
    pub options: Vec<(String, Option<f64>)>,
    // slider (version 4)
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub step: Option<f64>,
    // keycapture (version 4): the slot `label` text while capturing
    pub capture_text: Option<String>,
}

/// Opacity multiplier of a stepper arrow at an end without wrap (uaa `STEPPER_DIM`).
pub const STEPPER_DIM: f64 = 0.35;

/// The option index shown for a value: rounded (floor(x + 0.5)), clamped to the options, 0 for a non-finite value
/// (uaa `stepperIndex`).
pub fn stepper_index(value: Option<f64>, count: usize) -> usize {
    let v = value.unwrap_or(0.0);
    if !v.is_finite() || count == 0 {
        return 0;
    }
    let i = (v + 0.5).floor();
    if i < 0.0 {
        0
    } else if i > (count - 1) as f64 {
        count - 1
    } else {
        i as usize
    }
}

/// index + delta, clamped to the options or wrapped around them (uaa `stepperStep`).
pub fn stepper_step(index: usize, count: usize, delta: i32, wrap: bool) -> usize {
    let j = index as i64 + delta as i64;
    let last = count as i64 - 1;
    if j < 0 {
        if wrap { last.max(0) as usize } else { 0 }
    } else if j > last {
        if wrap { 0 } else { last.max(0) as usize }
    } else {
        j as usize
    }
}

/// v snapped to min + k * step, clamped to min..max; min for a non-finite value (uaa `sliderSnap`).
pub fn slider_snap(min: f64, max: f64, step: f64, v: f64) -> f64 {
    if !v.is_finite() {
        return min;
    }
    let s = min + ((v - min) / step + 0.5).floor() * step;
    if s < min {
        min
    } else if s > max {
        max
    } else {
        s
    }
}

/// The fill fraction of a slider value (None = min), clamped to 0..1 (uaa `sliderFraction`).
pub fn slider_fraction(min: f64, max: f64, value: Option<f64>) -> f64 {
    let f = (value.unwrap_or(min) - min) / (max - min);
    if !f.is_finite() {
        0.0
    } else if f < 0.0 {
        0.0
    } else if f > 1.0 {
        1.0
    } else {
        f
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Screen {
    pub id: String,
    pub initial_focus: Option<String>,
    pub enter: Option<AnimSpec>,
    pub exit: Option<AnimSpec>,
    pub widgets: Vec<Widget>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Design {
    pub portrait: Vec2,
    pub landscape: Vec2,
}

#[derive(Debug, Clone, PartialEq)]
pub struct UiDoc {
    pub format: String,
    pub version: f64,
    pub id: String,
    pub design: Design,
    pub assets: Vec<String>,
    pub start: String,
    pub values: Vec<String>,
    pub screens: Vec<Screen>,
}

fn f(v: &Value) -> f64 {
    v.as_f64().expect("number")
}
fn s(v: &Value) -> String {
    v.as_str().expect("string").to_string()
}
fn b(v: &Value) -> bool {
    v.as_bool().expect("boolean")
}
fn vec2(v: &Value) -> Vec2 {
    [f(&v[0]), f(&v[1])]
}
fn opt_vec2(v: &Value) -> Option<Vec2> {
    if v.is_null() { None } else { Some(vec2(v)) }
}
fn opt_f(v: &Value) -> Option<f64> {
    if v.is_null() { None } else { Some(f(v)) }
}
fn opt_s(v: &Value) -> Option<String> {
    if v.is_null() { None } else { Some(s(v)) }
}
fn str_array(v: &Value) -> Vec<String> {
    if v.is_null() {
        return Vec::new();
    }
    v.as_array().expect("array").iter().map(s).collect()
}

fn anim_spec(v: &Value) -> AnimSpec {
    AnimSpec {
        kind: match v["kind"].as_str().expect("anim kind") {
            "pop" => AnimKind::Pop,
            "bounce" => AnimKind::Bounce,
            "slide" => AnimKind::Slide,
            _ => AnimKind::Fade,
        },
        duration: opt_f(&v["duration"]),
        delay: opt_f(&v["delay"]),
        from: if v["from"].is_null() {
            None
        } else {
            Some(match v["from"].as_str().expect("anim from") {
                "left" => AnimFrom::Left,
                "right" => AnimFrom::Right,
                "top" => AnimFrom::Top,
                _ => AnimFrom::Bottom,
            })
        },
    }
}

fn opt_anim(v: &Value) -> Option<AnimSpec> {
    if v.is_null() {
        None
    } else {
        Some(anim_spec(v))
    }
}

fn rect_spec(v: &Value) -> RectSpec {
    RectSpec {
        anchor_min: vec2(&v["anchorMin"]),
        anchor_max: vec2(&v["anchorMax"]),
        offset_min: vec2(&v["offsetMin"]),
        offset_max: vec2(&v["offsetMax"]),
        pivot: opt_vec2(&v["pivot"]),
    }
}

fn partial_rect(v: &Value) -> PartialRectSpec {
    PartialRectSpec {
        anchor_min: opt_vec2(&v["anchorMin"]),
        anchor_max: opt_vec2(&v["anchorMax"]),
        offset_min: opt_vec2(&v["offsetMin"]),
        offset_max: opt_vec2(&v["offsetMax"]),
        pivot: opt_vec2(&v["pivot"]),
    }
}

fn opt_partial_rect(v: &Value) -> Option<PartialRectSpec> {
    if v.is_null() {
        None
    } else {
        Some(partial_rect(v))
    }
}

fn widget_anims(v: &Value) -> WidgetAnims {
    if v.is_null() {
        return WidgetAnims::default();
    }
    WidgetAnims {
        enter: opt_anim(&v["enter"]),
        exit: opt_anim(&v["exit"]),
        focus: opt_anim(&v["focus"]),
        press: opt_anim(&v["press"]),
    }
}

fn bind_condition(v: &Value) -> BindCondition {
    BindCondition {
        value: opt_s(&v["value"]),
        scope: opt_s(&v["scope"]),
        of: opt_s(&v["of"]),
        equals: opt_f(&v["equals"]),
        min: opt_f(&v["min"]),
        max: opt_f(&v["max"]),
    }
}

fn bind_spec(v: &Value) -> BindSpec {
    BindSpec {
        value: opt_s(&v["value"]),
        max: opt_s(&v["max"]),
        scope: opt_s(&v["scope"]),
        format: opt_s(&v["format"]),
        hidden_when_zero: v["hiddenWhenZero"].as_bool() == Some(true),
        visible_when: if v["visibleWhen"].is_null() {
            None
        } else {
            Some(bind_condition(&v["visibleWhen"]))
        },
        opacity: if v["opacity"].is_null() {
            None
        } else {
            Some(BindOpacity {
                scale: f(&v["opacity"]["scale"]),
            })
        },
        low_below: opt_f(&v["lowBelow"]),
        low_fill: opt_s(&v["lowFill"]),
        lit: v["lit"].as_bool() == Some(true),
        timed: if v["timed"].is_null() {
            None
        } else {
            Some(BindTimed {
                hold_ms: f(&v["timed"]["holdMs"]),
                fade_ms: f(&v["timed"]["fadeMs"]),
            })
        },
        transform: if v["transform"].is_null() {
            None
        } else {
            let t = &v["transform"];
            Some(BindTransform {
                scale_base: opt_f(&t["scaleBase"]).unwrap_or(1.0),
                scale_per: opt_f(&t["scalePer"]).unwrap_or(0.0),
                offset: opt_vec2(&t["offset"]),
                place: t["place"].as_bool() == Some(true),
            })
        },
    }
}

fn slot_text(v: &Value) -> Vec<(String, String)> {
    if v.is_null() {
        return Vec::new();
    }
    v.as_object()
        .expect("text object")
        .iter()
        .map(|(k, val)| (k.clone(), s(val)))
        .collect()
}

fn widget(v: &Value) -> Widget {
    let kind = match v["type"].as_str().expect("widget type") {
        "button" => WidgetType::Button,
        "panel" => WidgetType::Panel,
        "badge" => WidgetType::Badge,
        "icon" => WidgetType::Icon,
        "label" => WidgetType::Label,
        "progress" => WidgetType::Progress,
        "list" => WidgetType::List,
        "image" => WidgetType::Image,
        "toggle" => WidgetType::Toggle,
        "stepper" => WidgetType::Stepper,
        "slider" => WidgetType::Slider,
        "keycapture" => WidgetType::KeyCapture,
        _ => WidgetType::Group,
    };
    let mut nav: [Option<String>; 4] = std::array::from_fn(|_| None);
    if !v["nav"].is_null() {
        for (i, name) in ["up", "down", "left", "right"].iter().enumerate() {
            nav[i] = opt_s(&v["nav"][name]);
        }
    }
    let font = if v["font"].is_null() {
        None
    } else {
        Some(FontSpec {
            family: s(&v["font"]["family"]),
            weight: f(&v["font"]["weight"]),
        })
    };
    let outline = if v["outline"].is_null() {
        None
    } else {
        Some(LabelOutline {
            width: f(&v["outline"]["width"]),
            color: s(&v["outline"]["color"]),
        })
    };
    let shadow = if v["shadow"].is_null() {
        None
    } else {
        Some(LabelShadow {
            offset: vec2(&v["shadow"]["offset"]),
            blur: f(&v["shadow"]["blur"]),
            color: s(&v["shadow"]["color"]),
            opacity: f(&v["shadow"]["opacity"]),
        })
    };
    let slot_text = if matches!(
        kind,
        WidgetType::Button | WidgetType::Badge | WidgetType::Toggle | WidgetType::KeyCapture
    ) {
        slot_text(&v["text"])
    } else {
        Vec::new()
    };
    let text = if kind == WidgetType::Label && !v["text"].is_null() {
        v["text"].as_str().map(str::to_string)
    } else {
        None
    };
    Widget {
        id: s(&v["id"]),
        kind,
        rect: rect_spec(&v["rect"]),
        portrait: opt_partial_rect(&v["portrait"]),
        landscape: opt_partial_rect(&v["landscape"]),
        visible: if v["visible"].is_null() {
            None
        } else {
            Some(b(&v["visible"]))
        },
        safe_area: v["safeArea"].as_bool() != Some(false),
        anim: widget_anims(&v["anim"]),
        nav,
        bind: if v["bind"].is_null() {
            None
        } else {
            Some(bind_spec(&v["bind"]))
        },
        children: if v["children"].is_null() {
            Vec::new()
        } else {
            v["children"]
                .as_array()
                .expect("children")
                .iter()
                .map(widget)
                .collect()
        },
        asset: opt_s(&v["asset"]),
        slot_text,
        action: opt_s(&v["action"]),
        disabled: if v["disabled"].is_null() {
            None
        } else {
            Some(b(&v["disabled"]))
        },
        text,
        font,
        size: opt_f(&v["size"]),
        color: opt_s(&v["color"]),
        align: if v["align"].is_null() {
            None
        } else {
            Some(match v["align"].as_str().expect("align") {
                "left" => DocAlign::Left,
                "center" => DocAlign::Center,
                _ => DocAlign::Right,
            })
        },
        outline,
        shadow,
        tracking: opt_f(&v["tracking"]),
        uppercase: v["uppercase"].as_bool(),
        clip: v["clip"].as_bool(),
        file: opt_s(&v["file"]),
        fit: v["fit"].as_str().map(|s| match s {
            "contain" => ImageFit::Contain,
            "stretch" => ImageFit::Stretch,
            _ => ImageFit::Cover,
        }),
        anchor: if v["anchor"].is_null() {
            None
        } else {
            Some([f(&v["anchor"][0]), f(&v["anchor"][1])])
        },
        tint: opt_s(&v["tint"]),
        opacity: opt_f(&v["opacity"]),
        track: opt_s(&v["track"]),
        fill: opt_s(&v["fill"]),
        value: opt_f(&v["value"]),
        direction: if v["direction"].is_null() {
            None
        } else {
            Some(match v["direction"].as_str().expect("direction") {
                "horizontal" => ListDirection::Horizontal,
                _ => ListDirection::Vertical,
            })
        },
        spacing: opt_f(&v["spacing"]),
        item_size: opt_vec2(&v["itemSize"]),
        columns: opt_f(&v["columns"]),
        wrap: v["wrap"].as_bool() == Some(true),
        on_text: opt_s(&v["onText"]),
        off_text: opt_s(&v["offText"]),
        options: if kind == WidgetType::Stepper && !v["options"].is_null() {
            v["options"]
                .as_array()
                .expect("options")
                .iter()
                .map(|o| (s(&o["label"]), opt_f(&o["value"])))
                .collect()
        } else {
            Vec::new()
        },
        min: opt_f(&v["min"]),
        max: opt_f(&v["max"]),
        step: opt_f(&v["step"]),
        capture_text: opt_s(&v["captureText"]),
    }
}

fn screen(v: &Value) -> Screen {
    Screen {
        id: s(&v["id"]),
        initial_focus: opt_s(&v["initialFocus"]),
        enter: opt_anim(&v["enter"]),
        exit: opt_anim(&v["exit"]),
        widgets: v["widgets"]
            .as_array()
            .expect("widgets")
            .iter()
            .map(widget)
            .collect(),
    }
}

/// Builds the runtime document from already validated JSON; panics on malformed input like
/// `asset_json::build_ui_asset`.
pub fn from_json(v: &Value) -> UiDoc {
    UiDoc {
        format: s(&v["format"]),
        version: f(&v["version"]),
        id: s(&v["id"]),
        design: Design {
            portrait: vec2(&v["design"]["portrait"]),
            landscape: vec2(&v["design"]["landscape"]),
        },
        assets: str_array(&v["assets"]),
        start: s(&v["start"]),
        values: str_array(&v["values"]),
        screens: v["screens"]
            .as_array()
            .expect("screens")
            .iter()
            .map(screen)
            .collect(),
    }
}
