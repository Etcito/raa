//! Port of uaa `src/asset/types.ts`: the validated asset the renderers consume.
use crate::common::{Affine2, Box2, Vec2};
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UiStateName {
    Normal,
    Hover,
    Pressed,
    Disabled,
    Focus,
}
impl UiStateName {
    /// uaa's STATES order.
    pub const ALL: [UiStateName; 5] = [
        Self::Normal,
        Self::Hover,
        Self::Pressed,
        Self::Disabled,
        Self::Focus,
    ];
    pub fn index(self) -> usize {
        self as usize
    }
    pub fn as_str(self) -> &'static str {
        ["normal", "hover", "pressed", "disabled", "focus"][self as usize]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UiRole {
    Button,
    Panel,
    Badge,
    Icon,
    Logo,
    Bar,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GradientStop {
    pub at: f64,
    /// `#rrggbb`
    pub color: String,
    pub opacity: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Paint {
    Solid {
        color: String,
        opacity: f64,
    },
    Linear {
        xf: Affine2,
        from: Vec2,
        to: Vec2,
        stops: Vec<GradientStop>,
    },
    Radial {
        xf: Affine2,
        center: Vec2,
        radius: f64,
        focal: Vec2,
        stops: Vec<GradientStop>,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct ColorOpacity {
    pub color: String,
    pub opacity: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Effect {
    DropShadow {
        offset: Vec2,
        blur: f64,
        spread: f64,
        color: String,
        opacity: f64,
    },
    Glow {
        radius: f64,
        color: String,
        opacity: f64,
    },
    Outline {
        width: f64,
        color: String,
        opacity: f64,
    },
    Bevel {
        width: f64,
        angle_deg: f64,
        highlight: ColorOpacity,
        shadow: ColorOpacity,
    },
    Gloss {
        inset: f64,
        extent: f64,
        color: String,
        opacity: f64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NineSlice {
    pub l: f64,
    pub t: f64,
    pub r: f64,
    pub b: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Align {
    Left,
    Center,
    Right,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FontRef {
    pub family: String,
    pub weight: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TextOutline {
    pub width: f64,
    pub color: String,
    pub opacity: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TextSlotDef {
    pub id: String,
    pub bx: Box2,
    pub font: FontRef,
    pub size: f64,
    pub align: Align,
    pub fill: Paint,
    pub outline: Option<TextOutline>,
    pub effects: Vec<Effect>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FillRule {
    EvenOdd,
    NonZero,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RenderPart {
    /// Each loop is x0, y0, x1, y1, ... (closed polygon, art units).
    pub loops: Vec<Vec<f64>>,
    pub rule: FillRule,
    pub paint: Paint,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RenderItem {
    pub element: String,
    pub opacity: f64,
    pub parts: Vec<RenderPart>,
    pub effects: Vec<Effect>,
    pub bounds: Box2,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RenderList {
    pub items: Vec<RenderItem>,
    pub text_slots: Vec<TextSlotDef>,
    pub bounds: Box2,
}

#[derive(Debug, Clone)]
pub struct UiAsset {
    pub game: String,
    pub id: String,
    pub role: UiRole,
    pub nine_slice: Option<NineSlice>,
    pub frame: Box2,
    pub hash: String,
    /// In `UiStateName::ALL` order; an alias of 'normal' is the same `Arc` (compare with `Arc::ptr_eq`).
    pub states: [Arc<RenderList>; 5],
}
