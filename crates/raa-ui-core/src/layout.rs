//! Port of uaa `src/layout/layout.ts`: document layout in CSS px (S8).
use crate::common::Vec2;
use crate::doc_types::{ListDirection, PartialRectSpec, RectSpec, Screen, UiDoc, Widget};
use crate::fast_hash::FastMap;

/// The host viewport, in CSS px.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Viewport {
    pub width: f64,
    pub height: f64,
    pub pixel_ratio: f64,
    pub safe_area: SafeArea,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SafeArea {
    pub top: f64,
    pub right: f64,
    pub bottom: f64,
    pub left: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Orientation {
    Portrait,
    Landscape,
}
impl Orientation {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Portrait => "portrait",
            Self::Landscape => "landscape",
        }
    }
}

/// A rectangle in CSS px, y down.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rect {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

/// An insertion-ordered id -> rect map: iteration follows document order and lookup is O(1).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct OrderedRects {
    entries: Vec<(String, Rect)>,
    index: FastMap<String, usize>,
}

impl OrderedRects {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn insert(&mut self, id: String, rect: Rect) {
        if let Some(&i) = self.index.get(&id) {
            self.entries[i].1 = rect;
            return;
        }
        self.index.insert(id.clone(), self.entries.len());
        self.entries.push((id, rect));
    }
    pub fn get(&self, id: &str) -> Option<&Rect> {
        self.index.get(id).map(|&i| &self.entries[i].1)
    }
    pub fn has(&self, id: &str) -> bool {
        self.index.contains_key(id)
    }
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    pub fn iter(&self) -> impl Iterator<Item = (&String, &Rect)> {
        self.entries.iter().map(|(id, r)| (id, r))
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct LayoutResult {
    pub orientation: Orientation,
    pub dp_to_px: f64,
    pub rects: OrderedRects,
    /// Widget ids in document order (parents before children, hidden excluded).
    pub order: Vec<String>,
}

/// Landscape when the viewport is at least as wide as it is tall.
pub fn orientation_of(v: &Viewport) -> Orientation {
    if v.width >= v.height {
        Orientation::Landscape
    } else {
        Orientation::Portrait
    }
}

#[derive(Debug, Clone, Copy)]
struct DpRect {
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
}

fn resolve_spec(w: &Widget, orientation: Orientation) -> RectSpec {
    let override_spec: Option<&PartialRectSpec> = match orientation {
        Orientation::Portrait => w.portrait.as_ref(),
        Orientation::Landscape => w.landscape.as_ref(),
    };
    let Some(ov) = override_spec else {
        return w.rect.clone();
    };
    let mut out = w.rect.clone();
    if let Some(v) = ov.anchor_min {
        out.anchor_min = v;
    }
    if let Some(v) = ov.anchor_max {
        out.anchor_max = v;
    }
    if let Some(v) = ov.offset_min {
        out.offset_min = v;
    }
    if let Some(v) = ov.offset_max {
        out.offset_max = v;
    }
    if let Some(v) = ov.pivot {
        out.pivot = Some(v);
    }
    out
}

fn apply_spec(spec: &RectSpec, p: DpRect) -> DpRect {
    let pw = p.x1 - p.x0;
    let ph = p.y1 - p.y0;
    DpRect {
        x0: p.x0 + spec.anchor_min[0] * pw + spec.offset_min[0],
        y0: p.y0 + spec.anchor_min[1] * ph + spec.offset_min[1],
        x1: p.x0 + spec.anchor_max[0] * pw + spec.offset_max[0],
        y1: p.y0 + spec.anchor_max[1] * ph + spec.offset_max[1],
    }
}

fn hidden_set(hidden: &[String]) -> crate::fast_hash::FastSet<&str> {
    hidden.iter().map(String::as_str).collect()
}

fn place(
    w: &Widget,
    r: DpRect,
    orientation: Orientation,
    hidden: &crate::fast_hash::FastSet<&str>,
    dp_to_px: f64,
    rects: &mut OrderedRects,
    order: &mut Vec<String>,
) {
    rects.insert(
        w.id.clone(),
        Rect {
            x: r.x0 * dp_to_px,
            y: r.y0 * dp_to_px,
            w: (r.x1 - r.x0) * dp_to_px,
            h: (r.y1 - r.y0) * dp_to_px,
        },
    );
    order.push(w.id.clone());
    let children: Vec<&Widget> = w
        .children
        .iter()
        .filter(|c| !hidden.contains(c.id.as_str()))
        .collect();
    if w.kind == crate::doc_types::WidgetType::List {
        let iw = w.item_size.map(|v| v[0]).unwrap_or(0.0);
        let ih = w.item_size.map(|v| v[1]).unwrap_or(0.0);
        let s = w.spacing.unwrap_or(0.0);
        for (i, c) in children.iter().enumerate() {
            let (col, row) = if let Some(columns) = w.columns {
                let i = i as f64;
                (i % columns, (i / columns).floor())
            } else if w.direction == Some(ListDirection::Horizontal) {
                (i as f64, 0.0)
            } else {
                (0.0, i as f64)
            };
            let x0 = r.x0 + col * (iw + s);
            let y0 = r.y0 + row * (ih + s);
            place(
                c,
                DpRect {
                    x0,
                    y0,
                    x1: x0 + iw,
                    y1: y0 + ih,
                },
                orientation,
                hidden,
                dp_to_px,
                rects,
                order,
            );
        }
    } else {
        for c in children {
            place(
                c,
                apply_spec(&resolve_spec(c, orientation), r),
                orientation,
                hidden,
                dp_to_px,
                rects,
                order,
            );
        }
    }
}

/// Lays out every widget of a screen. dp space is y down; the result is in CSS px.
/// Hidden widgets and their descendants get no rect, and lists skip them.
pub fn layout_screen(
    doc: &UiDoc,
    screen: &Screen,
    v: &Viewport,
    hidden: &[String],
) -> LayoutResult {
    let hidden = hidden_set(hidden);
    let orientation = orientation_of(v);
    let (dw, dh) = match orientation {
        Orientation::Portrait => (doc.design.portrait[0], doc.design.portrait[1]),
        Orientation::Landscape => (doc.design.landscape[0], doc.design.landscape[1]),
    };
    let dp_to_px = (v.width / dw).min(v.height / dh);
    let inset = v.safe_area;
    let safe = DpRect {
        x0: inset.left / dp_to_px,
        y0: inset.top / dp_to_px,
        x1: (v.width - inset.right) / dp_to_px,
        y1: (v.height - inset.bottom) / dp_to_px,
    };
    let full = DpRect {
        x0: 0.0,
        y0: 0.0,
        x1: v.width / dp_to_px,
        y1: v.height / dp_to_px,
    };

    let mut rects = OrderedRects::new();
    let mut order = Vec::new();

    for w in &screen.widgets {
        if hidden.contains(w.id.as_str()) {
            continue;
        }
        let parent = if w.safe_area { safe } else { full };
        place(
            w,
            apply_spec(&resolve_spec(w, orientation), parent),
            orientation,
            &hidden,
            dp_to_px,
            &mut rects,
            &mut order,
        );
    }

    LayoutResult {
        orientation,
        dp_to_px,
        rects,
        order,
    }
}

/// Convenience for the common case of a fresh `Vec2` pair.
pub fn viewport(width: f64, height: f64, pixel_ratio: f64, safe_area: SafeArea) -> Viewport {
    Viewport {
        width,
        height,
        pixel_ratio,
        safe_area,
    }
}

/// The `Vec2` type is re-exported so callers building specs can use one import.
pub type LayoutVec2 = Vec2;
