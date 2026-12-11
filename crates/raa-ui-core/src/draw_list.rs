//! Port of uaa `src/render/draw-list.ts` and `src/render/types.ts`, as a streaming walk: the commands of one screen, in
//! document order (parents before children), are handed to a visitor one at a time. Everything a command needs is borrowed
//! from the document or lives in a retained [`DrawScratch`], so a frame allocates nothing once the scratch has grown.
use crate::anim::AnimSample;
use crate::asset_types::{RenderList, TextSlotDef, UiAsset, UiStateName};
use crate::bind::WidgetProps;
use crate::common::{Affine2, UaaError, UaaErrorCode};
use crate::doc_types::{
    DocAlign, ImageFit, Screen, UiDoc, Widget, WidgetType, slider_fraction, stepper_index,
};
use crate::fast_hash::FastMap;
use crate::fonts::UiFont;
use crate::layout::{LayoutResult, Orientation, Rect, Viewport};
use crate::lower::LowerError;
use crate::mapping::{AssetMapping, asset_mapping, slot_box_px};

/// One glyph of a laid-out line: code point and pen x (px from the run origin).
#[derive(Debug, Clone, Copy)]
pub struct LineGlyph {
    pub cp: u32,
    pub x: f64,
}

/// A laid-out and placed line (the owned form of uaa's `PlacedRun`): glyphs, size, shrink-to-fit scale and origin.
#[derive(Debug, Default, Clone)]
pub struct PlacedLine {
    pub glyphs: Vec<LineGlyph>,
    pub size_px: f64,
    pub width: f64,
    pub origin_x: f64,
    pub baseline_y: f64,
    pub scale: f64,
    /// Index of the text slot in the asset list (asset commands).
    pub slot: usize,
    /// A dimmed run (a stepper arrow at an end): its opacity is multiplied by `doc_types::STEPPER_DIM`.
    pub dim: bool,
}

/// The S7 layout rule on one line into `line` (`text_layout::layout_line` without allocation), then the S3 placement in a
/// y-down box (`place_in_box`): shrink-to-fit, vertical centring on the font metrics.
fn layout_place(
    font: &dyn UiFont,
    text: &str,
    size_px: f64,
    bx: &Rect,
    align: Align3,
    spacing_em: f64,
    line: &mut PlacedLine,
) -> Result<(), UaaError> {
    let k = size_px / font.units_per_em();
    let spacing = spacing_em * size_px;
    line.glyphs.clear();
    let mut pen = 0.0;
    let mut prev: Option<u32> = None;
    for ch in text.chars() {
        let cp = ch as u32;
        let Some(glyph) = font.glyph(cp) else {
            return Err(UaaError::new(
                UaaErrorCode::FontGlyph,
                "",
                format!(
                    "font {} has no glyph for '{}' (U+{:04X})",
                    font.id(),
                    ch,
                    cp
                ),
            ));
        };
        line.glyphs.push(LineGlyph { cp, x: pen });
        let pair = prev.map_or(0.0, |p| font.kerning(p, glyph.index));
        pen += (glyph.advance + pair) * k + spacing;
        prev = Some(glyph.index);
    }
    let width = if line.glyphs.is_empty() {
        0.0
    } else {
        pen - spacing
    };
    let scale = if width > 0.0 {
        (bx.w / width).min(1.0)
    } else {
        1.0
    };
    let w = width * scale;
    line.size_px = size_px;
    line.width = width;
    line.scale = scale;
    line.origin_x = match align {
        Align3::Left => bx.x,
        Align3::Center => bx.x + bx.w / 2.0 - w / 2.0,
        Align3::Right => bx.x + bx.w - w,
    };
    line.baseline_y = bx.y + bx.h / 2.0 + ((font.ascender() + font.descender()) / 2.0) * k * scale;
    Ok(())
}

#[derive(Clone, Copy)]
enum Align3 {
    Left,
    Center,
    Right,
}

pub struct AssetCommand<'c, 'a> {
    pub widget: &'a str,
    pub asset: &'a UiAsset,
    pub state: UiStateName,
    pub list: &'a RenderList,
    pub mapping: AssetMapping,
    pub opacity: f64,
    /// CSS px; the animation scale and offset about the pivot, composed parent to child.
    pub transform: Affine2,
    pub clip: Option<Rect>,
    /// The laid-out slots with text (`PlacedLine::slot` indexes `list.text_slots`).
    pub lines: &'c [PlacedLine],
}

impl<'a> AssetCommand<'_, 'a> {
    pub fn slot(&self, line: &PlacedLine) -> &'a TextSlotDef {
        &self.list.text_slots[line.slot]
    }
}

pub struct ShadowPx<'a> {
    pub offset: [f64; 2],
    pub blur: f64,
    pub color: &'a str,
    pub opacity: f64,
}

pub struct TextCommand<'c, 'a> {
    pub widget: &'a str,
    pub font: &'a dyn UiFont,
    pub line: &'c PlacedLine,
    /// The solid fill colour of the label (`#rrggbb`, opacity 1).
    pub fill_color: &'a str,
    /// Outline width in px and colour.
    pub outline: Option<(f64, &'a str)>,
    pub shadow: Option<ShadowPx<'a>>,
    pub opacity: f64,
    pub transform: Affine2,
    pub clip: Option<Rect>,
}

/// An image widget: the decoded file placed in `rect` (CSS px) by `fit` and `anchor`.
pub struct ImageCommand<'a> {
    pub widget: &'a str,
    pub file: &'a str,
    pub rect: Rect,
    pub fit: ImageFit,
    pub anchor: [f64; 2],
    /// `#rrggbb` multiplied into the image colour.
    pub tint: &'a str,
    pub opacity: f64,
    pub transform: Affine2,
    pub clip: Option<Rect>,
}

pub enum DrawCommand<'c, 'a> {
    Asset(AssetCommand<'c, 'a>),
    Text(TextCommand<'c, 'a>),
    Image(ImageCommand<'a>),
}

/// The font lookup of the draw list (uaa `FontRegistry.get`).
pub trait FontLookup {
    fn get(&self, family: &str, weight: u32) -> Option<&dyn UiFont>;
}

/// The per-screen widget tables, built once when a screen is entered.
#[derive(Debug, Default, Clone)]
pub struct ScreenTables {
    pub index_of: FastMap<String, usize>,
    pub parent: Vec<Option<usize>>,
    pub paths: Vec<Vec<usize>>,
}

impl ScreenTables {
    pub fn new(screen: &Screen) -> Self {
        fn visit(
            ws: &[Widget],
            parent: Option<usize>,
            path: &mut Vec<usize>,
            t: &mut ScreenTables,
        ) {
            for (i, w) in ws.iter().enumerate() {
                path.push(i);
                let idx = t.paths.len();
                t.index_of.insert(w.id.clone(), idx);
                t.parent.push(parent);
                t.paths.push(path.clone());
                visit(&w.children, Some(idx), path, t);
                path.pop();
            }
        }
        let mut t = ScreenTables::default();
        visit(&screen.widgets, None, &mut Vec::new(), &mut t);
        t
    }

    pub fn len(&self) -> usize {
        self.paths.len()
    }

    pub fn is_empty(&self) -> bool {
        self.paths.is_empty()
    }

    pub fn widget<'a>(&self, screen: &'a Screen, idx: usize) -> &'a Widget {
        let p = &self.paths[idx];
        let mut w = &screen.widgets[p[0]];
        for &i in &p[1..] {
            w = &w.children[i];
        }
        w
    }
}

/// The overlap of two rectangles (zero-sized when they do not meet).
fn intersect(a: &Rect, b: &Rect) -> Rect {
    let x0 = a.x.max(b.x);
    let y0 = a.y.max(b.y);
    let x1 = (a.x + a.w).min(b.x + b.w);
    let y1 = (a.y + a.h).min(b.y + b.h);
    Rect {
        x: x0,
        y: y0,
        w: (x1 - x0).max(0.0),
        h: (y1 - y0).max(0.0),
    }
}

/// Retained buffers of the walk.
#[derive(Default)]
pub struct DrawScratch {
    lines: Vec<PlacedLine>,
    world: Vec<(Affine2, f64)>,
    /// The clip rectangle of each widget (its own `clip` container or the nearest clipping ancestor).
    clips: Vec<Option<Rect>>,
}

pub struct DrawListInput<'a> {
    pub doc: &'a UiDoc,
    pub screen: &'a Screen,
    pub tables: &'a ScreenTables,
    pub layout: &'a LayoutResult,
    pub assets: &'a FastMap<String, UiAsset>,
    pub fonts: &'a dyn FontLookup,
    pub images: &'a FastMap<String, crate::common::ImageData>,
    pub states: &'a FastMap<String, UiStateName>,
    pub props: &'a FastMap<String, WidgetProps>,
    /// A sample per widget with an active animation (None otherwise).
    pub anims: &'a FastMap<String, Option<AnimSample>>,
    pub viewport: Viewport,
    /// The keycapture widget waiting for a key (its slot `label` shows `captureText`).
    pub capturing: Option<&'a str>,
}

pub const IDENTITY: Affine2 = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];

/// m after n (n is applied first): x' = a x + c y + e, y' = b x + d y + f.
pub fn compose_affine(m: Affine2, n: Affine2) -> Affine2 {
    [
        m[0] * n[0] + m[2] * n[1],
        m[1] * n[0] + m[3] * n[1],
        m[0] * n[2] + m[2] * n[3],
        m[1] * n[2] + m[3] * n[3],
        m[0] * n[4] + m[2] * n[5] + m[4],
        m[1] * n[4] + m[3] * n[5] + m[5],
    ]
}

fn pivot_of(w: &Widget, orientation: Orientation) -> [f64; 2] {
    let over = match orientation {
        Orientation::Portrait => w.portrait.as_ref(),
        Orientation::Landscape => w.landscape.as_ref(),
    };
    over.and_then(|o| o.pivot)
        .or(w.rect.pivot)
        .unwrap_or([0.5, 0.5])
}

/// A sample as an affine in px: scale about the pivot point of rect, then the offset.
pub fn sample_affine(s: &AnimSample, rect: &Rect, pivot: [f64; 2]) -> Affine2 {
    let px = rect.x + pivot[0] * rect.w;
    let py = rect.y + pivot[1] * rect.h;
    [
        s.scale,
        0.0,
        0.0,
        s.scale,
        px - s.scale * px + s.dx,
        py - s.scale * py + s.dy,
    ]
}

fn doc_align(a: DocAlign) -> Align3 {
    match a {
        DocAlign::Left => Align3::Left,
        DocAlign::Center => Align3::Center,
        DocAlign::Right => Align3::Right,
    }
}

fn slot_align(a: crate::asset_types::Align) -> Align3 {
    match a {
        crate::asset_types::Align::Left => Align3::Left,
        crate::asset_types::Align::Center => Align3::Center,
        crate::asset_types::Align::Right => Align3::Right,
    }
}

fn require_font<'a>(
    fonts: &'a dyn FontLookup,
    family: &str,
    weight: u32,
    widget: &str,
) -> Result<&'a dyn UiFont, UaaError> {
    fonts.get(family, weight).ok_or_else(|| {
        UaaError::new(
            UaaErrorCode::FontMissing,
            widget,
            format!("widget '{widget}' needs font {family}:{weight}, which is not loaded"),
        )
    })
}

/// Slot text: the widget's own `label` text (an option widget's value text) for the slot `label`, else props.text (a string
/// for the first slot, a record by slot id), else the doc text.
fn slot_text<'t>(
    slot: &TextSlotDef,
    first: bool,
    props: &'t WidgetProps,
    doc_text: &'t [(String, String)],
    label: Option<&'t str>,
) -> &'t str {
    if let Some(l) = label
        && slot.id == "label"
    {
        return l;
    }
    if let Some(t) = &props.text
        && first
    {
        return t;
    }
    if let Some((_, t)) = props.slot_text.iter().find(|(k, _)| *k == slot.id) {
        return t;
    }
    doc_text
        .iter()
        .find(|(k, _)| *k == slot.id)
        .map_or("", |(_, t)| t.as_str())
}

static NO_PROPS: WidgetProps = WidgetProps {
    text: None,
    slot_text: Vec::new(),
    value: None,
    disabled: None,
    visible: None,
    opacity: None,
    fill: None,
    scale: None,
    offset: None,
    place: None,
};

struct Ctx<'a> {
    widget: &'a Widget,
    rect: Rect,
    props: &'a WidgetProps,
    opacity: f64,
    transform: Affine2,
}

#[allow(clippy::too_many_arguments)]
fn asset_command<'c, 'a>(
    input: &DrawListInput<'a>,
    ctx: &Ctx<'a>,
    lines: &'c mut Vec<PlacedLine>,
    asset_id: &str,
    doc_text: &'a [(String, String)],
    clip: Option<Rect>,
    label: Option<&'a str>,
    arrows: Option<(bool, bool)>,
) -> Result<AssetCommand<'c, 'a>, UaaError> {
    let widget = ctx.widget;
    let asset = input.assets.get(asset_id).ok_or_else(|| {
        UaaError::new(
            UaaErrorCode::UiDocRef,
            &widget.id,
            format!(
                "widget '{}' uses asset '{asset_id}', which is not loaded",
                widget.id
            ),
        )
    })?;
    let state = input
        .states
        .get(&widget.id)
        .copied()
        .unwrap_or(UiStateName::Normal);
    let list: &'a RenderList = &asset.states[state.index()];
    let mapping = asset_mapping(
        asset.frame,
        asset.nine_slice,
        ctx.rect,
        input.layout.dp_to_px,
    );
    let mut n = 0usize;
    for (i, slot) in list.text_slots.iter().enumerate() {
        let text = slot_text(slot, i == 0, ctx.props, doc_text, label);
        if text.is_empty() {
            continue;
        }
        // The widget's `uppercase` also applies to the text slots of a button or badge.
        let upper;
        let text = if widget.uppercase == Some(true) {
            upper = text.to_uppercase();
            upper.as_str()
        } else {
            text
        };
        let font = require_font(input.fonts, &slot.font.family, slot.font.weight, &widget.id)?;
        let centre = [
            (slot.bx.min[0] + slot.bx.max[0]) / 2.0,
            (slot.bx.min[1] + slot.bx.max[1]) / 2.0,
        ];
        if lines.len() <= n {
            lines.push(PlacedLine::default());
        }
        let line = &mut lines[n];
        layout_place(
            font,
            text,
            slot.size * mapping.scale_at(centre),
            &slot_box_px_rect(&mapping, slot),
            slot_align(slot.align),
            0.0,
            line,
        )?;
        line.slot = i;
        line.dim = false;
        n += 1;
    }
    // A stepper's "<" and ">" in the style of the slot `label`, at the plate's ends on the slot's line (dimmed at an end).
    if let Some((dim_left, dim_right)) = arrows
        && let Some((li, slot)) = list
            .text_slots
            .iter()
            .enumerate()
            .find(|(_, s)| s.id == "label")
    {
        let font = require_font(input.fonts, &slot.font.family, slot.font.weight, &widget.id)?;
        let centre = [
            (slot.bx.min[0] + slot.bx.max[0]) / 2.0,
            (slot.bx.min[1] + slot.bx.max[1]) / 2.0,
        ];
        let size = slot.size * mapping.scale_at(centre);
        let bx = slot_box_px_rect(&mapping, slot);
        let pad = bx.h / 2.0;
        let ends = Rect {
            x: ctx.rect.x + pad,
            y: bx.y,
            w: (ctx.rect.w - 2.0 * pad).max(0.0),
            h: bx.h,
        };
        for (text, align, dim) in [
            ("<", Align3::Left, dim_left),
            (">", Align3::Right, dim_right),
        ] {
            if lines.len() <= n {
                lines.push(PlacedLine::default());
            }
            let line = &mut lines[n];
            layout_place(font, text, size, &ends, align, 0.0, line)?;
            line.slot = li;
            line.dim = dim;
            n += 1;
        }
    }
    Ok(AssetCommand {
        widget: &widget.id,
        asset,
        state,
        list,
        mapping,
        opacity: ctx.opacity,
        transform: ctx.transform,
        clip,
        lines: &lines[..n],
    })
}

fn slot_box_px_rect(m: &AssetMapping, slot: &TextSlotDef) -> Rect {
    let r = slot_box_px(m, &slot.bx);
    Rect {
        x: r.x,
        y: r.y,
        w: r.w,
        h: r.h,
    }
}

/// Walks the draw list of a laid-out screen in document order (parents before children); `visit` gets each command.
pub fn for_each_command<'a>(
    input: &DrawListInput<'a>,
    scratch: &mut DrawScratch,
    visit: &mut dyn FnMut(&DrawCommand<'_, 'a>) -> Result<(), LowerError>,
) -> Result<(), LowerError> {
    let layout = input.layout;
    let dp_to_px = layout.dp_to_px;
    let tables = input.tables;
    scratch.world.clear();
    scratch.world.resize(tables.len(), (IDENTITY, 1.0));
    scratch.clips.clear();
    scratch.clips.resize(tables.len(), None);
    let DrawScratch {
        lines,
        world,
        clips,
    } = scratch;

    for id in &layout.order {
        let (Some(&idx), Some(rect)) = (tables.index_of.get(id.as_str()), layout.rects.get(id))
        else {
            continue;
        };
        let widget = tables.widget(input.screen, idx);
        let rect = *rect;
        let base = tables.parent[idx].map_or((IDENTITY, 1.0), |p| world[p]);
        let sample = input.anims.get(id).copied().flatten();
        let props = input.props.get(id).unwrap_or(&NO_PROPS);
        let prop_opacity = props.opacity.unwrap_or(1.0);
        // A bound transform (bind.transform) joins the animation sample: scale about the pivot, then a translation in px.
        let sample = if props.scale.is_some() || props.offset.is_some() || props.place.is_some() {
            let s = sample.unwrap_or(AnimSample {
                scale: 1.0,
                dx: 0.0,
                dy: 0.0,
                opacity: 1.0,
            });
            let off = props.offset.unwrap_or([0.0, 0.0]);
            let pl = props.place.unwrap_or([0.0, 0.0]);
            Some(AnimSample {
                scale: props.scale.unwrap_or(1.0) * s.scale,
                dx: s.dx + off[0] * dp_to_px + pl[0] * input.viewport.width,
                dy: s.dy + off[1] * dp_to_px + pl[1] * input.viewport.height,
                opacity: s.opacity,
            })
        } else {
            sample
        };
        let own = match sample {
            None => {
                if prop_opacity == 1.0 {
                    base
                } else {
                    (base.0, base.1 * prop_opacity)
                }
            }
            Some(s) => (
                compose_affine(
                    base.0,
                    sample_affine(&s, &rect, pivot_of(widget, layout.orientation)),
                ),
                base.1 * s.opacity * prop_opacity,
            ),
        };
        world[idx] = own;
        // A `clip` container cuts its whole subtree at its rectangle; nested ones intersect.
        let inherited = tables.parent[idx].and_then(|p| clips[p]);
        let clip_here = if widget.clip == Some(true) {
            Some(match inherited {
                Some(c) => intersect(&c, &rect),
                None => rect,
            })
        } else {
            inherited
        };
        clips[idx] = clip_here;
        let ctx = Ctx {
            widget,
            rect,
            props,
            opacity: own.1,
            transform: own.0,
        };
        match widget.kind {
            WidgetType::Button | WidgetType::Badge => {
                let asset = widget.asset.as_deref().unwrap_or("");
                let c = asset_command(
                    input,
                    &ctx,
                    lines,
                    asset,
                    &widget.slot_text,
                    clip_here,
                    None,
                    None,
                )?;
                visit(&DrawCommand::Asset(c))?;
            }
            WidgetType::Panel | WidgetType::Icon => {
                let asset = widget.asset.as_deref().unwrap_or("");
                let c = asset_command(input, &ctx, lines, asset, &[], clip_here, None, None)?;
                visit(&DrawCommand::Asset(c))?;
            }
            WidgetType::Toggle => {
                let on = ctx.props.value.unwrap_or(0.0) != 0.0;
                let label = if on {
                    &widget.on_text
                } else {
                    &widget.off_text
                };
                let asset = widget.asset.as_deref().unwrap_or("");
                let c = asset_command(
                    input,
                    &ctx,
                    lines,
                    asset,
                    &widget.slot_text,
                    clip_here,
                    Some(label.as_deref().unwrap_or("")),
                    None,
                )?;
                visit(&DrawCommand::Asset(c))?;
            }
            WidgetType::Stepper => {
                let n = widget.options.len();
                let at = stepper_index(ctx.props.value, n);
                let label = widget.options.get(at).map_or("", |o| o.0.as_str());
                let ends = (!widget.wrap && at == 0, !widget.wrap && at + 1 >= n);
                let asset = widget.asset.as_deref().unwrap_or("");
                let c = asset_command(
                    input,
                    &ctx,
                    lines,
                    asset,
                    &[],
                    clip_here,
                    Some(label),
                    Some(ends),
                )?;
                visit(&DrawCommand::Asset(c))?;
            }
            WidgetType::KeyCapture => {
                let label = if input.capturing == Some(widget.id.as_str()) {
                    Some(widget.capture_text.as_deref().unwrap_or(""))
                } else {
                    None
                };
                let asset = widget.asset.as_deref().unwrap_or("");
                let c = asset_command(
                    input,
                    &ctx,
                    lines,
                    asset,
                    &widget.slot_text,
                    clip_here,
                    label,
                    None,
                )?;
                visit(&DrawCommand::Asset(c))?;
            }
            WidgetType::Slider => {
                if let Some(plate) = &widget.asset {
                    let c = asset_command(input, &ctx, lines, plate, &[], clip_here, None, None)?;
                    visit(&DrawCommand::Asset(c))?;
                }
                if let Some(track) = &widget.track {
                    let c = asset_command(input, &ctx, lines, track, &[], clip_here, None, None)?;
                    visit(&DrawCommand::Asset(c))?;
                }
                let frac = slider_fraction(
                    widget.min.unwrap_or(0.0),
                    widget.max.unwrap_or(1.0),
                    ctx.props.value,
                );
                let clip = Rect {
                    x: rect.x,
                    y: rect.y,
                    w: frac * rect.w,
                    h: rect.h,
                };
                let fill = ctx
                    .props
                    .fill
                    .as_deref()
                    .or(widget.fill.as_deref())
                    .unwrap_or("");
                let c = asset_command(
                    input,
                    &ctx,
                    lines,
                    fill,
                    &[],
                    Some(clip_here.map_or(clip, |c| intersect(&c, &clip))),
                    None,
                    None,
                )?;
                visit(&DrawCommand::Asset(c))?;
            }
            WidgetType::Progress => {
                let raw = ctx.props.value.or(widget.value).unwrap_or(0.0);
                let value = raw.max(0.0).min(1.0);
                if let Some(track) = &widget.track {
                    let c = asset_command(input, &ctx, lines, track, &[], clip_here, None, None)?;
                    visit(&DrawCommand::Asset(c))?;
                }
                let clip = Rect {
                    x: rect.x,
                    y: rect.y,
                    w: value * rect.w,
                    h: rect.h,
                };
                let fill = ctx
                    .props
                    .fill
                    .as_deref()
                    .or(widget.fill.as_deref())
                    .unwrap_or("");
                let c = asset_command(
                    input,
                    &ctx,
                    lines,
                    fill,
                    &[],
                    Some(clip_here.map_or(clip, |c| intersect(&c, &clip))),
                    None,
                    None,
                )?;
                visit(&DrawCommand::Asset(c))?;
            }
            WidgetType::Label => {
                let text = ctx
                    .props
                    .text
                    .as_deref()
                    .or(widget.text.as_deref())
                    .unwrap_or("");
                if text.is_empty() {
                    continue;
                }
                let upper;
                let text = if widget.uppercase == Some(true) {
                    upper = text.to_uppercase();
                    upper.as_str()
                } else {
                    text
                };
                let spec = widget.font.as_ref().expect("label font");
                let font = require_font(input.fonts, &spec.family, spec.weight as u32, id)?;
                if lines.is_empty() {
                    lines.push(PlacedLine::default());
                }
                let align = doc_align(widget.align.unwrap_or(DocAlign::Left));
                layout_place(
                    font,
                    text,
                    widget.size.unwrap_or(0.0) * dp_to_px,
                    &rect,
                    align,
                    widget.tracking.unwrap_or(0.0),
                    &mut lines[0],
                )?;
                visit(&DrawCommand::Text(TextCommand {
                    widget: &widget.id,
                    font,
                    line: &lines[0],
                    fill_color: widget.color.as_deref().unwrap_or(""),
                    outline: widget
                        .outline
                        .as_ref()
                        .map(|o| (o.width * dp_to_px, o.color.as_str())),
                    shadow: widget.shadow.as_ref().map(|s| ShadowPx {
                        offset: [s.offset[0] * dp_to_px, s.offset[1] * dp_to_px],
                        blur: s.blur * dp_to_px,
                        color: s.color.as_str(),
                        opacity: s.opacity,
                    }),
                    opacity: ctx.opacity,
                    transform: ctx.transform,
                    clip: clip_here,
                }))?;
            }
            WidgetType::Image => {
                let Some(file) = widget.file.as_deref() else {
                    continue;
                };
                visit(&DrawCommand::Image(ImageCommand {
                    widget: &widget.id,
                    file,
                    rect,
                    fit: widget.fit.unwrap_or(ImageFit::Cover),
                    anchor: widget.anchor.unwrap_or([0.5, 0.5]),
                    tint: widget.tint.as_deref().unwrap_or("#ffffff"),
                    opacity: ctx.opacity * widget.opacity.unwrap_or(1.0),
                    transform: ctx.transform,
                    clip: clip_here,
                }))?;
            }
            WidgetType::Group | WidgetType::List => {}
        }
    }
    Ok(())
}
