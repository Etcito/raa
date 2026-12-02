//! Port of uaa `src/render/draw-list.ts` and `src/render/types.ts`: the draw list of one screen, from its layout, states,
//! props and animations. Commands borrow the document's assets and the font registry.
use crate::anim::AnimSample;
use crate::asset_types::{Paint, RenderList, TextSlotDef, UiAsset, UiStateName};
use crate::bind::WidgetProps;
use crate::common::{Affine2, UaaError, UaaErrorCode};
use crate::doc_types::{DocAlign, LabelOutline, LabelShadow, Screen, UiDoc, Widget, WidgetType};
use crate::fonts::UiFont;
use crate::layout::{LayoutResult, Orientation, Rect, Viewport};
use crate::mapping::{AssetMapping, asset_mapping, slot_box_px};
use crate::text_layout::{self, Align, PlacedRun, layout_line, place_in_box};
use std::collections::HashMap;

/// One text slot of an asset command, laid out in CSS px.
pub struct DrawSlot<'a> {
    pub slot: &'a TextSlotDef,
    pub text: String,
    pub placed: PlacedRun<'a>,
}

pub struct AssetCommand<'a> {
    pub widget: &'a str,
    pub asset: &'a UiAsset,
    pub state: UiStateName,
    pub list: &'a RenderList,
    pub rect: Rect,
    pub mapping: AssetMapping,
    pub opacity: f64,
    /// CSS px; the animation scale and offset about the pivot, composed parent to child.
    pub transform: Affine2,
    pub clip: Option<Rect>,
    pub slots: Vec<DrawSlot<'a>>,
}

pub struct LabelOutlinePx {
    pub width_px: f64,
    pub color: String,
    pub opacity: f64,
}

pub struct LabelShadowPx {
    pub offset: [f64; 2],
    pub blur: f64,
    pub color: String,
    pub opacity: f64,
}

pub struct TextCommand<'a> {
    pub widget: &'a str,
    pub placed: PlacedRun<'a>,
    pub fill: Paint,
    pub outline: Option<LabelOutlinePx>,
    pub shadow: Option<LabelShadowPx>,
    pub opacity: f64,
    pub transform: Affine2,
    pub clip: Option<Rect>,
}

pub enum DrawCommand<'a> {
    Asset(AssetCommand<'a>),
    Text(TextCommand<'a>),
}

pub struct DrawList<'a> {
    pub viewport: Viewport,
    /// Paint order: document order, parents before children.
    pub commands: Vec<DrawCommand<'a>>,
}

/// The font lookup of the draw list (uaa `FontRegistry.get`).
pub trait FontLookup {
    fn get(&self, family: &str, weight: u32) -> Option<&dyn UiFont>;
}

pub struct DrawListInput<'a> {
    pub doc: &'a UiDoc,
    pub screen: &'a Screen,
    pub layout: &'a LayoutResult,
    pub assets: &'a HashMap<String, UiAsset>,
    pub fonts: &'a dyn FontLookup,
    pub states: &'a HashMap<String, UiStateName>,
    pub props: &'a HashMap<String, WidgetProps>,
    pub anims: &'a HashMap<String, AnimSample>,
    pub viewport: Viewport,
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

fn tl_rect(r: &Rect) -> text_layout::Rect {
    text_layout::Rect {
        x: r.x,
        y: r.y,
        w: r.w,
        h: r.h,
    }
}

fn doc_align(a: DocAlign) -> Align {
    match a {
        DocAlign::Left => Align::Left,
        DocAlign::Center => Align::Center,
        DocAlign::Right => Align::Right,
    }
}

fn slot_align(a: crate::asset_types::Align) -> Align {
    match a {
        crate::asset_types::Align::Left => Align::Left,
        crate::asset_types::Align::Center => Align::Center,
        crate::asset_types::Align::Right => Align::Right,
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

/// Slot text: props.text (a string for the first slot, a record by slot id), else the doc text.
fn slot_text(
    slot: &TextSlotDef,
    first: bool,
    props: &WidgetProps,
    doc_text: &[(String, String)],
) -> String {
    if let Some(t) = &props.text
        && first
    {
        return t.clone();
    }
    if let Some((_, t)) = props.slot_text.iter().find(|(k, _)| *k == slot.id) {
        return t.clone();
    }
    doc_text
        .iter()
        .find(|(k, _)| *k == slot.id)
        .map_or_else(String::new, |(_, t)| t.clone())
}

struct Ctx<'a> {
    widget: &'a Widget,
    rect: Rect,
    props: &'a WidgetProps,
    opacity: f64,
    transform: Affine2,
}

fn asset_command<'a>(
    input: &DrawListInput<'a>,
    ctx: &Ctx<'a>,
    asset_id: &str,
    doc_text: &[(String, String)],
    clip: Option<Rect>,
) -> Result<AssetCommand<'a>, UaaError> {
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
    let list: &RenderList = &asset.states[state.index()];
    let mapping = asset_mapping(
        asset.frame,
        asset.nine_slice,
        ctx.rect,
        input.layout.dp_to_px,
    );
    let mut slots = Vec::new();
    for (i, slot) in list.text_slots.iter().enumerate() {
        let text = slot_text(slot, i == 0, ctx.props, doc_text);
        if text.is_empty() {
            continue;
        }
        let font = require_font(input.fonts, &slot.font.family, slot.font.weight, &widget.id)?;
        let centre = [
            (slot.bx.min[0] + slot.bx.max[0]) / 2.0,
            (slot.bx.min[1] + slot.bx.max[1]) / 2.0,
        ];
        let run = layout_line(font, &text, slot.size * mapping.scale_at(centre), 0.0)?;
        let placed = place_in_box(
            run,
            tl_rect(&slot_box_px(&mapping, &slot.bx)),
            slot_align(slot.align),
        );
        slots.push(DrawSlot { slot, text, placed });
    }
    Ok(AssetCommand {
        widget: &widget.id,
        asset,
        state,
        list,
        rect: ctx.rect,
        mapping,
        opacity: ctx.opacity,
        transform: ctx.transform,
        clip,
        slots,
    })
}

static NO_PROPS: WidgetProps = WidgetProps {
    text: None,
    slot_text: Vec::new(),
    value: None,
    disabled: None,
    visible: None,
    opacity: None,
    fill: None,
};

/// The draw list of a laid-out screen, in document order (parents before children).
pub fn build_draw_list<'a>(input: &DrawListInput<'a>) -> Result<DrawList<'a>, UaaError> {
    let layout = input.layout;
    let dp_to_px = layout.dp_to_px;
    let mut widgets: HashMap<&str, &Widget> = HashMap::new();
    let mut parents: HashMap<&str, Option<&str>> = HashMap::new();
    fn visit<'w>(
        w: &'w Widget,
        parent: Option<&'w str>,
        widgets: &mut HashMap<&'w str, &'w Widget>,
        parents: &mut HashMap<&'w str, Option<&'w str>>,
    ) {
        widgets.insert(&w.id, w);
        parents.insert(&w.id, parent);
        for c in &w.children {
            visit(c, Some(&w.id), widgets, parents);
        }
    }
    for w in &input.screen.widgets {
        visit(w, None, &mut widgets, &mut parents);
    }
    let mut world: HashMap<&str, (Affine2, f64)> = HashMap::new();
    let mut commands = Vec::new();

    for id in &layout.order {
        let (Some(widget), Some(rect)) = (widgets.get(id.as_str()).copied(), layout.rects.get(id))
        else {
            continue;
        };
        let rect = *rect;
        let parent = parents.get(id.as_str()).copied().flatten();
        let base = parent
            .and_then(|p| world.get(p).copied())
            .unwrap_or((IDENTITY, 1.0));
        let sample = input.anims.get(id);
        let props = input.props.get(id).unwrap_or(&NO_PROPS);
        let prop_opacity = props.opacity.unwrap_or(1.0);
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
                    sample_affine(s, &rect, pivot_of(widget, layout.orientation)),
                ),
                base.1 * s.opacity * prop_opacity,
            ),
        };
        world.insert(&widget.id, own);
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
                commands.push(DrawCommand::Asset(asset_command(
                    input,
                    &ctx,
                    asset,
                    &widget.slot_text,
                    None,
                )?));
            }
            WidgetType::Panel | WidgetType::Icon => {
                let asset = widget.asset.as_deref().unwrap_or("");
                commands.push(DrawCommand::Asset(asset_command(
                    input,
                    &ctx,
                    asset,
                    &[],
                    None,
                )?));
            }
            WidgetType::Progress => {
                let raw = ctx.props.value.or(widget.value).unwrap_or(0.0);
                let value = raw.max(0.0).min(1.0);
                if let Some(track) = &widget.track {
                    commands.push(DrawCommand::Asset(asset_command(
                        input,
                        &ctx,
                        track,
                        &[],
                        None,
                    )?));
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
                commands.push(DrawCommand::Asset(asset_command(
                    input,
                    &ctx,
                    fill,
                    &[],
                    Some(clip),
                )?));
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
                let spec = widget.font.as_ref().expect("label font");
                let font = require_font(input.fonts, &spec.family, spec.weight as u32, id)?;
                let run = layout_line(font, text, widget.size.unwrap_or(0.0) * dp_to_px, 0.0)?;
                let align = doc_align(widget.align.unwrap_or(DocAlign::Left));
                let (outline, shadow): (&Option<LabelOutline>, &Option<LabelShadow>) =
                    (&widget.outline, &widget.shadow);
                commands.push(DrawCommand::Text(TextCommand {
                    widget: &widget.id,
                    placed: place_in_box(run, tl_rect(&rect), align),
                    fill: Paint::Solid {
                        color: widget.color.clone().unwrap_or_default(),
                        opacity: 1.0,
                    },
                    outline: outline.as_ref().map(|o| LabelOutlinePx {
                        width_px: o.width * dp_to_px,
                        color: o.color.clone(),
                        opacity: 1.0,
                    }),
                    shadow: shadow.as_ref().map(|s| LabelShadowPx {
                        offset: [s.offset[0] * dp_to_px, s.offset[1] * dp_to_px],
                        blur: s.blur * dp_to_px,
                        color: s.color.clone(),
                        opacity: s.opacity,
                    }),
                    opacity: ctx.opacity,
                    transform: ctx.transform,
                    clip: None,
                }));
            }
            WidgetType::Group | WidgetType::List => {}
        }
    }
    Ok(DrawList {
        viewport: input.viewport,
        commands,
    })
}
