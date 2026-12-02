//! Port of the builder half of uaa `src/asset/load.ts`: turns the JSON of an already validated
//! `.ui.json` file into a [`UiAsset`]. It trusts its input (the validators in `validate_asset`
//! run first) and panics on malformed JSON; it never returns an error.
use crate::asset_types::*;
use crate::common::{Affine2, Box2, Vec2};
use serde_json::Value;
use std::sync::Arc;

fn f(v: &Value) -> f64 {
    v.as_f64().expect("number")
}
fn s(v: &Value) -> String {
    v.as_str().expect("string").to_string()
}
fn vec2(v: &Value) -> Vec2 {
    [f(&v[0]), f(&v[1])]
}
fn bx(v: &Value) -> Box2 {
    Box2 {
        min: vec2(&v["min"]),
        max: vec2(&v["max"]),
    }
}
fn affine(v: &Value) -> Affine2 {
    let mut a = [0.0; 6];
    for (i, o) in a.iter_mut().enumerate() {
        *o = f(&v[i]);
    }
    a
}
fn opt_f(v: &Value, default: f64) -> f64 {
    if v.is_null() { default } else { f(v) }
}

fn stops(v: &Value, opacity_mul: f64) -> Vec<GradientStop> {
    v.as_array()
        .expect("stops")
        .iter()
        .map(|st| GradientStop {
            at: f(&st["at"]),
            color: s(&st["color"]),
            opacity: opt_f(&st["opacity"], 1.0) * opacity_mul,
        })
        .collect()
}

/// A part paint as stored in the file (already baked: opacity inside each stop).
fn part_paint(v: &Value) -> Paint {
    match v["kind"].as_str().expect("paint kind") {
        "solid" => Paint::Solid {
            color: s(&v["color"]),
            opacity: f(&v["opacity"]),
        },
        "linear" => Paint::Linear {
            xf: affine(&v["xf"]),
            from: vec2(&v["from"]),
            to: vec2(&v["to"]),
            stops: stops(&v["stops"], 1.0),
        },
        "radial" => Paint::Radial {
            xf: affine(&v["xf"]),
            center: vec2(&v["center"]),
            radius: f(&v["radius"]),
            focal: vec2(&v["focal"]),
            stops: stops(&v["stops"], 1.0),
        },
        k => panic!("paint kind {k}"),
    }
}

/// A text slot fill in S2 DrawingPaint form: bake opacity into every stop (load.ts `slotPaint`).
fn slot_paint(v: &Value) -> Paint {
    let opacity = opt_f(&v["opacity"], 1.0);
    let g = &v["gradient"];
    if g.is_null() {
        return Paint::Solid {
            color: s(&v["color"]),
            opacity,
        };
    }
    let st = stops(&g["stops"], opacity);
    let ident = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    if g["kind"] == "linear" {
        return Paint::Linear {
            xf: ident,
            from: vec2(&g["from"]),
            to: vec2(&g["to"]),
            stops: st,
        };
    }
    let center = vec2(&g["center"]);
    let focal = if g["focal"].is_null() {
        center
    } else {
        vec2(&g["focal"])
    };
    Paint::Radial {
        xf: ident,
        center,
        radius: f(&g["radius"]),
        focal,
        stops: st,
    }
}

fn co(v: &Value) -> ColorOpacity {
    ColorOpacity {
        color: s(&v["color"]),
        opacity: f(&v["opacity"]),
    }
}

fn effect(v: &Value) -> Effect {
    match v["kind"].as_str().expect("effect kind") {
        "dropShadow" => Effect::DropShadow {
            offset: vec2(&v["offset"]),
            blur: f(&v["blur"]),
            spread: f(&v["spread"]),
            color: s(&v["color"]),
            opacity: f(&v["opacity"]),
        },
        "glow" => Effect::Glow {
            radius: f(&v["radius"]),
            color: s(&v["color"]),
            opacity: f(&v["opacity"]),
        },
        "outline" => Effect::Outline {
            width: f(&v["width"]),
            color: s(&v["color"]),
            opacity: f(&v["opacity"]),
        },
        "bevel" => Effect::Bevel {
            width: f(&v["width"]),
            angle_deg: f(&v["angleDeg"]),
            highlight: co(&v["highlight"]),
            shadow: co(&v["shadow"]),
        },
        "gloss" => Effect::Gloss {
            inset: f(&v["inset"]),
            extent: f(&v["extent"]),
            color: s(&v["color"]),
            opacity: f(&v["opacity"]),
        },
        k => panic!("effect kind {k}"),
    }
}

fn effects(v: &Value) -> Vec<Effect> {
    v.as_array().expect("effects").iter().map(effect).collect()
}

fn item(v: &Value) -> RenderItem {
    RenderItem {
        element: s(&v["element"]),
        opacity: f(&v["opacity"]),
        parts: v["parts"]
            .as_array()
            .expect("parts")
            .iter()
            .map(|p| RenderPart {
                loops: p["loops"]
                    .as_array()
                    .expect("loops")
                    .iter()
                    .map(|l| l.as_array().expect("loop").iter().map(f).collect())
                    .collect(),
                rule: if p["rule"] == "evenodd" {
                    FillRule::EvenOdd
                } else {
                    FillRule::NonZero
                },
                paint: part_paint(&p["paint"]),
            })
            .collect(),
        effects: effects(&v["effects"]),
        bounds: bx(&v["bounds"]),
    }
}

fn slot(v: &Value) -> TextSlotDef {
    TextSlotDef {
        id: s(&v["id"]),
        bx: bx(&v["box"]),
        font: FontRef {
            family: s(&v["font"]["family"]),
            weight: f(&v["font"]["weight"]) as u32,
        },
        size: f(&v["size"]),
        align: match v["align"].as_str().expect("align") {
            "left" => Align::Left,
            "center" => Align::Center,
            _ => Align::Right,
        },
        fill: slot_paint(&v["fill"]),
        outline: if v["outline"].is_null() {
            None
        } else {
            let o = &v["outline"];
            Some(TextOutline {
                width: f(&o["width"]),
                color: s(&o["color"]),
                opacity: f(&o["opacity"]),
            })
        },
        effects: effects(&v["effects"]),
    }
}

fn list(v: &Value) -> RenderList {
    RenderList {
        items: v["items"]
            .as_array()
            .expect("items")
            .iter()
            .map(item)
            .collect(),
        text_slots: v["textSlots"]
            .as_array()
            .expect("textSlots")
            .iter()
            .map(slot)
            .collect(),
        bounds: bx(&v["bounds"]),
    }
}

/// Builds the runtime asset from a validated file. Aliased states (missing or `"normal"`) share the
/// `normal` list's `Arc`.
pub fn build_ui_asset(file: &Value) -> UiAsset {
    let render = &file["render"];
    let raw = &render["states"];
    let normal = Arc::new(list(&raw["normal"]));
    let state = |name: &str| -> Arc<RenderList> {
        let v = &raw[name];
        if v.is_null() || v == "normal" {
            normal.clone()
        } else {
            Arc::new(list(v))
        }
    };
    UiAsset {
        game: s(&file["game"]),
        id: s(&file["id"]),
        role: match file["role"].as_str().expect("role") {
            "button" => UiRole::Button,
            "panel" => UiRole::Panel,
            "badge" => UiRole::Badge,
            "icon" => UiRole::Icon,
            "logo" => UiRole::Logo,
            _ => UiRole::Bar,
        },
        nine_slice: if file["nineSlice"].is_null() {
            None
        } else {
            let n = &file["nineSlice"];
            Some(NineSlice {
                l: f(&n["l"]),
                t: f(&n["t"]),
                r: f(&n["r"]),
                b: f(&n["b"]),
            })
        },
        frame: bx(&render["frame"]),
        hash: s(&file["hash"]),
        states: [
            normal.clone(),
            state("hover"),
            state("pressed"),
            state("disabled"),
            state("focus"),
        ],
    }
}
