//! Parity test for `shape_grid::{build_shape_grid, shape_distance_cpu, effect_reach}` against the
//! golden dumped from uaa's TypeScript (`uaa/scripts/parity/shape-grid.ts`).
use raa_ui_core::asset_types::{ColorOpacity, Effect, FillRule, Paint, RenderItem, RenderPart};
use raa_ui_core::common::Box2;
use raa_ui_core::shape_grid::{ShapeGrid, build_shape_grid, effect_reach, shape_distance_cpu};
use serde_json::Value;

fn v2(v: &Value) -> [f64; 2] {
    [v[0].as_f64().unwrap(), v[1].as_f64().unwrap()]
}

fn item(v: &Value) -> RenderItem {
    RenderItem {
        element: "x".to_string(),
        opacity: 1.0,
        parts: v["parts"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| RenderPart {
                loops: p["loops"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|l| {
                        l.as_array()
                            .unwrap()
                            .iter()
                            .map(|x| x.as_f64().unwrap())
                            .collect()
                    })
                    .collect(),
                rule: if p["rule"] == "nonzero" {
                    FillRule::NonZero
                } else {
                    FillRule::EvenOdd
                },
                paint: Paint::Solid {
                    color: "#000000".to_string(),
                    opacity: 1.0,
                },
            })
            .collect(),
        effects: Vec::new(),
        bounds: Box2 {
            min: v2(&v["bounds"]["min"]),
            max: v2(&v["bounds"]["max"]),
        },
    }
}

fn color_opacity(v: &Value) -> ColorOpacity {
    ColorOpacity {
        color: v["color"].as_str().unwrap().to_string(),
        opacity: v["opacity"].as_f64().unwrap(),
    }
}

fn effect(v: &Value) -> Effect {
    match v["kind"].as_str().unwrap() {
        "dropShadow" => Effect::DropShadow {
            offset: v2(&v["offset"]),
            blur: v["blur"].as_f64().unwrap(),
            spread: v["spread"].as_f64().unwrap(),
            color: v["color"].as_str().unwrap().to_string(),
            opacity: v["opacity"].as_f64().unwrap(),
        },
        "glow" => Effect::Glow {
            radius: v["radius"].as_f64().unwrap(),
            color: v["color"].as_str().unwrap().to_string(),
            opacity: v["opacity"].as_f64().unwrap(),
        },
        "outline" => Effect::Outline {
            width: v["width"].as_f64().unwrap(),
            color: v["color"].as_str().unwrap().to_string(),
            opacity: v["opacity"].as_f64().unwrap(),
        },
        "bevel" => Effect::Bevel {
            width: v["width"].as_f64().unwrap(),
            angle_deg: v["angleDeg"].as_f64().unwrap(),
            highlight: color_opacity(&v["highlight"]),
            shadow: color_opacity(&v["shadow"]),
        },
        "gloss" => Effect::Gloss {
            inset: v["inset"].as_f64().unwrap(),
            extent: v["extent"].as_f64().unwrap(),
            color: v["color"].as_str().unwrap().to_string(),
            opacity: v["opacity"].as_f64().unwrap(),
        },
        k => panic!("effect kind {k}"),
    }
}

/// The same deterministic subsample as the TypeScript dump script.
fn sample_indices(len: usize, cap: usize) -> Vec<usize> {
    if len <= cap {
        return (0..len).collect();
    }
    let head = cap >> 2;
    let tail = cap >> 2;
    let mid = cap - head - tail;
    let span = len - head - tail;
    let mut idx = Vec::with_capacity(cap);
    idx.extend(0..head);
    for i in 0..mid {
        idx.push(head + (i * span) / mid);
    }
    idx.extend(len - tail..len);
    idx
}

fn sampled<'a>(g: &'a Value, name: &str) -> (usize, &'a [Value]) {
    let a = &g[name];
    let len = a["len"].as_u64().unwrap() as usize;
    (len, a["values"].as_array().unwrap())
}

fn check_uints(g: &Value, name: &str, got: &[u32], label: &str) {
    let (len, vals) = sampled(g, name);
    assert_eq!(got.len(), len, "{label}: {name} len");
    for (k, i) in sample_indices(len, 1024).into_iter().enumerate() {
        assert_eq!(
            got[i] as u64,
            vals[k].as_u64().unwrap(),
            "{label}: {name}[{i}]"
        );
    }
}

fn check_i32s(g: &Value, name: &str, got: &[i32], label: &str) {
    let (len, vals) = sampled(g, name);
    assert_eq!(got.len(), len, "{label}: {name} len");
    for (k, i) in sample_indices(len, 1024).into_iter().enumerate() {
        assert_eq!(
            got[i] as i64,
            vals[k].as_i64().unwrap(),
            "{label}: {name}[{i}]"
        );
    }
}

fn check_f32s(g: &Value, name: &str, got: &[f32], label: &str) {
    let (len, vals) = sampled(g, name);
    assert_eq!(got.len(), len, "{label}: {name} len");
    for (k, i) in sample_indices(len, 1024).into_iter().enumerate() {
        assert_eq!(
            got[i] as f64,
            vals[k].as_f64().unwrap(),
            "{label}: {name}[{i}]"
        );
    }
}

fn check_grid(g: &ShapeGrid, want: &Value, label: &str) {
    assert_eq!(
        g.margin,
        want["margin"].as_f64().unwrap(),
        "{label}: margin"
    );
    assert_eq!(g.cell, want["cell"].as_f64().unwrap(), "{label}: cell");
    assert_eq!(
        g.cols,
        want["cols"].as_u64().unwrap() as usize,
        "{label}: cols"
    );
    assert_eq!(
        g.rows,
        want["rows"].as_u64().unwrap() as usize,
        "{label}: rows"
    );
    assert_eq!(g.bounds.min, v2(&want["bounds"]["min"]), "{label}: min");
    assert_eq!(g.bounds.max, v2(&want["bounds"]["max"]), "{label}: max");
    check_f32s(want, "segs", &g.segs, label);
    check_uints(
        want,
        "segPart",
        &g.seg_part.iter().map(|v| *v as u32).collect::<Vec<_>>(),
        label,
    );
    check_uints(
        want,
        "partRule",
        &g.part_rule.iter().map(|v| *v as u32).collect::<Vec<_>>(),
        label,
    );
    check_uints(want, "cellStart", &g.cell_start, label);
    check_uints(want, "cellSegs", &g.cell_segs, label);
    check_i32s(want, "cellWinding", &g.cell_winding, label);
}

#[test]
fn shape_grid_and_distance_match_the_typescript_golden() {
    let golden: Value = serde_json::from_str(include_str!("golden/shape_grid.json")).unwrap();
    let cases = golden["cases"].as_array().unwrap();
    assert!(cases.len() > 40);
    for c in cases {
        let label = c["label"].as_str().unwrap();
        let it = item(&c["item"]);
        let margin = c["margin"].as_f64().unwrap();
        let target = c["target"].as_f64().unwrap();
        let g = build_shape_grid(&it, margin, target);
        check_grid(&g, &c["grid"], label);
        for pt in c["points"].as_array().unwrap() {
            let p = v2(&pt["p"]);
            let got = shape_distance_cpu(&g, p);
            assert_eq!(got.d, pt["d"].as_f64().unwrap(), "{label}: d at {p:?}");
            assert_eq!(got.n, v2(&pt["n"]), "{label}: n at {p:?}");
            assert_eq!(
                got.inside,
                pt["inside"].as_bool().unwrap(),
                "{label}: inside at {p:?}"
            );
        }
    }
}

#[test]
fn effect_reach_matches_the_typescript_golden() {
    let golden: Value = serde_json::from_str(include_str!("golden/shape_grid.json")).unwrap();
    let reaches = golden["reaches"].as_array().unwrap();
    assert!(reaches.len() >= 7);
    for r in reaches {
        assert_eq!(
            effect_reach(&effect(&r["effect"])),
            r["reach"].as_f64().unwrap()
        );
    }
}
