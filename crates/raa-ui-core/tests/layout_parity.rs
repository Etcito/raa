//! Parity with uaa's `layoutScreen`/`orientationOf`, golden dumped by scripts/parity/layout.ts.
use raa_ui_core::doc_types::from_json;
use raa_ui_core::layout::{Orientation, SafeArea, Viewport, layout_screen, orientation_of};
use serde_json::Value;

fn f(v: &Value) -> f64 {
    v.as_f64().expect("number")
}
fn viewport(v: &Value) -> Viewport {
    let s = &v["safeArea"];
    Viewport {
        width: f(&v["width"]),
        height: f(&v["height"]),
        pixel_ratio: f(&v["pixelRatio"]),
        safe_area: SafeArea {
            top: f(&s["top"]),
            right: f(&s["right"]),
            bottom: f(&s["bottom"]),
            left: f(&s["left"]),
        },
    }
}

#[test]
fn layout_matches_uaa_on_the_golden_cases() {
    let golden: Value = serde_json::from_str(include_str!("golden/layout.json")).unwrap();
    let docs: Vec<_> = golden["docs"]
        .as_array()
        .unwrap()
        .iter()
        .map(from_json)
        .collect();
    let viewports: Vec<Viewport> = golden["viewports"]
        .as_array()
        .unwrap()
        .iter()
        .map(viewport)
        .collect();
    let mut cases = 0usize;
    for case in golden["cases"].as_array().unwrap() {
        let doc = &docs[case["doc"].as_u64().unwrap() as usize];
        let screen_id = case["screen"].as_str().unwrap();
        let screen = doc.screens.iter().find(|s| s.id == screen_id).unwrap();
        let v = &viewports[case["viewport"].as_u64().unwrap() as usize];
        let hidden: Vec<String> = case["hidden"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| s.as_str().unwrap().to_string())
            .collect();
        let r = layout_screen(doc, screen, v, &hidden);
        let out = &case["out"];
        let orientation = match orientation_of(v) {
            Orientation::Portrait => "portrait",
            Orientation::Landscape => "landscape",
        };
        assert_eq!(
            case["orientationOf"].as_str(),
            Some(orientation),
            "orientationOf"
        );
        assert_eq!(r.orientation.as_str(), out["orientation"].as_str().unwrap());
        assert_eq!(r.dp_to_px, f(&out["dpToPx"]), "dpToPx");
        let want_order: Vec<&str> = out["order"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| s.as_str().unwrap())
            .collect();
        assert_eq!(r.order, want_order, "order");
        let want_rects = out["rects"].as_object().unwrap();
        assert_eq!(r.rects.len(), want_rects.len(), "rect count");
        for (id, rect) in want_rects {
            let got = r
                .rects
                .get(id)
                .unwrap_or_else(|| panic!("missing rect {id}"));
            assert_eq!(got.x, f(&rect["x"]), "{id}.x");
            assert_eq!(got.y, f(&rect["y"]), "{id}.y");
            assert_eq!(got.w, f(&rect["w"]), "{id}.w");
            assert_eq!(got.h, f(&rect["h"]), "{id}.h");
        }
        cases += 1;
    }
    assert!(cases > 20);
}
