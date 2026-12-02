//! Parity with uaa's `assetMapping`/`slotBoxPx`, golden dumped by scripts/parity/mapping.ts.
use raa_ui_core::asset_types::NineSlice;
use raa_ui_core::common::Box2;
use raa_ui_core::layout::Rect;
use raa_ui_core::mapping::{asset_mapping, slot_box_px};
use serde_json::Value;

fn f(v: &Value) -> f64 {
    v.as_f64().expect("number")
}
fn vec2(v: &Value) -> [f64; 2] {
    [f(&v[0]), f(&v[1])]
}
fn num_or_null(v: &Value) -> Option<f64> {
    if v.is_null() { None } else { Some(f(v)) }
}
fn assert_num(label: &str, got: f64, want: &Value) {
    match num_or_null(want) {
        Some(w) => assert_eq!(got, w, "{label}"),
        None => assert!(!got.is_finite(), "{label}: got {got}, want non-finite"),
    }
}

#[test]
fn mapping_matches_uaa_on_the_golden_cases() {
    let golden: Value = serde_json::from_str(include_str!("golden/mapping.json")).unwrap();
    let cases = golden.as_array().unwrap();
    let n = 8usize;
    for case in cases {
        let frame = Box2 {
            min: vec2(&case["frame"]["min"]),
            max: vec2(&case["frame"]["max"]),
        };
        let ns = if case["nineSlice"].is_null() {
            None
        } else {
            let s = &case["nineSlice"];
            Some(NineSlice {
                l: f(&s["l"]),
                t: f(&s["t"]),
                r: f(&s["r"]),
                b: f(&s["b"]),
            })
        };
        let r = &case["rect"];
        let rect = Rect {
            x: f(&r["x"]),
            y: f(&r["y"]),
            w: f(&r["w"]),
            h: f(&r["h"]),
        };
        let dp = f(&case["dpToPx"]);
        let m = asset_mapping(frame, ns, rect, dp);
        assert_eq!(
            m.uniform(),
            case["uniform"].as_bool().unwrap(),
            "{}",
            case["name"]
        );
        let px = case["px"].as_array().unwrap();
        let back = case["back"].as_array().unwrap();
        let scale = case["scale"].as_array().unwrap();
        let fw = frame.max[0] - frame.min[0];
        let fh = frame.max[1] - frame.min[1];
        let mut at = 0usize;
        for i in 0..=n {
            for j in 0..=n {
                let p = [
                    frame.min[0] + (fw * i as f64) / n as f64,
                    frame.min[1] + (fh * j as f64) / n as f64,
                ];
                let q = m.to_px(p);
                assert_num(&format!("{} px[{}].x", case["name"], at), q[0], &px[at][0]);
                assert_num(&format!("{} px[{}].y", case["name"], at), q[1], &px[at][1]);
                let b = m.to_art(q);
                assert_num(
                    &format!("{} back[{}].x", case["name"], at),
                    b[0],
                    &back[at][0],
                );
                assert_num(
                    &format!("{} back[{}].y", case["name"], at),
                    b[1],
                    &back[at][1],
                );
                assert_num(
                    &format!("{} scale[{}]", case["name"], at),
                    m.scale_at(p),
                    &scale[at],
                );
                at += 1;
            }
        }
        for (boxv, want) in case["boxes"]
            .as_array()
            .unwrap()
            .iter()
            .zip(case["slot"].as_array().unwrap())
        {
            let bx = Box2 {
                min: vec2(&boxv["min"]),
                max: vec2(&boxv["max"]),
            };
            let got = slot_box_px(&m, &bx);
            assert_eq!(got.x, f(&want["x"]), "{} slot.x", case["name"]);
            assert_eq!(got.y, f(&want["y"]), "{} slot.y", case["name"]);
            assert_eq!(got.w, f(&want["w"]), "{} slot.w", case["name"]);
            assert_eq!(got.h, f(&want["h"]), "{} slot.h", case["name"]);
        }
    }
    assert!(cases.len() > 20);
}
