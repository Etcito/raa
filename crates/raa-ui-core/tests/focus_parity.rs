//! Parity with uaa's `initialFocus`/`nextFocus`/`isFocusable`, golden from scripts/parity/focus.ts.
use raa_ui_core::doc_types::{NavDir, from_json};
use raa_ui_core::focus::{WidgetFlags, initial_focus, is_focusable, next_focus};
use raa_ui_core::layout::{SafeArea, Viewport, layout_screen};
use serde_json::Value;
use std::collections::HashMap;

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
fn dir(v: &Value) -> NavDir {
    match v.as_str().unwrap() {
        "up" => NavDir::Up,
        "down" => NavDir::Down,
        "left" => NavDir::Left,
        "right" => NavDir::Right,
        _ => panic!("dir"),
    }
}
fn opt_str(v: &Value) -> Option<String> {
    if v.is_null() {
        None
    } else {
        Some(v.as_str().unwrap().to_string())
    }
}

#[test]
fn focus_matches_uaa_on_the_golden_cases() {
    let golden: Value = serde_json::from_str(include_str!("golden/focus.json")).unwrap();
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
        let screen = doc
            .screens
            .iter()
            .find(|s| s.id == case["screen"].as_str().unwrap())
            .unwrap();
        let v = &viewports[case["viewport"].as_u64().unwrap() as usize];
        let hidden: Vec<String> = case["hidden"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| s.as_str().unwrap().to_string())
            .collect();
        let mut flags: HashMap<String, WidgetFlags> = HashMap::new();
        if let Some(list) = case["flags"].as_array() {
            for e in list {
                let id = e[0].as_str().unwrap().to_string();
                flags.insert(
                    id,
                    WidgetFlags {
                        visible: e[1]["visible"].as_bool().unwrap(),
                        disabled: e[1]["disabled"].as_bool().unwrap(),
                    },
                );
            }
        }
        let layout = layout_screen(doc, screen, v, &hidden);
        assert_eq!(
            initial_focus(screen, &flags),
            opt_str(&case["initial"]),
            "{} initial",
            case["scenario"]
        );
        for n in case["next"].as_array().unwrap() {
            let from = opt_str(&n["from"]);
            let got = next_focus(screen, &layout, &flags, from.as_deref(), dir(&n["dir"]));
            assert_eq!(
                got,
                opt_str(&n["to"]),
                "{} from {:?} {}",
                case["scenario"],
                from,
                n["dir"]
            );
        }
        let mut at = opt_str(&case["initial"]);
        for (i, want) in case["seq"].as_array().unwrap().iter().enumerate() {
            let d = ["down", "right", "down", "left", "up", "right", "up", "left"][i];
            let nd = match d {
                "down" => NavDir::Down,
                "right" => NavDir::Right,
                "left" => NavDir::Left,
                _ => NavDir::Up,
            };
            at = next_focus(screen, &layout, &flags, at.as_deref(), nd);
            assert_eq!(at, opt_str(want), "{} seq[{i}]", case["scenario"]);
        }
        for pair in case["focusable"].as_array().unwrap() {
            let id = pair[0].as_str().unwrap();
            let fl = flags.get(id).copied().unwrap_or(WidgetFlags {
                visible: true,
                disabled: false,
            });
            let w = screen_widget(screen, id).unwrap();
            assert_eq!(
                is_focusable(w, fl),
                pair[1].as_bool().unwrap(),
                "isFocusable {id}"
            );
        }
        cases += 1;
    }
    assert!(cases > 20);
}

fn screen_widget<'a>(
    screen: &'a raa_ui_core::doc_types::Screen,
    id: &str,
) -> Option<&'a raa_ui_core::doc_types::Widget> {
    fn find<'a>(
        ws: &'a [raa_ui_core::doc_types::Widget],
        id: &str,
    ) -> Option<&'a raa_ui_core::doc_types::Widget> {
        for w in ws {
            if w.id == id {
                return Some(w);
            }
            if let Some(hit) = find(&w.children, id) {
                return Some(hit);
            }
        }
        None
    }
    find(&screen.widgets, id)
}
