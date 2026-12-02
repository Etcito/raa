//! `bind.visibleWhen.of` (min/max/equals read as a fraction of another value), the label `tracking` / `uppercase` keys and the
//! `{value:m}` minutes:seconds format. The TS twin is uaa test/bind.test.ts "label options".
use raa_ui_core::bind::{BindSource, create_binder};
use raa_ui_core::doc_types::from_json;
use raa_ui_core::validate_doc::validate_ui_doc;
use serde_json::{Value, json};
use std::collections::HashMap;

fn doc(widget: Value) -> Value {
    json!({
        "format": "uaa.ui-doc", "version": 2, "id": "t", "design": {"portrait": [360, 640], "landscape": [640, 360]},
        "assets": [], "start": "main", "values": ["hp", "max", "time"],
        "screens": [{"id": "main", "widgets": [widget]}]
    })
}
const RECT: fn() -> Value = || json!({"anchorMin": [0, 0], "anchorMax": [0, 0], "offsetMin": [0, 0], "offsetMax": [10, 10]});

#[test]
fn fraction_condition_and_label_keys_validate() {
    let g = json!({"id": "g", "type": "group", "rect": RECT(), "bind": {"visibleWhen": {"value": "hp", "of": "max", "max": 0.3}}});
    assert!(validate_ui_doc(&doc(g), None).is_empty());
    let bad = json!({"id": "g", "type": "group", "rect": RECT(), "bind": {"visibleWhen": {"value": "hp", "of": "nope", "max": 0.3}}});
    assert!(!validate_ui_doc(&doc(bad), None).is_empty());
    let l = json!({"id": "l", "type": "label", "rect": RECT(), "text": "a", "font": {"family": "x", "weight": 400}, "size": 12, "tracking": 0.1, "uppercase": true});
    let issues = validate_ui_doc(&doc(l), None);
    assert!(!issues.iter().any(|i| i.message.contains("tracking") || i.message.contains("uppercase")), "{issues:?}");
}

#[test]
fn button_and_badge_accept_uppercase_and_refuse_a_non_boolean() {
    for t in ["button", "badge"] {
        let mut w = json!({"id": "b", "type": t, "rect": RECT(), "asset": "a", "text": {"label": "x"}, "uppercase": true});
        if t == "button" {
            w["action"] = json!("go");
        }
        let issues = validate_ui_doc(&doc(w.clone()), None);
        assert!(!issues.iter().any(|i| i.message.contains("uppercase")), "{t}: {issues:?}");
        w["uppercase"] = json!("yes");
        let issues = validate_ui_doc(&doc(w), None);
        assert!(issues.iter().any(|i| i.message.contains("uppercase")), "{t}: {issues:?}");
    }
}

#[test]
fn fraction_condition_hides_by_ratio() {
    let g = json!({"id": "g", "type": "group", "rect": RECT(), "bind": {"visibleWhen": {"value": "hp", "of": "max", "max": 0.3}}});
    let mut binder = create_binder(&from_json(&doc(g)), HashMap::new()).expect("binder");
    let names: Vec<String> = ["hp", "max", "time"].iter().map(|s| s.to_string()).collect();
    for (hp, max, shown) in [(20.0, 100.0, true), (60.0, 100.0, false), (60.0, 200.0, true), (5.0, 0.0, true)] {
        let values = [hp, max, 0.0];
        binder.apply(&BindSource { names: &names, values: &values, rows: None }, 0.0);
        assert_eq!(binder.props()["g"].visible.unwrap_or(true), shown, "hp {hp} of {max}");
    }
}

#[test]
fn minutes_seconds_format() {
    let l = json!({"id": "l", "type": "label", "rect": RECT(), "text": "x", "font": {"family": "x", "weight": 400}, "size": 12, "bind": {"value": "time", "format": "{value:m}"}});
    let mut binder = create_binder(&from_json(&doc(l)), HashMap::new()).expect("binder");
    let names: Vec<String> = ["hp", "max", "time"].iter().map(|s| s.to_string()).collect();
    for (t, text) in [(0.0, "0:00"), (65.9, "1:05"), (600.0, "10:00"), (-3.0, "0:00")] {
        let values = [0.0, 0.0, t];
        binder.apply(&BindSource { names: &names, values: &values, rows: None }, 0.0);
        assert_eq!(binder.props()["l"].text.as_deref(), Some(text));
    }
}

#[test]
fn image_widget_validates_and_needs_version_3() {
    let img = json!({"id": "bg", "type": "image", "rect": RECT(), "file": "ui/art/a.webp", "fit": "cover", "anchor": [0.5, 0.0], "tint": "#ffffff", "opacity": 0.5});
    let mut d = doc(img.clone());
    assert!(validate_ui_doc(&d, None).iter().any(|i| i.message.contains("needs \"version\": 3")));
    d["version"] = json!(3);
    assert!(validate_ui_doc(&d, None).is_empty(), "{:?}", validate_ui_doc(&d, None));
    let mut bad = img;
    bad["fit"] = json!("zoom");
    bad["anchor"] = json!([2, 0]);
    let mut d = doc(bad);
    d["version"] = json!(3);
    assert!(validate_ui_doc(&d, None).len() >= 2);
}

#[test]
fn clip_container_validates() {
    for t in ["group", "list", "panel"] {
        let mut w = json!({"id": "c", "type": t, "rect": RECT(), "clip": true});
        if t == "panel" {
            w["asset"] = json!("a");
        }
        let issues = validate_ui_doc(&doc(w.clone()), None);
        assert!(!issues.iter().any(|i| i.message.contains("clip")), "{t}: {issues:?}");
        w["clip"] = json!("yes");
        assert!(validate_ui_doc(&doc(w), None).iter().any(|i| i.message.contains("clip")), "{t}");
    }
    let label = json!({"id": "l", "type": "label", "rect": RECT(), "text": "a", "font": {"family": "x", "weight": 400}, "size": 12, "clip": true});
    assert!(validate_ui_doc(&doc(label), None).iter().any(|i| i.message.contains("clip")));
}
