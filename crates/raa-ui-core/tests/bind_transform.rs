//! `bind.transform` (a draw transform driven by a value): validation and the props the binder writes. The TS twin is uaa
//! test/bind.test.ts "bind.transform ...".
use raa_ui_core::bind::{BindSource, create_binder};
use raa_ui_core::doc_types::from_json;
use raa_ui_core::validate_doc::validate_ui_doc;
use serde_json::{Value, json};
use std::collections::HashMap;

fn doc(extra: Value) -> Value {
    json!({
        "format": "uaa.ui-doc", "version": 2, "id": "t", "design": {"portrait": [360, 640], "landscape": [640, 360]},
        "assets": [], "start": "main", "values": ["a", "b"],
        "screens": [{"id": "main", "widgets": [extra]}]
    })
}
fn group(bind: Value) -> Value {
    json!({"id": "g", "type": "group", "rect": {"anchorMin": [0, 0], "anchorMax": [0, 0], "offsetMin": [0, 0], "offsetMax": [10, 10]}, "bind": bind})
}

#[test]
fn transform_validates() {
    let ok = doc(group(json!({"value": "a", "max": "b", "transform": {"scaleBase": 1, "scalePer": 2, "offset": [1, 2], "place": true}})));
    assert!(validate_ui_doc(&ok, None).is_empty(), "{:?}", validate_ui_doc(&ok, None));
    let bad = doc(group(json!({"value": "a", "transform": {"place": true}})));
    assert!(validate_ui_doc(&bad, None).iter().any(|i| i.message.contains("needs bind.max")));
    let none = doc(group(json!({"visibleWhen": {"value": "a", "equals": 1}, "transform": {"scalePer": 1}})));
    assert!(validate_ui_doc(&none, None).iter().any(|i| i.message.contains("needs a value")));
}

#[test]
fn binder_writes_scale_offset_and_place() {
    let d = doc(group(json!({"value": "a", "max": "b", "transform": {"scaleBase": 1, "scalePer": 1, "offset": [10, -4], "place": true}})));
    let parsed = from_json(&d);
    let mut binder = create_binder(&parsed, HashMap::new()).expect("binder");
    let names = vec!["a".to_string(), "b".to_string()];
    let values = [1.0, 0.25];
    binder.apply(&BindSource { names: &names, values: &values, rows: None }, 0.0);
    let p = &binder.props()["g"];
    assert_eq!(p.scale, Some(2.0));
    assert_eq!(p.offset, Some([10.0, -4.0]));
    assert_eq!(p.place, Some([1.0, 0.25]));
}
