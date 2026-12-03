//! Scope rows (`bind.scope`): a push whose row of a scope changed re-resolves the bindings, whatever the address of the host's
//! row map (the wasm host builds a new map at every push, and a fresh map often lands at the freed one's address).
use raa_ui_core::bind::{BindSource, create_binder};
use raa_ui_core::doc_types::from_json;
use serde_json::json;
use std::collections::HashMap;

#[test]
fn a_changed_shared_row_is_read_with_the_same_map() {
    let d = json!({
        "format": "uaa.ui-doc", "version": 2, "id": "t", "design": {"portrait": [360, 640], "landscape": [640, 360]},
        "assets": [], "start": "main", "values": ["round"],
        "screens": [{"id": "main", "widgets": [{"id": "g", "type": "group",
            "rect": {"anchorMin": [0, 0], "anchorMax": [0, 0], "offsetMin": [0, 0], "offsetMax": [10, 10]},
            "bind": {"scope": "shared", "visibleWhen": {"value": "round", "min": 1}}}]}]
    });
    let mut binder = create_binder(&from_json(&d), HashMap::new()).expect("binder");
    let names = vec!["round".to_string()];
    let mut rows: HashMap<String, f64> = HashMap::from([("player".into(), 0.0), ("shared".into(), 0.0)]);
    binder.apply(&BindSource { names: &names, values: &[0.0], rows: Some(&rows) }, 0.0);
    assert_eq!(binder.props()["g"].visible, Some(false));
    // the same map object, now with the shared row 1 (player row 0 holds 0, the shared row 3)
    rows.insert("shared".into(), 1.0);
    binder.apply(&BindSource { names: &names, values: &[0.0, 3.0], rows: Some(&rows) }, 0.0);
    assert_eq!(binder.props()["g"].visible, Some(true), "the shared row must be read after its index changed");
}
