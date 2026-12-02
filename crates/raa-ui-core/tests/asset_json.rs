use raa_ui_core::asset_json::build_ui_asset;
use std::sync::Arc;

#[test]
fn every_valid_fixture_builds_and_aliases_share_a_list() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/ui-assets");
    let mut n = 0;
    for e in std::fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        if !p.to_string_lossy().ends_with(".ui.json") {
            continue;
        }
        let v: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap();
        let a = build_ui_asset(&v);
        assert!(!a.states[0].items.is_empty(), "{p:?}");
        for i in 1..5 {
            let raw =
                &v["render"]["states"][["normal", "hover", "pressed", "disabled", "focus"][i]];
            if raw.is_null() || raw == "normal" {
                assert!(Arc::ptr_eq(&a.states[0], &a.states[i]));
            }
        }
        n += 1;
    }
    assert!(n >= 5);
}
