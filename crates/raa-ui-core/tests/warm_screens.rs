//! Per-screen warm-up: only the listed screens' glyphs are prepared by `warmup_screens`; the rest is queued and drained by `warm_step`.
use raa_ui_core::asset_types::UiAsset;
use raa_ui_core::fonts::font_from_bytes;
use raa_ui_core::layout::{SafeArea, Viewport};
use raa_ui_core::lower::LowerSink;
use raa_ui_core::ui::{Fonts, UiCore, UiOptions};
use raa_ui_core::validate_doc::load_ui_doc;
use std::collections::HashMap;

struct Null;
impl LowerSink for Null {
    fn set_asset(&mut self, _: &[u32]) {}
    fn atlas_rect(&mut self, _: [u32; 5], _: &[u8]) {}
}

fn label(id: &str, text: &str) -> serde_json::Value {
    serde_json::json!({"id": id, "type": "label", "rect": {"anchorMin": [0, 0], "anchorMax": [0, 0], "offsetMin": [0, 0], "offsetMax": [200, 40]},
        "text": text, "font": {"family": "SDFM Rounded", "weight": 700}, "size": 20, "color": "#ffffff", "align": "left"})
}

fn build() -> UiCore {
    let doc_json = serde_json::json!({
        "format": "uaa.ui-doc", "version": 2, "id": "t", "design": {"portrait": [360, 640], "landscape": [640, 360]},
        "assets": [], "start": "a",
        "screens": [
            {"id": "a", "widgets": [label("la", "AB")]},
            {"id": "b", "widgets": [label("lb", "CDEFGH")]},
            {"id": "c", "widgets": [label("lc", "ijklmnop")]}
        ]
    });
    let assets: HashMap<String, UiAsset> = HashMap::new();
    let doc = load_ui_doc(&doc_json, &assets).unwrap();
    let mut fonts = Fonts::default();
    let bytes = std::fs::read(format!("{}/tests/fixtures/fonts/fredoka-700.ttf", env!("CARGO_MANIFEST_DIR"))).unwrap();
    fonts.insert(font_from_bytes(&bytes, Some("SDFM Rounded"), Some(700)).unwrap());
    let v = Viewport { width: 844.0, height: 390.0, pixel_ratio: 1.0, safe_area: SafeArea { top: 0.0, right: 0.0, bottom: 0.0, left: 0.0 } };
    UiCore::new(&doc, assets, fonts, v, 0.0, UiOptions::default()).unwrap()
}

#[test]
fn one_screen_first_then_the_rest_in_steps() {
    let mut all = build();
    let full = all.warmup(&mut Null).unwrap().glyphs;
    assert!(full > 0);
    assert_eq!(all.warm_queue_len(), 0);

    let mut ui = build();
    let first = ui.warmup_screens(&mut Null, Some(&["a".to_string()])).unwrap().glyphs;
    assert!(first > 0 && first < full, "screen a alone warms fewer glyphs ({first} of {full})");
    // The other screens are queued on request and drained in small steps.
    let rest = vec!["b".to_string(), "c".to_string()];
    ui.warm_enqueue(Some(&rest));
    assert!(ui.warm_queue_len() > 0);
    let mut steps = 0;
    while ui.warm_step(&mut Null, 4).unwrap() > 0 {
        steps += 1;
        assert!(steps < 10_000);
    }
    assert!(steps >= 1, "the queue is drained in steps");
    // Queuing the same screens again adds nothing.
    ui.warm_enqueue(Some(&rest));
    assert_eq!(ui.warm_queue_len(), 0);
}
