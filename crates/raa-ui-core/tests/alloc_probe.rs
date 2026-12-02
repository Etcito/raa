//! Counts the heap allocations of a steady-state `UiCore::render` (a frame after the first: assets resident, glyphs in the atlas).
use raa_ui_core::asset_types::UiAsset;
use raa_ui_core::fonts::font_from_bytes;
use raa_ui_core::layout::{SafeArea, Viewport};
use raa_ui_core::lower::LowerSink;
use raa_ui_core::ui::{Fonts, UiCore, UiOptions};
use raa_ui_core::validate_asset::load_ui_asset;
use raa_ui_core::validate_doc::load_ui_doc;
use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};

struct Counting;
static ALLOCS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(l.size(), Ordering::Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(n, Ordering::Relaxed);
        unsafe { System.realloc(p, l, n) }
    }
}
#[global_allocator]
static A: Counting = Counting;

struct Null;
impl LowerSink for Null {
    fn set_asset(&mut self, _: &[u32]) {}
    fn atlas_rect(&mut self, _: [u32; 5], _: &[u8]) {}
}

fn read(rel: &str) -> serde_json::Value {
    let p = format!("{}/tests/fixtures/{rel}", env!("CARGO_MANIFEST_DIR"));
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

#[test]
fn steady_state_render_allocations() {
    let doc_json = read("hud.ui-doc.json");
    let mut assets: HashMap<String, UiAsset> = HashMap::new();
    for id in doc_json["assets"].as_array().unwrap() {
        let id = id.as_str().unwrap();
        assets.insert(
            id.to_string(),
            load_ui_asset(&read(&format!("{id}.ui.json")), None).unwrap(),
        );
    }
    let doc_json = load_ui_doc(&doc_json, &assets).unwrap();
    let mut fonts = Fonts::default();
    let bytes = std::fs::read(format!(
        "{}/tests/fixtures/fonts/fredoka-700.ttf",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap();
    fonts.insert(font_from_bytes(&bytes, Some("SDFM Rounded"), Some(700)).unwrap());
    let v = Viewport {
        width: 844.0,
        height: 390.0,
        pixel_ratio: 2.0,
        safe_area: SafeArea {
            top: 0.0,
            right: 0.0,
            bottom: 0.0,
            left: 0.0,
        },
    };
    let mut ui = UiCore::new(&doc_json, assets, fonts, v, 0.0, UiOptions::default()).unwrap();
    let values = [0.0, 80.0, 100.0, 3.0, 12.0, 7.0, 0.0, 1.0, 0.0];
    ui.bind(&values, None);
    for _ in 0..3 {
        ui.bind(&values, None);
        ui.update(0.0);
        ui.render(&mut Null).unwrap();
    }
    // Unchanged frames (the common HUD case): nothing is lowered, nothing is allocated.
    let (a0, b0) = (
        ALLOCS.load(Ordering::Relaxed),
        BYTES.load(Ordering::Relaxed),
    );
    for i in 0..100 {
        ui.bind(&values, None);

        ui.update(16.0 * f64::from(i));
        assert!(
            !ui.render(&mut Null).unwrap(),
            "frame {i} must be unchanged"
        );
    }
    let (a1, b1) = (
        ALLOCS.load(Ordering::Relaxed),
        BYTES.load(Ordering::Relaxed),
    );
    assert_eq!(
        (a1 - a0, b1 - b0),
        (0, 0),
        "an unchanged frame must not allocate"
    );

    // A frame whose values changed is lowered again: measured, not claimed free.
    let mut hp = 80.0;
    let (a0, b0) = (
        ALLOCS.load(Ordering::Relaxed),
        BYTES.load(Ordering::Relaxed),
    );
    for _ in 0..10 {
        hp -= 1.0;
        ui.bind(&[0.0, hp, 100.0, 3.0, 12.0, 7.0, 0.0, 1.0, 0.0], None);
        assert!(ui.render(&mut Null).unwrap());
    }
    let (a1, b1) = (
        ALLOCS.load(Ordering::Relaxed),
        BYTES.load(Ordering::Relaxed),
    );
    println!(
        "changed HUD frame: {} allocations, {} bytes",
        (a1 - a0) / 10,
        (b1 - b0) / 10
    );
}
