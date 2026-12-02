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
static ARMED: AtomicUsize = AtomicUsize::new(0);
static SIZES: [AtomicUsize; 16] = [const { AtomicUsize::new(0) }; 16];
fn note(n: usize) {
    if ARMED.load(Ordering::Relaxed) == 1 {
        let i = ALLOCS.load(Ordering::Relaxed) % 16;
        SIZES[i].store(n, Ordering::Relaxed);
    }
}
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        note(l.size());
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(l.size(), Ordering::Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        note(n);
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

fn core(doc: &str, assets_dir: &str, v: Viewport) -> UiCore {
    let doc_json = read(doc);
    let mut assets: HashMap<String, UiAsset> = HashMap::new();
    for id in doc_json["assets"].as_array().unwrap() {
        let id = id.as_str().unwrap();
        assets.insert(
            id.to_string(),
            load_ui_asset(&read(&format!("{assets_dir}{id}.ui.json")), None).unwrap(),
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
    let mut ui = UiCore::new(&doc_json, assets, fonts, v, 0.0, UiOptions::default()).unwrap();
    ui.warmup(&mut Null).unwrap();
    ui
}

fn counts() -> (usize, usize) {
    (
        ALLOCS.load(Ordering::Relaxed),
        BYTES.load(Ordering::Relaxed),
    )
}

fn vp(w: f64, h: f64, pr: f64) -> Viewport {
    Viewport {
        width: w,
        height: h,
        pixel_ratio: pr,
        safe_area: SafeArea {
            top: 0.0,
            right: 0.0,
            bottom: 0.0,
            left: 0.0,
        },
    }
}

#[test]
fn no_frame_allocates_after_warmup() {
    // ---- the game HUD: unchanged frames, then frames whose bound values change every frame ----
    let mut ui = core("hud.ui-doc.json", "", vp(844.0, 390.0, 2.0));
    let mut values = [0.0, 80.0, 100.0, 3.0, 12.0, 7.0, 0.0, 1.0, 0.0];
    for _ in 0..3 {
        ui.bind(&values, None);
        ui.update(0.0);
        ui.render(&mut Null).unwrap();
    }
    let (a0, b0) = counts();
    for i in 0..100 {
        ui.bind(&values, None);
        ui.update(16.0 * f64::from(i));
        assert!(
            !ui.render(&mut Null).unwrap(),
            "frame {i} must be unchanged"
        );
    }
    let (a1, b1) = counts();
    assert_eq!(
        (a1 - a0, b1 - b0),
        (0, 0),
        "an unchanged frame must not allocate"
    );

    // Changing values: the HP number, the kill counter and the round number change on every frame. The first changes grow the
    // retained buffers; the measured frames are the later ones.
    let mut frame = |ui: &mut UiCore, i: u32| {
        values[1] = 80.0 - f64::from(i % 60) * 0.5;
        values[5] = f64::from(i % 90);
        values[3] = f64::from(1 + i % 9);
        values[4] = f64::from(12 + i % 5);
        ui.bind(&values, None);
        assert!(ui.render(&mut Null).unwrap());
    };
    for i in 0..200 {
        frame(&mut ui, i);
    }
    ARMED.store(1, Ordering::Relaxed);
    let (a0, b0) = counts();
    for i in 200..400 {
        frame(&mut ui, i);
    }
    let (a1, b1) = counts();
    ARMED.store(0, Ordering::Relaxed);
    println!(
        "sizes {:?}",
        SIZES
            .iter()
            .map(|x| x.load(Ordering::Relaxed))
            .collect::<Vec<_>>()
    );
    println!(
        "HUD with changing values: {} allocations, {} bytes per frame",
        (a1 - a0) as f64 / 200.0,
        (b1 - b0) as f64 / 200.0
    );
    assert_eq!(
        (a1 - a0, b1 - b0),
        (0, 0),
        "a changed HUD frame must not allocate"
    );

    // ---- animation frames: a screen enter animation, then a press animation on the basic document ----
    let mut ui = core(
        "docs/basic.ui-doc.json",
        "ui-assets/",
        vp(360.0, 640.0, 2.0),
    );
    let run = |ui: &mut UiCore, from: u32, to: u32| {
        for i in from..to {
            ui.update(f64::from(i) * 16.0);
            assert!(
                ui.render(&mut Null).unwrap(),
                "animation frame {i} changes the frame"
            );
        }
    };
    ui.update(0.0);
    ui.render(&mut Null).unwrap();
    run(&mut ui, 0, 3);
    let (a0, b0) = counts();
    run(&mut ui, 3, 14);
    let (a1, b1) = counts();
    println!(
        "animation frames: {} allocations, {} bytes per frame",
        (a1 - a0) as f64 / 11.0,
        (b1 - b0) as f64 / 11.0
    );
    assert_eq!(
        (a1 - a0, b1 - b0),
        (0, 0),
        "an animation frame must not allocate"
    );
}
