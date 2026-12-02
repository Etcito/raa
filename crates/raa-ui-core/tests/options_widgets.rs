//! Version 4 option widgets (toggle, stepper, slider, keycapture) of `UiCore`: validation, focus and navigation in a list,
//! the `Change` / `Capture` events, the capture input, and their lowering (slot texts, dimmed stepper arrows, slider fill).
//! The bit-exact frames against uaa are the `options-portrait` scenario of ui_core_parity.rs.
use raa_ui_core::asset_types::UiAsset;
use raa_ui_core::doc_types::NavDir;
use raa_ui_core::fonts::font_from_bytes;
use raa_ui_core::layout::{SafeArea, Viewport};
use raa_ui_core::lower::LowerSink;
use raa_ui_core::ui::{Fonts, PointerPhase, PropsPatch, UiCore, UiEvent, UiInput, UiOptions};
use raa_ui_core::validate_asset::load_ui_asset;
use raa_ui_core::validate_doc::{load_ui_doc, validate_ui_doc};
use raa_ui_stream::layout as L;
use serde_json::Value;
use std::collections::HashMap;

struct Null;
impl LowerSink for Null {
    fn set_asset(&mut self, _: &[u32]) {}
    fn atlas_rect(&mut self, _: [u32; 5], _: &[u8]) {}
}

fn fixture(rel: &str) -> Value {
    let p = format!("{}/tests/fixtures/{rel}", env!("CARGO_MANIFEST_DIR"));
    serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap()
}

fn assets() -> HashMap<String, UiAsset> {
    ["bar.progress", "button.inflatable", "panel.card"]
        .iter()
        .map(|id| (id.to_string(), load_ui_asset(&fixture(&format!("ui-assets/{id}.ui.json")), None).unwrap()))
        .collect()
}

fn doc() -> Value {
    fixture("docs/options.ui-doc.json")
}

fn build(doc_json: &Value) -> UiCore {
    let assets = assets();
    let doc = load_ui_doc(doc_json, &assets).unwrap();
    let mut fonts = Fonts::default();
    let bytes = std::fs::read(format!("{}/tests/fixtures/fonts/fredoka-700.ttf", env!("CARGO_MANIFEST_DIR"))).unwrap();
    fonts.insert(font_from_bytes(&bytes, Some("SDFM Rounded"), Some(700)).unwrap());
    let v = Viewport { width: 360.0, height: 640.0, pixel_ratio: 1.0, safe_area: SafeArea { top: 0.0, right: 0.0, bottom: 0.0, left: 0.0 } };
    let mut ui = UiCore::new(&doc, assets, fonts, v, 0.0, UiOptions { glyph_budget: None, ..UiOptions::default() }).unwrap();
    ui.update(1000.0);
    ui.take_events();
    ui
}

/// Compact event log: `change:widget:value[:code]`, `capture:widget:on`, `focus:widget`, `back`, `action:widget`.
fn log(ui: &mut UiCore) -> Vec<String> {
    ui.take_events()
        .into_iter()
        .map(|e| match e {
            UiEvent::Change { widget, action, value, code, .. } => {
                format!("change:{widget}:{action}:{value}{}", code.map_or(String::new(), |c| format!(":{c}")))
            }
            UiEvent::Capture { widget, on, .. } => format!("capture:{widget}:{on}"),
            UiEvent::Focus { widget, .. } => format!("focus:{}", widget.unwrap_or_default()),
            UiEvent::Back { .. } => "back".to_string(),
            UiEvent::Action { widget, .. } => format!("action:{widget}"),
            UiEvent::Screen { to, .. } => format!("screen:{to}"),
        })
        .collect()
}

fn values(ui: &mut UiCore, v: [f64; 3]) {
    ui.bind(&v, None);
}

/// Glyph records of the last frame and how many of them carry the opacity `o`.
fn glyphs_with_opacity(ui: &mut UiCore, o: f32) -> (usize, usize) {
    ui.render(&mut Null).unwrap();
    let f = ui.frame();
    let (n, at) = (f[L::H_GLYPH_COUNT] as usize, f[L::H_GLYPH_OFF] as usize);
    let dim = (0..n).filter(|i| f32::from_bits(f[at + i * L::GLYPH_U32 + L::G_OPACITY]) == o).count();
    (n, dim)
}

fn nav(ui: &mut UiCore, d: NavDir) {
    ui.input(UiInput::Nav(d));
}

fn activate(ui: &mut UiCore) {
    ui.input(UiInput::Activate { down: true });
    ui.input(UiInput::Activate { down: false });
}

fn click(ui: &mut UiCore, x: f64, y: f64) {
    ui.input(UiInput::Pointer { phase: PointerPhase::Down, x, y });
    ui.input(UiInput::Pointer { phase: PointerPhase::Up, x, y });
}

#[test]
fn validation_needs_version_4_and_checks_the_option_fields() {
    let a = assets();
    assert!(validate_ui_doc(&doc(), Some(&a)).is_empty());
    let mut v3 = doc();
    v3["version"] = 3.into();
    let issues = validate_ui_doc(&v3, Some(&a));
    for i in 0..5 {
        let p = format!("screens[0].widgets[1].children[{i}]");
        assert!(issues.iter().any(|x| x.path == p && x.message.contains("needs \"version\": 4")), "{p}: {issues:?}");
    }
    let bad = |edit: &dyn Fn(&mut Value), path: &str| {
        let mut j = doc();
        edit(&mut j["screens"][0]["widgets"][1]["children"]);
        let got = validate_ui_doc(&j, Some(&a));
        assert!(got.iter().any(|x| x.path == path), "{path}: {got:?}");
    };
    let p = "screens[0].widgets[1].children";
    bad(&|r| { r[0].as_object_mut().unwrap().remove("onText"); }, &format!("{p}[0].onText"));
    bad(&|r| r[1]["options"] = serde_json::json!([]), &format!("{p}[1].options"));
    bad(&|r| r[1]["options"][0]["label"] = 1.into(), &format!("{p}[1].options[0].label"));
    bad(&|r| r[2]["max"] = 0.into(), &format!("{p}[2].max"));
    bad(&|r| r[2]["step"] = 0.into(), &format!("{p}[2].step"));
    bad(&|r| r[2]["fill"] = "panel.card".into(), &format!("{p}[2].fill"));
    bad(&|r| { r[3].as_object_mut().unwrap().remove("captureText"); }, &format!("{p}[3].captureText"));
    let mut j = doc();
    j["screens"][0]["initialFocus"] = "hdr".into();
    let got = validate_ui_doc(&j, Some(&a));
    assert!(got.iter().any(|x| x.path == "screens[0].initialFocus" && x.message.contains("the toggle \"hdr\" is disabled")), "{got:?}");
}

#[test]
fn list_navigation_skips_the_disabled_row_and_left_right_change_values() {
    let mut ui = build(&doc());
    assert_eq!(ui.focused(), Some("vsync"));
    let mut path = Vec::new();
    for _ in 0..4 {
        nav(&mut ui, NavDir::Down);
        path.push(ui.focused().unwrap().to_string());
    }
    // hdr is disabled: down from jump goes to back.
    assert_eq!(path, ["preset", "volume", "jump", "back"]);
    assert_eq!(ui.state_of("hdr").unwrap().as_str(), "disabled");
    log(&mut ui);
    for _ in 0..3 {
        nav(&mut ui, NavDir::Up);
    }
    assert_eq!(ui.focused(), Some("preset"));
    nav(&mut ui, NavDir::Right);
    assert_eq!(ui.focused(), Some("preset"), "left/right on a stepper never moves the focus");
    assert_eq!(log(&mut ui), ["focus:jump", "focus:volume", "focus:preset", "change:preset:setting:preset:1"]);
}

#[test]
fn toggle_and_stepper_events() {
    let mut ui = build(&doc());
    values(&mut ui, [0.0, 0.0, 0.5]);
    nav(&mut ui, NavDir::Left);
    values(&mut ui, [1.0, 0.0, 0.5]);
    activate(&mut ui);
    click(&mut ui, 60.0, 60.0);
    assert_eq!(log(&mut ui), ["change:vsync:setting:vsync:1", "change:vsync:setting:vsync:0", "change:vsync:setting:vsync:0"]);
    nav(&mut ui, NavDir::Down);
    nav(&mut ui, NavDir::Left); // index 0, no wrap: nothing
    values(&mut ui, [1.0, 2.0, 0.5]);
    nav(&mut ui, NavDir::Right); // last index: nothing
    activate(&mut ui); // wraps to 0
    click(&mut ui, 60.0, 130.0); // left third: 1
    click(&mut ui, 300.0, 130.0); // right third at the end: nothing
    assert_eq!(log(&mut ui), ["focus:preset", "change:preset:setting:preset:0", "change:preset:setting:preset:1"]);
    let mut wrap = doc();
    wrap["screens"][0]["widgets"][1]["children"][1]["wrap"] = true.into();
    let mut ui = build(&wrap);
    nav(&mut ui, NavDir::Down);
    log(&mut ui);
    nav(&mut ui, NavDir::Left);
    assert_eq!(log(&mut ui), ["change:preset:setting:preset:2"]);
}

#[test]
fn slider_steps_and_drag() {
    let mut ui = build(&doc());
    nav(&mut ui, NavDir::Down);
    nav(&mut ui, NavDir::Down);
    values(&mut ui, [0.0, 0.0, 1.0]);
    log(&mut ui);
    nav(&mut ui, NavDir::Right); // at max: nothing
    nav(&mut ui, NavDir::Left);
    activate(&mut ui); // a slider ignores activate
    let y = 196.0;
    ui.input(UiInput::Pointer { phase: PointerPhase::Down, x: 30.0 + 0.5 * 300.0, y });
    ui.input(UiInput::Pointer { phase: PointerPhase::Move, x: 30.0 + 0.52 * 300.0, y });
    ui.input(UiInput::Pointer { phase: PointerPhase::Move, x: -50.0, y: 400.0 });
    ui.input(UiInput::Pointer { phase: PointerPhase::Up, x: -50.0, y: 400.0 });
    ui.input(UiInput::Pointer { phase: PointerPhase::Move, x: 300.0, y });
    assert_eq!(log(&mut ui), ["change:volume:setting:volume:0.9", "change:volume:setting:volume:0.5", "change:volume:setting:volume:0"]);
}

#[test]
fn keycapture_capture_cancel_and_label() {
    let mut ui = build(&doc());
    for _ in 0..3 {
        nav(&mut ui, NavDir::Down);
    }
    assert_eq!(ui.focused(), Some("jump"));
    log(&mut ui);
    let (idle, _) = glyphs_with_opacity(&mut ui, 1.0);
    activate(&mut ui);
    assert_eq!(ui.capturing(), Some("jump"));
    let (capturing, _) = glyphs_with_opacity(&mut ui, 1.0);
    assert!(capturing > idle, "the capture text replaces the key label ({capturing} vs {idle} glyph records)");
    nav(&mut ui, NavDir::Down);
    activate(&mut ui);
    click(&mut ui, 60.0, 60.0);
    assert_eq!(ui.focused(), Some("jump"), "navigation and clicks are swallowed while capturing");
    ui.capture("KeyJ");
    assert_eq!(ui.capturing(), None);
    ui.capture("KeyK"); // nothing captures: ignored
    ui.set("jump", PropsPatch { text: Some("J".into()), ..PropsPatch::default() }).unwrap();
    activate(&mut ui);
    ui.input(UiInput::Back);
    activate(&mut ui);
    ui.capture("");
    ui.input(UiInput::Back);
    assert_eq!(
        log(&mut ui),
        [
            "capture:jump:true",
            "change:jump:bind:jump:0:KeyJ",
            "capture:jump:false",
            "capture:jump:true",
            "capture:jump:false",
            "capture:jump:true",
            "capture:jump:false",
            "back"
        ]
    );
    // A screen change ends a capture.
    activate(&mut ui);
    ui.show("options", false).unwrap();
    assert_eq!(ui.capturing(), Some("jump"), "showing the current screen changes nothing");
}

#[test]
fn stepper_arrows_dim_at_the_ends_only() {
    let mut ui = build(&doc());
    values(&mut ui, [0.0, 0.0, 0.5]);
    let dim = 0.35f64 as f32;
    let (_, at_start) = glyphs_with_opacity(&mut ui, dim);
    values(&mut ui, [0.0, 1.0, 0.5]);
    let (_, middle) = glyphs_with_opacity(&mut ui, dim);
    values(&mut ui, [0.0, 2.0, 0.5]);
    let (_, at_end) = glyphs_with_opacity(&mut ui, dim);
    assert!(at_start > 0 && at_end > 0, "the arrow at an end is dimmed ({at_start}, {at_end})");
    assert_eq!(middle, 0, "no arrow is dimmed in the middle");
}
