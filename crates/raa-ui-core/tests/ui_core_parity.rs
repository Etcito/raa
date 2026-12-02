//! The whole runtime (createUi + the stream renderer of uaa) against `UiCore`: for each scenario of
//! fixtures/ui_scenarios.json the events, focus, rects, display states and the frame records (instances, glyphs, paints,
//! per-record scissors, atlas rects, resident asset records) must equal the golden `scripts/parity/ui-core.ts` dumps.
//! Intentional differences (documented in docs/ui-stream.md): the grid sections of an asset block (bounded policy), and the
//! batch merging of the frame writer (compared per record).
use raa_ui_core::asset_types::UiAsset;
use raa_ui_core::doc_types::NavDir;
use raa_ui_core::fonts::font_from_bytes;
use raa_ui_core::layout::{SafeArea, Viewport};
use raa_ui_core::lower::LowerSink;
use raa_ui_core::ui::{Fonts, PointerPhase, PropsPatch, UiCore, UiEvent, UiInput, UiOptions};
use raa_ui_core::validate_asset::load_ui_asset;
use raa_ui_core::validate_doc::load_ui_doc;
use serde_json::{Value, json};
use std::collections::HashMap;

fn b64(s: &str) -> Vec<u32> {
    let val = |c: u8| match c {
        b'A'..=b'Z' => c - b'A',
        b'a'..=b'z' => c - b'a' + 26,
        b'0'..=b'9' => c - b'0' + 52,
        b'+' => 62,
        b'/' => 63,
        _ => 255,
    };
    let (mut out, mut acc, mut bits) = (Vec::new(), 0u32, 0);
    for c in s.bytes().filter(|c| *c != b'=') {
        acc = (acc << 6) | u32::from(val(c));
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    out.chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn fnv(b: &[u8]) -> u32 {
    let mut h = 0x811c_9dc5u32;
    for x in b {
        h = (h ^ u32::from(*x)).wrapping_mul(0x0100_0193);
    }
    h
}

fn fnv_words(w: &[u32]) -> u32 {
    fnv(&w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>())
}

#[derive(Default)]
struct Rec {
    assets: Vec<Value>,
    atlas: Vec<Value>,
}

impl LowerSink for Rec {
    fn set_asset(&mut self, block: &[u32]) {
        let lens: Vec<usize> = block[5..12].iter().map(|x| *x as usize).collect();
        let mut at = 16usize;
        let mut secs = Vec::new();
        for (i, n) in lens.iter().enumerate() {
            if i >= 4 {
                secs.push(fnv_words(&block[at..at + n]));
            }
            at += n;
        }
        self.assets.push(json!({ "handle": block[2], "lo": block[3], "hi": block[4], "lens": &lens[3..], "secs": secs }));
    }
    fn atlas_rect(&mut self, rect: [u32; 5], bytes: &[u8]) {
        self.atlas.push(json!({ "rect": rect, "hash": fnv(bytes) }));
    }
}

fn read(rel: &str) -> Value {
    let p = format!("{}/tests/fixtures/{rel}", env!("CARGO_MANIFEST_DIR"));
    serde_json::from_str(&std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{p}: {e}")))
        .unwrap()
}

fn viewport(v: &Value) -> Viewport {
    Viewport {
        width: v[0].as_f64().unwrap(),
        height: v[1].as_f64().unwrap(),
        pixel_ratio: v[2].as_f64().unwrap(),
        safe_area: SafeArea {
            top: 0.0,
            right: 0.0,
            bottom: 0.0,
            left: 0.0,
        },
    }
}

fn event_json(e: &UiEvent) -> Value {
    match e {
        UiEvent::Action {
            screen,
            widget,
            action,
        } => json!({ "k": "action", "screen": screen, "widget": widget, "action": action }),
        UiEvent::Back { screen } => json!({ "k": "back", "screen": screen }),
        UiEvent::Focus { screen, widget } => {
            json!({ "k": "focus", "screen": screen, "widget": widget })
        }
        UiEvent::Screen { from, to } => json!({ "k": "screen", "from": from, "to": to }),
        UiEvent::Change {
            screen,
            widget,
            action,
            value,
            code,
        } => {
            // JSON.stringify writes an integral number without a fraction: compare it as an integer.
            let value = if value.fract() == 0.0 && value.abs() < 1e15 {
                json!(*value as i64)
            } else {
                json!(value)
            };
            let mut o = json!({ "k": "change", "screen": screen, "widget": widget, "action": action, "value": value });
            if let Some(code) = code {
                o["code"] = json!(code);
            }
            o
        }
        UiEvent::Capture {
            screen,
            widget,
            action,
            on,
        } => json!({ "k": "capture", "screen": screen, "widget": widget, "action": action, "on": on }),
    }
}

fn nav(s: &str) -> NavDir {
    match s {
        "up" => NavDir::Up,
        "down" => NavDir::Down,
        "left" => NavDir::Left,
        _ => NavDir::Right,
    }
}

fn input(e: &Value) -> UiInput {
    match e["kind"].as_str().unwrap() {
        "nav" => UiInput::Nav(nav(e["dir"].as_str().unwrap())),
        "activate" => UiInput::Activate {
            down: e["phase"] == "down",
        },
        "back" => UiInput::Back,
        _ => UiInput::Pointer {
            phase: match e["phase"].as_str().unwrap() {
                "move" => PointerPhase::Move,
                "down" => PointerPhase::Down,
                "up" => PointerPhase::Up,
                _ => PointerPhase::Leave,
            },
            x: e["x"].as_f64().unwrap(),
            y: e["y"].as_f64().unwrap(),
        },
    }
}

fn patch(p: &Value) -> PropsPatch {
    let mut out = PropsPatch::default();
    match &p["text"] {
        Value::String(s) => out.text = Some(s.clone()),
        Value::Object(o) => {
            out.slot_text = Some(
                o.iter()
                    .map(|(k, v)| (k.clone(), v.as_str().unwrap().to_string()))
                    .collect(),
            )
        }
        _ => {}
    }
    out.value = p["value"].as_f64();
    out.disabled = p["disabled"].as_bool();
    out.visible = p["visible"].as_bool();
    out.opacity = p["opacity"].as_f64();
    out.fill = p["fill"].as_str().map(str::to_string);
    out
}

/// The frame sections in the golden's layout-independent form.
fn frame_json(f: &[u32]) -> Value {
    let (nb, ni, ng, np) = (f[5] as usize, f[6] as usize, f[7] as usize, f[8] as usize);
    let (bo, io, go, po) = (
        f[9] as usize,
        f[10] as usize,
        f[11] as usize,
        f[12] as usize,
    );
    let (mut ib, mut gb) = (Vec::new(), Vec::new());
    for b in 0..nb {
        let r = &f[bo + b * 8..bo + b * 8 + 8];
        for _ in 0..r[3] {
            let rec = json!([r[1], r[4], r[5], r[6], r[7]]);
            if r[0] == 0 {
                ib.push(rec)
            } else {
                gb.push(rec)
            }
        }
    }
    json!({ "ni": ni, "ng": ng, "np": np, "instBatch": ib, "glyphBatch": gb,
        "inst": &f[io..io + ni * 40], "glyph": &f[go..go + ng * 36], "paints": &f[po..po + np * 96] })
}

#[test]
fn ui_core_matches_the_typescript_runtime() {
    let spec = read("ui_scenarios.json");
    let golden: Value = serde_json::from_str(include_str!("golden/ui_core.json")).unwrap();
    let root = format!("{}/tests/fixtures/", env!("CARGO_MANIFEST_DIR"));
    for (si, sc) in spec["scenarios"].as_array().unwrap().iter().enumerate() {
        let name = sc["name"].as_str().unwrap();
        let g = &golden[si];
        assert_eq!(g["name"], sc["name"]);
        let doc_json = read(sc["doc"].as_str().unwrap());
        let mut assets: HashMap<String, UiAsset> = HashMap::new();
        for id in doc_json["assets"].as_array().unwrap() {
            let id = id.as_str().unwrap();
            assets.insert(
                id.to_string(),
                load_ui_asset(
                    &read(&format!("{}/{id}.ui.json", sc["assets"].as_str().unwrap())),
                    None,
                )
                .unwrap(),
            );
        }
        let doc_json = load_ui_doc(&doc_json, &assets).unwrap();
        let mut fonts = Fonts::default();
        for f in spec["fonts"].as_array().unwrap() {
            let bytes = std::fs::read(format!("{root}{}", f["file"].as_str().unwrap())).unwrap();
            fonts.insert(
                font_from_bytes(
                    &bytes,
                    f["family"].as_str(),
                    f["weight"].as_u64().map(|w| w as u32),
                )
                .unwrap(),
            );
        }
        let mut ui = UiCore::new(
            &doc_json,
            assets,
            fonts,
            viewport(&sc["viewport"]),
            0.0,
            UiOptions {
                glyph_budget: None,
                ..UiOptions::default()
            },
        )
        .unwrap();
        let names: Vec<String> = ui.value_names().to_vec();
        let _ = names;
        let mut events: Vec<Value> = Vec::new();
        events.extend(ui.take_events().iter().map(event_json));
        // The TS script registers its listeners after createUi: the initial focus event is not recorded there either.
        events.clear();
        for (oi, op) in sc["ops"].as_array().unwrap().iter().enumerate() {
            let want = &g["steps"][oi];
            let ctx = format!("{name} op {oi} ({})", op["op"]);
            let mut rec = Rec::default();
            match op["op"].as_str().unwrap() {
                "render" => {
                    ui.render(&mut rec).unwrap();
                }
                "update" => ui.update(op["t"].as_f64().unwrap()),
                "show" => ui
                    .show(
                        op["screen"].as_str().unwrap(),
                        op["animate"].as_bool().unwrap(),
                    )
                    .unwrap(),
                "set" => ui
                    .set(op["widget"].as_str().unwrap(), patch(&op["props"]))
                    .unwrap(),
                "input" if op["e"]["kind"] == "capture" => ui.capture(op["e"]["code"].as_str().unwrap()),
                "input" => ui.input(input(&op["e"])),
                "resize" => ui.resize(viewport(&op["viewport"])),
                "bind" => {
                    let v: Vec<f64> = op["values"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|x| x.as_f64().unwrap())
                        .collect();
                    ui.bind(&v, None);
                }
                o => panic!("op {o}"),
            }
            events.extend(ui.take_events().iter().map(event_json));
            assert_eq!(
                Value::Array(std::mem::take(&mut events)),
                want["events"],
                "{ctx}: events"
            );
            assert_eq!(
                ui.screen_id(),
                want["screen"].as_str().unwrap(),
                "{ctx}: screen"
            );
            assert_eq!(ui.focused(), want["focused"].as_str(), "{ctx}: focus");
            for (id, r) in want["rects"].as_object().unwrap() {
                let got = ui.rect_of(id).unwrap().map(|r| vec![r.x, r.y, r.w, r.h]);
                let want_rect = r
                    .as_array()
                    .map(|a| a.iter().map(|x| x.as_f64().unwrap()).collect::<Vec<_>>());
                assert_eq!(got, want_rect, "{ctx}: rect of {id}");
                assert_eq!(
                    ui.state_of(id).unwrap().as_str(),
                    want["states"][id].as_str().unwrap(),
                    "{ctx}: state of {id}"
                );
            }
            if op["op"] == "render" {
                let wf = &want["frame"];
                let words = |k: &str| b64(wf[k].as_str().unwrap());
                let got = frame_json(ui.frame());
                assert_eq!(
                    [
                        got["ni"].as_u64().unwrap(),
                        got["ng"].as_u64().unwrap(),
                        got["np"].as_u64().unwrap()
                    ],
                    [
                        wf["counts"][1].as_u64().unwrap(),
                        wf["counts"][2].as_u64().unwrap(),
                        wf["counts"][3].as_u64().unwrap()
                    ],
                    "{ctx}: counts"
                );
                assert_eq!(got["instBatch"], wf["instBatch"], "{ctx}: item scissors");
                assert_eq!(got["glyphBatch"], wf["glyphBatch"], "{ctx}: glyph batches");
                for (k, w) in [
                    ("inst", words("inst")),
                    ("glyph", words("glyph")),
                    ("paints", words("paints")),
                ] {
                    let g: Vec<u32> = got[k]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|x| x.as_u64().unwrap() as u32)
                        .collect();
                    if g != w {
                        let at = g
                            .iter()
                            .zip(&w)
                            .position(|(a, b)| a != b)
                            .unwrap_or(g.len().min(w.len()));
                        panic!(
                            "{ctx}: {k} differ at word {at} (record {}), got {:#x} want {:#x}; lens {} {}",
                            at / if k == "inst" {
                                40
                            } else if k == "glyph" {
                                36
                            } else {
                                96
                            },
                            g.get(at).copied().unwrap_or(0),
                            w.get(at).copied().unwrap_or(0),
                            g.len(),
                            w.len()
                        );
                    }
                }
                assert_eq!(Value::Array(rec.assets), want["assets"], "{ctx}: assets");
                assert_eq!(Value::Array(rec.atlas), want["atlas"], "{ctx}: atlas rects");
            }
        }
    }
}
