//! Parity for uaa `layoutLine` and `placeInBox` against the real TypeScript implementation.
//! Golden: `node scripts/parity/text_layout.ts <file>` in the uaa repo.
use raa_ui_core::fonts::{Font, font_from_bytes};
use raa_ui_core::text_layout::{Align, Rect, layout_line, place_in_box};
use serde_json::Value;
use std::collections::HashMap;

fn hex_decode(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len() / 2);
    let h = |c: u8| -> u8 {
        match c {
            b'0'..=b'9' => c - b'0',
            b'a'..=b'f' => c - b'a' + 10,
            b'A'..=b'F' => c - b'A' + 10,
            _ => panic!("bad hex"),
        }
    };
    for i in (0..b.len()).step_by(2) {
        out.push((h(b[i]) << 4) | h(b[i + 1]));
    }
    out
}

fn load_fonts() -> HashMap<String, Font> {
    let root: Value = serde_json::from_str(include_str!("golden/fonts.json")).unwrap();
    let mut out = HashMap::new();
    for f in root["fonts"].as_array().unwrap() {
        let name = f["name"].as_str().unwrap().to_string();
        let bytes = hex_decode(f["dataHex"].as_str().unwrap());
        out.insert(name, font_from_bytes(&bytes, None, None).unwrap());
    }
    out
}

#[test]
fn rust_text_layout_matches_uaa() {
    let fonts = load_fonts();
    let root: Value = serde_json::from_str(include_str!("golden/text_layout.json")).unwrap();

    for case in root["runs"].as_array().unwrap() {
        let font = &fonts[case["font"].as_str().unwrap()];
        let text = case["text"].as_str().unwrap();
        let size = case["size"].as_f64().unwrap();
        let spacing = case["spacing"].as_f64().unwrap();
        let run = layout_line(font, text, size, spacing).unwrap();
        assert_eq!(
            run.width,
            case["width"].as_f64().unwrap(),
            "width {text:?} {size} {spacing}"
        );
        assert_eq!(
            run.ascent,
            case["ascent"].as_f64().unwrap(),
            "ascent {text:?} {size}"
        );
        assert_eq!(
            run.descent,
            case["descent"].as_f64().unwrap(),
            "descent {text:?} {size}"
        );
        let wanted = case["glyphs"].as_array().unwrap();
        assert_eq!(run.glyphs.len(), wanted.len(), "glyph count {text:?}");
        for (got, want) in run.glyphs.iter().zip(wanted) {
            assert_eq!(
                got.glyph.index,
                want["index"].as_u64().unwrap() as u32,
                "index {text:?}"
            );
            assert_eq!(got.x, want["x"].as_f64().unwrap(), "x {text:?}");
            assert_eq!(
                got.glyph.advance,
                want["advance"].as_f64().unwrap(),
                "advance {text:?}"
            );
        }
    }

    for case in root["placements"].as_array().unwrap() {
        let font = &fonts[case["font"].as_str().unwrap()];
        let text = case["text"].as_str().unwrap();
        let size = case["size"].as_f64().unwrap();
        let spacing = case["spacing"].as_f64().unwrap();
        let b = &case["box"];
        let box2 = Rect {
            x: b["x"].as_f64().unwrap(),
            y: b["y"].as_f64().unwrap(),
            w: b["w"].as_f64().unwrap(),
            h: b["h"].as_f64().unwrap(),
        };
        let align = match case["align"].as_str().unwrap() {
            "left" => Align::Left,
            "center" => Align::Center,
            "right" => Align::Right,
            other => panic!("align {other}"),
        };
        let run = layout_line(font, text, size, spacing).unwrap();
        let placed = place_in_box(run, box2, align);
        assert_eq!(
            placed.origin_x,
            case["originX"].as_f64().unwrap(),
            "origin {text:?}"
        );
        assert_eq!(
            placed.baseline_y,
            case["baselineY"].as_f64().unwrap(),
            "baseline {text:?}"
        );
        assert_eq!(
            placed.scale,
            case["scale"].as_f64().unwrap(),
            "scale {text:?}"
        );
    }

    for case in root["errors"].as_array().unwrap() {
        let font = &fonts[case["font"].as_str().unwrap()];
        let text = case["text"].as_str().unwrap();
        let size = case["size"].as_f64().unwrap();
        let spacing = case["spacing"].as_f64().unwrap();
        let error = match layout_line(font, text, size, spacing) {
            Ok(_) => panic!("expected FONT_GLYPH for {text:?}"),
            Err(e) => e,
        };
        assert_eq!(error.code.as_str(), case["error"]["code"].as_str().unwrap());
        assert_eq!(error.path, case["error"]["path"].as_str().unwrap());
        assert_eq!(error.message, case["error"]["message"].as_str().unwrap());
    }
}
