//! Font parity against uaa's opentype.js-backed `fontFromBytes`.
//! Golden: `node scripts/parity/fonts.ts <file>` in the uaa repo.
use raa_ui_core::common::{GlyphContour, GlyphOutline, GlyphSeg};
use raa_ui_core::fonts::{UiFont, font_from_bytes};
use serde_json::Value;

fn hex_decode(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
    assert!(b.len().is_multiple_of(2));
    let mut out = Vec::with_capacity(b.len() / 2);
    for i in (0..b.len()).step_by(2) {
        let h = |c: u8| -> u8 {
            match c {
                b'0'..=b'9' => c - b'0',
                b'a'..=b'f' => c - b'a' + 10,
                b'A'..=b'F' => c - b'A' + 10,
                _ => panic!("bad hex"),
            }
        };
        out.push((h(b[i]) << 4) | h(b[i + 1]));
    }
    out
}

fn vec2(v: &Value) -> [f64; 2] {
    let a = v.as_array().unwrap();
    [a[0].as_f64().unwrap(), a[1].as_f64().unwrap()]
}

fn glyph(v: &Value) -> Option<GlyphOutline> {
    if v.is_null() {
        return None;
    }
    let contours = v["contours"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| GlyphContour {
            start: vec2(&c["start"]),
            segs: c["segs"]
                .as_array()
                .unwrap()
                .iter()
                .map(|s| match s["t"].as_str().unwrap() {
                    "L" => GlyphSeg::Line { p: vec2(&s["p"]) },
                    "C" => GlyphSeg::Cubic {
                        c1: vec2(&s["c1"]),
                        c2: vec2(&s["c2"]),
                        p: vec2(&s["p"]),
                    },
                    other => panic!("unknown segment {other}"),
                })
                .collect(),
        })
        .collect();
    Some(GlyphOutline {
        index: v["index"].as_u64().unwrap() as u32,
        advance: v["advance"].as_f64().unwrap(),
        contours,
    })
}

#[test]
fn rust_fonts_match_uaa_opentype_js() {
    let root: Value = serde_json::from_str(include_str!("golden/fonts.json")).unwrap();
    let fonts = root["fonts"].as_array().unwrap();
    assert_eq!(fonts.len(), 2);
    for expected in fonts {
        let name = expected["name"].as_str().unwrap();
        let bytes = hex_decode(expected["dataHex"].as_str().unwrap());
        let font = font_from_bytes(&bytes, None, None).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(
            font.family(),
            expected["family"].as_str().unwrap(),
            "{name} family"
        );
        assert_eq!(
            font.weight(),
            expected["weight"].as_u64().unwrap() as u32,
            "{name} weight"
        );
        assert_eq!(font.id(), expected["id"].as_str().unwrap(), "{name} id");
        assert_eq!(
            font.units_per_em(),
            expected["unitsPerEm"].as_f64().unwrap(),
            "{name} upm"
        );
        assert_eq!(
            font.ascender(),
            expected["ascender"].as_f64().unwrap(),
            "{name} ascender"
        );
        assert_eq!(
            font.descender(),
            expected["descender"].as_f64().unwrap(),
            "{name} descender"
        );

        for entry in expected["glyphs"].as_array().unwrap() {
            let cp = entry["codePoint"].as_u64().unwrap() as u32;
            let want = glyph(&entry["glyph"]);
            let got = font.glyph(cp);
            assert_eq!(got, want.as_ref(), "{name}: glyph U+{cp:04X}");
        }

        for pair in expected["kerning"].as_array().unwrap() {
            let p = pair.as_array().unwrap();
            let left = p[0].as_u64().unwrap() as u32;
            let right = p[1].as_u64().unwrap() as u32;
            let want = p[2].as_f64().unwrap();
            assert_eq!(
                font.kerning(left, right),
                want,
                "{name}: kern {left},{right}"
            );
        }
    }
    for case in root["errors"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let bytes = hex_decode(case["dataHex"].as_str().unwrap());
        let err = match font_from_bytes(&bytes, None, None) {
            Ok(_) => panic!("{name}: expected error"),
            Err(e) => e,
        };
        assert_eq!(
            err.code.as_str(),
            case["code"].as_str().unwrap(),
            "{name}: code"
        );
        assert_eq!(err.path, case["path"].as_str().unwrap(), "{name}: path");
        assert_eq!(
            err.message,
            case["message"].as_str().unwrap(),
            "{name}: message"
        );
    }
}
