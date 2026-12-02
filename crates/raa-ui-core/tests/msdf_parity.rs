use raa_ui_core::common::{GlyphContour, GlyphOutline, GlyphSeg, Vec2};
use raa_ui_core::msdf::{MsdfOptions, generate_msdf};
use serde_json::Value;

fn vec2(v: &Value) -> Vec2 {
    let a = v.as_array().unwrap();
    [a[0].as_f64().unwrap(), a[1].as_f64().unwrap()]
}

fn outline(v: &Value) -> GlyphOutline {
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
                .map(|s| {
                    if s["t"].as_str().unwrap() == "L" {
                        GlyphSeg::Line { p: vec2(&s["p"]) }
                    } else {
                        GlyphSeg::Cubic {
                            c1: vec2(&s["c1"]),
                            c2: vec2(&s["c2"]),
                            p: vec2(&s["p"]),
                        }
                    }
                })
                .collect(),
        })
        .collect();
    GlyphOutline {
        index: v["index"].as_u64().unwrap() as u32,
        advance: v["advance"].as_f64().unwrap(),
        contours,
    }
}

fn hex(data: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(data.len() * 2);
    for &b in data {
        out.push(DIGITS[(b >> 4) as usize] as char);
        out.push(DIGITS[(b & 15) as usize] as char);
    }
    out
}

#[test]
fn matches_the_typescript_msdf_bit_for_bit() {
    let root: Value = serde_json::from_str(include_str!("golden/msdf.json")).unwrap();
    let cases = root["cases"].as_array().unwrap();
    assert!(cases.len() > 50);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let g = outline(&case["outline"]);
        let upm = case["unitsPerEm"].as_f64().unwrap();
        let o = MsdfOptions {
            em_px: case["options"]["emPx"].as_f64().unwrap(),
            range_px: case["options"]["rangePx"].as_f64().unwrap(),
        };
        let got = generate_msdf(&g, upm, o);
        let want = &case["expected"];
        assert_eq!(
            got.width,
            want["width"].as_u64().unwrap() as usize,
            "{name}: width"
        );
        assert_eq!(
            got.height,
            want["height"].as_u64().unwrap() as usize,
            "{name}: height"
        );
        assert_eq!(
            got.origin_x,
            want["originX"].as_f64().unwrap(),
            "{name}: originX"
        );
        assert_eq!(
            got.origin_y,
            want["originY"].as_f64().unwrap(),
            "{name}: originY"
        );
        assert_eq!(
            got.px_per_unit,
            want["pxPerUnit"].as_f64().unwrap(),
            "{name}: pxPerUnit"
        );
        assert_eq!(
            hex(&got.data),
            want["dataHex"].as_str().unwrap(),
            "{name}: data"
        );
    }
}
