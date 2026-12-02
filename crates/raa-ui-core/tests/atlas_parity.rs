use raa_ui_core::atlas::{AtlasGlyph, AtlasRect, GlyphAtlas};
use raa_ui_core::common::{GlyphContour, GlyphOutline, GlyphSeg, UaaErrorCode, Vec2};
use raa_ui_core::msdf::MsdfOptions;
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

fn check_rects(name: &str, got: &[AtlasRect], want: &Value) {
    let want = want.as_array().unwrap();
    assert_eq!(got.len(), want.len(), "{name}: dirty rect count");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(
            g.x,
            w["x"].as_u64().unwrap() as usize,
            "{name}: dirty[{i}].x"
        );
        assert_eq!(
            g.y,
            w["y"].as_u64().unwrap() as usize,
            "{name}: dirty[{i}].y"
        );
        assert_eq!(
            g.w,
            w["w"].as_u64().unwrap() as usize,
            "{name}: dirty[{i}].w"
        );
        assert_eq!(
            g.h,
            w["h"].as_u64().unwrap() as usize,
            "{name}: dirty[{i}].h"
        );
    }
}

fn check_entry(name: &str, got: &AtlasGlyph, want: &Value) {
    assert_eq!(got.u0, want["u0"].as_f64().unwrap(), "{name}: u0");
    assert_eq!(got.v0, want["v0"].as_f64().unwrap(), "{name}: v0");
    assert_eq!(got.u1, want["u1"].as_f64().unwrap(), "{name}: u1");
    assert_eq!(got.v1, want["v1"].as_f64().unwrap(), "{name}: v1");
    assert_eq!(
        got.page,
        want["page"].as_u64().unwrap() as usize,
        "{name}: page"
    );
    let g = &want["glyph"];
    assert_eq!(
        got.glyph.width,
        g["width"].as_u64().unwrap() as usize,
        "{name}: width"
    );
    assert_eq!(
        got.glyph.height,
        g["height"].as_u64().unwrap() as usize,
        "{name}: height"
    );
    assert_eq!(
        got.glyph.origin_x,
        g["originX"].as_f64().unwrap(),
        "{name}: originX"
    );
    assert_eq!(
        got.glyph.origin_y,
        g["originY"].as_f64().unwrap(),
        "{name}: originY"
    );
    assert_eq!(
        got.glyph.px_per_unit,
        g["pxPerUnit"].as_f64().unwrap(),
        "{name}: pxPerUnit"
    );
}

#[test]
fn matches_the_typescript_atlas_bit_for_bit() {
    let root: Value = serde_json::from_str(include_str!("golden/atlas.json")).unwrap();
    let cases = root["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 3);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        if let Some(error) = case.get("error").filter(|e| !e.is_null()) {
            let size = case["size"].as_u64().unwrap() as usize;
            let font_id = case["fontId"].as_str().unwrap();
            let upm = case["unitsPerEm"].as_f64().unwrap();
            let o = MsdfOptions {
                em_px: case["options"]["emPx"].as_f64().unwrap(),
                range_px: case["options"]["rangePx"].as_f64().unwrap(),
            };
            let mut atlas = GlyphAtlas::new(size, o);
            let g = outline(&case["outline"]);
            let err = atlas.ensure(font_id, upm, &g).unwrap_err();
            assert_eq!(err.code, UaaErrorCode::RendererState, "{name}: code");
            assert_eq!(
                err.code.as_str(),
                error["code"].as_str().unwrap(),
                "{name}: code text"
            );
            assert_eq!(err.path, error["path"].as_str().unwrap(), "{name}: path");
            assert_eq!(
                err.message,
                error["message"].as_str().unwrap(),
                "{name}: message"
            );
            continue;
        }

        let size = case["size"].as_u64().unwrap() as usize;
        let font_id = case["fontId"].as_str().unwrap();
        let upm = case["unitsPerEm"].as_f64().unwrap();
        let o = MsdfOptions {
            em_px: case["options"]["emPx"].as_f64().unwrap(),
            range_px: case["options"]["rangePx"].as_f64().unwrap(),
        };
        let mut atlas = GlyphAtlas::new(size, o);
        for step in case["steps"].as_array().unwrap() {
            let key = step["key"].as_str().unwrap();
            let g = outline(&step["outline"]);
            let got = atlas.ensure(font_id, upm, &g).unwrap();
            check_entry(&format!("{name}/{key}"), got, &step["entry"]);
            assert_eq!(
                atlas.page(),
                step["page"].as_u64().unwrap() as usize,
                "{name}/{key}: current page"
            );
            assert_eq!(
                atlas.page_count(),
                step["pageCount"].as_u64().unwrap() as usize,
                "{name}/{key}: page count"
            );
            assert_eq!(
                atlas.full(),
                step["full"].as_bool().unwrap(),
                "{name}/{key}: full"
            );
            if let Some(want) = step.get("dirty") {
                let got_dirty = atlas.take_dirty();
                check_rects(&format!("{name}/{key}"), &got_dirty, want);
            }
        }

        let page_count = atlas.page_count();
        let want_final = case["finalDirty"].as_array().unwrap();
        assert_eq!(page_count, want_final.len(), "{name}: final page count");
        for (i, want) in want_final.iter().enumerate() {
            let got = atlas.take_dirty_page(i);
            check_rects(&format!("{name}:final[{i}]"), &got, want);
        }
        assert!(
            atlas.take_dirty().is_empty(),
            "{name}: current dirty cleared"
        );

        let want_pixels = case["pagePixels"].as_array().unwrap();
        assert_eq!(page_count, want_pixels.len(), "{name}: pixel pages");
        for (i, want) in want_pixels.iter().enumerate() {
            assert_eq!(
                hex(atlas.page_pixels(i)),
                want.as_str().unwrap(),
                "{name}: page {i} pixels"
            );
        }
    }
}
