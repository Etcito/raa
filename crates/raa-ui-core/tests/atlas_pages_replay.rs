//! More than one MSDF atlas page, and the replay of the resident GPU data into a fresh sink (a new brick after a device loss),
//! both without a GPU: the sink here applies the same rect and asset records the brick receives.
use raa_ui_core::asset_types::UiAsset;
use raa_ui_core::fonts::{UiFont, font_from_bytes};
use raa_ui_core::layout::{SafeArea, Viewport};
use raa_ui_core::lower::LowerSink;
use raa_ui_core::ui::{Fonts, PropsPatch, UiCore, UiOptions};
use raa_ui_core::validate_asset::load_ui_asset;
use raa_ui_core::validate_doc::load_ui_doc;
use std::collections::{BTreeMap, HashMap};

const SIZE: usize = 1024;

/// What a brick would hold: the asset blocks by handle and the RGBA pages.
#[derive(Default)]
struct Mirror {
    assets: BTreeMap<u32, Vec<u32>>,
    pages: Vec<Vec<u8>>,
}

impl LowerSink for Mirror {
    fn set_asset(&mut self, block: &[u32]) {
        self.assets.insert(block[2], block.to_vec());
    }
    fn atlas_rect(&mut self, r: [u32; 5], bytes: &[u8]) {
        let page = r[0] as usize;
        while self.pages.len() <= page {
            self.pages.push(vec![0; SIZE * SIZE * 4]);
        }
        let (x, y, w, h) = (r[1] as usize, r[2] as usize, r[3] as usize, r[4] as usize);
        for row in 0..h {
            let at = ((y + row) * SIZE + x) * 4;
            self.pages[page][at..at + w * 4]
                .copy_from_slice(&bytes[row * w * 4..(row + 1) * w * 4]);
        }
    }
}

fn read(rel: &str) -> serde_json::Value {
    let p = format!("{}/tests/fixtures/{rel}", env!("CARGO_MANIFEST_DIR"));
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

#[test]
fn many_glyphs_use_several_pages_and_replay_rebuilds_a_new_sink() {
    let mut doc_json = read("hud.ui-doc.json");
    // Four labels in four families (the same font under four names): the atlas keys glyphs by font, so 4 x 191 glyphs.
    let labels = ["round", "remaining", "kills", "countdown"];
    for w in doc_json["screens"][0]["widgets"].as_array_mut().unwrap() {
        if let Some(i) = labels.iter().position(|l| w["id"] == *l) {
            w["font"]["family"] = format!("Face {i}").into();
        }
    }
    let mut assets: HashMap<String, UiAsset> = HashMap::new();
    for id in doc_json["assets"].as_array().unwrap() {
        let id = id.as_str().unwrap();
        assets.insert(
            id.to_string(),
            load_ui_asset(&read(&format!("{id}.ui.json")), None).unwrap(),
        );
    }
    let doc_json = load_ui_doc(&doc_json, &assets).unwrap();
    let bytes = std::fs::read(format!(
        "{}/tests/fixtures/fonts/fredoka-700.ttf",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap();
    let font = font_from_bytes(&bytes, Some("SDFM Rounded"), Some(700)).unwrap();
    let text: String = (0x21u32..0x250)
        .filter_map(char::from_u32)
        .filter(|c| {
            font.glyph(*c as u32)
                .is_some_and(|g| !g.contours.is_empty())
        })
        .collect();
    assert!(
        text.chars().count() > 150,
        "the test font must have enough glyphs ({})",
        text.chars().count()
    );
    let mut fonts = Fonts::default();
    fonts.insert(font_from_bytes(&bytes, Some("SDFM Rounded"), Some(700)).unwrap());
    for i in 0..labels.len() {
        fonts.insert(font_from_bytes(&bytes, Some(&format!("Face {i}")), Some(700)).unwrap());
    }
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
    let mut ui = UiCore::new(
        &doc_json,
        assets,
        fonts,
        v,
        0.0,
        UiOptions {
            glyph_budget: None,
            ..UiOptions::default()
        },
    )
    .unwrap();
    ui.set(
        "round",
        PropsPatch {
            text: Some(text),
            ..Default::default()
        },
    )
    .unwrap();

    let mut first = Mirror::default();
    assert!(ui.render(&mut first).unwrap());
    let pages = ui.lowerer().atlas().page_count();
    assert!(pages >= 2, "{pages} atlas pages");
    assert_eq!(first.pages.len(), pages, "every page received rects");
    // Glyph batches reference page >= 1.
    let f = ui.frame();
    let (nb, bo) = (f[5] as usize, f[9] as usize);
    let used: Vec<u32> = (0..nb)
        .map(|b| &f[bo + b * 8..bo + b * 8 + 8])
        .filter(|r| r[0] == 1)
        .map(|r| r[1])
        .collect();
    assert!(
        used.iter().any(|p| *p >= 1),
        "a text batch draws from page 1: {used:?}"
    );

    // A new brick after a device loss: replay rebuilds assets and every page, byte for byte.
    let mut second = Mirror::default();
    ui.replay(&mut second);
    assert_eq!(
        second.assets, first.assets,
        "asset blocks replayed unchanged"
    );
    assert_eq!(second.pages.len(), first.pages.len());
    for (i, (a, b)) in second.pages.iter().zip(&first.pages).enumerate() {
        assert!(a == b, "atlas page {i} differs after replay");
    }
    assert!(
        ui.render(&mut second).unwrap(),
        "the frame is lowered and submitted again after a replay"
    );
    assert!(second.assets.len() == first.assets.len());
}
