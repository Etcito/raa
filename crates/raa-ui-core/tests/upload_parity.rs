//! Parity test for `upload::{prepare_asset, pack_grids, asset_block}` against the golden dumped
//! from uaa's TypeScript (`uaa/scripts/parity/upload.ts`).
use raa_ui_core::asset_json::build_ui_asset;
use raa_ui_core::asset_types::UiStateName;
use raa_ui_core::upload::{PreparedAsset, asset_block, asset_grids, pack_grids, prepare_asset};
use raa_ui_stream::AssetView;
use raa_ui_stream::layout as L;
use serde_json::Value;

fn fixture(name: &str) -> &'static str {
    match name {
        "ui-assets/badge.round.ui.json" => include_str!("fixtures/ui-assets/badge.round.ui.json"),
        "ui-assets/bar.progress.ui.json" => include_str!("fixtures/ui-assets/bar.progress.ui.json"),
        "ui-assets/button.inflatable.ui.json" => {
            include_str!("fixtures/ui-assets/button.inflatable.ui.json")
        }
        "ui-assets/icon.star.ui.json" => include_str!("fixtures/ui-assets/icon.star.ui.json"),
        "ui-assets/logo.word.ui.json" => include_str!("fixtures/ui-assets/logo.word.ui.json"),
        "ui-assets/panel.card.ui.json" => include_str!("fixtures/ui-assets/panel.card.ui.json"),
        "bar.health-low.ui.json" => include_str!("fixtures/bar.health-low.ui.json"),
        "bar.health.ui.json" => include_str!("fixtures/bar.health.ui.json"),
        "icon.tally.ui.json" => include_str!("fixtures/icon.tally.ui.json"),
        "panel.flash.ui.json" => include_str!("fixtures/panel.flash.ui.json"),
        _ => panic!("unknown fixture {name}"),
    }
}

fn sample_indices(len: usize, cap: usize) -> Vec<usize> {
    if len <= cap {
        return (0..len).collect();
    }
    let head = cap >> 2;
    let tail = cap >> 2;
    let mid = cap - head - tail;
    let span = len - head - tail;
    let mut idx = Vec::with_capacity(cap);
    idx.extend(0..head);
    for i in 0..mid {
        idx.push(head + (i * span) / mid);
    }
    idx.extend(len - tail..len);
    idx
}

fn sampled<'a>(g: &'a Value, name: &str) -> (usize, &'a [Value]) {
    let a = &g[name];
    (
        a["len"].as_u64().unwrap() as usize,
        a["values"].as_array().unwrap(),
    )
}

fn check_u32s(g: &Value, name: &str, got: &[u32], label: &str) {
    let (len, vals) = sampled(g, name);
    assert_eq!(got.len(), len, "{label}: {name} len");
    for (k, i) in sample_indices(len, 2048).into_iter().enumerate() {
        assert_eq!(
            got[i] as u64,
            vals[k].as_u64().unwrap(),
            "{label}: {name}[{i}]"
        );
    }
}

fn check_i32s(g: &Value, name: &str, got: &[i32], label: &str) {
    let (len, vals) = sampled(g, name);
    assert_eq!(got.len(), len, "{label}: {name} len");
    for (k, i) in sample_indices(len, 2048).into_iter().enumerate() {
        assert_eq!(
            got[i] as i64,
            vals[k].as_i64().unwrap(),
            "{label}: {name}[{i}]"
        );
    }
}

fn check_prepare(prep: &PreparedAsset, want: &Value, label: &str) {
    assert_eq!(
        prep.hash,
        want["hashHex"].as_str().unwrap(),
        "{label}: hash"
    );
    for s in UiStateName::ALL {
        assert_eq!(
            prep.item_base(s),
            want["itemBase"][s.as_str()].as_u64().unwrap() as usize,
            "{label}: itemBase {}",
            s.as_str()
        );
    }
    let headers: Vec<u64> = want["headers"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap())
        .collect();
    assert_eq!(
        prep.headers.iter().map(|v| *v as u64).collect::<Vec<_>>(),
        headers,
        "{label}: headers"
    );
    let paints: Vec<u64> = want["paints"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap())
        .collect();
    assert_eq!(
        prep.paints
            .iter()
            .map(|v| v.to_bits() as u64)
            .collect::<Vec<_>>(),
        paints,
        "{label}: paints"
    );
    let effects: Vec<u64> = want["effects"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap())
        .collect();
    assert_eq!(
        prep.effects
            .iter()
            .map(|v| v.to_bits() as u64)
            .collect::<Vec<_>>(),
        effects,
        "{label}: effects"
    );
    let grids = asset_grids(prep);
    let meta = want["grids"].as_array().unwrap();
    assert_eq!(grids.len(), meta.len(), "{label}: grid count");
    for (g, m) in grids.iter().zip(meta) {
        assert_eq!(
            g.margin,
            m["margin"].as_f64().unwrap(),
            "{label}: grid margin"
        );
        assert_eq!(g.cell, m["cell"].as_f64().unwrap(), "{label}: grid cell");
        assert_eq!(
            g.cols,
            m["cols"].as_u64().unwrap() as usize,
            "{label}: grid cols"
        );
        assert_eq!(
            g.rows,
            m["rows"].as_u64().unwrap() as usize,
            "{label}: grid rows"
        );
        assert_eq!(
            g.part_rule.len(),
            m["nParts"].as_u64().unwrap() as usize,
            "{label}: grid nParts"
        );
        assert_eq!(
            g.bounds.min,
            [
                m["bounds"]["min"][0].as_f64().unwrap(),
                m["bounds"]["min"][1].as_f64().unwrap()
            ],
            "{label}: grid min"
        );
        assert_eq!(
            g.bounds.max,
            [
                m["bounds"]["max"][0].as_f64().unwrap(),
                m["bounds"]["max"][1].as_f64().unwrap()
            ],
            "{label}: grid max"
        );
    }
    let packed = pack_grids(&grids);
    let wp = &want["packed"];
    check_u32s(
        wp,
        "segs",
        &packed.segs.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        label,
    );
    check_u32s(wp, "cells", &packed.cells, label);
    check_i32s(wp, "windings", &packed.windings, label);
    let h: Vec<u64> = wp["headers"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap())
        .collect();
    assert_eq!(
        packed.headers.iter().map(|v| *v as u64).collect::<Vec<_>>(),
        h,
        "{label}: packed headers"
    );
}

#[test]
fn prepare_pack_and_asset_block_match_the_typescript_golden() {
    let golden: Value = serde_json::from_str(include_str!("golden/upload.json")).unwrap();
    let assets = golden["assets"].as_array().unwrap();
    assert_eq!(assets.len(), 12);
    for (index, a) in assets.iter().enumerate() {
        let label = a["name"].as_str().unwrap();
        let file: Value = if a["kind"] == "synthetic" {
            a["file"].clone()
        } else {
            serde_json::from_str(fixture(label)).unwrap()
        };
        let asset = build_ui_asset(&file);
        let prep = prepare_asset(&asset);
        check_prepare(&prep, a, label);

        let handle = 1000 + index as u32;
        let hash_hex = a["hashHex"].as_str().unwrap();
        let hash = u64::from_str_radix(&hash_hex[..16], 16).unwrap();
        assert_eq!(handle, a["handle"].as_u64().unwrap() as u32);
        let block = asset_block(&prep, handle, hash);
        let view = AssetView::parse(&block).unwrap_or_else(|e| panic!("{label}: {e}"));
        assert_eq!(view.handle, handle, "{label}: block handle");
        assert_eq!(view.hash, hash, "{label}: block hash");

        let wp = &a["packed"];
        let (segs_len, _) = sampled(wp, "segs");
        let (cells_len, _) = sampled(wp, "cells");
        let (wind_len, _) = sampled(wp, "windings");
        assert_eq!(view.segs.len(), segs_len, "{label}: block segs len");
        assert_eq!(view.cells.len(), cells_len, "{label}: block cells len");
        assert_eq!(view.windings.len(), wind_len, "{label}: block windings len");
        check_u32s(wp, "segs", view.segs, label);
        check_u32s(wp, "cells", view.cells, label);
        let wind: Vec<i32> = view.windings.iter().map(|v| *v as i32).collect();
        check_i32s(wp, "windings", &wind, label);
        let grid_headers: Vec<u64> = wp["headers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();
        assert_eq!(
            view.grid_headers
                .iter()
                .map(|v| *v as u64)
                .collect::<Vec<_>>(),
            grid_headers,
            "{label}: block grid headers"
        );
        let item_headers: Vec<u64> = a["headers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();
        assert_eq!(
            view.item_headers
                .iter()
                .map(|v| *v as u64)
                .collect::<Vec<_>>(),
            item_headers,
            "{label}: block item headers"
        );
        let paints: Vec<u64> = a["paints"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();
        assert_eq!(
            view.paints.iter().map(|v| *v as u64).collect::<Vec<_>>(),
            paints,
            "{label}: block paints"
        );
        let effects: Vec<u64> = a["effects"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();
        assert_eq!(
            view.effects.iter().map(|v| *v as u64).collect::<Vec<_>>(),
            effects,
            "{label}: block effects"
        );
        assert_eq!(
            view.grid_headers.len() / L::GRID_HEADER_U32,
            a["grids"].as_array().unwrap().len()
        );
    }
}
