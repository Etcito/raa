//! The bounded grid policy answers the same distances as uaa's exact-parity grid, with a fraction of the bytes.
//! Run in release (the exact grids are large): cargo test --release -p raa-ui-core --test shape_grid_bounded -- --nocapture
use raa_ui_core::asset_json::build_ui_asset;
use raa_ui_core::asset_types::{Effect, RenderItem};
use raa_ui_core::shape_grid::{
    GridPolicy, ShapeGrid, build_shape_grid, build_shape_grid_with, effect_reach,
    shape_distance_cpu,
};

fn margin_of(item: &RenderItem) -> f64 {
    let mut m = 0f64;
    for e in &item.effects {
        m = m.max(effect_reach(e));
        if let Effect::Bevel { width, .. } = e {
            m = m.max(*width);
        }
        if let Effect::Gloss { inset, .. } = e {
            m = m.max(*inset);
        }
    }
    m + 0.002
}

fn bytes(g: &ShapeGrid) -> usize {
    g.segs.len() * 4
        + g.seg_part.len() * 2
        + g.part_rule.len()
        + (g.cell_start.len() + g.cell_segs.len() + g.cell_winding.len()) * 4
}

/// A deterministic xorshift in [0, 1).
fn rng(state: &mut u64) -> f64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 11) as f64 / (1u64 << 53) as f64
}

#[test]
fn bounded_grids_are_exact_and_much_smaller() {
    let dirs = [
        concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/ui-assets"),
        concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures"),
        concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/royal"),
    ];
    let mut report = Vec::new();
    for dir in dirs {
        for e in std::fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            let name = p.file_name().unwrap().to_string_lossy().to_string();
            if !name.ends_with(".ui.json") {
                continue;
            }
            let v: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap();
            let asset = build_ui_asset(&v);
            let (mut before, mut after) = (0usize, 0usize);
            let mut seen: Vec<*const raa_ui_core::asset_types::RenderList> = Vec::new();
            let mut state = 0x9e37_79b9_7f4a_7c15u64;
            for list in &asset.states {
                let ptr = std::sync::Arc::as_ptr(list);
                if seen.contains(&ptr) {
                    continue;
                }
                seen.push(ptr);
                for item in &list.items {
                    let margin = margin_of(item);
                    let exact = build_shape_grid(item, margin, 8.0);
                    let bounded =
                        build_shape_grid_with(item, margin, 8.0, GridPolicy::bounded(margin));
                    before += bytes(&exact);
                    after += bytes(&bounded);
                    assert!(bounded.cols * bounded.rows <= 4096);
                    let (w, h) = (
                        exact.bounds.max[0] - exact.bounds.min[0],
                        exact.bounds.max[1] - exact.bounds.min[1],
                    );
                    for _ in 0..300 {
                        let q = [
                            exact.bounds.min[0] + rng(&mut state) * w,
                            exact.bounds.min[1] + rng(&mut state) * h,
                        ];
                        let a = shape_distance_cpu(&exact, q);
                        let b = shape_distance_cpu(&bounded, q);
                        assert!(
                            (a.d - b.d).abs() <= 1e-6 * (1.0 + a.d.abs()),
                            "{name}: distance {} vs {}",
                            a.d,
                            b.d
                        );
                        assert_eq!(a.inside, b.inside, "{name}: inside at {q:?}");
                    }
                }
            }
            report.push((name, before, after));
        }
    }
    assert!(report.len() >= 20);
    for (name, before, after) in &report {
        println!("{name}: {before} -> {after} bytes");
        assert!(
            *after <= 1 << 20,
            "{name} bounded grids exceed 1 MiB: {after}"
        );
    }
}
