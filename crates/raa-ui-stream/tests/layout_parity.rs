//! Mechanical check of the Rust layout constants against uaa's TypeScript `LAYOUT` (webgpu/upload.ts).
//! The golden is dumped by `node scripts/parity/layout-constants.ts <file>` in uaa; every key of it
//! must be known here and equal. Regenerate the golden when uaa's LAYOUT changes.
use raa_ui_stream::layout as l;

fn expected(key: &str) -> Option<u64> {
    Some(match key {
        "ITEM_HEADER_U32" => l::ITEM_HEADER_U32 as u64,
        "ITEM_GRID" => l::ITEM_GRID as u64,
        "ITEM_PAINT" => l::ITEM_PAINT as u64,
        "ITEM_PART_COUNT" => l::ITEM_PART_COUNT as u64,
        "ITEM_EFFECT" => l::ITEM_EFFECT as u64,
        "PAINT_F32" => l::PAINT_F32 as u64,
        "PAINT_KIND" => l::PAINT_KIND as u64,
        "PAINT_STOP_COUNT" => l::PAINT_STOP_COUNT as u64,
        "PAINT_XF" => l::PAINT_XF as u64,
        "PAINT_A" => l::PAINT_A as u64,
        "PAINT_B" => l::PAINT_B as u64,
        "PAINT_FOCAL" => l::PAINT_FOCAL as u64,
        "PAINT_STOPS" => l::PAINT_STOPS as u64,
        "PAINT_STOP_F32" => l::PAINT_STOP_F32 as u64,
        "PAINT_MAX_STOPS" => l::PAINT_MAX_STOPS as u64,
        "PAINT_SOLID" => l::PAINT_SOLID as u64,
        "PAINT_LINEAR" => l::PAINT_LINEAR as u64,
        "PAINT_RADIAL" => l::PAINT_RADIAL as u64,
        "EFFECT_F32" => l::EFFECT_F32 as u64,
        "FX_SHADOW" => l::FX_SHADOW as u64,
        "FX_SHADOW_OFFSET" => l::FX_SHADOW_OFFSET as u64,
        "FX_SHADOW_BLUR" => l::FX_SHADOW_BLUR as u64,
        "FX_SHADOW_SPREAD" => l::FX_SHADOW_SPREAD as u64,
        "FX_SHADOW_COLOR" => l::FX_SHADOW_COLOR as u64,
        "FX_GLOW" => l::FX_GLOW as u64,
        "FX_GLOW_RADIUS" => l::FX_GLOW_RADIUS as u64,
        "FX_GLOW_COLOR" => l::FX_GLOW_COLOR as u64,
        "FX_OUTLINE" => l::FX_OUTLINE as u64,
        "FX_OUTLINE_WIDTH" => l::FX_OUTLINE_WIDTH as u64,
        "FX_OUTLINE_COLOR" => l::FX_OUTLINE_COLOR as u64,
        "FX_BEVEL" => l::FX_BEVEL as u64,
        "FX_BEVEL_WIDTH" => l::FX_BEVEL_WIDTH as u64,
        "FX_BEVEL_L" => l::FX_BEVEL_L as u64,
        "FX_BEVEL_HIGHLIGHT" => l::FX_BEVEL_HIGHLIGHT as u64,
        "FX_BEVEL_SHADOW" => l::FX_BEVEL_SHADOW as u64,
        "FX_GLOSS" => l::FX_GLOSS as u64,
        "FX_GLOSS_INSET" => l::FX_GLOSS_INSET as u64,
        "FX_GLOSS_EXTENT" => l::FX_GLOSS_EXTENT as u64,
        "FX_GLOSS_COLOR" => l::FX_GLOSS_COLOR as u64,
        "FX_Y0" => l::FX_Y0 as u64,
        "FX_Y1" => l::FX_Y1 as u64,
        "FX_OPACITY" => l::FX_OPACITY as u64,
        "GRID_HEADER_U32" => l::GRID_HEADER_U32 as u64,
        "GRID_SEG_OFF" => l::GRID_SEG_OFF as u64,
        "GRID_SEG_COUNT" => l::GRID_SEG_COUNT as u64,
        "GRID_CELL_START_OFF" => l::GRID_CELL_START_OFF as u64,
        "GRID_CELL_SEGS_OFF" => l::GRID_CELL_SEGS_OFF as u64,
        "GRID_SEG_PART_OFF" => l::GRID_SEG_PART_OFF as u64,
        "GRID_PART_RULE_OFF" => l::GRID_PART_RULE_OFF as u64,
        "GRID_WIND_OFF" => l::GRID_WIND_OFF as u64,
        "GRID_COLS" => l::GRID_COLS as u64,
        "GRID_ROWS" => l::GRID_ROWS as u64,
        "GRID_NPARTS" => l::GRID_NPARTS as u64,
        "GRID_MIN_X" => l::GRID_MIN_X as u64,
        "GRID_MIN_Y" => l::GRID_MIN_Y as u64,
        "GRID_CELL" => l::GRID_CELL as u64,
        "GRID_MARGIN" => l::GRID_MARGIN as u64,
        "INSTANCE_WORDS" => l::INSTANCE_U32 as u64,
        "TEXT_WORDS" => l::GLYPH_U32 as u64,
        "ATLAS_SIZE" => l::ATLAS_SIZE as u64,
        "ATLAS_EM_PX" => l::ATLAS_EM_PX as u64,
        "ATLAS_RANGE_PX" => l::ATLAS_RANGE_PX as u64,
        _ => return None,
    })
}

#[test]
fn rust_layout_constants_equal_uaa_ts_layout() {
    let text = include_str!("golden_layout.json");
    let v: serde_json::Value = serde_json::from_str(text).unwrap();
    let map = v.as_object().unwrap();
    assert!(map.len() > 50);
    for (k, val) in map {
        let want = val.as_u64().unwrap();
        assert_eq!(expected(k), Some(want), "constant {k}: uaa TS has {want}");
    }
}
