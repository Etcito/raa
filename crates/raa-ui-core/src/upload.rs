//! Port of uaa `src/render/webgpu/upload.ts`: the CPU preparation of the GPU buffers.
//!
//! Colours are LINEAR light, stored straight (not premultiplied). The record layouts are shared
//! with the stream crate (`raa_ui_stream::layout`); the comments there are the contract.
use crate::asset_types::{Effect, Paint, RenderItem, RenderList, UiAsset, UiStateName};
use crate::shape_grid::{
    GridPolicy, ShapeGrid, build_shape_grid, build_shape_grid_with, effect_reach,
};
use raa_ui_stream::layout as L;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// Distinct RenderLists are visited in [`UiStateName::ALL`] order; an alias shares the list object
/// and is prepared once.
#[derive(Debug, Clone)]
pub struct PreparedAsset {
    pub hash: String,
    /// The grids of each state; aliases share the same array.
    pub grids: HashMap<UiStateName, Arc<Vec<ShapeGrid>>>,
    /// The first item header of each state; aliases share it.
    pub item_base: HashMap<UiStateName, usize>,
    pub paints: Vec<f32>,
    pub effects: Vec<f32>,
    pub headers: Vec<u32>,
}

impl PreparedAsset {
    pub fn grid(&self, state: UiStateName) -> &[ShapeGrid] {
        self.grids.get(&state).map(|g| g.as_slice()).unwrap_or(&[])
    }
    pub fn item_base(&self, state: UiStateName) -> usize {
        self.item_base.get(&state).copied().unwrap_or(0)
    }
}

const MARGIN_PAD: f64 = 0.002;

pub fn srgb_to_linear(c: f64) -> f64 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn hex_byte(color: &str, i: usize) -> f64 {
    let start = 1 + 2 * i;
    let end = 3 + 2 * i;
    let mut v: u32 = 0;
    for b in color.as_bytes().get(start..end).unwrap_or(&[]) {
        let d = match b {
            b'0'..=b'9' => (b - b'0') as u32,
            b'a'..=b'f' => (b - b'a' + 10) as u32,
            b'A'..=b'F' => (b - b'A' + 10) as u32,
            _ => break,
        };
        v = v * 16 + d;
    }
    v as f64
}

/// `'#rrggbb'` + opacity -> linear r, g, b and the straight alpha, written at `out[at..at+3]`.
pub fn put_color(out: &mut [f32], at: usize, color: &str, opacity: f64) {
    for i in 0..3 {
        out[at + i] = srgb_to_linear(hex_byte(color, i) / 255.0) as f32;
    }
    out[at + 3] = opacity as f32;
}

/// The shape-grid margin of an item: the largest effect reach (with bevel width and gloss inset).
pub fn item_margin(item: &RenderItem) -> f64 {
    let mut m = 0.0f64;
    for e in &item.effects {
        m = m.max(effect_reach(e));
        match e {
            Effect::Bevel { width, .. } => m = m.max(*width),
            Effect::Gloss { inset, .. } => m = m.max(*inset),
            _ => {}
        }
    }
    m + MARGIN_PAD
}

pub fn write_paint(out: &mut [f32], base: usize, paint: &Paint) {
    if let Paint::Solid { color, opacity } = paint {
        out[base + L::PAINT_KIND] = L::PAINT_SOLID as f32;
        out[base + L::PAINT_STOP_COUNT] = 1.0;
        for (i, v) in [1.0f32, 0.0, 0.0, 1.0, 0.0, 0.0].iter().enumerate() {
            out[base + L::PAINT_XF + i] = *v;
        }
        out[base + L::PAINT_STOPS] = 0.0;
        put_color(out, base + L::PAINT_STOPS + 1, color, *opacity);
        return;
    }
    let (kind, xf) = match paint {
        Paint::Linear { xf, .. } => (L::PAINT_LINEAR, *xf),
        Paint::Radial { xf, .. } => (L::PAINT_RADIAL, *xf),
        Paint::Solid { .. } => unreachable!(),
    };
    match paint {
        Paint::Linear {
            stops, from, to, ..
        } => {
            out[base + L::PAINT_STOP_COUNT] = stops.len() as f32;
            for (i, v) in xf.iter().enumerate() {
                out[base + L::PAINT_XF + i] = *v as f32;
            }
            out[base + L::PAINT_KIND] = kind as f32;
            for i in 0..2 {
                out[base + L::PAINT_A + i] = from[i] as f32;
                out[base + L::PAINT_B + i] = to[i] as f32;
            }
            write_stops(out, base, stops);
        }
        Paint::Radial {
            stops,
            center,
            radius,
            focal,
            ..
        } => {
            out[base + L::PAINT_STOP_COUNT] = stops.len() as f32;
            for (i, v) in xf.iter().enumerate() {
                out[base + L::PAINT_XF + i] = *v as f32;
            }
            out[base + L::PAINT_KIND] = kind as f32;
            for i in 0..2 {
                out[base + L::PAINT_A + i] = center[i] as f32;
                out[base + L::PAINT_FOCAL + i] = focal[i] as f32;
            }
            out[base + L::PAINT_B] = *radius as f32;
            write_stops(out, base, stops);
        }
        Paint::Solid { .. } => unreachable!(),
    }
}

fn write_stops(out: &mut [f32], base: usize, stops: &[crate::asset_types::GradientStop]) {
    for (i, s) in stops.iter().enumerate() {
        let at = base + L::PAINT_STOPS + i * L::PAINT_STOP_F32;
        out[at] = s.at as f32;
        put_color(out, at + 1, &s.color, s.opacity);
    }
}

fn write_effect(out: &mut [f32], base: usize, e: &Effect) {
    match e {
        Effect::DropShadow {
            offset,
            blur,
            spread,
            color,
            opacity,
        } => {
            out[base + L::FX_SHADOW] = 1.0;
            for i in 0..2 {
                out[base + L::FX_SHADOW_OFFSET + i] = offset[i] as f32;
            }
            out[base + L::FX_SHADOW_BLUR] = *blur as f32;
            out[base + L::FX_SHADOW_SPREAD] = *spread as f32;
            put_color(out, base + L::FX_SHADOW_COLOR, color, *opacity);
        }
        Effect::Glow {
            radius,
            color,
            opacity,
        } => {
            out[base + L::FX_GLOW] = 1.0;
            out[base + L::FX_GLOW_RADIUS] = *radius as f32;
            put_color(out, base + L::FX_GLOW_COLOR, color, *opacity);
        }
        Effect::Outline {
            width,
            color,
            opacity,
        } => {
            out[base + L::FX_OUTLINE] = 1.0;
            out[base + L::FX_OUTLINE_WIDTH] = *width as f32;
            put_color(out, base + L::FX_OUTLINE_COLOR, color, *opacity);
        }
        Effect::Bevel {
            width,
            angle_deg,
            highlight,
            shadow,
        } => {
            let a = (angle_deg * std::f64::consts::PI) / 180.0;
            out[base + L::FX_BEVEL] = 1.0;
            out[base + L::FX_BEVEL_WIDTH] = *width as f32;
            out[base + L::FX_BEVEL_L] = a.cos() as f32;
            out[base + L::FX_BEVEL_L + 1] = a.sin() as f32;
            put_color(
                out,
                base + L::FX_BEVEL_HIGHLIGHT,
                &highlight.color,
                highlight.opacity,
            );
            put_color(
                out,
                base + L::FX_BEVEL_SHADOW,
                &shadow.color,
                shadow.opacity,
            );
        }
        Effect::Gloss {
            inset,
            extent,
            color,
            opacity,
        } => {
            out[base + L::FX_GLOSS] = 1.0;
            out[base + L::FX_GLOSS_INSET] = *inset as f32;
            out[base + L::FX_GLOSS_EXTENT] = *extent as f32;
            put_color(out, base + L::FX_GLOSS_COLOR, color, *opacity);
        }
    }
}

/// The prepared GPU data of an asset: one `ShapeGrid` per item per distinct `RenderList`.
pub fn prepare_asset(asset: &UiAsset) -> PreparedAsset {
    prepare_asset_with(asset, false)
}

/// [`prepare_asset`] with the grid resolution policy: `bounded` cuts every grid at most 4096 cells and no finer than the item's
/// margin ([`GridPolicy::bounded`]); the distances are the same, the asset block 20 to 400 times smaller. `false` is uaa's
/// TypeScript behaviour, kept for the parity tests.
pub fn prepare_asset_with(asset: &UiAsset, bounded: bool) -> PreparedAsset {
    let mut lists: Vec<&RenderList> = Vec::new();
    let mut first_item: HashMap<*const RenderList, usize> = HashMap::new();
    let mut item_count = 0usize;
    let mut part_count = 0usize;
    for s in UiStateName::ALL {
        let list = &*asset.states[s.index()];
        let key = list as *const RenderList;
        if first_item.contains_key(&key) {
            continue;
        }
        first_item.insert(key, item_count);
        lists.push(list);
        item_count += list.items.len();
        for item in &list.items {
            part_count += item.parts.len();
        }
    }
    let mut paints = vec![0f32; part_count * L::PAINT_F32];
    let mut effects = vec![0f32; item_count * L::EFFECT_F32];
    let mut headers = vec![0u32; item_count * L::ITEM_HEADER_U32];
    let mut grids_of: HashMap<*const RenderList, Arc<Vec<ShapeGrid>>> = HashMap::new();
    let mut i = 0usize;
    let mut paint = 0usize;
    for list in lists {
        let mut grids: Vec<ShapeGrid> = Vec::with_capacity(list.items.len());
        for item in &list.items {
            let margin = item_margin(item);
            grids.push(if bounded {
                build_shape_grid_with(item, margin, 8.0, GridPolicy::bounded(margin))
            } else {
                build_shape_grid(item, margin, 8.0)
            });
            let h = i * L::ITEM_HEADER_U32;
            headers[h + L::ITEM_GRID] = i as u32;
            headers[h + L::ITEM_PAINT] = paint as u32;
            headers[h + L::ITEM_PART_COUNT] = item.parts.len() as u32;
            headers[h + L::ITEM_EFFECT] = i as u32;
            for part in &item.parts {
                write_paint(&mut paints, paint * L::PAINT_F32, &part.paint);
                paint += 1;
            }
            let fx = i * L::EFFECT_F32;
            for e in &item.effects {
                write_effect(&mut effects, fx, e);
            }
            effects[fx + L::FX_Y0] = item.bounds.min[1] as f32;
            effects[fx + L::FX_Y1] = item.bounds.max[1] as f32;
            effects[fx + L::FX_OPACITY] = item.opacity as f32;
            i += 1;
        }
        grids_of.insert(list as *const RenderList, Arc::new(grids));
    }
    let mut grids = HashMap::new();
    let mut item_base = HashMap::new();
    for s in UiStateName::ALL {
        let key = &*asset.states[s.index()] as *const RenderList;
        grids.insert(s, Arc::clone(grids_of.get(&key).expect("list prepared")));
        item_base.insert(s, first_item[&key]);
    }
    PreparedAsset {
        hash: asset.hash.clone(),
        grids,
        item_base,
        paints,
        effects,
        headers,
    }
}

/// Concatenated grids in the storage buffers the item shader reads.
#[derive(Debug, Clone, PartialEq)]
pub struct PackedGrids {
    pub segs: Vec<f32>,
    pub cells: Vec<u32>,
    pub windings: Vec<i32>,
    pub headers: Vec<u32>,
}

/// Concatenates grids into the storage buffers the item shader reads (see the module header).
pub fn pack_grids(grids: &[ShapeGrid]) -> PackedGrids {
    let mut seg_count = 0usize;
    let mut cell_count = 0usize;
    let mut wind_count = 0usize;
    for g in grids {
        seg_count += g.segs.len() / 4;
        cell_count += g.cell_start.len() + g.cell_segs.len() + g.seg_part.len() + g.part_rule.len();
        wind_count += g.cell_winding.len();
    }
    let mut segs = vec![0f32; seg_count * 4];
    let mut cells = vec![0u32; cell_count];
    let mut windings = vec![0i32; wind_count];
    let mut headers = vec![0u32; grids.len() * L::GRID_HEADER_U32];
    let mut seg = 0usize;
    let mut cell = 0usize;
    let mut wind = 0usize;
    for (gi, g) in grids.iter().enumerate() {
        let h = gi * L::GRID_HEADER_U32;
        let n = g.segs.len() / 4;
        let start_off = cell;
        let segs_off = start_off + g.cell_start.len();
        let part_off = segs_off + g.cell_segs.len();
        let rule_off = part_off + g.seg_part.len();
        segs[seg * 4..seg * 4 + g.segs.len()].copy_from_slice(&g.segs);
        for k in 0..g.cell_start.len() {
            cells[start_off + k] = g.cell_start[k].wrapping_add(segs_off as u32);
        }
        for k in 0..g.cell_segs.len() {
            cells[segs_off + k] = g.cell_segs[k].wrapping_add(seg as u32);
        }
        for (k, v) in g.seg_part.iter().enumerate() {
            cells[part_off + k] = *v as u32;
        }
        for (k, v) in g.part_rule.iter().enumerate() {
            cells[rule_off + k] = *v as u32;
        }
        windings[wind..wind + g.cell_winding.len()].copy_from_slice(&g.cell_winding);
        headers[h + L::GRID_SEG_OFF] = seg as u32;
        headers[h + L::GRID_SEG_COUNT] = n as u32;
        headers[h + L::GRID_CELL_START_OFF] = start_off as u32;
        headers[h + L::GRID_CELL_SEGS_OFF] = segs_off as u32;
        headers[h + L::GRID_SEG_PART_OFF] = part_off as u32;
        headers[h + L::GRID_PART_RULE_OFF] = rule_off as u32;
        headers[h + L::GRID_WIND_OFF] = wind as u32;
        headers[h + L::GRID_COLS] = g.cols as u32;
        headers[h + L::GRID_ROWS] = g.rows as u32;
        headers[h + L::GRID_NPARTS] = g.part_rule.len() as u32;
        headers[h + L::GRID_MIN_X] = (g.bounds.min[0] as f32).to_bits();
        headers[h + L::GRID_MIN_Y] = (g.bounds.min[1] as f32).to_bits();
        headers[h + L::GRID_CELL] = (g.cell as f32).to_bits();
        headers[h + L::GRID_MARGIN] = (g.margin as f32).to_bits();
        seg += n;
        cell = rule_off + g.part_rule.len();
        wind += g.cell_winding.len();
    }
    PackedGrids {
        segs,
        cells,
        windings,
        headers,
    }
}

/// The distinct grids of a prepared asset in its asset-local order (the item headers' grid
/// indices): the concatenation of the distinct lists' grids in [`UiStateName::ALL`] order.
pub fn asset_grids(prep: &PreparedAsset) -> Vec<ShapeGrid> {
    let mut seen: HashSet<*const Vec<ShapeGrid>> = HashSet::new();
    let mut out = Vec::new();
    for s in UiStateName::ALL {
        let g = prep.grids.get(&s).expect("all states prepared");
        if seen.insert(Arc::as_ptr(g)) {
            out.extend(g.iter().cloned());
        }
    }
    out
}

/// Produces the `raa_ui_stream` asset block (`docs/ui-stream.md`): header, then the sections in
/// the order segs, cells, windings, gridHeaders, itemHeaders, paints, effects.
pub fn asset_block(prep: &PreparedAsset, handle: u32, hash: u64) -> Vec<u32> {
    let grids = asset_grids(prep);
    let packed = pack_grids(&grids);
    let lens = [
        packed.segs.len(),
        packed.cells.len(),
        packed.windings.len(),
        packed.headers.len(),
        prep.headers.len(),
        prep.paints.len(),
        prep.effects.len(),
    ];
    let mut out = raa_ui_stream::asset_header(handle, hash, lens).to_vec();
    out.extend(packed.segs.iter().map(|v| v.to_bits()));
    out.extend_from_slice(&packed.cells);
    out.extend(packed.windings.iter().map(|v| *v as u32));
    out.extend_from_slice(&packed.headers);
    out.extend_from_slice(&prep.headers);
    out.extend(prep.paints.iter().map(|v| v.to_bits()));
    out.extend(prep.effects.iter().map(|v| v.to_bits()));
    out
}
