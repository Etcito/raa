//! Port of uaa `src/render/stream/stream-renderer.ts` (with the geometry helpers of `webgpu/renderer.ts`): lowers a draw list
//! to the UI stream contract (`raa-ui-stream`): asset blocks once per asset hash, MSDF atlas dirty rects, and the frame
//! records written in place through a [`FrameWriter`].
use crate::asset_types::{Effect, Paint, RenderItem, TextSlotDef, UiAsset};
use crate::atlas::GlyphAtlas;
use crate::common::{Affine2, ImageData, UaaError};
use crate::doc_types::ImageFit;
use crate::draw_list::{
    AssetCommand, DrawCommand, DrawListInput, DrawScratch, FontLookup, ImageCommand, PlacedLine,
    TextCommand,
    compose_affine, for_each_command,
};
use crate::fonts::UiFont;
use crate::image_tex::{IMAGE_PAGE_BASE, ImageStore, mip_count};
use crate::layout::{Rect, Viewport};
use crate::msdf::MsdfOptions;
use crate::shape_grid::effect_reach;
use crate::upload::{PreparedAsset, asset_block, prepare_asset_with, srgb_to_linear, write_paint};
use raa_ui_stream::layout as L;
use raa_ui_stream::{FrameWriter, NO_PAINT, StreamError};
use std::collections::HashMap;

/// The MSDF atlas of the stream, the single documented setting `UiOptions::atlas_range_px` (default 16). The range is twice
/// the old renderer's: the shaders clamp an outline to range / 2 (px at the drawn size) and a clamped outline fills the whole
/// padded glyph quad (a visible box); 16 px keeps outlines of up to about 3 px at 22 px text clear of the clamp.
pub const ATLAS_SIZE: usize = 1024;
pub const ATLAS_EM_PX: f64 = 48.0;
pub const ATLAS_RANGE_PX: f64 = 16.0;

#[derive(Debug)]
pub enum LowerError {
    Uaa(UaaError),
    Stream(StreamError),
}
impl From<UaaError> for LowerError {
    fn from(e: UaaError) -> Self {
        Self::Uaa(e)
    }
}
impl From<StreamError> for LowerError {
    fn from(e: StreamError) -> Self {
        Self::Stream(e)
    }
}
impl core::fmt::Display for LowerError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Uaa(e) => write!(f, "{e}"),
            Self::Stream(e) => write!(f, "{e}"),
        }
    }
}
impl std::error::Error for LowerError {}

/// Where the asset blocks and atlas pixels go (raa's `uiSetAsset` / `uiAtlasRect`, or a test recorder).
pub trait LowerSink {
    /// An asset block; its word 2 is the handle.
    fn set_asset(&mut self, block: &[u32]);
    /// A dirty rect `[page, x, y, w, h]` of the 1024 px RGBA8 atlas page, with its tightly packed bytes.
    fn atlas_rect(&mut self, rect: [u32; 5], bytes: &[u8]);
    /// A dedicated image texture `id` of `width` x `height` with `mips` levels (before its first `image_level`).
    fn image_texture(&mut self, _id: u32, _width: u32, _height: u32, _mips: u32) {}
    /// Mip `level` of image texture `id`, tightly packed straight-alpha RGBA8.
    fn image_level(&mut self, _id: u32, _level: u32, _bytes: &[u8]) {}
}

/// x' = a x + c y + e, y' = b x + d y + f.
pub fn apply(t: &Affine2, p: [f64; 2]) -> [f64; 2] {
    [
        t[0] * p[0] + t[2] * p[1] + t[4],
        t[1] * p[0] + t[3] * p[1] + t[5],
    ]
}

/// The inverse affine, or None when t is singular (a zero scale draws nothing).
pub fn invert(t: &Affine2) -> Option<Affine2> {
    let [a, b, c, d, e, f] = *t;
    let det = a * d - b * c;
    if !(det.abs() > 1e-12) {
        return None;
    }
    Some([
        d / det,
        -b / det,
        -c / det,
        a / det,
        (c * f - d * e) / det,
        (b * e - a * f) / det,
    ])
}

fn reach_of(item: &RenderItem) -> f64 {
    item.effects
        .iter()
        .fold(0.0, |r: f64, e| r.max(effect_reach(e)))
}

fn axis_from_mapping(px: impl Fn(f64) -> f64, size: f64, lead: f64, trail: f64) -> [f64; 8] {
    let o = px(0.0);
    let l = px(lead) - o;
    let length_minus_r = px(size - trail) - o;
    let r = px(size) - o - length_minus_r;
    let s_edge = if lead > 0.0 {
        l / lead
    } else if trail > 0.0 {
        r / trail
    } else {
        (o - px(-size)) / size
    };
    let mid = size - lead - trail;
    let s_mid = if mid > 0.0 {
        (length_minus_r - l) / mid
    } else {
        0.0
    };
    [o, l, length_minus_r, s_edge, s_mid, lead, size, trail]
}

/// Words 16..35 of an Instance: the x and y axis parameters of the inverse mapping, the art origin and the flips.
pub fn axis_params(cmd: &AssetCommand<'_, '_>) -> [f64; 20] {
    let m = &cmd.mapping;
    let [fx0, fy0] = cmd.asset.frame.min;
    let [fx1, fy1] = cmd.asset.frame.max;
    let fw = fx1 - fx0;
    let fh = fy1 - fy0;
    let ns = if m.uniform() {
        None
    } else {
        cmd.asset.nine_slice
    };
    let (x, y) = match ns {
        None => {
            let c = [(fx0 + fx1) / 2.0, (fy0 + fy1) / 2.0];
            let s = m.scale_at(c);
            let q = m.to_px(c);
            (
                [q[0] - (c[0] - fx0) * s, 0.0, fw * s, s, s, 0.0, fw, 0.0],
                [q[1] - (fy1 - c[1]) * s, 0.0, fh * s, s, s, 0.0, fh, 0.0],
            )
        }
        Some(ns) => (
            axis_from_mapping(|u| m.to_px([fx0 + u, fy1])[0], fw, ns.l, ns.r),
            axis_from_mapping(|u| m.to_px([fx0, fy1 - u])[1], fh, ns.t, ns.b),
        ),
    };
    let mut out = [0.0; 20];
    out[..8].copy_from_slice(&x);
    out[8..16].copy_from_slice(&y);
    out[16] = fx0;
    out[17] = fy1;
    out[18] = 1.0;
    out[19] = -1.0;
    out
}

/// The quad of an item in device px `[min x, min y, max x, max y]`: its bounds grown by its reach, the 4 corners through the
/// mapping then the command transform, boxed and widened to whole px plus one for the antialiased edge.
pub fn item_quad(item: &RenderItem, cmd: &AssetCommand<'_, '_>, pr: f64) -> [f64; 4] {
    let r = reach_of(item);
    let [x0, y0] = item.bounds.min;
    let [x1, y1] = item.bounds.max;
    let corners = [
        [x0 - r, y0 - r],
        [x1 + r, y0 - r],
        [x0 - r, y1 + r],
        [x1 + r, y1 + r],
    ];
    let mut q = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    for c in corners {
        let p = apply(&cmd.transform, cmd.mapping.to_px(c));
        q[0] = q[0].min(p[0] * pr);
        q[1] = q[1].min(p[1] * pr);
        q[2] = q[2].max(p[0] * pr);
        q[3] = q[3].max(p[1] * pr);
    }
    [
        q[0].floor() - 1.0,
        q[1].floor() - 1.0,
        q[2].ceil() + 1.0,
        q[3].ceil() + 1.0,
    ]
}

/// JavaScript's Math.round (half toward +infinity).
fn js_round(x: f64) -> f64 {
    (x + 0.5).floor()
}

/// clip * pixelRatio intersected with the target (the full target when None); None when empty. `[x, y, w, h]`.
pub fn scissor_of(clip: Option<&Rect>, pr: f64, w: f64, h: f64) -> Option<[u32; 4]> {
    let Some(c) = clip else {
        return Some([0, 0, w as u32, h as u32]);
    };
    if !(c.w > 0.0 && c.h > 0.0) {
        return None;
    }
    let cl = |v: f64, hi: f64| js_round(v).max(0.0).min(hi);
    let x0 = cl(c.x * pr, w);
    let y0 = cl(c.y * pr, h);
    let x1 = cl((c.x + c.w) * pr, w);
    let y1 = cl((c.y + c.h) * pr, h);
    if x1 > x0 && y1 > y0 {
        Some([x0 as u32, y0 as u32, (x1 - x0) as u32, (y1 - y0) as u32])
    } else {
        None
    }
}

/// `'#rrggbb'` + opacity -> linear r, g, b and the straight alpha.
pub fn linear_color(color: &str, opacity: f64) -> [f64; 4] {
    let mut out = [0.0, 0.0, 0.0, opacity];
    let b = color.as_bytes();
    for (i, o) in out.iter_mut().take(3).enumerate() {
        let hex = |c: u8| (c as char).to_digit(16).unwrap_or(0) as f64;
        let v = b.get(1 + 2 * i).map_or(0.0, |c| hex(*c)) * 16.0
            + b.get(2 + 2 * i).map_or(0.0, |c| hex(*c));
        *o = srgb_to_linear(v / 255.0);
    }
    out
}

struct Resident {
    handle: u32,
    prep: PreparedAsset,
    /// The asset block as uploaded, kept for [`Lowerer::replay`].
    block: Vec<u32>,
}

#[derive(Default)]
struct TextStyle {
    fill: [f64; 4],
    paint: u32,
    /// css px after the transform -> the paint's space.
    xf: Affine2,
    outline: Option<([f64; 4], f64)>,
    /// Colour and geometry (offset.xy, blur, spread) of each shadow, in S5 order.
    shadows: Vec<([f64; 4], [f64; 4])>,
    opacity: f64,
}

#[derive(Clone, Copy)]
struct GlyphQuad {
    page: usize,
    q: [f64; 4],
    uv: [f64; 4],
    range: f64,
}

#[derive(Default)]
struct Run {
    quads: Vec<GlyphQuad>,
    style: TextStyle,
}

/// The lowering state: resident assets, the glyph atlas and retained scratch (a frame allocates nothing once it has grown).
pub struct Lowerer {
    atlas: GlyphAtlas,
    /// The dedicated textures of the image widgets (image_tex.rs).
    images: ImageStore,
    atlas_range: f64,
    resident: HashMap<String, Resident>,
    next_handle: u32,
    inst_count: usize,
    glyph_count: usize,
    scratch_paint: Vec<f32>,
    scratch_rect: Vec<u8>,
    pages: Vec<usize>,
    glyph_id: String,
    runs: Vec<Run>,
    n_runs: usize,
    /// New glyphs generated per frame at most (None = unlimited); a missing glyph over the budget is skipped and drawn by a
    /// later frame, so no frame pays for a whole string of MSDF generations.
    glyph_budget: Option<usize>,
    glyph_left: usize,
    deferred: bool,
}

fn hash_words(hash: &str) -> u64 {
    let hex = |a: usize, b: usize| {
        hash.get(a..b)
            .and_then(|s| u32::from_str_radix(s, 16).ok())
            .unwrap_or(0) as u64
    };
    (hex(0, 8) << 32) | hex(8, 16)
}

fn put(rec: &mut [u32], at: usize, v: &[f64]) {
    for (i, x) in v.iter().enumerate() {
        rec[at + i] = (*x as f32).to_bits();
    }
}

fn fill_of(
    scratch: &mut [f32],
    paint: &Paint,
    w: &mut FrameWriter,
) -> Result<([f64; 4], u32), LowerError> {
    match paint {
        Paint::Solid { color, opacity } => Ok((linear_color(color, *opacity), NO_PAINT)),
        _ => {
            scratch.fill(0.0);
            write_paint(scratch, 0, paint);
            let (idx, rec) = w.paint()?;
            for (d, s) in rec.iter_mut().zip(scratch.iter()) {
                *d = s.to_bits();
            }
            Ok(([0.0; 4], idx))
        }
    }
}

/// The glyph quads of a line into `out` (cleared first). Returns false when the budget deferred a glyph.
#[allow(clippy::too_many_arguments)]
fn glyph_quads(
    atlas: &mut GlyphAtlas,
    atlas_range: f64,
    glyph_id: &mut String,
    budget: &mut Option<usize>,
    font: &dyn UiFont,
    line: &PlacedLine,
    t: &Affine2,
    pr: f64,
    out: &mut Vec<GlyphQuad>,
) -> Result<bool, LowerError> {
    out.clear();
    let g = (line.size_px / font.units_per_em()) * line.scale;
    let ts = (t[0] * t[3] - t[1] * t[2]).abs().sqrt();
    glyph_id.clear();
    glyph_id.push_str(font.id());
    glyph_id.push_str("#glyph");
    let mut complete = true;
    for lg in &line.glyphs {
        let Some(gl) = font.glyph(lg.cp) else {
            continue;
        };
        if gl.contours.is_empty() {
            continue;
        }
        if !atlas.has(glyph_id, gl.index)
            && let Some(left) = budget
        {
            if *left == 0 {
                complete = false;
                continue;
            }
            *left -= 1;
        }
        let a = atlas.ensure(glyph_id, font.units_per_em(), gl)?;
        let b = &a.glyph;
        if b.width == 0 || b.height == 0 {
            continue;
        }
        let f = g / b.px_per_unit;
        let x0 = line.origin_x + lg.x * line.scale - b.origin_x * f;
        let y0 = line.baseline_y - b.origin_y * f;
        let p0 = apply(t, [x0, y0]);
        let p1 = apply(t, [x0 + b.width as f64 * f, y0 + b.height as f64 * f]);
        let mut q = [p0[0], p0[1], p1[0], p1[1]];
        let mut uv = [a.u0, a.v0, a.u1, a.v1];
        for k in 0..2 {
            if q[k] > q[k + 2] {
                q.swap(k, k + 2);
                uv.swap(k, k + 2);
            }
        }
        out.push(GlyphQuad {
            page: a.page,
            q,
            uv,
            range: atlas_range * f * ts * pr,
        });
    }
    Ok(complete)
}

impl Lowerer {
    pub fn new(atlas_range_px: f64) -> Self {
        Self {
            atlas: GlyphAtlas::new(
                ATLAS_SIZE,
                MsdfOptions {
                    em_px: ATLAS_EM_PX,
                    range_px: atlas_range_px,
                },
            ),
            images: ImageStore::default(),
            atlas_range: atlas_range_px,
            resident: HashMap::new(),
            next_handle: 1,
            inst_count: 0,
            glyph_count: 0,
            scratch_paint: vec![0.0; L::PAINT_F32],
            scratch_rect: Vec::new(),
            pages: Vec::new(),
            glyph_id: String::new(),
            runs: Vec::new(),
            n_runs: 0,
            glyph_budget: None,
            glyph_left: 0,
            deferred: false,
        }
    }

    /// Limits the glyphs generated per frame (None = unlimited, the parity behaviour).
    pub fn set_glyph_budget(&mut self, per_frame: Option<usize>) {
        self.glyph_budget = per_frame;
    }

    /// Whether the last frame skipped glyphs over the budget (it must be lowered again).
    pub fn take_deferred(&mut self) -> bool {
        std::mem::take(&mut self.deferred)
    }

    pub fn atlas(&self) -> &GlyphAtlas {
        &self.atlas
    }

    pub fn resident_assets(&self) -> usize {
        self.resident.len()
    }

    /// Makes the asset resident (uploads its block through the sink the first time) and returns its handle.
    pub fn ensure_asset(&mut self, asset: &UiAsset, sink: &mut dyn LowerSink) -> u32 {
        if let Some(r) = self.resident.get(&asset.hash) {
            return r.handle;
        }
        let prep = prepare_asset_with(asset, true);
        let handle = self.next_handle;
        self.next_handle += 1;
        let block = asset_block(&prep, handle, hash_words(&asset.hash));
        sink.set_asset(&block);
        self.resident.insert(
            asset.hash.clone(),
            Resident {
                handle,
                prep,
                block,
            },
        );
        handle
    }

    /// Places an image in the atlas at warm-up.
    pub fn warm_image(&mut self, file: &str, img: &ImageData) -> Result<(), LowerError> {
        self.images.ensure(file, img);
        Ok(())
    }

    /// Generates the glyphs of `text` for `font` (warm-up) and uploads the new atlas rects. Characters the font lacks are skipped.
    pub fn warm_glyphs(&mut self, font: &dyn UiFont, text: &str) -> Result<(), LowerError> {
        self.glyph_id.clear();
        self.glyph_id.push_str(font.id());
        self.glyph_id.push_str("#glyph");
        for ch in text.chars() {
            if let Some(gl) = font.glyph(ch as u32)
                && !gl.contours.is_empty()
            {
                self.atlas.ensure(&self.glyph_id, font.units_per_em(), gl)?;
            }
        }
        Ok(())
    }

    /// The next retained run slot, cleared.
    fn next_run(runs: &mut Vec<Run>, n: &mut usize) -> usize {
        if runs.len() <= *n {
            runs.push(Run::default());
        }
        let i = *n;
        *n += 1;
        runs[i].style.shadows.clear();
        runs[i].style.outline = None;
        i
    }

    fn write_glyph(
        w: &mut FrameWriter,
        glyph_count: &mut usize,
        q: &GlyphQuad,
        style: &TextStyle,
        sh: Option<&([f64; 4], [f64; 4])>,
        pass: u32,
    ) -> Result<(), LowerError> {
        let (_, r) = w.glyph()?;
        *glyph_count += 1;
        put(r, L::G_QUAD, &q.q);
        put(r, L::G_UV, &q.uv);
        put(r, L::G_FILL, &style.fill);
        if let Some((c, _)) = &style.outline {
            put(r, L::G_OUTLINE, c);
        }
        if let Some((c, geo)) = sh {
            put(r, L::G_SHADOW_COLOR, c);
            put(r, L::G_SHADOW_GEO, geo);
        }
        put(r, L::G_XF, &style.xf);
        r[L::G_OUTLINE_WIDTH] = (style.outline.map_or(0.0, |o| o.1) as f32).to_bits();
        r[L::G_RANGE] = (q.range as f32).to_bits();
        r[L::G_PASS] = pass;
        r[L::G_PAINT] = style.paint;
        r[L::G_OPACITY] = (style.opacity as f32).to_bits();
        Ok(())
    }

    fn emit_text(&mut self, scissor: [u32; 4], w: &mut FrameWriter) -> Result<(), LowerError> {
        let Lowerer {
            runs,
            n_runs,
            pages,
            glyph_count,
            ..
        } = self;
        let runs = &runs[..*n_runs];
        pages.clear();
        for r in runs {
            for q in &r.quads {
                if !pages.contains(&q.page) {
                    pages.push(q.page);
                }
            }
        }
        pages.sort_unstable();
        for pass in 0..3u32 {
            for &page in pages.iter() {
                let first = *glyph_count;
                for r in runs {
                    if pass == 1 && r.style.outline.is_none() {
                        continue;
                    }
                    let n = if pass == 0 { r.style.shadows.len() } else { 1 };
                    for s in 0..n {
                        let sh = if pass == 0 {
                            Some(&r.style.shadows[s])
                        } else {
                            None
                        };
                        for q in r.quads.iter().filter(|q| q.page == page) {
                            Self::write_glyph(w, glyph_count, q, &r.style, sh, pass)?;
                        }
                    }
                }
                if *glyph_count > first {
                    w.batch(
                        L::BATCH_TEXT,
                        page as u32,
                        first as u32,
                        (*glyph_count - first) as u32,
                        scissor,
                    )?;
                }
            }
        }
        Ok(())
    }

    fn push_items(
        &mut self,
        cmd: &AssetCommand<'_, '_>,
        handle: u32,
        pr: f64,
        w_px: f64,
        h_px: f64,
        w: &mut FrameWriter,
    ) -> Result<(), LowerError> {
        let scissor = scissor_of(cmd.clip.as_ref(), pr, w_px, h_px);
        let inv = invert(&cmd.transform);
        let (Some(scissor), Some(inv)) = (scissor, inv) else {
            return Ok(());
        };
        if cmd.list.items.is_empty() {
            return Ok(());
        }
        let prep = &self.resident.get(&cmd.asset.hash).expect("resident").prep;
        let base = prep.item_base(cmd.state);
        let axes = axis_params(cmd);
        let first = self.inst_count;
        for (i, item) in cmd.list.items.iter().enumerate() {
            let hd = (base + i) * L::ITEM_HEADER_U32;
            let (_, r) = w.instance()?;
            self.inst_count += 1;
            r[L::I_GRID] = prep.headers[hd + L::ITEM_GRID];
            r[L::I_PAINT] = prep.headers[hd + L::ITEM_PAINT];
            r[L::I_EFFECT] = prep.headers[hd + L::ITEM_EFFECT];
            r[L::I_PARTS] = prep.headers[hd + L::ITEM_PART_COUNT];
            put(r, L::I_QUAD, &item_quad(item, cmd, pr));
            put(r, L::I_INV, &inv);
            r[L::I_OPACITY] = (cmd.opacity as f32).to_bits();
            put(r, L::I_AXES, &axes);
            r[L::I_ASSET] = handle;
        }
        w.batch(
            L::BATCH_ITEMS,
            0,
            first as u32,
            (self.inst_count - first) as u32,
            scissor,
        )?;
        Ok(())
    }

    /// Uploads the dirty atlas rects through the sink.
    pub fn upload_pages(&mut self, sink: &mut dyn LowerSink) {
        for index in std::mem::take(&mut self.images.pending) {
            let t = &self.images.images[index];
            Self::send_image(t, sink);
        }
        for i in 0..self.atlas.page_count() {
            for r in self.atlas.take_dirty_page(i) {
                let px = self.atlas.page_pixels(i);
                self.scratch_rect.clear();
                for y in 0..r.h {
                    let from = ((r.y + y) * ATLAS_SIZE + r.x) * 4;
                    self.scratch_rect
                        .extend_from_slice(&px[from..from + r.w * 4]);
                }
                sink.atlas_rect(
                    [i as u32, r.x as u32, r.y as u32, r.w as u32, r.h as u32],
                    &self.scratch_rect,
                );
            }
        }
    }

    fn send_image(t: &crate::image_tex::ImageTex, sink: &mut dyn LowerSink) {
        sink.image_texture(t.id, t.width as u32, t.height as u32, mip_count(t.width, t.height));
        for (level, bytes) in t.levels.iter().enumerate() {
            sink.image_level(t.id, level as u32, bytes);
        }
    }

    /// Re-sends every resident asset block and every atlas page to a fresh sink (a new brick after a GPU device loss or a
    /// canvas recreation); the CPU mirrors here are the source, nothing is regenerated. The next frame must be lowered again.
    pub fn replay(&mut self, sink: &mut dyn LowerSink) {
        let mut blocks: Vec<&Resident> = self.resident.values().collect();
        blocks.sort_by_key(|r| r.handle);
        for r in blocks {
            sink.set_asset(&r.block);
        }
        for i in 0..self.atlas.page_count() {
            self.atlas.take_dirty_page(i);
            let px = self.atlas.page_pixels(i);
            sink.atlas_rect([i as u32, 0, 0, ATLAS_SIZE as u32, ATLAS_SIZE as u32], px);
        }
        self.images.pending.clear();
        for t in &self.images.images {
            Self::send_image(t, sink);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn command(
        &mut self,
        cmd: &DrawCommand<'_, '_>,
        pr: f64,
        w_px: f64,
        h_px: f64,
        w: &mut FrameWriter,
        sink: &mut dyn LowerSink,
        fonts: &dyn FontLookup,
        images: &HashMap<String, ImageData>,
    ) -> Result<(), LowerError> {
        if let DrawCommand::Image(c) = cmd {
            return self.emit_image(c, pr, w_px, h_px, w, images);
        }
        let (clip, transform) = match cmd {
            DrawCommand::Asset(c) => (c.clip.as_ref(), c.transform),
            DrawCommand::Text(c) => (c.clip.as_ref(), c.transform),
            DrawCommand::Image(_) => unreachable!("handled above"),
        };
        if let DrawCommand::Asset(c) = cmd {
            let handle = self.ensure_asset(c.asset, sink);
            self.push_items(c, handle, pr, w_px, h_px, w)?;
        }
        let (Some(scissor), Some(inv)) = (scissor_of(clip, pr, w_px, h_px), invert(&transform))
        else {
            return Ok(());
        };
        self.n_runs = 0;
        let has_budget = self.glyph_budget.is_some();
        let Lowerer {
            atlas,
            atlas_range,
            glyph_id,
            glyph_budget: _,
            glyph_left,
            deferred,
            runs,
            n_runs,
            scratch_paint,
            ..
        } = self;
        let mut budget = Some(*glyph_left).filter(|_| has_budget);
        match cmd {
            DrawCommand::Image(_) => unreachable!("handled above"),
            DrawCommand::Asset(c) => {
                for line in c.lines {
                    let slot = c.slot(line);
                    let font = fonts
                        .get(&slot.font.family, slot.font.weight)
                        .expect("font checked by the walk");
                    let ri = Self::next_run(runs, n_runs);
                    let run = &mut runs[ri];
                    let complete = glyph_quads(
                        atlas,
                        *atlas_range,
                        glyph_id,
                        &mut budget,
                        font,
                        line,
                        &c.transform,
                        pr,
                        &mut run.quads,
                    )?;
                    *deferred |= !complete;
                    Self::slot_style(scratch_paint, c, slot, &inv, w, &mut run.style)?;
                    if line.dim {
                        run.style.opacity *= crate::doc_types::STEPPER_DIM;
                    }
                }
            }
            DrawCommand::Text(c) => {
                let ri = Self::next_run(runs, n_runs);
                let run = &mut runs[ri];
                let complete = glyph_quads(
                    atlas,
                    *atlas_range,
                    glyph_id,
                    &mut budget,
                    c.font,
                    c.line,
                    &c.transform,
                    pr,
                    &mut run.quads,
                )?;
                *deferred |= !complete;
                Self::label_style(c, &inv, &mut run.style);
            }
        }
        if let Some(b) = budget {
            *glyph_left = b;
        }
        self.emit_text(scissor, w)
    }

    /// One textured quad of an `image` widget: `fit` and `anchor` give the quad and the visible part of the image, drawn by the
    /// text pipeline's pass 3 from the atlas page (sRGB decoded in the shader, tinted, with the widget opacity).
    fn emit_image(
        &mut self,
        c: &ImageCommand<'_>,
        pr: f64,
        w_px: f64,
        h_px: f64,
        w: &mut FrameWriter,
        images: &HashMap<String, ImageData>,
    ) -> Result<(), LowerError> {
        let (Some(scissor), Some(inv)) = (
            scissor_of(c.clip.as_ref(), pr, w_px, h_px),
            invert(&c.transform),
        ) else {
            return Ok(());
        };
        let Some(img) = images.get(c.file) else {
            return Ok(());
        };
        if img.width == 0 || img.height == 0 || c.rect.w <= 0.0 || c.rect.h <= 0.0 {
            return Ok(());
        }
        let Some(tex) = self.images.ensure(c.file, img) else {
            return Ok(());
        };
        let page = IMAGE_PAGE_BASE + tex.id;
        let (texel_u, texel_v) = (0.5 / tex.width as f64, 0.5 / tex.height as f64);
        let (iw, ih) = (img.width as f64, img.height as f64);
        let r = &c.rect;
        let (mut q, mut vis) = ([r.x, r.y, r.x + r.w, r.y + r.h], [0.0, 0.0, 1.0, 1.0]);
        match c.fit {
            ImageFit::Stretch => {}
            ImageFit::Contain => {
                let s = (r.w / iw).min(r.h / ih);
                let (qw, qh) = (iw * s, ih * s);
                let qx = r.x + (r.w - qw) * c.anchor[0];
                let qy = r.y + (r.h - qh) * c.anchor[1];
                q = [qx, qy, qx + qw, qy + qh];
            }
            ImageFit::Cover => {
                let s = (r.w / iw).max(r.h / ih);
                let (fw, fh) = (r.w / (iw * s), r.h / (ih * s));
                let (u0, v0) = ((1.0 - fw) * c.anchor[0], (1.0 - fh) * c.anchor[1]);
                vis = [u0, v0, u0 + fw, v0 + fh];
            }
        }
        let mut uv = vis;
        // Keep the bilinear taps of the edge texels inside the image.
        uv[0] = uv[0].max(texel_u);
        uv[1] = uv[1].max(texel_v);
        uv[2] = uv[2].min(1.0 - texel_u);
        uv[3] = uv[3].min(1.0 - texel_v);
        let p0 = apply(&c.transform, [q[0], q[1]]);
        let p1 = apply(&c.transform, [q[2], q[3]]);
        let mut quad = [p0[0], p0[1], p1[0], p1[1]];
        for k in 0..2 {
            if quad[k] > quad[k + 2] {
                quad.swap(k, k + 2);
                uv.swap(k, k + 2);
            }
        }
        let first = self.glyph_count;
        let (_, rec) = w.glyph()?;
        self.glyph_count += 1;
        put(rec, L::G_QUAD, &quad);
        put(rec, L::G_UV, &uv);
        let tint = linear_color(c.tint, 1.0);
        put(rec, L::G_FILL, &tint);
        put(rec, L::G_XF, &inv);
        rec[L::G_RANGE] = 1.0f32.to_bits();
        rec[L::G_PASS] = 3;
        rec[L::G_PAINT] = NO_PAINT;
        rec[L::G_OPACITY] = (c.opacity as f32).to_bits();
        w.batch(
            L::BATCH_TEXT,
            page,
            first as u32,
            1,
            scissor,
        )?;
        Ok(())
    }

    fn slot_style(
        scratch_paint: &mut [f32],
        cmd: &AssetCommand<'_, '_>,
        slot: &TextSlotDef,
        inv: &Affine2,
        w: &mut FrameWriter,
        style: &mut TextStyle,
    ) -> Result<(), LowerError> {
        let t = cmd.transform;
        let m = &cmd.mapping;
        let [bx0, by0] = slot.bx.min;
        let [bx1, by1] = slot.bx.max;
        let ms = m.scale_at([(bx0 + bx1) / 2.0, (by0 + by1) / 2.0]);
        let s = ms * (t[0] * t[3] - t[1] * t[2]).abs().sqrt();
        style.shadows.clear();
        for e in &slot.effects {
            match e {
                Effect::DropShadow {
                    offset,
                    blur,
                    spread,
                    color,
                    opacity,
                } => {
                    let (dx, dy) = (offset[0] * ms, -offset[1] * ms);
                    let off = [t[0] * dx + t[2] * dy, t[1] * dx + t[3] * dy];
                    style.shadows.push((
                        linear_color(color, *opacity),
                        [off[0], off[1], blur * s, spread * s],
                    ));
                }
                Effect::Glow {
                    radius,
                    color,
                    opacity,
                } => {
                    style.shadows.push((
                        linear_color(color, *opacity),
                        [0.0, 0.0, radius * s, (radius * s) / 2.0],
                    ));
                }
                _ => {}
            }
        }
        let q0 = m.to_px([bx0, by0]);
        let q1 = m.to_px([bx1, by1]);
        let sx = if bx1 > bx0 {
            (q1[0] - q0[0]) / (bx1 - bx0)
        } else {
            ms
        };
        let sy = if by1 > by0 {
            (q1[1] - q0[1]) / (by1 - by0)
        } else {
            -ms
        };
        let to_art: Affine2 = [
            1.0 / sx,
            0.0,
            0.0,
            1.0 / sy,
            bx0 - q0[0] / sx,
            by0 - q0[1] / sy,
        ];
        let (fill, paint) = fill_of(scratch_paint, &slot.fill, w)?;
        style.fill = fill;
        style.paint = paint;
        style.xf = compose_affine(to_art, *inv);
        style.outline = slot
            .outline
            .as_ref()
            .map(|o| (linear_color(&o.color, o.opacity), o.width * s));
        style.opacity = cmd.opacity;
        Ok(())
    }

    fn label_style(cmd: &TextCommand<'_, '_>, inv: &Affine2, style: &mut TextStyle) {
        let t = cmd.transform;
        let ts = (t[0] * t[3] - t[1] * t[2]).abs().sqrt();
        style.shadows.clear();
        if let Some(sh) = &cmd.shadow {
            let off = [
                t[0] * sh.offset[0] + t[2] * sh.offset[1],
                t[1] * sh.offset[0] + t[3] * sh.offset[1],
            ];
            style.shadows.push((
                linear_color(sh.color, sh.opacity),
                [off[0], off[1], sh.blur * ts, 0.0],
            ));
        }
        style.fill = linear_color(cmd.fill_color, 1.0);
        style.paint = NO_PAINT;
        style.xf = *inv;
        style.outline = cmd
            .outline
            .map(|(width, color)| (linear_color(color, 1.0), width * ts));
        style.opacity = cmd.opacity;
    }

    /// Lowers the screen into the writer (already begun with the viewport) and uploads the new assets and atlas rects.
    pub fn lower(
        &mut self,
        input: &DrawListInput<'_>,
        scratch: &mut DrawScratch,
        view: &Viewport,
        w: &mut FrameWriter,
        sink: &mut dyn LowerSink,
    ) -> Result<(), LowerError> {
        let pr = view.pixel_ratio;
        let w_px = (view.width * pr).round().max(1.0);
        let h_px = (view.height * pr).round().max(1.0);
        self.inst_count = 0;
        self.glyph_count = 0;
        self.glyph_left = self.glyph_budget.unwrap_or(0);
        let fonts = input.fonts;
        let images = input.images;
        for_each_command(input, scratch, &mut |cmd| {
            self.command(cmd, pr, w_px, h_px, w, sink, fonts, images)
        })?;
        self.upload_pages(sink);
        Ok(())
    }
}
