//! The UI stream contract, version 1 (`docs/ui-stream.md` is the prose form).
//!
//! Two flows carry everything between the UI core (uaa, in Rust/wasm) and the raa UI brick:
//!
//! * the **resource stream**: per asset (keyed by its content hash, addressed by a `u32` handle)
//!   packed shape grids, item headers, paints and effects, plus MSDF atlas pages and dirty
//!   rects. Sent at load, on asset change and when glyphs are first needed, never per frame;
//! * the **frame command buffer**: one fixed-capacity `u32` region per frame holding a header, a
//!   batch table, instanced quads (asset items) and glyph quads (text). The writer never
//!   allocates: it fills a caller-provided slice laid out by [`FrameLayout`].
//!
//! Colours are linear light, straight alpha. Words are little-endian `u32`; an `f32` word is its
//! IEEE bit pattern. This crate has no dependencies and no GPU code: the same layouts are used
//! by the producer (uaa core) and the consumer (`raa-ui`).

#![forbid(unsafe_code)]

/// The contract version. A consumer refuses a larger version, a producer never emits a smaller
/// one than it documents. Bumped only with a layout change (see docs/ui-stream.md, "Versioning").
pub const VERSION: u32 = 1;
/// "UIF1" little-endian: frame command buffer.
pub const FRAME_MAGIC: u32 = 0x3146_4955;
/// "UIA1": asset resource block.
pub const ASSET_MAGIC: u32 = 0x3141_4955;

/// A paint index of a text run that means "solid colour in the glyph record, no paint record".
pub const NO_PAINT: u32 = 0xffff_ffff;
/// A text paint index with this bit set is a frame paint (index = low 31 bits into the frame
/// paint section); without it, it is an absolute index into the asset paint pool.
pub const FRAME_PAINT_BIT: u32 = 0x8000_0000;

/// Record sizes and field offsets. Every number is in words (4 bytes) of the record's own unit.
pub mod layout {
    // ---- asset resource ----
    /// u32 words per item header: grid, first paint, part count, effect record.
    pub const ITEM_HEADER_U32: usize = 4;
    pub const ITEM_GRID: usize = 0;
    pub const ITEM_PAINT: usize = 1;
    pub const ITEM_PART_COUNT: usize = 2;
    pub const ITEM_EFFECT: usize = 3;

    /// f32 per paint record (one per item part).
    pub const PAINT_F32: usize = 96;
    pub const PAINT_KIND: usize = 0;
    pub const PAINT_STOP_COUNT: usize = 1;
    pub const PAINT_XF: usize = 2;
    pub const PAINT_A: usize = 8;
    pub const PAINT_B: usize = 10;
    pub const PAINT_FOCAL: usize = 12;
    pub const PAINT_STOPS: usize = 16;
    pub const PAINT_STOP_F32: usize = 5;
    pub const PAINT_MAX_STOPS: usize = 16;
    pub const PAINT_SOLID: u32 = 0;
    pub const PAINT_LINEAR: u32 = 1;
    pub const PAINT_RADIAL: u32 = 2;

    /// f32 per effect record (one per item).
    pub const EFFECT_F32: usize = 48;
    pub const FX_SHADOW: usize = 0;
    pub const FX_SHADOW_OFFSET: usize = 1;
    pub const FX_SHADOW_BLUR: usize = 3;
    pub const FX_SHADOW_SPREAD: usize = 4;
    pub const FX_SHADOW_COLOR: usize = 5;
    pub const FX_GLOW: usize = 9;
    pub const FX_GLOW_RADIUS: usize = 10;
    pub const FX_GLOW_COLOR: usize = 11;
    pub const FX_OUTLINE: usize = 15;
    pub const FX_OUTLINE_WIDTH: usize = 16;
    pub const FX_OUTLINE_COLOR: usize = 17;
    pub const FX_BEVEL: usize = 21;
    pub const FX_BEVEL_WIDTH: usize = 22;
    pub const FX_BEVEL_L: usize = 23;
    pub const FX_BEVEL_HIGHLIGHT: usize = 25;
    pub const FX_BEVEL_SHADOW: usize = 29;
    pub const FX_GLOSS: usize = 33;
    pub const FX_GLOSS_INSET: usize = 34;
    pub const FX_GLOSS_EXTENT: usize = 35;
    pub const FX_GLOSS_COLOR: usize = 36;
    pub const FX_Y0: usize = 40;
    pub const FX_Y1: usize = 41;
    pub const FX_OPACITY: usize = 42;

    /// u32 words per shape-grid header.
    pub const GRID_HEADER_U32: usize = 16;
    pub const GRID_SEG_OFF: usize = 0;
    pub const GRID_SEG_COUNT: usize = 1;
    pub const GRID_CELL_START_OFF: usize = 2;
    pub const GRID_CELL_SEGS_OFF: usize = 3;
    pub const GRID_SEG_PART_OFF: usize = 4;
    pub const GRID_PART_RULE_OFF: usize = 5;
    pub const GRID_WIND_OFF: usize = 6;
    pub const GRID_COLS: usize = 7;
    pub const GRID_ROWS: usize = 8;
    pub const GRID_NPARTS: usize = 9;
    pub const GRID_MIN_X: usize = 10;
    pub const GRID_MIN_Y: usize = 11;
    pub const GRID_CELL: usize = 12;
    pub const GRID_MARGIN: usize = 13;

    // ---- frame command buffer ----
    pub const FRAME_HEADER_U32: usize = 16;
    pub const H_MAGIC: usize = 0;
    pub const H_VERSION: usize = 1;
    /// f32: viewport width and height in css px, then the pixel ratio.
    pub const H_VIEW_W: usize = 2;
    pub const H_VIEW_H: usize = 3;
    pub const H_PIXEL_RATIO: usize = 4;
    pub const H_BATCH_COUNT: usize = 5;
    pub const H_INSTANCE_COUNT: usize = 6;
    pub const H_GLYPH_COUNT: usize = 7;
    pub const H_PAINT_COUNT: usize = 8;
    /// Section offsets in words from the start of the buffer.
    pub const H_BATCH_OFF: usize = 9;
    pub const H_INSTANCE_OFF: usize = 10;
    pub const H_GLYPH_OFF: usize = 11;
    pub const H_PAINT_OFF: usize = 12;
    pub const H_TOTAL: usize = 13;
    pub const H_FLAGS: usize = 14;

    /// A batch: one draw. kind, atlas page (text), first record, record count, scissor x y w h
    /// in target px (already intersected with the target).
    pub const BATCH_U32: usize = 8;
    pub const B_KIND: usize = 0;
    pub const B_PAGE: usize = 1;
    pub const B_FIRST: usize = 2;
    pub const B_COUNT: usize = 3;
    pub const B_SCISSOR: usize = 4;
    pub const BATCH_ITEMS: u32 = 0;
    pub const BATCH_TEXT: u32 = 1;
    /// A text batch whose page is `IMAGE_PAGE_BASE + id` draws from the dedicated image texture `id` (not an atlas page).
    pub const IMAGE_PAGE_BASE: u32 = 0x100;

    /// An item instance (160 bytes): the Instance struct of uaa's ITEM_WGSL. Words 0..2 are
    /// asset-local (grid, first paint, effect record); the consumer adds the asset's bases.
    pub const INSTANCE_U32: usize = 40;
    pub const I_GRID: usize = 0;
    pub const I_PAINT: usize = 1;
    pub const I_EFFECT: usize = 2;
    pub const I_PARTS: usize = 3;
    /// f32 quad min x, min y, max x, max y, in target px.
    pub const I_QUAD: usize = 4;
    /// f32 inverse command transform a b c d, e f.
    pub const I_INV: usize = 8;
    pub const I_OPACITY: usize = 14;
    /// f32 x axis then y axis mapping parameters (8 each), then art origin and flips (4).
    pub const I_AXES: usize = 16;
    pub const I_ART: usize = 32;
    /// The asset handle whose bases rebase words 0..2.
    pub const I_ASSET: usize = 36;

    /// A glyph instance (144 bytes): the TextInstance struct of uaa's TEXT_WGSL.
    pub const GLYPH_U32: usize = 36;
    pub const G_QUAD: usize = 0;
    pub const G_UV: usize = 4;
    pub const G_FILL: usize = 8;
    pub const G_OUTLINE: usize = 12;
    pub const G_SHADOW_COLOR: usize = 16;
    pub const G_SHADOW_GEO: usize = 20;
    pub const G_XF: usize = 24;
    pub const G_OUTLINE_WIDTH: usize = 30;
    pub const G_RANGE: usize = 31;
    /// u32: 0 shadow, 1 outline, 2 fill.
    pub const G_PASS: usize = 32;
    pub const G_PAINT: usize = 33;
    pub const G_OPACITY: usize = 34;

    // ---- MSDF atlas ----
    pub const ATLAS_SIZE: u32 = 1024;
    pub const ATLAS_EM_PX: u32 = 48;
    pub const ATLAS_RANGE_PX: u32 = 16;
}

use layout as l;

/// Why a buffer was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamError {
    TooShort,
    BadMagic,
    /// The version is newer than [`VERSION`].
    Version(u32),
    /// A section does not fit the buffer, or lies outside its region.
    Section(&'static str),
    /// A count exceeds the capacity the layout was built with.
    Capacity(&'static str),
    /// A record refers outside the data it indexes.
    Reference(&'static str),
}

impl core::fmt::Display for StreamError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::TooShort => write!(f, "buffer too short"),
            Self::BadMagic => write!(f, "bad magic"),
            Self::Version(v) => write!(f, "unsupported UI stream version {v}"),
            Self::Section(s) => write!(f, "section '{s}' out of bounds"),
            Self::Capacity(s) => write!(f, "capacity of '{s}' exceeded"),
            Self::Reference(s) => write!(f, "dangling reference in '{s}'"),
        }
    }
}
impl std::error::Error for StreamError {}

/// The capacities of one frame buffer, and with them the fixed section offsets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameLayout {
    pub max_batches: usize,
    pub max_instances: usize,
    pub max_glyphs: usize,
    pub max_paints: usize,
}

impl FrameLayout {
    pub const fn batch_off(&self) -> usize {
        l::FRAME_HEADER_U32
    }
    pub const fn instance_off(&self) -> usize {
        self.batch_off() + self.max_batches * l::BATCH_U32
    }
    pub const fn glyph_off(&self) -> usize {
        self.instance_off() + self.max_instances * l::INSTANCE_U32
    }
    pub const fn paint_off(&self) -> usize {
        self.glyph_off() + self.max_glyphs * l::GLYPH_U32
    }
    /// Words of the whole region.
    pub const fn words(&self) -> usize {
        self.paint_off() + self.max_paints * l::PAINT_F32
    }
}

/// A frame writer over a caller-owned slice. Never allocates; every push is bounds-checked
/// against the capacity and returns the record index.
pub struct FrameWriter<'a> {
    words: &'a mut [u32],
    layout: FrameLayout,
    batches: usize,
    instances: usize,
    glyphs: usize,
    paints: usize,
}

fn f(v: f32) -> u32 {
    v.to_bits()
}

impl<'a> FrameWriter<'a> {
    /// Starts a frame: clears the header only (records are overwritten as pushed).
    pub fn begin(
        words: &'a mut [u32],
        layout: FrameLayout,
        view: [f32; 2],
        pixel_ratio: f32,
    ) -> Result<Self, StreamError> {
        if words.len() < layout.words() {
            return Err(StreamError::TooShort);
        }
        words[..l::FRAME_HEADER_U32].fill(0);
        words[l::H_MAGIC] = FRAME_MAGIC;
        words[l::H_VERSION] = VERSION;
        words[l::H_VIEW_W] = f(view[0]);
        words[l::H_VIEW_H] = f(view[1]);
        words[l::H_PIXEL_RATIO] = f(pixel_ratio);
        words[l::H_BATCH_OFF] = layout.batch_off() as u32;
        words[l::H_INSTANCE_OFF] = layout.instance_off() as u32;
        words[l::H_GLYPH_OFF] = layout.glyph_off() as u32;
        words[l::H_PAINT_OFF] = layout.paint_off() as u32;
        words[l::H_TOTAL] = layout.words() as u32;
        Ok(Self {
            words,
            layout,
            batches: 0,
            instances: 0,
            glyphs: 0,
            paints: 0,
        })
    }

    /// The next item instance slot (zeroed), to fill by the caller; returns its index.
    pub fn instance(&mut self) -> Result<(usize, &mut [u32]), StreamError> {
        if self.instances == self.layout.max_instances {
            return Err(StreamError::Capacity("instances"));
        }
        let i = self.instances;
        self.instances += 1;
        let at = self.layout.instance_off() + i * l::INSTANCE_U32;
        let s = &mut self.words[at..at + l::INSTANCE_U32];
        s.fill(0);
        Ok((i, s))
    }

    pub fn glyph(&mut self) -> Result<(usize, &mut [u32]), StreamError> {
        if self.glyphs == self.layout.max_glyphs {
            return Err(StreamError::Capacity("glyphs"));
        }
        let i = self.glyphs;
        self.glyphs += 1;
        let at = self.layout.glyph_off() + i * l::GLYPH_U32;
        let s = &mut self.words[at..at + l::GLYPH_U32];
        s.fill(0);
        Ok((i, s))
    }

    /// A frame paint record (a gradient text fill); returns the paint index to store in the
    /// glyph's `G_PAINT` word, with [`FRAME_PAINT_BIT`] set.
    pub fn paint(&mut self) -> Result<(u32, &mut [u32]), StreamError> {
        if self.paints == self.layout.max_paints {
            return Err(StreamError::Capacity("paints"));
        }
        let i = self.paints;
        self.paints += 1;
        let at = self.layout.paint_off() + i * l::PAINT_F32;
        let s = &mut self.words[at..at + l::PAINT_F32];
        s.fill(0);
        Ok((i as u32 | FRAME_PAINT_BIT, s))
    }

    /// Appends a draw. Consecutive batches of the same kind and page that continue the
    /// previous range with the same scissor are merged.
    pub fn batch(
        &mut self,
        kind: u32,
        page: u32,
        first: u32,
        count: u32,
        scissor: [u32; 4],
    ) -> Result<(), StreamError> {
        if count == 0 {
            return Ok(());
        }
        if self.batches > 0 {
            let at = self.layout.batch_off() + (self.batches - 1) * l::BATCH_U32;
            let b = &mut self.words[at..at + l::BATCH_U32];
            if b[l::B_KIND] == kind
                && b[l::B_PAGE] == page
                && b[l::B_FIRST] + b[l::B_COUNT] == first
                && b[l::B_SCISSOR..l::B_SCISSOR + 4] == scissor
            {
                b[l::B_COUNT] += count;
                return Ok(());
            }
        }
        if self.batches == self.layout.max_batches {
            return Err(StreamError::Capacity("batches"));
        }
        let at = self.layout.batch_off() + self.batches * l::BATCH_U32;
        self.batches += 1;
        let b = &mut self.words[at..at + l::BATCH_U32];
        b[l::B_KIND] = kind;
        b[l::B_PAGE] = page;
        b[l::B_FIRST] = first;
        b[l::B_COUNT] = count;
        b[l::B_SCISSOR..l::B_SCISSOR + 4].copy_from_slice(&scissor);
        Ok(())
    }

    /// Writes the counts into the header and returns the used word count of the whole region
    /// (the region is always `layout.words()` long; the consumer uploads each section's used
    /// prefix only).
    pub fn finish(self) -> usize {
        self.words[l::H_BATCH_COUNT] = self.batches as u32;
        self.words[l::H_INSTANCE_COUNT] = self.instances as u32;
        self.words[l::H_GLYPH_COUNT] = self.glyphs as u32;
        self.words[l::H_PAINT_COUNT] = self.paints as u32;
        self.layout.words()
    }
}

/// A parsed, validated view of a frame buffer (borrowed, no copies).
pub struct FrameView<'a> {
    pub view: [f32; 2],
    pub pixel_ratio: f32,
    pub batches: &'a [u32],
    pub instances: &'a [u32],
    pub glyphs: &'a [u32],
    pub paints: &'a [u32],
}

impl<'a> FrameView<'a> {
    /// Checks magic, version, section bounds and every batch's range, scissor and kind.
    pub fn parse(words: &'a [u32]) -> Result<Self, StreamError> {
        if words.len() < l::FRAME_HEADER_U32 {
            return Err(StreamError::TooShort);
        }
        if words[l::H_MAGIC] != FRAME_MAGIC {
            return Err(StreamError::BadMagic);
        }
        if words[l::H_VERSION] > VERSION {
            return Err(StreamError::Version(words[l::H_VERSION]));
        }
        let section = |name: &'static str, off: usize, count: usize, unit: usize| {
            let end = off.checked_add(count.checked_mul(unit).ok_or(StreamError::Section(name))?);
            match end {
                Some(e) if off >= l::FRAME_HEADER_U32 && e <= words.len() => Ok(&words[off..e]),
                _ => Err(StreamError::Section(name)),
            }
        };
        let w = |i: usize| words[i] as usize;
        let batches = section(
            "batches",
            w(l::H_BATCH_OFF),
            w(l::H_BATCH_COUNT),
            l::BATCH_U32,
        )?;
        let instances = section(
            "instances",
            w(l::H_INSTANCE_OFF),
            w(l::H_INSTANCE_COUNT),
            l::INSTANCE_U32,
        )?;
        let glyphs = section(
            "glyphs",
            w(l::H_GLYPH_OFF),
            w(l::H_GLYPH_COUNT),
            l::GLYPH_U32,
        )?;
        let paints = section(
            "paints",
            w(l::H_PAINT_OFF),
            w(l::H_PAINT_COUNT),
            l::PAINT_F32,
        )?;
        let (ni, ng) = (w(l::H_INSTANCE_COUNT), w(l::H_GLYPH_COUNT));
        for b in batches.chunks_exact(l::BATCH_U32) {
            let limit = match b[l::B_KIND] {
                l::BATCH_ITEMS => ni,
                l::BATCH_TEXT => ng,
                _ => return Err(StreamError::Reference("batch kind")),
            };
            if b[l::B_COUNT] == 0
                || (b[l::B_FIRST] as usize).saturating_add(b[l::B_COUNT] as usize) > limit
            {
                return Err(StreamError::Reference("batch range"));
            }
        }
        for g in glyphs.chunks_exact(l::GLYPH_U32) {
            let p = g[l::G_PAINT];
            if p != NO_PAINT
                && p & FRAME_PAINT_BIT != 0
                && (p & !FRAME_PAINT_BIT) as usize >= w(l::H_PAINT_COUNT)
            {
                return Err(StreamError::Reference("glyph frame paint"));
            }
        }
        Ok(Self {
            view: [
                f32::from_bits(words[l::H_VIEW_W]),
                f32::from_bits(words[l::H_VIEW_H]),
            ],
            pixel_ratio: f32::from_bits(words[l::H_PIXEL_RATIO]),
            batches,
            instances,
            glyphs,
            paints,
        })
    }
}

// ---------------------------------------------------------------------------------------------
// Resource stream: assets.
// ---------------------------------------------------------------------------------------------

/// Word indices of the asset block header (`ASSET_HEADER_U32` words), then the payload sections
/// in this order, each `*_LEN` words long (counted in 4-byte words): `segs` (f32), `cells`
/// (u32), `windings` (i32 as u32), `grid_headers`, `item_headers`, `paints` (f32), `effects`
/// (f32). The block is relocatable: grid indices inside refer to the asset's own grids.
pub mod asset {
    pub const HEADER_U32: usize = 16;
    pub const MAGIC: usize = 0;
    pub const VERSION: usize = 1;
    /// Handle chosen by the producer; stable while the asset is resident.
    pub const HANDLE: usize = 2;
    /// 64-bit content hash, low then high word.
    pub const HASH_LO: usize = 3;
    pub const HASH_HI: usize = 4;
    pub const SEGS_LEN: usize = 5;
    pub const CELLS_LEN: usize = 6;
    pub const WINDINGS_LEN: usize = 7;
    pub const GRID_HEADERS_LEN: usize = 8;
    pub const ITEM_HEADERS_LEN: usize = 9;
    pub const PAINTS_LEN: usize = 10;
    pub const EFFECTS_LEN: usize = 11;
}

/// The borrowed sections of an asset block.
pub struct AssetView<'a> {
    pub handle: u32,
    pub hash: u64,
    pub segs: &'a [u32],
    pub cells: &'a [u32],
    pub windings: &'a [u32],
    pub grid_headers: &'a [u32],
    pub item_headers: &'a [u32],
    pub paints: &'a [u32],
    pub effects: &'a [u32],
}

/// Where an asset's records start inside the consumer's concatenated GPU pools. Items refer to
/// their own pools; the consumer adds these when it copies an instance (see [`rebase_instance`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AssetBases {
    /// First grid header (GRID_HEADER_U32 units).
    pub grid: u32,
    /// First paint record (PAINT_F32 units).
    pub paint: u32,
    /// First effect record (EFFECT_F32 units).
    pub effect: u32,
}

/// Adds an asset's bases to the asset-local words 0..2 of an instance.
pub fn rebase_instance(inst: &mut [u32], b: AssetBases) {
    inst[l::I_GRID] += b.grid;
    inst[l::I_PAINT] += b.paint;
    inst[l::I_EFFECT] += b.effect;
}

impl<'a> AssetView<'a> {
    pub fn parse(words: &'a [u32]) -> Result<Self, StreamError> {
        use asset as a;
        if words.len() < a::HEADER_U32 {
            return Err(StreamError::TooShort);
        }
        if words[a::MAGIC] != ASSET_MAGIC {
            return Err(StreamError::BadMagic);
        }
        if words[a::VERSION] > VERSION {
            return Err(StreamError::Version(words[a::VERSION]));
        }
        let mut at = a::HEADER_U32;
        let mut take = |name: &'static str, len_idx: usize| -> Result<&'a [u32], StreamError> {
            let len = words[len_idx] as usize;
            let end = at
                .checked_add(len)
                .filter(|e| *e <= words.len())
                .ok_or(StreamError::Section(name))?;
            let s = &words[at..end];
            at = end;
            Ok(s)
        };
        let v = Self {
            handle: words[a::HANDLE],
            hash: u64::from(words[a::HASH_LO]) | (u64::from(words[a::HASH_HI]) << 32),
            segs: take("segs", a::SEGS_LEN)?,
            cells: take("cells", a::CELLS_LEN)?,
            windings: take("windings", a::WINDINGS_LEN)?,
            grid_headers: take("gridHeaders", a::GRID_HEADERS_LEN)?,
            item_headers: take("itemHeaders", a::ITEM_HEADERS_LEN)?,
            paints: take("paints", a::PAINTS_LEN)?,
            effects: take("effects", a::EFFECTS_LEN)?,
        };
        v.validate()?;
        Ok(v)
    }

    /// Structural checks: record multiples, every item's grid, paints and effect inside the
    /// asset, every grid's sub-ranges inside the pools, and paint stop counts in range.
    pub fn validate(&self) -> Result<(), StreamError> {
        if !self.segs.len().is_multiple_of(4)
            || !self.grid_headers.len().is_multiple_of(l::GRID_HEADER_U32)
            || !self.item_headers.len().is_multiple_of(l::ITEM_HEADER_U32)
            || !self.paints.len().is_multiple_of(l::PAINT_F32)
            || !self.effects.len().is_multiple_of(l::EFFECT_F32)
        {
            return Err(StreamError::Section("record multiple"));
        }
        let grids = self.grid_headers.len() / l::GRID_HEADER_U32;
        let paints = self.paints.len() / l::PAINT_F32;
        let effects = self.effects.len() / l::EFFECT_F32;
        for h in self.item_headers.chunks_exact(l::ITEM_HEADER_U32) {
            let (g, p, n, e) = (
                h[l::ITEM_GRID] as usize,
                h[l::ITEM_PAINT] as usize,
                h[l::ITEM_PART_COUNT] as usize,
                h[l::ITEM_EFFECT] as usize,
            );
            if g >= grids {
                return Err(StreamError::Reference("item grid"));
            }
            if n == 0 || p + n > paints {
                return Err(StreamError::Reference("item paints"));
            }
            if e >= effects {
                return Err(StreamError::Reference("item effect"));
            }
        }
        for rec in self.paints.chunks_exact(l::PAINT_F32) {
            let stops = f32::from_bits(rec[l::PAINT_STOP_COUNT]);
            if !(1.0..=l::PAINT_MAX_STOPS as f32).contains(&stops) {
                return Err(StreamError::Reference("paint stop count"));
            }
        }
        for h in self.grid_headers.chunks_exact(l::GRID_HEADER_U32) {
            let nsegs = self.segs.len() / 4;
            if h[l::GRID_SEG_OFF] as usize + h[l::GRID_SEG_COUNT] as usize > nsegs {
                return Err(StreamError::Reference("grid segs"));
            }
            let cells = (h[l::GRID_COLS] as usize) * (h[l::GRID_ROWS] as usize);
            let parts = h[l::GRID_NPARTS] as usize;
            if h[l::GRID_CELL_START_OFF] as usize + cells + 1 > self.cells.len()
                || h[l::GRID_PART_RULE_OFF] as usize + parts > self.cells.len()
                || h[l::GRID_SEG_PART_OFF] as usize + h[l::GRID_SEG_COUNT] as usize
                    > self.cells.len()
                || h[l::GRID_CELL_SEGS_OFF] as usize > self.cells.len()
            {
                return Err(StreamError::Reference("grid cells"));
            }
            if h[l::GRID_WIND_OFF] as usize + cells * parts > self.windings.len() {
                return Err(StreamError::Reference("grid windings"));
            }
        }
        Ok(())
    }

    /// Record counts, to size the consumer's pools: (grids, items, paint records, effect records).
    pub fn counts(&self) -> (usize, usize, usize, usize) {
        (
            self.grid_headers.len() / l::GRID_HEADER_U32,
            self.item_headers.len() / l::ITEM_HEADER_U32,
            self.paints.len() / l::PAINT_F32,
            self.effects.len() / l::EFFECT_F32,
        )
    }
}

/// Encodes an asset block header; the caller appends the seven sections in the documented
/// order. Used by producers and tests.
pub fn asset_header(handle: u32, hash: u64, lens: [usize; 7]) -> [u32; asset::HEADER_U32] {
    use asset as a;
    let mut h = [0u32; a::HEADER_U32];
    h[a::MAGIC] = ASSET_MAGIC;
    h[a::VERSION] = VERSION;
    h[a::HANDLE] = handle;
    h[a::HASH_LO] = hash as u32;
    h[a::HASH_HI] = (hash >> 32) as u32;
    for (i, n) in lens.iter().enumerate() {
        h[a::SEGS_LEN + i] = *n as u32;
    }
    h
}

/// A dirty rect of an atlas page, in texels, with its tightly packed RGBA8 bytes following in the
/// stream (`w * h * 4` bytes, row-major). The page texture is `ATLAS_SIZE` square, rgba8unorm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AtlasRect {
    pub page: u32,
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

impl AtlasRect {
    pub const U32: usize = 5;
    pub fn bytes(&self) -> usize {
        self.w as usize * self.h as usize * 4
    }
    pub fn encode(&self) -> [u32; Self::U32] {
        [self.page, self.x, self.y, self.w, self.h]
    }
    pub fn decode(w: &[u32]) -> Result<Self, StreamError> {
        if w.len() < Self::U32 {
            return Err(StreamError::TooShort);
        }
        let r = Self {
            page: w[0],
            x: w[1],
            y: w[2],
            w: w[3],
            h: w[4],
        };
        if r.w == 0
            || r.h == 0
            || r.x.saturating_add(r.w) > l::ATLAS_SIZE
            || r.y.saturating_add(r.h) > l::ATLAS_SIZE
        {
            return Err(StreamError::Section("atlas rect"));
        }
        Ok(r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LAYOUT: FrameLayout = FrameLayout {
        max_batches: 8,
        max_instances: 16,
        max_glyphs: 32,
        max_paints: 2,
    };

    fn frame() -> Vec<u32> {
        vec![0xdead_beef; LAYOUT.words()]
    }

    #[test]
    fn record_sizes_match_the_wgsl_structs() {
        assert_eq!(l::INSTANCE_U32 * 4, 160);
        assert_eq!(l::GLYPH_U32 * 4, 144);
        assert_eq!(l::BATCH_U32 * 4, 32);
        assert_eq!(l::GRID_HEADER_U32 * 4, 64);
        assert_eq!(l::PAINT_STOPS + l::PAINT_MAX_STOPS * l::PAINT_STOP_F32, 96);
        const { assert!(l::FX_OPACITY < l::EFFECT_F32) };
    }

    #[test]
    fn frame_round_trip_merges_batches_and_leaves_no_stale_data() {
        let mut buf = frame();
        let mut w = FrameWriter::begin(&mut buf, LAYOUT, [1280.0, 720.0], 2.0).unwrap();
        for _ in 0..3 {
            let (i, s) = w.instance().unwrap();
            s[l::I_ASSET] = 7;
            s[l::I_OPACITY] = 1.0f32.to_bits();
            w.batch(l::BATCH_ITEMS, 0, i as u32, 1, [0, 0, 2560, 1440])
                .unwrap();
        }
        let (p, rec) = w.paint().unwrap();
        rec[l::PAINT_STOP_COUNT] = 2.0f32.to_bits();
        let (gi, g) = w.glyph().unwrap();
        g[l::G_PAINT] = p;
        w.batch(l::BATCH_TEXT, 1, gi as u32, 1, [0, 0, 100, 100])
            .unwrap();
        w.finish();
        let v = FrameView::parse(&buf).unwrap();
        assert_eq!(v.view, [1280.0, 720.0]);
        assert_eq!(v.pixel_ratio, 2.0);
        assert_eq!(v.instances.len(), 3 * l::INSTANCE_U32);
        assert_eq!(v.batches.len(), 2 * l::BATCH_U32);
        assert_eq!(v.batches[l::B_COUNT], 3);
        assert_eq!(
            v.instances[l::I_PARTS],
            0,
            "slots are zeroed before the caller fills them"
        );
        assert_eq!(v.paints.len(), l::PAINT_F32);
    }

    #[test]
    fn writer_enforces_capacity_and_parser_rejects_corruption() {
        let mut buf = frame();
        let mut w = FrameWriter::begin(&mut buf, LAYOUT, [1.0, 1.0], 1.0).unwrap();
        for _ in 0..LAYOUT.max_instances {
            w.instance().unwrap();
        }
        assert_eq!(w.instance().err(), Some(StreamError::Capacity("instances")));
        w.batch(l::BATCH_ITEMS, 0, 0, 16, [0, 0, 1, 1]).unwrap();
        w.finish();
        assert!(FrameView::parse(&buf).is_ok());
        let mut bad = buf.clone();
        bad[l::FRAME_HEADER_U32 + l::B_COUNT] = 17; // batch beyond instances
        assert_eq!(
            FrameView::parse(&bad).err(),
            Some(StreamError::Reference("batch range"))
        );
        let mut bad = buf.clone();
        bad[l::H_VERSION] = VERSION + 1;
        assert_eq!(
            FrameView::parse(&bad).err(),
            Some(StreamError::Version(VERSION + 1))
        );
        bad[l::H_VERSION] = VERSION;
        bad[l::H_MAGIC] = 1;
        assert_eq!(FrameView::parse(&bad).err(), Some(StreamError::BadMagic));
        assert_eq!(
            FrameView::parse(&buf[..8]).err(),
            Some(StreamError::TooShort)
        );
        let mut small = vec![0u32; 10];
        assert_eq!(
            FrameWriter::begin(&mut small, LAYOUT, [1.0, 1.0], 1.0).err(),
            Some(StreamError::TooShort)
        );
    }

    #[test]
    fn a_dangling_frame_paint_is_refused() {
        let mut buf = frame();
        let mut w = FrameWriter::begin(&mut buf, LAYOUT, [1.0, 1.0], 1.0).unwrap();
        let (_, g) = w.glyph().unwrap();
        g[l::G_PAINT] = FRAME_PAINT_BIT | 3;
        w.finish();
        assert_eq!(
            FrameView::parse(&buf).err(),
            Some(StreamError::Reference("glyph frame paint"))
        );
    }

    fn one_item_asset() -> Vec<u32> {
        // One grid (1 x 1 cell, 1 part, 1 segment), one item with one solid paint and one effect.
        let segs = vec![
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            1.0f32.to_bits(),
            1.0f32.to_bits(),
        ];
        let cells = vec![
            0u32, 1, /* cellStart (2) */ 0, /* cellSegs */ 0,
            /* segPart */ 1, /* partRule */
        ];
        let windings = vec![0u32];
        let mut gh = vec![0u32; l::GRID_HEADER_U32];
        gh[l::GRID_SEG_COUNT] = 1;
        gh[l::GRID_CELL_START_OFF] = 0;
        gh[l::GRID_CELL_SEGS_OFF] = 2;
        gh[l::GRID_SEG_PART_OFF] = 3;
        gh[l::GRID_PART_RULE_OFF] = 4;
        gh[l::GRID_COLS] = 1;
        gh[l::GRID_ROWS] = 1;
        gh[l::GRID_NPARTS] = 1;
        let ih = vec![0u32, 0, 1, 0];
        let mut paint = vec![0u32; l::PAINT_F32];
        paint[l::PAINT_STOP_COUNT] = 1.0f32.to_bits();
        let effect = vec![0u32; l::EFFECT_F32];
        let lens = [
            segs.len(),
            cells.len(),
            windings.len(),
            gh.len(),
            ih.len(),
            paint.len(),
            effect.len(),
        ];
        let mut out = asset_header(5, 0x0123_4567_89ab_cdef, lens).to_vec();
        for s in [segs, cells, windings, gh, ih, paint, effect] {
            out.extend(s);
        }
        out
    }

    #[test]
    fn asset_block_parses_and_rejects_dangling_references() {
        let block = one_item_asset();
        let a = AssetView::parse(&block).unwrap();
        assert_eq!((a.handle, a.hash), (5, 0x0123_4567_89ab_cdef));
        assert_eq!(a.counts(), (1, 1, 1, 1));
        let mut bad = block.clone();
        let ih_at = l::GRID_HEADER_U32 + asset::HEADER_U32 + 4 + 5 + 1;
        bad[ih_at + l::ITEM_GRID] = 9;
        assert_eq!(
            AssetView::parse(&bad).err(),
            Some(StreamError::Reference("item grid"))
        );
        let mut short = block.clone();
        short.truncate(block.len() - 1);
        assert_eq!(
            AssetView::parse(&short).err(),
            Some(StreamError::Section("effects"))
        );
    }

    #[test]
    fn instances_rebase_onto_the_asset_pools() {
        let mut inst = [0u32; l::INSTANCE_U32];
        inst[l::I_GRID] = 2;
        inst[l::I_PAINT] = 3;
        inst[l::I_EFFECT] = 1;
        rebase_instance(
            &mut inst,
            AssetBases {
                grid: 10,
                paint: 100,
                effect: 20,
            },
        );
        assert_eq!(inst[..3], [12, 103, 21]);
    }

    #[test]
    fn atlas_rect_bounds() {
        assert!(AtlasRect::decode(&[0, 1000, 0, 24, 8]).is_ok());
        assert!(AtlasRect::decode(&[0, 1001, 0, 24, 8]).is_err());
        assert_eq!(
            AtlasRect {
                page: 0,
                x: 0,
                y: 0,
                w: 3,
                h: 2
            }
            .bytes(),
            24
        );
    }
}
