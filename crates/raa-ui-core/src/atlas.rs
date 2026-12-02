//! Lazy MSDF glyph atlas, shelf packed, with extra pages instead of eviction (uaa `src/text/atlas.ts`).

use std::collections::HashMap;

use crate::common::{GlyphOutline, UaaError, UaaErrorCode};
use crate::msdf::{MsdfGenerator, MsdfGlyph, MsdfOptions};

/// One atlas entry: normalised page coordinates, the generated bitmap and its page.
#[derive(Debug, Clone, PartialEq)]
pub struct AtlasGlyph {
    /// Normalised to the page size; cover the MSDF bitmap without the 2 px atlas padding.
    pub u0: f64,
    pub v0: f64,
    pub u1: f64,
    pub v1: f64,
    pub glyph: MsdfGlyph,
    /// Index of the page holding the glyph (the texture the renderer binds).
    pub page: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AtlasRect {
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
}

/// Space around every glyph, in px on each side.
const PAD: usize = 2;

struct Page {
    pixels: Vec<u8>,
    dirty: Vec<AtlasRect>,
    /// Shelf packing state: current shelf top, its height and the next free x on it.
    shelf_y: usize,
    shelf_h: usize,
    x: usize,
}

fn new_page(size: usize) -> Page {
    Page {
        pixels: vec![0; size * size * 4],
        dirty: Vec::new(),
        shelf_y: 0,
        shelf_h: 0,
        x: 0,
    }
}

/// Lazy MSDF glyph atlas. The `ensure` cache key is the font identity plus the glyph index
/// (uaa's renderer keys by the font's id and `glyph.index`); cached bitmaps are never rebuilt.
pub struct GlyphAtlas {
    pub size: usize,
    opts: MsdfOptions,
    pages: Vec<Page>,
    /// font id -> glyph index -> entry (two levels, so a hit allocates no key).
    cache: HashMap<String, HashMap<u32, AtlasGlyph>>,
    generator: MsdfGenerator,
}

impl GlyphAtlas {
    pub fn new(size: usize, opts: MsdfOptions) -> Self {
        Self {
            size,
            opts,
            pages: vec![new_page(size)],
            cache: HashMap::new(),
            generator: MsdfGenerator::new(),
        }
    }

    /// RGBA8 pixels of the current page (size * size * 4).
    pub fn pixels(&self) -> &[u8] {
        &self.pages[self.pages.len() - 1].pixels
    }

    /// Index of the current page.
    pub fn page(&self) -> usize {
        self.pages.len() - 1
    }

    pub fn page_count(&self) -> usize {
        self.pages.len()
    }

    /// True once a glyph did not fit: earlier pages are full and packing continues on a newer page.
    pub fn full(&self) -> bool {
        self.pages.len() > 1
    }

    /// RGBA8 pixels of any page, for the renderer to upload each page texture.
    pub fn page_pixels(&self, page: usize) -> &[u8] {
        &self.pages[page].pixels
    }

    /// The rects written since the last call on the current page; clears its list.
    pub fn take_dirty(&mut self) -> Vec<AtlasRect> {
        let page = self.page();
        std::mem::take(&mut self.pages[page].dirty)
    }

    /// The rects written since the last call on `page`; clears its list.
    pub fn take_dirty_page(&mut self, page: usize) -> Vec<AtlasRect> {
        std::mem::take(&mut self.pages[page].dirty)
    }

    /// The atlas entry of a glyph, generating and packing its MSDF the first time it is asked for.
    ///
    /// Number of glyphs generated so far (including empty ones).
    pub fn glyph_count(&self) -> usize {
        self.cache.values().map(HashMap::len).sum()
    }

    /// Whether `ensure` would hit (no generation, no allocation).
    pub fn has(&self, font_id: &str, glyph_index: u32) -> bool {
        self.cache
            .get(font_id)
            .is_some_and(|m| m.contains_key(&glyph_index))
    }

    /// `font_id` is the font identity (for the renderer's outline view: `font.id + "#glyph"`);
    /// the cache key is `font_id \0 glyph.index`, matching uaa's renderer use.
    pub fn ensure(
        &mut self,
        font_id: &str,
        units_per_em: f64,
        glyph: &GlyphOutline,
    ) -> Result<&AtlasGlyph, UaaError> {
        if self
            .cache
            .get(font_id)
            .is_some_and(|m| m.contains_key(&glyph.index))
        {
            return Ok(&self.cache[font_id][&glyph.index]);
        }
        let msdf = self.generator.generate(glyph, units_per_em, self.opts);
        let entry = if msdf.width == 0 || msdf.height == 0 {
            // Space and empty glyphs: nothing to sample, no atlas space.
            AtlasGlyph {
                u0: 0.0,
                v0: 0.0,
                u1: 0.0,
                v1: 0.0,
                glyph: msdf,
                page: self.page(),
            }
        } else {
            self.place(msdf)?
        };
        let per_font = if let Some(m) = self.cache.get_mut(font_id) {
            m
        } else {
            self.cache.entry(font_id.to_string()).or_default()
        };
        per_font.insert(glyph.index, entry);
        Ok(&self.cache[font_id][&glyph.index])
    }

    fn place(&mut self, glyph: MsdfGlyph) -> Result<AtlasGlyph, UaaError> {
        let size = self.size;
        let w = glyph.width + 2 * PAD;
        let h = glyph.height + 2 * PAD;
        if w > size || h > size {
            return Err(UaaError::new(
                UaaErrorCode::RendererState,
                "",
                format!(
                    "glyph bitmap {}x{} px does not fit a {} px atlas page",
                    glyph.width, glyph.height, size
                ),
            ));
        }
        let (pi, x0, y0) = self.alloc(w, h);
        let gx = x0 + PAD;
        let gy = y0 + PAD;
        let p = &mut self.pages[pi];
        let src = &glyph.data;
        let dst = &mut p.pixels;
        for row in 0..glyph.height {
            let mut s = row * glyph.width * 3;
            let mut d = ((gy + row) * size + gx) * 4;
            for _col in 0..glyph.width {
                dst[d] = src[s];
                dst[d + 1] = src[s + 1];
                dst[d + 2] = src[s + 2];
                dst[d + 3] = 255;
                s += 3;
                d += 4;
            }
        }
        p.dirty.push(AtlasRect {
            x: gx,
            y: gy,
            w: glyph.width,
            h: glyph.height,
        });
        Ok(AtlasGlyph {
            u0: gx as f64 / size as f64,
            v0: gy as f64 / size as f64,
            u1: (gx + glyph.width) as f64 / size as f64,
            v1: (gy + glyph.height) as f64 / size as f64,
            glyph,
            page: pi,
        })
    }

    /// Reserves a `w` x `h` padded cell on the shelf of the current page (a new shelf or page when it does not fit).
    fn alloc(&mut self, w: usize, h: usize) -> (usize, usize, usize) {
        let size = self.size;
        let mut pi = self.pages.len() - 1;
        if self.pages[pi].x + w > size {
            // Open a new shelf below the current one.
            let p = &mut self.pages[pi];
            p.shelf_y += p.shelf_h;
            p.shelf_h = 0;
            p.x = 0;
        }
        if self.pages[pi].shelf_y + h > size {
            // The page is full: start another one; glyphs already placed stay where they are.
            self.pages.push(new_page(size));
            pi = self.pages.len() - 1;
        }
        let p = &mut self.pages[pi];
        let x0 = p.x;
        let y0 = p.shelf_y;
        p.x += w;
        if h > p.shelf_h {
            p.shelf_h = h;
        }
        (pi, x0, y0)
    }
}

impl Default for GlyphAtlas {
    fn default() -> Self {
        Self::new(1024, MsdfOptions::default())
    }
}
