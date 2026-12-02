//! Port of uaa `src/text/layout.ts`: the S7 line layout rule and S3 box placement.

use crate::common::{GlyphOutline, UaaError, UaaErrorCode};
use crate::fonts::UiFont;

/// A box in px, y down: `(x, y)` is the top-left corner.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rect {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

/// One glyph at an x offset from the run origin, on the baseline.
#[derive(Debug, Clone, Copy)]
pub struct RunGlyph<'a> {
    pub glyph: &'a GlyphOutline,
    pub x: f64,
}

pub struct GlyphRun<'a> {
    pub font: &'a dyn UiFont,
    pub size_px: f64,
    pub glyphs: Vec<RunGlyph<'a>>,
    pub width: f64,
    pub ascent: f64,
    pub descent: f64,
}

pub struct PlacedRun<'a> {
    pub run: GlyphRun<'a>,
    pub origin_x: f64,
    pub baseline_y: f64,
    /// Shrink-to-fit factor, <= 1.
    pub scale: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Align {
    Left,
    Center,
    Right,
}

/// The S7 layout rule on one line. FONT_GLYPH names the missing character.
pub fn layout_line<'a>(
    font: &'a dyn UiFont,
    text: &str,
    size_px: f64,
    letter_spacing_em: f64,
) -> Result<GlyphRun<'a>, UaaError> {
    let k = size_px / font.units_per_em();
    let spacing = letter_spacing_em * size_px;
    let mut glyphs = Vec::new();
    let mut pen = 0.0;
    let mut prev: Option<u32> = None;
    for ch in text.chars() {
        let code_point = ch as u32;
        let glyph = font.glyph(code_point).ok_or_else(|| {
            let hex = format!("{:04X}", code_point);
            UaaError::new(
                UaaErrorCode::FontGlyph,
                "",
                format!("font {} has no glyph for '{}' (U+{})", font.id(), ch, hex),
            )
        })?;
        glyphs.push(RunGlyph { glyph, x: pen });
        let pair = prev.map_or(0.0, |p| font.kerning(p, glyph.index));
        pen += (glyph.advance + pair) * k + spacing;
        prev = Some(glyph.index);
    }
    Ok(GlyphRun {
        font,
        size_px,
        width: if glyphs.is_empty() {
            0.0
        } else {
            pen - spacing
        },
        glyphs,
        ascent: font.ascender() * k,
        descent: -font.descender() * k,
    })
}

/// S3 placement in a y-down box: vertical centring on the font metrics, shrink-to-fit, no wrapping.
pub fn place_in_box<'a>(run: GlyphRun<'a>, box2: Rect, align: Align) -> PlacedRun<'a> {
    let scale = if run.width > 0.0 {
        (box2.w / run.width).min(1.0)
    } else {
        1.0
    };
    let w = run.width * scale;
    let origin_x = match align {
        Align::Left => box2.x,
        Align::Center => box2.x + box2.w / 2.0 - w / 2.0,
        Align::Right => box2.x + box2.w - w,
    };
    let ascender = run.font.ascender();
    let descender = run.font.descender();
    let units_per_em = run.font.units_per_em();
    let k = run.size_px / units_per_em;
    let baseline_y = box2.y + box2.h / 2.0 + ((ascender + descender) / 2.0) * k * scale;
    PlacedRun {
        run,
        origin_x,
        baseline_y,
        scale,
    }
}
