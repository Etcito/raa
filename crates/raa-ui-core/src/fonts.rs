//! Minimal sfnt/OpenType parser matching the parts of opentype.js that uaa uses.
//! Port of uaa `src/text/fonts.ts` with a built-in TrueType/CFF outline reader.

use std::collections::HashMap;

use crate::common::{GlyphContour, GlyphOutline, GlyphSeg, UaaError, UaaErrorCode, Vec2};

type PResult<T> = Result<T, String>;

fn fail(message: impl Into<String>) -> UaaError {
    UaaError::new(UaaErrorCode::FontLoad, "", message)
}

fn need(d: &[u8], at: usize, n: usize) -> PResult<()> {
    if at + n > d.len() {
        Err("unexpected end of font data".to_string())
    } else {
        Ok(())
    }
}

fn rd_u8(d: &[u8], at: usize) -> PResult<u8> {
    need(d, at, 1)?;
    Ok(d[at])
}

fn rd_u16(d: &[u8], at: usize) -> PResult<u16> {
    need(d, at, 2)?;
    Ok(((d[at] as u16) << 8) | d[at + 1] as u16)
}

fn rd_i16(d: &[u8], at: usize) -> PResult<i16> {
    Ok(rd_u16(d, at)? as i16)
}

fn rd_u32(d: &[u8], at: usize) -> PResult<u32> {
    need(d, at, 4)?;
    Ok(((d[at] as u32) << 24)
        | ((d[at + 1] as u32) << 16)
        | ((d[at + 2] as u32) << 8)
        | d[at + 3] as u32)
}

fn rd_slice(d: &[u8], at: usize, n: usize) -> PResult<&[u8]> {
    need(d, at, n)?;
    Ok(&d[at..at + n])
}

/// One registry entry: the game or demo provides the URL; uaa bundles no font.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FontEntry {
    pub family: String,
    pub weight: u32,
    pub url: String,
}

/// uaa `UiFont`: metrics, outline lookup and kerning in font units.
pub trait UiFont {
    fn id(&self) -> &str;
    fn family(&self) -> &str;
    fn weight(&self) -> u32;
    fn units_per_em(&self) -> f64;
    fn ascender(&self) -> f64;
    fn descender(&self) -> f64;
    fn glyph(&self, code_point: u32) -> Option<&GlyphOutline>;
    fn kerning(&self, left: u32, right: u32) -> f64;
}

#[derive(Clone, Copy)]
struct Table {
    offset: usize,
}

#[derive(Clone, Copy, Debug)]
struct Point {
    x: f64,
    y: f64,
    on: bool,
    last: bool,
}

#[derive(Clone, Copy, Debug)]
enum Cmd {
    M(f64, f64),
    L(f64, f64),
    Q {
        x1: f64,
        y1: f64,
        x: f64,
        y: f64,
    },
    C {
        x1: f64,
        y1: f64,
        x2: f64,
        y2: f64,
        x: f64,
        y: f64,
    },
    Z,
}

fn mid(a: Point, b: Point) -> (f64, f64) {
    ((a.x + b.x) * 0.5, (a.y + b.y) * 0.5)
}

fn tt_commands(points: &[Point]) -> Vec<Cmd> {
    let mut out = Vec::new();
    if points.is_empty() {
        return out;
    }
    let mut start = 0usize;
    while start < points.len() {
        let mut end = start;
        while end < points.len() && !points[end].last {
            end += 1;
        }
        let stop = if end < points.len() {
            end + 1
        } else {
            points.len()
        };
        let contour = &points[start..stop];
        start = stop;
        if contour.is_empty() {
            continue;
        }
        let mut curr = contour[contour.len() - 1];
        let mut next = contour[0];
        if curr.on {
            out.push(Cmd::M(curr.x, curr.y));
        } else if next.on {
            out.push(Cmd::M(next.x, next.y));
        } else {
            let (x, y) = mid(curr, next);
            out.push(Cmd::M(x, y));
        }
        for i in 0..contour.len() {
            curr = next;
            next = contour[(i + 1) % contour.len()];
            if curr.on {
                out.push(Cmd::L(curr.x, curr.y));
            } else {
                let next2 = if !next.on {
                    let (x, y) = mid(curr, next);
                    Point {
                        x,
                        y,
                        on: true,
                        last: false,
                    }
                } else {
                    next
                };
                out.push(Cmd::Q {
                    x1: curr.x,
                    y1: curr.y,
                    x: next2.x,
                    y: next2.y,
                });
            }
        }
        out.push(Cmd::Z);
    }
    out
}

fn open_contour(
    out: &mut Vec<GlyphContour>,
    cur: &mut Option<usize>,
    last: Vec2,
    first: &mut Vec2,
) -> usize {
    if let Some(i) = *cur {
        return i;
    }
    out.push(GlyphContour {
        start: [last[0], last[1]],
        segs: Vec::new(),
    });
    *first = last;
    let i = out.len() - 1;
    *cur = Some(i);
    i
}

fn to_contours(commands: &[Cmd]) -> Vec<GlyphContour> {
    let mut out: Vec<GlyphContour> = Vec::new();
    let mut cur: Option<usize> = None;
    let mut last: Vec2 = [0.0, 0.0];
    let mut first: Vec2 = [0.0, 0.0];
    for cmd in commands {
        match *cmd {
            Cmd::M(x, y) => {
                last = [x, y];
                cur = None;
                let _ = open_contour(&mut out, &mut cur, last, &mut first);
            }
            Cmd::L(x, y) => {
                let p = [x, y];
                let i = open_contour(&mut out, &mut cur, last, &mut first);
                out[i].segs.push(GlyphSeg::Line { p });
                last = p;
            }
            Cmd::Q { x1, y1, x, y } => {
                let p0 = last;
                let c = [x1, y1];
                let p = [x, y];
                let c1 = [
                    p0[0] + (2.0 / 3.0) * (c[0] - p0[0]),
                    p0[1] + (2.0 / 3.0) * (c[1] - p0[1]),
                ];
                let c2 = [
                    p[0] + (2.0 / 3.0) * (c[0] - p[0]),
                    p[1] + (2.0 / 3.0) * (c[1] - p[1]),
                ];
                let i = open_contour(&mut out, &mut cur, last, &mut first);
                out[i].segs.push(GlyphSeg::Cubic { c1, c2, p });
                last = p;
            }
            Cmd::C {
                x1,
                y1,
                x2,
                y2,
                x,
                y,
            } => {
                let p = [x, y];
                let i = open_contour(&mut out, &mut cur, last, &mut first);
                out[i].segs.push(GlyphSeg::Cubic {
                    c1: [x1, y1],
                    c2: [x2, y2],
                    p,
                });
                last = p;
            }
            Cmd::Z => {
                cur = None;
                last = first;
            }
        }
    }
    out.retain(|c| !c.segs.is_empty());
    out
}

fn parse_cmap(d: &[u8], start: usize) -> PResult<HashMap<u32, u32>> {
    let version = rd_u16(d, start)?;
    if version != 0 {
        return Err("cmap table version should be 0.".to_string());
    }
    let num_tables = rd_u16(d, start + 2)?;
    let mut offset: Option<u32> = None;
    for i in (0..num_tables).rev() {
        let rec = start + 4 + i as usize * 8;
        let platform_id = rd_u16(d, rec)?;
        let encoding_id = rd_u16(d, rec + 2)?;
        if (platform_id == 3 && matches!(encoding_id, 0 | 1 | 10))
            || (platform_id == 0 && matches!(encoding_id, 0..=4))
        {
            offset = Some(rd_u32(d, rec + 4)?);
            break;
        }
    }
    let offset = offset.ok_or_else(|| "No valid cmap sub-tables found.".to_string())?;
    let p = start + offset as usize;
    let format = rd_u16(d, p)?;
    let mut map = HashMap::new();
    if format == 12 {
        let _reserved = rd_u16(d, p + 2)?;
        let _length = rd_u32(d, p + 4)?;
        let _language = rd_u32(d, p + 8)?;
        let group_count = rd_u32(d, p + 12)?;
        let mut at = p + 16;
        for _ in 0..group_count {
            let start_char = rd_u32(d, at)?;
            let end_char = rd_u32(d, at + 4)?;
            let start_glyph = rd_u32(d, at + 8)?;
            at += 12;
            let mut glyph = start_glyph;
            let mut c = start_char;
            while c <= end_char {
                map.insert(c, glyph);
                glyph = glyph.wrapping_add(1);
                c = c.wrapping_add(1);
            }
        }
    } else if format == 4 {
        let _length = rd_u16(d, p + 2)?;
        let _language = rd_u16(d, p + 4)?;
        let seg_count = rd_u16(d, p + 6)? >> 1;
        let end_base = p + 14;
        let start_base = p + 16 + seg_count as usize * 2;
        let delta_base = p + 16 + seg_count as usize * 4;
        let range_base = p + 16 + seg_count as usize * 6;
        let glyph_base = p + 16 + seg_count as usize * 8;
        for i in 0..seg_count.saturating_sub(1) as usize {
            let end_count = rd_u16(d, end_base + i * 2)?;
            let start_count = rd_u16(d, start_base + i * 2)?;
            let id_delta = rd_i16(d, delta_base + i * 2)? as i64;
            let id_range_offset = rd_u16(d, range_base + i * 2)? as usize;
            let mut c = start_count as u32;
            while c <= end_count as u32 {
                let glyph_index = if id_range_offset != 0 {
                    let off = range_base
                        + i * 2
                        + id_range_offset
                        + (c - start_count as u32) as usize * 2;
                    let g = rd_u16(d, off)?;
                    if g != 0 {
                        ((g as i64 + id_delta) & 0xffff) as u32
                    } else {
                        0
                    }
                } else {
                    ((c as i64 + id_delta) & 0xffff) as u32
                };
                map.insert(c, glyph_index);
                c += 1;
            }
        }
        let _ = glyph_base;
    } else {
        return Err(format!(
            "Only format 4 and 12 cmap tables are supported (found format {}).",
            format
        ));
    }
    Ok(map)
}

fn utf16_be(data: &[u8]) -> String {
    let units: Vec<u16> = data
        .chunks_exact(2)
        .map(|c| ((c[0] as u16) << 8) | c[1] as u16)
        .collect();
    String::from_utf16_lossy(&units)
}

fn mac_roman(data: &[u8]) -> String {
    // English font names are ASCII; keep the high bytes as Latin-1 otherwise.
    data.iter().map(|&b| b as char).collect()
}

fn english_name(d: &[u8], name_start: usize, wanted: u16) -> PResult<String> {
    need(d, name_start, 6)?;
    let count = rd_u16(d, name_start + 2)?;
    let string_offset = name_start + rd_u16(d, name_start + 4)? as usize;
    let mut found = String::new();
    for i in 0..count {
        let rec = name_start + 6 + i as usize * 12;
        let platform_id = rd_u16(d, rec)?;
        let encoding_id = rd_u16(d, rec + 2)?;
        let language_id = rd_u16(d, rec + 4)?;
        let name_id = rd_u16(d, rec + 6)?;
        let byte_length = rd_u16(d, rec + 8)? as usize;
        let offset = rd_u16(d, rec + 10)? as usize;
        if name_id != wanted {
            continue;
        }
        let language = match platform_id {
            0 => {
                if language_id == 0xFFFF {
                    "und"
                } else {
                    ""
                }
            }
            1 => {
                if language_id == 0 {
                    "en"
                } else {
                    ""
                }
            }
            3 if language_id == 0x0409 => "en",
            _ => "",
        };
        if language != "en" {
            continue;
        }
        let bytes = rd_slice(d, string_offset + offset, byte_length)?;
        let text = if platform_id == 1 && !(encoding_id == 1 || encoding_id == 10) {
            mac_roman(bytes)
        } else {
            utf16_be(bytes)
        };
        if !text.is_empty() {
            found = text;
        }
    }
    Ok(found)
}

// ---------------------------------------------------------------------------
// TrueType glyf

struct TtBuilder<'a> {
    d: &'a [u8],
    glyf: usize,
    loca: Vec<usize>,
    cache: Vec<Option<Vec<Point>>>,
}

impl<'a> TtBuilder<'a> {
    fn points_for(&mut self, index: usize) -> PResult<Vec<Point>> {
        if let Some(p) = &self.cache[index] {
            return Ok(p.clone());
        }
        let start = self.loca[index];
        let end = self.loca[index + 1];
        if start == end {
            self.cache[index] = Some(Vec::new());
            return Ok(Vec::new());
        }
        let at = self.glyf + start;
        let n_contours = rd_i16(self.d, at)?;
        let mut points = Vec::new();
        if n_contours > 0 {
            let nc = n_contours as usize;
            let mut ends = Vec::with_capacity(nc);
            for i in 0..nc {
                ends.push(rd_u16(self.d, at + 10 + 2 * i)?);
            }
            let instr_len = rd_u16(self.d, at + 10 + 2 * nc)? as usize;
            let mut pos = at + 12 + 2 * nc + instr_len;
            let number = *ends.last().unwrap() as usize + 1;
            let mut flags: Vec<u8> = Vec::with_capacity(number);
            while flags.len() < number {
                let flag = rd_u8(self.d, pos)?;
                pos += 1;
                flags.push(flag);
                if flag & 8 != 0 {
                    let repeat = rd_u8(self.d, pos)?;
                    pos += 1;
                    for _ in 0..repeat {
                        flags.push(flag);
                    }
                }
            }
            let mut pts: Vec<Point> = Vec::with_capacity(number);
            for (i, &flag) in flags.iter().take(number).enumerate() {
                pts.push(Point {
                    x: 0.0,
                    y: 0.0,
                    on: flag & 1 != 0,
                    last: ends.contains(&(i as u16)),
                });
            }
            let mut px = 0.0;
            for i in 0..number {
                let flag = flags[i];
                let v = if flag & 2 != 0 {
                    let raw = rd_u8(self.d, pos)? as f64;
                    pos += 1;
                    if flag & 16 == 0 { -raw } else { raw }
                } else if flag & 16 != 0 {
                    0.0
                } else {
                    let v = rd_i16(self.d, pos)? as f64;
                    pos += 2;
                    v
                };
                px += v;
                pts[i].x = px;
            }
            let mut py = 0.0;
            for i in 0..number {
                let flag = flags[i];
                let v = if flag & 4 != 0 {
                    let raw = rd_u8(self.d, pos)? as f64;
                    pos += 1;
                    if flag & 32 == 0 { -raw } else { raw }
                } else if flag & 32 != 0 {
                    0.0
                } else {
                    let v = rd_i16(self.d, pos)? as f64;
                    pos += 2;
                    v
                };
                py += v;
                pts[i].y = py;
            }
            points = pts;
        } else if n_contours == -1 {
            let mut pos = at + 10;
            let mut more = true;
            while more {
                let flags = rd_u16(self.d, pos)?;
                pos += 2;
                let component_index = rd_u16(self.d, pos)? as usize;
                pos += 2;
                let mut dx = 0.0;
                let mut dy = 0.0;
                let mut matched: Option<(usize, usize)> = None;
                if flags & 1 != 0 {
                    if flags & 2 != 0 {
                        dx = rd_i16(self.d, pos)? as f64;
                        dy = rd_i16(self.d, pos + 2)? as f64;
                        pos += 4;
                    } else {
                        let m0 = rd_u16(self.d, pos)? as usize;
                        let m1 = rd_u16(self.d, pos + 2)? as usize;
                        pos += 4;
                        matched = Some((m0, m1));
                    }
                } else if flags & 2 != 0 {
                    dx = rd_u8(self.d, pos)? as i8 as f64;
                    dy = rd_u8(self.d, pos + 1)? as i8 as f64;
                    pos += 2;
                } else {
                    let m0 = rd_u8(self.d, pos)? as usize;
                    let m1 = rd_u8(self.d, pos + 1)? as usize;
                    pos += 2;
                    matched = Some((m0, m1));
                }
                let mut x_scale = 1.0;
                let mut scale01 = 0.0;
                let mut scale10 = 0.0;
                let mut y_scale = 1.0;
                if flags & 8 != 0 {
                    let v = rd_i16(self.d, pos)? as f64 / 16384.0;
                    x_scale = v;
                    y_scale = v;
                    pos += 2;
                } else if flags & 64 != 0 {
                    x_scale = rd_i16(self.d, pos)? as f64 / 16384.0;
                    y_scale = rd_i16(self.d, pos + 2)? as f64 / 16384.0;
                    pos += 4;
                } else if flags & 128 != 0 {
                    x_scale = rd_i16(self.d, pos)? as f64 / 16384.0;
                    scale01 = rd_i16(self.d, pos + 2)? as f64 / 16384.0;
                    scale10 = rd_i16(self.d, pos + 4)? as f64 / 16384.0;
                    y_scale = rd_i16(self.d, pos + 6)? as f64 / 16384.0;
                    pos += 8;
                }
                more = flags & 32 != 0;
                let component = self.points_for(component_index)?;
                if component.is_empty() {
                    continue;
                }
                let (tdx, tdy) = if let Some((m0, m1)) = matched {
                    if m0 > points.len().saturating_sub(1) || m1 > component.len().saturating_sub(1)
                    {
                        return Err("Matched points out of range".to_string());
                    }
                    let first = points[m0];
                    let second = component[m1];
                    let sx = x_scale * second.x + scale01 * second.y;
                    let sy = scale10 * second.x + y_scale * second.y;
                    (first.x - sx, first.y - sy)
                } else {
                    (dx, dy)
                };
                for pt in component {
                    points.push(Point {
                        x: x_scale * pt.x + scale01 * pt.y + tdx,
                        y: scale10 * pt.x + y_scale * pt.y + tdy,
                        on: pt.on,
                        last: pt.last,
                    });
                }
            }
            if flags_has_instructions(self.d, at, n_contours)? {
                // Instructions are not needed for outlines.
            }
        }
        self.cache[index] = Some(points.clone());
        Ok(points)
    }
}

fn flags_has_instructions(d: &[u8], at: usize, _n_contours: i16) -> PResult<bool> {
    // Composite instructions are parsed to validate the stream, but the outline does not need them.
    let mut pos = at + 10;
    let mut more = true;
    let mut last_flags = 0u16;
    while more {
        let flags = rd_u16(d, pos)?;
        last_flags = flags;
        pos += 2;
        pos += 2;
        let n = if flags & 1 != 0 { 4 } else { 2 };
        pos += n;
        if flags & 8 != 0 {
            pos += 2;
        } else if flags & 64 != 0 {
            pos += 4;
        } else if flags & 128 != 0 {
            pos += 8;
        }
        more = flags & 32 != 0;
    }
    Ok(last_flags & 0x100 != 0)
}

// ---------------------------------------------------------------------------
// CFF

struct CffFont {
    charstrings: Vec<Vec<u8>>,
    local_subrs: Vec<Vec<u8>>,
    local_bias: i32,
    global_subrs: Vec<Vec<u8>>,
    global_bias: i32,
}

fn cff_bias(n: usize) -> i32 {
    if n < 1240 {
        107
    } else if n < 33900 {
        1131
    } else {
        32768
    }
}

fn parse_cff_index(d: &[u8], start: usize) -> PResult<(Vec<Vec<u8>>, usize)> {
    let count = rd_u16(d, start)? as usize;
    if count == 0 {
        return Ok((Vec::new(), start + 2));
    }
    let offset_size = rd_u8(d, start + 2)? as usize;
    let object_offset = start + (count + 1) * offset_size + 2;
    let mut offsets = Vec::with_capacity(count + 1);
    let mut pos = start + 3;
    for _ in 0..=count {
        let mut v = 0usize;
        for k in 0..offset_size {
            v = (v << 8) | rd_u8(d, pos + k)? as usize;
        }
        offsets.push(v);
        pos += offset_size;
    }
    let end = object_offset + offsets[count];
    let mut objects = Vec::with_capacity(count);
    for i in 0..count {
        let a = object_offset + offsets[i];
        let b = object_offset + offsets[i + 1];
        objects.push(rd_slice(d, a, b - a)?.to_vec());
    }
    Ok((objects, end))
}

fn parse_real(data: &[u8], pos: &mut usize) -> PResult<f64> {
    let lookup = [
        "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", ".", "E", "E-", "", "-",
    ];
    let mut s = String::new();
    loop {
        let b = rd_u8(data, *pos)?;
        *pos += 1;
        let n1 = b >> 4;
        let n2 = b & 15;
        if n1 == 15 {
            break;
        }
        s.push_str(lookup[n1 as usize]);
        if n2 == 15 {
            break;
        }
        s.push_str(lookup[n2 as usize]);
    }
    s.parse::<f64>()
        .map_err(|_| format!("Invalid CFF real {}", s))
}

fn parse_dict(data: &[u8]) -> PResult<HashMap<u32, Vec<f64>>> {
    let mut out: HashMap<u32, Vec<f64>> = HashMap::new();
    let mut operands: Vec<f64> = Vec::new();
    let mut pos = 0usize;
    while pos < data.len() {
        let b0 = rd_u8(data, pos)?;
        pos += 1;
        if b0 <= 21 {
            let op = if b0 == 12 {
                let b = rd_u8(data, pos)?;
                pos += 1;
                1200 + b as u32
            } else {
                b0 as u32
            };
            out.insert(op, std::mem::take(&mut operands));
        } else {
            let value = match b0 {
                28 => {
                    let b1 = rd_u8(data, pos)? as u32;
                    let b2 = rd_u8(data, pos + 1)? as u32;
                    pos += 2;
                    ((b1 << 8) | b2) as f64
                }
                29 => {
                    let b = rd_u32(data, pos)?;
                    pos += 4;
                    b as i32 as f64
                }
                30 => parse_real(data, &mut pos)?,
                32..=246 => (b0 as f64) - 139.0,
                247..=250 => {
                    let b1 = rd_u8(data, pos)? as f64;
                    pos += 1;
                    (b0 as f64 - 247.0) * 256.0 + b1 + 108.0
                }
                251..=254 => {
                    let b1 = rd_u8(data, pos)? as f64;
                    pos += 1;
                    -(b0 as f64 - 251.0) * 256.0 - b1 - 108.0
                }
                _ => return Err(format!("Invalid b0 {}", b0)),
            };
            operands.push(value);
        }
    }
    Ok(out)
}

fn dict_num(dict: &HashMap<u32, Vec<f64>>, op: u32, default: f64) -> f64 {
    dict.get(&op)
        .and_then(|v| v.first())
        .copied()
        .unwrap_or(default)
}

fn parse_cff(d: &[u8], start: usize, num_glyphs: usize) -> PResult<CffFont> {
    let _format_major = rd_u8(d, start)?;
    let _format_minor = rd_u8(d, start + 1)?;
    let _size = rd_u8(d, start + 2)?;
    let _offset_size = rd_u8(d, start + 3)?;
    let (_, name_end) = parse_cff_index(d, start + 4)?;
    let (top_dicts, top_end) = parse_cff_index(d, name_end)?;
    let (_, string_end) = parse_cff_index(d, top_end)?;
    let (global_subrs, _) = parse_cff_index(d, string_end)?;
    let global_bias = cff_bias(global_subrs.len());
    let top = top_dicts
        .first()
        .ok_or_else(|| "CFF table has no top dict".to_string())?;
    let top = parse_dict(top)?;
    if top.contains_key(&1230) {
        return Err("CID-keyed CFF fonts are not supported".to_string());
    }
    let private = top.get(&18).cloned().unwrap_or_default();
    let private_size = private.first().copied().unwrap_or(0.0) as usize;
    let private_offset = private.get(1).copied().unwrap_or(0.0) as usize;
    let private_at = start + private_offset;
    let private_dict = if private_size != 0 && private_offset != 0 {
        parse_dict(rd_slice(d, private_at, private_size)?)?
    } else {
        HashMap::new()
    };
    let subrs_rel = dict_num(&private_dict, 19, 0.0) as usize;
    let local_subrs = if subrs_rel != 0 {
        parse_cff_index(d, private_at + subrs_rel)?.0
    } else {
        Vec::new()
    };
    let local_bias = cff_bias(local_subrs.len());
    let charstrings_at = start + dict_num(&top, 17, 0.0) as usize;
    let (mut charstrings, _) = parse_cff_index(d, charstrings_at)?;
    charstrings.truncate(num_glyphs.min(charstrings.len()));
    Ok(CffFont {
        charstrings,
        local_subrs,
        local_bias,
        global_subrs,
        global_bias,
    })
}

struct CharCtx {
    commands: Vec<Cmd>,
    stack: Vec<f64>,
    n_stems: i32,
    have_width: bool,
    open: bool,
    x: f64,
    y: f64,
}

impl CharCtx {
    fn new_contour(&mut self) {
        if self.open {
            self.commands.push(Cmd::Z);
        }
        self.commands.push(Cmd::M(self.x, self.y));
        self.open = true;
    }

    fn parse_stems(&mut self) {
        let has_width_arg = !self.stack.len().is_multiple_of(2);
        if has_width_arg && !self.have_width {
            let _ = self.stack.remove(0);
        }
        self.n_stems += (self.stack.len() >> 1) as i32;
        self.stack.clear();
        self.have_width = true;
    }

    fn shift(&mut self) -> f64 {
        self.stack.remove(0)
    }

    fn pop(&mut self) -> f64 {
        self.stack.pop().unwrap_or(0.0)
    }
}

fn run_charstring(
    code: &[u8],
    ctx: &mut CharCtx,
    local: &[Vec<u8>],
    local_bias: i32,
    global: &[Vec<u8>],
    global_bias: i32,
) -> PResult<()> {
    let mut i = 0usize;
    while i < code.len() {
        let v = code[i];
        i += 1;
        match v {
            1 | 3 | 18 | 23 => ctx.parse_stems(),
            4 => {
                if ctx.stack.len() > 1 && !ctx.have_width {
                    let _ = ctx.shift();
                    ctx.have_width = true;
                }
                let dy = ctx.pop();
                ctx.y += dy;
                ctx.new_contour();
            }
            5 => {
                while !ctx.stack.is_empty() {
                    let dx = ctx.shift();
                    let dy = ctx.shift();
                    ctx.x += dx;
                    ctx.y += dy;
                    ctx.commands.push(Cmd::L(ctx.x, ctx.y));
                }
            }
            6 => {
                while !ctx.stack.is_empty() {
                    let dx = ctx.shift();
                    ctx.x += dx;
                    ctx.commands.push(Cmd::L(ctx.x, ctx.y));
                    if ctx.stack.is_empty() {
                        break;
                    }
                    let dy = ctx.shift();
                    ctx.y += dy;
                    ctx.commands.push(Cmd::L(ctx.x, ctx.y));
                }
            }
            7 => {
                while !ctx.stack.is_empty() {
                    let dy = ctx.shift();
                    ctx.y += dy;
                    ctx.commands.push(Cmd::L(ctx.x, ctx.y));
                    if ctx.stack.is_empty() {
                        break;
                    }
                    let dx = ctx.shift();
                    ctx.x += dx;
                    ctx.commands.push(Cmd::L(ctx.x, ctx.y));
                }
            }
            8 => {
                while !ctx.stack.is_empty() {
                    let c1x = ctx.x + ctx.shift();
                    let c1y = ctx.y + ctx.shift();
                    let c2x = c1x + ctx.shift();
                    let c2y = c1y + ctx.shift();
                    ctx.x = c2x + ctx.shift();
                    ctx.y = c2y + ctx.shift();
                    ctx.commands.push(Cmd::C {
                        x1: c1x,
                        y1: c1y,
                        x2: c2x,
                        y2: c2y,
                        x: ctx.x,
                        y: ctx.y,
                    });
                }
            }
            10 => {
                let idx = ctx.pop() + local_bias as f64;
                if idx >= 0.0 && idx < local.len() as f64 {
                    run_charstring(
                        &local[idx as usize],
                        ctx,
                        local,
                        local_bias,
                        global,
                        global_bias,
                    )?;
                }
            }
            11 => return Ok(()),
            12 => {
                let sub = code.get(i).copied().unwrap_or(0);
                i += 1;
                match sub {
                    35 => {
                        let c1x = ctx.x + ctx.shift();
                        let c1y = ctx.y + ctx.shift();
                        let c2x = c1x + ctx.shift();
                        let c2y = c1y + ctx.shift();
                        let jpx = c2x + ctx.shift();
                        let jpy = c2y + ctx.shift();
                        let c3x = jpx + ctx.shift();
                        let c3y = jpy + ctx.shift();
                        let c4x = c3x + ctx.shift();
                        let c4y = c3y + ctx.shift();
                        ctx.x = c4x + ctx.shift();
                        ctx.y = c4y + ctx.shift();
                        let _ = ctx.shift();
                        ctx.commands.push(Cmd::C {
                            x1: c1x,
                            y1: c1y,
                            x2: c2x,
                            y2: c2y,
                            x: jpx,
                            y: jpy,
                        });
                        ctx.commands.push(Cmd::C {
                            x1: c3x,
                            y1: c3y,
                            x2: c4x,
                            y2: c4y,
                            x: ctx.x,
                            y: ctx.y,
                        });
                    }
                    34 => {
                        let c1x = ctx.x + ctx.shift();
                        let c1y = ctx.y;
                        let c2x = c1x + ctx.shift();
                        let c2y = c1y + ctx.shift();
                        let jpx = c2x + ctx.shift();
                        let jpy = c2y;
                        let c3x = jpx + ctx.shift();
                        let c3y = c2y;
                        let c4x = c3x + ctx.shift();
                        let c4y = ctx.y;
                        ctx.x = c4x + ctx.shift();
                        ctx.commands.push(Cmd::C {
                            x1: c1x,
                            y1: c1y,
                            x2: c2x,
                            y2: c2y,
                            x: jpx,
                            y: jpy,
                        });
                        ctx.commands.push(Cmd::C {
                            x1: c3x,
                            y1: c3y,
                            x2: c4x,
                            y2: c4y,
                            x: ctx.x,
                            y: ctx.y,
                        });
                    }
                    36 => {
                        let c1x = ctx.x + ctx.shift();
                        let c1y = ctx.y + ctx.shift();
                        let c2x = c1x + ctx.shift();
                        let c2y = c1y + ctx.shift();
                        let jpx = c2x + ctx.shift();
                        let jpy = c2y;
                        let c3x = jpx + ctx.shift();
                        let c3y = c2y;
                        let c4x = c3x + ctx.shift();
                        let c4y = c3y + ctx.shift();
                        ctx.x = c4x + ctx.shift();
                        ctx.commands.push(Cmd::C {
                            x1: c1x,
                            y1: c1y,
                            x2: c2x,
                            y2: c2y,
                            x: jpx,
                            y: jpy,
                        });
                        ctx.commands.push(Cmd::C {
                            x1: c3x,
                            y1: c3y,
                            x2: c4x,
                            y2: c4y,
                            x: ctx.x,
                            y: ctx.y,
                        });
                    }
                    37 => {
                        let c1x = ctx.x + ctx.shift();
                        let c1y = ctx.y + ctx.shift();
                        let c2x = c1x + ctx.shift();
                        let c2y = c1y + ctx.shift();
                        let jpx = c2x + ctx.shift();
                        let jpy = c2y + ctx.shift();
                        let c3x = jpx + ctx.shift();
                        let c3y = jpy + ctx.shift();
                        let c4x = c3x + ctx.shift();
                        let c4y = c3y + ctx.shift();
                        if (c4x - ctx.x).abs() > (c4y - ctx.y).abs() {
                            ctx.x = c4x + ctx.shift();
                        } else {
                            ctx.y = c4y + ctx.shift();
                        }
                        ctx.commands.push(Cmd::C {
                            x1: c1x,
                            y1: c1y,
                            x2: c2x,
                            y2: c2y,
                            x: jpx,
                            y: jpy,
                        });
                        ctx.commands.push(Cmd::C {
                            x1: c3x,
                            y1: c3y,
                            x2: c4x,
                            y2: c4y,
                            x: ctx.x,
                            y: ctx.y,
                        });
                    }
                    _ => ctx.stack.clear(),
                }
            }
            14 => {
                if !ctx.stack.is_empty() && !ctx.have_width {
                    let _ = ctx.shift();
                    ctx.have_width = true;
                }
                if ctx.open {
                    ctx.commands.push(Cmd::Z);
                    ctx.open = false;
                }
            }
            19 | 20 => {
                ctx.parse_stems();
                i += ((ctx.n_stems + 7) >> 3) as usize;
            }
            21 => {
                if ctx.stack.len() > 2 && !ctx.have_width {
                    let _ = ctx.shift();
                    ctx.have_width = true;
                }
                let dy = ctx.pop();
                let dx = ctx.pop();
                ctx.y += dy;
                ctx.x += dx;
                ctx.new_contour();
            }
            22 => {
                if ctx.stack.len() > 1 && !ctx.have_width {
                    let _ = ctx.shift();
                    ctx.have_width = true;
                }
                let dx = ctx.pop();
                ctx.x += dx;
                ctx.new_contour();
            }
            24 => {
                while ctx.stack.len() > 2 {
                    let c1x = ctx.x + ctx.shift();
                    let c1y = ctx.y + ctx.shift();
                    let c2x = c1x + ctx.shift();
                    let c2y = c1y + ctx.shift();
                    ctx.x = c2x + ctx.shift();
                    ctx.y = c2y + ctx.shift();
                    ctx.commands.push(Cmd::C {
                        x1: c1x,
                        y1: c1y,
                        x2: c2x,
                        y2: c2y,
                        x: ctx.x,
                        y: ctx.y,
                    });
                }
                let dx = ctx.shift();
                let dy = ctx.shift();
                ctx.x += dx;
                ctx.y += dy;
                ctx.commands.push(Cmd::L(ctx.x, ctx.y));
            }
            25 => {
                while ctx.stack.len() > 6 {
                    let dx = ctx.shift();
                    let dy = ctx.shift();
                    ctx.x += dx;
                    ctx.y += dy;
                    ctx.commands.push(Cmd::L(ctx.x, ctx.y));
                }
                let c1x = ctx.x + ctx.shift();
                let c1y = ctx.y + ctx.shift();
                let c2x = c1x + ctx.shift();
                let c2y = c1y + ctx.shift();
                ctx.x = c2x + ctx.shift();
                ctx.y = c2y + ctx.shift();
                ctx.commands.push(Cmd::C {
                    x1: c1x,
                    y1: c1y,
                    x2: c2x,
                    y2: c2y,
                    x: ctx.x,
                    y: ctx.y,
                });
            }
            26 => {
                if !ctx.stack.len().is_multiple_of(2) {
                    let dx = ctx.shift();
                    ctx.x += dx;
                }
                while !ctx.stack.is_empty() {
                    let c1x = ctx.x;
                    let c1y = ctx.y + ctx.shift();
                    let c2x = c1x + ctx.shift();
                    let c2y = c1y + ctx.shift();
                    ctx.x = c2x;
                    ctx.y = c2y + ctx.shift();
                    ctx.commands.push(Cmd::C {
                        x1: c1x,
                        y1: c1y,
                        x2: c2x,
                        y2: c2y,
                        x: ctx.x,
                        y: ctx.y,
                    });
                }
            }
            27 => {
                if !ctx.stack.len().is_multiple_of(2) {
                    let dy = ctx.shift();
                    ctx.y += dy;
                }
                while !ctx.stack.is_empty() {
                    let c1x = ctx.x + ctx.shift();
                    let c1y = ctx.y;
                    let c2x = c1x + ctx.shift();
                    let c2y = c1y + ctx.shift();
                    ctx.x = c2x + ctx.shift();
                    ctx.y = c2y;
                    ctx.commands.push(Cmd::C {
                        x1: c1x,
                        y1: c1y,
                        x2: c2x,
                        y2: c2y,
                        x: ctx.x,
                        y: ctx.y,
                    });
                }
            }
            28 => {
                let v = rd_i16(code, i)? as f64;
                i += 2;
                ctx.stack.push(v);
            }
            29 => {
                let idx = ctx.pop() + global_bias as f64;
                if idx >= 0.0 && idx < global.len() as f64 {
                    run_charstring(
                        &global[idx as usize],
                        ctx,
                        local,
                        local_bias,
                        global,
                        global_bias,
                    )?;
                }
            }
            30 => {
                while !ctx.stack.is_empty() {
                    let c1x = ctx.x;
                    let c1y = ctx.y + ctx.shift();
                    let c2x = c1x + ctx.shift();
                    let c2y = c1y + ctx.shift();
                    ctx.x = c2x + ctx.shift();
                    ctx.y = c2y
                        + if ctx.stack.len() == 1 {
                            ctx.shift()
                        } else {
                            0.0
                        };
                    ctx.commands.push(Cmd::C {
                        x1: c1x,
                        y1: c1y,
                        x2: c2x,
                        y2: c2y,
                        x: ctx.x,
                        y: ctx.y,
                    });
                    if ctx.stack.is_empty() {
                        break;
                    }
                    let c1x = ctx.x + ctx.shift();
                    let c1y = ctx.y;
                    let c2x = c1x + ctx.shift();
                    let c2y = c1y + ctx.shift();
                    ctx.y = c2y + ctx.shift();
                    ctx.x = c2x
                        + if ctx.stack.len() == 1 {
                            ctx.shift()
                        } else {
                            0.0
                        };
                    ctx.commands.push(Cmd::C {
                        x1: c1x,
                        y1: c1y,
                        x2: c2x,
                        y2: c2y,
                        x: ctx.x,
                        y: ctx.y,
                    });
                }
            }
            31 => {
                while !ctx.stack.is_empty() {
                    let c1x = ctx.x + ctx.shift();
                    let c1y = ctx.y;
                    let c2x = c1x + ctx.shift();
                    let c2y = c1y + ctx.shift();
                    ctx.y = c2y + ctx.shift();
                    ctx.x = c2x
                        + if ctx.stack.len() == 1 {
                            ctx.shift()
                        } else {
                            0.0
                        };
                    ctx.commands.push(Cmd::C {
                        x1: c1x,
                        y1: c1y,
                        x2: c2x,
                        y2: c2y,
                        x: ctx.x,
                        y: ctx.y,
                    });
                    if ctx.stack.is_empty() {
                        break;
                    }
                    let c1x = ctx.x;
                    let c1y = ctx.y + ctx.shift();
                    let c2x = c1x + ctx.shift();
                    let c2y = c1y + ctx.shift();
                    ctx.x = c2x + ctx.shift();
                    ctx.y = c2y
                        + if ctx.stack.len() == 1 {
                            ctx.shift()
                        } else {
                            0.0
                        };
                    ctx.commands.push(Cmd::C {
                        x1: c1x,
                        y1: c1y,
                        x2: c2x,
                        y2: c2y,
                        x: ctx.x,
                        y: ctx.y,
                    });
                }
            }
            _ => {
                if v < 32 {
                    // Unknown operator; opentype.js only logs it.
                } else if v < 247 {
                    ctx.stack.push(v as f64 - 139.0);
                } else if v < 251 {
                    let b1 = rd_u8(code, i)? as f64;
                    i += 1;
                    ctx.stack.push((v as f64 - 247.0) * 256.0 + b1 + 108.0);
                } else if v < 255 {
                    let b1 = rd_u8(code, i)? as f64;
                    i += 1;
                    ctx.stack.push(-(v as f64 - 251.0) * 256.0 - b1 - 108.0);
                } else {
                    let b = rd_u32(code, i)?;
                    i += 4;
                    ctx.stack.push(b as i32 as f64 / 65536.0);
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// GPOS / kern

#[derive(Clone)]
enum Coverage {
    Format1(Vec<u16>),
    Format2(Vec<(u16, u16, u16)>),
}

#[derive(Clone)]
enum ClassDef {
    Format1 { start: u16, classes: Vec<u16> },
    Format2(Vec<(u16, u16, u16)>),
}

struct GposSubtable {
    coverage: Coverage,
    pair_sets: Option<Vec<Vec<(u16, i16)>>>,
    class1: Option<ClassDef>,
    class2: Option<ClassDef>,
    class_records: Option<Vec<Vec<i16>>>,
}

struct GposLookup {
    lookup_type: u16,
    subtables: Vec<GposSubtable>,
}

struct LangSys {
    feature_indexes: Vec<u16>,
}

struct Script {
    default_lang_sys: Option<LangSys>,
}

struct Feature {
    lookup_list_indexes: Vec<u16>,
}

fn tag_string(d: &[u8], at: usize) -> PResult<String> {
    let b = rd_slice(d, at, 4)?;
    Ok(String::from_utf8_lossy(b).into_owned())
}

fn parse_coverage(d: &[u8], at: usize) -> PResult<Coverage> {
    let format = rd_u16(d, at)?;
    let count = rd_u16(d, at + 2)?;
    if format == 1 {
        let mut glyphs = Vec::with_capacity(count as usize);
        for i in 0..count {
            glyphs.push(rd_u16(d, at + 4 + i as usize * 2)?);
        }
        Ok(Coverage::Format1(glyphs))
    } else if format == 2 {
        let mut ranges = Vec::with_capacity(count as usize);
        for i in 0..count {
            let r = at + 4 + i as usize * 6;
            ranges.push((rd_u16(d, r)?, rd_u16(d, r + 2)?, rd_u16(d, r + 4)?));
        }
        Ok(Coverage::Format2(ranges))
    } else {
        Err("Coverage format must be 1 or 2.".to_string())
    }
}

fn parse_class_def(d: &[u8], at: usize) -> PResult<ClassDef> {
    let format = rd_u16(d, at)?;
    if format == 1 {
        let start = rd_u16(d, at + 2)?;
        let count = rd_u16(d, at + 4)?;
        let mut classes = Vec::with_capacity(count as usize);
        for i in 0..count {
            classes.push(rd_u16(d, at + 6 + i as usize * 2)?);
        }
        Ok(ClassDef::Format1 { start, classes })
    } else if format == 2 {
        let count = rd_u16(d, at + 2)?;
        let mut ranges = Vec::with_capacity(count as usize);
        for i in 0..count {
            let r = at + 4 + i as usize * 6;
            ranges.push((rd_u16(d, r)?, rd_u16(d, r + 2)?, rd_u16(d, r + 4)?));
        }
        Ok(ClassDef::Format2(ranges))
    } else {
        Err("ClassDef format must be 1 or 2.".to_string())
    }
}

fn parse_value_record(d: &[u8], pos: &mut usize, fmt: u16) -> PResult<Option<i16>> {
    let mut x_advance = None;
    for bit in [1u16, 2, 4, 8, 0x10, 0x20, 0x40, 0x80] {
        if fmt & bit != 0 {
            let v = rd_i16(d, *pos)?;
            *pos += 2;
            if bit == 4 {
                x_advance = Some(v);
            }
        }
    }
    Ok(x_advance)
}

fn parse_lang_sys(d: &[u8], at: usize) -> PResult<LangSys> {
    let _lookup_order = rd_u16(d, at)?;
    let _req_feature = rd_u16(d, at + 2)?;
    let count = rd_u16(d, at + 4)?;
    let mut feature_indexes = Vec::with_capacity(count as usize);
    for i in 0..count {
        feature_indexes.push(rd_u16(d, at + 6 + i as usize * 2)?);
    }
    Ok(LangSys { feature_indexes })
}

fn parse_script_list(d: &[u8], at: usize) -> PResult<Vec<(String, Script)>> {
    let count = rd_u16(d, at)?;
    let mut out = Vec::with_capacity(count as usize);
    for i in 0..count {
        let rec = at + 2 + i as usize * 6;
        let tag = tag_string(d, rec)?;
        let script_at = at + rd_u16(d, rec + 4)? as usize;
        let default_off = rd_u16(d, script_at)? as usize;
        let lang_count = rd_u16(d, script_at + 2)?;
        let default_lang_sys = if default_off != 0 {
            Some(parse_lang_sys(d, script_at + default_off)?)
        } else {
            None
        };
        let _ = lang_count;
        out.push((tag, Script { default_lang_sys }));
    }
    Ok(out)
}

fn parse_feature_list(d: &[u8], at: usize) -> PResult<Vec<(String, Feature)>> {
    let count = rd_u16(d, at)?;
    let mut out = Vec::with_capacity(count as usize);
    for i in 0..count {
        let rec = at + 2 + i as usize * 6;
        let tag = tag_string(d, rec)?;
        let feature_at = at + rd_u16(d, rec + 4)? as usize;
        let _params = rd_u16(d, feature_at)?;
        let lookup_count = rd_u16(d, feature_at + 2)?;
        let mut indexes = Vec::with_capacity(lookup_count as usize);
        for j in 0..lookup_count {
            indexes.push(rd_u16(d, feature_at + 4 + j as usize * 2)?);
        }
        out.push((
            tag,
            Feature {
                lookup_list_indexes: indexes,
            },
        ));
    }
    Ok(out)
}

fn parse_lookup_subtable(d: &[u8], sub_at: usize) -> PResult<GposSubtable> {
    let pos_format = rd_u16(d, sub_at)?;
    let coverage_at = sub_at + rd_u16(d, sub_at + 2)? as usize;
    let value_format1 = rd_u16(d, sub_at + 4)?;
    let value_format2 = rd_u16(d, sub_at + 6)?;
    let coverage = parse_coverage(d, coverage_at)?;
    if pos_format == 1 {
        let pair_set_count = rd_u16(d, sub_at + 8)?;
        let mut pair_sets = Vec::with_capacity(pair_set_count as usize);
        for i in 0..pair_set_count {
            let set_at = sub_at + rd_u16(d, sub_at + 10 + i as usize * 2)? as usize;
            let n = rd_u16(d, set_at)?;
            let mut records = Vec::with_capacity(n as usize);
            let mut p = set_at + 2;
            for _ in 0..n {
                let second = rd_u16(d, p)?;
                p += 2;
                let xa = parse_value_record(d, &mut p, value_format1)?.unwrap_or(0);
                let _ = parse_value_record(d, &mut p, value_format2)?;
                records.push((second, xa));
            }
            pair_sets.push(records);
        }
        Ok(GposSubtable {
            coverage,
            pair_sets: Some(pair_sets),
            class1: None,
            class2: None,
            class_records: None,
        })
    } else if pos_format == 2 {
        let class1_at = sub_at + rd_u16(d, sub_at + 8)? as usize;
        let class2_at = sub_at + rd_u16(d, sub_at + 10)? as usize;
        let class1 = parse_class_def(d, class1_at)?;
        let class2 = parse_class_def(d, class2_at)?;
        let class1_count = rd_u16(d, sub_at + 12)?;
        let class2_count = rd_u16(d, sub_at + 14)?;
        let mut p = sub_at + 16;
        let mut records = Vec::with_capacity(class1_count as usize);
        for _ in 0..class1_count {
            let mut row = Vec::with_capacity(class2_count as usize);
            for _ in 0..class2_count {
                let xa = parse_value_record(d, &mut p, value_format1)?.unwrap_or(0);
                let _ = parse_value_record(d, &mut p, value_format2)?;
                row.push(xa);
            }
            records.push(row);
        }
        Ok(GposSubtable {
            coverage,
            pair_sets: None,
            class1: Some(class1),
            class2: Some(class2),
            class_records: Some(records),
        })
    } else {
        Err("GPOS lookup type 2 format must be 1 or 2.".to_string())
    }
}

fn parse_lookup_list(d: &[u8], at: usize) -> PResult<Vec<GposLookup>> {
    let count = rd_u16(d, at)?;
    let mut out = Vec::with_capacity(count as usize);
    for i in 0..count {
        let lookup_at = at + rd_u16(d, at + 2 + i as usize * 2)? as usize;
        let lookup_type = rd_u16(d, lookup_at)?;
        let lookup_flag = rd_u16(d, lookup_at + 2)?;
        let sub_count = rd_u16(d, lookup_at + 4)?;
        let mut subtables = Vec::new();
        for j in 0..sub_count {
            let sub_at = lookup_at + rd_u16(d, lookup_at + 6 + j as usize * 2)? as usize;
            if lookup_type == 2 {
                subtables.push(parse_lookup_subtable(d, sub_at)?);
            }
        }
        if lookup_flag & 0x10 != 0 {
            let _mark_filtering_set = rd_u16(d, lookup_at + 6 + sub_count as usize * 2)?;
        }
        out.push(GposLookup {
            lookup_type,
            subtables,
        });
    }
    Ok(out)
}

fn search_range(ranges: &[(u16, u16, u16)], value: u16) -> Option<(u16, u16, u16)> {
    let mut imin = 0usize;
    let mut imax = ranges.len();
    while imin < imax {
        let imid = (imin + imax) >> 1;
        let start = ranges[imid].0;
        if start == value {
            return Some(ranges[imid]);
        } else if start < value {
            imin = imid + 1;
        } else {
            imax = imid;
        }
    }
    if imin > 0 {
        let range = ranges[imin - 1];
        if value > range.1 {
            return None;
        }
        return Some(range);
    }
    None
}

fn glyph_class(class_def: &ClassDef, glyph: u16) -> u16 {
    match class_def {
        ClassDef::Format1 { start, classes } => {
            if *start <= glyph && (glyph as usize) < *start as usize + classes.len() {
                classes[glyph as usize - *start as usize]
            } else {
                0
            }
        }
        ClassDef::Format2(ranges) => search_range(ranges, glyph).map(|r| r.2).unwrap_or(0),
    }
}

fn coverage_index(coverage: &Coverage, glyph: u16) -> Option<usize> {
    match coverage {
        Coverage::Format1(glyphs) => glyphs.binary_search(&glyph).ok(),
        Coverage::Format2(ranges) => {
            let r = search_range(ranges, glyph)?;
            Some((r.2 as u32 + glyph as u32 - r.0 as u32) as usize)
        }
    }
}

fn gpos_kerning(lookups: &[GposLookup], left: u32, right: u32) -> f64 {
    let left = left as u16;
    let right = right as u16;
    for lookup in lookups {
        for sub in &lookup.subtables {
            let Some(cov) = coverage_index(&sub.coverage, left) else {
                continue;
            };
            if let Some(pair_sets) = &sub.pair_sets {
                if let Some(set) = pair_sets.get(cov) {
                    for &(second, xa) in set {
                        if second == right {
                            return xa as f64;
                        }
                    }
                }
            } else if let (Some(c1), Some(c2), Some(records)) =
                (&sub.class1, &sub.class2, &sub.class_records)
            {
                let a = glyph_class(c1, left) as usize;
                let b = glyph_class(c2, right) as usize;
                if let Some(row) = records.get(a)
                    && let Some(&xa) = row.get(b)
                {
                    return xa as f64;
                }
                return 0.0;
            }
        }
    }
    0.0
}

fn default_script_name(scripts: &[(String, Script)]) -> Option<&str> {
    let mut has_latn = false;
    for (tag, _) in scripts {
        if tag == "DFLT" {
            return Some("DFLT");
        }
        if tag == "latn" {
            has_latn = true;
        }
    }
    if has_latn { Some("latn") } else { None }
}

fn kerning_lookup_indexes(
    scripts: &[(String, Script)],
    features: &[(String, Feature)],
) -> Vec<u16> {
    let script_name = default_script_name(scripts).unwrap_or("DFLT");
    let Some((_, script)) = scripts.iter().find(|(tag, _)| tag == script_name) else {
        return Vec::new();
    };
    let Some(lang) = &script.default_lang_sys else {
        return Vec::new();
    };
    for &idx in &lang.feature_indexes {
        let Some((tag, feature)) = features.get(idx as usize) else {
            continue;
        };
        if tag == "kern" {
            return feature.lookup_list_indexes.clone();
        }
    }
    Vec::new()
}

fn parse_gpos(d: &[u8], start: usize) -> PResult<Vec<GposLookup>> {
    let _version = rd_u32(d, start)?;
    let scripts_at = start + rd_u16(d, start + 4)? as usize;
    let features_at = start + rd_u16(d, start + 6)? as usize;
    let lookups_at = start + rd_u16(d, start + 8)? as usize;
    let scripts = parse_script_list(d, scripts_at)?;
    let features = parse_feature_list(d, features_at)?;
    let all_lookups = parse_lookup_list(d, lookups_at)?;
    let mut result = Vec::new();
    for idx in kerning_lookup_indexes(&scripts, &features) {
        if let Some(lookup) = all_lookups.get(idx as usize)
            && lookup.lookup_type == 2
        {
            result.push(GposLookup {
                lookup_type: 2,
                subtables: lookup
                    .subtables
                    .iter()
                    .map(|s| GposSubtable {
                        coverage: s.coverage.clone(),
                        pair_sets: s.pair_sets.clone(),
                        class1: s.class1.clone(),
                        class2: s.class2.clone(),
                        class_records: s.class_records.clone(),
                    })
                    .collect(),
            });
        }
    }
    Ok(result)
}

fn parse_kern(d: &[u8], start: usize) -> PResult<HashMap<(u32, u32), f64>> {
    let mut pairs = HashMap::new();
    let version = rd_u16(d, start)?;
    if version == 0 {
        let sub_version = rd_u16(d, start + 4)?;
        if sub_version != 0 {
            return Err("Unsupported kern sub-table version.".to_string());
        }
        let n_pairs = rd_u16(d, start + 10)?;
        let mut p = start + 18;
        for _ in 0..n_pairs {
            let left = rd_u16(d, p)? as u32;
            let right = rd_u16(d, p + 2)? as u32;
            let value = rd_i16(d, p + 4)? as f64;
            pairs.insert((left, right), value);
            p += 6;
        }
    } else if version == 1 {
        let n_tables = rd_u32(d, start + 4)?;
        let _ = n_tables;
        let coverage = rd_u16(d, start + 12)?;
        let sub_version = coverage & 0xFF;
        if sub_version == 0 {
            let n_pairs = rd_u16(d, start + 16)?;
            let mut p = start + 24;
            for _ in 0..n_pairs {
                let left = rd_u16(d, p)? as u32;
                let right = rd_u16(d, p + 2)? as u32;
                let value = rd_i16(d, p + 4)? as f64;
                pairs.insert((left, right), value);
                p += 6;
            }
        }
    } else {
        return Err(format!("Unsupported kern table version ({}).", version));
    }
    Ok(pairs)
}

// ---------------------------------------------------------------------------
// Font

enum Kerning {
    Gpos(Vec<GposLookup>),
    Kern(HashMap<(u32, u32), f64>),
}

pub struct Font {
    id: String,
    family: String,
    weight: u32,
    units_per_em: f64,
    ascender: f64,
    descender: f64,
    glyphs: Vec<Option<GlyphOutline>>,
    cmap: HashMap<u32, u32>,
    kerning: Kerning,
}

impl UiFont for Font {
    fn id(&self) -> &str {
        &self.id
    }
    fn family(&self) -> &str {
        &self.family
    }
    fn weight(&self) -> u32 {
        self.weight
    }
    fn units_per_em(&self) -> f64 {
        self.units_per_em
    }
    fn ascender(&self) -> f64 {
        self.ascender
    }
    fn descender(&self) -> f64 {
        self.descender
    }
    fn glyph(&self, code_point: u32) -> Option<&GlyphOutline> {
        let index = self.cmap.get(&code_point).copied().unwrap_or(0);
        if index == 0 {
            None
        } else {
            self.glyphs.get(index as usize).and_then(|g| g.as_ref())
        }
    }
    fn kerning(&self, left: u32, right: u32) -> f64 {
        match &self.kerning {
            Kerning::Gpos(lookups) => gpos_kerning(lookups, left, right),
            Kerning::Kern(pairs) => pairs.get(&(left, right)).copied().unwrap_or(0.0),
        }
    }
}

fn font_id(family: &str, weight: u32) -> String {
    format!("{}:{}", family, weight)
}

/// Parses font bytes with the built-in sfnt reader. Family and weight default to the names
/// table and OS/2 `usWeightClass`.
pub fn font_from_bytes(
    bytes: &[u8],
    family: Option<&str>,
    weight: Option<u32>,
) -> Result<Font, UaaError> {
    if crate::woff2::is_woff2(bytes) {
        return Err(fail(
            "WOFF2 must go through the registry or be decoded first",
        ));
    }
    font_from_sfnt(bytes, family, weight)
}

fn font_from_sfnt(
    bytes: &[u8],
    family: Option<&str>,
    weight: Option<u32>,
) -> Result<Font, UaaError> {
    let parsed = parse_sfnt(bytes);
    let parsed = match parsed {
        Ok(p) => p,
        Err(e) => return Err(fail(format!("font parse failed: {}", e))),
    };
    Ok(parsed.into_font(family, weight))
}

struct ParsedFont {
    tables: HashMap<String, Table>,
    data: Vec<u8>,
}

impl ParsedFont {
    fn table(&self, tag: &str) -> Option<Table> {
        self.tables.get(tag).copied()
    }

    fn into_font(self, family_override: Option<&str>, weight_override: Option<u32>) -> Font {
        let d = &self.data;
        let head = self.table("head").expect("head");
        let hhea = self.table("hhea").expect("hhea");
        let maxp = self.table("maxp").expect("maxp");
        let units_per_em = rd_u16(d, head.offset + 18).unwrap_or(1000) as f64;
        let ascender = rd_i16(d, hhea.offset + 4).unwrap_or(0) as f64;
        let descender = rd_i16(d, hhea.offset + 6).unwrap_or(0) as f64;
        let number_of_h_metrics = rd_u16(d, hhea.offset + 34).unwrap_or(0);
        let num_glyphs = rd_u16(d, maxp.offset + 4).unwrap_or(0) as usize;
        let index_to_loc_format = rd_i16(d, head.offset + 50).unwrap_or(0);

        let mut advances = vec![0.0f64; num_glyphs];
        if let Some(hmtx) = self.table("hmtx") {
            let mut at = hmtx.offset;
            let mut advance = 0u16;
            for (i, slot) in advances.iter_mut().enumerate() {
                if i < number_of_h_metrics as usize {
                    advance = rd_u16(d, at).unwrap_or(0);
                    at += 4;
                }
                *slot = advance as f64;
            }
        }

        let cmap = self
            .table("cmap")
            .and_then(|t| parse_cmap(d, t.offset).ok())
            .unwrap_or_default();

        let families = self
            .table("name")
            .map(|t| {
                let fam = english_name(d, t.offset, 1).unwrap_or_default();
                let preferred = english_name(d, t.offset, 16).unwrap_or_default();
                (fam, preferred)
            })
            .unwrap_or_default();
        let family = family_override.map(|s| s.to_string()).unwrap_or_else(|| {
            if !families.1.is_empty() {
                families.1.clone()
            } else {
                families.0.clone()
            }
        });
        let weight = weight_override.unwrap_or_else(|| {
            self.table("OS/2")
                .and_then(|t| rd_u16(d, t.offset + 4).ok())
                .map(|v| v as u32)
                .unwrap_or(400)
        });

        let mut glyphs: Vec<Option<GlyphOutline>> = vec![None; num_glyphs];
        if let (Some(glyf), Some(loca)) = (self.table("glyf"), self.table("loca")) {
            let mut offsets = Vec::with_capacity(num_glyphs + 1);
            for i in 0..=num_glyphs {
                let off = if index_to_loc_format == 0 {
                    rd_u16(d, loca.offset + i * 2).unwrap_or(0) as usize * 2
                } else {
                    rd_u32(d, loca.offset + i * 4).unwrap_or(0) as usize
                };
                offsets.push(off);
            }
            let mut builder = TtBuilder {
                d,
                glyf: glyf.offset,
                loca: offsets,
                cache: vec![None; num_glyphs],
            };
            for i in 0..num_glyphs {
                let cmd = match builder.points_for(i) {
                    Ok(points) => tt_commands(&points),
                    Err(_) => Vec::new(),
                };
                glyphs[i] = Some(GlyphOutline {
                    index: i as u32,
                    advance: advances[i],
                    contours: to_contours(&cmd),
                });
            }
        } else if let Some(cff_table) = self.table("CFF ") {
            let cff = parse_cff(d, cff_table.offset, num_glyphs).unwrap_or(CffFont {
                charstrings: Vec::new(),
                local_subrs: Vec::new(),
                local_bias: 0,
                global_subrs: Vec::new(),
                global_bias: 0,
            });
            for (i, code) in cff.charstrings.iter().enumerate() {
                let mut ctx = CharCtx {
                    commands: Vec::new(),
                    stack: Vec::new(),
                    n_stems: 0,
                    have_width: false,
                    open: false,
                    x: 0.0,
                    y: 0.0,
                };
                let _ = run_charstring(
                    code,
                    &mut ctx,
                    &cff.local_subrs,
                    cff.local_bias,
                    &cff.global_subrs,
                    cff.global_bias,
                );
                let advance = advances.get(i).copied().unwrap_or(0.0);
                glyphs[i] = Some(GlyphOutline {
                    index: i as u32,
                    advance,
                    contours: to_contours(&ctx.commands),
                });
            }
        }

        let kerning = if let Some(gpos) = self.table("GPOS") {
            Kerning::Gpos(parse_gpos(d, gpos.offset).unwrap_or_default())
        } else if let Some(kern) = self.table("kern") {
            Kerning::Kern(parse_kern(d, kern.offset).unwrap_or_default())
        } else {
            Kerning::Kern(HashMap::new())
        };

        Font {
            id: font_id(&family, weight),
            family,
            weight,
            units_per_em,
            ascender,
            descender,
            glyphs,
            cmap,
            kerning,
        }
    }
}

fn parse_sfnt(bytes: &[u8]) -> PResult<ParsedFont> {
    need(bytes, 0, 4)?;
    let sig = &bytes[0..4];
    let supported = sig == [0, 1, 0, 0] || sig == b"true" || sig == b"typ1" || sig == b"OTTO";
    if !supported {
        let text: String = sig.iter().map(|&b| char::from(b)).collect();
        return Err(format!("Unsupported OpenType signature {}", text));
    }
    let num_tables = rd_u16(bytes, 4)?;
    let mut tables = HashMap::new();
    for i in 0..num_tables {
        let rec = 12 + i as usize * 16;
        let tag = tag_string(bytes, rec)?;
        let offset = rd_u32(bytes, rec + 8)? as usize;
        let length = rd_u32(bytes, rec + 12)? as usize;
        need(bytes, offset, length)?;
        tables.insert(tag, Table { offset });
    }
    if !tables.contains_key("head") || !tables.contains_key("hhea") || !tables.contains_key("maxp")
    {
        return Err("Font is missing required tables".to_string());
    }
    if !tables.contains_key("cmap") {
        return Err("No valid cmap sub-tables found.".to_string());
    }
    if !((tables.contains_key("glyf") && tables.contains_key("loca"))
        || tables.contains_key("CFF "))
    {
        return Err("Font doesn't contain TrueType or CFF outlines.".to_string());
    }
    Ok(ParsedFont {
        tables,
        data: bytes.to_vec(),
    })
}
