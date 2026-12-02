//! WOFF2 transformed glyf/loca reconstruction (transform version 0, W3C WOFF2 spec sections 5.1 to 5.3).
//! Port of uaa `src/text/woff2Glyf.ts`.

use crate::common::{UaaError, UaaErrorCode};

const HEADER_SIZE: usize = 36;

const ON_CURVE: u8 = 0x01;
const X_SHORT: u8 = 0x02;
const Y_SHORT: u8 = 0x04;
const REPEAT: u8 = 0x08;
const X_SAME: u8 = 0x10;
const Y_SAME: u8 = 0x20;
const OVERLAP_SIMPLE: u8 = 0x40;

const ARG_1_AND_2_ARE_WORDS: u16 = 0x0001;
const WE_HAVE_A_SCALE: u16 = 0x0008;
const MORE_COMPONENTS: u16 = 0x0020;
const WE_HAVE_AN_X_AND_Y_SCALE: u16 = 0x0040;
const WE_HAVE_A_TWO_BY_TWO: u16 = 0x0080;
const WE_HAVE_INSTRUCTIONS: u16 = 0x0100;

fn fail(message: impl Into<String>) -> UaaError {
    UaaError::new(UaaErrorCode::FontLoad, "", message)
}

fn be_u16(d: &[u8], at: usize) -> u16 {
    ((d[at] as u16) << 8) | d[at + 1] as u16
}

fn be_u32(d: &[u8], at: usize) -> u32 {
    ((d[at] as u32) << 24)
        | ((d[at + 1] as u32) << 16)
        | ((d[at + 2] as u32) << 8)
        | d[at + 3] as u32
}

struct Stream<'a> {
    name: &'static str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Stream<'a> {
    fn new(name: &'static str, bytes: &'a [u8]) -> Self {
        Self {
            name,
            bytes,
            pos: 0,
        }
    }

    fn take(&mut self, n: usize, what: &str) -> Result<&'a [u8], UaaError> {
        if self.pos + n > self.bytes.len() {
            return Err(fail(format!(
                "truncated {} stream: {} needs {} bytes at {}, the stream has {}",
                self.name,
                what,
                n,
                self.pos,
                self.bytes.len()
            )));
        }
        let out = &self.bytes[self.pos..self.pos + n];
        self.pos += n;
        Ok(out)
    }

    fn u8(&mut self, what: &str) -> Result<u8, UaaError> {
        Ok(self.take(1, what)?[0])
    }

    fn u16(&mut self, what: &str) -> Result<u16, UaaError> {
        let b = self.take(2, what)?;
        Ok(((b[0] as u16) << 8) | b[1] as u16)
    }

    fn i16(&mut self, what: &str) -> Result<i16, UaaError> {
        Ok(self.u16(what)? as i16)
    }

    fn u255(&mut self, what: &str) -> Result<u16, UaaError> {
        let code = self.u8(what)?;
        if code == 253 {
            self.u16(what)
        } else if code == 255 {
            Ok(self.u8(what)? as u16 + 253)
        } else if code == 254 {
            Ok(self.u8(what)? as u16 + 506)
        } else {
            Ok(code as u16)
        }
    }
}

struct Writer {
    buf: Vec<u8>,
}

impl Writer {
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(1024),
        }
    }

    fn len(&self) -> usize {
        self.buf.len()
    }

    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    fn u16(&mut self, v: u16) {
        self.buf.push((v >> 8) as u8);
        self.buf.push(v as u8);
    }

    fn bytes(&mut self, b: &[u8]) {
        self.buf.extend_from_slice(b);
    }

    fn pad(&mut self, align: usize) {
        while !self.buf.len().is_multiple_of(align) {
            self.u8(0);
        }
    }

    fn result(self) -> Vec<u8> {
        self.buf
    }
}

fn with_sign(flag: u8, base: i32) -> i32 {
    if flag & 1 != 0 { base } else { -base }
}

struct Triplet {
    dx: i32,
    dy: i32,
    on_curve: bool,
}

fn read_triplet(flag_byte: u8, glyph: &mut Stream<'_>) -> Result<Triplet, UaaError> {
    let flag = flag_byte & 0x7f;
    let on_curve = (flag_byte & 0x80) == 0;
    let (dx, dy);
    if flag < 10 {
        dx = 0;
        dy = with_sign(
            flag,
            (((flag as i32) & 14) << 7) + glyph.u8("a point")? as i32,
        );
    } else if flag < 20 {
        dx = with_sign(
            flag,
            ((((flag as i32) - 10) & 14) << 7) + glyph.u8("a point")? as i32,
        );
        dy = 0;
    } else if flag < 84 {
        let b0 = flag as i32 - 20;
        let b1 = glyph.u8("a point")? as i32;
        dx = with_sign(flag, 1 + (b0 & 0x30) + (b1 >> 4));
        dy = with_sign(flag >> 1, 1 + ((b0 & 0x0c) << 2) + (b1 & 0x0f));
    } else if flag < 120 {
        let b0 = flag as i32 - 84;
        let b = glyph.take(2, "a point")?;
        dx = with_sign(flag, 1 + ((b0 / 12) << 8) + b[0] as i32);
        dy = with_sign(flag >> 1, 1 + (((b0 % 12) >> 2) << 8) + b[1] as i32);
    } else if flag < 124 {
        let b = glyph.take(3, "a point")?;
        dx = with_sign(flag, ((b[0] as i32) << 4) + (b[1] as i32 >> 4));
        dy = with_sign(flag >> 1, (((b[1] as i32) & 0x0f) << 8) + b[2] as i32);
    } else {
        let b = glyph.take(4, "a point")?;
        dx = with_sign(flag, ((b[0] as i32) << 8) + b[1] as i32);
        dy = with_sign(flag >> 1, ((b[2] as i32) << 8) + b[3] as i32);
    }
    Ok(Triplet { dx, dy, on_curve })
}

fn write_bbox(out: &mut Writer, bbox: [i16; 4]) {
    for v in bbox {
        out.u16(v as u16);
    }
}

fn write_simple_points(out: &mut Writer, xs: &[i32], ys: &[i32], on: &[bool], overlap: bool) {
    let mut flags: Vec<u8> = Vec::with_capacity(xs.len());
    let mut xb = Writer::new();
    let mut yb = Writer::new();
    let mut px = 0i32;
    let mut py = 0i32;
    for i in 0..xs.len() {
        let mut f = if on[i] { ON_CURVE } else { 0 };
        if i == 0 && overlap {
            f |= OVERLAP_SIMPLE;
        }
        let dx = xs[i] - px;
        let dy = ys[i] - py;
        px = xs[i];
        py = ys[i];
        if dx == 0 {
            f |= X_SAME;
        } else if dx > -256 && dx < 256 {
            f |= X_SHORT | if dx > 0 { X_SAME } else { 0 };
            xb.u8(dx.unsigned_abs() as u8);
        } else {
            xb.u16(dx as u16);
        }
        if dy == 0 {
            f |= Y_SAME;
        } else if dy > -256 && dy < 256 {
            f |= Y_SHORT | if dy > 0 { Y_SAME } else { 0 };
            yb.u8(dy.unsigned_abs() as u8);
        } else {
            yb.u16(dy as u16);
        }
        flags.push(f);
    }
    let mut i = 0;
    while i < flags.len() {
        let mut run = 1;
        while i + run < flags.len() && flags[i + run] == flags[i] && run < 256 {
            run += 1;
        }
        if run > 1 {
            out.u8(flags[i] | REPEAT);
            out.u8((run - 1) as u8);
        } else {
            out.u8(flags[i]);
        }
        i += run;
    }
    out.bytes(&xb.result());
    out.bytes(&yb.result());
}

fn composite_length(composite: &mut Stream<'_>) -> Result<(usize, bool), UaaError> {
    let start = composite.pos;
    let mut instructions = false;
    let mut more = true;
    while more {
        let flags = composite.u16("a component")?;
        composite.u16("a component")?;
        let mut n = if flags & ARG_1_AND_2_ARE_WORDS != 0 {
            4
        } else {
            2
        };
        if flags & WE_HAVE_A_SCALE != 0 {
            n += 2;
        } else if flags & WE_HAVE_AN_X_AND_Y_SCALE != 0 {
            n += 4;
        } else if flags & WE_HAVE_A_TWO_BY_TWO != 0 {
            n += 8;
        }
        composite.take(n, "a component")?;
        if flags & WE_HAVE_INSTRUCTIONS != 0 {
            instructions = true;
        }
        more = flags & MORE_COMPONENTS != 0;
    }
    Ok((composite.pos - start, instructions))
}

/// Plain `glyf` and `loca` bytes rebuilt from a transformed glyf stream.
pub struct GlyfLoca {
    pub glyf: Vec<u8>,
    pub loca: Vec<u8>,
}

/// Port of uaa `reconstructGlyfLoca`.
pub fn reconstruct_glyf_loca(
    transformed: &[u8],
    loca_orig_length: u32,
) -> Result<GlyfLoca, UaaError> {
    if transformed.len() < HEADER_SIZE {
        return Err(fail(format!(
            "bad glyf transform: {} bytes, the header needs {}",
            transformed.len(),
            HEADER_SIZE
        )));
    }
    let option_flags = be_u16(transformed, 2);
    let num_glyphs = be_u16(transformed, 4) as usize;
    let index_format = be_u16(transformed, 6);
    if index_format > 1 {
        return Err(fail(format!(
            "bad glyf transform: indexFormat {}, must be 0 or 1",
            index_format
        )));
    }
    let expected_loca = (num_glyphs + 1) * if index_format != 0 { 4 } else { 2 };
    if loca_orig_length as usize != expected_loca {
        return Err(fail(format!(
            "bad glyf transform: 'loca' origLength {}, {} glyphs with indexFormat {} need {}",
            loca_orig_length, num_glyphs, index_format, expected_loca
        )));
    }
    let mut at = HEADER_SIZE;
    let mut sizes = [0usize; 7];
    let names = [
        "nContour",
        "nPoints",
        "flag",
        "glyph",
        "composite",
        "bbox",
        "instruction",
    ];
    for (i, name) in names.iter().enumerate() {
        let size = be_u32(transformed, 8 + 4 * i) as usize;
        if at + size > transformed.len() {
            return Err(fail(format!(
                "truncated glyf transform: the {} stream ({} bytes at {}) runs past the {}-byte table",
                name,
                size,
                at,
                transformed.len()
            )));
        }
        sizes[i] = size;
        at += size;
    }
    let mut offsets_at = HEADER_SIZE;
    let mut n_contour = Stream::new("nContour", {
        let d = &transformed[offsets_at..offsets_at + sizes[0]];
        offsets_at += sizes[0];
        d
    });
    let mut n_points = Stream::new("nPoints", {
        let d = &transformed[offsets_at..offsets_at + sizes[1]];
        offsets_at += sizes[1];
        d
    });
    let mut flag_stream = Stream::new("flag", {
        let d = &transformed[offsets_at..offsets_at + sizes[2]];
        offsets_at += sizes[2];
        d
    });
    let mut glyph = Stream::new("glyph", {
        let d = &transformed[offsets_at..offsets_at + sizes[3]];
        offsets_at += sizes[3];
        d
    });
    let mut composite = Stream::new("composite", {
        let d = &transformed[offsets_at..offsets_at + sizes[4]];
        offsets_at += sizes[4];
        d
    });
    let mut bbox_stream = Stream::new("bbox", {
        let d = &transformed[offsets_at..offsets_at + sizes[5]];
        offsets_at += sizes[5];
        d
    });
    let mut instruction = Stream::new("instruction", {
        (&transformed[offsets_at..offsets_at + sizes[6]]) as _
    });

    let bitmap_size = 4 * num_glyphs.div_ceil(32);
    let bbox_bitmap = bbox_stream.take(bitmap_size, "the bboxBitmap")?;
    let overlap_bitmap: Option<&[u8]> = if option_flags & 1 != 0 {
        let size = (num_glyphs + 7) >> 3;
        if at + size > transformed.len() {
            return Err(fail(format!(
                "truncated glyf transform: the overlapSimpleBitmap needs {} bytes at {}",
                size, at
            )));
        }
        Some(&transformed[at..at + size])
    } else {
        None
    };
    let bit = |bits: &[u8], i: usize| -> bool { (bits[i >> 3] & (0x80 >> (i & 7))) != 0 };

    let mut glyf = Writer::new();
    let mut offsets: Vec<usize> = Vec::with_capacity(num_glyphs + 1);
    for g in 0..num_glyphs {
        offsets.push(glyf.len());
        let n_contours = n_contour.i16(&format!("glyph {} nContours", g))?;
        let has_bbox = bit(bbox_bitmap, g);
        if n_contours == 0 {
            if has_bbox {
                return Err(fail(format!(
                    "bad glyf transform: empty glyph {} has a bbox",
                    g
                )));
            }
            continue;
        }
        if n_contours == -1 {
            if !has_bbox {
                return Err(fail(format!(
                    "bad glyf transform: composite glyph {} has no bbox",
                    g
                )));
            }
            let bbox = [
                bbox_stream.i16(&format!("glyph {} bbox", g))?,
                bbox_stream.i16(&format!("glyph {} bbox", g))?,
                bbox_stream.i16(&format!("glyph {} bbox", g))?,
                bbox_stream.i16(&format!("glyph {} bbox", g))?,
            ];
            let start = composite.pos;
            let (length, instructions) = composite_length(&mut composite)?;
            glyf.u16(0xffff);
            write_bbox(&mut glyf, bbox);
            glyf.bytes(&composite.bytes[start..start + length]);
            if instructions {
                let n = glyph.u255(&format!("glyph {} instructionLength", g))?;
                glyf.u16(n);
                glyf.bytes(instruction.take(n as usize, &format!("glyph {} instructions", g))?);
            }
        } else if n_contours > 0 {
            let mut ends: Vec<u16> = Vec::with_capacity(n_contours as usize);
            let mut total = 0u32;
            for _ in 0..n_contours {
                total += n_points.u255(&format!("glyph {} nPoints", g))? as u32;
                ends.push((total - 1) as u16);
            }
            if total > 0xffff {
                return Err(fail(format!(
                    "bad glyf transform: glyph {} has {} points",
                    g, total
                )));
            }
            let flags = flag_stream.take(total as usize, &format!("glyph {} flags", g))?;
            let mut xs: Vec<i32> = Vec::with_capacity(total as usize);
            let mut ys: Vec<i32> = Vec::with_capacity(total as usize);
            let mut on: Vec<bool> = Vec::with_capacity(total as usize);
            let mut x = 0i32;
            let mut y = 0i32;
            for &f in flags {
                let t = read_triplet(f, &mut glyph)?;
                x += t.dx;
                y += t.dy;
                xs.push(x);
                ys.push(y);
                on.push(t.on_curve);
            }
            let n_instr = glyph.u255(&format!("glyph {} instructionLength", g))?;
            let instr = instruction.take(n_instr as usize, &format!("glyph {} instructions", g))?;
            let bbox = if has_bbox {
                [
                    bbox_stream.i16(&format!("glyph {} bbox", g))?,
                    bbox_stream.i16(&format!("glyph {} bbox", g))?,
                    bbox_stream.i16(&format!("glyph {} bbox", g))?,
                    bbox_stream.i16(&format!("glyph {} bbox", g))?,
                ]
            } else {
                let min_x = *xs.iter().min().unwrap();
                let min_y = *ys.iter().min().unwrap();
                let max_x = *xs.iter().max().unwrap();
                let max_y = *ys.iter().max().unwrap();
                [min_x as i16, min_y as i16, max_x as i16, max_y as i16]
            };
            glyf.u16(n_contours as u16);
            write_bbox(&mut glyf, bbox);
            for e in ends {
                glyf.u16(e);
            }
            glyf.u16(n_instr);
            glyf.bytes(instr);
            write_simple_points(
                &mut glyf,
                &xs,
                &ys,
                &on,
                overlap_bitmap.is_some_and(|b| bit(b, g)),
            );
        } else {
            return Err(fail(format!(
                "bad glyf transform: glyph {} has nContours {}",
                g, n_contours
            )));
        }
        glyf.pad(if index_format != 0 { 4 } else { 2 });
    }
    offsets.push(glyf.len());
    if index_format == 0 && glyf.len() > 0x1ffff {
        return Err(fail(format!(
            "bad glyf transform: {} bytes of glyf do not fit short loca",
            glyf.len()
        )));
    }
    let mut loca = Writer::new();
    for o in offsets {
        if index_format != 0 {
            loca.u16((o >> 16) as u16);
            loca.u16((o & 0xffff) as u16);
        } else {
            loca.u16((o >> 1) as u16);
        }
    }
    Ok(GlyfLoca {
        glyf: glyf.result(),
        loca: loca.result(),
    })
}
