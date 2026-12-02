//! WOFF2 container to plain sfnt bytes that opentype.js parses.
//! Port of uaa `src/text/woff2.ts`. The caller supplies the Brotli decompressor.

use std::collections::{HashMap, HashSet};

use crate::common::{UaaError, UaaErrorCode};
use crate::woff2_glyf::reconstruct_glyf_loca;

const SIGNATURE: u32 = 0x774f4632; // 'wOF2'
const FLAVOR_TTCF: u32 = 0x74746366; // 'ttcf'
const HEADER_SIZE: usize = 48;
const GLYF_LOCA_NULL: u8 = 3;

/// Decompresses one complete Brotli stream.
pub type BrotliDecompress<'a> = dyn Fn(&[u8]) -> Result<Vec<u8>, String> + 'a;

const KNOWN_TAGS: [&str; 63] = [
    "cmap", "head", "hhea", "hmtx", "maxp", "name", "OS/2", "post", "cvt ", "fpgm", "glyf", "loca",
    "prep", "CFF ", "VORG", "EBDT", "EBLC", "gasp", "hdmx", "kern", "LTSH", "PCLT", "VDMX", "vhea",
    "vmtx", "BASE", "GDEF", "GPOS", "GSUB", "EBSC", "JSTF", "MATH", "CBDT", "CBLC", "COLR", "CPAL",
    "SVG ", "sbix", "acnt", "avar", "bdat", "bloc", "bsln", "cvar", "fdsc", "feat", "fmtx", "fvar",
    "gvar", "hsty", "just", "lcar", "mort", "morx", "opbd", "prop", "trak", "Zapf", "Silf", "Glat",
    "Gloc", "Feat", "Sill",
];

fn fail(message: impl Into<String>) -> UaaError {
    UaaError::new(UaaErrorCode::FontLoad, "", message)
}

fn tag_text(v: u32) -> String {
    let mut s = String::with_capacity(4);
    for shift in [24u32, 16, 8, 0] {
        s.push(char::from(((v >> shift) & 0xff) as u8));
    }
    s
}

fn tag_value(tag: &str) -> u32 {
    let b = tag.as_bytes();
    ((b[0] as u32) << 24) | ((b[1] as u32) << 16) | ((b[2] as u32) << 8) | b[3] as u32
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

fn put_u16(d: &mut [u8], at: usize, v: u16) {
    d[at] = (v >> 8) as u8;
    d[at + 1] = v as u8;
}

fn put_u32(d: &mut [u8], at: usize, v: u32) {
    d[at] = (v >> 24) as u8;
    d[at + 1] = (v >> 16) as u8;
    d[at + 2] = (v >> 8) as u8;
    d[at + 3] = v as u8;
}

/// True when the bytes start with the `wOF2` signature.
pub fn is_woff2(bytes: &[u8]) -> bool {
    bytes.len() >= 4 && be_u32(bytes, 0) == SIGNATURE
}

struct DirEntry {
    tag: String,
    orig_length: u32,
    stream_length: u32,
    transformed: bool,
}

struct DirReader<'a> {
    view: &'a [u8],
    pos: usize,
}

impl<'a> DirReader<'a> {
    fn new(view: &'a [u8], pos: usize) -> Self {
        Self { view, pos }
    }

    fn need(&self, n: usize, what: &str) -> Result<(), UaaError> {
        if self.pos + n > self.view.len() {
            return Err(fail(format!(
                "truncated directory: {} at byte {} runs past the end of the {}-byte file",
                what,
                self.pos,
                self.view.len()
            )));
        }
        Ok(())
    }

    fn u8(&mut self, what: &str) -> Result<u8, UaaError> {
        self.need(1, what)?;
        let v = self.view[self.pos];
        self.pos += 1;
        Ok(v)
    }

    fn u32(&mut self, what: &str) -> Result<u32, UaaError> {
        self.need(4, what)?;
        let v = be_u32(self.view, self.pos);
        self.pos += 4;
        Ok(v)
    }

    fn base128(&mut self, what: &str) -> Result<u32, UaaError> {
        let mut value: u64 = 0;
        for i in 0..5 {
            let at = self.pos;
            let byte = self.u8(what)?;
            if i == 0 && byte == 0x80 {
                return Err(fail(format!(
                    "bad UIntBase128 in {} at byte {}: leading zero",
                    what, at
                )));
            }
            if value > 0x1ffffff {
                return Err(fail(format!(
                    "bad UIntBase128 in {} at byte {}: exceeds 32 bits",
                    what, at
                )));
            }
            value = value * 128 + (byte & 0x7f) as u64;
            if byte & 0x80 == 0 {
                return Ok(value as u32);
            }
        }
        Err(fail(format!(
            "bad UIntBase128 in {} at byte {}: longer than 5 bytes",
            what,
            self.pos - 5
        )))
    }
}

fn read_directory(r: &mut DirReader<'_>, num_tables: u16) -> Result<Vec<DirEntry>, UaaError> {
    let mut out = Vec::with_capacity(num_tables as usize);
    let mut seen: HashSet<String> = HashSet::new();
    for i in 0..num_tables {
        let what = format!("table {}", i);
        let flags = r.u8(&format!("{} flags", what))?;
        let index = flags & 0x3f;
        let transform_version = flags >> 6;
        let tag = if index == 63 {
            tag_text(r.u32(&format!("{} tag", what))?)
        } else {
            KNOWN_TAGS[index as usize].to_string()
        };
        if seen.contains(&tag) {
            return Err(fail(format!("duplicate table '{}' in the directory", tag)));
        }
        seen.insert(tag.clone());
        let orig_length = r.base128(&format!("'{}' origLength", tag))?;
        let glyf_or_loca = tag == "glyf" || tag == "loca";
        let transformed = if glyf_or_loca {
            transform_version != GLYF_LOCA_NULL
        } else {
            transform_version != 0
        };
        let mut stream_length = orig_length;
        if transformed {
            stream_length = r.base128(&format!("'{}' transformLength", tag))?;
            if glyf_or_loca && transform_version != 0 {
                return Err(fail(format!(
                    "table '{}' uses unknown transform version {}",
                    tag, transform_version
                )));
            }
            if !(glyf_or_loca || tag == "hmtx" && transform_version == 1) {
                return Err(fail(format!(
                    "table '{}' uses unknown transform version {}",
                    tag, transform_version
                )));
            }
            if tag == "loca" && stream_length != 0 {
                return Err(fail(format!(
                    "transformed 'loca' must have transformLength 0, got {}",
                    stream_length
                )));
            }
        }
        out.push(DirEntry {
            tag,
            orig_length,
            stream_length,
            transformed,
        });
    }
    Ok(out)
}

fn checksum(data: &[u8], offset: usize, length: usize) -> u32 {
    let mut sum: u32 = 0;
    let end = offset + length;
    let mut i = offset;
    while i + 4 <= end {
        sum = sum.wrapping_add(be_u32(data, i));
        i += 4;
    }
    if i < end {
        let mut last: u32 = 0;
        for k in 0..4 {
            let byte = if i + k < end { data[i + k] } else { 0 };
            last = (last << 8) | byte as u32;
        }
        sum = sum.wrapping_add(last);
    }
    sum
}

fn build_sfnt(flavor: u32, tables: &HashMap<String, Vec<u8>>) -> Vec<u8> {
    let mut tags: Vec<String> = tables.keys().cloned().collect();
    tags.sort_by_key(|t| tag_value(t));
    let n = tags.len();
    let dir_size = 12 + 16 * n;
    let mut size = dir_size;
    for tag in &tags {
        size += (tables[tag].len() + 3) & !3;
    }
    let mut out = vec![0u8; size];
    let mut pow = 1usize;
    let mut log = 0u16;
    while pow * 2 <= n {
        pow *= 2;
        log += 1;
    }
    put_u32(&mut out, 0, flavor);
    put_u16(&mut out, 4, n as u16);
    put_u16(&mut out, 6, (pow * 16) as u16);
    put_u16(&mut out, 8, log);
    put_u16(&mut out, 10, (n * 16 - pow * 16) as u16);
    let mut offset = dir_size;
    let mut head_offset: Option<usize> = None;
    for (i, tag) in tags.iter().enumerate() {
        let data = &tables[tag];
        out[offset..offset + data.len()].copy_from_slice(data);
        if tag == "head" {
            head_offset = Some(offset);
            put_u32(&mut out, offset + 8, 0);
        }
        let rec = 12 + 16 * i;
        let sum = checksum(&out, offset, data.len());
        put_u32(&mut out, rec, tag_value(tag));
        put_u32(&mut out, rec + 4, sum);
        put_u32(&mut out, rec + 8, offset as u32);
        put_u32(&mut out, rec + 12, data.len() as u32);
        offset += (data.len() + 3) & !3;
    }
    let head_offset = head_offset.expect("directory guarantees a head table");
    let adj = 0xb1b0afbau32.wrapping_sub(checksum(&out, 0, size));
    put_u32(&mut out, head_offset + 8, adj);
    out
}

/// Decodes a WOFF2 file into sfnt bytes (TrueType or CFF flavour) for opentype.js.
/// `decompress` inflates the single Brotli stream. Every malformed input returns FONT_LOAD.
pub fn decode_woff2(bytes: &[u8], decompress: &BrotliDecompress<'_>) -> Result<Vec<u8>, UaaError> {
    let file = bytes;
    let size = file.len();
    if size < 4 || be_u32(file, 0) != SIGNATURE {
        let got = if size < 4 {
            format!("{} bytes", size)
        } else {
            format!("'{}'", tag_text(be_u32(file, 0)))
        };
        return Err(fail(format!("bad signature: expected 'wOF2', got {}", got)));
    }
    if size < HEADER_SIZE {
        return Err(fail(format!(
            "truncated header: {} bytes, the WOFF2 header needs {}",
            size, HEADER_SIZE
        )));
    }
    let flavor = be_u32(file, 4);
    let length = be_u32(file, 8);
    let num_tables = be_u16(file, 12);
    let reserved = be_u16(file, 14);
    let total_compressed_size = be_u32(file, 20);
    let meta_offset = be_u32(file, 28);
    let meta_length = be_u32(file, 32);
    let priv_offset = be_u32(file, 40);
    let priv_length = be_u32(file, 44);
    if length as usize != size {
        return Err(fail(format!(
            "length mismatch: header length {}, file has {} bytes",
            length, size
        )));
    }
    if reserved != 0 {
        return Err(fail(format!(
            "bad header: reserved field is {}, must be 0",
            reserved
        )));
    }
    if num_tables == 0 {
        return Err(fail("bad header: numTables is 0"));
    }
    if flavor == FLAVOR_TTCF {
        return Err(fail("font collections (ttcf flavor) are not supported"));
    }

    let mut r = DirReader::new(file, HEADER_SIZE);
    let dir = read_directory(&mut r, num_tables)?;
    if !dir.iter().any(|t| t.tag == "head") {
        return Err(fail("missing 'head' table"));
    }
    let glyf = dir.iter().find(|t| t.tag == "glyf");
    let loca = dir.iter().find(|t| t.tag == "loca");
    let glyf_transformed = glyf.is_some_and(|t| t.transformed);
    let loca_transformed = loca.is_some_and(|t| t.transformed);
    if glyf_transformed != loca_transformed || glyf.is_some() != loca.is_some() {
        return Err(fail(
            "glyf/loca mismatch: both tables must be present and share one transform",
        ));
    }

    let data_start = r.pos;
    let data_end = data_start as u64 + total_compressed_size as u64;
    if data_end > size as u64 {
        return Err(fail(format!(
            "truncated compressed data: {} bytes from byte {} run past the end of the {}-byte file",
            total_compressed_size, data_start, size
        )));
    }
    let data_end = data_end as usize;
    let mut tail = data_end;
    let mut block = |name: &str, offset: u32, len: u32| -> Result<(), UaaError> {
        if offset == 0 && len == 0 {
            return Ok(());
        }
        let offset = offset as usize;
        let len = len as usize;
        if offset < ((tail + 3) & !3) || !offset.is_multiple_of(4) || offset + len > size {
            return Err(fail(format!(
                "bad {} block: offset {} length {} (data ends at {}, file has {} bytes)",
                name, offset, len, tail, size
            )));
        }
        tail = offset + len;
        Ok(())
    };
    block("metadata", meta_offset, meta_length)?;
    block("private", priv_offset, priv_length)?;
    if size - tail > 3 {
        return Err(fail(format!(
            "length mismatch: {} unexpected bytes after the last block",
            size - tail
        )));
    }

    let stream = decompress(&file[data_start..data_end])
        .map_err(|e| fail(format!("Brotli failure: {}", e)))?;
    let expected: u64 = dir.iter().map(|t| t.stream_length as u64).sum();
    if stream.len() as u64 != expected {
        return Err(fail(format!(
            "length mismatch: Brotli output is {} bytes, the table directory needs {}",
            stream.len(),
            expected
        )));
    }

    let mut tables: HashMap<String, Vec<u8>> = HashMap::with_capacity(dir.len());
    let mut at = 0usize;
    for t in &dir {
        let end = at + t.stream_length as usize;
        tables.insert(t.tag.clone(), stream[at..end].to_vec());
        at = end;
    }
    if glyf.is_some_and(|t| t.transformed)
        && let Some(loca) = loca
    {
        let plain = reconstruct_glyf_loca(&tables["glyf"], loca.orig_length)?;
        tables.insert("glyf".to_string(), plain.glyf);
        tables.insert("loca".to_string(), plain.loca);
    }
    if dir.iter().any(|t| t.tag == "hmtx" && t.transformed) {
        return Err(fail("transformed hmtx not decoded"));
    }
    let head = &tables["head"];
    if head.len() < 12 {
        return Err(fail(format!(
            "bad 'head' table: {} bytes, needs at least 12",
            head.len()
        )));
    }
    // Keep the decompressed stream alive only through the table copies.
    Ok(build_sfnt(flavor, &tables))
}

/// The Brotli-compressed table stream of a WOFF2 file: hosts inflate it themselves (the platform's `DecompressionStream` is
/// asynchronous) and hand the result back, so no Brotli decoder is linked into the wasm.
pub fn woff2_compressed_stream(bytes: &[u8]) -> Result<Vec<u8>, UaaError> {
    let captured = std::cell::RefCell::new(None);
    let r = decode_woff2(bytes, &|s| {
        *captured.borrow_mut() = Some(s.to_vec());
        Err("captured".to_string())
    });
    match captured.into_inner() {
        Some(s) => Ok(s),
        None => Err(r.err().expect("no stream means a header error")),
    }
}
