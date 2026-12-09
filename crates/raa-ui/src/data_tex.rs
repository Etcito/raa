//! The texture-backed data mode, for devices without storage buffers (WebGL2's downlevel limits).
//!
//! Every read-only storage array of the uaa shaders becomes a 2D data texture [`DATA_WIDTH`] texels
//! wide, read with `textureLoad` (never sampled). Scalar arrays (`array<f32|u32|i32>`) are `R32Uint`,
//! one word per texel, the float and signed values bitcast; struct arrays (the item instances, the
//! glyphs) are `Rgba32Uint`, four words per texel, one record every `stride / 4` texels. Word `i` of an
//! array lives at texel `(i % DATA_WIDTH, i / DATA_WIDTH)`.
//!
//! The WGSL keeps one source: [`texture_source`] rewrites uaa's verbatim text, replacing each storage
//! declaration by a texture declaration plus an accessor `<name>_at(i)` (a record constructor for a
//! struct array) and every `<name>[i]` by `<name>_at(i)`, so the drawing code is shared byte for byte.
/// The width of every data texture, in texels (WebGL2 guarantees a 2048 texture dimension).
pub const DATA_WIDTH: u32 = 2048;

/// The data-texture variant of a shader that binds read-only storage arrays (see the module docs).
/// Errors name a declaration the rewrite does not understand.
pub fn texture_source(src: &str) -> Result<String, String> {
    let mut out = String::with_capacity(src.len() + 4096);
    out.push_str(&format!("const RAA_DATA_W = {DATA_WIDTH}u;\n\n"));
    let mut names = Vec::new();
    for line in src.lines() {
        match storage_decl(line) {
            Some((prefix, name, ty)) => {
                out.push_str(&accessor(src, prefix, name, ty)?);
                names.push(name);
            }
            None => out.push_str(line),
        }
        out.push('\n');
    }
    for name in names {
        out = index_to_call(&out, name)?;
    }
    Ok(out)
}

/// `(prefix "@group(g) @binding(b) ", name, element type)` of a read-only storage array line.
fn storage_decl(line: &str) -> Option<(&str, &str, &str)> {
    let at = line.find("var<storage, read> ")?;
    let prefix = &line[..at];
    let rest = &line[at + "var<storage, read> ".len()..];
    let (name, ty) = rest.split_once(':')?;
    let ty = ty.trim().strip_prefix("array<")?.strip_suffix(">;")?;
    Some((prefix, name.trim(), ty.trim()))
}

fn texel(tex: &str, word: &str) -> String {
    format!("textureLoad({tex}, vec2i(i32(({word}) % RAA_DATA_W), i32(({word}) / RAA_DATA_W)), 0)")
}

/// The declaration and accessor that replace one storage array.
fn accessor(src: &str, prefix: &str, name: &str, ty: &str) -> Result<String, String> {
    let tex = format!("{name}_tex");
    let decl = format!("{prefix}var {tex}: texture_2d<u32>;\n");
    let scalar = |conv: &str| {
        format!(
            "{decl}fn {name}_at(i: u32) -> {ty} {{ return {conv}({}.x); }}",
            texel(&tex, "i")
        )
    };
    match ty {
        "u32" => return Ok(scalar("")),
        "f32" => return Ok(scalar("bitcast<f32>")),
        "i32" => return Ok(scalar("bitcast<i32>")),
        _ => {}
    }
    let fields = struct_fields(src, ty)?;
    let layout = struct_layout(&fields)?;
    let texels = layout.stride / 4;
    let mut f = format!("{decl}fn {name}_at(i: u32) -> {ty} {{\n  let b = i * {texels}u;\n");
    for k in 0..texels {
        f.push_str(&format!(
            "  let t{k} = {};\n",
            texel(&tex, &format!("b + {k}u"))
        ));
    }
    let args: Vec<String> = fields
        .iter()
        .zip(&layout.offsets)
        .map(|((_, ty), &word)| field_expr(ty, word))
        .collect::<Result<_, _>>()?;
    f.push_str(&format!("  return {ty}({});\n}}", args.join(", ")));
    Ok(f)
}

/// The `(name, type)` fields of `struct <ty> { ... }` in `src`.
fn struct_fields<'a>(src: &'a str, ty: &str) -> Result<Vec<(&'a str, &'a str)>, String> {
    let head = format!("struct {ty} {{");
    let start = src.find(&head).ok_or_else(|| format!("no struct {ty}"))? + head.len();
    let len = src[start..]
        .find('}')
        .ok_or_else(|| format!("unterminated struct {ty}"))?;
    src[start..start + len]
        .split(',')
        .map(str::trim)
        .filter(|f| !f.is_empty())
        .map(|f| {
            f.split_once(':')
                .map(|(n, t)| (n.trim(), t.trim()))
                .ok_or_else(|| format!("struct {ty}: field `{f}`"))
        })
        .collect()
}

struct Layout {
    offsets: Vec<u32>,
    stride: u32,
}

/// Words and alignment (in words) of a host-shareable field type the accessor can rebuild.
fn field_size(ty: &str) -> Option<(u32, u32)> {
    match ty {
        "u32" | "i32" | "f32" => Some((1, 1)),
        "vec2f" | "vec2u" | "vec2i" => Some((2, 2)),
        "vec4f" | "vec4u" | "vec4i" => Some((4, 4)),
        _ => None,
    }
}

/// The storage layout (word offsets and the array stride) of the fields. The stride must be a whole
/// number of `Rgba32Uint` texels.
fn struct_layout(fields: &[(&str, &str)]) -> Result<Layout, String> {
    let (mut at, mut align, mut offsets) = (0u32, 1u32, Vec::new());
    for (name, ty) in fields {
        let (size, a) = field_size(ty).ok_or_else(|| format!("field {name}: type {ty}"))?;
        at = at.div_ceil(a) * a;
        offsets.push(at);
        at += size;
        align = align.max(a);
    }
    let stride = at.div_ceil(align) * align;
    if stride % 4 != 0 {
        return Err(format!(
            "stride of {stride} words is not a whole Rgba32Uint texel"
        ));
    }
    Ok(Layout { offsets, stride })
}

/// The expression rebuilding a field at `word` from the loaded texels `t<k>`.
fn field_expr(ty: &str, word: u32) -> Result<String, String> {
    const C: [&str; 4] = ["x", "y", "z", "w"];
    let (t, c) = (word / 4, (word % 4) as usize);
    Ok(match ty {
        "u32" => format!("t{t}.{}", C[c]),
        "i32" | "f32" => format!("bitcast<{ty}>(t{t}.{})", C[c]),
        "vec2u" => format!("t{t}.{}{}", C[c], C[c + 1]),
        "vec2f" | "vec2i" => format!("bitcast<{ty}>(t{t}.{}{})", C[c], C[c + 1]),
        "vec4u" => format!("t{t}"),
        "vec4f" | "vec4i" => format!("bitcast<{ty}>(t{t})"),
        _ => return Err(format!("type {ty}")),
    })
}

/// Rewrites every `<name>[e]` (a whole identifier) into `<name>_at(e)`, nested indices included.
fn index_to_call(src: &str, name: &str) -> Result<String, String> {
    let pat = format!("{name}[");
    let mut out = String::with_capacity(src.len());
    let mut rest = src;
    while let Some(pos) = rest.find(&pat) {
        out.push_str(&rest[..pos]);
        let boundary = rest[..pos]
            .chars()
            .next_back()
            .is_none_or(|c| !(c.is_alphanumeric() || c == '_'));
        let inner = &rest[pos + pat.len()..];
        if !boundary {
            out.push_str(&pat);
            rest = inner;
            continue;
        }
        let mut depth = 1u32;
        let mut end = None;
        for (k, c) in inner.char_indices() {
            match c {
                '[' => depth += 1,
                ']' => {
                    depth -= 1;
                    if depth == 0 {
                        end = Some(k);
                        break;
                    }
                }
                _ => {}
            }
        }
        let end = end.ok_or_else(|| format!("unterminated {name}["))?;
        out.push_str(name);
        out.push_str("_at(");
        out.push_str(&index_to_call(&inner[..end], name)?);
        out.push(')');
        rest = &inner[end + 1..];
    }
    out.push_str(rest);
    Ok(out)
}

/// A data texture that grows by doubling its rows and mirrors a CPU `Vec<u32>` append-only (the
/// texture-mode twin of the storage `GrowBuf`). Uploads are whole rows, the last one zero padded.
pub(crate) struct GrowTex {
    texture: wgpu::Texture,
    pub(crate) view: wgpu::TextureView,
    rows: u32,
    max_rows: u32,
    /// Words per texel: 1 (`R32Uint`) or 4 (`Rgba32Uint`).
    texel_words: u32,
    uploaded: usize,
    label: &'static str,
    /// The rows of the last upload (reused: no allocation once grown).
    scratch: Vec<u32>,
    /// True when the last sync had more words than the largest texture holds (the excess is not resident).
    pub(crate) overflowed: bool,
}

impl GrowTex {
    pub(crate) fn new(device: &wgpu::Device, label: &'static str, texel_words: u32) -> Self {
        let (texture, view) = Self::make(device, label, texel_words, 1);
        Self {
            texture,
            view,
            rows: 1,
            max_rows: device.limits().max_texture_dimension_2d.max(1),
            texel_words,
            uploaded: 0,
            label,
            scratch: Vec::new(),
            overflowed: false,
        }
    }

    fn format(texel_words: u32) -> wgpu::TextureFormat {
        if texel_words == 4 {
            wgpu::TextureFormat::Rgba32Uint
        } else {
            wgpu::TextureFormat::R32Uint
        }
    }

    fn make(
        device: &wgpu::Device,
        label: &'static str,
        texel_words: u32,
        rows: u32,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: DATA_WIDTH,
                height: rows,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: Self::format(texel_words),
            // COPY_SRC only for the read-back test.
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | if cfg!(test) {
                    wgpu::TextureUsages::COPY_SRC
                } else {
                    wgpu::TextureUsages::empty()
                },
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        (texture, view)
    }

    fn row_words(&self) -> usize {
        (DATA_WIDTH * self.texel_words) as usize
    }

    /// Makes `data` followed by `tail` resident, with `GrowBuf::sync`'s contract: only the rows from
    /// the one holding the first word after the uploaded prefix are written (all of them when `full`),
    /// the tail is always rewritten. True when the texture was recreated (its bind groups are stale).
    pub(crate) fn sync(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        data: &[u32],
        tail: &[u32],
        full: bool,
    ) -> bool {
        let rw = self.row_words();
        let total = data.len() + tail.len();
        let need_rows = total.div_ceil(rw).max(1);
        let need_rows = u32::try_from(need_rows).unwrap_or(u32::MAX);
        let mut grew = false;
        if need_rows > self.rows && self.rows < self.max_rows {
            self.rows = need_rows
                .checked_next_power_of_two()
                .unwrap_or(u32::MAX)
                .min(self.max_rows);
            let (texture, view) = Self::make(device, self.label, self.texel_words, self.rows);
            self.texture = texture;
            self.view = view;
            self.uploaded = 0;
            grew = true;
        }
        let cap = self.rows as usize * rw;
        self.overflowed = total > cap;
        let from = if full || grew {
            0
        } else {
            self.uploaded.min(data.len())
        };
        let first_row = from / rw;
        let end = total.min(cap);
        let start = first_row * rw;
        if end > from {
            self.scratch.clear();
            if start < data.len() {
                self.scratch
                    .extend_from_slice(&data[start..data.len().min(end)]);
            }
            let tail_from = start.saturating_sub(data.len());
            let tail_end = end.saturating_sub(data.len());
            if tail_end > tail_from {
                self.scratch.extend_from_slice(&tail[tail_from..tail_end]);
            }
            let rows = (end - start).div_ceil(rw);
            self.scratch.resize(rows * rw, 0);
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: first_row as u32,
                        z: 0,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                bytemuck::cast_slice(&self.scratch),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(DATA_WIDTH * self.texel_words * 4),
                    rows_per_image: Some(rows as u32),
                },
                wgpu::Extent3d {
                    width: DATA_WIDTH,
                    height: rows as u32,
                    depth_or_array_layers: 1,
                },
            );
        }
        self.uploaded = data.len().min(cap);
        grew
    }

    #[cfg(test)]
    pub(crate) fn texture(&self) -> &wgpu::Texture {
        &self.texture
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_rewrite_keeps_identifier_boundaries_and_nests() {
        let s = "a = cells[cells[g + 1u] + 2u]; b = mycells[3]; c = cells_x[1];";
        assert_eq!(
            index_to_call(s, "cells").unwrap(),
            "a = cells_at(cells_at(g + 1u) + 2u); b = mycells[3]; c = cells_x[1];"
        );
        assert!(index_to_call("cells[1", "cells").is_err());
    }

    #[test]
    fn struct_layout_follows_wgsl_storage_rules() {
        let l =
            struct_layout(&[("a", "u32"), ("b", "vec4f"), ("c", "f32"), ("d", "vec2f")]).unwrap();
        assert_eq!(l.offsets, vec![0, 4, 8, 10]);
        assert_eq!(l.stride, 12);
        assert!(struct_layout(&[("a", "u32"), ("b", "u32")]).is_err());
        assert!(struct_layout(&[("a", "mat4x4f")]).is_err());
    }

    #[test]
    fn struct_arrays_match_the_stream_records() {
        use raa_ui_stream::layout as l;
        let item = struct_layout(&struct_fields(crate::wgsl::ITEM, "Instance").unwrap()).unwrap();
        assert_eq!(item.stride as usize, l::INSTANCE_U32);
        let text =
            struct_layout(&struct_fields(crate::wgsl::TEXT, "TextInstance").unwrap()).unwrap();
        assert_eq!(text.stride as usize, l::GLYPH_U32);
    }

    /// Reads a data texture back (software GPU) as words, row padding removed.
    fn read_back(gpu: &raa_core::GpuContext, t: &GrowTex) -> Vec<u32> {
        let (d, q) = (gpu.device(), gpu.queue());
        let tex = t.texture();
        let size = tex.size();
        let row_bytes = DATA_WIDTH * t.texel_words * 4;
        let buf = d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(row_bytes * size.height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = d.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row_bytes),
                    rows_per_image: Some(size.height),
                },
            },
            size,
        );
        q.submit([enc.finish()]);
        buf.slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.expect("map"));
        d.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
        bytemuck::cast_slice::<u8, u32>(&buf.slice(..).get_mapped_range().expect("mapped")).to_vec()
    }

    #[test]
    fn grow_tex_mirrors_appends_tails_and_growth() {
        let name = "grow_tex_mirrors_appends_tails_and_growth";
        let Some(gpu) = raa_core::testing::software_gpu() else {
            raa_core::testing::skip(name, "software_gpu returned None");
            return;
        };
        let (d, q) = (gpu.device(), gpu.queue());
        for texel_words in [1u32, 4] {
            let mut t = GrowTex::new(d, "test-data", texel_words);
            let rw = (DATA_WIDTH * texel_words) as usize;
            let check = |t: &GrowTex, data: &[u32], tail: &[u32]| {
                let got = read_back(&gpu, t);
                let want: Vec<u32> = data.iter().chain(tail).copied().collect();
                assert_eq!(&got[..want.len()], &want[..], "texel_words {texel_words}");
            };
            let mut data: Vec<u32> = (0..100).collect();
            assert!(!t.sync(d, q, &data, &[7, 8, 9], false));
            check(&t, &data, &[7, 8, 9]);
            // An append inside the first row, a new tail.
            data.extend(100..300);
            assert!(!t.sync(d, q, &data, &[1, 2], false));
            check(&t, &data, &[1, 2]);
            // Growth past one row recreates the texture and uploads everything.
            data.extend(300..(rw as u32 * 2 + 5));
            assert!(t.sync(d, q, &data, &[], false));
            assert_eq!(t.rows, 4);
            check(&t, &data, &[]);
            // An append that ends exactly on a row boundary, then a full re-upload of changed data.
            data.extend(0..(rw * 3 - data.len()) as u32);
            assert!(!t.sync(d, q, &data, &[5], false));
            check(&t, &data, &[5]);
            for w in &mut data {
                *w = w.wrapping_mul(3);
            }
            assert!(!t.sync(d, q, &data, &[], true));
            check(&t, &data, &[]);
            assert!(!t.overflowed);
        }
        d.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
    }
}
