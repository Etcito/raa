//! Dedicated textures of the `image` widgets: every image is its own texture with a full mip chain (a box-filtered 2x2
//! reduction per level), never packed into a glyph atlas page and never reduced to a page size. Only an image above
//! [`MAX_SIDE`] px is reduced, to that side. The CPU mirror keeps every level so a new brick (GPU device loss) is refilled
//! without decoding again.
use std::collections::HashMap;

use crate::common::ImageData;

/// Largest side kept (px): every WebGPU adapter allows at least 8192, 4096 keeps the mip chain light.
pub const MAX_SIDE: usize = 4096;

pub use raa_ui_stream::layout::IMAGE_PAGE_BASE;

/// One image texture: its size and every mip level, level 0 first (tightly packed straight-alpha RGBA8).
#[derive(Debug)]
pub struct ImageTex {
    pub id: u32,
    pub width: usize,
    pub height: usize,
    pub levels: Vec<Vec<u8>>,
}

#[derive(Default)]
pub struct ImageStore {
    by_file: HashMap<String, usize>,
    pub images: Vec<ImageTex>,
    /// Indexes of images the sink has not received yet.
    pub pending: Vec<usize>,
}

impl ImageStore {
    /// The texture of `file`, built (reduced to [`MAX_SIDE`], mip chain) on first use.
    pub fn ensure(&mut self, file: &str, img: &ImageData) -> Option<&ImageTex> {
        if let Some(&i) = self.by_file.get(file) {
            return self.images.get(i);
        }
        if img.width == 0 || img.height == 0 || img.rgba.len() < img.width * img.height * 4 {
            return None;
        }
        let (w, h, base) = fit(img.width, img.height, &img.rgba, MAX_SIDE);
        let mut levels = vec![base];
        let (mut lw, mut lh) = (w, h);
        while lw > 1 || lh > 1 {
            let (nw, nh) = ((lw / 2).max(1), (lh / 2).max(1));
            let next = halve(levels.last().expect("level 0"), lw, lh, nw, nh);
            levels.push(next);
            lw = nw;
            lh = nh;
        }
        let index = self.images.len();
        self.images.push(ImageTex {
            id: index as u32,
            width: w,
            height: h,
            levels,
        });
        self.by_file.insert(file.to_string(), index);
        self.pending.push(index);
        self.images.get(index)
    }
}

/// Number of mip levels of a `w` x `h` texture.
pub fn mip_count(w: usize, h: usize) -> u32 {
    usize::BITS - w.max(h).max(1).leading_zeros()
}

/// A level reduced to `nw` x `nh` by averaging the source texels each destination texel covers.
fn halve(src: &[u8], w: usize, h: usize, nw: usize, nh: usize) -> Vec<u8> {
    let mut out = vec![0u8; nw * nh * 4];
    for y in 0..nh {
        let (y0, y1) = (y * h / nh, ((y + 1) * h / nh).max(y * h / nh + 1).min(h));
        for x in 0..nw {
            let (x0, x1) = (x * w / nw, ((x + 1) * w / nw).max(x * w / nw + 1).min(w));
            let mut acc = [0u32; 4];
            for yy in y0..y1 {
                for xx in x0..x1 {
                    for c in 0..4 {
                        acc[c] += src[(yy * w + xx) * 4 + c] as u32;
                    }
                }
            }
            let n = ((y1 - y0) * (x1 - x0)) as u32;
            for c in 0..4 {
                out[(y * nw + x) * 4 + c] = ((acc[c] + n / 2) / n) as u8;
            }
        }
    }
    out
}

/// The image reduced to at most `max` px on each side (a copy when it already fits).
fn fit(w: usize, h: usize, rgba: &[u8], max: usize) -> (usize, usize, Vec<u8>) {
    if w <= max && h <= max {
        return (w, h, rgba[..w * h * 4].to_vec());
    }
    let s = (max as f64 / w as f64).min(max as f64 / h as f64);
    let nw = ((w as f64 * s).floor() as usize).max(1);
    let nh = ((h as f64 * s).floor() as usize).max(1);
    (nw, nh, halve(rgba, w, h, nw, nh))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn large_image_keeps_its_size_and_gets_a_full_chain() {
        let (w, h) = (1672, 941);
        let img = ImageData { width: w, height: h, rgba: vec![200; w * h * 4] };
        let mut s = ImageStore::default();
        let t = s.ensure("a", &img).expect("texture");
        assert_eq!((t.width, t.height), (w, h));
        assert_eq!(t.levels.len() as u32, mip_count(w, h));
        assert_eq!(t.levels.len(), 11);
        assert_eq!(t.levels.last().map(Vec::len), Some(4));
        assert!(t.levels.iter().all(|l| l.iter().all(|b| *b == 200)));
        assert_eq!(s.pending, vec![0]);
        s.ensure("a", &img);
        assert_eq!(s.images.len(), 1);
    }

    #[test]
    fn an_image_above_the_limit_is_reduced_to_it() {
        let img = ImageData { width: 8192, height: 64, rgba: vec![0; 8192 * 64 * 4] };
        let mut s = ImageStore::default();
        let t = s.ensure("w", &img).expect("texture");
        assert_eq!((t.width, t.height), (MAX_SIDE, 32));
    }
}
