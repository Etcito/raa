//! Occupancy packing of convex footprints into square pages of `PAGE_BLOCKS` blocks.
//!
//! A footprint is the set of `ATLAS_BLOCK`-texel blocks one view's two triangles (plus the
//! filter gutter) touch: one contiguous run per row. Shapes interlock block-wise under the
//! eight rotations and mirrorings of the square. A block has one owner, so no mip level up
//! to `ATLAS_MIPS - 1` mixes two views.

use crate::fit::Quad;

/// Texels per block side: `2^(ATLAS_MIPS - 1)`.
pub const ATLAS_BLOCK: u32 = 4;
/// Mip levels of the atlas.
pub const ATLAS_MIPS: u32 = 3;
/// Texels kept around a footprint: half a texel of the coarsest mip each side, rounded up.
pub const ATLAS_GUTTER: u32 = 4;
/// Texels per page side.
pub const PAGE_TEXELS: u32 = 1024;
/// Blocks per page side.
pub const PAGE_BLOCKS: u32 = PAGE_TEXELS / ATLAS_BLOCK;
/// Rotations and mirrorings tried per footprint.
pub const ORIENTATIONS: u8 = 8;

const WORDS: usize = (PAGE_BLOCKS / 64) as usize;

/// A footprint on a `width` x `rows.len()` block grid; `rows[y]` is the run `(start, len)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shape {
    pub width: u32,
    pub rows: Vec<(u32, u32)>,
}

impl Shape {
    pub fn height(&self) -> u32 {
        self.rows.len() as u32
    }

    pub fn blocks(&self) -> u32 {
        self.rows.iter().map(|&(_, len)| len).sum()
    }

    /// The full `width` x `height` rectangle (what rectangle packing would reserve).
    pub fn rectangle(width: u32, height: u32) -> Shape {
        Shape {
            width,
            rows: vec![(0, width); height as usize],
        }
    }

    /// This shape under orientation `o`.
    pub fn oriented(&self, o: u8) -> Shape {
        let (w, h) = (self.width, self.height());
        let (nw, nh) = if o < 4 { (w, h) } else { (h, w) };
        // Convex footprints stay one run per row under every orientation.
        let mut lo = vec![u32::MAX; nh as usize];
        let mut hi = vec![0u32; nh as usize];
        for (y, &(start, len)) in self.rows.iter().enumerate() {
            for x in start..start + len {
                let (nx, ny) = orient_cell(o, x, y as u32, w, h);
                lo[ny as usize] = lo[ny as usize].min(nx);
                hi[ny as usize] = hi[ny as usize].max(nx + 1);
            }
        }
        Shape {
            width: nw,
            rows: lo
                .iter()
                .zip(&hi)
                .map(|(&l, &h)| if l == u32::MAX { (0, 0) } else { (l, h - l) })
                .collect(),
        }
    }
}

/// Cell `(x, y)` of a `w` x `h` grid under orientation `o` (0..8; 4.. transpose the grid).
pub fn orient_cell(o: u8, x: u32, y: u32, w: u32, h: u32) -> (u32, u32) {
    let (fx, fy) = (w - 1 - x, h - 1 - y);
    match o {
        0 => (x, y),
        1 => (fx, y),
        2 => (x, fy),
        3 => (fx, fy),
        4 => (y, x),
        5 => (fy, x),
        6 => (y, fx),
        _ => (fy, fx),
    }
}

/// The continuous form of [`orient_cell`]: the image of point `p` of a `w` x `h` area.
pub fn orient_point(o: u8, p: [f32; 2], w: f32, h: f32) -> [f32; 2] {
    let (x, y) = (p[0], p[1]);
    let (fx, fy) = (w - x, h - y);
    match o {
        0 => [x, y],
        1 => [fx, y],
        2 => [x, fy],
        3 => [fx, fy],
        4 => [y, x],
        5 => [fy, x],
        6 => [y, fx],
        _ => [fy, fx],
    }
}

/// The footprint of `quad` (tile texels) clipped to the `resolution` tile, dilated by
/// [`ATLAS_GUTTER`]: the block origin in tile block coordinates (may be -1) and the shape.
/// `None` for a degenerate quad.
pub fn footprint(quad: &Quad, resolution: u32) -> Option<([i32; 2], Shape)> {
    if crate::fit::area(quad) <= 0.0 {
        return None;
    }
    let planes = crate::fit::half_planes(quad);
    let block = ATLAS_BLOCK as f32;
    let gutter = ATLAS_GUTTER as f32;
    let tile = resolution as f32;
    let mut lo = [f32::INFINITY; 2];
    let mut hi = [f32::NEG_INFINITY; 2];
    for p in quad {
        for k in 0..2 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let first: [i32; 2] =
        std::array::from_fn(|k| ((lo[k].max(0.0) - gutter) / block).floor() as i32);
    let last: [i32; 2] =
        std::array::from_fn(|k| ((hi[k].min(tile) + gutter) / block).ceil() as i32);
    let mut runs = Vec::new();
    for by in first[1]..last[1] {
        let mut run: Option<(i32, i32)> = None;
        for bx in first[0]..last[0] {
            // Separating axes of the block grown by the gutter against the clipped quad.
            let min = [bx as f32 * block - gutter, by as f32 * block - gutter];
            let max = [min[0] + block + 2.0 * gutter, min[1] + block + 2.0 * gutter];
            let in_tile = (0..2).all(|k| max[k] > 0.0 && min[k] < tile);
            let in_bounds = (0..2).all(|k| max[k] >= lo[k] && min[k] <= hi[k]);
            let in_planes = planes.iter().all(|h| {
                let nearest = h[0] * if h[0] > 0.0 { min[0] } else { max[0] }
                    + h[1] * if h[1] > 0.0 { min[1] } else { max[1] };
                nearest <= h[2] + 1e-3
            });
            if in_tile && in_bounds && in_planes {
                run = Some(run.map_or((bx, bx + 1), |(a, _)| (a, bx + 1)));
            }
        }
        runs.push(run);
    }
    let top = runs.iter().position(Option::is_some)?;
    let bottom = runs.iter().rposition(Option::is_some)? + 1;
    let left = runs.iter().flatten().map(|r| r.0).min()?;
    let right = runs.iter().flatten().map(|r| r.1).max()?;
    let rows = runs[top..bottom]
        .iter()
        .map(|run| run.map_or((0, 0), |(a, b)| ((a - left) as u32, (b - a) as u32)))
        .collect();
    Some((
        [left, first[1] + top as i32],
        Shape {
            width: (right - left) as u32,
            rows,
        },
    ))
}

type Row = [u64; WORDS];

fn shift_down(row: &Row, by: u32) -> Row {
    let (words, bits) = ((by / 64) as usize, by % 64);
    std::array::from_fn(|i| {
        let low = row.get(i + words).copied().unwrap_or(0);
        if bits == 0 {
            return low;
        }
        let high = row.get(i + words + 1).copied().unwrap_or(0);
        (low >> bits) | (high << (64 - bits))
    })
}

fn or_into(into: &mut Row, other: &Row) {
    for (a, b) in into.iter_mut().zip(other) {
        *a |= b;
    }
}

/// Bit `x` set when any of the occupied bits `x..x + len` is set (`len >= 1`).
fn smear(row: Row, len: u32) -> Row {
    let mut out = row;
    let mut covered = 1;
    while covered < len {
        let step = covered.min(len - covered);
        let shifted = shift_down(&out, step);
        or_into(&mut out, &shifted);
        covered += step;
    }
    out
}

/// Occupancy of one page.
#[derive(Clone)]
pub struct Page {
    rows: Box<[Row; PAGE_BLOCKS as usize]>,
    used: u32,
}

impl Default for Page {
    fn default() -> Self {
        Page {
            rows: Box::new([[0; WORDS]; PAGE_BLOCKS as usize]),
            used: 0,
        }
    }
}

impl Page {
    pub fn used_blocks(&self) -> u32 {
        self.used
    }

    /// The topmost then leftmost free position of `shape` with `y < y_limit`.
    fn find(&self, shape: &Shape, y_limit: u32) -> Option<(u32, u32)> {
        if shape.width > PAGE_BLOCKS || shape.height() > PAGE_BLOCKS {
            return None;
        }
        if shape.blocks() > PAGE_BLOCKS * PAGE_BLOCKS - self.used {
            return None;
        }
        let max_x = PAGE_BLOCKS - shape.width;
        let end = (PAGE_BLOCKS - shape.height() + 1).min(y_limit);
        'y: for y in 0..end {
            let mut blocked = [0u64; WORDS];
            for (r, &(start, len)) in shape.rows.iter().enumerate() {
                if len == 0 {
                    continue;
                }
                let occupied = &self.rows[y as usize + r];
                if occupied.iter().all(|&w| w == 0) {
                    continue;
                }
                or_into(&mut blocked, &smear(shift_down(occupied, start), len));
                if blocked.iter().all(|&w| w == u64::MAX) {
                    continue 'y;
                }
            }
            for (i, &word) in blocked.iter().enumerate() {
                if word != u64::MAX {
                    let x = i as u32 * 64 + word.trailing_ones();
                    if x <= max_x {
                        return Some((x, y));
                    }
                    break;
                }
            }
        }
        None
    }

    fn set(&mut self, shape: &Shape, x: u32, y: u32, occupied: bool) {
        for (r, &(start, len)) in shape.rows.iter().enumerate() {
            for bit in x + start..x + start + len {
                let word = &mut self.rows[y as usize + r][(bit / 64) as usize];
                if occupied {
                    *word |= 1 << (bit % 64);
                } else {
                    *word &= !(1 << (bit % 64));
                }
            }
        }
        if occupied {
            self.used += shape.blocks();
        } else {
            self.used -= shape.blocks();
        }
    }
}

/// Where one footprint landed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Placement {
    pub page: u32,
    /// Block position of the oriented shape's grid.
    pub x: u32,
    pub y: u32,
    pub orientation: u8,
    /// The occupied (oriented) shape.
    pub shape: Shape,
}

/// The global atlas occupancy.
#[derive(Clone, Default)]
pub struct Packer {
    pages: Vec<Page>,
}

impl Packer {
    pub fn pages(&self) -> &[Page] {
        &self.pages
    }

    /// Pages up to the last one holding any block.
    pub fn pages_in_use(&self) -> u32 {
        self.pages
            .iter()
            .rposition(|p| p.used > 0)
            .map_or(0, |i| i as u32 + 1)
    }

    pub fn used_blocks(&self) -> u32 {
        self.pages.iter().map(|p| p.used).sum()
    }

    /// Places every shape, largest first (deterministic for equal occupancy and input).
    /// `rotate` tries all orientations. All or nothing: `None` when more than `max_pages`
    /// would be needed. Placements are returned in input order.
    pub fn place(
        &mut self,
        shapes: &[Shape],
        max_pages: u32,
        rotate: bool,
    ) -> Option<Vec<Placement>> {
        let mut next = self.clone();
        let mut order: Vec<usize> = (0..shapes.len()).collect();
        order.sort_by_key(|&i| {
            let s = &shapes[i];
            (
                std::cmp::Reverse(s.blocks()),
                std::cmp::Reverse(s.width.max(s.height())),
                i,
            )
        });
        let mut out: Vec<Option<Placement>> = vec![None; shapes.len()];
        for index in order {
            let variants: Vec<(u8, Shape)> = if rotate {
                let mut v: Vec<(u8, Shape)> = Vec::new();
                for o in 0..ORIENTATIONS {
                    let s = shapes[index].oriented(o);
                    if v.iter().all(|(_, other)| *other != s) {
                        v.push((o, s));
                    }
                }
                v
            } else {
                vec![(0, shapes[index].clone())]
            };
            let mut page = 0u32;
            let placement = loop {
                if page >= max_pages {
                    return None;
                }
                if page as usize == next.pages.len() {
                    next.pages.push(Page::default());
                }
                // Lowest bottom edge wins, then top, then left.
                let mut best: Option<((u32, u32, u32), Placement)> = None;
                for (o, shape) in &variants {
                    let limit = best.as_ref().map_or(PAGE_BLOCKS, |(key, _)| {
                        (key.0 + 1).saturating_sub(shape.height())
                    });
                    if let Some((x, y)) = next.pages[page as usize].find(shape, limit) {
                        let key = (y + shape.height(), y, x);
                        if best.as_ref().is_none_or(|(k, _)| key < *k) {
                            best = Some((
                                key,
                                Placement {
                                    page,
                                    x,
                                    y,
                                    orientation: *o,
                                    shape: shape.clone(),
                                },
                            ));
                        }
                    }
                }
                if let Some((_, placement)) = best {
                    break placement;
                }
                page += 1;
            };
            next.pages[placement.page as usize].set(
                &placement.shape,
                placement.x,
                placement.y,
                true,
            );
            out[index] = Some(placement);
        }
        *self = next;
        out.into_iter().collect()
    }

    /// Frees placements previously returned by [`Packer::place`].
    pub fn free(&mut self, placements: &[Placement]) {
        for p in placements {
            self.pages[p.page as usize].set(&p.shape, p.x, p.y, false);
        }
        while self.pages.last().is_some_and(|p| p.used == 0) {
            self.pages.pop();
        }
    }
}

/// Block rows needed to pack `shapes` into one empty page column of unbounded page count:
/// `(page - 1) * PAGE_BLOCKS + lowest bottom edge of the last page`.
pub fn packed_height(placements: &[Placement]) -> u32 {
    placements
        .iter()
        .map(|p| p.page * PAGE_BLOCKS + p.y + p.shape.height())
        .max()
        .unwrap_or(0)
}

/// Places one asset on top of `packer`. The shaped placement wins unless plain rectangles
/// need fewer pages (a greedy packing anomaly), so shaped packing is never worse.
/// `None` when neither fits within `max_pages`.
pub fn place_asset(
    packer: &Packer,
    shapes: &[Shape],
    max_pages: u32,
) -> Option<(Packer, Vec<Placement>)> {
    let mut shaped = packer.clone();
    let shaped_result = shaped.place(shapes, max_pages, true);
    let rectangles: Vec<Shape> = shapes
        .iter()
        .map(|s| Shape::rectangle(s.width, s.height()))
        .collect();
    let mut plain = packer.clone();
    let plain_result = plain.place(&rectangles, max_pages, true);
    match (shaped_result, plain_result) {
        (Some(_), Some(b)) if plain.pages_in_use() < shaped.pages_in_use() => Some((plain, b)),
        (Some(a), _) => Some((shaped, a)),
        (None, Some(b)) => Some((plain, b)),
        (None, None) => None,
    }
}
