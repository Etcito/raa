//! The CPU core of octahedral mesh impostors. raa-lit captures the views on the GPU, draws
//! the placements and owns the atlas textures; everything here is plain data.
//!
//! - [`grid`]: the full-sphere view grid and continuous three-view barycentric lookup.
//! - [`fit`] / [`pack`]: two-triangle silhouette quads and shaped block packing.
//! - [`asset`]: processing of read-back views (fits, mips, persistence, GPU table).
//! - [`groups`]: the reference-counted bake cache and automatic LOD groups.
//!
//! The technique is the octahedral impostor described by Ryan Brucks (shaderbits.com).
//! This is an independent implementation: no code of the MIT-licensed three.js or Godot
//! octahedral impostor projects is included.

pub mod asset;
pub mod fit;
pub mod grid;
pub mod groups;
pub mod pack;

use std::fmt;

/// A refusal with a stable `impostor.*` code.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error {
    pub code: &'static str,
    pub message: String,
}

impl Error {
    pub fn code(&self) -> &'static str {
        self.code
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for Error {}

fn error(code: &'static str, message: impl Into<String>) -> Error {
    Error {
        code,
        message: message.into(),
    }
}

pub fn invalid(message: impl Into<String>) -> Error {
    error("impostor.invalid", message)
}

pub fn budget(message: impl Into<String>) -> Error {
    error("impostor.budget", message)
}

pub fn bake_failed(message: impl Into<String>) -> Error {
    error("impostor.bake_failed", message)
}

/// Texels per view side accepted by a bake.
pub const RESOLUTIONS: [u32; 4] = [64, 128, 256, 512];
/// Largest `unique views * resolution^2` of one bake (bounds the read-back staging memory).
pub const MAX_BAKE_TEXELS: u64 = 1 << 24;

/// Refuses `impostor.invalid` for a resolution outside [`RESOLUTIONS`].
pub fn check_resolution(resolution: u32) -> Result<(), Error> {
    if RESOLUTIONS.contains(&resolution) {
        Ok(())
    } else {
        Err(invalid(format!(
            "resolution must be 64, 128, 256 or 512, got {resolution}"
        )))
    }
}

/// The view grid of a bake request, after the grid, resolution and transient-memory checks.
pub fn check_bake(grid: u32, resolution: u32) -> Result<grid::ViewGrid, Error> {
    check_resolution(resolution)?;
    let layout = grid::ViewGrid::new(grid).ok_or_else(|| {
        invalid(format!(
            "grid must be within {}..={}, got {grid}",
            grid::GRID_MIN,
            grid::GRID_MAX
        ))
    })?;
    let texels = layout.directions.len() as u64 * u64::from(resolution).pow(2);
    if texels > MAX_BAKE_TEXELS {
        return Err(budget(format!(
            "grid {grid} at resolution {resolution} captures {texels} texels \
             (limit {MAX_BAKE_TEXELS}): lower the grid or the resolution"
        )));
    }
    Ok(layout)
}
