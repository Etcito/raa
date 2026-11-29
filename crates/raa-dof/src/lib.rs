//! Depth of field (S12 `dof`): the descriptor, its validation and the thin-lens circle of
//! confusion, and the `dof` feature pass with its handle.

mod desc;
mod feature;
mod resources;
mod shaders;
mod tunables;

pub use desc::{
    DofDesc, FocusMode, POST_INVALID, REFERENCE_VIEWPORT_H, SENSOR_WIDTH_MM, coc_px,
    focal_length_from_proj_y, max_coc_px_at, pct_from_legacy_px,
};
pub use feature::{DofFeature, DofHandle};
pub use tunables::tunables;
