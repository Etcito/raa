//! The baseline render path (ARCHITECTURE.md S52): one forward pass that runs under WebGL2's
//! downlevel limits (no compute, no storage buffers or textures, 16 KiB uniform blocks) and on
//! WebGPU as the lightest tier. Per-instance records, joint palettes, material data words and the
//! light clusters live in data textures read with `textureLoad`; material functions compose
//! unchanged over a baseline prelude; the sun casts one shadow map, the ambient is a hemisphere,
//! local lights are clustered on the CPU with a per-cluster cap, particles are simulated on the
//! CPU, and fog and the display transform are applied inline (no HDR target, no post pass).
// `!(x > 0.0)` is the NaN-rejecting form used on purpose throughout.
#![allow(
    clippy::neg_cmp_op_on_partial_ord,
    clippy::collapsible_if,
    clippy::too_many_arguments,
    clippy::type_complexity
)]

mod atlas;
pub mod atmosphere;
pub mod clusters;
pub mod config;
pub mod debris;
pub mod graph;
mod liquids;
mod particles;
mod post;
mod renderer;
pub mod shader;
mod shadow_merge;
mod web;

pub use atlas::MAX_TEXTURES;
pub use liquids::BASELINE_BUILTINS;
pub use config::BaselineConfig;
pub use renderer::{
    BakedProbes, Baseline, BaselineOptions, BaselineStats, Camera, ConfigApplied, Fog, Tone,
};
pub use web::{BaselineApp, BaselinePass, SharedBaseline};
