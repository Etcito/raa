//! The GPU side of octahedral mesh impostors; the CPU core is [`raa_impostor`].
//!
//! - `bake`: captures every view with the billboard bake's source submission and reads the
//!   targets back once.
//! - `system`: one global atlas array for all assets, the placement batch and the single
//!   instanced draw per pass.

mod bake;
pub(crate) mod system;

pub use bake::ImpostorBakeInput;
pub use raa_impostor::asset::{ImpostorData, Occupancy};
pub use system::{
    IMPOSTOR_PAGE_BYTES, ImpostorDraws, ImpostorInfo, ImpostorPlacement, ImpostorStats,
};

use raa_core::RaaError;
use raa_impostor::grid::ViewGrid;

/// A CPU refusal as the renderer error with the same stable code.
pub fn lift(e: raa_impostor::Error) -> RaaError {
    RaaError::FrameGraph {
        code: e.code,
        message: e.message,
    }
}

fn invalid(message: impl Into<String>) -> RaaError {
    lift(raa_impostor::invalid(message))
}

fn budget(message: impl Into<String>) -> RaaError {
    lift(raa_impostor::budget(message))
}

fn bake_failed(message: impl Into<String>) -> RaaError {
    lift(raa_impostor::bake_failed(message))
}

/// [`raa_impostor::check_bake`] with the renderer error.
pub fn check_bake(grid: u32, resolution: u32) -> Result<ViewGrid, RaaError> {
    raa_impostor::check_bake(grid, resolution).map_err(lift)
}
