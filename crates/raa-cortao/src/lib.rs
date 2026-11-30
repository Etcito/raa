//! CORTAO, Circular Occluder Ray-Traced Ambient Occlusion: the core of the RAA port.
//!
//! Derived from the CORTAO Reference Implementation v1.0.3 by Daniel Isheden
//! (<https://github.com/theagentd/CORTAO>, commit `420b168`), MIT License,
//! Copyright (c) 2026 Daniel Isheden; the full notice is in `LICENSE-CORTAO`.
//! Everything in this crate is such a derivative. README.md lists what is ported and
//! every deviation.
//!
//! The crate holds no GPU code besides WGSL text: [`PREPASS_WGSL`], [`MAIN_WGSL`] and
//! [`FILTER_WGSL`], the CPU parameter derivation ([`params`]), the occluder lookup table
//! generator ([`lut`]) and CPU forms of the packing and sampling rules ([`rules`]).
//! raa-gtao owns the pipelines and textures (`algorithm = "cortao"` of `ao.gtao`).

pub mod lut;
pub mod params;
pub mod rules;

/// Rays traced per pixel: the width of the occlusion mask and of the lookup table.
pub const RAY_COUNT: u32 = 16;
/// Largest number of occluder samples per pixel (the size of the uniform's sample table).
pub const MAX_SAMPLES: u32 = 32;
/// Occluder samples per pixel by default (the upstream reference integration).
pub const DEFAULT_SAMPLES: u32 = 16;
/// Bits of the sphere-map normal in the low end of a packed texel (upstream default).
pub const PACKED_NORMAL_BITS: u32 = 10;
/// Largest mip count of the packed depth and normal texture.
pub const MAX_MIPS: u32 = 8;
/// Mips written by the first prepass dispatch; the second writes the rest. WebGPU's default
/// `maxStorageTexturesPerShaderStage` is 4, so one dispatch cannot bind all 8.
pub const PREPASS_HEAD_MIPS: u32 = 4;
/// Workgroup edge of the two prepass entries.
pub const PREPASS_WORKGROUP: u32 = 8;
/// Workgroup edge of the main pass (upstream recommendation).
pub const MAIN_WORKGROUP: u32 = 16;
/// Workgroup edge of the filter pass; each thread filters a 2x2 block.
pub const FILTER_WORKGROUP: u32 = 8;

macro_rules! module {
    ($file:literal) => {
        concat!(include_str!("wgsl/common.wgsl"), include_str!($file))
    };
}

/// Entries `cortao_prepass` (mips 0..3, over the full resolution) and `cortao_prepass_tail`
/// (mips 4..7, over the size of mip 3). Group 0: 0 `CortaoParams`, 1 depth, 2 view-space
/// normal, 3..6 `r32uint` storage mips 0..3; 7 mip 3 sampled, 8..11 storage mips 4..7.
pub const PREPASS_WGSL: &str = module!("wgsl/prepass.wgsl");

/// Entry `cortao_main`. Group 0: 0 `CortaoParams`, 1 packed texture (all mips), 2 view-space
/// normal, 3 `r16uint` 3D occluder table, 4 `r32float` raw AO storage.
pub const MAIN_WGSL: &str = module!("wgsl/main.wgsl");

/// Entry `cortao_filter`. Group 0: 0 `CortaoParams`, 1 packed texture, 2 raw AO,
/// 3 `r32float` filtered AO storage, 4 `rgba16float` AO storage (AO in `.r`).
pub const FILTER_WGSL: &str = module!("wgsl/filter.wgsl");

/// A refused CORTAO input; the message names the field.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CortaoError(pub String);

impl std::fmt::Display for CortaoError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for CortaoError {}
