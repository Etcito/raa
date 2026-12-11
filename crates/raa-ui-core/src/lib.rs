//! uaa's compute in Rust (engine logic in Rust/wasm, TypeScript only as glue). Each module ports
//! one group of uaa's TypeScript and is tested for parity against golden files that uaa's
//! `scripts/parity/*.ts` dump from the TS implementation (`tests/golden/`).
#![forbid(unsafe_code)]
// The ports keep the exact comparison forms of the TypeScript (NaN and tie behaviour is part of the parity).
#![allow(
    clippy::manual_clamp,
    clippy::neg_cmp_op_on_partial_ord,
    clippy::unnecessary_unwrap
)]

pub mod asset_json;
pub mod asset_types;
pub mod common;

pub mod effects;
pub mod shape_grid;
pub mod upload;

pub mod atlas;
pub mod image_tex;
pub mod msdf;

pub mod fonts;
pub mod text_layout;
pub mod woff2;
pub mod woff2_glyf;

pub mod anim;
pub mod bind;
pub mod doc_types;
pub mod focus;
pub mod layout;
pub mod mapping;

pub mod validate_asset;
pub mod validate_doc;

pub mod draw_list;
pub mod fast_hash;
pub mod lower;
pub mod ui;
