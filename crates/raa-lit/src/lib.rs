//! The HDR lit renderer (S10, S11, S12). This part holds the surface materials: the
//! [`SurfaceMaterial`] record with its 256-byte `SurfaceMaterialGpu` layout, the
//! [`DrawClass`] a material is drawn in and the [`SurfaceLibrary`] of dense material ids, the
//! per-instance [`InstanceExtra`], the GPU mesh store ([`LitMeshId`], with one internal
//! [`MeshId`] per sub-mesh), the default slot providers (S11) the renderer installs, the
//! 768-byte S10 `FrameGpu` writer ([`write_frame_gpu`]) and the CPU id-list builder
//! ([`IdPrep`], [`LitDraw`]), and what passes and contributors share: the
//! [`LitHandle`] with its pipeline cache per shader variant and [`PipelineSpec`], and the
//! [`ForwardContributor`] extension point of the forward pass. [`LitRenderer`] owns all of
//! it, prepares each frame ([`LitOptions`], [`FrameCounts`]) and registers the two required
//! feature passes of the lit pipeline (S12): `prepass` (order 30: Opaque and Fur draws,
//! single sample, into the `depth`, `normal` and `material` targets) and `forward` (order
//! 60: the same draws into MSAA HDR colour and depth, then the enabled contributors,
//! resolved into `hdr.dst()`).

mod area_shadow;
mod area_stochastic;
mod billboard_bake;
mod billboard_targets;
mod contributor;
mod editor;
pub use editor::WireframeMode;
mod extras;
pub mod foliage_appearance;
pub mod foliage_bake;
pub mod foliage_bindings;
pub mod foliage_bins;
pub mod foliage_gradients;
pub mod foliage_hull;
pub mod foliage_optimize;
pub mod foliage_poisson;
pub mod foliage_raster;
pub mod foliage_reference;
pub mod foliage_resources;
pub mod foliage_sampling;
pub mod foliage_stochastic;
pub mod foliage_update;
pub mod foliage_volume;
mod frame;
mod frame_history;
mod handle;
pub mod impostor;
mod instance_store;
mod library;
mod light_cutoff;
mod light_math;
mod light_stats;
mod local_light;
mod local_lights;
mod local_map;
mod lod;
mod material;
mod material_data;
mod meshes;
mod mipgen;
mod motion_display;
mod passes;
mod planar_reflection;
mod prep;
mod previous_instances;
mod renderer;
mod select;
pub mod skin_bounds;
pub mod skin_draw;
pub mod skin_editor;
pub mod skin_views;
mod slots;
pub use slots::default_composer;
mod texture_pages;
mod textures;
#[cfg(test)]
pub(crate) mod tile_selection;
mod tiles;
mod virtual_set;
pub use skin_editor::{OverlayGeometry, REST_EDGE_STRIDE};
pub use skin_views::{
    INSTANCE_PALETTE_OFFSET, PALETTE_BLOCK, PALETTE_MATRIX_BYTES, RestMeshView, SKIN_RECORD_STRIDE,
    SKINNED_EDGE_STRIDE, SKINNED_STREAM0_STRIDE, SKINNED_TANGENT_STRIDE, SkinDraw, SkinDrawSource,
    SkinViews, SkinnedView,
};

pub use area_shadow::{
    AreaShadowCamera, AreaShadowSettings, AreaShadowTier, HERO_FOV_Y_RAD, HERO_LAYER_BASE,
    HERO_NEAR, HeroSelector, MAX_HERO_LIGHTS, hero_view_proj, rect_distance, screen_coverage,
    tier_weights,
};
pub use area_stochastic::{
    AreaStochasticFrame, StochasticMode, StochasticSelector, StochasticShadowSettings,
    stochastic_weight, table_cells, table_limit, table_slot, write_table,
};
pub use billboard_bake::{
    BILLBOARD_DIRECTIONS, BillboardBakeInput, BillboardBakeResult, BillboardFraming,
    billboard_camera, billboard_framing, billboard_proxy,
};
pub use billboard_targets::{
    BillboardLayout, BillboardTargets, billboard_layout, billboard_tile_rect,
};
pub use contributor::ForwardContributor;
pub use extras::{INSTANCE_EXTRA_GPU_SIZE, InstanceExtra};
pub use foliage_bake::{FoliageAsset, FoliageBakeSettings};
pub use frame::{FRAME_GPU_SIZE, FrameParams, SUN_ANGULAR_RADIUS_DEFAULT, write_frame_gpu};
pub use handle::{DrawMemo, InstanceShape, LitHandle, LitMeshStorage, PipelineSpec};
pub use impostor::{
    IMPOSTOR_PAGE_BYTES, ImpostorBakeInput, ImpostorData, ImpostorDraws, ImpostorInfo,
    ImpostorPlacement, ImpostorStats,
};
pub use instance_store::{InstanceStore, StoreKind, write_instance_record};
pub use library::SurfaceLibrary;
pub use light_stats::LocalLightStats;
pub use local_map::{
    LOCAL_MAP_CUBE_TAN, LocalMapSelector, MAX_LOCAL_MAP_LAYERS, local_map_view_proj, spot_map_tan,
};
/// Extra shadow-array layers after the 4 cascades: the area heroes, then the local maps.
pub const MAX_SHADOW_EXTRA_LAYERS: usize = MAX_HERO_LIGHTS + MAX_LOCAL_MAP_LAYERS;
pub use light_cutoff::{DEFAULT_DISPLAY_THRESHOLD, DEFAULT_FORWARD_THRESHOLD, LightCutoff};
pub use local_light::{LightHandle, LocalLight, LocalLightKind, LocalShadowMode, MAX_LIGHT_HANDLE};
pub use local_lights::{DEFAULT_FORWARD_BUDGET, LocalLights, MAX_LOCAL_LIGHTS};
pub use lod::{
    LodLevel, LodParams, LodRegistry, MAX_LOD_LEVELS, camera_level, lod_error, shadow_level,
};
pub use material::{
    DrawClass, FLAG_DIFFUSE_TRANSMISSION, FLAG_DOUBLE_SIDED, FLAG_FUR, FLAG_NO_SHADOW,
    FLAG_SHADOW_DOUBLE_SIDED, FLAG_SHADOW_ONLY, FLAG_TRACE_MIRROR, FLAG_TRANSMISSIVE,
    FLAG_TRANSPARENT, FLAG_UNLIT, FLAG_VERTEX_FN, SURFACE_MATERIAL_GPU_SIZE, SurfaceMaterial,
    SurfaceModel, TraceBaseColor,
};
pub use material_data::{
    DataAllocator, MATERIAL_DATA_INITIAL_WORDS, MATERIAL_DATA_RESERVED_WORDS, MaterialDataStats,
};
pub use meshes::{LitMeshId, LitMeshInfo};
pub use mipgen::downsample_rgba8;
pub use motion_display::install_motion_display;
pub use passes::ForwardLayers;
pub use planar_reflection::PlanarReflection;
pub use prep::{INSTANCE_GPU_SIZE, LitDraw, MaterialClass};
pub use raa_core::{MaterialId, MeshId};
pub use raa_mesh::{AttributedMesh, SubMesh};
pub use raa_shader::{MaterialFnId, TintMode};
pub use renderer::{FrameCounts, InstanceFrameStats, LitOptions, LitRenderer};
pub use select::{IdPrep, SelectCapacity, SelectInput};
pub use textures::{
    ATLAS_ALIGN, ATLAS_FORMAT, ATLAS_MIP_LEVELS, ATLAS_SIZE, AtlasRect, MAX_TEXTURES, ShelfPacker,
    TEXTURE_RECT_SIZE, TexelData, TextureOptions, level_inset, level_size, quantize,
    texture_levels, texture_lod,
};

pub use tiles::{LIGHT_TILES_WGSL, install_local_lights, light_tiles_source};
pub use virtual_set::VirtualSet;
