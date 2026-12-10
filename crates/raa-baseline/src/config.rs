//! The runtime configuration of the baseline path that a WebGL2 render graph sets (ARCHITECTURE.md S52, graph family
//! "webgl2"). `graph.rs` turns a validated WebGL2 graph into a `BaselineConfig`; the renderer applies one with
//! `Baseline::set_config`. `BaselineConfig::default()` is the baseline look before render graphs existed (the desktop
//! defaults of `BaselineOptions` and the shader constants of commit 2338bbaa): the stock graph "WebGL2 Laptop" reproduces it.
//!
//! A node absent from a graph: optional features (sun shadow, spot shadow, baked lighting, sky, fog, bloom, grade, FXAA)
//! are OFF; settings nodes (materials, governor, particles) keep their defaults; no `gl.ambient` node = flat ambient.

use crate::renderer::{Fog, Tone};

/// Where a look value comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LookSource {
    /// The host's setter (`setToneMapping`, `setFog`, ...: the level's look, the one the WebGPU path gets).
    Level,
    /// The node's own parameters.
    Graph,
}

/// `gl.materials`: material quality switches.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MaterialsCfg {
    /// Atlas side in texels (512..4096). Creation time: a change needs a new engine.
    pub atlas_size: u32,
    /// Textures are halved until their longest side is at most this (0 = no cap). Creation time.
    pub texture_max_side: u32,
    /// Texture LOD bias (positive = blurrier, cheaper on bandwidth).
    pub mip_bias: f32,
    /// Normal maps sampled (false = the interpolated vertex normal only).
    pub normal_maps: bool,
}

/// `gl.forward`: the forward lit pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ForwardCfg {
    /// MSAA samples, 1 or 4.
    pub msaa: u32,
    /// Local lights shaded per cluster (the strongest N), 1..=32.
    pub lights_per_cluster: u32,
    /// Local lights uploaded per frame (the nearest/strongest N of the scene), 1..=256.
    pub max_lights: u32,
    /// Specular highlights (direct and ambient); false = diffuse only (cheapest).
    pub specular: bool,
}

/// PCF filtering of a shadow map.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pcf {
    /// One hardware compare tap (hard edges).
    Off,
    /// 2x2 taps.
    Low,
    /// 3x3 taps (the look of 2338bbaa).
    Medium,
}

/// `gl.shadow.sun`: the sun's shadow map.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SunShadowCfg {
    pub enabled: bool,
    /// Map side in texels: 512, 1024, 2048 or 4096 (clamped to the device limit).
    pub size: u32,
    /// How far from the camera the shadow reaches (m).
    pub distance: f32,
    /// 1 or 2 cascades (2 = a near cascade over the first quarter of `distance`, sharing the map side by side).
    pub cascades: u32,
    pub pcf: Pcf,
    /// Receiver normal offset in shadow-map texels (1.5 = the look of 2338bbaa).
    pub normal_offset: f32,
}

/// `gl.shadow.spot`: one shadow map for the most important shadow-casting spot light near the camera.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpotShadowCfg {
    pub enabled: bool,
    /// Map side in texels: 256, 512 or 1024.
    pub size: u32,
    /// Spots farther than this from the camera cast no shadow (m).
    pub max_distance: f32,
}

/// The ambient model of `gl.ambient`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AmbientMode {
    /// The authored flat ambient only.
    Flat,
    /// Flat + a two-colour hemisphere (sky above, warm sunlit ground below): the look of 2338bbaa.
    Hemisphere,
    /// Flat + the sky gradient sampled along the normal (zenith / horizon / ground) + the ground bounce.
    Sky,
}

/// `gl.ambient`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AmbientCfg {
    pub mode: AmbientMode,
    /// Multiplier of the whole ambient term.
    pub intensity: f32,
    /// Share of the average sky radiance added to the ambient (0.32 in 2338bbaa).
    pub sky_share: f32,
    /// Saturation kept of the sky's colour (0 = grey, 1 = full; 0.35 in 2338bbaa).
    pub sky_saturation: f32,
    /// Warm sunlit ground bounce, a fraction of the sun's irradiance (0.035 in 2338bbaa).
    pub ground_bounce: f32,
    /// Ambient kept where the sun's map shadows (the cheap stand-in for sky occlusion; 0.3 in 2338bbaa; 1 = none).
    pub shadowed_share: f32,
    /// Ambient specular scale (0 = none).
    pub specular: f32,
}

/// What the forward pass takes from the baked lighting (`gl.baked`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BakedMode {
    /// Ignore baked data (dynamic ambient as `gl.ambient` says).
    Off,
    /// Baked indirect light + AO replaces the ambient on baked instances; the sun and local lights stay dynamic.
    Indirect,
    /// Baked indirect AND direct light on baked instances: no dynamic sun / local light shading there (cheapest).
    All,
}

/// `gl.baked`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BakedCfg {
    pub mode: BakedMode,
    /// Multiplier of the baked light.
    pub intensity: f32,
    /// Dynamic (non-baked) instances take their ambient from the baked probe grid (ambient cube), when one is set.
    pub probes: bool,
}

/// The background of `gl.sky`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SkyMode {
    /// What the host set (`setSky` gradient or the flat background).
    Level,
    /// The sky gradient driven by the sun.
    Gradient,
    /// The flat background colour.
    Flat,
}

/// `gl.sky`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkyCfg {
    pub mode: SkyMode,
    pub intensity: f32,
}

/// `gl.fog`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FogCfg {
    pub enabled: bool,
    pub source: LookSource,
    /// The node's own values (used when `source` is `Graph`).
    pub fog: Fog,
}

/// `gl.tonemap`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ToneCfg {
    pub source: LookSource,
    /// The node's own values (used when `source` is `Graph`).
    pub tone: Tone,
}

/// `gl.bloom`: a bright pass + downsample chain on the display-referred image, added back before grading.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BloomCfg {
    /// Luminance (0..1, display-referred) above which pixels bloom.
    pub threshold: f32,
    pub intensity: f32,
    /// Downsample levels, 2..=5 (first level at half resolution).
    pub levels: u32,
    /// Blur radius multiplier of the upsample taps.
    pub radius: f32,
}

/// `gl.grade`: cheap grading and vignette, one fragment pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GradeCfg {
    pub saturation: f32,
    pub contrast: f32,
    /// Per-channel gain.
    pub gain: [f32; 3],
    /// Lift (added to the shadows).
    pub lift: f32,
    /// Vignette strength 0..1.
    pub vignette: f32,
    /// Where the vignette starts, 0..1 of the half-diagonal.
    pub vignette_radius: f32,
}

/// FXAA quality.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FxaaQuality {
    Low,
    High,
}

/// `gl.fxaa`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FxaaCfg {
    pub quality: FxaaQuality,
    /// Sub-pixel aliasing removal 0..1.
    pub subpixel: f32,
}

/// `gl.governor`: render scale and the frame-time governor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GovernorCfg {
    /// Highest render scale (0.25..1); the effective ceiling is the lower of this and the host's `setRenderScale`.
    pub render_scale: f32,
    /// Adapt the scale (then the light cap) to the frame interval.
    pub auto: bool,
    /// Frame interval the governor keeps under (ms).
    pub frame_budget_ms: f32,
    /// Lowest automatic render scale.
    pub min_scale: f32,
    /// Lowest light cap the governor may drop to.
    pub light_cap_floor: u32,
}

/// `gl.particles`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParticlesCfg {
    pub enabled: bool,
    /// Live particles in all.
    pub max_particles: u32,
    /// Spawn-rate scale 0..1 (fewer, larger-looking bursts on weak devices).
    pub density: f32,
}

/// Everything a WebGL2 render graph configures.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BaselineConfig {
    pub materials: MaterialsCfg,
    pub forward: ForwardCfg,
    pub sun_shadow: SunShadowCfg,
    pub spot_shadow: SpotShadowCfg,
    pub ambient: AmbientCfg,
    pub baked: BakedCfg,
    pub sky: SkyCfg,
    pub fog: FogCfg,
    pub tone: ToneCfg,
    pub bloom: Option<BloomCfg>,
    pub grade: Option<GradeCfg>,
    pub fxaa: Option<FxaaCfg>,
    pub governor: GovernorCfg,
    pub particles: ParticlesCfg,
}

impl Default for MaterialsCfg {
    fn default() -> Self {
        MaterialsCfg { atlas_size: 4096, texture_max_side: 0, mip_bias: 0.0, normal_maps: true }
    }
}

impl Default for ForwardCfg {
    fn default() -> Self {
        ForwardCfg { msaa: 4, lights_per_cluster: 12, max_lights: 256, specular: true }
    }
}

impl Default for SunShadowCfg {
    fn default() -> Self {
        SunShadowCfg { enabled: true, size: 2048, distance: 45.0, cascades: 1, pcf: Pcf::Medium, normal_offset: 1.5 }
    }
}

impl Default for SpotShadowCfg {
    fn default() -> Self {
        SpotShadowCfg { enabled: false, size: 512, max_distance: 20.0 }
    }
}

impl Default for AmbientCfg {
    fn default() -> Self {
        AmbientCfg {
            mode: AmbientMode::Hemisphere,
            intensity: 1.0,
            sky_share: 0.32,
            sky_saturation: 0.35,
            ground_bounce: 0.035,
            shadowed_share: 0.3,
            specular: 1.0,
        }
    }
}

impl Default for BakedCfg {
    fn default() -> Self {
        BakedCfg { mode: BakedMode::Indirect, intensity: 1.0, probes: true }
    }
}

impl Default for SkyCfg {
    fn default() -> Self {
        SkyCfg { mode: SkyMode::Level, intensity: 1.0 }
    }
}

impl Default for FogCfg {
    fn default() -> Self {
        FogCfg { enabled: true, source: LookSource::Level, fog: Fog::default() }
    }
}

impl Default for ToneCfg {
    fn default() -> Self {
        ToneCfg { source: LookSource::Level, tone: Tone::default() }
    }
}

impl Default for BloomCfg {
    fn default() -> Self {
        BloomCfg { threshold: 0.8, intensity: 0.15, levels: 4, radius: 1.0 }
    }
}

impl Default for GradeCfg {
    fn default() -> Self {
        GradeCfg { saturation: 1.0, contrast: 1.0, gain: [1.0; 3], lift: 0.0, vignette: 0.0, vignette_radius: 0.75 }
    }
}

impl Default for FxaaCfg {
    fn default() -> Self {
        FxaaCfg { quality: FxaaQuality::High, subpixel: 0.75 }
    }
}

impl Default for GovernorCfg {
    fn default() -> Self {
        GovernorCfg { render_scale: 1.0, auto: true, frame_budget_ms: 30.0, min_scale: 0.5, light_cap_floor: 4 }
    }
}

impl Default for ParticlesCfg {
    fn default() -> Self {
        ParticlesCfg { enabled: true, max_particles: 4096, density: 1.0 }
    }
}

impl Default for BaselineConfig {
    /// The baseline look of commit 2338bbaa (desktop options; no post pass).
    fn default() -> Self {
        BaselineConfig {
            materials: MaterialsCfg::default(),
            forward: ForwardCfg::default(),
            sun_shadow: SunShadowCfg::default(),
            spot_shadow: SpotShadowCfg::default(),
            ambient: AmbientCfg::default(),
            baked: BakedCfg::default(),
            sky: SkyCfg::default(),
            fog: FogCfg::default(),
            tone: ToneCfg::default(),
            bloom: None,
            grade: None,
            fxaa: None,
            governor: GovernorCfg::default(),
            particles: ParticlesCfg::default(),
        }
    }
}
