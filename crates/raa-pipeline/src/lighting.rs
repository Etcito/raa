//! Group-1 lighting resources (S10): the shared layout, 1x1 dummies and the bind group the
//! forward, transparent, fur and particle passes bind. Features set their resources; a
//! disabled feature clears them back to the dummies (S12) so the frame stays valid.

use std::num::NonZeroU64;

use raa_core::{GpuContext, RaaError, UniformCache};
use raa_shader::{LIGHT_GPU_SIZE, MAX_LOCAL_LIGHTS, TILE_WORDS};

use crate::HDR_FORMAT;
use crate::brdf_atlas::create_brdf_atlas;
use crate::env::EnvGpu;

/// Size in bytes of the `ShadowGpu` uniform (binding 2).
const SHADOW_GPU_SIZE: usize = 320;
/// Size in bytes of the `EnvSh` uniform (binding 4).
const ENV_SH_SIZE: usize = 176;
const LOCAL_LIGHTS_SIZE: usize = MAX_LOCAL_LIGHTS * LIGHT_GPU_SIZE;

/// Byte offset of `WeatherLightingGpu.atmosphericTransmission` (S10 binding 16).
const WEATHER_TRANSMISSION_OFFSET: u64 = 32;

/// Size in bytes of the S38 `RaaGiVolumeParams` uniform (group 1 binding 18).
pub const GI_VOLUME_PARAMS_SIZE: usize = 96;

/// Size in bytes of the S44 `RaaAreaStochasticGpu` uniform (group 1 binding 19): the packed
/// mid-tier light indices, their weights and the `limit` and `cells` parameters.
pub const AREA_STOCHASTIC_GPU_SIZE: usize = 80;

/// Mid-tier slots of the S44 area stochastic table (slot s is the lane s of `lights` and
/// `weights`); readers visit slots 0..min(limit, 8) only.
pub const MAX_STOCHASTIC_LIGHTS: usize = 8;

/// Array layers of the S44 area shadow mask (group 1 binding 20): slot s is layer s / 4,
/// channel s % 4.
pub const AREA_SHADOW_MASK_LAYERS: u32 = 2;

/// S10 `WeatherLightingGpu` (group 1 binding 16), a 64-byte `UNIFORM | COPY_DST` record
/// separate from `FrameGpu` and `EnvGpu`.
///
/// The CPU uploads `map`, `light` and `flags` only. The atmosphere compute writes a
/// separate 16-byte `STORAGE | COPY_SRC` result that is copied to byte offset 32 after its
/// dispatch; a CPU upload must never overwrite that lane with a stale value.
#[derive(Clone, Debug, PartialEq)]
pub struct WeatherLightingGpu {
    /// @0: ground-map origin x/z, extent in metres, cloud enabled (0/1).
    pub map: [f32; 4],
    /// @16: unit direction toward the dominant light, w zero.
    pub light: [f32; 4],
    /// @32: directional atmospheric transmission rgb, w one (GPU-written lane).
    pub atmospheric_transmission: [f32; 4],
    /// @48: physical atmosphere enabled, then three zeros.
    pub flags: [u32; 4],
}

impl Default for WeatherLightingGpu {
    /// S10 neutral state: disabled clouds, +Y dominant light, unit transmission, physical off.
    fn default() -> Self {
        WeatherLightingGpu {
            map: [0.0, 0.0, 1.0, 0.0],
            light: [0.0, 1.0, 0.0, 0.0],
            atmospheric_transmission: [1.0, 1.0, 1.0, 1.0],
            flags: [0; 4],
        }
    }
}

impl WeatherLightingGpu {
    /// Size in bytes of the uniform (S10).
    pub const SIZE: usize = raa_shader::WEATHER_LIGHTING_GPU_SIZE;

    /// The CPU-owned fields differ from `other`; the GPU-written transmission lane is
    /// excluded so a compute copy never looks like a pending CPU upload.
    fn cpu_changed(&self, other: &WeatherLightingGpu) -> bool {
        self.map != other.map || self.light != other.light || self.flags != other.flags
    }

    /// The three CPU upload ranges: map @0, light @16 and flags @48. The transmission lane
    /// at byte offset 32 is written by the atmosphere compute, never here.
    fn upload_ranges(&self) -> [(u64, [u8; 16]); 3] {
        [
            (0, vec4_bytes(&self.map)),
            (16, vec4_bytes(&self.light)),
            (48, uvec4_bytes(&self.flags)),
        ]
    }

    /// Little-endian S10 bytes: map @0, light @16, transmission @32, flags @48.
    pub fn to_bytes(&self) -> [u8; Self::SIZE] {
        let mut out = [0u8; Self::SIZE];
        out[0..16].copy_from_slice(&vec4_bytes(&self.map));
        out[16..32].copy_from_slice(&vec4_bytes(&self.light));
        let transmission = WEATHER_TRANSMISSION_OFFSET as usize;
        out[transmission..transmission + 16]
            .copy_from_slice(&vec4_bytes(&self.atmospheric_transmission));
        out[48..64].copy_from_slice(&uvec4_bytes(&self.flags));
        out
    }
}

/// Refuses non-finite CPU weather data, a non-positive map extent, a cloud-enabled flag
/// outside 0/1 and a zero dominant-light direction before any state is published.
fn validate_weather_data(map: &[f32; 4], light: &[f32; 4]) -> Result<(), RaaError> {
    if let Some((index, value)) = map
        .iter()
        .chain(light)
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        let field = if index < 4 { "map" } else { "light" };
        return Err(RaaError::Resource(format!(
            "weather lighting {field}[{}] must be finite, got {value}",
            index % 4
        )));
    }
    if map[2] <= 0.0 {
        return Err(RaaError::Resource(format!(
            "weather lighting map.z (extent metres) must be positive, got {}",
            map[2]
        )));
    }
    if map[3] != 0.0 && map[3] != 1.0 {
        return Err(RaaError::Resource(format!(
            "weather lighting map.w (cloud enabled) must be 0 or 1, got {}",
            map[3]
        )));
    }
    if light[0] == 0.0 && light[1] == 0.0 && light[2] == 0.0 {
        return Err(RaaError::Resource(
            "weather lighting light.xyz (direction toward the dominant light) must be non-zero"
                .into(),
        ));
    }
    Ok(())
}

fn vec4_bytes(values: &[f32; 4]) -> [u8; 16] {
    let mut out = [0u8; 16];
    for (chunk, value) in out.as_chunks_mut::<4>().0.iter_mut().zip(values) {
        chunk.copy_from_slice(&value.to_le_bytes());
    }
    out
}

fn uvec4_bytes(values: &[u32; 4]) -> [u8; 16] {
    let mut out = [0u8; 16];
    for (chunk, value) in out.as_chunks_mut::<4>().0.iter_mut().zip(values) {
        chunk.copy_from_slice(&value.to_le_bytes());
    }
    out
}

/// Linear colour of the dummy env cube: the default ambient term (colour (0.6, 0.65, 0.75)
/// x intensity 0.3), so a frame without an env reads the flat ambient.
const DUMMY_ENV_COLOR: [f32; 3] = [0.6 * 0.3, 0.65 * 0.3, 0.75 * 0.3];

/// True when the format's sample type is a filterable float.
fn filterable_float(format: wgpu::TextureFormat) -> bool {
    matches!(
        format.sample_type(None, None),
        Some(wgpu::TextureSampleType::Float { filterable: true })
    )
}

/// True when a texture fits the forward-class group-1 `slot`: sample count 1,
/// `TEXTURE_BINDING` and the slot's dimension, format and layer count.
fn slot_texture_fits(slot: u32, texture: &wgpu::Texture) -> bool {
    let format = texture.format();
    let layers = texture.depth_or_array_layers();
    let common = texture.dimension() == wgpu::TextureDimension::D2
        && texture.sample_count() == 1
        && texture
            .usage()
            .contains(wgpu::TextureUsages::TEXTURE_BINDING);
    common
        && match slot {
            0 => format == wgpu::TextureFormat::Depth32Float,
            3 => layers == 6 && format == wgpu::TextureFormat::Rgba16Float,
            7 | 8 | 9 | 14 => layers == 1 && filterable_float(format),
            10 => format == wgpu::TextureFormat::R32Float,
            15 => layers == 2 && format == wgpu::TextureFormat::Rgba16Float,
            20 => format == wgpu::TextureFormat::Rgba16Float && layers >= AREA_SHADOW_MASK_LAYERS,
            _ => false,
        }
}

/// Largest number of shadow-casting point/spot lights (`shadows: true`) with a cached cube
/// shadow map: slot `s` holds faces `6 s .. 6 s + 5` of the local shadow array (binding 22).
/// Further shadow-casting lights stay unshadowed.
pub const MAX_LOCAL_SHADOWS: usize = 32;

/// One shadow-casting local light, as raa-lit assigns it: the stable `slot` of its cube faces in
/// the local shadow array (its GPU record carries `slot + 1` in the height lane), the dense record
/// `index`, and what the bake needs (world position, range and the emitter radius `near`: shadow
/// rays start that far from the light, so the light's own housing does not shadow it).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LocalShadowSlot {
    pub slot: u32,
    pub index: u32,
    pub position: [f32; 3],
    pub range: f32,
    pub near: f32,
}

/// The thirteen texture bindings of group 1.
#[derive(Clone, Debug, PartialEq)]
struct Views<V> {
    shadow_map: V,
    env_specular: V,
    brdf_lut: V,
    ao: V,
    contact: V,
    opaque_color: V,
    opaque_depth: V,
    light_tiles: V,
    cloud_transmittance: V,
    gi_screen: V,
    gi_volume: V,
    area_shadow_mask: V,
    /// Binding 22: the cached local-light cube shadow distances (R32Float array, 0 = not baked).
    local_shadow: V,
    contact_with_screen_depth: Option<V>,
}

/// Which group-1 binding set a bind group is built over: the pre-P4 base set (S38), the
/// full set 0..=21, the full set without the opaque copy 9 and 10 (S44), or the full set
/// without the spherical/DDGI data storage buffer 21 (the transparent OIT pass).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GroupSet {
    Base,
    Opaque,
    Full,
    Transparent,
}

/// What `upload` has to do: rebuild the bind group and/or write each uniform.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Pending {
    bind_group: bool,
    shadow: bool,
    env_sh: bool,
    env: bool,
    local_lights: bool,
    gi_lights: bool,
    weather: bool,
    gi_params: bool,
    area_table: bool,
}

/// Device-free part of `LightingResources`: current views, uniform contents and the dirty
/// flags. Generic over the view type so the flag logic is tested without a GPU.
struct State<V> {
    dummies: Views<V>,
    views: Views<V>,
    bound_views: Views<V>,
    local_lights: [u8; LOCAL_LIGHTS_SIZE],
    uploaded_lights: [u8; LOCAL_LIGHTS_SIZE],
    /// `local_lights` with the records of the lights excluded from GI zeroed (`gi_excluded`).
    gi_lights: [u8; LOCAL_LIGHTS_SIZE],
    uploaded_gi_lights: [u8; LOCAL_LIGHTS_SIZE],
    /// Bit `i` set: dense record `i` feeds no GI (a light with `gi: false`).
    gi_excluded: [u64; MAX_LOCAL_LIGHTS / 64],
    shadow: [u8; SHADOW_GPU_SIZE],
    sh: [[f32; 4]; 9],
    sh_info: [f32; 4],
    sh_gi: [f32; 4],
    env: EnvGpu,
    weather: WeatherLightingGpu,
    uploaded_weather: WeatherLightingGpu,
    gi_params: [u8; GI_VOLUME_PARAMS_SIZE],
    uploaded_gi_params: [u8; GI_VOLUME_PARAMS_SIZE],
    area_table: [u8; AREA_STOCHASTIC_GPU_SIZE],
    uploaded_area_table: [u8; AREA_STOCHASTIC_GPU_SIZE],
    views_generation: u64,
    pending: Pending,
}

impl<V: Clone + PartialEq> State<V> {
    fn new(dummies: Views<V>) -> State<V> {
        State {
            views: dummies.clone(),
            bound_views: dummies.clone(),
            dummies,
            local_lights: [0; LOCAL_LIGHTS_SIZE],
            uploaded_lights: [0; LOCAL_LIGHTS_SIZE],
            gi_lights: [0; LOCAL_LIGHTS_SIZE],
            uploaded_gi_lights: [0; LOCAL_LIGHTS_SIZE],
            gi_excluded: [0; MAX_LOCAL_LIGHTS / 64],
            shadow: [0; SHADOW_GPU_SIZE],
            sh: [[0.0; 4]; 9],
            sh_info: [0.0; 4],
            sh_gi: [0.0; 4],
            env: EnvGpu::default(),
            weather: WeatherLightingGpu::default(),
            uploaded_weather: WeatherLightingGpu::default(),
            gi_params: [0; GI_VOLUME_PARAMS_SIZE],
            uploaded_gi_params: [0; GI_VOLUME_PARAMS_SIZE],
            area_table: [0; AREA_STOCHASTIC_GPU_SIZE],
            uploaded_area_table: [0; AREA_STOCHASTIC_GPU_SIZE],
            views_generation: 0,
            pending: Pending::default(),
        }
    }

    fn set_shadow(&mut self, view: V, uniform: &[u8; SHADOW_GPU_SIZE]) {
        self.views.shadow_map = view;
        self.shadow = *uniform;
        self.pending.bind_group = true;
        self.pending.shadow = true;
    }

    fn clear_shadow(&mut self) {
        self.views.shadow_map = self.dummies.shadow_map.clone();
        self.shadow = [0; SHADOW_GPU_SIZE];
        self.pending.bind_group = true;
        self.pending.shadow = true;
    }

    fn set_env(&mut self, cube: V, sh: [[f32; 4]; 9], info: [f32; 4]) {
        self.views.env_specular = cube;
        self.sh = sh;
        self.sh_info = info;
        self.pending.bind_group = true;
        self.pending.env_sh = true;
    }

    fn clear_env(&mut self) {
        self.views.env_specular = self.dummies.env_specular.clone();
        self.sh = [[0.0; 4]; 9];
        self.sh_info = [0.0; 4];
        self.pending.bind_group = true;
        self.pending.env_sh = true;
    }

    /// Stores `EnvSh.gi` and marks the `EnvSh` uniform for upload only when it differs.
    fn set_env_gi(&mut self, gi: [f32; 4]) {
        if self.sh_gi != gi {
            self.sh_gi = gi;
            self.pending.env_sh = true;
        }
    }

    fn set_brdf_lut(&mut self, view: V) {
        self.views.brdf_lut = view;
        self.pending.bind_group = true;
    }

    fn set_ao(&mut self, view: V) {
        self.views.ao = view;
        self.pending.bind_group = true;
    }

    fn clear_ao(&mut self) {
        self.views.ao = self.dummies.ao.clone();
        self.pending.bind_group = true;
    }

    fn set_contact(&mut self, view: V) {
        self.views.contact = view;
        self.pending.bind_group = true;
    }

    fn clear_contact(&mut self) {
        self.views.contact = self.dummies.contact.clone();
        self.pending.bind_group = true;
    }

    fn set_opaque_copy(&mut self, color: V, depth: V) {
        self.views.opaque_color = color;
        self.views.opaque_depth = depth;
        self.pending.bind_group = true;
    }

    fn clear_opaque_copy(&mut self) {
        self.views.opaque_color = self.dummies.opaque_color.clone();
        self.views.opaque_depth = self.dummies.opaque_depth.clone();
        self.pending.bind_group = true;
    }

    fn env_mut(&mut self) -> &mut EnvGpu {
        self.pending.env = true;
        &mut self.env
    }

    fn set_local_lights(&mut self, bytes: &[u8; LOCAL_LIGHTS_SIZE], tiles: V) {
        self.local_lights.copy_from_slice(bytes);
        self.gi_lights.copy_from_slice(bytes);
        for (index, record) in self.gi_lights.chunks_exact_mut(LIGHT_GPU_SIZE).enumerate() {
            if self.gi_excluded[index / 64] & (1 << (index % 64)) != 0 {
                record.fill(0);
            }
        }
        self.views.light_tiles = tiles;
    }

    fn clear_local_lights(&mut self) {
        self.local_lights.fill(0);
        self.gi_lights.fill(0);
        self.views.light_tiles = self.dummies.light_tiles.clone();
    }

    fn set_cloud_transmittance(&mut self, view: V, map: [f32; 4], light: [f32; 4]) {
        self.views.cloud_transmittance = view;
        self.weather.map = map;
        self.weather.light = light;
        self.pending.bind_group = true;
    }

    fn clear_cloud_transmittance(&mut self) {
        self.views.cloud_transmittance = self.dummies.cloud_transmittance.clone();
        self.weather.map = WeatherLightingGpu::default().map;
        self.weather.light = WeatherLightingGpu::default().light;
        self.pending.bind_group = true;
    }

    fn set_physical_atmosphere(&mut self, enabled: bool) {
        self.weather.flags[0] = u32::from(enabled);
    }

    /// Assigns the S38 GI views and params only; `None` keeps the binding-14 dummy. It marks
    /// nothing pending: `take_pending` compares the views and params with the uploaded ones.
    fn set_gi(&mut self, screen: Option<V>, volume: V, params: &[u8; GI_VOLUME_PARAMS_SIZE]) {
        self.views.gi_screen = match screen {
            Some(screen) => screen,
            None => self.dummies.gi_screen.clone(),
        };
        self.views.gi_volume = volume;
        self.gi_params = *params;
    }

    /// Restores the GI dummies (binding 14, 17) and zero params without forcing a rebuild.
    fn clear_gi(&mut self) {
        self.views.gi_screen = self.dummies.gi_screen.clone();
        self.views.gi_volume = self.dummies.gi_volume.clone();
        self.gi_params = [0; GI_VOLUME_PARAMS_SIZE];
    }

    /// Assigns the S44 area shadow mask view and slot table bytes only. It marks nothing
    /// pending: `take_pending` compares the view and the bytes with the bound and uploaded ones.
    fn set_area_shadow(&mut self, view: V, table: &[u8; AREA_STOCHASTIC_GPU_SIZE]) {
        self.views.area_shadow_mask = view;
        self.area_table = *table;
    }

    /// Restores the dummy mask (ones in every layer) and the all-zero table, marking nothing.
    fn clear_area_shadow(&mut self) {
        self.views.area_shadow_mask = self.dummies.area_shadow_mask.clone();
        self.area_table = [0; AREA_STOCHASTIC_GPU_SIZE];
    }

    /// Assigns the local shadow array (binding 22); `take_pending` compares it with the bound one.
    fn set_local_shadow(&mut self, view: V) {
        self.views.local_shadow = view;
    }

    /// Restores the 1x1 dummy (0 = not baked: every shadowed light reads as unoccluded).
    fn clear_local_shadow(&mut self) {
        self.views.local_shadow = self.dummies.local_shadow.clone();
    }

    /// The view assigned to the forward-class group-1 `slot`, or None outside the fixed set
    /// (0, 3, 7, 8, 9, 10, 14, 15, 20).
    fn slot_view(&self, slot: u32) -> Option<&V> {
        match slot {
            0 => Some(&self.views.shadow_map),
            3 => Some(&self.views.env_specular),
            7 => Some(&self.views.ao),
            8 => Some(&self.views.contact),
            9 => Some(&self.views.opaque_color),
            10 => Some(&self.views.opaque_depth),
            14 => Some(&self.views.gi_screen),
            15 => Some(&self.views.cloud_transmittance),
            20 => Some(&self.views.area_shadow_mask),
            _ => None,
        }
    }

    fn slot_view_mut(&mut self, slot: u32) -> Option<&mut V> {
        match slot {
            0 => Some(&mut self.views.shadow_map),
            3 => Some(&mut self.views.env_specular),
            7 => Some(&mut self.views.ao),
            8 => Some(&mut self.views.contact),
            9 => Some(&mut self.views.opaque_color),
            10 => Some(&mut self.views.opaque_depth),
            14 => Some(&mut self.views.gi_screen),
            15 => Some(&mut self.views.cloud_transmittance),
            20 => Some(&mut self.views.area_shadow_mask),
            _ => None,
        }
    }

    /// Assigns only the view of `slot` and marks the bind group dirty; `take_pending` still
    /// compares the views with the bound ones, so setting the same view again rebuilds
    /// nothing. Returns false outside the fixed set, leaving the state unchanged.
    fn set_slot_view(&mut self, slot: u32, view: V) -> bool {
        let Some(current) = self.slot_view_mut(slot) else {
            return false;
        };
        *current = view;
        self.pending.bind_group = true;
        true
    }

    /// Returns the pending work and marks everything clean.
    fn take_pending(&mut self) -> Pending {
        self.pending.bind_group = self.views != self.bound_views;
        if self.pending.bind_group {
            self.bound_views = self.views.clone();
            self.views_generation += 1;
        }
        self.pending.local_lights = self.local_lights != self.uploaded_lights;
        if self.pending.local_lights {
            self.uploaded_lights.copy_from_slice(&self.local_lights);
        }
        self.pending.gi_lights = self.gi_lights != self.uploaded_gi_lights;
        if self.pending.gi_lights {
            self.uploaded_gi_lights.copy_from_slice(&self.gi_lights);
        }
        self.pending.weather = self.weather.cpu_changed(&self.uploaded_weather);
        if self.pending.weather {
            self.uploaded_weather.map = self.weather.map;
            self.uploaded_weather.light = self.weather.light;
            self.uploaded_weather.flags = self.weather.flags;
        }
        self.pending.gi_params = self.gi_params != self.uploaded_gi_params;
        if self.pending.gi_params {
            self.uploaded_gi_params = self.gi_params;
        }
        self.pending.area_table = self.area_table != self.uploaded_area_table;
        if self.pending.area_table {
            self.uploaded_area_table = self.area_table;
        }
        std::mem::take(&mut self.pending)
    }

    /// Little-endian `EnvSh` bytes: 9 SH coefficients @0, `info` @144, `gi` @160.
    fn sh_bytes(&self) -> [u8; ENV_SH_SIZE] {
        let mut out = [0u8; ENV_SH_SIZE];
        let values = self
            .sh
            .iter()
            .chain([&self.sh_info, &self.sh_gi])
            .flat_map(|v| v.iter());
        for (chunk, value) in out.as_chunks_mut::<4>().0.iter_mut().zip(values) {
            chunk.copy_from_slice(&value.to_le_bytes());
        }
        out
    }
}

/// f16 bits of a finite f32 (round to nearest even; values below the f16 normal range flush
/// to zero, values above it become infinity). Used only to fill the dummy textures.
fn f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mantissa = bits & 0x7f_ffff;
    if exponent <= 0 {
        return sign;
    }
    if exponent >= 31 {
        return sign | 0x7c00;
    }
    let mut half = ((exponent as u32) << 10) | (mantissa >> 13);
    let rest = mantissa & 0x1fff;
    if rest > 0x1000 || (rest == 0x1000 && half & 1 == 1) {
        // a carry into the exponent is the correct rounding
        half += 1;
    }
    sign | half as u16
}

/// Little-endian f16 texel bytes.
pub(crate) fn f16_texel(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|v| f16_bits(*v).to_le_bytes())
        .collect()
}

const VISIBILITY: wgpu::ShaderStages = wgpu::ShaderStages::VERTEX_FRAGMENT;

fn texture_entry(
    binding: u32,
    sample_type: wgpu::TextureSampleType,
    view_dimension: wgpu::TextureViewDimension,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: VISIBILITY,
        ty: wgpu::BindingType::Texture {
            sample_type,
            view_dimension,
            multisampled: false,
        },
        count: None,
    }
}

fn sampler_entry(binding: u32, kind: wgpu::SamplerBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: VISIBILITY,
        ty: wgpu::BindingType::Sampler(kind),
        count: None,
    }
}

fn uniform_entry(binding: u32, size: usize) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: VISIBILITY,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: NonZeroU64::new(size as u64),
        },
        count: None,
    }
}

/// The full S44 group-1 binding set, ascending: 0..=22. Bindings 14, 17 and 18 are the GI
/// screen texture, the volume atlas and the 96 B volume params; 19 and 20 are the 80 B area
/// stochastic table and the two-layer area shadow mask; 22 is the local-light cube shadow array
/// (R32Float distances, read with textureLoad only).
fn layout_entries() -> [wgpu::BindGroupLayoutEntry; 23] {
    use wgpu::TextureSampleType as S;
    use wgpu::TextureViewDimension as D;
    let filterable = S::Float { filterable: true };
    let fragment = wgpu::ShaderStages::FRAGMENT;
    let base = base_layout_entries();
    std::array::from_fn(|index| match index {
        14 => wgpu::BindGroupLayoutEntry {
            visibility: fragment,
            ..texture_entry(14, filterable, D::D2)
        },
        17 => wgpu::BindGroupLayoutEntry {
            visibility: fragment,
            ..texture_entry(17, filterable, D::D3)
        },
        18 => wgpu::BindGroupLayoutEntry {
            visibility: fragment,
            ..uniform_entry(18, GI_VOLUME_PARAMS_SIZE)
        },
        19 => wgpu::BindGroupLayoutEntry {
            visibility: fragment,
            ..uniform_entry(19, AREA_STOCHASTIC_GPU_SIZE)
        },
        20 => wgpu::BindGroupLayoutEntry {
            visibility: fragment,
            ..texture_entry(20, filterable, D::D2Array)
        },
        21 => wgpu::BindGroupLayoutEntry {
            binding: 21,
            visibility: fragment,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: NonZeroU64::new(16),
            },
            count: None,
        },
        22 => wgpu::BindGroupLayoutEntry {
            visibility: fragment,
            ..texture_entry(22, S::Float { filterable: false }, D::D2Array)
        },
        index if index < 14 => base[index],
        index => base[index - 1],
    })
}

/// The S44 opaque group-1 binding set: the full set without 9 and 10 (the opaque colour and
/// depth), ascending: 0..=8 and 11..=21. Each entry is the full set's entry with its number.
fn opaque_layout_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
    layout_entries()
        .into_iter()
        .filter(|entry| entry.binding != 9 && entry.binding != 10)
        .collect()
}

/// The transparent group-1 binding set: the full set without 21, ascending: 0..=20. Only the
/// Forward and VgShade shaders declare binding 21 (the spherical/DDGI data storage buffer), and
/// a Transparent pipeline adds the three OIT storage buffers of group 2 to the five fragment
/// storage buffers of group 0: with 21 its layout would need 9 fragment storage buffers, over
/// the WebGPU default `maxStorageBuffersPerShaderStage` of 8.
fn transparent_layout_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
    layout_entries()
        .into_iter()
        .filter(|entry| entry.binding != 21)
        .collect()
}

/// The pre-P4 group-1 binding set, ascending: 0..=13, 15 and 16.
fn base_layout_entries() -> [wgpu::BindGroupLayoutEntry; 16] {
    use wgpu::TextureSampleType as S;
    use wgpu::TextureViewDimension as D;
    let filterable = S::Float { filterable: true };
    let fragment = wgpu::ShaderStages::FRAGMENT;
    [
        texture_entry(0, S::Depth, D::D2Array),
        sampler_entry(1, wgpu::SamplerBindingType::Comparison),
        uniform_entry(2, SHADOW_GPU_SIZE),
        texture_entry(3, filterable, D::Cube),
        uniform_entry(4, ENV_SH_SIZE),
        texture_entry(5, filterable, D::D2),
        sampler_entry(6, wgpu::SamplerBindingType::Filtering),
        texture_entry(7, filterable, D::D2),
        texture_entry(8, filterable, D::D2),
        texture_entry(9, filterable, D::D2),
        texture_entry(10, S::Float { filterable: false }, D::D2),
        uniform_entry(11, EnvGpu::SIZE),
        wgpu::BindGroupLayoutEntry {
            visibility: fragment,
            ..uniform_entry(12, LOCAL_LIGHTS_SIZE)
        },
        wgpu::BindGroupLayoutEntry {
            visibility: fragment,
            ..texture_entry(13, S::Uint, D::D2Array)
        },
        wgpu::BindGroupLayoutEntry {
            visibility: fragment,
            ..texture_entry(15, filterable, D::D2Array)
        },
        wgpu::BindGroupLayoutEntry {
            visibility: fragment,
            ..uniform_entry(16, WeatherLightingGpu::SIZE)
        },
    ]
}

/// A 1x1 texture (`layers` array layers) filled with `texel` in every layer.
fn dummy_texture(
    gpu: &GpuContext,
    label: &str,
    format: wgpu::TextureFormat,
    layers: u32,
    texel: &[u8],
) -> wgpu::Texture {
    let size = wgpu::Extent3d {
        width: 1,
        height: 1,
        depth_or_array_layers: layers,
    };
    let texture = gpu.device().create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let data = texel.repeat(layers as usize);
    gpu.queue().write_texture(
        texture.as_image_copy(),
        &data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(texel.len() as u32),
            rows_per_image: Some(1),
        },
        size,
    );
    texture
}

/// A 1x1x1 `Rgba16Float` 3D texture filled with `texel` (S38 binding 17).
fn dummy_volume_texture(gpu: &GpuContext, label: &str, texel: &[u8]) -> wgpu::Texture {
    let size = wgpu::Extent3d {
        width: 1,
        height: 1,
        depth_or_array_layers: 1,
    };
    let texture = gpu.device().create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    gpu.queue().write_texture(
        texture.as_image_copy(),
        texel,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(8),
            rows_per_image: Some(1),
        },
        size,
    );
    texture
}

fn view_of(texture: &wgpu::Texture, dimension: wgpu::TextureViewDimension) -> wgpu::TextureView {
    texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(dimension),
        ..Default::default()
    })
}

/// Layers of the dummy shadow map. Two, not one: the GL backend of wgpu creates a 1-layer
/// D2 texture as TEXTURE_2D, and a `texture_depth_2d_array` view of it does not read back.
const DUMMY_SHADOW_LAYERS: u32 = 2;

/// Creates the dummy views: depth 1 (2d array), env cube of DUMMY_ENV_COLOR, the BRDF/LTC
/// atlas with its BRDF region (1, 0), ao/contact 1, opaque colour black, opaque depth 1,
/// GI screen (0, 0, 0, 1), a 1x1x1 volume of (0, 0, 0, 12.8) (S38, no hit) and the S44 area
/// shadow mask of ones in every layer.
/// Depth32Float cannot be written by a copy, so each shadow dummy layer is cleared to 1.0
/// by a render pass.
fn create_dummies(gpu: &GpuContext) -> Views<wgpu::TextureView> {
    use wgpu::TextureViewDimension as D;
    let shadow = gpu.device().create_texture(&wgpu::TextureDescriptor {
        label: Some("raa-pipeline.dummy.shadow_map"),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: DUMMY_SHADOW_LAYERS,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let mut encoder = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("raa-pipeline.dummy.clear"),
        });
    for layer in 0..DUMMY_SHADOW_LAYERS {
        let attachment = shadow.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(D::D2),
            base_array_layer: layer,
            array_layer_count: Some(1),
            ..Default::default()
        });
        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("raa-pipeline.dummy.shadow_clear"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &attachment,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
    }

    let [r, g, b] = DUMMY_ENV_COLOR;
    let env = dummy_texture(
        gpu,
        "raa-pipeline.dummy.env_specular",
        HDR_FORMAT,
        6,
        &f16_texel(&[r, g, b, 1.0]),
    );
    let lut = create_brdf_atlas(gpu, "raa-pipeline.dummy.brdf_lut", [1.0, 0.0]);
    let one = dummy_texture(
        gpu,
        "raa-pipeline.dummy.one",
        wgpu::TextureFormat::R16Float,
        1,
        &f16_texel(&[1.0]),
    );
    let black = dummy_texture(
        gpu,
        "raa-pipeline.dummy.opaque_color",
        HDR_FORMAT,
        1,
        &f16_texel(&[0.0; 4]),
    );
    let depth = dummy_texture(
        gpu,
        "raa-pipeline.dummy.opaque_depth",
        wgpu::TextureFormat::R32Float,
        1,
        &1.0f32.to_le_bytes(),
    );
    gpu.queue().submit([encoder.finish()]);

    let one_view = view_of(&one, D::D2);
    let tiles = dummy_texture(
        gpu,
        "raa-pipeline.dummy.light_tiles",
        wgpu::TextureFormat::R32Uint,
        TILE_WORDS,
        &0u32.to_le_bytes(),
    );
    // S10 disabled cloud transmittance: a valid initialized 1x1 two-layer texture of ones.
    let transmittance = dummy_texture(
        gpu,
        "raa-pipeline.dummy.cloud_transmittance",
        wgpu::TextureFormat::Rgba16Float,
        2,
        &f16_texel(&[1.0; 4]),
    );
    let gi_screen = dummy_texture(
        gpu,
        "raa-pipeline.dummy.gi_screen",
        HDR_FORMAT,
        1,
        &f16_texel(&[0.0, 0.0, 0.0, 1.0]),
    );
    let gi_volume = dummy_volume_texture(
        gpu,
        "raa-pipeline.dummy.gi_volume",
        &f16_texel(&[0.0, 0.0, 0.0, 12.8]),
    );
    let area_mask = dummy_texture(
        gpu,
        "raa-pipeline.dummy.area_shadow_mask",
        HDR_FORMAT,
        AREA_SHADOW_MASK_LAYERS,
        &f16_texel(&[1.0; 4]),
    );
    // Binding 22: one zero texel = "not baked", so a shadowed light reads as unoccluded.
    let local_shadow = dummy_texture(
        gpu,
        "raa-pipeline.dummy.local_shadow",
        wgpu::TextureFormat::R32Float,
        1,
        &0.0f32.to_le_bytes(),
    );
    Views {
        shadow_map: view_of(&shadow, D::D2Array),
        env_specular: view_of(&env, D::Cube),
        brdf_lut: view_of(&lut, D::D2),
        ao: one_view.clone(),
        contact: one_view,
        opaque_color: view_of(&black, D::D2),
        opaque_depth: view_of(&depth, D::D2),
        light_tiles: view_of(&tiles, D::D2Array),
        cloud_transmittance: view_of(&transmittance, D::D2Array),
        gi_screen: view_of(&gi_screen, D::D2),
        gi_volume: view_of(&gi_volume, D::D3),
        area_shadow_mask: view_of(&area_mask, D::D2Array),
        local_shadow: view_of(&local_shadow, D::D2Array),
        contact_with_screen_depth: None,
    }
}

fn uniform_buffer(gpu: &GpuContext, label: &str, contents: &[u8]) -> wgpu::Buffer {
    let buffer = gpu.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: contents.len() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    gpu.queue().write_buffer(&buffer, 0, contents);
    buffer
}

/// Group-1 lighting resources (S10). Created with 1x1 dummies; feature passes set their
/// resources, and `clear_*` returns them to the dummies. Every setter marks the bind group
/// dirty and/or a uniform changed; the pipeline's prepare uploads them (`upload`).
pub struct LightingResources {
    layout: wgpu::BindGroupLayout,
    bind_group: wgpu::BindGroup,
    base_layout: wgpu::BindGroupLayout,
    base_bind_group: wgpu::BindGroup,
    opaque_layout: wgpu::BindGroupLayout,
    opaque_bind_group: wgpu::BindGroup,
    transparent_layout: wgpu::BindGroupLayout,
    /// Full (with 21) when the device allows 9 fragment storage buffers, else Transparent.
    transparent_set: GroupSet,
    transparent_bind_group: wgpu::BindGroup,
    shadow_cmp: wgpu::Sampler,
    linear_clamp: wgpu::Sampler,
    shadow_buffer: wgpu::Buffer,
    sh_buffer: wgpu::Buffer,
    env_buffer: wgpu::Buffer,
    /// What `upload` last wrote to `shadow_buffer` and `env_buffer` (their only writer): a frame whose shadow or
    /// environment bytes did not change skips the queue write.
    shadow_written: UniformCache,
    env_written: UniformCache,
    light_buffer: wgpu::Buffer,
    gi_light_buffer: wgpu::Buffer,
    weather_buffer: wgpu::Buffer,
    gi_params_buffer: wgpu::Buffer,
    area_table_buffer: wgpu::Buffer,
    spherical_dummy: wgpu::Buffer,
    spherical_gi: Option<(wgpu::Buffer, wgpu::Buffer)>,
    spherical_dirty: bool,
    /// The shadow-casting local lights of this frame (raa-lit `light.tiles` publishes them).
    local_shadow_slots: Vec<LocalShadowSlot>,
    state: State<wgpu::TextureView>,
    /// Forward "layers-interlaced" cadence of the frame (raa-lit `set_interlace`).
    interlace: crate::LightingInterlace,
    frame_gpu: FrameGpuTime,
}

/// GPU time of the frames the pipeline last measured, for passes that size their work to the
/// frame (a pass sets `wanted` in its prepare; the pipeline then samples every frame's pass
/// timestamps and publishes them here, one or two frames late).
#[derive(Clone, Debug, Default)]
pub struct FrameGpuTime {
    pub wanted: bool,
    /// Milliseconds of each feature pass in pipeline order, from the last completed sample.
    pub passes: Vec<(String, f64)>,
}

impl FrameGpuTime {
    /// Sum of every pass but `except`, or `None` before the first sample.
    pub fn others_ms(&self, except: &str) -> Option<f64> {
        if self.passes.is_empty() {
            return None;
        }
        Some(self.passes.iter().filter(|(n, _)| n != except).map(|(_, ms)| ms).sum())
    }
}

impl LightingResources {
    /// Asks the pipeline to measure every frame's pass GPU times (see [`FrameGpuTime`]).
    pub fn request_frame_gpu_time(&mut self) {
        self.frame_gpu.wanted = true;
    }

    /// The last published pass GPU times.
    pub fn frame_gpu_time(&self) -> &FrameGpuTime {
        &self.frame_gpu
    }

    pub(crate) fn frame_gpu_time_mut(&mut self) -> &mut FrameGpuTime {
        &mut self.frame_gpu
    }

    /// Creates the full and base layouts, samplers, uniforms and dummies, and both bind groups.
    pub fn new(gpu: &GpuContext) -> LightingResources {
        let device = gpu.device();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("raa-pipeline.lighting"),
            entries: &layout_entries(),
        });
        let base_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("raa-pipeline.lighting.base"),
            entries: &base_layout_entries(),
        });
        let shadow_cmp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("raa-pipeline.shadow_cmp"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let linear_clamp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("raa-pipeline.linear_clamp"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let state = State::new(create_dummies(gpu));
        let shadow_buffer = uniform_buffer(gpu, "raa-pipeline.shadow_gpu", &state.shadow);
        let sh_buffer = uniform_buffer(gpu, "raa-pipeline.env_sh", &state.sh_bytes());
        let env_buffer = uniform_buffer(gpu, "raa-pipeline.env_gpu", &state.env.to_bytes());
        let light_buffer = uniform_buffer(gpu, "raa-pipeline.local_lights", &state.local_lights);
        let gi_light_buffer = uniform_buffer(gpu, "raa-pipeline.gi_local_lights", &state.gi_lights);
        let weather_buffer = uniform_buffer(
            gpu,
            "raa-pipeline.weather_lighting",
            &state.weather.to_bytes(),
        );
        let gi_params_buffer =
            uniform_buffer(gpu, "raa-pipeline.gi_volume_params", &state.gi_params);
        let area_table_buffer =
            uniform_buffer(gpu, "raa-pipeline.area_stochastic", &state.area_table);
        let opaque_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("raa-pipeline.lighting.opaque"),
            entries: &opaque_layout_entries(),
        });
        // A device with 9+ fragment storage buffers keeps 21 in the transparent set (the water's
        // DDGI lookup in pass_transparent reads it); otherwise the full set without 21.
        let transparent_set = if device.limits().max_storage_buffers_per_shader_stage >= 9 {
            GroupSet::Full
        } else {
            GroupSet::Transparent
        };
        let transparent_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("raa-pipeline.lighting.transparent"),
                entries: &if transparent_set == GroupSet::Full {
                    layout_entries().to_vec()
                } else {
                    transparent_layout_entries()
                },
            });
        let spherical_dummy = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("raa-pipeline.dummy.spherical_gi"),
            size: 48,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let uniforms = [
            &shadow_buffer,
            &sh_buffer,
            &env_buffer,
            &light_buffer,
            &weather_buffer,
            &gi_params_buffer,
            &area_table_buffer,
            &spherical_dummy,
        ];
        let samplers = [&shadow_cmp, &linear_clamp];
        let bind_group = build_bind_group(
            gpu,
            &layout,
            &state.views,
            samplers,
            uniforms,
            GroupSet::Full,
        );
        let base_bind_group = build_bind_group(
            gpu,
            &base_layout,
            &state.views,
            samplers,
            uniforms,
            GroupSet::Base,
        );
        let opaque_bind_group = build_bind_group(
            gpu,
            &opaque_layout,
            &state.views,
            samplers,
            uniforms,
            GroupSet::Opaque,
        );
        let transparent_bind_group = build_bind_group(
            gpu,
            &transparent_layout,
            &state.views,
            samplers,
            uniforms,
            transparent_set,
        );
        LightingResources {
            frame_gpu: FrameGpuTime::default(),
            layout,
            bind_group,
            base_layout,
            base_bind_group,
            opaque_layout,
            opaque_bind_group,
            transparent_layout,
            transparent_bind_group,
            transparent_set,
            shadow_cmp,
            linear_clamp,
            shadow_buffer,
            sh_buffer,
            env_buffer,
            shadow_written: UniformCache::new(),
            env_written: UniformCache::new(),
            light_buffer,
            gi_light_buffer,
            weather_buffer,
            gi_params_buffer,
            area_table_buffer,
            spherical_dummy,
            spherical_gi: None,
            spherical_dirty: false,
            local_shadow_slots: Vec::new(),
            state,
            interlace: crate::LightingInterlace::default(),
        }
    }

    /// The forward "layers-interlaced" state of the frame being prepared and recorded.
    pub fn interlace(&self) -> crate::LightingInterlace {
        self.interlace
    }

    /// Set by raa-lit's prepare each frame, before the pipeline prepares its passes. Not a
    /// GPU resource: it marks nothing dirty.
    pub fn set_interlace(&mut self, interlace: crate::LightingInterlace) {
        self.interlace = interlace;
    }

    /// The full S38 group-1 layout (bindings 0..=18) every lit pass uses at `@group(1)`.
    pub fn layout(&self) -> &wgpu::BindGroupLayout {
        &self.layout
    }

    /// The current full group-1 bind group (rebuilt by the pipeline's prepare when dirty).
    pub fn bind_group(&self) -> &wgpu::BindGroup {
        &self.bind_group
    }

    /// The pre-P4 group-1 layout (bindings 0..=13, 15, 16) for pipelines whose fragment stage
    /// would exceed the WebGPU sampled-texture limit with the full set.
    pub fn base_layout(&self) -> &wgpu::BindGroupLayout {
        &self.base_layout
    }

    /// The current pre-P4 bind group over the same resources; rebuilt with the full group.
    pub fn base_bind_group(&self) -> &wgpu::BindGroup {
        &self.base_bind_group
    }

    /// The S44 opaque group-1 layout: the full set 0..=21 without the opaque colour and depth
    /// (9 and 10), with 10 sampled textures, 2 samplers and 7 uniforms. Consumers: vg.gbuffer,
    /// vg.shade, raa-ssr (fs_trace and fs_composite) and raa-shafts, which never read 9 or 10.
    ///
    /// Handoff: the downstream card "raa-shader: forward area-light branch reads the stochastic
    /// shadow mask (bindings 19/20) and blends it over the band" calls
    /// `LightingResources::opaque_layout` and `LightingResources::opaque_bind_group`. Today both
    /// are built in `LightingResources::new` from the module-private `opaque_layout_entries`
    /// (`layout_entries` without 9 and 10) and rebuilt in `LightingResources::upload` with the
    /// full group, over the same views and uniforms; the layout has no binding 9 or 10.
    pub fn opaque_layout(&self) -> &wgpu::BindGroupLayout {
        &self.opaque_layout
    }

    /// The current S44 opaque bind group (see `opaque_layout`); rebuilt with the full group.
    pub fn opaque_bind_group(&self) -> &wgpu::BindGroup {
        &self.opaque_bind_group
    }

    /// The transparent group-1 layout: the full set without binding 21 (the spherical/DDGI
    /// data), so a Transparent pipeline with the three OIT storage buffers of group 2 stays
    /// within the WebGPU default of 8 fragment storage buffers. Consumer: raa-oit.
    pub fn transparent_layout(&self) -> &wgpu::BindGroupLayout {
        &self.transparent_layout
    }

    /// The current transparent bind group (see `transparent_layout`); rebuilt with the full
    /// group, over the same views and uniforms.
    pub fn transparent_bind_group(&self) -> &wgpu::BindGroup {
        &self.transparent_bind_group
    }

    /// Sets the cascaded shadow map (a `texture_depth_2d_array` view) and its 320 B
    /// `ShadowGpu` uniform bytes.
    pub fn set_shadow(&mut self, view: wgpu::TextureView, uniform: &[u8; 320]) {
        self.state.set_shadow(view, uniform);
    }

    /// Returns to the dummy shadow map (depth 1) and a zero `ShadowGpu` (enabled 0).
    pub fn clear_shadow(&mut self) {
        self.state.clear_shadow();
    }

    /// Sets the prefiltered env cube, the SH9 irradiance coefficients and `EnvSh.info`
    /// (specular intensity, diffuse intensity, max mip, enabled).
    pub fn set_env(&mut self, cube: wgpu::TextureView, sh: [[f32; 4]; 9], info: [f32; 4]) {
        self.state.set_env(cube, sh, info);
    }

    /// Returns to the dummy ambient-colour cube and a zero `EnvSh` (enabled 0).
    pub fn clear_env(&mut self) {
        self.state.clear_env();
    }

    /// Sets `EnvSh.gi` (bytes 160..176): x the GI specular weight `w_gi`, y/z/w 0 and
    /// reserved. The value is stored and marks the `EnvSh` uniform for upload only when it
    /// differs from the stored one; `set_env` and `clear_env` leave it untouched.
    ///
    /// Handoff: the downstream card "IBL specular replaced by the GI irradiance estimate
    /// while GI is active" calls `LightingResources::set_env_gi` from
    /// `IblHandle::apply_pending`; today it stores the four floats and marks the `EnvSh`
    /// uniform for upload.
    pub fn set_env_gi(&mut self, gi: [f32; 4]) {
        self.state.set_env_gi(gi);
    }

    /// Returns the stored `EnvSh.gi` value (zeros by default).
    pub fn env_gi(&self) -> [f32; 4] {
        self.state.sh_gi
    }

    /// Sets the Rgba16Float 128 x 192 BRDF/LTC atlas of contract brdf-ltc-atlas, whose
    /// BRDF region holds (scale, bias).
    pub fn set_brdf_lut(&mut self, view: wgpu::TextureView) {
        self.state.set_brdf_lut(view);
    }

    /// Sets the R16Float screen-space AO texture.
    pub fn set_ao(&mut self, view: wgpu::TextureView) {
        self.state.set_ao(view);
    }

    /// Returns to the dummy AO (1).
    pub fn clear_ao(&mut self) {
        self.state.clear_ao();
    }

    /// Sets the R16Float contact-shadow texture.
    pub fn set_contact(&mut self, view: wgpu::TextureView) {
        self.state.set_contact(view);
    }

    /// Returns to the dummy contact shadow (1).
    pub fn clear_contact(&mut self) {
        self.state.clear_contact();
    }

    /// Sets the opaque HDR colour copy (HDR_FORMAT, with mips) and the R32Float opaque depth.
    pub fn set_opaque_copy(&mut self, color: wgpu::TextureView, depth: wgpu::TextureView) {
        self.state.set_opaque_copy(color, depth);
    }

    /// Returns to the dummy opaque copy (black colour, depth 1).
    pub fn clear_opaque_copy(&mut self) {
        self.state.clear_opaque_copy();
    }

    /// Handoff: `LightingResources::set_local_lights(&mut self, bytes: &[u8; 16384],
    /// tiles: wgpu::TextureView) -> ()` in `crates/raa-pipeline/src/lighting.rs` accepts
    /// `LocalLights::write_gpu` dense records and the current viewport's R32Uint D2Array
    /// tile view before forward recording. The tiling pass maintains its own equivalent
    /// compute uniform from these bytes and its own layout; this layout stays fragment-only.
    pub fn set_local_lights(&mut self, bytes: &[u8; LOCAL_LIGHTS_SIZE], tiles: wgpu::TextureView) {
        self.state.set_local_lights(bytes, tiles);
    }

    /// The dense records (bit `i` = record `i`) of the lights that feed no GI (`gi: false`):
    /// [`LightingResources::gi_local_lights_buffer`] and `gi_local_lights_bytes` hold them as
    /// zero records, so the GI passes neither light with them nor see them change. Applies from
    /// the next [`LightingResources::set_local_lights`].
    pub fn set_local_light_gi_mask(&mut self, excluded: [u64; MAX_LOCAL_LIGHTS / 64]) {
        self.state.gi_excluded = excluded;
    }

    /// Restores zero records and the 1x1x128 zero tile array. Disabled tiling calls this
    /// and clears `FrameGpu.light_info` before forward recording.
    pub fn clear_local_lights(&mut self) {
        self.state.clear_local_lights();
    }

    /// Publishes the Rgba16Float two-layer ground cloud-transmission map and the S10 weather
    /// `map`/`light` lanes. The view must be a `texture_2d_array` of two Rgba16Float layers:
    /// layer 0 holds the ground map, layer 1 texel (0,0) its mean. Everything is validated
    /// before publication; a refusal leaves the previous resources bound.
    pub fn set_cloud_transmittance(
        &mut self,
        view: wgpu::TextureView,
        map: [f32; 4],
        light: [f32; 4],
    ) -> Result<(), RaaError> {
        validate_weather_data(&map, &light)?;
        let texture = view.texture();
        if texture.dimension() != wgpu::TextureDimension::D2
            || texture.format() != wgpu::TextureFormat::Rgba16Float
            || texture.depth_or_array_layers() != 2
            || texture.sample_count() != 1
            || !texture
                .usage()
                .contains(wgpu::TextureUsages::TEXTURE_BINDING)
        {
            return Err(RaaError::Resource(format!(
                "cloud transmittance must be a texture_2d_array of two Rgba16Float layers \
                 sampled without MSAA, got {:?} {:?}x{} layers, sample count {} and usage {:?}",
                texture.format(),
                texture.size().width,
                texture.depth_or_array_layers(),
                texture.sample_count(),
                texture.usage()
            )));
        }
        self.state.set_cloud_transmittance(view, map, light);
        Ok(())
    }

    /// Returns to the S10 disabled dummies: the 1x1 two-layer ones texture and the neutral
    /// `map` (0, 0, 1, 0) and `light` (0, 1, 0, 0). The GPU-written transmission lane is
    /// left untouched; `raa_directional_radiance` ignores it while `flags.x` is 0.
    pub fn clear_cloud_transmittance(&mut self) {
        self.state.clear_cloud_transmittance();
    }

    /// Sets `WeatherLightingGpu.flags.x`, the physical-atmosphere enable.
    pub fn set_physical_atmosphere(&mut self, enabled: bool) {
        self.state.set_physical_atmosphere(enabled);
    }

    /// Publishes the S38 GI group-1 resources: an optional Rgba16Float D2 screen texture
    /// (`None` keeps the binding-14 dummy), the Rgba16Float D3 volume atlas and the 96 B
    /// `RaaGiVolumeParams`. The volume must be D3 Rgba16Float with `TEXTURE_BINDING`; the
    /// screen must be D2 Rgba16Float without MSAA. A refusal is `core.resource` and leaves
    /// the previous resources bound; a refused call changes nothing.
    ///
    /// Handoff: the downstream card "raa-pipeline: GI lighting tests (inline state tests and
    /// resources.rs)" drives `LightingResources::set_gi` and the module-private
    /// `State::set_gi`, `State::clear_gi`, `layout_entries` and `base_layout_entries`; it
    /// also reads `Views.gi_screen`, `Views.gi_volume`, `State.gi_params` and
    /// `State.views_generation`. `State::set_gi` only assigns the views and params, so
    /// `State::take_pending` decides `Pending.gi_params` and the bind-group rebuild by
    /// comparing them with the uploaded bytes and the bound views
    /// (lighting.rs:332 `State::take_pending`).
    pub fn set_gi(
        &mut self,
        screen: Option<wgpu::TextureView>,
        volume: wgpu::TextureView,
        params: &[u8; GI_VOLUME_PARAMS_SIZE],
    ) -> Result<(), RaaError> {
        let texture = volume.texture();
        if texture.dimension() != wgpu::TextureDimension::D3
            || texture.format() != wgpu::TextureFormat::Rgba16Float
            || !texture
                .usage()
                .contains(wgpu::TextureUsages::TEXTURE_BINDING)
        {
            return Err(RaaError::Resource(format!(
                "GI volume must be a 3D Rgba16Float texture with TEXTURE_BINDING, got {:?} \
                 {:?}, usage {:?}",
                texture.dimension(),
                texture.format(),
                texture.usage()
            )));
        }
        if let Some(screen) = &screen {
            let texture = screen.texture();
            if texture.dimension() != wgpu::TextureDimension::D2
                || texture.format() != wgpu::TextureFormat::Rgba16Float
                || texture.sample_count() != 1
            {
                return Err(RaaError::Resource(format!(
                    "GI screen must be a single-sample 2D Rgba16Float texture, got {:?} {:?}, \
                     sample count {}",
                    texture.dimension(),
                    texture.format(),
                    texture.sample_count()
                )));
            }
        }
        self.state.set_gi(screen, volume, params);
        Ok(())
    }

    /// Restores the S38 GI dummies: binding 14 (0, 0, 0, 1), binding 17 (0, 0, 0, 12.8) and
    /// zeros at binding 18.
    pub fn clear_gi(&mut self) {
        self.state.clear_gi();
    }

    /// Publishes the S44 area shadow mask (binding 20) and its 80-byte slot table (binding 19).
    /// The mask must be a D2 Rgba16Float texture, single-sampled, with at least
    /// `AREA_SHADOW_MASK_LAYERS` array layers and `TEXTURE_BINDING`; otherwise this is refused
    /// with `core.resource` and nothing changes. An accepted call only assigns the view and the
    /// bytes; the next `upload` writes the buffer and rebuilds the groups when they changed.
    ///
    /// Handoff: the downstream card "raa-gi: AreaShadowPart and the gi.area-shadow feature pass
    /// (order 43) publishing the mask" calls `LightingResources::set_area_shadow`,
    /// `LightingResources::clear_area_shadow` and `LightingResources::area_stochastic_buffer`.
    /// Today nothing in the crate calls `set_area_shadow` yet: the group-1 dummies stay bound
    /// until a caller publishes a mask, and `LightingResources::upload` then writes binding 19
    /// from `State::area_table` when it differs from `State::uploaded_area_table`.
    pub fn set_area_shadow(
        &mut self,
        mask: wgpu::TextureView,
        table: &[u8; AREA_STOCHASTIC_GPU_SIZE],
    ) -> Result<(), RaaError> {
        let texture = mask.texture();
        if texture.dimension() != wgpu::TextureDimension::D2
            || texture.format() != wgpu::TextureFormat::Rgba16Float
            || texture.depth_or_array_layers() < AREA_SHADOW_MASK_LAYERS
            || texture.sample_count() != 1
            || !texture
                .usage()
                .contains(wgpu::TextureUsages::TEXTURE_BINDING)
        {
            return Err(RaaError::Resource(format!(
                "area shadow mask must be a 2D Rgba16Float texture with at least {} array layers, \
                 sampled without MSAA and with TEXTURE_BINDING, got {:?} {:?} with {} layers, \
                 sample count {} and usage {:?}",
                AREA_SHADOW_MASK_LAYERS,
                texture.dimension(),
                texture.format(),
                texture.depth_or_array_layers(),
                texture.sample_count(),
                texture.usage()
            )));
        }
        self.state.set_area_shadow(mask, table);
        Ok(())
    }

    /// Restores the S44 dummies: the 1x1 mask of ones in every array layer and the all-zero
    /// slot table (no mid tier). Nothing is written here; the next `upload` publishes it.
    pub fn clear_area_shadow(&mut self) {
        self.state.clear_area_shadow();
    }

    /// Returns a clone of the view assigned to the forward-class group-1 binding `slot`:
    /// 0 shadow_map, 3 env_specular, 7 ao, 8 contact, 9 opaque_color, 10 opaque_depth,
    /// 14 gi_screen, 15 cloud_transmittance, 20 area_shadow_mask. Any other number gives
    /// None. Today the view is the one `State::slot_view` holds; cloning it allocates
    /// nothing.
    ///
    /// Handoff: card 'Slots 2/3: executor extension slots, graph frame binding slot and G-buffer inputs' calls `LightingResources::slot_view(&self, slot: u32) -> Option<wgpu::TextureView>` and `LightingResources::set_slot_view(&mut self, slot: u32, view: wgpu::TextureView) -> Result<(), RaaError>` (crates/raa-pipeline/src/lighting.rs) through `PrepareCtx.lighting` and `Pipeline::lighting_mut`. The state it keeps: its override list, mapping slot (u32) to the saved view (wgpu::TextureView).
    pub fn slot_view(&self, slot: u32) -> Option<wgpu::TextureView> {
        self.state.slot_view(slot).cloned()
    }

    /// Assigns only the view of forward-class group-1 binding `slot`; uniforms, SH, weather
    /// lanes, GI params and the area table are untouched. The texture must be D2 with
    /// `TEXTURE_BINDING` and sample count 1, plus the slot's format and layers (see
    /// `slot_texture_fits`); otherwise this is refused with `core.resource` and nothing
    /// changes. The bind group is rebuilt at the next `upload` only when the views differ
    /// from the bound ones.
    pub fn set_slot_view(&mut self, slot: u32, view: wgpu::TextureView) -> Result<(), RaaError> {
        {
            let texture = view.texture();
            if !slot_texture_fits(slot, texture) {
                let size = texture.size();
                return Err(RaaError::Resource(format!(
                    "group-1 slot {slot} cannot take {:?} {:?} {}x{} with {} layers, sample \
                     count {} and usage {:?}",
                    texture.dimension(),
                    texture.format(),
                    size.width,
                    size.height,
                    texture.depth_or_array_layers(),
                    texture.sample_count(),
                    texture.usage()
                )));
            }
        }
        self.state.set_slot_view(slot, view);
        Ok(())
    }

    /// Publishes the shadow-casting local lights of this frame (raa-lit, with the light records).
    pub fn set_local_shadow_slots(&mut self, slots: &[LocalShadowSlot]) {
        if self.local_shadow_slots != slots {
            self.local_shadow_slots.clear();
            self.local_shadow_slots.extend_from_slice(slots);
        }
    }

    /// The shadow-casting local lights last published (slot order is not guaranteed).
    pub fn local_shadow_slots(&self) -> &[LocalShadowSlot] {
        &self.local_shadow_slots
    }

    /// Binds the cached local-light cube shadow array (binding 22): an R32Float D2Array view
    /// with 6 layers per slot (face order +X, -X, +Y, -Y, +Z, -Z), texel = distance from the
    /// light to the first occluder, 0 = not baked. The bind group is rebuilt at the next
    /// `upload` only when the view differs from the bound one.
    pub fn set_local_shadow_map(&mut self, view: wgpu::TextureView) {
        self.state.set_local_shadow(view);
    }

    /// Restores the binding-22 dummy (every shadowed light unoccluded).
    pub fn clear_local_shadow_map(&mut self) {
        self.state.clear_local_shadow();
    }

    /// The 80-byte `RaaAreaStochasticGpu` uniform (group 1 binding 19), `UNIFORM | COPY_DST`.
    pub fn area_stochastic_buffer(&self) -> &wgpu::Buffer {
        &self.area_table_buffer
    }

    /// The currently bound env cube (group 1 binding 3).
    pub fn env_specular_view(&self) -> &wgpu::TextureView {
        &self.state.views.env_specular
    }

    /// The linear clamp sampler (group 1 binding 6).
    pub fn linear_clamp(&self) -> &wgpu::Sampler {
        &self.linear_clamp
    }

    /// Publishes the lookup and faces from the same spherical cache for this view.
    pub fn set_spherical_gi(&mut self, buffers: Option<(wgpu::Buffer, wgpu::Buffer)>) {
        if self.spherical_gi != buffers {
            self.spherical_gi = buffers;
            self.spherical_dirty = true;
        }
    }

    /// The same per-view spherical lookup used by forward, or the zero header
    /// for an unrouted consumer or an unavailable cache.
    pub fn spherical_gi_buffer(&self, routed: bool) -> &wgpu::Buffer {
        self.spherical_gi
            .as_ref()
            .filter(|_| routed)
            .map_or(&self.spherical_dummy, |(lookup, _)| lookup)
    }

    /// Captured directional radiance for the same cache, or one zero texel.
    pub fn spherical_gi_faces_buffer(&self, routed: bool) -> &wgpu::Buffer {
        self.spherical_gi
            .as_ref()
            .filter(|_| routed)
            .map_or(&self.spherical_dummy, |(_, faces)| faces)
    }

    /// The active prefiltered environment's SH and reflection controls.
    pub fn environment_sh_buffer(&self) -> &wgpu::Buffer {
        &self.sh_buffer
    }

    /// The active split-sum BRDF/LTC texture.
    pub fn brdf_lut_view(&self) -> &wgpu::TextureView {
        &self.state.views.brdf_lut
    }

    /// The environment diffuse signal published for this view, when an environment is ready.
    pub fn environment_diffuse_sh(&self) -> Option<&[[f32; 4]; 9]> {
        (self.state.sh_info[3] >= 0.5).then_some(&self.state.sh)
    }

    /// Installs the packed contact and opaque depth view for raster lighting.
    pub fn set_contact_with_screen_depth(&mut self, view: Option<wgpu::TextureView>) {
        self.state.views.contact_with_screen_depth = view;
    }

    /// Whether this view needs to record the packed screen depth.
    pub fn has_contact_with_screen_depth(&self) -> bool {
        self.state.views.contact_with_screen_depth.is_some()
    }

    /// The packed light records selected for this view.
    pub fn local_lights_bytes(&self) -> &[u8] {
        &self.state.local_lights
    }

    /// The records the GI passes read: [`LightingResources::local_lights_bytes`] with the
    /// lights excluded from GI zeroed (DDGI, spherical GI, NRC, voxel GI, mesh-trace radiance).
    pub fn gi_local_lights_bytes(&self) -> &[u8] {
        &self.state.gi_lights
    }

    /// The world-space record corresponding to a dense light index in the slot table.
    pub fn local_light_record(&self, index: u32) -> Option<&[u8; LIGHT_GPU_SIZE]> {
        let index = usize::try_from(index).ok()?;
        if index >= MAX_LOCAL_LIGHTS {
            return None;
        }
        let start = index * LIGHT_GPU_SIZE;
        self.state.local_lights[start..start + LIGHT_GPU_SIZE]
            .try_into()
            .ok()
    }

    /// The 16384-byte local-lights uniform (group 1 binding 12).
    pub fn local_lights_buffer(&self) -> &wgpu::Buffer {
        &self.light_buffer
    }

    /// The 16384-byte uniform of [`LightingResources::gi_local_lights_bytes`], same layout as
    /// [`LightingResources::local_lights_buffer`]; GI passes bind it instead.
    pub fn gi_local_lights_buffer(&self) -> &wgpu::Buffer {
        &self.gi_light_buffer
    }

    /// The currently bound two-layer cloud-transmittance view (group 1 binding 15).
    pub fn cloud_transmittance_view(&self) -> &wgpu::TextureView {
        &self.state.views.cloud_transmittance
    }

    /// Current world-space GI atlas, or the neutral 3D texture while GI is inactive.
    pub fn gi_volume_view(&self) -> &wgpu::TextureView {
        &self.state.views.gi_volume
    }

    /// The 96-byte `RaaGiVolumeParams` uniform (group 1 binding 18), `UNIFORM | COPY_DST`.
    pub fn gi_volume_params_buffer(&self) -> &wgpu::Buffer {
        &self.gi_params_buffer
    }

    /// Advances by one each time a bound view changed and both bind groups were rebuilt.
    pub fn views_generation(&self) -> u64 {
        self.state.views_generation
    }

    /// The 64-byte `WeatherLightingGpu` uniform (S10 binding 16), `UNIFORM | COPY_DST`.
    /// The atmosphere compute copies its separate 16-byte result to byte offset 32 after
    /// its dispatch; the CPU upload writes only the map/light/flags ranges.
    pub fn atmospheric_transmission_buffer(&self) -> &wgpu::Buffer {
        &self.weather_buffer
    }

    /// The `EnvGpu` uniform contents.
    pub fn env(&self) -> &EnvGpu {
        &self.state.env
    }

    /// Mutable `EnvGpu`; marks it changed so the next upload writes it.
    pub fn env_mut(&mut self) -> &mut EnvGpu {
        self.state.env_mut()
    }

    /// Writes the changed uniforms and rebuilds the bind groups when a view changed. The
    /// pipeline's prepare calls it after the targets ensure and again after the feature
    /// prepares, so a frame's records bind what the prepares published.
    pub fn upload(&mut self, gpu: &GpuContext) {
        let pending = self.state.take_pending();
        if pending.shadow {
            self.shadow_written
                .write(gpu.queue(), &self.shadow_buffer, 0, &self.state.shadow);
        }
        if pending.env_sh {
            gpu.queue()
                .write_buffer(&self.sh_buffer, 0, &self.state.sh_bytes());
        }
        if pending.env {
            self.env_written
                .write(gpu.queue(), &self.env_buffer, 0, &self.state.env.to_bytes());
        }
        if pending.local_lights {
            gpu.queue()
                .write_buffer(&self.light_buffer, 0, &self.state.local_lights);
        }
        if pending.gi_lights {
            gpu.queue()
                .write_buffer(&self.gi_light_buffer, 0, &self.state.gi_lights);
        }
        if pending.weather {
            for (offset, bytes) in self.state.weather.upload_ranges() {
                gpu.queue()
                    .write_buffer(&self.weather_buffer, offset, &bytes);
            }
        }
        if pending.gi_params {
            gpu.queue()
                .write_buffer(&self.gi_params_buffer, 0, &self.state.gi_params);
        }
        if pending.area_table {
            gpu.queue()
                .write_buffer(&self.area_table_buffer, 0, &self.state.area_table);
        }
        if pending.bind_group | std::mem::take(&mut self.spherical_dirty) {
            let uniforms = [
                &self.shadow_buffer,
                &self.sh_buffer,
                &self.env_buffer,
                &self.light_buffer,
                &self.weather_buffer,
                &self.gi_params_buffer,
                &self.area_table_buffer,
                self.spherical_gi
                    .as_ref()
                    .map_or(&self.spherical_dummy, |(lookup, _)| lookup),
            ];
            let samplers = [&self.shadow_cmp, &self.linear_clamp];
            self.bind_group = build_bind_group(
                gpu,
                &self.layout,
                &self.state.views,
                samplers,
                uniforms,
                GroupSet::Full,
            );
            self.base_bind_group = build_bind_group(
                gpu,
                &self.base_layout,
                &self.state.views,
                samplers,
                uniforms,
                GroupSet::Base,
            );
            self.opaque_bind_group = build_bind_group(
                gpu,
                &self.opaque_layout,
                &self.state.views,
                samplers,
                uniforms,
                GroupSet::Opaque,
            );
            self.transparent_bind_group = build_bind_group(
                gpu,
                &self.transparent_layout,
                &self.state.views,
                samplers,
                uniforms,
                self.transparent_set,
            );
        }
    }
}

/// Bind group over `views`, the samplers (comparison, linear clamp) and the uniforms
/// (ShadowGpu, EnvSh, EnvGpu, local lights, weather lighting, GI params, area table). `set`
/// selects the binding set: `Base` is the pre-P4 set 0..=13, 15 and 16; `Full` adds 14, 17,
/// 18, 19 and 20; `Opaque` is `Full` without the opaque copy 9 and 10.
fn build_bind_group(
    gpu: &GpuContext,
    layout: &wgpu::BindGroupLayout,
    views: &Views<wgpu::TextureView>,
    [shadow_cmp, linear_clamp]: [&wgpu::Sampler; 2],
    [shadow, sh, env, lights, weather, gi_params, area, spherical]: [&wgpu::Buffer; 8],
    set: GroupSet,
) -> wgpu::BindGroup {
    use wgpu::BindingResource as R;
    let contact = if set == GroupSet::Base {
        &views.contact
    } else {
        views.contact_with_screen_depth.as_ref().unwrap_or(&views.contact)
    };
    let mut resources: Vec<(u32, R<'_>)> = vec![
        (0, R::TextureView(&views.shadow_map)),
        (1, R::Sampler(shadow_cmp)),
        (2, shadow.as_entire_binding()),
        (3, R::TextureView(&views.env_specular)),
        (4, sh.as_entire_binding()),
        (5, R::TextureView(&views.brdf_lut)),
        (6, R::Sampler(linear_clamp)),
        (7, R::TextureView(&views.ao)),
        (8, R::TextureView(contact)),
        (9, R::TextureView(&views.opaque_color)),
        (10, R::TextureView(&views.opaque_depth)),
        (11, env.as_entire_binding()),
        (12, lights.as_entire_binding()),
        (13, R::TextureView(&views.light_tiles)),
        (15, R::TextureView(&views.cloud_transmittance)),
        (16, weather.as_entire_binding()),
    ];
    if set != GroupSet::Base {
        resources.push((14, R::TextureView(&views.gi_screen)));
        resources.push((17, R::TextureView(&views.gi_volume)));
        resources.push((18, gi_params.as_entire_binding()));
        resources.push((19, area.as_entire_binding()));
        resources.push((20, R::TextureView(&views.area_shadow_mask)));
        resources.push((21, spherical.as_entire_binding()));
        resources.push((22, R::TextureView(&views.local_shadow)));
        resources.sort_by_key(|(binding, _)| *binding);
    }
    if set == GroupSet::Opaque {
        resources.retain(|(binding, _)| !matches!(*binding, 9 | 10));
    }
    if set == GroupSet::Transparent {
        resources.retain(|(binding, _)| *binding != 21);
    }
    let entries: Vec<wgpu::BindGroupEntry> = resources
        .into_iter()
        .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource })
        .collect();
    gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("raa-pipeline.lighting"),
        layout,
        entries: &entries,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummies() -> Views<u32> {
        Views {
            shadow_map: 0,
            env_specular: 1,
            brdf_lut: 2,
            ao: 3,
            contact: 3,
            opaque_color: 4,
            opaque_depth: 5,
            light_tiles: 6,
            cloud_transmittance: 7,
            gi_screen: 8,
            gi_volume: 9,
            area_shadow_mask: 10,
            local_shadow: 11,
            contact_with_screen_depth: None,
        }
    }

    const ONLY_BIND: Pending = Pending {
        bind_group: true,
        shadow: false,
        env_sh: false,
        env: false,
        local_lights: false,
        gi_lights: false,
        weather: false,
        gi_params: false,
        area_table: false,
    };

    /// Fragment-stage texture bindings, sampler count and uniform count of a binding set.
    fn fragment_counts(entries: &[wgpu::BindGroupLayoutEntry]) -> (Vec<u32>, usize, usize) {
        let fragment: Vec<&wgpu::BindGroupLayoutEntry> = entries
            .iter()
            .filter(|entry| entry.visibility.contains(wgpu::ShaderStages::FRAGMENT))
            .collect();
        let textures = fragment
            .iter()
            .filter(|entry| matches!(entry.ty, wgpu::BindingType::Texture { .. }))
            .map(|entry| entry.binding)
            .collect();
        let samplers = fragment
            .iter()
            .filter(|entry| matches!(entry.ty, wgpu::BindingType::Sampler(_)))
            .count();
        let uniforms = fragment
            .iter()
            .filter(|entry| {
                matches!(
                    entry.ty,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        ..
                    }
                )
            })
            .count();
        (textures, samplers, uniforms)
    }

    #[test]
    fn local_light_layout_is_fragment_only_without_storage_or_sampler() {
        let entries = layout_entries();
        assert_eq!(LOCAL_LIGHTS_SIZE, 16384);
        let bindings: Vec<u32> = entries.iter().map(|entry| entry.binding).collect();
        assert_eq!(bindings, (0..=22).collect::<Vec<u32>>(), "full S44 set");
        for entry in &entries {
            assert_eq!(entry.count, None);
            assert_eq!(
                entry.visibility,
                if entry.binding < 12 {
                    VISIBILITY
                } else {
                    wgpu::ShaderStages::FRAGMENT
                },
                "binding {}",
                entry.binding
            );
            assert_eq!(
                matches!(
                    entry.ty,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        ..
                    }
                ),
                entry.binding == 21,
            );
        }
        assert_eq!(
            entries[12].ty,
            wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: NonZeroU64::new(16384),
            }
        );
        assert_eq!(
            entries[13].ty,
            wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Uint,
                view_dimension: wgpu::TextureViewDimension::D2Array,
                multisampled: false,
            }
        );
        assert_eq!(
            entries[15].ty,
            wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2Array,
                multisampled: false,
            }
        );
        assert_eq!(
            entries[16].ty,
            wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: NonZeroU64::new(64),
            }
        );
        assert_eq!(TILE_WORDS, 128);
    }

    #[test]
    fn weather_lighting_defaults_are_neutral_and_serialize_at_s10_offsets() {
        let weather = WeatherLightingGpu::default();
        assert_eq!(WeatherLightingGpu::SIZE, 64);
        assert_eq!(weather.map, [0.0, 0.0, 1.0, 0.0]);
        assert_eq!(weather.light, [0.0, 1.0, 0.0, 0.0]);
        assert_eq!(weather.atmospheric_transmission, [1.0; 4]);
        assert_eq!(weather.flags, [0; 4]);

        let bytes = weather.to_bytes();
        assert_eq!(bytes.len(), 64);
        let float_at = |offset: usize| {
            f32::from_le_bytes([
                bytes[offset],
                bytes[offset + 1],
                bytes[offset + 2],
                bytes[offset + 3],
            ])
        };
        assert_eq!(
            [float_at(0), float_at(4), float_at(8), float_at(12)],
            weather.map
        );
        assert_eq!(
            [float_at(16), float_at(20), float_at(24), float_at(28)],
            weather.light
        );
        assert_eq!(
            [float_at(32), float_at(36), float_at(40), float_at(44)],
            weather.atmospheric_transmission
        );
        assert_eq!(
            u32::from_le_bytes([bytes[48], bytes[49], bytes[50], bytes[51]]),
            0
        );
    }

    #[test]
    fn weather_upload_ranges_never_include_the_gpu_transmission_lane() {
        let weather = WeatherLightingGpu {
            map: [10.0, 20.0, 30.0, 1.0],
            light: [0.0, 0.5, 0.5, 0.0],
            flags: [1, 0, 0, 0],
            ..WeatherLightingGpu::default()
        };
        let ranges = weather.upload_ranges();
        assert_eq!(ranges.map(|(offset, _)| offset), [0, 16, 48]);
        assert!(
            ranges
                .iter()
                .all(|(offset, _)| *offset != WEATHER_TRANSMISSION_OFFSET),
            "the atmosphere compute owns bytes 32..48"
        );
        assert_eq!(ranges[0].1, weather.to_bytes()[0..16]);
        assert_eq!(ranges[1].1, weather.to_bytes()[16..32]);
        assert_eq!(ranges[2].1, weather.to_bytes()[48..64]);
    }

    #[test]
    fn weather_validation_accepts_neutral_and_refuses_malformed_data() {
        assert_eq!(
            validate_weather_data(&[0.0, 0.0, 1.0, 0.0], &[0.0, 1.0, 0.0, 0.0]),
            Ok(())
        );
        for (map, light) in [
            ([f32::NAN, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0]),
            ([0.0, 0.0, f32::INFINITY, 0.0], [0.0, 1.0, 0.0, 0.0]),
            ([0.0, 0.0, 1.0, 0.0], [0.0, f32::NAN, 0.0, 0.0]),
            ([0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]),
            ([0.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, 0.0]),
            ([0.0, 0.0, 1.0, 0.5], [0.0, 1.0, 0.0, 0.0]),
            ([0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]),
        ] {
            let error = validate_weather_data(&map, &light).expect_err("malformed weather data");
            assert_eq!(error.code(), "core.resource", "{map:?} {light:?}: {error}");
        }
    }

    #[test]
    fn cloud_transmittance_setters_track_the_neutral_dummy_and_cpu_lanes() {
        let mut state = State::new(dummies());
        state.set_cloud_transmittance(8, [10.0, 20.0, 30.0, 1.0], [0.0, 0.5, 0.5, 0.0]);
        assert_eq!(state.views.cloud_transmittance, 8);
        assert_eq!(
            state.take_pending(),
            Pending {
                weather: true,
                ..ONLY_BIND
            }
        );
        state.set_physical_atmosphere(true);
        assert_eq!(
            state.take_pending(),
            Pending {
                weather: true,
                ..Pending::default()
            }
        );
        state.set_physical_atmosphere(true);
        assert_eq!(state.take_pending(), Pending::default());

        state.clear_cloud_transmittance();
        assert_eq!(state.views.cloud_transmittance, 7);
        assert_eq!(state.weather.map, [0.0, 0.0, 1.0, 0.0]);
        assert_eq!(state.weather.light, [0.0, 1.0, 0.0, 0.0]);
        assert_eq!(state.weather.flags[0], 1, "physical enable is independent");
        assert_eq!(
            state.take_pending(),
            Pending {
                weather: true,
                ..ONLY_BIND
            }
        );
        state.clear_cloud_transmittance();
        assert_eq!(state.take_pending(), Pending::default());
    }

    #[test]
    fn gi_mask_zeroes_only_the_excluded_records() {
        let mut state = State::new(dummies());
        let mut bytes = [7; LOCAL_LIGHTS_SIZE];
        bytes[0] = 1;
        state.gi_excluded[0] = 0b10;
        state.set_local_lights(&bytes, 10);
        assert_eq!(state.local_lights, bytes);
        assert_eq!(state.gi_lights[..LIGHT_GPU_SIZE], bytes[..LIGHT_GPU_SIZE]);
        assert!(
            state.gi_lights[LIGHT_GPU_SIZE..2 * LIGHT_GPU_SIZE]
                .iter()
                .all(|b| *b == 0)
        );
        assert_eq!(
            state.gi_lights[2 * LIGHT_GPU_SIZE..],
            bytes[2 * LIGHT_GPU_SIZE..]
        );
        // A moved excluded light changes the forward records, never the GI ones.
        state.take_pending();
        bytes[LIGHT_GPU_SIZE] = 9;
        state.set_local_lights(&bytes, 10);
        let pending = state.take_pending();
        assert!(pending.local_lights && !pending.gi_lights);
    }

    #[test]
    fn local_lights_compare_uploaded_bytes_and_views_independently() {
        let mut state = State::new(dummies());
        let mut bytes = [0; LOCAL_LIGHTS_SIZE];
        assert_eq!(state.local_lights, bytes);
        state.clear_local_lights();
        assert_eq!(state.take_pending(), Pending::default());
        bytes[0] = 1;
        bytes[LOCAL_LIGHTS_SIZE - 1] = 2;
        state.set_local_lights(&bytes, 10);
        let changed = Pending {
            local_lights: true,
            gi_lights: true,
            ..ONLY_BIND
        };
        assert_eq!(state.take_pending(), changed);
        state.set_local_lights(&bytes, 10);
        assert_eq!(state.take_pending(), Pending::default());
        state.set_local_lights(&bytes, 11);
        assert_eq!(state.take_pending(), ONLY_BIND);
        bytes[LOCAL_LIGHTS_SIZE - 1] = 0;
        state.set_local_lights(&bytes, 11);
        assert!(state.local_lights[LIGHT_GPU_SIZE..].iter().all(|b| *b == 0));
        assert_eq!(
            state.take_pending(),
            Pending {
                local_lights: true,
                gi_lights: true,
                ..Pending::default()
            }
        );
        state.clear_local_lights();
        assert_eq!(state.take_pending(), changed);
        assert_eq!(state.local_lights, [0; LOCAL_LIGHTS_SIZE]);
        assert_eq!(state.views, dummies());
        state.clear_local_lights();
        assert_eq!(state.take_pending(), Pending::default());
        state.set_local_lights(&bytes, 11);
        state.clear_local_lights();
        assert_eq!(
            state.take_pending(),
            Pending::default(),
            "reverted before upload"
        );
    }

    #[test]
    fn unchanged_existing_views_do_not_rebuild_bindings() {
        let mut state = State::new(dummies());
        state.set_ao(3);
        state.set_contact(3);
        state.clear_opaque_copy();
        state.set_brdf_lut(2);
        assert_eq!(state.take_pending(), Pending::default());
    }

    #[test]
    fn a_new_state_is_clean_and_bound_to_the_dummies() {
        let mut state = State::new(dummies());
        assert_eq!(state.views, dummies());
        assert_eq!(state.take_pending(), Pending::default());
        assert_eq!(state.env, EnvGpu::default());
    }

    #[test]
    fn take_pending_marks_everything_clean() {
        let mut state = State::new(dummies());
        state.set_shadow(10, &[7; SHADOW_GPU_SIZE]);
        state.env_mut().fog[0] = 0.1;
        assert_ne!(state.take_pending(), Pending::default());
        assert_eq!(state.take_pending(), Pending::default());
    }

    #[test]
    fn slot_view_reports_the_fixed_forward_slots() {
        let mut state = State::new(dummies());
        let slots = [
            (0, 100),
            (3, 103),
            (7, 107),
            (8, 108),
            (9, 109),
            (10, 110),
            (14, 114),
            (15, 115),
            (20, 120),
        ];
        for (slot, view) in slots {
            assert!(state.set_slot_view(slot, view), "slot {slot}");
            assert_eq!(state.slot_view(slot), Some(&view), "slot {slot}");
            assert_eq!(state.take_pending(), ONLY_BIND, "slot {slot}");
            assert!(state.set_slot_view(slot, view), "slot {slot}");
            assert_eq!(state.take_pending(), Pending::default(), "slot {slot}");
        }
    }

    #[test]
    fn slot_view_refuses_slots_outside_the_set() {
        let mut state = State::new(dummies());
        let before = state.views.clone();
        for slot in [1, 13, 21] {
            assert!(!state.set_slot_view(slot, 99), "slot {slot}");
            assert!(state.slot_view(slot).is_none(), "slot {slot}");
            assert_eq!(state.views, before, "slot {slot}");
            assert_eq!(state.take_pending(), Pending::default(), "slot {slot}");
        }
    }

    #[test]
    fn shadow_setters_mark_the_bind_group_and_the_shadow_uniform() {
        let mut state = State::new(dummies());
        state.set_shadow(10, &[7; SHADOW_GPU_SIZE]);
        assert_eq!(state.views.shadow_map, 10);
        assert_eq!(state.shadow, [7; SHADOW_GPU_SIZE]);
        let expected = Pending {
            shadow: true,
            ..ONLY_BIND
        };
        assert_eq!(state.take_pending(), expected);
        state.clear_shadow();
        assert_eq!(state.views.shadow_map, 0);
        assert_eq!(state.shadow, [0; SHADOW_GPU_SIZE]);
        assert_eq!(state.take_pending(), expected);
    }

    #[test]
    fn env_setters_mark_the_bind_group_and_the_sh_uniform() {
        let mut state = State::new(dummies());
        state.set_env(11, [[0.5; 4]; 9], [1.0, 1.0, 5.0, 1.0]);
        assert_eq!(state.views.env_specular, 11);
        let expected = Pending {
            env_sh: true,
            ..ONLY_BIND
        };
        assert_eq!(state.take_pending(), expected);
        state.clear_env();
        assert_eq!(state.views.env_specular, 1);
        assert_eq!(state.sh_info, [0.0; 4]);
        assert_eq!(state.take_pending(), expected);
    }

    #[test]
    fn optional_screen_shadow_depth_leaves_the_graph_contact_slot_and_ao_intact() {
        let mut state = State::new(dummies());
        state.set_contact(31);
        state.set_ao(32);
        state.take_pending();
        for packed in [Some(33), Some(34), None] {
            state.views.contact_with_screen_depth = packed;
            assert_eq!(state.slot_view(8), Some(&31));
            assert_eq!(state.slot_view(7), Some(&32));
            assert!(state.take_pending().bind_group);
            assert!(!state.take_pending().bind_group);
        }
        state.clear_contact();
        assert_eq!(state.slot_view(8), Some(&state.dummies.contact));
        assert_eq!(state.views.contact_with_screen_depth, None);
        assert_eq!(state.slot_view(7), Some(&32));
    }

    #[test]
    fn texture_setters_mark_only_the_bind_group() {
        let mut state = State::new(dummies());
        type Op = fn(&mut State<u32>);
        type Check = fn(&Views<u32>) -> (u32, u32);
        let ops: [(Op, Check); 7] = [
            (|s| s.set_brdf_lut(12), |v| (v.brdf_lut, 12)),
            (|s| s.set_ao(13), |v| (v.ao, 13)),
            (|s| s.clear_ao(), |v| (v.ao, 3)),
            (|s| s.set_contact(14), |v| (v.contact, 14)),
            (|s| s.clear_contact(), |v| (v.contact, 3)),
            (
                |s| s.set_opaque_copy(15, 16),
                |v| (v.opaque_color * 100 + v.opaque_depth, 1516),
            ),
            (
                |s| s.clear_opaque_copy(),
                |v| (v.opaque_color * 100 + v.opaque_depth, 405),
            ),
        ];
        for (i, (op, check)) in ops.iter().enumerate() {
            op(&mut state);
            let (got, want) = check(&state.views);
            assert_eq!(got, want, "op {i}");
            assert_eq!(state.take_pending(), ONLY_BIND, "op {i}");
        }
    }

    #[test]
    fn env_mut_marks_only_the_env_uniform() {
        let mut state = State::new(dummies());
        state.env_mut().sky_params[2] = 1.0;
        assert_eq!(
            state.take_pending(),
            Pending {
                env: true,
                ..Pending::default()
            }
        );
        assert_eq!(state.env.sky_params, [0.0, 0.0, 1.0, 0.0]);
    }

    #[test]
    fn sh_bytes_put_the_coefficients_at_0_and_info_at_144() {
        let mut state = State::new(dummies());
        let mut sh = [[0.0; 4]; 9];
        for (i, c) in sh.iter_mut().enumerate() {
            c[0] = i as f32;
        }
        state.set_env(11, sh, [2.0, 3.0, 5.0, 1.0]);
        let bytes = state.sh_bytes();
        let at =
            |o: usize| f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
        for i in 0..9 {
            assert_eq!(at(i * 16), i as f32);
        }
        assert_eq!([at(144), at(148), at(152), at(156)], [2.0, 3.0, 5.0, 1.0]);
    }

    #[test]
    fn sh_bytes_put_gi_at_160_and_the_default_is_zero() {
        let mut state = State::new(dummies());
        let bytes = state.sh_bytes();
        assert!(bytes[160..176].iter().all(|b| *b == 0));
        state.set_env_gi([1.0, 0.25, 0.0, 0.0]);
        let bytes = state.sh_bytes();
        assert_eq!(&bytes[160..164], &1.0f32.to_le_bytes());
        assert_eq!(&bytes[164..168], &0.25f32.to_le_bytes());
    }

    #[test]
    fn set_env_gi_marks_env_sh_only_on_change_and_env_setters_keep_it() {
        let mut state = State::new(dummies());
        state.set_env_gi([1.0, 0.0, 0.0, 0.0]);
        assert_eq!(
            state.take_pending(),
            Pending {
                env_sh: true,
                ..Pending::default()
            }
        );
        state.set_env_gi([1.0, 0.0, 0.0, 0.0]);
        assert!(!state.take_pending().env_sh);
        state.set_env(11, [[0.5; 4]; 9], [1.0; 4]);
        state.clear_env();
        assert_eq!(state.sh_gi, [1.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn f16_bits_match_known_values() {
        assert_eq!(f16_bits(0.0), 0x0000);
        assert_eq!(f16_bits(1.0), 0x3C00);
        assert_eq!(f16_bits(0.5), 0x3800);
        assert_eq!(f16_bits(2.0), 0x4000);
        assert_eq!(f16_bits(-1.0), 0xBC00);
        assert_eq!(f16_bits(65504.0), 0x7BFF);
        assert_eq!(f16_bits(1.0e6), 0x7C00);
        // 0.18 lies between 0x31C2 (0.17993) and 0x31C3 (0.18005), nearer the second
        assert_eq!(f16_bits(0.18), 0x31C3);
    }

    #[test]
    fn set_gi_assigns_the_views_and_params_and_none_keeps_the_screen_dummy() {
        let mut state = State::new(dummies());
        state.set_gi(Some(20), 21, &[3; GI_VOLUME_PARAMS_SIZE]);
        assert_eq!(
            state.views,
            Views {
                gi_screen: 20,
                gi_volume: 21,
                ..dummies()
            }
        );
        assert_eq!(state.gi_params, [3; GI_VOLUME_PARAMS_SIZE]);
        state.set_gi(None, 22, &[4; GI_VOLUME_PARAMS_SIZE]);
        assert_eq!(
            state.views,
            Views {
                gi_screen: 8,
                gi_volume: 22,
                ..dummies()
            },
            "None keeps the binding-14 dummy"
        );
        assert_eq!(state.gi_params, [4; GI_VOLUME_PARAMS_SIZE]);
    }

    #[test]
    fn take_pending_reports_the_bind_group_and_gi_params_once() {
        let mut state = State::new(dummies());
        state.set_gi(Some(20), 21, &[3; GI_VOLUME_PARAMS_SIZE]);
        let changed = Pending {
            gi_params: true,
            ..ONLY_BIND
        };
        assert_eq!(state.take_pending(), changed);
        assert_eq!(state.take_pending(), Pending::default());
    }

    #[test]
    fn clear_gi_returns_the_dummies_and_zero_params() {
        let mut state = State::new(dummies());
        state.set_gi(Some(20), 21, &[3; GI_VOLUME_PARAMS_SIZE]);
        state.take_pending();
        state.clear_gi();
        assert_eq!(state.views, dummies());
        assert_eq!(state.gi_params, [0; GI_VOLUME_PARAMS_SIZE]);
        let changed = Pending {
            gi_params: true,
            ..ONLY_BIND
        };
        assert_eq!(state.take_pending(), changed);
        assert_eq!(state.take_pending(), Pending::default());
    }

    #[test]
    fn views_generation_advances_only_when_the_bind_group_is_rebuilt() {
        let mut state = State::new(dummies());
        state.set_gi(Some(20), 21, &[3; GI_VOLUME_PARAMS_SIZE]);
        assert_eq!(
            state.take_pending(),
            Pending {
                gi_params: true,
                ..ONLY_BIND
            }
        );
        assert_eq!(state.views_generation, 1);
        state.set_gi(Some(20), 21, &[5; GI_VOLUME_PARAMS_SIZE]);
        let params_only = Pending {
            gi_params: true,
            ..Pending::default()
        };
        assert_eq!(state.take_pending(), params_only);
        assert_eq!(
            state.views_generation, 1,
            "a params-only change does not rebuild"
        );
        state.set_gi(Some(20), 22, &[5; GI_VOLUME_PARAMS_SIZE]);
        assert_eq!(state.take_pending(), ONLY_BIND);
        assert_eq!(state.views_generation, 2);
    }

    #[test]
    fn repeated_gi_calls_mark_nothing_and_keep_the_generation() {
        let mut state = State::new(dummies());
        let params = [3; GI_VOLUME_PARAMS_SIZE];
        state.set_gi(Some(20), 21, &params);
        state.take_pending();
        let generation = state.views_generation;
        state.set_gi(Some(20), 21, &params);
        assert_eq!(state.take_pending(), Pending::default());
        assert_eq!(state.views_generation, generation);
        state.clear_gi();
        state.take_pending();
        let generation = state.views_generation;
        state.clear_gi();
        assert_eq!(state.take_pending(), Pending::default());
        assert_eq!(state.views_generation, generation);
    }

    #[test]
    fn base_layout_is_0_to_13_15_16_and_the_full_gi_bindings_are_fragment_only() {
        let base: Vec<u32> = base_layout_entries()
            .iter()
            .map(|entry| entry.binding)
            .collect();
        assert_eq!(base, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16]);
        let full = layout_entries();
        let bindings: Vec<u32> = full.iter().map(|entry| entry.binding).collect();
        assert_eq!(bindings, (0..=22).collect::<Vec<u32>>());
        for binding in [14, 17, 18, 19, 20, 21, 22] {
            let entry = full.iter().find(|entry| entry.binding == binding);
            let visibility = entry.map(|entry| entry.visibility);
            assert_eq!(
                visibility,
                Some(wgpu::ShaderStages::FRAGMENT),
                "binding {binding}"
            );
        }
    }

    #[test]
    fn full_layout_fragment_counts_are_13_textures_2_samplers_and_7_uniforms() {
        let (textures, samplers, uniforms) = fragment_counts(&layout_entries());
        assert_eq!(
            textures,
            [0, 3, 5, 7, 8, 9, 10, 13, 14, 15, 17, 20, 22],
            "sampled textures"
        );
        assert_eq!((samplers, uniforms), (2, 7));
    }

    #[test]
    fn opaque_layout_is_the_full_set_without_9_and_10() {
        let full = layout_entries();
        let opaque = opaque_layout_entries();
        let bindings: Vec<u32> = opaque.iter().map(|entry| entry.binding).collect();
        assert_eq!(bindings, (0..=8).chain(11..=22).collect::<Vec<u32>>());
        for entry in &opaque {
            let same = full.iter().find(|other| other.binding == entry.binding);
            assert_eq!(Some(entry), same, "binding {}", entry.binding);
        }
    }

    #[test]
    fn transparent_layout_is_the_full_set_without_the_storage_buffer_21() {
        let full = layout_entries();
        let transparent = transparent_layout_entries();
        let bindings: Vec<u32> = transparent.iter().map(|entry| entry.binding).collect();
        assert_eq!(bindings, (0..=20).chain([22]).collect::<Vec<u32>>());
        for entry in &transparent {
            let same = full.iter().find(|other| other.binding == entry.binding);
            assert_eq!(Some(entry), same, "binding {}", entry.binding);
        }
        // No fragment storage buffer is left in group 1 for the Transparent pipeline layout.
        let storage = transparent
            .iter()
            .filter(|entry| entry.visibility.contains(wgpu::ShaderStages::FRAGMENT))
            .filter(|entry| {
                matches!(
                    entry.ty,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { .. },
                        ..
                    }
                )
            })
            .count();
        assert_eq!(storage, 0);
    }

    #[test]
    fn opaque_layout_fragment_counts_are_11_textures_2_samplers_and_7_uniforms() {
        let (textures, samplers, uniforms) = fragment_counts(&opaque_layout_entries());
        assert_eq!(
            textures,
            [0, 3, 5, 7, 8, 13, 14, 15, 17, 20, 22],
            "sampled textures"
        );
        assert_eq!((samplers, uniforms), (2, 7));
    }

    #[test]
    fn set_area_shadow_assigns_the_view_and_table_and_reports_once() {
        let mut state = State::new(dummies());
        let table = [3; AREA_STOCHASTIC_GPU_SIZE];
        state.set_area_shadow(20, &table);
        assert_eq!(state.views.area_shadow_mask, 20);
        assert_eq!(state.area_table, table);
        let changed = Pending {
            area_table: true,
            ..ONLY_BIND
        };
        assert_eq!(state.take_pending(), changed);
        assert_eq!(state.take_pending(), Pending::default());
    }

    #[test]
    fn clear_area_shadow_restores_the_dummies_and_zero_bytes() {
        let mut state = State::new(dummies());
        state.set_area_shadow(20, &[3; AREA_STOCHASTIC_GPU_SIZE]);
        state.take_pending();
        state.clear_area_shadow();
        assert_eq!(state.views, dummies());
        assert_eq!(state.area_table, [0; AREA_STOCHASTIC_GPU_SIZE]);
        let changed = Pending {
            area_table: true,
            ..ONLY_BIND
        };
        assert_eq!(state.take_pending(), changed);
        assert_eq!(state.take_pending(), Pending::default());
    }

    #[test]
    fn repeated_area_shadow_calls_mark_nothing_and_keep_the_generation() {
        let mut state = State::new(dummies());
        let table = [3; AREA_STOCHASTIC_GPU_SIZE];
        state.set_area_shadow(20, &table);
        state.take_pending();
        let generation = state.views_generation;
        state.set_area_shadow(20, &table);
        assert_eq!(state.take_pending(), Pending::default());
        assert_eq!(state.views_generation, generation);
    }

    /// Real setters and `upload` on the software GPU: the bind group is rebuilt only when a
    /// view changed. The context is leaked like in tests/targets.rs (GL driver teardown).
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn upload_rebuilds_the_bind_group_only_when_dirty() {
        let Some(gpu) = raa_core::testing::software_gpu() else {
            raa_core::testing::skip(
                "upload_rebuilds_the_bind_group_only_when_dirty",
                "software_gpu returned None; see the software_gpu line above",
            );
            return;
        };
        let mut lighting = LightingResources::new(&gpu);
        let first = lighting.bind_group().clone();
        lighting.env_mut().fog = [0.1, 0.2, 0.0, 5.0];
        lighting.upload(&gpu);
        assert_eq!(lighting.bind_group(), &first);

        let ao = dummy_texture(&gpu, "test.ao", wgpu::TextureFormat::R16Float, 1, &[0, 0]);
        lighting.set_ao(ao.create_view(&Default::default()));
        assert!(lighting.state.pending.bind_group);
        lighting.upload(&gpu);
        assert_eq!(lighting.state.pending, Pending::default());
        let second = lighting.bind_group().clone();
        assert_ne!(second, first);

        lighting.clear_ao();
        lighting.upload(&gpu);
        assert_ne!(lighting.bind_group(), &second);
        assert_eq!(lighting.state.views, lighting.state.dummies);

        let empty = lighting.bind_group().clone();
        let bytes = [1; LOCAL_LIGHTS_SIZE];
        lighting.set_local_lights(&bytes, lighting.state.dummies.light_tiles.clone());
        lighting.upload(&gpu);
        assert_eq!(lighting.bind_group(), &empty, "bytes alone do not rebuild");
        let tiles = dummy_texture(
            &gpu,
            "test.tiles",
            wgpu::TextureFormat::R32Uint,
            TILE_WORDS,
            &[0; 4],
        );
        let tiles = view_of(&tiles, wgpu::TextureViewDimension::D2Array);
        lighting.set_local_lights(&bytes, tiles.clone());
        lighting.upload(&gpu);
        let populated = lighting.bind_group().clone();
        assert_ne!(populated, empty);
        lighting.set_local_lights(&bytes, tiles);
        lighting.upload(&gpu);
        assert_eq!(lighting.bind_group(), &populated);
        lighting.clear_local_lights();
        lighting.upload(&gpu);
        let cleared = lighting.bind_group().clone();
        assert_ne!(cleared, populated);
        lighting.clear_local_lights();
        lighting.upload(&gpu);
        assert_eq!(lighting.bind_group(), &cleared);
        assert_eq!(lighting.state.take_pending(), Pending::default());
        std::mem::forget(lighting);
        std::mem::forget(gpu);
    }
}
