//! Bounded, stable-handle storage for local-light descriptors.
//!
//! Handoff: `LocalLights::add(&mut self, desc: LocalLight) -> Result<LightHandle, RaaError>`
//! in `crates/raa-lit/src/local_lights.rs` validates through `LocalLight::validate`, then
//! inserts into this fixed-capacity, ascending-`LightHandle` registry. Consumers attach this
//! module with `mod local_lights;` and its `pub use local_lights::LocalLights` export in
//! `crates/raa-lit/src/lib.rs`; the registry state is keyed by the stable `LightHandle` from
//! `local_light.rs`. The attachment lifecycle extends this registry and keeps its same keys.

use raa_core::RaaError;
use raa_math::{Mat4, Vec3};

use crate::light_cutoff::{LightCutoff, budgeted};
use std::cell::RefCell;

/// Default per-tile forward budget: the N strongest point/spot lights of a tile are shaded in
/// forward, the others fade to the probes (light_tiles.wgsl). 0 = unlimited.
pub const DEFAULT_FORWARD_BUDGET: u32 = 8;

/// Cached effective lights: registry generation, descriptors, forward radii, shadow slots.
type Effective = (u64, Vec<LocalLight>, Vec<f32>, Vec<Option<u32>>);
use crate::local_light::{LightHandle, LocalLight, LocalLightKind, MAX_LIGHT_HANDLE};

use raa_pipeline::{LocalShadowSlot, MAX_LOCAL_SHADOWS};
use raa_shader::LIGHT_GPU_SIZE;
/// Maximum number of local lights held by the renderer.
pub use raa_shader::MAX_LOCAL_LIGHTS;

#[derive(Copy, Clone, Debug, PartialEq)]
struct Attachment {
    parent: u32,
    offset: [f32; 3],
    world: Mat4,
    world_direction: [f32; 3],
}

#[derive(Copy, Clone, Debug, PartialEq)]
struct Entry {
    handle: LightHandle,
    desc: LocalLight,
    attach: Option<Attachment>,
}

/// Fixed-capacity local-light registry. Slots are kept in ascending stable-handle order.
/// Handoff: `LocalLight::validate(self) -> Result<Self, RaaError>` from
/// `crates/raa-lit/src/local_light.rs` validates descriptors before registry mutation.
/// `crates/raa-lit/src/lib.rs` re-exports this `LocalLights` registry keyed by `LightHandle`.
/// Engine passes JS instance-group handles to `validate_parent` before scene changes, then
/// `update_parent`/`remove_parent` before tiles. `get` retains local direction; `world_desc` is world.
pub struct LocalLights {
    entries: [Option<Entry>; MAX_LOCAL_LIGHTS],
    len: usize,
    next_handle: Option<LightHandle>,
    dirty: bool,
    cutoff: LightCutoff,
    generation: u64,
    forward_budget: u32,
    force_screen_space_shadows: bool,
    effective: RefCell<Effective>,
    /// Owner of each local shadow slot. A shadow-casting light keeps its slot (and so its cached
    /// cube faces) for as long as it stays shadowed, on and in the registry.
    shadow_owners: RefCell<[Option<LightHandle>; MAX_LOCAL_SHADOWS]>,
}

impl Default for LocalLights {
    fn default() -> Self {
        Self::new()
    }
}

impl LocalLights {
    /// Creates an empty registry with all bounded storage allocated up front.
    pub fn new() -> Self {
        Self {
            entries: [None; MAX_LOCAL_LIGHTS],
            len: 0,
            next_handle: Some(1),
            dirty: false,
            cutoff: LightCutoff::default(),
            generation: 1,
            forward_budget: DEFAULT_FORWARD_BUDGET,
            force_screen_space_shadows: false,
            effective: RefCell::new((0, Vec::new(), Vec::new(), Vec::new())),
            shadow_owners: RefCell::new([None; MAX_LOCAL_SHADOWS]),
        }
    }

    /// Validates and adds a light, refusing when capacity or safe handles are exhausted.
    pub fn add(&mut self, desc: LocalLight) -> Result<LightHandle, RaaError> {
        if self.len == MAX_LOCAL_LIGHTS {
            return Err(error("lights.invalid", "local-light capacity is 256"));
        }
        let desc = desc.validate()?;
        let handle = self
            .next_handle
            .ok_or_else(|| error("lights.invalid", "safe local-light handles are exhausted"))?;
        self.next_handle = handle
            .checked_add(1)
            .filter(|next| *next <= MAX_LIGHT_HANDLE);
        self.entries[self.len] = Some(Entry {
            handle,
            desc,
            attach: None,
        });
        self.len += 1;
        self.touch();
        Ok(handle)
    }

    /// Returns a light by stable handle.
    pub fn get(&self, handle: LightHandle) -> Result<&LocalLight, RaaError> {
        let index = self.index_of(handle).ok_or_else(unknown_handle)?;
        Ok(&self.entries[index]
            .as_ref()
            .expect("occupied registry entry")
            .desc)
    }

    /// Validates atomically; attached direction is local and authored position is refused.
    pub fn replace(
        &mut self,
        handle: LightHandle,
        desc: LocalLight,
        position_authored: bool,
    ) -> Result<(), RaaError> {
        let index = self.index_of(handle).ok_or_else(unknown_handle)?;
        let desc = desc.validate()?;
        let entry = self.entries[index]
            .as_mut()
            .expect("occupied registry entry");
        let old = world_desc(entry);
        let mut next = desc;
        if let Some(attachment) = &entry.attach {
            if position_authored {
                return Err(error(
                    "light.attached_position",
                    "an attached light's position follows its parent; change the offset via attach",
                ));
            }
            let (position, world_direction) =
                transformed(attachment.offset, desc.direction, &attachment.world)?;
            next.position = position;
            entry.attach = Some(Attachment {
                world_direction,
                ..*attachment
            });
        }
        entry.desc = next;
        if world_desc(entry) != old {
            self.touch();
        }
        Ok(())
    }

    /// Removes a light without making its stable handle available again.
    pub fn remove(&mut self, handle: LightHandle) -> Result<(), RaaError> {
        let index = self.index_of(handle).ok_or_else(unknown_handle)?;
        for slot in index..self.len - 1 {
            self.entries[slot] = self.entries[slot + 1];
        }
        self.len -= 1;
        self.entries[self.len] = None;
        self.touch();
        Ok(())
    }

    /// Attaches to a JS instance-group handle, retaining range and size in metres.
    pub fn attach(
        &mut self,
        handle: LightHandle,
        parent: u32,
        offset: [f32; 3],
        world: &Mat4,
    ) -> Result<(), RaaError> {
        let index = self.index_of(handle).ok_or_else(unknown_handle)?;
        let entry = self.entries[index]
            .as_mut()
            .expect("occupied registry entry");
        let (position, world_direction) = transformed(offset, entry.desc.direction, world)?;
        let old = world_desc(entry);
        entry.desc.position = position;
        entry.attach = Some(Attachment {
            parent,
            offset,
            world: *world,
            world_direction,
        });
        if world_desc(entry) != old {
            self.dirty = true;
            self.generation += 1;
        }
        Ok(())
    }

    /// Detaches without changing the latest world position and direction.
    pub fn detach(&mut self, handle: LightHandle) -> Result<(), RaaError> {
        let index = self.index_of(handle).ok_or_else(unknown_handle)?;
        let entry = self.entries[index]
            .as_mut()
            .expect("occupied registry entry");
        if let Some(attachment) = entry.attach.take() {
            entry.desc.direction = attachment.world_direction;
        }
        Ok(())
    }

    /// Validates every light attached to `parent` can adopt `world` before scene changes.
    pub fn validate_parent(&self, parent: u32, world: &Mat4) -> Result<(), RaaError> {
        for entry in self.entries[..self.len].iter().flatten() {
            if let Some(attachment) = &entry.attach
                && attachment.parent == parent
            {
                transformed(attachment.offset, entry.desc.direction, world)?;
            }
        }
        Ok(())
    }

    /// Applies a parent transform atomically, validating all affected lights before mutation.
    pub fn update_parent(&mut self, parent: u32, world: &Mat4) -> Result<(), RaaError> {
        self.validate_parent(parent, world)?;
        for entry in self.entries[..self.len].iter_mut().flatten() {
            if let Some(attachment) = entry.attach
                && attachment.parent == parent
            {
                let (position, world_direction) =
                    transformed(attachment.offset, entry.desc.direction, world)?;
                let old = world_desc(entry);
                entry.desc.position = position;
                entry.attach = Some(Attachment {
                    world: *world,
                    world_direction,
                    ..attachment
                });
                if world_desc(entry) != old {
                    self.dirty = true;
                    self.generation += 1;
                }
            }
        }
        Ok(())
    }

    /// Detaches every light from `parent` at its last valid world transform.
    pub fn remove_parent(&mut self, parent: u32) {
        for entry in self.entries[..self.len].iter_mut().flatten() {
            if let Some(attachment) = entry.attach
                && attachment.parent == parent
            {
                entry.attach = None;
                entry.desc.direction = attachment.world_direction;
            }
        }
    }

    /// Number of live lights.
    pub fn active_count(&self) -> u32 {
        self.len as u32
    }

    /// Records the GPU loops must walk: one past the last light that is not off under the
    /// cutoff. Trailing off lights cost nothing; off lights between live ones stay (dense
    /// record indices are stable) and are skipped by their zero radiance.
    pub fn gpu_count(&self) -> u32 {
        let eff = self.effective();
        eff.1
            .iter()
            .rposition(|l| !l.is_off())
            .map_or(0, |last| last as u32 + 1)
    }

    /// Lights switched off by authoring (intensity 0) or by the display cutoff.
    pub fn off_count(&self) -> u32 {
        self.effective().1.iter().filter(|l| l.is_off()).count() as u32
    }

    /// The instance-group handles that have a light attached (one item per attached light).
    pub fn attached_parents(&self) -> impl Iterator<Item = u32> + '_ {
        self.entries[..self.len]
            .iter()
            .flatten()
            .filter_map(|entry| entry.attach.map(|attachment| attachment.parent))
    }

    /// Number of lights currently attached to an instance-group parent.
    pub fn attached_count(&self) -> u32 {
        self.entries[..self.len]
            .iter()
            .flatten()
            .filter(|entry| entry.attach.is_some())
            .count() as u32
    }

    /// Handoff: `LocalLights::write_gpu(&self, out: &mut [u8; 16384]) -> ()`
    /// in `crates/raa-lit/src/local_lights.rs` writes world-space records in stable
    /// handle order for upload. Shared `raa_shader::{MAX_LOCAL_LIGHTS, LIGHT_GPU_SIZE}`
    /// exports from `gpu_constants.rs` define the allocation and stride; no keys are sent.
    pub fn write_gpu(&self, out: &mut [u8; MAX_LOCAL_LIGHTS * LIGHT_GPU_SIZE]) {
        out.fill(0);
        let eff = self.effective();
        let records = out.as_chunks_mut::<LIGHT_GPU_SIZE>().0.iter_mut();
        for (((light, forward), slot), record) in eff.1.iter().zip(&eff.2).zip(&eff.3).zip(records)
        {
            light.write_gpu_tiered(*forward, *slot, record);
        }
    }

    /// The shadow-casting lights (`shadows`, point or spot, not off under the cutoff) that hold
    /// a local shadow slot, in record order: slot, dense record index, world position, effective
    /// range and the emitter radius (the bake starts its rays that far from the light). At most
    /// [`MAX_LOCAL_SHADOWS`]; later shadow-casting lights stay unshadowed.
    pub fn shadow_slots(&self) -> Vec<LocalShadowSlot> {
        let eff = self.effective();
        eff.1
            .iter()
            .zip(&eff.3)
            .enumerate()
            .filter_map(|(index, (light, slot))| {
                slot.map(|slot| LocalShadowSlot {
                    slot,
                    index: index as u32,
                    position: light.position,
                    range: light.range,
                    near: light.radius,
                })
            })
            .collect()
    }

    /// Bit `i` set: dense record `i` is a light with `gi: false` (its GI record is zeroed by
    /// `LightingResources::set_local_light_gi_mask`).
    pub fn gi_excluded(&self) -> [u64; MAX_LOCAL_LIGHTS / 64] {
        let mut mask = [0u64; MAX_LOCAL_LIGHTS / 64];
        for (index, light) in self.effective().1.iter().enumerate().take(MAX_LOCAL_LIGHTS) {
            if !light.gi {
                mask[index / 64] |= 1 << (index % 64);
            }
        }
        mask
    }

    /// Yields `(dense GPU record index, stable handle, world descriptor)` in the ascending-handle
    /// order that [`LocalLights::write_gpu`] packs, so index `i` names record `i` of its output.
    pub fn world_lights(&self) -> impl Iterator<Item = (usize, LightHandle, LocalLight)> + '_ {
        let lights = self.effective().1.clone();
        self.entries[..self.len]
            .iter()
            .flatten()
            .zip(lights)
            .enumerate()
            .map(|(index, (entry, light))| (index, entry.handle, light))
    }

    /// The influence cutoff applied to every record and world descriptor this registry yields.
    pub fn cutoff(&self) -> LightCutoff {
        self.cutoff
    }

    /// Per-tile forward budget (0 = unlimited, at most 255).
    pub fn forward_budget(&self) -> u32 {
        self.forward_budget
    }

    /// Sets the per-tile forward budget; the next frame's light info carries it.
    pub fn set_forward_budget(&mut self, budget: u32) {
        self.forward_budget = budget.min(255);
    }

    /// Overrides the effective shadow mode of shadow-casting point and spot lights.
    pub fn set_force_screen_space_shadows(&mut self, force: bool) {
        if self.force_screen_space_shadows != force {
            self.force_screen_space_shadows = force;
            self.touch();
        }
    }

    /// Whether the forward graph overrides authored point and spot shadow modes.
    pub fn force_screen_space_shadows(&self) -> bool {
        self.force_screen_space_shadows
    }

    /// Replaces the influence cutoff (scene exposure or threshold changed); the next frame
    /// re-uploads the records only when the setting differs.
    pub fn set_cutoff(&mut self, cutoff: LightCutoff) {
        if cutoff != self.cutoff {
            self.cutoff = cutoff;
            self.touch();
        }
    }

    /// Whether a registry mutation requires its backing GPU data to be refreshed.
    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    fn touch(&mut self) {
        self.dirty = true;
        self.generation += 1;
    }

    /// World descriptors under the overlap-budgeted cutoff, cached per registry change.
    fn effective(&self) -> std::cell::Ref<'_, Effective> {
        {
            let mut cache = self.effective.borrow_mut();
            if cache.0 != self.generation {
                let worlds: Vec<LocalLight> = self.entries[..self.len]
                    .iter()
                    .flatten()
                    .map(world_desc)
                    .collect();
                let (mut lights, forward) = budgeted(&worlds, self.cutoff);
                if self.force_screen_space_shadows {
                    for light in &mut lights {
                        if light.shadows
                            && matches!(light.kind, LocalLightKind::Point | LocalLightKind::Spot)
                        {
                            light.shadow_mode = crate::local_light::LocalShadowMode::ScreenSpace;
                        }
                    }
                }
                let handles = self.entries[..self.len]
                    .iter()
                    .flatten()
                    .map(|entry| entry.handle);
                let slots =
                    assign_shadow_slots(&mut self.shadow_owners.borrow_mut(), handles, &lights);
                *cache = (self.generation, lights, forward, slots);
            }
        }
        self.effective.borrow()
    }

    /// Marks the current registry contents as uploaded.
    pub fn clear_dirty(&mut self) {
        self.dirty = false;
    }

    fn index_of(&self, handle: LightHandle) -> Option<usize> {
        self.entries[..self.len]
            .binary_search_by_key(&handle, |entry| {
                entry.expect("occupied registry entry").handle
            })
            .ok()
    }
}

/// Keeps each still-shadowed light in its slot, frees the others, then gives free slots to the
/// new shadow-casting lights in record order. Returns the slot of each light (None: unshadowed).
fn assign_shadow_slots(
    owners: &mut [Option<LightHandle>; MAX_LOCAL_SHADOWS],
    handles: impl Iterator<Item = LightHandle>,
    lights: &[LocalLight],
) -> Vec<Option<u32>> {
    use crate::local_light::LocalLightKind::{Point, Spot};
    let wanted: Vec<Option<LightHandle>> = handles
        .zip(lights)
        .map(|(handle, light)| {
            (light.shadows
                && matches!(light.kind, Point | Spot)
                && !light.is_off()
                && !light.uses_screen_space_shadow())
            .then_some(handle)
        })
        .collect();
    for owner in owners.iter_mut() {
        if owner.is_some_and(|handle| !wanted.contains(&Some(handle))) {
            *owner = None;
        }
    }
    wanted
        .iter()
        .map(|handle| {
            let handle = (*handle)?;
            if let Some(slot) = owners.iter().position(|owner| *owner == Some(handle)) {
                return Some(slot as u32);
            }
            let free = owners.iter().position(Option::is_none)?;
            owners[free] = Some(handle);
            Some(free as u32)
        })
        .collect()
}

/// Effective world-space descriptor: latest world position and, while attached, world direction.
fn world_desc(entry: &Entry) -> LocalLight {
    let mut desc = entry.desc;
    if let Some(attachment) = &entry.attach {
        desc.direction = attachment.world_direction;
    }
    desc
}

/// Transforms an offset and local direction, refusing nonfinite or degenerate results.
fn transformed(
    offset: [f32; 3],
    local_direction: [f32; 3],
    world: &Mat4,
) -> Result<([f32; 3], [f32; 3]), RaaError> {
    let position = world.transform_point(Vec3::from_array(offset)).to_array();
    let vector = world.transform_vector(Vec3::from_array(local_direction));
    let length_squared =
        f64::from(vector.x).powi(2) + f64::from(vector.y).powi(2) + f64::from(vector.z).powi(2);
    if !(position.iter().all(|value| value.is_finite())
        && world.cols.iter().flatten().all(|value| value.is_finite())
        && length_squared.is_finite()
        && length_squared > 0.0)
    {
        return Err(error(
            "light.invalid_attachment",
            "attachment must map to a finite position and nonzero direction",
        ));
    }
    let inverse_length = 1.0 / length_squared.sqrt();
    let direction =
        [vector.x, vector.y, vector.z].map(|value| (f64::from(value) * inverse_length) as f32);
    Ok((position, direction))
}

fn error(code: &'static str, message: &str) -> RaaError {
    RaaError::FrameGraph {
        code,
        message: message.to_owned(),
    }
}

fn unknown_handle() -> RaaError {
    error("api.unknown_handle", "unknown local-light handle")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gpu_float(bytes: &[u8], offset: usize) -> f32 {
        f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
    }

    #[test]
    fn local_light_gpu_four_kinds_offsets_and_defaults() {
        use crate::LocalLightKind::{Area, Directional, Point, Spot};
        let mut lights = LocalLights::new();
        for kind in [Point, Spot, Directional, Area] {
            lights
                .add(LocalLight {
                    kind,
                    position: [3.0, 4.0, 5.0],
                    color: [0.25, 0.5, 1.0],
                    intensity: 8.0,
                    range: 4.0,
                    size: [2.0, 3.0],
                    radius: 99.0,
                    shadows: true,
                    ..LocalLight::default()
                })
                .unwrap();
        }
        let mut out = [0xff; MAX_LOCAL_LIGHTS * LIGHT_GPU_SIZE];
        lights.write_gpu(&mut out);
        for (rank, record) in out[..4 * LIGHT_GPU_SIZE]
            .as_chunks::<LIGHT_GPU_SIZE>()
            .0
            .iter()
            .enumerate()
        {
            for (offset, expected) in [
                (0, 3.0),
                (4, 4.0),
                (8, 5.0),
                (12, 4.0),
                (16, 2.0),
                (20, 4.0),
                (24, 8.0),
                (28, 1.0 / 16.0),
                (32, 0.0),
                (36, 0.0),
                (40, -1.0),
            ] {
                assert_eq!(gpu_float(record, offset), expected, "offset {offset}");
            }
            // point and spot carry their shadow slot + 1 (shadows: true), the others the height
            let height = if rank < 2 { rank as f32 + 1.0 } else { 3.0 };
            assert_eq!(gpu_float(record, 60), height);
            // point and spot carry the forward radius (0: forward everywhere), the others the width
            assert_eq!(gpu_float(record, 56), if rank < 2 { 0.0 } else { 2.0 });
            assert!((gpu_float(record, 44) - 17.5_f32.to_radians().cos()).abs() < 1e-6);
            assert!((gpu_float(record, 48) - 14.0_f32.to_radians().cos()).abs() < 1e-6);
            assert_eq!(
                u32::from_le_bytes(record[52..56].try_into().unwrap()),
                rank as u32
            );
        }
        assert!(out[4 * LIGHT_GPU_SIZE..].iter().all(|b| *b == 0));
    }

    #[test]
    fn local_light_gpu_handles_stay_outside_dense_records() {
        let mut lights = LocalLights::new();
        let first = lights.add(LocalLight::default()).unwrap();
        let removed = lights.add(LocalLight::default()).unwrap();
        let last = lights.add(LocalLight::default()).unwrap();
        lights.remove(removed).unwrap();
        assert!(first < removed && removed < last);
        let mut out = [0xff; MAX_LOCAL_LIGHTS * LIGHT_GPU_SIZE];
        lights.write_gpu(&mut out);
        assert_eq!(
            &out[..LIGHT_GPU_SIZE],
            &out[LIGHT_GPU_SIZE..2 * LIGHT_GPU_SIZE]
        );
        assert!(out[2 * LIGHT_GPU_SIZE..].iter().all(|b| *b == 0));
    }

    #[test]
    fn local_light_gpu_dense_world_records_and_finite_extremes() {
        let mut lights = LocalLights::new();
        let removed = lights.add(LocalLight::default()).unwrap();
        let kept = lights
            .add(LocalLight {
                kind: crate::LocalLightKind::Spot,
                inner_angle_deg: Some(20.0),
                range: f32::from_bits(1),
                ..LocalLight::default()
            })
            .unwrap();
        lights.attach(kept, 7, [1.0, 2.0, 3.0], &posed()).unwrap();
        lights.remove(removed).unwrap();
        let mut out = [0xff; MAX_LOCAL_LIGHTS * LIGHT_GPU_SIZE];
        lights.write_gpu(&mut out);
        for i in 0..3 {
            assert!((gpu_float(&out, i * 4) - [11.5, 0.0, 2.0][i]).abs() < 1e-5);
            assert!((gpu_float(&out, 32 + i * 4) - [-1.0, 0.0, 0.0][i]).abs() < 1e-5);
        }
        assert_eq!(gpu_float(&out, 28), f32::MAX);
        assert!((gpu_float(&out, 48) - 10.0_f32.to_radians().cos()).abs() < 1e-6);
        assert!(
            out[..64]
                .as_chunks::<4>()
                .0
                .iter()
                .all(|b| f32::from_le_bytes(*b).is_finite())
        );
        assert!(out[64..].iter().all(|b| *b == 0));
        lights.remove(kept).unwrap();
        lights.write_gpu(&mut out);
        assert!(out.iter().all(|b| *b == 0));
    }

    #[test]
    fn bounded_capacity_handles_and_stale_references() {
        let mut lights = LocalLights::new();
        let handles: Vec<_> = (0..MAX_LOCAL_LIGHTS)
            .map(|_| lights.add(LocalLight::default()).unwrap())
            .collect();
        assert_eq!(lights.active_count(), 256);
        assert_eq!(
            lights.add(LocalLight::default()).unwrap_err().code(),
            "lights.invalid"
        );
        assert!(
            lights
                .add(LocalLight::default())
                .unwrap_err()
                .to_string()
                .contains("256")
        );
        lights.remove(handles[41]).unwrap();
        assert_eq!(
            lights.get(handles[41]).unwrap_err().code(),
            "api.unknown_handle"
        );
        let fresh = lights.add(LocalLight::default()).unwrap();
        assert!(fresh > *handles.last().unwrap());
    }

    #[test]
    fn mutation_is_atomic_and_unchanged_replace_stays_clean() {
        let mut lights = LocalLights::new();
        let handle = lights.add(LocalLight::default()).unwrap();
        lights.clear_dirty();
        lights
            .replace(handle, LocalLight::default(), false)
            .unwrap();
        assert!(!lights.is_dirty());
        let invalid = LocalLight {
            range: f32::NAN,
            ..LocalLight::default()
        };
        assert_eq!(
            lights.replace(handle, invalid, false).unwrap_err().code(),
            "light.invalid_desc"
        );
        assert_eq!(*lights.get(handle).unwrap(), LocalLight::default());
        let changed = LocalLight {
            intensity: 4.0,
            ..LocalLight::default()
        };
        lights.replace(handle, changed, false).unwrap();
        assert!(lights.is_dirty());
    }

    #[test]
    fn removal_preserves_ascending_handle_order_and_exhaustion_refuses() {
        let mut lights = LocalLights::new();
        let handles: Vec<_> = (0..4)
            .map(|_| lights.add(LocalLight::default()).unwrap())
            .collect();
        lights.remove(handles[1]).unwrap();
        let ordered: Vec<_> = lights.entries[..lights.len]
            .iter()
            .map(|entry| entry.unwrap().handle)
            .collect();
        assert_eq!(ordered, [handles[0], handles[2], handles[3]]);
        lights.next_handle = Some(MAX_LIGHT_HANDLE);
        let last = lights.add(LocalLight::default()).unwrap();
        assert_eq!(last, MAX_LIGHT_HANDLE);
        assert!(
            lights
                .add(LocalLight::default())
                .unwrap_err()
                .to_string()
                .contains("exhausted")
        );
    }

    use core::f32::consts::FRAC_PI_2;
    use raa_math::Quat;

    fn posed() -> Mat4 {
        Mat4::from_trs(
            Vec3::new(10.0, -2.0, 4.0),
            Quat::from_rotation_y(FRAC_PI_2),
            Vec3::new(2.0, 1.0, 0.5),
        )
    }

    fn at(lights: &LocalLights, handle: LightHandle) -> LocalLight {
        *lights.get(handle).unwrap()
    }

    fn close(a: [f32; 3], b: [f32; 3]) -> bool {
        a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-5)
    }

    fn invalid_attachment(result: Result<(), RaaError>) {
        assert_eq!(result.unwrap_err().code(), "light.invalid_attachment");
    }

    #[test]
    fn attach_transforms_offset_and_local_direction_and_detach_keeps_world() {
        let mut lights = LocalLights::new();
        let desc = LocalLight {
            direction: [1.0, 0.0, -1.0],
            ..LocalLight::default()
        };
        let handle = lights.add(desc).unwrap();
        lights.attach(handle, 7, [1.0, 2.0, 3.0], &posed()).unwrap();
        let world = world_desc(lights.entries[0].as_ref().unwrap());
        assert!(close(world.position, [11.5, 0.0, 2.0]));
        let k = 1.0 / 17.0_f32.sqrt();
        assert!(close(world.direction, [-k, 0.0, -4.0 * k]));
        assert_eq!((world.range, world.size), (6.0, [1.0, 1.0]));
        lights.clear_dirty();
        lights.update_parent(7, &posed()).unwrap();
        lights.detach(handle).unwrap();
        assert_eq!(at(&lights, handle), world);
        assert!(!lights.is_dirty());
    }

    #[test]
    fn reattach_replaces_parent_and_offset_atomically() {
        let mut lights = LocalLights::new();
        let handle = lights.add(LocalLight::default()).unwrap();
        lights.attach(handle, 1, [1.0, 2.0, 3.0], &posed()).unwrap();
        let moved = Mat4::from_translation(Vec3::new(-3.0, 1.0, 0.0));
        lights.attach(handle, 2, [0.0, 1.0, 0.0], &moved).unwrap();
        assert_eq!(lights.attached_count(), 1);
        assert!(close(at(&lights, handle).position, [-3.0, 2.0, 0.0]));
        let kept = lights.entries;
        lights.clear_dirty();
        let mut invalid = posed();
        invalid.cols[3][3] = f32::INFINITY;
        invalid_attachment(lights.attach(handle, 3, [0.0; 3], &invalid));
        invalid_attachment(lights.attach(handle, 3, [f32::NAN; 3], &moved));
        lights.update_parent(1, &posed()).unwrap();
        lights.attach(handle, 2, [0.0, 1.0, 0.0], &moved).unwrap();
        assert_eq!(lights.entries, kept);
        assert!(!lights.is_dirty());
    }

    #[test]
    fn parent_updates_are_atomic_and_removal_detaches_at_last_world() {
        let mut lights = LocalLights::new();
        let first = lights
            .add(LocalLight {
                direction: [1.0, 0.0, 0.0],
                ..LocalLight::default()
            })
            .unwrap();
        let second = lights.add(LocalLight::default()).unwrap();
        let other = lights.add(LocalLight::default()).unwrap();
        lights.attach(first, 7, [0.0; 3], &Mat4::IDENTITY).unwrap();
        lights
            .attach(second, 7, [1.0, 0.0, 0.0], &Mat4::IDENTITY)
            .unwrap();
        lights.attach(other, 8, [0.0; 3], &Mat4::IDENTITY).unwrap();
        lights.clear_dirty();
        lights.update_parent(7, &posed()).unwrap();
        assert!(lights.is_dirty());
        assert!(close(at(&lights, second).position, [10.0, -2.0, 2.0]));
        assert_eq!(at(&lights, other).position, [0.0; 3]);
        let kept = lights.entries;
        lights.clear_dirty();
        let flatten = Mat4::from_scale(Vec3::new(1.0, 1.0, 0.0));
        invalid_attachment(lights.validate_parent(7, &flatten));
        invalid_attachment(lights.update_parent(7, &flatten));
        assert_eq!(lights.entries, kept);
        lights.remove_parent(7);
        assert_eq!(lights.attached_count(), 1);
        assert_eq!(at(&lights, second), world_desc(kept[1].as_ref().unwrap()));
        lights.update_parent(7, &Mat4::IDENTITY).unwrap();
        assert!(!lights.is_dirty());
        lights.remove(other).unwrap();
        assert_eq!(lights.attached_count(), 0);
        assert_eq!(
            lights.detach(other).unwrap_err().code(),
            "api.unknown_handle"
        );
    }

    #[test]
    fn attached_position_is_refused_and_direction_only_updates_apply_locally() {
        let mut lights = LocalLights::new();
        let handle = lights.add(LocalLight::default()).unwrap();
        lights.attach(handle, 4, [1.0, 2.0, 3.0], &posed()).unwrap();
        let before = at(&lights, handle);
        let mut changed = before;
        changed.position = [99.0, 0.0, 0.0];
        assert_eq!(
            lights.replace(handle, changed, true).unwrap_err().code(),
            "light.attached_position"
        );
        assert_eq!(at(&lights, handle), before);
        changed.direction = [0.0, 0.0, 2.0];
        lights.replace(handle, changed, false).unwrap();
        assert_eq!(at(&lights, handle).direction, [0.0, 0.0, 1.0]);
        assert_eq!(at(&lights, handle).position, before.position);
        assert!(close(
            world_desc(lights.entries[0].as_ref().unwrap()).direction,
            [1.0, 0.0, 0.0]
        ));
    }

    #[test]
    fn cutoff_shortens_dim_lights_switches_off_negligible_ones_and_trims_the_gpu_count() {
        let mut lights = LocalLights::new();
        let live = lights
            .add(LocalLight { intensity: 0.05, range: 50.0, ..LocalLight::default() })
            .unwrap();
        let off = lights
            .add(LocalLight { intensity: 0.0, ..LocalLight::default() })
            .unwrap();
        let tiny = lights
            .add(LocalLight { intensity: 1e-6, ..LocalLight::default() })
            .unwrap();
        let mut out = [0xff; MAX_LOCAL_LIGHTS * LIGHT_GPU_SIZE];
        lights.write_gpu(&mut out);
        let range = gpu_float(&out[..LIGHT_GPU_SIZE], 12);
        assert!(range < 50.0 && range > 6.0, "dim light shortened: {range}");
        for record in out[LIGHT_GPU_SIZE..3 * LIGHT_GPU_SIZE].chunks_exact(LIGHT_GPU_SIZE) {
            assert_eq!([16, 20, 24].map(|o| gpu_float(record, o)), [0.0; 3], "off light");
        }
        assert_eq!((lights.active_count(), lights.gpu_count(), lights.off_count()), (3, 1, 2));
        assert_eq!(lights.get(live).unwrap().range, 50.0, "authored value is kept");
        assert!(lights.world_lights().filter(|(_, h, l)| (*h == off || *h == tiny) && l.is_off()).count() == 2);
        lights.clear_dirty();
        lights.set_cutoff(lights.cutoff());
        assert!(!lights.is_dirty(), "same cutoff changes nothing");
        lights.set_cutoff(crate::LightCutoff::OFF);
        assert!(lights.is_dirty());
        lights.write_gpu(&mut out);
        assert_eq!(gpu_float(&out[..LIGHT_GPU_SIZE], 12), 50.0);
        assert_eq!(lights.gpu_count(), 3, "without the cutoff the tiny light is live again");
    }

    #[test]
    fn faint_lights_write_their_forward_radius_into_the_width_lane() {
        let mut lights = LocalLights::new();
        lights.add(LocalLight { intensity: 0.3, range: 25.0, ..LocalLight::default() }).unwrap();
        lights.add(LocalLight { intensity: 8.0, range: 6.0, ..LocalLight::default() }).unwrap();
        lights.add(LocalLight { intensity: 0.3, range: 25.0, shadows: true, ..LocalLight::default() }).unwrap();
        let mut out = [0u8; MAX_LOCAL_LIGHTS * LIGHT_GPU_SIZE];
        lights.write_gpu(&mut out);
        let lane = |i: usize| gpu_float(&out[i * LIGHT_GPU_SIZE..(i + 1) * LIGHT_GPU_SIZE], 56);
        let expected = (0.3 / lights.cutoff().forward_radiance).sqrt();
        assert!((lane(0) - expected).abs() < 1e-3 && lane(0) > 1.0 && lane(0) < 25.0, "{}", lane(0));
        assert_eq!((lane(1), lane(2)), (0.0, 0.0), "strong and shadowed lights stay forward");
    }

    #[test]
    fn screen_space_only_skips_point_and_spot_atlas_slots() {
        use crate::LocalLightKind::{Area, Point, Spot};
        use crate::LocalShadowMode::{Map, ScreenSpace, Traced};
        let mut lights = LocalLights::new();
        let add = |lights: &mut LocalLights, kind, shadows, shadow_mode| {
            lights
                .add(LocalLight {
                    kind,
                    shadows,
                    shadow_mode,
                    ..LocalLight::default()
                })
                .unwrap()
        };
        let mapped = add(&mut lights, Point, true, Map);
        add(&mut lights, Spot, true, Traced);
        add(&mut lights, Spot, true, ScreenSpace);
        add(&mut lights, Point, false, Traced);
        add(&mut lights, Area, true, Traced);
        let tag = raa_shader::SCREEN_SPACE_SHADOW_TAG;
        let heights = |lights: &LocalLights| {
            let mut out = [0; MAX_LOCAL_LIGHTS * LIGHT_GPU_SIZE];
            lights.write_gpu(&mut out);
            std::array::from_fn::<_, 5, _>(|i| gpu_float(&out[i * LIGHT_GPU_SIZE..], 60))
        };
        assert_eq!(lights.shadow_slots().len(), 2);
        assert_eq!(heights(&lights), [1.0, 2.0, tag, 0.0, 1.0]);
        lights.set_force_screen_space_shadows(true);
        assert!(lights.shadow_slots().is_empty());
        assert_eq!(heights(&lights), [tag, tag, tag, 0.0, 1.0]);
        assert_eq!(lights.get(mapped).unwrap().shadow_mode, Map);
        lights.set_force_screen_space_shadows(false);
        assert_eq!(lights.shadow_slots().len(), 2);
        assert_eq!(heights(&lights), [1.0, 2.0, tag, 0.0, 1.0]);
    }

    #[test]
    fn shadow_slots_are_stable_freed_on_removal_and_written_into_the_height_lane() {
        use crate::LocalLightKind::{Area, Point, Spot};
        let mut lights = LocalLights::new();
        let shadowed = |kind| LocalLight { kind, shadows: true, radius: 0.3, ..LocalLight::default() };
        let a = lights.add(shadowed(Point)).unwrap();
        lights.add(LocalLight::default()).unwrap();
        let c = lights.add(shadowed(Spot)).unwrap();
        lights.add(shadowed(Area)).unwrap();
        let slots = lights.shadow_slots();
        assert_eq!(slots.iter().map(|s| (s.slot, s.index)).collect::<Vec<_>>(), [(0, 0), (1, 2)]);
        assert_eq!(slots[0].near, 0.3);
        let mut out = [0u8; MAX_LOCAL_LIGHTS * LIGHT_GPU_SIZE];
        lights.write_gpu(&mut out);
        let height = |out: &[u8], i: usize| gpu_float(&out[i * LIGHT_GPU_SIZE..(i + 1) * LIGHT_GPU_SIZE], 60);
        assert_eq!([height(&out, 0), height(&out, 1), height(&out, 2)], [1.0, 0.0, 2.0]);
        // Removing the first light frees slot 0; the spot keeps slot 1 although its index moved,
        // and a new shadow-casting light takes the freed slot.
        lights.remove(a).unwrap();
        let d = lights.add(shadowed(Point)).unwrap();
        let slots = lights.shadow_slots();
        assert_eq!(slots.iter().map(|s| (s.slot, s.index)).collect::<Vec<_>>(), [(1, 1), (0, 3)]);
        // Turning shadows off frees the slot.
        lights.replace(c, LocalLight { shadows: false, ..shadowed(Spot) }, true).unwrap();
        assert_eq!(lights.shadow_slots().iter().map(|s| s.slot).collect::<Vec<_>>(), [0]);
        lights.remove(d).unwrap();
        assert!(lights.shadow_slots().is_empty());
    }
}
