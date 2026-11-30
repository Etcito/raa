//! The impostor asset cache and automatic LOD groups; raa-js's
//! `api/m39_octahedral_impostors.rs` is the engine adapter.

use std::collections::{BTreeMap, BTreeSet};

use raa_math::{Mat4, Vec3};

use crate::{Error, invalid};

/// What makes two prepare requests share one bake.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct AssetIdentity {
    pub key: String,
    pub grid: u32,
    pub resolution: u32,
    /// The override material handle, if any.
    pub material: Option<u32>,
    pub budget_bytes: u64,
    pub persist: bool,
}

/// What a prepare request must do.
#[derive(Debug, PartialEq)]
pub enum Acquire<P> {
    /// Resident: one more reference was taken.
    Ready(u32),
    /// A bake is running: one more waiter was counted; share its promise.
    Join(P),
    /// Start a bake and report it with this token.
    Start(u64),
}

struct Pending<P> {
    token: u64,
    waiters: u32,
    promise: Option<P>,
}

struct Ready {
    identity: AssetIdentity,
    references: u32,
    data: Option<Vec<u8>>,
}

/// The reference-counted cache of resident and pending assets. Handles are renderer asset
/// ids, which are never reused.
pub struct AssetStore<P> {
    next_token: u64,
    pending: BTreeMap<AssetIdentity, Pending<P>>,
    ready: BTreeMap<u32, Ready>,
}

impl<P> Default for AssetStore<P> {
    fn default() -> Self {
        AssetStore {
            next_token: 1,
            pending: BTreeMap::new(),
            ready: BTreeMap::new(),
        }
    }
}

impl<P: Clone> AssetStore<P> {
    pub fn acquire(&mut self, identity: &AssetIdentity) -> Acquire<P> {
        if let Some((&handle, entry)) = self.ready.iter_mut().find(|(_, e)| &e.identity == identity)
        {
            entry.references += 1;
            return Acquire::Ready(handle);
        }
        if let Some(pending) = self.pending.get_mut(identity)
            && let Some(promise) = &pending.promise
        {
            pending.waiters += 1;
            return Acquire::Join(promise.clone());
        }
        let token = self.next_token;
        self.next_token += 1;
        self.pending.insert(
            identity.clone(),
            Pending {
                token,
                waiters: 1,
                promise: None,
            },
        );
        Acquire::Start(token)
    }

    /// Records the promise later requests of the same identity join.
    pub fn set_promise(&mut self, token: u64, promise: P) {
        if let Some(p) = self.pending.values_mut().find(|p| p.token == token) {
            p.promise = Some(promise);
        }
    }

    fn take_pending(&mut self, token: u64) -> Option<(AssetIdentity, u32)> {
        let identity = self
            .pending
            .iter()
            .find(|(_, p)| p.token == token)
            .map(|(k, _)| k.clone())?;
        let pending = self.pending.remove(&identity)?;
        Some((identity, pending.waiters))
    }

    /// Publishes `handle` with one reference per waiter. False when the bake was
    /// invalidated meanwhile: the caller must free the asset.
    pub fn complete(&mut self, token: u64, handle: u32, data: Option<Vec<u8>>) -> bool {
        let Some((identity, references)) = self.take_pending(token) else {
            return false;
        };
        self.ready.insert(
            handle,
            Ready {
                identity,
                references,
                data,
            },
        );
        true
    }

    pub fn fail(&mut self, token: u64) {
        self.take_pending(token);
    }

    /// Drops one reference; true when it was the last and the asset must be freed.
    pub fn release(&mut self, handle: u32) -> Result<bool, Error> {
        let entry = self
            .ready
            .get_mut(&handle)
            .ok_or_else(|| invalid(format!("atlas {handle} is unknown or was released")))?;
        entry.references -= 1;
        if entry.references > 0 {
            return Ok(false);
        }
        self.ready.remove(&handle);
        Ok(true)
    }

    pub fn is_ready(&self, handle: u32) -> bool {
        self.ready.contains_key(&handle)
    }

    pub fn data(&self, handle: u32) -> Result<&[u8], Error> {
        self.ready
            .get(&handle)
            .ok_or_else(|| invalid(format!("atlas {handle} is unknown or was released")))?
            .data
            .as_deref()
            .ok_or_else(|| invalid(format!("atlas {handle} was prepared without persist")))
    }

    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }

    /// Device loss: nothing stays selectable and pending completions are refused.
    pub fn invalidate(&mut self) {
        self.pending.clear();
        self.ready.clear();
    }
}

/// The requested level of a group.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ImpostorLevel {
    Auto,
    Full,
    Impostor,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ImpostorGroupConfig {
    /// Scene node whose world transform places the impostor.
    pub root: u32,
    /// This placement's LOD0 instance handles.
    pub full: Vec<u32>,
    pub atlas: u32,
    pub switch_pixels: f32,
    pub hysteresis_pixels: f32,
    pub level: ImpostorLevel,
    pub cast_shadow: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ImpostorGroupStatus {
    pub level: u8,
    pub ready: bool,
    pub error: Option<String>,
}

#[derive(Clone, Debug)]
pub struct ImpostorGroupRecord {
    pub config: ImpostorGroupConfig,
    pub status: ImpostorGroupStatus,
    /// Caller visibility of each `full` handle, captured before any override.
    pub original: Vec<(u32, bool)>,
    /// Hysteresis level of each view.
    levels: [u8; 4],
    /// Object -> world of each view's last preparation.
    worlds: [Option<Mat4>; 4],
}

impl ImpostorGroupRecord {
    /// Selects the level of `view` for a projected sphere diameter of `pixels` backing
    /// pixels. `inside` (the camera is at the bounding sphere) forces full geometry in
    /// automatic mode.
    pub fn select(&mut self, view: usize, pixels: f32, inside: bool) -> u8 {
        let previous = self.levels[view];
        let level = match self.config.level {
            ImpostorLevel::Full => 0,
            ImpostorLevel::Impostor => 1,
            ImpostorLevel::Auto if inside => 0,
            ImpostorLevel::Auto => select_level(
                previous,
                pixels,
                self.config.switch_pixels,
                self.config.hysteresis_pixels,
            ),
        };
        self.levels[view] = level;
        self.status = ImpostorGroupStatus {
            level,
            ready: true,
            error: None,
        };
        level
    }

    /// Whether `world` differs from this view's previous preparation.
    pub fn track_world(&mut self, view: usize, world: Mat4) -> bool {
        let moved = self.worlds[view].is_some_and(|previous| previous != world);
        self.worlds[view] = Some(world);
        moved
    }

    /// Full geometry with a diagnostic: the asset or a resource is missing.
    pub fn fail(&mut self, message: impl Into<String>) {
        self.levels = [0; 4];
        self.worlds = [None; 4];
        self.status = ImpostorGroupStatus {
            level: 0,
            ready: false,
            error: Some(message.into()),
        };
    }
}

/// Full (0) switches to the impostor (1) below `switch` pixels; the impostor returns only
/// above `switch + hysteresis`.
pub fn select_level(previous: u8, pixels: f32, switch: f32, hysteresis: f32) -> u8 {
    if previous == 0 {
        u8::from(pixels < switch)
    } else {
        u8::from(pixels <= switch + hysteresis)
    }
}

/// The diameter in backing pixels of a sphere at distance `distance` of the eye (not the
/// view depth: turning the camera never switches levels), and whether the eye is at it.
pub fn projected_pixels(
    center: Vec3,
    radius: f32,
    eye: Vec3,
    fov_y_rad: f32,
    ortho_height: Option<f32>,
    viewport_height: u32,
) -> (f32, bool) {
    let height = viewport_height as f32;
    if let Some(ortho) = ortho_height.filter(|h| *h > 0.0) {
        return (2.0 * radius * height / ortho, false);
    }
    let distance = (center - eye).length();
    let focal = height / (2.0 * (0.5 * fov_y_rad).tan());
    (
        2.0 * radius * focal / distance.max(1e-6),
        distance <= radius * 1.5,
    )
}

/// The registry of impostor groups, one per placement.
#[derive(Debug, Default)]
pub struct ImpostorGroupRegistry {
    pub groups: BTreeMap<String, ImpostorGroupRecord>,
}

impl ImpostorGroupRegistry {
    /// Whether any group owns the visibility of instance `handle`.
    pub fn claims(&self, handle: u32) -> bool {
        self.groups
            .values()
            .any(|g| g.config.full.contains(&handle))
    }

    /// The caller visibility saved for `handle`.
    pub fn original(&self, handle: u32) -> Option<bool> {
        self.groups
            .values()
            .flat_map(|g| &g.original)
            .find(|(h, _)| *h == handle)
            .map(|&(_, visible)| visible)
    }

    /// Registers, replaces or (with `None`) removes group `id` and returns the visibility
    /// to restore. `live` maps live instance handles to caller visibility; `foreign` holds
    /// instances owned by other group systems. A refusal changes nothing.
    pub fn set(
        &mut self,
        id: &str,
        config: Option<ImpostorGroupConfig>,
        root_is_live: impl Fn(u32) -> bool,
        live: impl Fn(u32) -> Option<bool>,
        atlas_is_ready: impl Fn(u32) -> bool,
        foreign: &BTreeSet<u32>,
    ) -> Result<Vec<(u32, bool)>, Error> {
        if id.is_empty() {
            return Err(invalid("a group id must not be empty"));
        }
        let Some(config) = config else {
            return Ok(self.groups.remove(id).map_or_else(Vec::new, |g| g.original));
        };
        if !root_is_live(config.root) {
            return Err(invalid(format!(
                "root {} is not a live scene node",
                config.root
            )));
        }
        if !atlas_is_ready(config.atlas) {
            return Err(invalid(format!(
                "atlas {} is not a ready octahedral impostor",
                config.atlas
            )));
        }
        if !config.switch_pixels.is_finite() || config.switch_pixels <= 0.0 {
            return Err(invalid("switchPixels must be finite and positive"));
        }
        if !config.hysteresis_pixels.is_finite() || config.hysteresis_pixels < 0.0 {
            return Err(invalid("hysteresisPixels must be finite and not negative"));
        }
        if config.full.is_empty() {
            return Err(invalid("full must hold at least one instance"));
        }
        let mut original = Vec::with_capacity(config.full.len());
        for (i, &handle) in config.full.iter().enumerate() {
            if config.full[..i].contains(&handle) {
                return Err(invalid(format!("instance {handle} is listed twice")));
            }
            let taken = foreign.contains(&handle)
                || self
                    .groups
                    .iter()
                    .any(|(other, g)| other != id && g.config.full.contains(&handle));
            if taken {
                return Err(invalid(format!(
                    "instance {handle} belongs to another group"
                )));
            }
            let visible =
                live(handle).ok_or_else(|| invalid(format!("instance {handle} is not live")))?;
            // A replacement keeps the caller visibility, not the previous override.
            original.push((handle, self.original(handle).unwrap_or(visible)));
        }
        let restore = self.groups.remove(id).map_or_else(Vec::new, |g| g.original);
        self.groups.insert(
            id.to_owned(),
            ImpostorGroupRecord {
                config,
                status: ImpostorGroupStatus::default(),
                original,
                levels: [0; 4],
                worlds: [None; 4],
            },
        );
        Ok(restore)
    }

    /// Detaches every group of a released atlas to full geometry and returns the
    /// visibility to restore.
    pub fn detach_atlas(&mut self, atlas: u32) -> Vec<(u32, bool)> {
        let mut restore = Vec::new();
        for g in self.groups.values_mut().filter(|g| g.config.atlas == atlas) {
            g.fail("the impostor atlas was released");
            restore.extend_from_slice(&g.original);
        }
        restore
    }
}
