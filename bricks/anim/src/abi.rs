//! Raw C-ABI exports (no imports): pointers address this module's memory (`ae_alloc`), status 0 = ok, negative = error
//! with the text readable through `ae_error_ptr/len` (the JSON pointer first).
//!
//! Model: `ae_model_new` (a `raa.rig` or a native `etcito.anim-skeleton` document), `ae_model_clip` (a `raa.clip` or a
//! native `etcito.anim-clip`, baked to dense ticks; one clip per call), `ae_model_profile` (`etcito.anim-rig`),
//! `ae_model_graph` (`etcito.anim-graph`), `ae_instance_new(model)`, then per frame `ae_evaluate`. A shared `raa.clip`
//! v3 is retargeted to the model's rig inside `ae_model_clip` (raa_anim::retarget); `ae_clip_scale` reads its scale. The ABI is the one the
//! engine glue already speaks (`ae_abi() == 1`); `ae_max_bones` reports the bone cap.

use raa_anim_graph::layered::{
    Armature, BakedClip, Goal, Graph, Instance, MAX_GOALS, MAX_LAYERS, MAX_PARAMS, Profile, STATE_FLOATS_PER_LAYER, native_clip,
    native_skeleton,
};
use std::cell::RefCell;

pub struct Model {
    arm: Armature,
    /// A native `etcito.anim-skeleton` model takes native clips; a `raa.rig` model takes `raa.clip` documents.
    native: bool,
    clips: Vec<BakedClip>,
    names: Vec<String>,
    profile: Option<Profile>,
    graph: Option<Graph>,
}

#[derive(Default)]
struct Slot {
    models: Vec<Option<Model>>,
    instances: Vec<Option<(usize, Instance)>>,
    error: String,
}

thread_local! {
    static SLOT: RefCell<Slot> = RefCell::new(Slot::default());
}

fn with<R>(f: impl FnOnce(&mut Slot) -> R) -> R {
    SLOT.with(|s| f(&mut s.borrow_mut()))
}

fn fail(s: &mut Slot, m: String) -> i32 {
    s.error = m;
    -1
}

/// # Safety
/// `ptr..ptr+len` must be readable memory of this module (an `ae_alloc` block).
unsafe fn text<'a>(ptr: u32, len: u32) -> &'a str {
    if len == 0 {
        return "";
    }
    // SAFETY: per the contract of this function: a host block inside this module's memory (test: abi_roundtrip)
    let b = unsafe { core::slice::from_raw_parts(ptr as usize as *const u8, len as usize) };
    core::str::from_utf8(b).unwrap_or("")
}

#[unsafe(no_mangle)]
pub extern "C" fn ae_abi() -> i32 {
    1
}

/// The bone cap of a model (`raa_anim::MAX_BONES`).
#[unsafe(no_mangle)]
pub extern "C" fn ae_max_bones() -> u32 {
    raa_anim::MAX_BONES as u32
}

/// Allocates `len` bytes for the host to write into (release with `ae_free`).
#[unsafe(no_mangle)]
pub extern "C" fn ae_alloc(len: u32) -> u32 {
    let mut v = vec![0u8; len.max(1) as usize];
    let p = v.as_mut_ptr() as usize as u32;
    core::mem::forget(v);
    p
}

#[unsafe(no_mangle)]
pub extern "C" fn ae_free(ptr: u32, len: u32) {
    // SAFETY: `ptr`/`len` came from `ae_alloc` with the same length (test: abi_roundtrip)
    unsafe {
        drop(Vec::from_raw_parts(
            ptr as usize as *mut u8,
            len.max(1) as usize,
            len.max(1) as usize,
        ))
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ae_error_ptr() -> u32 {
    with(|s| s.error.as_ptr() as usize as u32)
}
#[unsafe(no_mangle)]
pub extern "C" fn ae_error_len() -> u32 {
    with(|s| s.error.len() as u32)
}

fn load_any(t: &str) -> Result<(Armature, bool), String> {
    if t.contains(raa_anim_graph::layered::SKELETON_FORMAT) {
        native_skeleton(t).map(|a| (a, true))
    } else {
        let rig = raa_anim::Rig::load(t).map_err(|e| e.to_string())?;
        Armature::from_raa(rig)
            .map(|a| (a, false))
            .map_err(|e| e.to_string())
    }
}

/// Creates a model from a `raa.rig` document or a native `etcito.anim-skeleton` (at most `ae_max_bones` bones either
/// way); returns the model id (>= 1) or a negative status.
#[unsafe(no_mangle)]
pub extern "C" fn ae_model_new(rig_ptr: u32, rig_len: u32) -> i32 {
    // SAFETY: host-provided block (test: abi_roundtrip)
    let t = unsafe { text(rig_ptr, rig_len) };
    with(|s| match load_any(t) {
        Ok((arm, native)) => {
            s.models.push(Some(Model {
                arm,
                native,
                clips: Vec::new(),
                names: Vec::new(),
                profile: None,
                graph: None,
            }));
            s.models.len() as i32
        }
        Err(e) => fail(s, format!("rig: {e}")),
    })
}

/// Adds a clip document under `name`; returns the clip index or a negative status. `loop` is read from the clip.
#[unsafe(no_mangle)]
pub extern "C" fn ae_model_clip(
    model: u32,
    name_ptr: u32,
    name_len: u32,
    clip_ptr: u32,
    clip_len: u32,
) -> i32 {
    // SAFETY: host-provided blocks (test: abi_roundtrip)
    let (n, c) = unsafe { (text(name_ptr, name_len), text(clip_ptr, clip_len)) };
    with(|s| {
        let Some(Some(m)) = s.models.get_mut((model as usize).wrapping_sub(1)) else {
            return fail(s, "unknown model".into());
        };
        let baked = if m.native {
            native_clip(c, &m.arm).map(|mut clip| {
                clip.name = n.to_string();
                clip
            })
        } else {
            raa_anim::Clip::load(c, &m.arm.rig)
                .map_err(|e| e.to_string())
                .and_then(|clip| BakedClip::bake(&m.arm, n, &clip))
        };
        match baked {
            Ok(clip) => {
                m.clips.push(clip);
                m.names.push(n.to_string());
                m.clips.len() as i32 - 1
            }
            Err(e) => {
                let msg = format!("clip '{n}': {e}");
                fail(s, msg)
            }
        }
    })
}

/// The load-time retarget scale of clip `clip` (the index `ae_model_clip` returned): `H_rig / refPelvisHeight` for a
/// shared `raa.clip` v3 with a `retarget` block, 1 for any other clip, -1 for an unknown model or clip. A character's
/// stride and speed are the clip's `meta` values times this scale.
#[unsafe(no_mangle)]
pub extern "C" fn ae_clip_scale(model: u32, clip: u32) -> f32 {
    with(|s| match s.models.get((model as usize).wrapping_sub(1)) {
        Some(Some(m)) => m.clips.get(clip as usize).map_or(-1.0, |c| c.scale),
        _ => -1.0,
    })
}

/// Sets the rig profile (`etcito.anim-rig`) of a model, before its graph; returns 0 or a negative status.
#[unsafe(no_mangle)]
pub extern "C" fn ae_model_profile(model: u32, ptr: u32, len: u32) -> i32 {
    // SAFETY: host-provided block (test: abi_roundtrip)
    let t = unsafe { text(ptr, len) };
    with(|s| {
        let Some(Some(m)) = s.models.get_mut((model as usize).wrapping_sub(1)) else {
            return fail(s, "unknown model".into());
        };
        match Profile::from_json(t, &m.arm) {
            Ok(p) => {
                m.profile = Some(p);
                0
            }
            Err(e) => fail(s, format!("profile{e}")),
        }
    })
}

/// Sets the graph of a model (after its clips); returns the parameter count or a negative status.
#[unsafe(no_mangle)]
pub extern "C" fn ae_model_graph(model: u32, ptr: u32, len: u32) -> i32 {
    // SAFETY: host-provided block (test: abi_roundtrip)
    let t = unsafe { text(ptr, len) };
    with(|s| {
        let Some(Some(m)) = s.models.get_mut((model as usize).wrapping_sub(1)) else {
            return fail(s, "unknown model".into());
        };
        match Graph::from_json_with(t, m.profile.as_ref(), &m.arm, &m.names) {
            Ok(g) => {
                let n = g.params.len() as i32;
                m.graph = Some(g);
                n
            }
            Err(e) => fail(s, format!("graph{e}")),
        }
    })
}

/// A new instance of a model with a graph; returns its id (>= 1) or a negative status.
#[unsafe(no_mangle)]
pub extern "C" fn ae_instance_new(model: u32) -> i32 {
    with(|s| {
        let Some(Some(m)) = s.models.get((model as usize).wrapping_sub(1)) else {
            return fail(s, "unknown model".into());
        };
        let Some(g) = &m.graph else {
            return fail(s, "the model has no graph".into());
        };
        let inst = Instance::new(&m.arm, g);
        s.instances.push(Some((model as usize - 1, inst)));
        s.instances.len() as i32
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ae_instance_free(inst: u32) {
    with(|s| {
        if let Some(slot) = s.instances.get_mut((inst as usize).wrapping_sub(1)) {
            *slot = None;
        }
    })
}

/// Evaluates one instance. `params`: `param_count` f32; `goals`: `goal_count` records of 8 f32
/// `[weight, flags(as f32 bits), pos xyz, pole xyz]`. Returns the bone count; skin matrices are at `ae_skin_ptr`.
#[unsafe(no_mangle)]
pub extern "C" fn ae_evaluate(
    inst: u32,
    dt: f32,
    params_ptr: u32,
    param_count: u32,
    goals_ptr: u32,
    goal_count: u32,
) -> i32 {
    with(|s| {
        let idx = (inst as usize).wrapping_sub(1);
        let Some(Some((mi, instance))) = s.instances.get_mut(idx) else {
            return fail(s, "unknown instance".into());
        };
        let Some(Some(m)) = s.models.get(*mi) else {
            return -1;
        };
        let Some(g) = &m.graph else { return -1 };
        let pc = (param_count as usize).min(MAX_PARAMS);
        let gc = (goal_count as usize).min(MAX_GOALS);
        let mut params = [0.0f32; MAX_PARAMS];
        let mut goals = [Goal::OFF; MAX_GOALS];
        for (i, p) in params.iter_mut().enumerate() {
            *p = if i < pc {
                // SAFETY: host block of `param_count` f32 (unaligned reads) (test: abi_roundtrip)
                unsafe { core::ptr::read_unaligned((params_ptr as usize + i * 4) as *const f32) }
            } else {
                g.defaults.get(i).copied().unwrap_or(0.0)
            };
        }
        for (i, goal) in goals.iter_mut().enumerate().take(gc) {
            let at = goals_ptr as usize + i * 32;
            // SAFETY: host block of `goal_count` 32-byte records (test: abi_roundtrip)
            let rd = |k: usize| unsafe { core::ptr::read_unaligned((at + k * 4) as *const f32) };
            *goal = Goal {
                weight: rd(0),
                flags: rd(1).to_bits(),
                pos: [rd(2), rd(3), rd(4)],
                pole: [rd(5), rd(6), rd(7)],
            };
        }
        match instance.evaluate(g, &m.arm, &m.clips, &params, &goals, dt) {
            Ok(()) => m.arm.len() as i32,
            Err(e) => {
                let msg = format!("evaluate: {e}");
                fail(s, msg)
            }
        }
    })
}

/// Sets the bone IK goal `slot` of `inst` is expressed in (its position, pole and rotation local to that bone as posed when
/// the pass runs: a support hand on a prop carried by the other hand). `bone` < 0 clears it. Kept until changed.
#[unsafe(no_mangle)]
pub extern "C" fn ae_goal_space(inst: u32, slot: u32, bone: i32) -> i32 {
    with(|s| {
        let idx = (inst as usize).wrapping_sub(1);
        let Some(Some((_, instance))) = s.instances.get_mut(idx) else {
            return fail(s, "unknown instance".into());
        };
        if slot as usize >= MAX_GOALS {
            return fail(s, format!("/goals/{slot}: at most {MAX_GOALS} goals (the anim graph goal limit)"));
        }
        instance.set_goal_space(slot as usize, (bone >= 0).then_some(bone as usize));
        0
    })
}

/// Sets the aim axis of IK goal `slot` of `inst` (local frame of the aim pass's bone): an aim pass on that goal points it at
/// the goal instead of its chain's axis (a weapon's barrel in the hand frame). A zero axis clears it. Kept until changed.
#[unsafe(no_mangle)]
pub extern "C" fn ae_goal_axis(inst: u32, slot: u32, x: f32, y: f32, z: f32) -> i32 {
    with(|s| {
        let idx = (inst as usize).wrapping_sub(1);
        let Some(Some((_, instance))) = s.instances.get_mut(idx) else {
            return fail(s, "unknown instance".into());
        };
        if slot as usize >= MAX_GOALS {
            return fail(s, format!("/goals/{slot}: at most {MAX_GOALS} goals (the anim graph goal limit)"));
        }
        instance.set_goal_axis(slot as usize, Some([x, y, z]));
        0
    })
}

/// Sets the model-space rotation (x y z w) of IK goal `slot` of `inst`: each two-bone pass on that goal then also turns its
/// tip bone (the hand) to it, blended by the pass weight. A zero quaternion clears it. Kept until changed (not part of the
/// per-frame goal records, so the record layout and `ae_abi` stay 1; glue built before this export simply never calls it).
#[unsafe(no_mangle)]
pub extern "C" fn ae_goal_rotation(inst: u32, slot: u32, x: f32, y: f32, z: f32, w: f32) -> i32 {
    with(|s| {
        let idx = (inst as usize).wrapping_sub(1);
        let Some(Some((_, instance))) = s.instances.get_mut(idx) else {
            return fail(s, "unknown instance".into());
        };
        if slot as usize >= MAX_GOALS {
            return fail(s, format!("/goals/{slot}: at most {MAX_GOALS} goals (the anim graph goal limit)"));
        }
        let clear = x == 0.0 && y == 0.0 && z == 0.0 && w == 0.0;
        instance.set_goal_rotation(slot as usize, if clear { None } else { Some([x, y, z, w]) });
        0
    })
}

/// Address of the skin matrices (16 column-major f32 per bone) of the last evaluation of `inst`; 0 for an unknown instance.
#[unsafe(no_mangle)]
pub extern "C" fn ae_skin_ptr(inst: u32) -> u32 {
    with(|s| match s.instances.get((inst as usize).wrapping_sub(1)) {
        Some(Some((_, i))) => i.skin().as_ptr() as usize as u32,
        _ => 0,
    })
}

/// Address of the model matrices of the last evaluation (for attachments).
#[unsafe(no_mangle)]
pub extern "C" fn ae_model_matrices_ptr(inst: u32) -> u32 {
    with(|s| match s.instances.get((inst as usize).wrapping_sub(1)) {
        Some(Some((_, i))) => i.model().as_ptr() as usize as u32,
        _ => 0,
    })
}

/// Index of a bone by name, or -1.
#[unsafe(no_mangle)]
pub extern "C" fn ae_bone_index(model: u32, ptr: u32, len: u32) -> i32 {
    // SAFETY: host block (test: abi_roundtrip)
    let t = unsafe { text(ptr, len) };
    with(|s| match s.models.get((model as usize).wrapping_sub(1)) {
        Some(Some(m)) => m.arm.find(t).map_or(-1, |i| i as i32),
        _ => -1,
    })
}

/// Parameter slot of a name in the graph, or -1.
#[unsafe(no_mangle)]
pub extern "C" fn ae_param_index(model: u32, ptr: u32, len: u32) -> i32 {
    // SAFETY: host block (test: abi_roundtrip)
    let t = unsafe { text(ptr, len) };
    with(|s| match s.models.get((model as usize).wrapping_sub(1)) {
        Some(Some(Model { graph: Some(g), .. })) => g
            .params
            .iter()
            .position(|p| p == t)
            .map_or(-1, |i| i as i32),
        _ => -1,
    })
}

/// Goal slot of a name in the graph, or -1.
#[unsafe(no_mangle)]
pub extern "C" fn ae_goal_index(model: u32, ptr: u32, len: u32) -> i32 {
    // SAFETY: host block (test: abi_roundtrip)
    let t = unsafe { text(ptr, len) };
    with(|s| match s.models.get((model as usize).wrapping_sub(1)) {
        Some(Some(Model { graph: Some(g), .. })) => {
            g.goals.iter().position(|p| p == t).map_or(-1, |i| i as i32)
        }
        _ => -1,
    })
}

/// The float count of the evaluator state of `inst` (layer clocks, fade weights, state machines: `Instance::save_state`),
/// or a negative status. Glue built before this export never calls it (`ae_abi` stays 1).
#[unsafe(no_mangle)]
pub extern "C" fn ae_state_len(inst: u32) -> i32 {
    with(|s| match s.instances.get((inst as usize).wrapping_sub(1)) {
        Some(Some((_, i))) => i.state_len() as i32,
        _ => fail(s, "unknown instance".into()),
    })
}

/// Writes the evaluator state of `inst` to `ptr` (`cap` f32); returns the float count or a negative status (snapshot for
/// a rollback or a save: restore it with `ae_state_load`).
#[unsafe(no_mangle)]
pub extern "C" fn ae_state_save(inst: u32, ptr: u32, cap: u32) -> i32 {
    with(|s| {
        let Some(Some((_, i))) = s.instances.get((inst as usize).wrapping_sub(1)) else {
            return fail(s, "unknown instance".into());
        };
        let n = i.state_len();
        if (cap as usize) < n {
            return fail(s, format!("state: {n} floats, the block holds {cap}"));
        }
        let mut tmp = [0.0f32; 2 + STATE_FLOATS_PER_LAYER * MAX_LAYERS];
        let n = i.save_state(&mut tmp);
        for (k, v) in tmp[..n].iter().enumerate() {
            // SAFETY: host block of `cap` >= n f32 (unaligned writes) (test: abi_roundtrip, test/abi.test.mjs)
            unsafe { core::ptr::write_unaligned((ptr as usize + k * 4) as *mut f32, *v) };
        }
        n as i32
    })
}

/// Restores a state written by `ae_state_save` for an instance of the same graph (`len` f32 at `ptr`); 0 or a negative
/// status (nothing changes on error).
#[unsafe(no_mangle)]
pub extern "C" fn ae_state_load(inst: u32, ptr: u32, len: u32) -> i32 {
    with(|s| {
        let idx = (inst as usize).wrapping_sub(1);
        let Some(Some((_, i))) = s.instances.get_mut(idx) else {
            return fail(s, "unknown instance".into());
        };
        let mut tmp = [0.0f32; 2 + STATE_FLOATS_PER_LAYER * MAX_LAYERS];
        if len as usize > tmp.len() {
            return fail(s, format!("state: {len} floats, at most {}", tmp.len()));
        }
        for (k, v) in tmp[..len as usize].iter_mut().enumerate() {
            // SAFETY: host block of `len` f32 (unaligned reads) (test: abi_roundtrip, test/abi.test.mjs)
            *v = unsafe { core::ptr::read_unaligned((ptr as usize + k * 4) as *const f32) };
        }
        match i.load_state(&tmp[..len as usize]) {
            Ok(()) => 0,
            Err(e) => fail(s, e),
        }
    })
}
