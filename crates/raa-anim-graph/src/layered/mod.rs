//! The layered evaluator: one allocation-free, parameter-driven pose pipeline for presentation.
//!
//! Per instance and frame: the rig rest pose, then the layers in order (each `override` with a per-bone weight
//! `layer weight * mask[bone]`, or `additive`: the delta from the first frame of its source), then the IK passes
//! (two-bone, aim chain; `raa-ik`), then the twist chains (swing-twist distribution onto twist bones, no trig), then
//! the skin matrices (`model * inverse bind`, column-major, the `raa-anim`
//! layout). Nothing allocates in [`Instance::evaluate`]: every buffer is sized by [`Instance::new`].
//!
//! Documents (one set, the names the game files already use):
//! * `etcito.anim-rig` v1, the half that knows the skeleton: named masks (per-bone weights, subtree, feather) and
//!   named chains (`twoBone`, `aim`, and `twist`: the procedural twist-bone distribution): [`Profile`].
//! * `etcito.anim-graph` v1 and v2, the half that knows the animation: params, goals, layers, ik passes, by name:
//!   [`Graph`]. Version 2 adds the `blend2d` and `states` (state machine) layer sources; version 1 files load unchanged.
//! * `etcito.anim-skeleton` v1 and `etcito.anim-clip` v1: native skeleton and clip documents, no bone cap beyond
//!   [`raa_anim::MAX_BONES`] (`raa.rig` / `raa.clip` documents work too: [`Armature::from_raa`], [`BakedClip::bake`]).
//!
//! Determinism: this module is presentation. Layer composition, additive deltas, masks and forward kinematics use
//! only IEEE-754 `+ - * /` and `sqrt` in a fixed order (no trig, no fused multiply-add, no unordered collection), so
//! the same inputs give the same bits on every IEEE platform. The IK passes use platform `sin/cos/acos/atan2`
//! (`raa-ik`), so a pose with an active aim pass is reproducible per build but not bit-identical across platforms.
//! The S19 simulation tick ([`crate::GraphRuntime::step`]) is separate, never calls this module and stays
//! deterministic; a game's simulation must never read these poses.

mod clip;
mod doc;
mod eval;
mod qm;
mod twist;

pub use clip::{BakedClip, CLIP_FORMAT, SKELETON_FORMAT, TICK_HZ, native_clip, native_skeleton};
pub use doc::{
    Blend2D, CmpOp, Condition, FORMAT, Graph, IkKind, IkPass, Layer, MAX_AIM_BONES, MAX_BLEND_POINTS,
    MAX_CONDITIONS, MAX_GOALS, MAX_IK, MAX_LAYERS, MAX_PARAMS, MAX_STATES, MAX_TRANSITIONS, Machine,
    PROFILE_FORMAT, PROFILE_VERSION, Profile, Source, State, Timing, Transition, TwistBone, TwistChain,
    TwistDriver, VERSION, Val,
};
pub use eval::{
    GOAL_DIRECTION, GOAL_HAS_POLE, GOAL_POLE_MODEL, Goal, Instance, MachineState, STATE_FLOATS_PER_LAYER,
    STATE_LAYOUT,
};
pub use raa_anim::LocalPose as Trs;
pub use raa_ik::AimBone;

use raa_anim::{AnimError, Bone, LocalPose, RestTransform, Rig};

/// A skeleton ready to evaluate: the `raa-anim` rig (with its cached inverse binds) and its rest pose in `f32`.
#[derive(Debug, Clone)]
pub struct Armature {
    pub rig: Rig,
    pub rest: Vec<LocalPose>,
}

impl Armature {
    /// From a loaded `raa.rig` document rig.
    pub fn from_raa(rig: Rig) -> Result<Armature, AnimError> {
        let rest = rig.local_rest_pose()?;
        Ok(Armature { rig, rest })
    }

    /// From parts: names, parent indices (a parent precedes its child) and the rest pose.
    pub fn new(
        names: Vec<String>,
        parent: Vec<Option<usize>>,
        rest: Vec<LocalPose>,
    ) -> Result<Armature, String> {
        let n = names.len();
        if parent.len() != n || rest.len() != n {
            return Err("rig: names, parent and rest differ in length".into());
        }
        if n > raa_anim::MAX_BONES {
            return Err(format!("rig: {n} bones, at most {}", raa_anim::MAX_BONES));
        }
        let mut bones = Vec::with_capacity(n);
        for i in 0..n {
            if parent[i].is_some_and(|p| p >= i) {
                return Err(format!(
                    "rig: bone {i} ('{}') has its parent after it",
                    names[i]
                ));
            }
            let r = rest[i];
            bones.push(Bone {
                name: names[i].clone(),
                parent: parent[i],
                rest: RestTransform {
                    t: r.t.map(Into::into),
                    r: r.r.map(Into::into),
                    s: r.s.map(Into::into),
                },
                jiggle: None,
            });
        }
        let mut rig = Rig {
            name: String::new(),
            bones,
            roles: Default::default(),
            ik_chains: Vec::new(),
            limits: Vec::new(),
            attach: Default::default(),
            parent_bone: None,
            retarget_rest: Vec::new(),
            inverse_binds: Vec::new(),
        };
        rig.inverse_binds = rig.inverse_bind_matrices().map_err(|e| e.to_string())?;
        Ok(Armature { rig, rest })
    }

    pub fn len(&self) -> usize {
        self.rig.bones.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rig.bones.is_empty()
    }

    pub fn find(&self, name: &str) -> Option<usize> {
        self.rig.bones.iter().position(|b| b.name == name)
    }

    /// Depth of `bone` below `ancestor` (0 for the bone itself), or `None` when it is not a descendant.
    pub fn depth_below(&self, bone: usize, ancestor: usize) -> Option<u32> {
        let mut depth = 0;
        let mut cur = Some(bone);
        while let Some(b) = cur {
            if b == ancestor {
                return Some(depth);
            }
            depth += 1;
            cur = self.rig.bones[b].parent;
        }
        None
    }
}
