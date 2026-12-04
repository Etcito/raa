# The layered animation evaluator

Module `raa_anim_graph::layered` (crate `raa-anim-graph`), solvers in `raa-ik`, raw C-ABI brick `bricks/anim`
(crate `raa-anim-brick`, staged as `raa-anim.wasm`). It is the single animation-graph and IK implementation of the
Etcito stack: the engine (`@etcito/game-engine/anim`), the modeler and the games drive it; none has a second
evaluator. The S19 state-machine graph (`GraphRuntime::step`, deterministic ticks, snapshots, rollback) is unchanged;
this page describes the parameter-driven presentation pipeline next to it.

## What it computes

Per instance and frame, with no allocation (`tests/layered_alloc.rs` counts zero allocations over repeated frames of
a 342-bone character with blend, masked and additive layers, two two-bone passes, an aim chain and two twist chains):

1. the rig rest pose;
2. the layers in order. `override`: per-bone weight `layer weight * mask[bone]` (translation and scale lerp, rotation
   shortest-path nlerp). `additive`: the delta from the first frame of the source, same per-bone weight. Sources:
   `rest`, `clip`, `blend1d`, `pose` (a clip frozen at a value), and in graph version 2 `blend2d` and `states` (a
   state machine; below, "Version 2");
3. the IK passes in order (`raa_ik`, written once against `PoseAccess`): two-bone with a pole point
   (`solve_two_bone`; the S20 `two_bone` entry point is the same core plus S16 limits) and an aim chain with
   per-bone weights and angle limits (`aim_chain`). Forward kinematics is lazy (stale flags, ancestor-path recompute
   on read, one flush);
4. the twist chains of the graph (below, "Twist chains"): the procedural distribution of a limb's twist onto its
   twist bones, on the final pose of the layers and IK;
5. the skin matrices `model * inverse bind` (column-major `[f32; 16]`) and the model matrices.

Kept from raa unchanged: the S19 state machines and 2D blend spaces of the deterministic tick (the layered `blend2d`
reuses the S19 load-time Delaunay triangulation, `crate::triangulate`; the layered `states` is its own presentation
machine, below), CCD, FABRIK, look-at, hand reach, foot placement
(S20 `IkPose`). `Rig` now caches its inverse binds (`refresh_inverse_binds()` after editing `bones`), so `pose` no
longer recomputes them per solve.

## Documents (one set, the names existing files already carry)

| Format | Meaning |
|---|---|
| `raa.rig` v1, `raa.clip` v2 / v3 | the modeler's rig and clip documents (S16/S17), baked to dense 30 Hz ticks at load; v3 = v2 + the optional shared-clip blocks `retarget` and `meta` (below) |
| `etcito.anim-skeleton` v1, `etcito.anim-clip` v1 | native skeleton and clip, any bone names, up to `MAX_BONES` bones |
| `etcito.anim-rig` v1 (`Profile`) | named masks (per-bone weights, `base`, `subtree`, `feather`) and named chains (`twoBone`, `aim` with `aimBone`, `axis`, per-bone `weight` and `limitDeg`, `twist` with `source`, `end`, `driver`, per-bone `weight`) |
| `etcito.anim-graph` v1 / v2 (`Graph`) | `params` (64), `goals` (8), `masks`, `layers` (16), `ik` (16), optional `twists`; refers to masks and chains by name. v2 adds the `blend2d` and `states` sources; v1 files load and evaluate unchanged (bit-identical, `tests/layered_v2.rs`) |

The `etcito.*` names are kept because the files exist in the games (`data/anim/*.anim-rig.json`, `*.anim.json`) and in
the engine's presentation-lane docs; renaming would break them, and `raa.animgraph` already names the S19 document,
so a second `raa.*` graph name would be ambiguous. Loaders refuse any other `format`/`version` (graph: 1 or 2,
`/version: expected 1 to 2`; rig profile: `/version: expected 1`); every refusal starts with a JSON pointer. A version 1
graph that names `blend2d` or `states` is refused at that `kind` (`'states' needs version 2 (the file says 1)`): a writer
emits version 2 only when it uses them, so an older brick refuses a file it cannot evaluate at `/version` instead of
misreading it.

Coordinates: metres, quaternions `[x, y, z, w]`, right-handed, column-major matrices. Goals (`weight`, `flags`
`GOAL_DIRECTION` = 1 / `GOAL_HAS_POLE` = 2, `pos`, `pole`) are in model space.

## Layer timing, cross-fades and point facing

```json
{ "name": "loco", "source": { "kind": "blend1d", "param": "speed", "points": [ { "at": 0, "clip": "idle" },
    { "at": 1.6, "clip": "walk" }, { "at": 4.9, "clip": "run" } ] }, "timing": { "param": "speed", "unit": "stride" }, "fade": 0.25 },
{ "name": "cover", "weight": { "param": "posture_w" }, "fade": 0.2, "loop": false, "timing": { "param": "pt" },
  "source": { "kind": "blend1d", "param": "posture", "points": [ { "at": 1, "clip": "cover_enter", "yaw": 180 },
    { "at": 2, "clip": "cover_hug_high" } ] } }
```

* `timing` (optional; absent = the instance clock at rate 1): `{ "rate": r }` = the clock times `r`; `{ "param": p }` with
  `unit` `phase` (default; the parameter is the phase 0..1), `seconds` (the parameter is the time in the clip) or `stride`:
  the parameter is a ground speed in m/s and the phase advances `speed / stride` per second, `stride` being the clips'
  own (`meta.stride` times the retarget scale, blended with the clips' weights). The feet keep their ground speed at any
  blend, the game never computes a cadence. A clip without a stride runs on the clock.
* `fade` (optional seconds, 0 to 10, default 0 = none): the layer's effective weight moves toward the written weight at
  `1 / fade` per second; when the sampled clip set changes and has no clip in common with the previous one (a posture
  switch), the layer cross-fades from its frozen previous pose; a layer whose weight drops to 0 fades out on its last
  pose. The game writes the target weights and postures as steps; the graph smooths them.
* Point `yaw` in a `blend1d` (optional degrees, a multiple of 90 from -270 to 270): the sample of that point's clip is
  turned about +Y by that angle at its root bones (bones without a parent; exact quarter-turn quaternions, translation
  turned too), before blending. A clip authored facing another way (toward a wall, backward) joins a blend facing the
  graph's forward, without re-baking it.

Refusals: `/layers/i/timing/unit: expected phase, seconds or stride`, `/layers/i/fade: expected 0 to 10 seconds`,
`/layers/i/source/points/j/yaw: expected a multiple of 90 degrees (-270 to 270)`. Tests: `tests/layered_fade.rs`.

## Twist chains (`twist`, procedural twist bones)

A rig profile chain of kind `twist` spreads the twist of a limb segment over helper bones (Unreal's mannequin
`*_twist_01/02` bones, any names): the twist bones are children of `source` lying along the segment `source -> end`.

```json
{ "name": "forearmTwistL", "kind": "twist", "source": "lowerarm_l", "end": "hand_l",
  "bones": [ { "bone": "lowerarm_twist_01_l", "weight": 0.33 }, { "bone": "lowerarm_twist_02_l", "weight": 0.66 } ] },
{ "name": "upperarmTwistL", "kind": "twist", "source": "upperarm_l", "end": "lowerarm_l", "driver": "source",
  "bones": [ { "bone": "upperarm_twist_01_l", "weight": 0.66 }, { "bone": "upperarm_twist_02_l", "weight": 0.33 } ] }
```

(The example assumes `*_twist_01` is the bone nearer the source joint; a profile sets each weight from where the bone
lies on the segment in its rig, never from its name.)

* Axis `a`: the unit direction of the end bone's REST local translation, in the source's local frame (the segment
  direction, computed from the rig rest pose at load, never from names).
* Driver rotation `d`, a local rotation minus its rest:
  * `driver: "end"` (default; forearm type): `d = q_end * conj(rest_end)`, the end bone's local rotation relative to
    the source, in the source frame. The twist bones turn WITH the end: weight = the share of the end's twist the bone
    carries (0 = none, 1 = all), so bones nearer the end get larger weights.
  * `driver: "source"` (upper-arm type): `d = conj(rest_source) * q_source`, the source's local rotation relative to
    ITS parent, in the source's rest frame. The twist bones are children of the twisting source, so they inherit all of
    it; each turns BACK by its share: weight = the share of the source's twist the bone cancels (net twist relative to
    the source's parent `(1 - weight) * theta`), so bones nearer the source's own joint (the shoulder) get larger
    weights and the weights decrease toward the end.
* Swing-twist decomposition `d = swing * twist` about `a`: `twist = normalize([a * dot(d.xyz, a), d.w])`, the
  standard projection (identity when that projection vanishes: a 180 degree pure swing has no defined twist). `theta`,
  the twist angle, is in (-180, 180] degrees.
* Twist bone `i`: `local_i.r = R(a, k * weight_i * theta) * rest_i.r` with `k = +1` (`end`) or `-1` (`source`). The
  rotation is composed in the source frame onto the bone's REST local rotation (what the layers wrote to that rotation is
  replaced); its translation and scale stay as the layers made them. Bones not listed are untouched.

Order: after all layers and all IK passes (the final pose), before the forward kinematics flush and the skin palette.
Graph field `twists` (optional): absent, `null` or `true` = every `twist` chain of the profile runs, in profile order;
`false` = none; a list of names = those twist chains, in list order. A graph without a profile runs none, and a profile
without `twist` chains adds nothing, so graphs and profiles written before twist chains behave exactly as before. A
twist chain is not an IK chain: an `ik` pass naming one, or `twists` naming a `twoBone`/`aim` chain, is refused.

Load refusals (JSON pointer first): a bone absent from the rig (`/chains/3/bones/1/bone: no bone 'x' in the rig`, same
for `source`/`end`), `end` not a child of `source`, a twist bone that is not a child of `source`, is `source`/`end` or
is listed twice, a weight outside 0..1, 0 or more than 8 bones (`MAX_AIM_BONES`), an unknown `driver`, a zero rest
segment, a chain name used twice, more than 16 twist chains (`MAX_IK`).

Determinism: no trig. The twist is the unit complex `z = (cos(theta/2), sin(theta/2))` (sign so that cos >= 0);
`z^w` is the product of its binary square roots `sqrt(z) = normalize(1 + z)` over the 24 bits of `w` (exact binary
expansion of the f32 weight, angle error below 1e-5 rad). Only `+ - * /` and `sqrt` in a fixed order, so a twist step
keeps the layered guarantee (equal bits on every IEEE platform). Module `src/layered/twist.rs`, tests
`tests/layered_twist.rs` (a 90 degree hand roll gives 30/60 with weights 1/3, 2/3; swing leaves the twist bones at rest;
identity; source driver; after IK; determinism; refusals).

## Shared clips (`raa.clip` v3, load-time retarget)

A shared clip is one file per animation, authored once for a skeleton (the clip's `rig`, e.g. `humanoid`) and bound
to every character on it; the characters share bone names and local rest rotations and differ only in joint
positions. `raa_anim::Clip::load(text, rig)` (crate `raa-anim`, module `retarget`, the single implementation; the
brick's `ae_model_clip` and raa-anim-js `loadClip` go through it) retargets the prepared runtime keys to `rig`; the
stored source keys and canonical writing are unchanged.

```json
"version": 3,
"retarget": { "mode": "skeleton", "refRig": "mannequin", "pelvis": "pelvis", "refPelvisHeight": 0.921,
              "refPelvisRest": [0, -0.0011, 0.9207], "refBones": { "ik_foot_l": [0, 0.2, 0] } },
"meta": { "stride": 1.42, "speed": 1.6 }
```

`mode` is `skeleton` (required); `refRig` (informational) and `pelvis` (default `pelvis`) are optional strings;
`refPelvisHeight` (> 0, metres) is the model-space rest height (Y) of the pelvis on the reference character;
`refPelvisRest` (optional, 3 numbers) is the reference rest LOCAL translation of the pelvis, in the frame of its track
values (the pelvis bone's parent frame);
`refBones` (optional, bone names of the rig) holds the reference rest local translations of the extra bones whose
translation the clip animates (IK helpers). `meta.stride` (metres per cycle) and `meta.speed` (m/s), both optional and
>= 0, are measured at the reference scale. Load-time rule (Unreal's `skeleton` translation mode):

* `s = H_rig / refPelvisHeight`, `H_rig` = model-space Y of the pelvis bone in the rig's rest pose;
* translation track of a `refBones` bone: values and BEZIER handle offsets times `|rest_rig(bone).t| / |refBones[bone]|`
  (`s` when either length is below 1e-6);
* translation track of the pelvis bone: with `refPelvisRest`, `t = rest_rig(pelvis).t + s * (v - refPelvisRest)` (the
  character keeps its own rest pelvis offset, only the motion scales; handle offsets times `s`); without it `t = s * v`;
* translation track of the rig root: times `s`;
* translation track of any other bone: ignored, the bone keeps the rig's rest translation (its own bone length);
* rotation tracks of a bone with `retargetRest` (the rig's bone keeps the shared skeleton's local rest rotation there
  because its own rest was fitted to the character's mesh): `v' = rest.r * inverse(retargetRest) * v` (and the same left
  factor on the BEZIER handle offsets), so the bone turns from its own rest by the clip's rotation relative to the shared
  rest; every other rotation and scale track: untouched.

## Version 2: 2D blends and state machines

```json
{ "name": "move", "timing": { "param": "speed", "unit": "stride" },
  "source": { "kind": "blend2d", "x": "moveX", "y": "moveY", "points": [
    { "at": [0, 0], "clip": "idle" }, { "at": [0, 1.6], "clip": "walk_f" }, { "at": [1.4, 0], "clip": "walk_r" },
    { "at": [-1.4, 0], "clip": "walk_r", "yaw": 180 }, { "at": [0, -1.2], "clip": "walk_b" } ] } },
{ "name": "body", "source": { "kind": "states", "initial": "idle",
  "states": [
    { "name": "idle", "motion": { "kind": "clip", "clip": "idle" } },
    { "name": "move", "motion": { "kind": "blend1d", "param": "speed", "points": [ { "at": 1.6, "clip": "walk" }, { "at": 4.9, "clip": "run" } ] } },
    { "name": "hit", "motion": { "kind": "clip", "clip": "hit" }, "loop": false, "rate": 1.2 } ],
  "transitions": [
    { "from": "*", "to": "hit", "when": [ { "param": "hit", "op": ">", "value": 0.5 } ], "duration": 0.05 },
    { "from": "idle", "to": "move", "when": [ { "param": "speed", "op": ">", "value": 0.2 } ], "duration": 0.25 },
    { "from": "move", "to": "idle", "when": [ { "param": "speed", "op": "<=", "value": 0.2 } ], "duration": 0.3 },
    { "from": "hit", "to": "idle", "exit": 1, "duration": 0.2 } ] } }
```

**`blend2d`** (3 to 16 points `{ at: [x, y], clip, yaw? }`, parameters `x` and `y`). Weights: barycentric in the
triangle of a load-time Delaunay triangulation that contains `(x, y)`; outside the hull, the projection onto the nearest
hull edge (two points); on a point, that point alone. Chosen over gradient-band interpolation because it samples at
most three clips per frame whatever the point count (gradient-band weighs every point: up to 16 clip samples per
frame), is exact on every point and continuous everywhere, and reuses the S19 triangulation that is already
deterministic (source-ordered candidates and f32 predicates, so equal points give equal triangles on every
platform). Its known weakness is direction spaces (velocity in polar form), where gradient-band polar weights avoid
the triangulation's creases; place points on rings (the example) to keep triangles small. The triangulation refuses
fewer than three points, duplicates and collinear sets (`/layers/i/source/points: 2D points must span an area`).
Sync: every point plays at the layer's one phase; the cycle duration and the stride are the weighted sums of the
points' (a stride of 0 at any weighted point: the clock), exactly like `blend1d`. Point `yaw` as in `blend1d`.

**`states`** (1 to 16 states, up to 32 transitions, up to 4 conditions each). A state is `{ name, motion, loop?, rate? }`:
`motion` is any source but `states` (`rest`, `clip`, `pose`, `blend1d`, `blend2d`), `loop` defaults to true (a one-shot
state ends at phase 1 and holds), `rate` multiplies the layer's clock (or stride advance). The layer's `timing` drives
the active state; each state keeps its own phase. A transition is `{ from?, to, when?, exit?, duration?, sync? }`:
`from` a state name, or `"*"` / absent = any state but `to`; `when` = conditions `{ param, op, value }` with `op` one of
`> >= < <= == !=`, all must hold (none = always); `exit` (0..1, default 0) = the active state's phase at or beyond
which it may fire (`exit: 1` on a one-shot = at its end); `duration` (0..10 s, default 0.2) = the cross-fade (0 = a
cut); `sync` (default false) = the new state starts at the active state's phase instead of 0.

Per frame, whatever the layer's weight: the active state's clock advances (and the fading-out state's), a finished fade
drops the fading-out state, then the transitions are tested in document order and the first that holds fires (at most
one per frame). The fade weight of the new state is `elapsed / duration` (linear), the pose `nlerp(previous, current)`
per bone with both states playing. A transition during a fade replaces the fading-out state by the state that was
active (the older one is dropped). The layer's own `fade` still smooths its weight; a machine never starts the layer's
clip-change cross-fade (its own transitions do that). Refusals keep the pointer: `/layers/i/source/transitions/j/to: no
state 'walk'`, `.../states/j/name: duplicate or empty state name`, `.../when/k/op`, `.../exit`, `.../duration`, a
transition to the state it leaves, a nested `states` (`.../motion/kind: a state's motion cannot be another state
machine`), `.../initial: no state 'x'`.

**Instance state (snapshot, restore, rollback).** Everything an evaluation carries to the next lives in `Instance` as
plain numbers: per layer the clock phase, the fade weight and, for a `states` layer, a `MachineState` (current state,
the state fading out, both phases, fade elapsed and duration). `Instance::save_state(&mut [f32])` writes it
(`state_len()` = 2 + 8 per layer: layout tag 1, layer count, then per layer phase, fade weight, current, previous (-1
none), current phase, previous phase, elapsed, duration; -1 / 0 for a layer that is not a machine) and
`load_state(&[f32])` restores it on an instance of the same graph, validating everything first (nothing changes on
`Err`). Restoring and replaying the same inputs gives the same bits (`tests/layered_v2.rs`), and neither call
allocates (`tests/layered_alloc.rs`). Not saved: the pose buffers and the frozen pose of a `fade` layer's in-progress
clip-change cross-fade (a restored instance resumes with it settled); goal spaces, axes and rotations are host inputs.
`Instance::machine_state(layer)` reads a machine. Brick: `ae_state_len(inst)`, `ae_state_save(inst, ptr, cap)`,
`ae_state_load(inst, ptr, len)`; engine glue `AnimInstance.saveState()` / `loadState()` / `animMachineState()`.

Determinism: the machine uses comparisons and `+ - * /` in a fixed order; the 2D weights use the same f32 predicates
as S19. Tests: `tests/layered_v2.rs` (version handling, barycentric and hull weights, phase sync, refusals, transitions,
fades, one-shot exit, any-state priority, sync, save/load replay), `tests/layered_alloc.rs` (no allocation).

`Clip::retarget_scale` is `s` (1 without `retarget`); `Clip::stride()` / `speed()` are `meta * s`; `BakedClip::scale`
and the brick's `ae_clip_scale(model, clip)` (-1 for an unknown id) report it to hosts. Refusals: `clip.retarget`
(mode, non-positive height, pelvis bone absent from the rig, negative meta), `clip.bone_unknown` (`refBones`),
`clip.schema` (unknown fields; `retarget`/`meta` in a v2 document). Test: `crates/raa-anim/tests/retarget.rs`,
`crates/raa-anim-graph/tests/layered_docs.rs` (one clip, two rigs: feet scale, rotations identical).

## Limits and cost

| Limit | Value |
|---|---|
| bones per rig (`MAX_BONES`) | 1024 (was 256) |
| tracks per clip | 3072 = 3 x bones (was 256) |
| joints per skin pose (`raa_skin::MAX_JOINTS`) | 1024; GPU palette dynamic |
| graph mask bones | 1024 |
| layered params / goals / layers / ik / aim bones / blend1d and blend2d points | 64 / 8 / 16 / 16 / 8 / 16 |
| states / transitions per machine / conditions per transition | 16 / 32 / 4 |
| twist chains per profile or graph / bones per twist chain | 16 (`MAX_IK`) / 8 (`MAX_AIM_BONES`) |

Memory at the cap: cached inverse binds 64 KiB per rig, skin palette 64 KiB per posed instance (342 joints: 21.4 KiB
each); a baked layered clip costs 40 bytes x bones x (ticks + 1).

## Determinism

The layered module is presentation. Layers, masks, additive deltas, twist chains and forward kinematics use only IEEE
`+ - * /` and `sqrt` in fixed order: equal inputs give equal bits on every IEEE platform. The IK passes use platform trig: a pose
with an active IK pass is reproducible per build, not bit-identical across platforms. The S19 tick never calls this
module. A game's simulation must never read these poses. `scripts/check-det.sh` scans `src/layered/` (no trig, no f64 outside the JSON
version compare in `doc.rs`, no unordered collections); the IK trig is in `raa-ik`, outside that guard, and only
`tests/layered*.rs` are skipped.

## Brick

`bash scripts/build-anim-brick.sh [--out dir]` builds `bricks/anim` (standalone, offline) to `raa-anim.wasm` and checks
the ABI: no import, exactly the 25 `ae_*` functions of `bricks/anim/src/abi.rs` plus `memory` (`ae_abi` stays 1: the
goal and state exports are optional for the glue, which checks their presence).

After a change to raa-anim (layered evaluator, twist chains, retarget) the engine's copies of `raa-anim.wasm` are stale until
refreshed: they are gitignored build outputs, never committed. The copies are `packages/game-engine/wasm/raa-anim.wasm` and
`dist/bricks/game-engine/wasm/raa-anim.wasm` in etcito-game-engine, and `node_modules/@etcito/game-engine/wasm/raa-anim.wasm`
in sdfm (a link to the staged package). Refresh with `bash scripts/build-bricks.sh` in etcito-game-engine (its animation step
runs this repository's `scripts/build-anim-brick.sh --out packages/game-engine/wasm` and stages `dist/bricks/`), or build the
brick alone into any directory with `bash scripts/build-anim-brick.sh --out <dir>`; then reload the game or editor page.

## Benchmark and pose check

`cargo run --release --example bench` in `bricks/anim`: 24 characters of the 342-joint MetaHuman skeleton.
`--example pose_check` checks aim, look and reach errors on a game asset.
