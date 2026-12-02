# The layered animation evaluator

Module `raa_anim_graph::layered` (crate `raa-anim-graph`), solvers in `raa-ik`, raw C-ABI brick `bricks/anim`
(crate `raa-anim-brick`, staged as `raa-anim.wasm`). It is the single animation-graph and IK implementation of the
Etcito stack: the engine (`@etcito/game-engine/anim`), the modeler and the games drive it; none has a second
evaluator. The S19 state-machine graph (`GraphRuntime::step`, deterministic ticks, snapshots, rollback) is unchanged;
this page describes the parameter-driven presentation pipeline next to it.

## What it computes

Per instance and frame, with no allocation (`tests/layered_alloc.rs` counts zero allocations over repeated frames of
a 342-bone character with blend, masked and additive layers, two two-bone passes and an aim chain):

1. the rig rest pose;
2. the layers in order. `override`: per-bone weight `layer weight * mask[bone]` (translation and scale lerp, rotation
   shortest-path nlerp). `additive`: the delta from the first frame of the source, same per-bone weight. Sources:
   `rest`, `clip`, `blend1d` and `pose` (a clip frozen at a value);
3. the IK passes in order (`raa_ik`, written once against `PoseAccess`): two-bone with a pole point
   (`solve_two_bone`; the S20 `two_bone` entry point is the same core plus S16 limits) and an aim chain with
   per-bone weights and angle limits (`aim_chain`). Forward kinematics is lazy (stale flags, ancestor-path recompute
   on read, one flush);
4. the skin matrices `model * inverse bind` (column-major `[f32; 16]`) and the model matrices.

Kept from raa unchanged: state machines and 2D blend spaces (S19), CCD, FABRIK, look-at, hand reach, foot placement
(S20 `IkPose`). `Rig` now caches its inverse binds (`refresh_inverse_binds()` after editing `bones`), so `pose` no
longer recomputes them per solve.

## Documents (one set, the names existing files already carry)

| Format | Meaning |
|---|---|
| `raa.rig` v1, `raa.clip` v2 | the modeler's rig and clip documents (S16/S17), baked to dense 30 Hz ticks at load |
| `etcito.anim-skeleton` v1, `etcito.anim-clip` v1 | native skeleton and clip, any bone names, up to `MAX_BONES` bones |
| `etcito.anim-rig` v1 (`Profile`) | named masks (per-bone weights, `base`, `subtree`, `feather`) and named chains (`twoBone`, `aim` with `aimBone`, `axis`, per-bone `weight` and `limitDeg`) |
| `etcito.anim-graph` v1 (`Graph`) | `params` (16), `goals` (4), `masks`, `layers` (16), `ik` (16); refers to masks and chains by name |

The `etcito.*` names are kept because the files exist in the games (`data/anim/*.anim-rig.json`, `*.anim.json`) and in
the engine's presentation-lane docs; renaming would break them, and `raa.animgraph` already names the S19 document,
so a second `raa.*` graph name would be ambiguous. Loaders refuse any other `format`/`version`; every refusal starts
with a JSON pointer.

Coordinates: metres, quaternions `[x, y, z, w]`, right-handed, column-major matrices. Goals (`weight`, `flags`
`GOAL_DIRECTION` = 1 / `GOAL_HAS_POLE` = 2, `pos`, `pole`) are in model space.

## Limits and cost

| Limit | Value |
|---|---|
| bones per rig (`MAX_BONES`) | 1024 (was 256) |
| tracks per clip | 3072 = 3 x bones (was 256) |
| joints per skin pose (`raa_skin::MAX_JOINTS`) | 1024; GPU palette dynamic |
| graph mask bones | 1024 |
| layered params / goals / layers / ik / aim bones | 16 / 4 / 16 / 16 / 8 |

Memory at the cap: cached inverse binds 64 KiB per rig, skin palette 64 KiB per posed instance (342 joints: 21.4 KiB
each); a baked layered clip costs 40 bytes x bones x (ticks + 1).

## Determinism

The layered module is presentation. Layers, masks, additive deltas and forward kinematics use only IEEE `+ - * /` and
`sqrt` in fixed order: equal inputs give equal bits on every IEEE platform. The IK passes use platform trig: a pose
with an active IK pass is reproducible per build, not bit-identical across platforms. The S19 tick never calls this
module. A game's simulation must never read these poses. `scripts/check-det.sh` scans `src/layered/` (no trig, no f64 outside the JSON
version compare in `doc.rs`, no unordered collections); the IK trig is in `raa-ik`, outside that guard, and only
`tests/layered*.rs` are skipped.

## Brick

`bash scripts/build-anim-brick.sh [--out dir]` builds `bricks/anim` (standalone, offline) to `raa-anim.wasm` and checks
the ABI: no import, exactly the 18 `ae_*` functions of `bricks/anim/src/abi.rs` plus `memory`.

## Benchmark and pose check

`cargo run --release --example bench` in `bricks/anim`: 24 characters of the 342-joint MetaHuman skeleton.
`--example pose_check` checks aim, look and reach errors on a game asset.
