//! Shared clips (raa.clip v3): one clip driving two rigs of the same skeleton with different proportions.
use raa_anim::{Clip, Rig, rest_height};

/// A leg skeleton named `humanoid`; `k` scales every joint position (rest rotations are equal for every `k`).
/// The root turns Z-up into Y-up like the game rigs, so the pelvis height comes from the model space.
fn rig(k: f32, helper: f32) -> String {
    format!(
        r#"{{"format":"raa.rig","version":1,"name":"humanoid","bones":[
  {{"name":"root","parent":null,"rest":{{"t":[0,0,0],"r":[-0.7071067811865476,0,0,0.7071067811865476],"s":[1,1,1]}}}},
  {{"name":"pelvis","parent":"root","rest":{{"t":[0,{y},{z}],"r":[0,0,0,1],"s":[1,1,1]}}}},
  {{"name":"thigh_l","parent":"pelvis","rest":{{"t":[{x},0,0],"r":[0,0,0,1],"s":[1,1,1]}}}},
  {{"name":"calf_l","parent":"thigh_l","rest":{{"t":[0,0,{c}],"r":[0,0,0,1],"s":[1,1,1]}}}},
  {{"name":"foot_l","parent":"calf_l","rest":{{"t":[0,0,{f}],"r":[0,0,0,1],"s":[1,1,1]}}}},
  {{"name":"ik_foot_l","parent":"root","rest":{{"t":[0,{h},0],"r":[0,0,0,1],"s":[1,1,1]}}}}
]}}"#,
        y = 0.02 * k,
        z = 1.0 * k,
        x = 0.1 * k,
        c = -0.5 * k,
        f = -0.45 * k,
        h = helper,
    )
}

const ROT: &str = r#"[{"tick":0,"v":[0,0,0,1],"interp":"LINEAR"},{"tick":10,"v":[0.258819,0,0,0.9659258],"interp":"LINEAR"},{"tick":20,"v":[0,0,0,1],"interp":"LINEAR"}]"#;

fn clip(version: u32, blocks: &str) -> String {
    format!(
        r#"{{"format":"raa.clip","version":{version},"name":"walk","rig":"humanoid","lengthTicks":20,"loop":true,"rootMotion":"none",{blocks}
"tracks":[
  {{"bone":"pelvis","channel":"translation","keys":[{{"tick":0,"v":[0,0.02,1],"interp":"LINEAR"}},{{"tick":10,"v":[0.05,0.02,0.95],"interp":"BEZIER","hl":[-1,0,0,0.01],"hr":[1,0,0,-0.01]}},{{"tick":20,"v":[0,0.02,1],"interp":"LINEAR"}}]}},
  {{"bone":"thigh_l","channel":"rotation","keys":{ROT}}},
  {{"bone":"calf_l","channel":"rotation","keys":{ROT}}},
  {{"bone":"calf_l","channel":"translation","keys":[{{"tick":0,"v":[0,0,-0.5],"interp":"LINEAR"}}]}},
  {{"bone":"ik_foot_l","channel":"translation","keys":[{{"tick":0,"v":[0,0.2,0],"interp":"LINEAR"}},{{"tick":20,"v":[0,0.2,0.3],"interp":"LINEAR"}}]}}
],"events":[]}}"#
    )
}

const BLOCKS: &str = r#""retarget":{"mode":"skeleton","refRig":"tall","refPelvisHeight":1,"refBones":{"ik_foot_l":[0,0.2,0]}},"meta":{"stride":1.5,"speed":2.25},"#;

fn translation(m: &[f32; 16]) -> [f32; 3] {
    [m[12], m[13], m[14]]
}

#[test]
fn one_clip_two_rigs_scales_feet_and_keeps_rotations() {
    let tall = Rig::load(&rig(1.0, 0.2)).unwrap();
    let short = Rig::load(&rig(0.8, 0.1)).unwrap();
    assert!((rest_height(&tall, "pelvis").unwrap() - 1.0).abs() < 1e-6);
    assert!((rest_height(&short, "pelvis").unwrap() - 0.8).abs() < 1e-6);
    let text = clip(3, BLOCKS);
    let a = Clip::load(&text, &tall).unwrap();
    let b = Clip::load(&text, &short).unwrap();
    assert!((a.retarget_scale - 1.0).abs() < 1e-6);
    assert!((b.retarget_scale - 0.8).abs() < 1e-6);
    // Stride and speed derive from the scale.
    assert!((a.stride().unwrap() - 1.5).abs() < 1e-6);
    assert!((b.stride().unwrap() - 1.2).abs() < 1e-6);
    assert!((b.speed().unwrap() - 1.8).abs() < 1e-6);
    let foot = 4;
    let (calf, helper) = (3, 5);
    for tick in 0..=20 {
        let pa = a.pose_at(&tall, tick).unwrap();
        let pb = b.pose_at(&short, tick).unwrap();
        // Rotations identical on every bone.
        for (la, lb) in pa.local.iter().zip(&pb.local) {
            for c in 0..4 {
                assert!((la.r[c] - lb.r[c]).abs() < 1e-6, "tick {tick}");
            }
        }
        // Every joint length scales by 0.8, so the feet scale by 0.8 in model space.
        let (fa, fb) = (translation(&pa.model[foot]), translation(&pb.model[foot]));
        for c in 0..3 {
            assert!(
                (fa[c] * 0.8 - fb[c]).abs() < 1e-5,
                "tick {tick}: {fa:?} {fb:?}"
            );
        }
        // Skeleton mode: the calf translation track is ignored, the bone keeps the rig's rest length.
        assert!((pb.local[calf].t[2] + 0.4).abs() < 1e-6);
        assert!((pa.local[calf].t[2] + 0.5).abs() < 1e-6);
        // A refBones bone scales by its rest length ratio (0.1 / 0.2).
        for c in 0..3 {
            assert!((pa.local[helper].t[c] * 0.5 - pb.local[helper].t[c]).abs() < 1e-6);
        }
    }
    // The stored source keys are untouched: canonical writing is the same for both rigs.
    assert_eq!(a.to_canonical_json(), b.to_canonical_json());
    let again = Clip::load(&a.to_canonical_json(), &short).unwrap();
    assert_eq!(again.to_canonical_json(), a.to_canonical_json());
    assert!(a.to_canonical_json().contains("\"version\": 3"));
}

#[test]
fn without_retarget_the_clip_plays_raw() {
    let short = Rig::load(&rig(0.8, 0.1)).unwrap();
    let c = Clip::load(&clip(3, ""), &short).unwrap();
    assert_eq!(c.retarget_scale, 1.0);
    assert_eq!(c.stride(), None);
    let p = c.pose_at(&short, 0).unwrap();
    assert!((p.local[1].t[2] - 1.0).abs() < 1e-6);
    assert!((p.local[3].t[2] + 0.5).abs() < 1e-6);
    let v2 = Clip::load(&clip(2, ""), &short).unwrap();
    assert!(v2.to_canonical_json().contains("\"version\": 2"));
    assert!(!v2.to_canonical_json().contains("retarget"));
}

#[test]
fn refusals() {
    let tall = Rig::load(&rig(1.0, 0.2)).unwrap();
    let code = |text: String| Clip::load(&text, &tall).unwrap_err();
    let e = code(clip(2, BLOCKS));
    assert_eq!((e.code, e.path.as_str()), ("clip.schema", "/retarget"));
    let e = code(clip(4, ""));
    assert_eq!(e.code, "clip.version");
    let e = code(clip(
        3,
        r#""retarget":{"mode":"animation","refPelvisHeight":1},"#,
    ));
    assert_eq!(
        (e.code, e.path.as_str()),
        ("clip.retarget", "/retarget/mode")
    );
    let e = code(clip(
        3,
        r#""retarget":{"mode":"skeleton","refPelvisHeight":0},"#,
    ));
    assert_eq!(
        (e.code, e.path.as_str()),
        ("clip.retarget", "/retarget/refPelvisHeight")
    );
    let e = code(clip(
        3,
        r#""retarget":{"mode":"skeleton","pelvis":"hips","refPelvisHeight":1},"#,
    ));
    assert_eq!(
        (e.code, e.path.as_str()),
        ("clip.retarget", "/retarget/pelvis")
    );
    let e = code(clip(
        3,
        r#""retarget":{"mode":"skeleton","refPelvisHeight":1,"refBones":{"nope":[0,0,1]}},"#,
    ));
    assert_eq!(
        (e.code, e.path.as_str()),
        ("clip.bone_unknown", "/retarget/refBones/nope")
    );
    let e = code(clip(3, r#""meta":{"stride":-1},"#));
    assert_eq!((e.code, e.path.as_str()), ("clip.retarget", "/meta/stride"));
    let e = code(clip(3, r#""meta":{"pace":1},"#));
    assert_eq!((e.code, e.path.as_str()), ("clip.schema", "/meta/pace"));
}

/// A pelvis-only `humanoid` rig with the pelvis rest local translation `t` (Z-up root like the game rigs).
fn pelvis_rig(t: [f32; 3]) -> String {
    format!(
        r#"{{"format":"raa.rig","version":1,"name":"humanoid","bones":[
  {{"name":"root","parent":null,"rest":{{"t":[0,0,0],"r":[-0.7071067811865476,0,0,0.7071067811865476],"s":[1,1,1]}}}},
  {{"name":"pelvis","parent":"root","rest":{{"t":[{},{},{}],"r":[0,0,0,1],"s":[1,1,1]}}}}]}}"#,
        t[0], t[1], t[2]
    )
}

fn pelvis_clip(rest: &str) -> String {
    format!(
        r#"{{"format":"raa.clip","version":3,"name":"bob","rig":"humanoid","lengthTicks":10,"loop":true,"rootMotion":"none",
"retarget":{{"mode":"skeleton","refPelvisHeight":1{rest}}},
"tracks":[{{"bone":"pelvis","channel":"translation","keys":[{{"tick":0,"v":[0,0.02,1],"interp":"LINEAR"}},{{"tick":5,"v":[0.01,0.02,0.95],"interp":"BEZIER","hl":[-1,0,0,0.02],"hr":[1,0,0,-0.02]}},{{"tick":10,"v":[0,0.02,1],"interp":"LINEAR"}}]}}],"events":[]}}"#
    )
}

#[test]
fn ref_pelvis_rest_keeps_each_rig_rest_offset_and_scales_the_motion() {
    // Reference: pelvis rest [0, 0.02, 1]. Target: 0.8 tall, its pelvis 0.05 aside and 0.06 forward of the reference.
    let reference = Rig::load(&pelvis_rig([0.0, 0.02, 1.0])).unwrap();
    let target = Rig::load(&pelvis_rig([0.05, 0.08, 0.8])).unwrap();
    let text = pelvis_clip(r#","refPelvisRest":[0,0.02,1]"#);
    let a = Clip::load(&text, &reference).unwrap();
    let b = Clip::load(&text, &target).unwrap();
    assert!((b.retarget_scale - 0.8).abs() < 1e-6);
    for tick in 0..=10 {
        let ta = a.pose_at(&reference, tick).unwrap().local[1].t;
        let tb = b.pose_at(&target, tick).unwrap().local[1].t;
        // The reference plays the clip unchanged; the target keeps its own rest and gets the motion times s.
        let expected = [
            0.05 + 0.8 * (ta[0] - 0.0),
            0.08 + 0.8 * (ta[1] - 0.02),
            0.8 + 0.8 * (ta[2] - 1.0),
        ];
        for c in 0..3 {
            assert!(
                (tb[c] - expected[c]).abs() < 1e-5,
                "tick {tick}: {tb:?} vs {expected:?}"
            );
        }
    }
    // At rest-valued keys the target pelvis sits exactly at its own rest: no shift of the mesh.
    let t0 = b.pose_at(&target, 0).unwrap().local[1].t;
    assert!(
        (t0[0] - 0.05).abs() < 1e-6 && (t0[1] - 0.08).abs() < 1e-6 && (t0[2] - 0.8).abs() < 1e-6
    );
    // Without refPelvisRest the old rule stays: t = s * v (the rest offset is lost).
    let plain = Clip::load(&pelvis_clip(""), &target).unwrap();
    let t0 = plain.pose_at(&target, 0).unwrap().local[1].t;
    assert!((t0[1] - 0.016).abs() < 1e-6 && (t0[2] - 0.8).abs() < 1e-6);
    // Canonical writing keeps the field; a malformed one is refused.
    assert!(a.to_canonical_json().contains("\"refPelvisRest\""));
    assert_eq!(
        Clip::load(&text, &target).unwrap().to_canonical_json(),
        a.to_canonical_json()
    );
    let e = Clip::load(&pelvis_clip(r#","refPelvisRest":[0,1]"#), &target).unwrap_err();
    assert_eq!(
        (e.code, e.path.as_str()),
        ("clip.retarget", "/retarget/refPelvisRest")
    );
}

/// A bone whose rest rotation differs from the shared skeleton's (`retargetRest`, joints fitted to the character's mesh): a
/// retargeted clip's rotation relative to the shared rest is applied to the bone's own rest (v' = rest.r * inverse(retargetRest) * v),
/// so the bone turns by the same local amount from its own rest; a clip without `retarget` plays raw.
#[test]
fn retarget_rest_applies_the_shared_relative_rotation_to_the_own_rest() {
    // the thigh's own rest is turned 30 degrees about Y from the shared rest (identity)
    let (s, c) = (15f64.to_radians().sin(), 15f64.to_radians().cos());
    let fitted = rig(1.0, 0.2).replace(
        r#"{"name":"thigh_l","parent":"pelvis","rest":{"t":[0.1,0,0],"r":[0,0,0,1],"s":[1,1,1]}}"#,
        &format!(r#"{{"name":"thigh_l","parent":"pelvis","rest":{{"t":[0.1,0,0],"r":[0,{s},0,{c}],"s":[1,1,1]}},"retargetRest":[0,0,0,1]}}"#),
    );
    assert!(fitted.contains("retargetRest"));
    let shared = Rig::load(&rig(1.0, 0.2)).unwrap();
    let own = Rig::load(&fitted).unwrap();
    assert_eq!(own.retarget_rest[2], Some([0.0, 0.0, 0.0, 1.0]));
    assert!(own.to_canonical_json().contains("retargetRest"));
    let text = clip(3, BLOCKS);
    let a = Clip::load(&text, &shared).unwrap();
    let b = Clip::load(&text, &own).unwrap();
    let mul = |a: [f32; 4], b: [f32; 4]| [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ];
    let rest = [0.0, s as f32, 0.0, c as f32];
    for tick in 0..=20 {
        let (pa, pb) = (a.pose_at(&shared, tick).unwrap(), b.pose_at(&own, tick).unwrap());
        let want = mul(rest, pa.local[2].r);
        let dot: f32 = (0..4).map(|k| want[k] * pb.local[2].r[k]).sum();
        assert!(dot.abs() > 1.0 - 1e-5, "tick {tick}: {:?} vs {want:?}", pb.local[2].r);
        // other bones unchanged
        for k in [0, 1, 3, 4] {
            for e in 0..4 {
                assert!((pa.local[k].r[e] - pb.local[k].r[e]).abs() < 1e-6);
            }
        }
    }
    // no retarget block: raw keys
    let raw = Clip::load(&clip(3, ""), &own).unwrap();
    let p = raw.pose_at(&own, 10).unwrap();
    assert!((p.local[2].r[0] - 0.258819).abs() < 1e-5);
}
