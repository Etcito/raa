//! Twist chains (`etcito.anim-rig` chain kind `twist`): swing-twist distribution onto twist bones after the layers and
//! the IK passes. Forearm (driver `end`) and upper arm (driver `source`), swing, identity, determinism, refusals.
use raa_anim_graph::layered::{
    Armature, BakedClip, GOAL_HAS_POLE, Goal, Graph, Instance, Profile, native_clip,
    native_skeleton,
};

type V3 = [f32; 3];
type Q = [f32; 4];
const QID: Q = [0.0, 0.0, 0.0, 1.0];

fn norm(a: V3) -> V3 {
    let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    [a[0] / l, a[1] / l, a[2] / l]
}

fn qaxis(axis: V3, deg: f32) -> Q {
    let (s, c) = (deg.to_radians() * 0.5).sin_cos();
    let a = norm(axis);
    [a[0] * s, a[1] * s, a[2] * s, c]
}

fn qmul(a: Q, b: Q) -> Q {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}

fn qconj(q: Q) -> Q {
    [-q[0], -q[1], -q[2], q[3]]
}

/// Signed angle (degrees) of `q` about the unit `axis`, `q` a rotation about that axis (asserted).
fn angle_about(q: Q, axis: V3) -> f32 {
    let p = q[0] * axis[0] + q[1] * axis[1] + q[2] * axis[2];
    let off = [q[0] - axis[0] * p, q[1] - axis[1] * p, q[2] - axis[2] * p];
    assert!(
        (off[0] * off[0] + off[1] * off[1] + off[2] * off[2]).sqrt() < 1e-5,
        "{q:?} is not a rotation about {axis:?}"
    );
    2.0 * p.atan2(q[3]).to_degrees()
}

fn wrap(deg: f32) -> f32 {
    let mut d = deg;
    while d > 180.0 {
        d -= 360.0;
    }
    while d <= -180.0 {
        d += 360.0;
    }
    d
}

fn fmt(q: Q) -> String {
    format!("[{},{},{},{}]", q[0], q[1], q[2], q[3])
}

/// Arm: root, upperarm (rest turned 15 degrees about z), lowerarm along a slanted segment, hand (rest turned 20 degrees
/// about y), two forearm twist bones and two upper-arm twist bones (rest turned, to check the rest composition).
fn arm_rig() -> Armature {
    let tw_rest = fmt(qaxis([0.0, 1.0, 1.0], 25.0));
    let ua_rest = fmt(qaxis([0.0, 0.0, 1.0], 15.0));
    let hand_rest = fmt(qaxis([0.0, 1.0, 0.0], 20.0));
    let b = |name: &str, parent: &str, t: &str, r: &str| {
        format!(r#"{{"name":"{name}","parent":{parent},"t":{t},"r":{r},"s":[1,1,1]}}"#)
    };
    let bones = [
        b("root", "null", "[0,0,0]", "[0,0,0,1]"),
        b("upperarm", "\"root\"", "[0.1,1.4,0]", &ua_rest),
        b("lowerarm", "\"upperarm\"", "[0.3,0,0]", "[0,0,0,1]"),
        b("hand", "\"lowerarm\"", "[0.24,0.06,-0.03]", &hand_rest),
        b(
            "lowerarm_twist_01",
            "\"lowerarm\"",
            "[0.08,0.02,-0.01]",
            &tw_rest,
        ),
        b(
            "lowerarm_twist_02",
            "\"lowerarm\"",
            "[0.16,0.04,-0.02]",
            &tw_rest,
        ),
        b("upperarm_twist_01", "\"upperarm\"", "[0.1,0,0]", &tw_rest),
        b("upperarm_twist_02", "\"upperarm\"", "[0.2,0,0]", &tw_rest),
    ];
    native_skeleton(&format!(
        r#"{{"format":"etcito.anim-skeleton","version":1,"bones":[{}]}}"#,
        bones.join(",")
    ))
    .unwrap()
}

const PROFILE: &str = r#"{"format":"etcito.anim-rig","version":1,"rig":"arm",
  "chains":[
    {"name":"armL","kind":"twoBone","bones":["upperarm","lowerarm","hand"]},
    {"name":"forearmTwist","kind":"twist","source":"lowerarm","end":"hand",
     "bones":[{"bone":"lowerarm_twist_01","weight":0.33333334},{"bone":"lowerarm_twist_02","weight":0.6666667}]},
    {"name":"upperarmTwist","kind":"twist","source":"upperarm","end":"lowerarm","driver":"source",
     "bones":[{"bone":"upperarm_twist_01","weight":0.6666667},{"bone":"upperarm_twist_02","weight":0.33333334}]}]}"#;

/// A one-key clip setting the local rotations of `keys` (bone, rotation).
fn pose_clip(arm: &Armature, keys: &[(&str, Q)]) -> BakedClip {
    let tracks: Vec<String> = keys
        .iter()
        .map(|(b, q)| {
            format!(
                r#"{{"bone":"{b}","channel":"rotation","keys":[{{"tick":0,"v":{}}},{{"tick":1,"v":{}}}]}}"#,
                fmt(*q),
                fmt(*q)
            )
        })
        .collect();
    native_clip(
        &format!(
            r#"{{"format":"etcito.anim-clip","version":1,"name":"p","lengthTicks":1,"loop":true,"tracks":[{}]}}"#,
            tracks.join(",")
        ),
        arm,
    )
    .unwrap()
}

const GRAPH_CLIP: &str = r#"{"format":"etcito.anim-graph","version":1,"layers":[{"source":{"kind":"clip","clip":"p"}}]}"#;

fn evaluate(
    arm: &Armature,
    graph_text: &str,
    profile: Option<&Profile>,
    clip: BakedClip,
) -> Instance {
    let graph = Graph::from_json_with(graph_text, profile, arm, &["p".to_string()]).unwrap();
    let mut inst = Instance::new(arm, &graph);
    inst.evaluate(&graph, arm, &[clip], &[], &[], 0.0).unwrap();
    inst
}

/// The rotation a twist bone carries on top of its rest, in the source frame: `local * conj(rest)`.
fn twist_of(arm: &Armature, inst: &Instance, bone: &str) -> Q {
    let b = arm.find(bone).unwrap();
    qmul(inst.local()[b].r, qconj(arm.rest[b].r))
}

fn segment_axis(arm: &Armature, end: &str) -> V3 {
    norm(arm.rest[arm.find(end).unwrap()].t)
}

#[test]
fn a_hand_rolled_90_degrees_turns_the_forearm_twist_bones_30_and_60() {
    let arm = arm_rig();
    let profile = Profile::from_json(PROFILE, &arm).unwrap();
    let axis = segment_axis(&arm, "hand");
    let hand_rest = arm.rest[arm.find("hand").unwrap()].r;
    // Pure roll, then roll under a perpendicular swing (d = swing * twist): the twist share is the same.
    let perp = norm([-axis[1], axis[0], 0.0]);
    for swing in [QID, qaxis(perp, 40.0)] {
        let hand = qmul(qmul(swing, qaxis(axis, 90.0)), hand_rest);
        let inst = evaluate(
            &arm,
            GRAPH_CLIP,
            Some(&profile),
            pose_clip(&arm, &[("hand", hand)]),
        );
        let a1 = angle_about(twist_of(&arm, &inst, "lowerarm_twist_01"), axis);
        let a2 = angle_about(twist_of(&arm, &inst, "lowerarm_twist_02"), axis);
        assert!((a1 - 30.0).abs() < 1e-3, "twist_01 {a1}");
        assert!((a2 - 60.0).abs() < 1e-3, "twist_02 {a2}");
        // Translation untouched, the hand itself untouched.
        let tb = arm.find("lowerarm_twist_02").unwrap();
        assert_eq!(inst.local()[tb].t, arm.rest[tb].t);
        let got = inst.local()[arm.find("hand").unwrap()].r;
        for k in 0..4 {
            assert!((got[k] - hand[k]).abs() < 1e-6, "hand {got:?} vs {hand:?}");
        }
    }
    // A negative roll gives negative shares.
    let hand = qmul(qaxis(axis, -120.0), hand_rest);
    let inst = evaluate(
        &arm,
        GRAPH_CLIP,
        Some(&profile),
        pose_clip(&arm, &[("hand", hand)]),
    );
    let a2 = angle_about(twist_of(&arm, &inst, "lowerarm_twist_02"), axis);
    assert!((a2 + 80.0).abs() < 1e-3, "twist_02 {a2}");
}

#[test]
fn a_pure_swing_and_the_rest_pose_leave_the_twist_bones_at_rest() {
    let arm = arm_rig();
    let profile = Profile::from_json(PROFILE, &arm).unwrap();
    let axis = segment_axis(&arm, "hand");
    let hand_rest = arm.rest[arm.find("hand").unwrap()].r;
    let perp = norm([-axis[1], axis[0], 0.0]);
    let other = norm([
        axis[1] * perp[2] - axis[2] * perp[1],
        axis[2] * perp[0] - axis[0] * perp[2],
        axis[0] * perp[1] - axis[1] * perp[0],
    ]);
    for swing in [qaxis(perp, 70.0), qaxis(other, -50.0), QID] {
        let hand = qmul(swing, hand_rest);
        let inst = evaluate(
            &arm,
            GRAPH_CLIP,
            Some(&profile),
            pose_clip(&arm, &[("hand", hand)]),
        );
        for b in [
            "lowerarm_twist_01",
            "lowerarm_twist_02",
            "upperarm_twist_01",
            "upperarm_twist_02",
        ] {
            let a = angle_about(twist_of(&arm, &inst, b), axis);
            assert!(a.abs() < 1e-3, "{b}: {a}");
        }
    }
    // No layer at all: the output is exactly the rest pose (every twist bone at its rest rotation).
    let graph = Graph::from_json_with(
        r#"{"format":"etcito.anim-graph","version":1}"#,
        Some(&profile),
        &arm,
        &[],
    )
    .unwrap();
    assert_eq!(graph.twists.len(), 2);
    let mut inst = Instance::new(&arm, &graph);
    inst.evaluate(&graph, &arm, &[], &[], &[], 0.0).unwrap();
    for b in 0..arm.len() {
        let (r, q) = (inst.local()[b].r, arm.rest[b].r);
        for k in 0..4 {
            assert!((r[k] - q[k]).abs() < 1e-6, "bone {b}: {r:?} vs {q:?}");
        }
    }
}

#[test]
fn the_source_driver_cancels_a_share_of_the_upper_arm_twist() {
    let arm = arm_rig();
    let profile = Profile::from_json(PROFILE, &arm).unwrap();
    let axis = segment_axis(&arm, "lowerarm");
    let ua_rest = arm.rest[arm.find("upperarm").unwrap()].r;
    // The upper arm twists 90 degrees about its own segment (in its rest frame): q = rest * twist.
    let ua = qmul(ua_rest, qaxis(axis, 90.0));
    let inst = evaluate(
        &arm,
        GRAPH_CLIP,
        Some(&profile),
        pose_clip(&arm, &[("upperarm", ua)]),
    );
    let a1 = angle_about(twist_of(&arm, &inst, "upperarm_twist_01"), axis);
    let a2 = angle_about(twist_of(&arm, &inst, "upperarm_twist_02"), axis);
    assert!((a1 + 60.0).abs() < 1e-3, "twist_01 {a1}");
    assert!((a2 + 30.0).abs() < 1e-3, "twist_02 {a2}");
    // Net twist relative to the upper arm's parent: 90 - 60 = 30 near the shoulder, 60 nearer the elbow.
    assert!((wrap(90.0 + a1) - 30.0).abs() < 1e-3);
    // The forearm chain (driver end) sees no hand twist and stays at rest.
    let a = angle_about(
        twist_of(&arm, &inst, "lowerarm_twist_01"),
        segment_axis(&arm, "hand"),
    );
    assert!(a.abs() < 1e-3, "{a}");
}

#[test]
fn twists_run_after_the_ik_passes() {
    let arm = arm_rig();
    let profile = Profile::from_json(PROFILE, &arm).unwrap();
    // A two-bone pass bends the elbow: it rotates upperarm and lowerarm, never the hand's local, so the forearm twist
    // stays zero; with a rolled hand clip the result after IK still carries 30/60.
    let axis = segment_axis(&arm, "hand");
    let hand_rest = arm.rest[arm.find("hand").unwrap()].r;
    let hand = qmul(qaxis(axis, 90.0), hand_rest);
    let text = r#"{"format":"etcito.anim-graph","version":1,"goals":["hand"],
      "layers":[{"source":{"kind":"clip","clip":"p"}}],"ik":[{"chain":"armL","goal":"hand"}]}"#;
    let graph = Graph::from_json_with(text, Some(&profile), &arm, &["p".to_string()]).unwrap();
    let mut inst = Instance::new(&arm, &graph);
    let goal = Goal {
        weight: 1.0,
        flags: GOAL_HAS_POLE,
        pos: [0.4, 1.2, 0.2],
        pole: [0.2, 1.0, -1.0],
    };
    inst.evaluate(
        &graph,
        &arm,
        &[pose_clip(&arm, &[("hand", hand)])],
        &[],
        &[goal],
        0.0,
    )
    .unwrap();
    let a2 = angle_about(twist_of(&arm, &inst, "lowerarm_twist_02"), axis);
    assert!((a2 - 60.0).abs() < 1e-3, "{a2}");
    // The IK moved the upper arm (a swing): the upper-arm twist bones carry only its twist part, the same as the
    // twist of the upper arm's local delta computed here.
    let ua = arm.find("upperarm").unwrap();
    let d = qmul(qconj(arm.rest[ua].r), inst.local()[ua].r);
    assert!(
        d[3].abs() < 0.999,
        "the IK pass turned the upper arm: {d:?}"
    );
    let ax = segment_axis(&arm, "lowerarm");
    let p = d[0] * ax[0] + d[1] * ax[1] + d[2] * ax[2];
    let (c, s) = if d[3] < 0.0 { (-d[3], -p) } else { (d[3], p) };
    let theta = 2.0 * s.atan2(c).to_degrees();
    let a1 = angle_about(twist_of(&arm, &inst, "upperarm_twist_01"), ax);
    assert!((a1 + theta * 0.6666667).abs() < 1e-3, "{a1} vs {theta}");
}

#[test]
fn twist_evaluation_is_deterministic() {
    let arm = arm_rig();
    let profile = Profile::from_json(PROFILE, &arm).unwrap();
    let axis = segment_axis(&arm, "hand");
    let hand = qmul(qaxis(axis, 77.0), arm.rest[arm.find("hand").unwrap()].r);
    let ua = qmul(arm.rest[1].r, qaxis([0.3, 0.2, 0.9], 50.0));
    let keys = [("hand", hand), ("upperarm", ua)];
    let a = evaluate(&arm, GRAPH_CLIP, Some(&profile), pose_clip(&arm, &keys));
    let b = evaluate(&arm, GRAPH_CLIP, Some(&profile), pose_clip(&arm, &keys));
    let bits = |i: &Instance| -> Vec<u32> {
        i.local()
            .iter()
            .flat_map(|l| l.r)
            .chain(i.skin().iter().flatten().copied())
            .map(f32::to_bits)
            .collect()
    };
    assert_eq!(bits(&a), bits(&b));
}

#[test]
fn the_graph_field_twists_selects_the_chains() {
    let arm = arm_rig();
    let profile = Profile::from_json(PROFILE, &arm).unwrap();
    let axis = segment_axis(&arm, "hand");
    let hand = qmul(qaxis(axis, 90.0), arm.rest[arm.find("hand").unwrap()].r);
    let with = |field: &str| {
        format!(
            r#"{{"format":"etcito.anim-graph","version":1,{field}"layers":[{{"source":{{"kind":"clip","clip":"p"}}}}]}}"#
        )
    };
    let twist_deg = |text: &str, profile: Option<&Profile>| {
        let inst = evaluate(&arm, text, profile, pose_clip(&arm, &[("hand", hand)]));
        angle_about(twist_of(&arm, &inst, "lowerarm_twist_02"), axis)
    };
    assert!((twist_deg(&with(""), Some(&profile)) - 60.0).abs() < 1e-3);
    assert!((twist_deg(&with(r#""twists":true,"#), Some(&profile)) - 60.0).abs() < 1e-3);
    assert!(
        (twist_deg(&with(r#""twists":["forearmTwist"],"#), Some(&profile)) - 60.0).abs() < 1e-3
    );
    assert!(twist_deg(&with(r#""twists":["upperarmTwist"],"#), Some(&profile)).abs() < 1e-6);
    assert!(twist_deg(&with(r#""twists":false,"#), Some(&profile)).abs() < 1e-6);
    // Without a profile, a graph without the field behaves as before: no twist.
    assert!(twist_deg(&with(""), None).abs() < 1e-6);
    let refuse = |field: &str, profile: Option<&Profile>| {
        Graph::from_json_with(&with(field), profile, &arm, &["p".to_string()]).unwrap_err()
    };
    let e = refuse(r#""twists":["armL"],"#, Some(&profile));
    assert!(e.starts_with("/twists/0: 'armL' is an IK chain"), "{e}");
    let e = refuse(r#""twists":["nope"],"#, Some(&profile));
    assert!(e.starts_with("/twists/0: no twist chain 'nope'"), "{e}");
    let e = refuse(
        r#""twists":["forearmTwist","forearmTwist"],"#,
        Some(&profile),
    );
    assert!(e.starts_with("/twists/1"), "{e}");
    let e = refuse(r#""twists":["forearmTwist"],"#, None);
    assert!(
        e.starts_with("/twists/0: names a rig twist chain but no rig profile"),
        "{e}"
    );
    let e = refuse(r#""twists":3,"#, Some(&profile));
    assert!(e.starts_with("/twists:"), "{e}");
    let e = Graph::from_json_with(
        r#"{"format":"etcito.anim-graph","version":1,"goals":["g"],"ik":[{"chain":"forearmTwist","goal":"g"}]}"#,
        Some(&profile),
        &arm,
        &[],
    )
    .unwrap_err();
    assert!(
        e.starts_with("/ik/0/chain: 'forearmTwist' is a twist chain"),
        "{e}"
    );
}

#[test]
fn twist_chain_refusals_keep_a_pointer() {
    let arm = arm_rig();
    let refuse = |chain: &str| {
        Profile::from_json(
            &format!(r#"{{"format":"etcito.anim-rig","version":1,"chains":[{{"name":"ok","kind":"aim","aimBone":"hand","axis":[1,0,0],"bones":[{{"bone":"hand","weight":1}}]}},{chain}]}}"#),
            &arm,
        )
        .unwrap_err()
    };
    let tw = |rest: &str| format!(r#"{{"name":"t","kind":"twist",{rest}}}"#);
    let good_bones = r#""bones":[{"bone":"lowerarm_twist_01","weight":0.5}]"#;
    let cases = [
        (
            tw(&format!(
                r#""source":"lowerarm","end":"handX",{good_bones}"#
            )),
            "/chains/1/end: no bone 'handX' in the rig",
        ),
        (
            tw(&format!(r#""source":"nope","end":"hand",{good_bones}"#)),
            "/chains/1/source: no bone 'nope'",
        ),
        (
            tw(
                r#""source":"lowerarm","end":"hand","bones":[{"bone":"lowerarm_twist_09","weight":0.5}]"#,
            ),
            "/chains/1/bones/0/bone: no bone 'lowerarm_twist_09'",
        ),
        (
            tw(&format!(r#""source":"upperarm","end":"hand",{good_bones}"#)),
            "/chains/1/end: the end bone must be a child",
        ),
        (
            tw(
                r#""source":"lowerarm","end":"hand","bones":[{"bone":"upperarm_twist_01","weight":0.5}]"#,
            ),
            "/chains/1/bones/0/bone: a twist bone must be a child",
        ),
        (
            tw(r#""source":"lowerarm","end":"hand","bones":[{"bone":"hand","weight":0.5}]"#),
            "/chains/1/bones/0/bone: a twist bone must not be",
        ),
        (
            tw(
                r#""source":"lowerarm","end":"hand","bones":[{"bone":"lowerarm_twist_01","weight":1.5}]"#,
            ),
            "/chains/1/bones/0/weight: expected 0..1",
        ),
        (
            tw(
                r#""source":"lowerarm","end":"hand","bones":[{"bone":"lowerarm_twist_01","weight":0.5},{"bone":"lowerarm_twist_01","weight":0.6}]"#,
            ),
            "/chains/1/bones/1/bone: listed twice",
        ),
        (
            tw(r#""source":"lowerarm","end":"hand","bones":[]"#),
            "/chains/1/bones: 1 to 8 bones",
        ),
        (
            tw(&format!(
                r#""source":"lowerarm","end":"hand","driver":"middle",{good_bones}"#
            )),
            "/chains/1/driver: expected end or source",
        ),
        (
            format!(
                r#"{{"name":"ok","kind":"twist","source":"lowerarm","end":"hand",{good_bones}}}"#
            ),
            "/chains/1/name: duplicate chain 'ok'",
        ),
        (
            r#"{"name":"x","kind":"roll"}"#.to_string(),
            "/chains/1/kind: expected twoBone, aim or twist",
        ),
    ];
    for (chain, want) in cases {
        let e = refuse(&chain);
        assert!(e.starts_with(want), "{chain}\n  got {e}\n  want {want}");
    }
    // A degenerate segment (end at the source's origin) has no axis.
    let flat = native_skeleton(
        r#"{"format":"etcito.anim-skeleton","version":1,"bones":[
          {"name":"a","parent":null,"t":[0,0,0],"r":[0,0,0,1],"s":[1,1,1]},
          {"name":"b","parent":"a","t":[0,0,0],"r":[0,0,0,1],"s":[1,1,1]},
          {"name":"c","parent":"a","t":[0,0,0],"r":[0,0,0,1],"s":[1,1,1]}]}"#,
    )
    .unwrap();
    let e = Profile::from_json(
        r#"{"format":"etcito.anim-rig","version":1,"chains":[{"name":"t","kind":"twist","source":"a","end":"b","bones":[{"bone":"c","weight":1}]}]}"#,
        &flat,
    )
    .unwrap_err();
    assert!(
        e.starts_with("/chains/0/end: the end bone's rest translation is zero"),
        "{e}"
    );
}
