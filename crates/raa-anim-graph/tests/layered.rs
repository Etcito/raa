//! Evaluator tests of the layered module on a synthetic rig: mask blend, additive, weight identity, two-bone IK,
//! aim chain, native documents past the old bone cap. Ported from the engine's `ege-anim` test file.
use raa_anim_graph::layered::{
    Armature as Rig, BakedClip as Clip, GOAL_DIRECTION, GOAL_HAS_POLE, GOAL_POLE_MODEL, Goal, Graph, Instance, Trs,
};

type V3 = [f32; 3];
type Q = [f32; 4];
const QID: Q = [0.0, 0.0, 0.0, 1.0];
#[allow(dead_code)]
const IDENTITY: Trs = Trs {
    t: [0.0; 3],
    r: QID,
    s: [1.0; 3],
};

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn scale(a: V3, s: f32) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn len(a: V3) -> f32 {
    dot(a, a).sqrt()
}

fn norm(a: V3) -> V3 {
    let l = len(a);
    if l > 1e-9 {
        scale(a, 1.0 / l)
    } else {
        [0.0; 3]
    }
}

fn clamp(x: f32, lo: f32, hi: f32) -> f32 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

#[allow(dead_code)]
fn qmul(a: Q, b: Q) -> Q {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}

#[allow(dead_code)]
fn qconj(q: Q) -> Q {
    [-q[0], -q[1], -q[2], q[3]]
}

fn qnorm(q: Q) -> Q {
    let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if l > 1e-9 {
        [q[0] / l, q[1] / l, q[2] / l, q[3] / l]
    } else {
        QID
    }
}

fn qrot(q: Q, v: V3) -> V3 {
    let u = [q[0], q[1], q[2]];
    let t = scale(cross(u, v), 2.0);
    add(add(v, scale(t, q[3])), cross(u, t))
}

fn qaxis_angle(axis: V3, angle: f32) -> Q {
    let (s, c) = (angle * 0.5).sin_cos();
    let a = norm(axis);
    [a[0] * s, a[1] * s, a[2] * s, c]
}
fn qangle(q: Q) -> f32 {
    2.0 * clamp(q[3].abs(), 0.0, 1.0).acos()
}
fn qshortest(a: V3, b: V3) -> Q {
    let (a, b) = (norm(a), norm(b));
    if len(a) == 0.0 || len(b) == 0.0 {
        return QID;
    }
    let d = dot(a, b);
    if d < -0.999_999 {
        let side = if a[0].abs() < 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        return qaxis_angle(cross(a, side), std::f32::consts::PI);
    }
    let c = cross(a, b);
    qnorm([c[0], c[1], c[2], 1.0 + d])
}

fn mat_pos(m: &Mat) -> V3 {
    [m[12], m[13], m[14]]
}

fn mat_quat(m: &Mat) -> Q {
    let c0 = norm([m[0], m[1], m[2]]);
    let c1 = norm([m[4], m[5], m[6]]);
    let c2 = norm([m[8], m[9], m[10]]);
    let (m00, m10, m20) = (c0[0], c0[1], c0[2]);
    let (m01, m11, m21) = (c1[0], c1[1], c1[2]);
    let (m02, m12, m22) = (c2[0], c2[1], c2[2]);
    let tr = m00 + m11 + m22;
    let q = if tr > 0.0 {
        let s = (tr + 1.0).sqrt() * 2.0;
        [(m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s]
    } else if m00 > m11 && m00 > m22 {
        let s = (1.0 + m00 - m11 - m22).sqrt() * 2.0;
        [0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s]
    } else if m11 > m22 {
        let s = (1.0 + m11 - m00 - m22).sqrt() * 2.0;
        [(m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s]
    } else {
        let s = (1.0 + m22 - m00 - m11).sqrt() * 2.0;
        [(m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s]
    };
    qnorm(q)
}

type Mat = [f32; 16];

// bones: 0 root, 1 spine, 2 chest, 3 head, 4 upper, 5 lower, 6 hand (arm along +x from the chest), 7 thigh
fn rig() -> Rig {
    let t = |x: f32, y: f32, z: f32| Trs {
        t: [x, y, z],
        r: QID,
        s: [1.0; 3],
    };
    Rig::new(
        [
            "root", "spine", "chest", "head", "upper", "lower", "hand", "thigh",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect(),
        vec![
            None,
            Some(0),
            Some(1),
            Some(2),
            Some(2),
            Some(4),
            Some(5),
            Some(0),
        ],
        vec![
            t(0., 1., 0.),
            t(0., 0.4, 0.),
            t(0., 0.4, 0.),
            t(0., 0.3, 0.),
            t(0.2, 0.0, 0.),
            t(0.3, 0., 0.),
            t(0.3, 0., 0.),
            t(0.1, -0.1, 0.),
        ],
    )
    .unwrap()
}

/// A clip that is the rest pose except `rot` on the listed bones (constant over time).
fn clip(rig: &Rig, name: &str, rot: &[(usize, Q)], len: u32) -> Clip {
    let mut frames = Vec::new();
    for _ in 0..=len {
        for b in 0..rig.len() {
            let mut x = rig.rest[b];
            if let Some((_, q)) = rot.iter().find(|(i, _)| *i == b) {
                x.r = *q;
            }
            frames.push(x);
        }
    }
    Clip::new(name, 30.0, len, rig.len(), frames).unwrap()
}

fn names(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

fn graph(rig: &Rig, json: &str, clips: &[&str]) -> Graph {
    Graph::from_json(json, rig, &names(clips)).unwrap()
}

fn bone_pos(inst: &Instance, b: usize) -> V3 {
    mat_pos(&inst.model()[b])
}

#[test]
fn no_layers_gives_the_rest_pose_and_identity_skin() {
    let rig = rig();
    let g = graph(&rig, r#"{"format":"etcito.anim-graph","version":1}"#, &[]);
    let mut inst = Instance::new(&rig, &g);
    inst.evaluate(&g, &rig, &[], &[], &[], 0.016).unwrap();
    for b in 0..rig.len() {
        for (i, v) in inst.skin()[b].iter().enumerate() {
            let want = if i % 5 == 0 { 1.0 } else { 0.0 };
            assert!((v - want).abs() < 1e-5, "bone {b} elem {i}: {v}");
        }
    }
}

#[test]
fn mask_blend_applies_a_layer_only_inside_its_mask() {
    let rig = rig();
    let a = clip(&rig, "a", &[(1, qaxis_angle([0., 0., 1.], 0.3))], 10);
    let b = clip(
        &rig,
        "b",
        &[
            (2, qaxis_angle([0., 0., 1.], 0.6)),
            (4, qaxis_angle([0., 0., 1.], 0.5)),
            (7, qaxis_angle([0., 0., 1.], 0.9)),
        ],
        10,
    );
    let g = graph(
        &rig,
        r#"{"format":"etcito.anim-graph","version":1,
        "masks":[{"name":"upper","entries":[{"bone":"chest","subtree":true}]}],
        "layers":[{"name":"base","source":{"kind":"clip","clip":"a"}},
                  {"name":"top","source":{"kind":"clip","clip":"b"},"mask":"upper","weight":1}]}"#,
        &["a", "b"],
    );
    let mut inst = Instance::new(&rig, &g);
    inst.evaluate(&g, &rig, &[a, b], &[], &[], 0.0).unwrap();
    let l = inst.local();
    assert!((qangle(l[1].r) - 0.3).abs() < 1e-4, "spine keeps A");
    assert!((qangle(l[2].r) - 0.6).abs() < 1e-4, "chest takes B");
    assert!(
        (qangle(l[4].r) - 0.5).abs() < 1e-4,
        "upper arm (subtree) takes B"
    );
    assert!(
        qangle(l[7].r) < 1e-4,
        "thigh outside the mask stays at A's rest value, not B"
    );
}

#[test]
fn feather_ramps_the_mask_weight_down_the_subtree() {
    let rig = rig();
    let b = clip(
        &rig,
        "b",
        &[
            (2, qaxis_angle([0., 0., 1.], 0.8)),
            (4, qaxis_angle([0., 0., 1.], 0.8)),
            (5, qaxis_angle([0., 0., 1.], 0.8)),
        ],
        10,
    );
    let g = graph(
        &rig,
        r#"{"format":"etcito.anim-graph","version":1,
        "masks":[{"name":"m","entries":[{"bone":"chest","subtree":true,"feather":2}]}],
        "layers":[{"source":{"kind":"clip","clip":"b"},"mask":"m"}]}"#,
        &["b"],
    );
    // depth 0 -> 1/3, depth 1 (upper) -> 2/3, depth 2 (lower) -> 1
    assert_eq!(g.masks[0][2], 1.0 / 3.0);
    assert_eq!(g.masks[0][4], 2.0 / 3.0);
    assert_eq!(g.masks[0][5], 1.0);
    let mut inst = Instance::new(&rig, &g);
    inst.evaluate(&g, &rig, &[b], &[], &[], 0.0).unwrap();
    assert!((qangle(inst.local()[5].r) - 0.8).abs() < 1e-3);
    assert!(qangle(inst.local()[2].r) < 0.8 * 0.4);
}

#[test]
fn weight_zero_is_identity_and_weight_one_is_the_clip() {
    let rig = rig();
    let b = clip(&rig, "b", &[(1, qaxis_angle([0., 0., 1.], 0.7))], 10);
    let g = graph(
        &rig,
        r#"{"format":"etcito.anim-graph","version":1,"params":[{"name":"w"}],
        "layers":[{"source":{"kind":"clip","clip":"b"},"weight":{"param":"w"}}]}"#,
        &["b"],
    );
    let mut inst = Instance::new(&rig, &g);
    inst.evaluate(&g, &rig, std::slice::from_ref(&b), &[0.0], &[], 0.0)
        .unwrap();
    assert!(qangle(inst.local()[1].r) < 1e-6);
    inst.evaluate(&g, &rig, std::slice::from_ref(&b), &[1.0], &[], 0.0)
        .unwrap();
    assert!((qangle(inst.local()[1].r) - 0.7).abs() < 1e-5);
    inst.evaluate(&g, &rig, std::slice::from_ref(&b), &[0.5], &[], 0.0)
        .unwrap();
    assert!((qangle(inst.local()[1].r) - 0.35).abs() < 2e-3);
}

#[test]
fn additive_layer_adds_the_delta_from_the_first_frame() {
    let rig = rig();
    // base: spine at 0.3; additive clip: chest at 0.4 relative to its own first frame (rest) -> chest 0.4 on top of the base
    let a = clip(&rig, "a", &[(1, qaxis_angle([0., 0., 1.], 0.3))], 10);
    let add = clip(&rig, "add", &[(2, qaxis_angle([0., 0., 1.], 0.4))], 10);
    // an additive clip whose first frame already has the pose adds nothing: use a second clip with a constant offset
    let g = graph(
        &rig,
        r#"{"format":"etcito.anim-graph","version":1,
        "layers":[{"source":{"kind":"clip","clip":"a"}},
                  {"source":{"kind":"pose","clip":"add","phase":0.5},"mode":"additive","weight":1}]}"#,
        &["a", "add"],
    );
    let mut inst = Instance::new(&rig, &g);
    inst.evaluate(&g, &rig, &[a, add], &[], &[], 0.0).unwrap();
    // the pose source's reference is frame 0 = the same constant pose: the delta is identity, base kept
    assert!((qangle(inst.local()[1].r) - 0.3).abs() < 1e-4);
    assert!(
        qangle(inst.local()[2].r) < 1e-4,
        "constant clip: no delta from its first frame"
    );
}

#[test]
fn additive_with_a_moving_clip_adds_the_motion() {
    let rig = rig();
    // chest rotates 0 at tick 0 to 0.8 at tick 10
    let mut frames = Vec::new();
    for tick in 0..=10u32 {
        for b in 0..rig.len() {
            let mut x = rig.rest[b];
            if b == 2 {
                x.r = qaxis_angle([0., 0., 1.], 0.08 * tick as f32);
            }
            frames.push(x);
        }
    }
    let mv = Clip::new("mv", 30.0, 10, rig.len(), frames).unwrap();
    let base = clip(&rig, "a", &[(2, qaxis_angle([0., 0., 1.], 0.3))], 10);
    let g = graph(
        &rig,
        r#"{"format":"etcito.anim-graph","version":1,
        "layers":[{"source":{"kind":"clip","clip":"a"}},
                  {"source":{"kind":"pose","clip":"mv","phase":0.5},"mode":"additive","weight":1}]}"#,
        &["a", "mv"],
    );
    let mut inst = Instance::new(&rig, &g);
    inst.evaluate(&g, &rig, &[base, mv], &[], &[], 0.0).unwrap();
    assert!(
        (qangle(inst.local()[2].r) - 0.7).abs() < 1e-3,
        "0.3 base + 0.4 delta, got {}",
        qangle(inst.local()[2].r)
    );
}

#[test]
fn blend1d_interpolates_by_the_parameter() {
    let rig = rig();
    let w = clip(&rig, "walk", &[(1, qaxis_angle([0., 0., 1.], 0.2))], 10);
    let r = clip(&rig, "run", &[(1, qaxis_angle([0., 0., 1.], 0.6))], 10);
    let g = graph(
        &rig,
        r#"{"format":"etcito.anim-graph","version":1,"params":[{"name":"speed"}],
        "layers":[{"source":{"kind":"blend1d","param":"speed","points":[{"at":1,"clip":"walk"},{"at":5,"clip":"run"}]}}]}"#,
        &["walk", "run"],
    );
    let mut inst = Instance::new(&rig, &g);
    let clips = [w, r];
    for (p, want) in [(0.0, 0.2), (1.0, 0.2), (3.0, 0.4), (5.0, 0.6), (9.0, 0.6)] {
        inst.evaluate(&g, &rig, &clips, &[p], &[], 0.0).unwrap();
        assert!((qangle(inst.local()[1].r) - want).abs() < 2e-3, "speed {p}");
    }
}

fn arm_graph(rig: &Rig) -> Graph {
    graph(
        rig,
        r#"{"format":"etcito.anim-graph","version":1,"goals":["hand"],
        "ik":[{"kind":"twoBone","goal":"hand","chain":["upper","lower","hand"]}]}"#,
        &[],
    )
}

fn goal(pos: V3, pole: Option<V3>) -> Goal {
    Goal {
        weight: 1.0,
        flags: if pole.is_some() { GOAL_HAS_POLE } else { 0 },
        pos,
        pole: pole.unwrap_or([0.0; 3]),
    }
}

#[test]
fn two_bone_reaches_a_reachable_target() {
    let rig = rig();
    let g = arm_graph(&rig);
    let mut inst = Instance::new(&rig, &g);
    // the arm shoulder (upper) is at (0.2, 1.8, 0) in model space; reach 0.6 m
    for target in [
        [0.5, 1.5, 0.2],
        [0.2, 1.3, -0.1],
        [0.6, 2.0, 0.3],
        [0.0, 1.8, 0.4],
    ] {
        inst.evaluate(&g, &rig, &[], &[], &[goal(target, None)], 0.0)
            .unwrap();
        let tip = bone_pos(&inst, 6);
        assert!(
            len(sub(tip, target)) < 2e-3,
            "target {target:?} tip {tip:?}"
        );
        // bone lengths preserved
        let (a, b, c) = (bone_pos(&inst, 4), bone_pos(&inst, 5), tip);
        assert!((len(sub(b, a)) - 0.3).abs() < 1e-4 && (len(sub(c, b)) - 0.3).abs() < 1e-4);
    }
}

#[test]
fn two_bone_goal_rotation_turns_the_tip_and_keeps_it_on_the_target() {
    let rig = rig();
    let g = arm_graph(&rig);
    let mut inst = Instance::new(&rig, &g);
    let target = [0.5, 1.5, 0.2];
    let want: [f32; 4] = { let q = [0.3f32, 0.5, -0.2, 0.79]; let l = q.iter().map(|v| v * v).sum::<f32>().sqrt(); q.map(|v| v / l) };
    inst.set_goal_rotation(0, Some(want));
    inst.evaluate(&g, &rig, &[], &[], &[goal(target, None)], 0.0).unwrap();
    assert!(len(sub(bone_pos(&inst, 6), target)) < 2e-3, "the rotation keeps the tip on the target");
    let close = |q: [f32; 4]| (q[0] * want[0] + q[1] * want[1] + q[2] * want[2] + q[3] * want[3]).abs();
    assert!(close(mat_quat(&inst.model()[6])) > 0.9999, "the tip's model rotation is the goal rotation");
    // cleared: the tip keeps the layers' rotation again (differs from the goal rotation)
    inst.set_goal_rotation(0, None);
    assert_eq!(inst.goal_rotation(0), None);
    inst.evaluate(&g, &rig, &[], &[], &[goal(target, None)], 0.0).unwrap();
    assert!(close(mat_quat(&inst.model()[6])) < 0.999);
}

#[test]
fn goal_space_follows_the_posed_bone_in_the_same_evaluation() {
    let rig = rig();
    // a clip turns the head (index 3, not under the arm): the goal is given in the head's frame
    let turned = clip(&rig, "turn", &[(3, qaxis_angle(norm([0.2, 1.0, 0.3]), 0.7)), (1, qaxis_angle([0., 0., 1.], 0.2))], 4);
    let g = graph(
        &rig,
        r#"{"format":"etcito.anim-graph","version":1,"goals":["hand"],
        "layers":[{"name":"base","source":{"kind":"clip","clip":"turn"}}],
        "ik":[{"kind":"twoBone","goal":"hand","chain":["upper","lower","hand"]}]}"#,
        &["turn"],
    );
    let mut inst = Instance::new(&rig, &g);
    let local: V3 = [0.35, -0.25, 0.2];
    let local_rot = qnorm([0.1, 0.4, -0.2, 0.9]);
    inst.set_goal_space(0, Some(3));
    inst.set_goal_rotation(0, Some(local_rot));
    assert_eq!(inst.goal_space(0), Some(3));
    inst.evaluate(&g, &rig, &[turned.clone()], &[], &[goal(local, None)], 0.0).unwrap();
    let head = &inst.model()[3];
    let want = add(mat_pos(head), qrot(mat_quat(head), local));
    assert!(len(sub(bone_pos(&inst, 6), want)) < 2e-3, "the tip reaches the goal in the posed head frame");
    let wq = qmul(mat_quat(head), local_rot);
    let got = mat_quat(&inst.model()[6]);
    assert!((got[0] * wq[0] + got[1] * wq[1] + got[2] * wq[2] + got[3] * wq[3]).abs() > 0.9999, "the goal rotation is in the head frame too");
    // a model-space pole (GOAL_POLE_MODEL) with a bone-space position: the tip still reaches, the elbow bends toward it
    for side in [1.0f32, -1.0] {
        let pole = [0.45, 1.8, 0.6 * side];
        let gl = Goal { weight: 1.0, flags: GOAL_HAS_POLE | GOAL_POLE_MODEL, pos: local, pole };
        inst.evaluate(&g, &rig, &[turned.clone()], &[], &[gl], 0.0).unwrap();
        let head = &inst.model()[3];
        let want = add(mat_pos(head), qrot(mat_quat(head), local));
        assert!(len(sub(bone_pos(&inst, 6), want)) < 2e-3);
        assert!((bone_pos(&inst, 5)[2] - bone_pos(&inst, 4)[2]) * side > 0.0, "the elbow bends to the model-space pole side {side}");
    }
    inst.set_goal_space(0, None);
    inst.set_goal_space(1, Some(99));
    assert_eq!((inst.goal_space(0), inst.goal_space(1)), (None, None));
}

#[test]
fn two_bone_pole_picks_the_bend_side() {
    let rig = rig();
    let g = arm_graph(&rig);
    let mut inst = Instance::new(&rig, &g);
    let target = [0.65, 1.8, 0.0];
    for (pole, sign) in [([0.4, 1.8, 2.0], 1.0f32), ([0.4, 1.8, -2.0], -1.0)] {
        inst.evaluate(&g, &rig, &[], &[], &[goal(target, Some(pole))], 0.0)
            .unwrap();
        let elbow = bone_pos(&inst, 5);
        assert!(
            elbow[2] * sign > 0.05,
            "elbow {elbow:?} must bend towards the pole (z sign {sign})"
        );
        assert!(len(sub(bone_pos(&inst, 6), target)) < 2e-3);
    }
}

#[test]
fn two_bone_unreachable_target_extends_towards_it_and_weight_zero_is_identity() {
    let rig = rig();
    let g = arm_graph(&rig);
    let mut inst = Instance::new(&rig, &g);
    let far = [3.0, 1.8, 0.0];
    inst.evaluate(&g, &rig, &[], &[], &[goal(far, None)], 0.0)
        .unwrap();
    let tip = bone_pos(&inst, 6);
    assert!(
        (tip[0] - 0.8).abs() < 1e-2 && (tip[1] - 1.8).abs() < 1e-2,
        "extended along +x: {tip:?}"
    );
    let mut off = goal(far, None);
    off.weight = 0.0;
    inst.evaluate(&g, &rig, &[], &[], &[off], 0.0).unwrap();
    let rest_tip = bone_pos(&inst, 6);
    assert!(len(sub(rest_tip, [0.8, 1.8, 0.0])) < 1e-5 && qangle(inst.local()[4].r) < 1e-6);
    // half weight lands between rest and the solved pose
    let mut half = goal([0.2, 1.2, 0.0], None);
    half.weight = 0.5;
    inst.evaluate(&g, &rig, &[], &[], &[half], 0.0).unwrap();
    let a = qangle(inst.local()[4].r);
    inst.evaluate(&g, &rig, &[], &[], &[goal([0.2, 1.2, 0.0], None)], 0.0)
        .unwrap();
    let full = qangle(inst.local()[4].r);
    assert!(a > 0.2 * full && a < 0.9 * full, "half {a} full {full}");
}

fn aim_graph(rig: &Rig, limit: f32) -> Graph {
    graph(
        rig,
        &format!(
            r#"{{"format":"etcito.anim-graph","version":1,"goals":["aim"],
        "ik":[{{"kind":"aim","goal":"aim","aimBone":"head","axis":[0,0,-1],
          "bones":[{{"bone":"spine","weight":0.3,"limitDeg":{limit}}},{{"bone":"chest","weight":0.4,"limitDeg":{limit}}},{{"bone":"head","weight":0.3,"limitDeg":{limit}}}]}}]}}"#
        ),
        &[],
    )
}

#[test]
fn goal_axis_replaces_the_aim_chain_axis() {
    let rig = rig();
    let g = aim_graph(&rig, 90.0);
    let mut inst = Instance::new(&rig, &g);
    let axis = norm([1.0, 0.2, -0.3]);
    inst.set_goal_axis(0, Some([2.0, 0.4, -0.6]));
    let dir = norm([0.4, 0.3, -1.0]);
    inst.evaluate(&g, &rig, &[], &[], &[Goal { weight: 1.0, flags: GOAL_DIRECTION, pos: dir, pole: [0.0; 3] }], 0.0).unwrap();
    let pointed = norm(qrot(mat_quat(&inst.model()[3]), axis));
    assert!(qangle(qshortest(pointed, dir)) < 2e-3, "the given axis points at the goal");
    inst.set_goal_axis(0, Some([0.0; 3]));
    assert_eq!(inst.goal_axis(0), None);
}

fn aim_dir(inst: &Instance) -> V3 {
    norm(qrot(mat_quat(&inst.model()[3]), [0., 0., -1.]))
}

#[test]
fn aim_chain_points_the_axis_at_the_goal() {
    let rig = rig();
    let g = aim_graph(&rig, 90.0);
    let mut inst = Instance::new(&rig, &g);
    for dir in [
        [1.0, 0.0, -1.0],
        [-1.0, 0.3, -0.5],
        [0.0, 0.8, -1.0],
        [0.5, -0.4, -1.0],
    ] {
        let goal = Goal {
            weight: 1.0,
            flags: GOAL_DIRECTION,
            pos: dir,
            pole: [0.0; 3],
        };
        inst.evaluate(&g, &rig, &[], &[], &[goal], 0.0).unwrap();
        let err = qangle(qshortest(aim_dir(&inst), norm(dir)));
        assert!(err < 2e-3, "dir {dir:?} error {err} rad");
        // the share: every chain bone moved, the spine less than the sum
        assert!(qangle(inst.local()[1].r) > 0.0);
    }
    // a point goal
    let p = [2.0, 2.5, -3.0];
    inst.evaluate(
        &g,
        &rig,
        &[],
        &[],
        &[Goal {
            weight: 1.0,
            flags: 0,
            pos: p,
            pole: [0.0; 3],
        }],
        0.0,
    )
    .unwrap();
    let from = bone_pos(&inst, 3);
    assert!(qangle(qshortest(aim_dir(&inst), sub(p, from))) < 2e-3);
}

#[test]
fn aim_chain_respects_per_bone_limits_and_weight() {
    let rig = rig();
    let g = aim_graph(&rig, 10.0);
    let mut inst = Instance::new(&rig, &g);
    let dir = [1.0, 0.0, -0.2]; // about 79 degrees away: beyond 3 x 10 degrees
    inst.evaluate(
        &g,
        &rig,
        &[],
        &[],
        &[Goal {
            weight: 1.0,
            flags: GOAL_DIRECTION,
            pos: dir,
            pole: [0.0; 3],
        }],
        0.0,
    )
    .unwrap();
    let lim = (10.0f32 * 0.017453292) + 1e-3;
    for b in [1, 2, 3] {
        assert!(
            qangle(inst.local()[b].r) <= lim,
            "bone {b} {}",
            qangle(inst.local()[b].r)
        );
    }
    // the limit leaves a residual error: the chain could not reach it
    assert!(qangle(qshortest(aim_dir(&inst), norm(dir))) > 0.5);
    // weight 0 changes nothing
    let g2 = aim_graph(&rig, 90.0);
    let mut i2 = Instance::new(&rig, &g2);
    i2.evaluate(
        &g2,
        &rig,
        &[],
        &[],
        &[Goal {
            weight: 0.0,
            flags: GOAL_DIRECTION,
            pos: dir,
            pole: [0.0; 3],
        }],
        0.0,
    )
    .unwrap();
    assert!(i2.local().iter().all(|t| qangle(t.r) < 1e-6));
}

#[test]
fn layers_and_ik_compose_aim_over_a_mask_blended_walk() {
    let rig = rig();
    let walk = clip(
        &rig,
        "walk",
        &[
            (7, qaxis_angle([0., 0., 1.], 0.5)),
            (1, qaxis_angle([0., 0., 1.], 0.2)),
        ],
        20,
    );
    let g = graph(
        &rig,
        r#"{"format":"etcito.anim-graph","version":1,"goals":["aim"],
        "masks":[{"name":"legs","entries":[{"bone":"thigh","subtree":true}]}],
        "layers":[{"source":{"kind":"clip","clip":"walk"},"mask":"legs"}],
        "ik":[{"kind":"aim","goal":"aim","aimBone":"head","axis":[0,0,-1],
          "bones":[{"bone":"spine","weight":0.3},{"bone":"chest","weight":0.4},{"bone":"head","weight":0.3}]}]}"#,
        &["walk"],
    );
    let mut inst = Instance::new(&rig, &g);
    let dir = [0.7, 0.2, -1.0];
    inst.evaluate(
        &g,
        &rig,
        &[walk],
        &[],
        &[Goal {
            weight: 1.0,
            flags: GOAL_DIRECTION,
            pos: dir,
            pole: [0.0; 3],
        }],
        0.016,
    )
    .unwrap();
    assert!(
        (qangle(inst.local()[7].r) - 0.5).abs() < 1e-3,
        "legs follow the clip"
    );
    assert!(
        qangle(qshortest(aim_dir(&inst), norm(dir))) < 2e-3,
        "upper body aims"
    );
}

#[test]
fn bad_graph_references_are_refused_with_a_pointer() {
    let rig = rig();
    let e = Graph::from_json(r#"{"format":"etcito.anim-graph","version":1,"layers":[{"source":{"kind":"clip","clip":"nope"}}]}"#, &rig, &[]).unwrap_err();
    assert!(e.starts_with("/layers/0/source/clip"), "{e}");
    let e = Graph::from_json(r#"{"format":"etcito.anim-graph","version":1,"masks":[{"name":"m","entries":[{"bone":"zzz"}]}]}"#, &rig, &[]).unwrap_err();
    assert!(e.starts_with("/masks/0/entries/0/bone"), "{e}");
}

#[test]
fn a_graph_loads_up_to_the_parameter_limit_and_names_it_past() {
    use raa_anim_graph::layered::MAX_PARAMS;
    let rig = rig();
    let json = |n: usize| {
        let params: Vec<String> = (0..n).map(|i| format!(r#"{{"name":"p{i}","default":{i}}}"#)).collect();
        format!(r#"{{"format":"etcito.anim-graph","version":1,"params":[{}]}}"#, params.join(","))
    };
    for n in [17, 40, MAX_PARAMS] {
        let g = Graph::from_json(&json(n), &rig, &[]).unwrap_or_else(|e| panic!("{n} params: {e}"));
        assert_eq!(g.params.len(), n);
        assert_eq!(g.defaults[n - 1], (n - 1) as f32);
    }
    let e = Graph::from_json(&json(MAX_PARAMS + 1), &rig, &[]).unwrap_err().to_string();
    assert!(e.contains(&format!("at most {MAX_PARAMS}")) && e.contains("parameter limit"), "{e}");
}

#[test]
fn a_parameter_past_slot_16_drives_its_layer() {
    let rig = rig();
    let a = clip(&rig, "a", &[(1, qaxis_angle([0., 0., 1.], 0.4))], 4);
    let params: Vec<String> = (0..31).map(|i| format!(r#"{{"name":"p{i}","default":0}}"#)).collect();
    let g = graph(
        &rig,
        &format!(r#"{{"format":"etcito.anim-graph","version":1,"params":[{}],
        "layers":[{{"name":"base","source":{{"kind":"clip","clip":"a"}},"weight":{{"param":"p30"}}}}]}}"#, params.join(",")),
        &["a"],
    );
    let mut inst = Instance::new(&rig, &g);
    let mut p = vec![0.0f32; 31];
    p[30] = 1.0;
    inst.evaluate(&g, &rig, &[a.clone()], &p, &[], 0.0).unwrap();
    assert!((qangle(inst.local()[1].r) - 0.4).abs() < 1e-4, "p30 = 1 applies the layer");
    p[30] = 0.0;
    inst.evaluate(&g, &rig, &[a], &p, &[], 0.0).unwrap();
    assert!(qangle(inst.local()[1].r) < 1e-4, "p30 = 0 leaves the rest pose");
}

#[test]
fn a_goal_past_slot_4_drives_its_own_two_bone_pass() {
    // six goals (the old limit was 4); goal 5 ('use', slot 4) owns the arm's two-bone pass, the others are unused
    let rig = rig();
    let g = graph(
        &rig,
        r#"{"format":"etcito.anim-graph","version":1,"goals":["look","aim","hand","support","use","spare"],
        "ik":[{"kind":"twoBone","goal":"use","chain":["upper","lower","hand"]}]}"#,
        &[],
    );
    assert_eq!(g.goals.len(), 6);
    let mut inst = Instance::new(&rig, &g);
    let rest = bone_pos(&{
        let mut i = Instance::new(&rig, &g);
        i.evaluate(&g, &rig, &[], &[], &[], 0.0).unwrap();
        i
    }, 6);
    let target = [0.5, 1.5, 0.2];
    let off = Goal::OFF;
    let mut goals = [off; 6];
    goals[4] = goal(target, None);
    inst.evaluate(&g, &rig, &[], &[], &goals, 0.0).unwrap();
    let tip = bone_pos(&inst, 6);
    assert!(len(sub(tip, target)) < 2e-3, "goal 5 moves the hand onto its target: {tip:?}");
    assert!(len(sub(tip, rest)) > 0.05, "the hand left its rest position");
    // the same target on another slot (with slot 4 off) leaves the arm at rest
    let mut other = [off; 6];
    other[2] = goal(target, None);
    inst.evaluate(&g, &rig, &[], &[], &other, 0.0).unwrap();
    assert!(len(sub(bone_pos(&inst, 6), rest)) < 1e-4, "only goal 'use' drives the pass");
    // per-goal state (rotation, space, axis) is kept for the slots past 4
    inst.set_goal_space(7, Some(3));
    inst.set_goal_rotation(7, Some([0.0, 0.0, 0.0, 1.0]));
    assert_eq!((inst.goal_space(7), inst.goal_rotation(7)), (Some(3), Some([0.0, 0.0, 0.0, 1.0])));
}

#[test]
fn a_graph_loads_up_to_the_goal_limit_and_names_it_past() {
    use raa_anim_graph::layered::MAX_GOALS;
    assert_eq!(MAX_GOALS, 8);
    let rig = rig();
    let json = |n: usize| {
        let goals: Vec<String> = (0..n).map(|i| format!(r#""g{i}""#)).collect();
        format!(r#"{{"format":"etcito.anim-graph","version":1,"goals":[{}]}}"#, goals.join(","))
    };
    for n in [5, 6, MAX_GOALS] {
        let g = Graph::from_json(&json(n), &rig, &[]).unwrap_or_else(|e| panic!("{n} goals: {e}"));
        assert_eq!(g.goals.len(), n);
    }
    let e = Graph::from_json(&json(9), &rig, &[]).unwrap_err().to_string();
    assert!(e.starts_with("/goals") && e.contains("9 goals") && e.contains("at most 8") && e.contains("goal limit"), "{e}");
}

#[test]
fn a_blend1d_with_ten_points_picks_the_clips_around_the_value() {
    // ten points (the old limit was 8): point i at i turns bone 1 by 0.05 (i + 1) about z
    let rig = rig();
    let names: Vec<String> = (0..10).map(|i| format!("c{i}")).collect();
    let clips: Vec<Clip> = (0..10).map(|i| clip(&rig, &names[i], &[(1, qaxis_angle([0., 0., 1.], 0.05 * (i + 1) as f32))], 4)).collect();
    let points: Vec<String> = (0..10).map(|i| format!(r#"{{"at":{i},"clip":"c{i}"}}"#)).collect();
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let g = graph(
        &rig,
        &format!(r#"{{"format":"etcito.anim-graph","version":1,"params":[{{"name":"cover"}}],
        "layers":[{{"source":{{"kind":"blend1d","param":"cover","points":[{}]}}}}]}}"#, points.join(",")),
        &refs,
    );
    let mut inst = Instance::new(&rig, &g);
    // between points 9 and 10 (at 8 and 9), at a point, and past the last
    for (p, want) in [(8.5, 0.475), (8.0, 0.45), (8.8, 0.49), (9.0, 0.5), (12.0, 0.5), (3.0, 0.2)] {
        inst.evaluate(&g, &rig, &clips, &[p], &[], 0.0).unwrap();
        assert!((qangle(inst.local()[1].r) - want).abs() < 2e-3, "cover {p}: {}", qangle(inst.local()[1].r));
    }
}

#[test]
fn a_blend1d_past_the_point_limit_is_refused_with_the_limit() {
    use raa_anim_graph::layered::MAX_BLEND_POINTS;
    assert_eq!(MAX_BLEND_POINTS, 16);
    let rig = rig();
    let json = |n: usize| {
        let points: Vec<String> = (0..n).map(|i| format!(r#"{{"at":{i},"clip":"a"}}"#)).collect();
        format!(
            r#"{{"format":"etcito.anim-graph","version":1,"params":[{{"name":"x"}}],
            "layers":[{{"source":{{"kind":"blend1d","param":"x","points":[{}]}}}}]}}"#,
            points.join(",")
        )
    };
    Graph::from_json(&json(MAX_BLEND_POINTS), &rig, &names(&["a"])).unwrap_or_else(|e| panic!("16 points: {e}"));
    let e = Graph::from_json(&json(17), &rig, &names(&["a"])).unwrap_err().to_string();
    assert!(e.contains("/points") && e.contains("17 points") && e.contains("16") && e.contains("blend point limit"), "{e}");
}
