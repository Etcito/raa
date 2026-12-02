//! CPU pose check on a rig + clips of a game asset document (`sdfm.game-asset`): aim direction error, hand-to-target
//! error, legs unchanged by the upper-body passes. Writes the model-space bone positions of each scenario as JSON for
//! a contact sheet.
//! `cargo run --release --example pose_check -- <asset.json> <node> <profile.json> <graph.json> <out.json>`
use raa_anim::{Clip, JsonValue, Rig, parse, to_canonical_json};
use raa_anim_graph::layered::{
    Armature, BakedClip, GOAL_DIRECTION, GOAL_HAS_POLE, Goal, Graph, IkKind, Instance, Profile,
};

type V3 = [f32; 3];

fn field<'a>(v: &'a JsonValue, k: &str) -> &'a JsonValue {
    const NULL: JsonValue = JsonValue::Null;
    match v {
        JsonValue::Object(f) => f.iter().find(|(n, _)| n == k).map_or(&NULL, |(_, v)| v),
        _ => &NULL,
    }
}
fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn len(a: V3) -> f32 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}
fn norm(a: V3) -> V3 {
    let l = len(a);
    [a[0] / l, a[1] / l, a[2] / l]
}
fn qmul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}
fn qangle_between(a: [f32; 4], b: [f32; 4]) -> f32 {
    let r = qmul([-a[0], -a[1], -a[2], a[3]], b);
    2.0 * r[3].abs().clamp(0.0, 1.0).acos()
}
/// Angle between two directions.
fn angle(a: V3, b: V3) -> f32 {
    let (a, b) = (norm(a), norm(b));
    (a[0] * b[0] + a[1] * b[1] + a[2] * b[2])
        .clamp(-1.0, 1.0)
        .acos()
}
fn pos(m: &[f32; 16]) -> V3 {
    [m[12], m[13], m[14]]
}
/// The model-space direction of `axis` (a bone-local unit vector) for a bone matrix (columns normalised).
fn axis_dir(m: &[f32; 16], axis: V3) -> V3 {
    let col = |c: usize| norm([m[c * 4], m[c * 4 + 1], m[c * 4 + 2]]);
    let (x, y, z) = (col(0), col(1), col(2));
    [
        x[0] * axis[0] + y[0] * axis[1] + z[0] * axis[2],
        x[1] * axis[0] + y[1] * axis[1] + z[1] * axis[2],
        x[2] * axis[0] + y[2] * axis[1] + z[2] * axis[2],
    ]
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let read = |p: &str| std::fs::read_to_string(p).unwrap();
    let asset = parse(&read(&a[1])).unwrap();
    let node = field(field(field(&asset, "document"), "nodes"), &a[2]);
    let arm =
        Armature::from_raa(Rig::load(&to_canonical_json(field(node, "rig"))).unwrap()).unwrap();
    let (mut clips, mut names) = (vec![], vec![]);
    if let JsonValue::Array(list) = field(node, "clips") {
        for c in list {
            let JsonValue::String(n) = field(c, "name") else {
                panic!("clip without a name")
            };
            let clip = Clip::load(&to_canonical_json(c), &arm.rig).unwrap();
            clips.push(BakedClip::bake(&arm, n, &clip).unwrap());
            names.push(n.clone());
        }
    }
    let profile = Profile::from_json(&read(&a[3]), &arm).unwrap();
    let graph = Graph::from_json_with(&read(&a[4]), Some(&profile), &arm, &names).unwrap();
    let mut inst = Instance::new(&arm, &graph);
    let gi = |n: &str| graph.goals.iter().position(|g| g == n).unwrap();
    let ci = |n: &str| profile.chain_names.iter().position(|g| g == n).unwrap();
    let params = [1.4f32, 0.25];
    let mut sheet: Vec<String> = vec![];
    let dump = |sheet: &mut Vec<String>, label: &str, inst: &Instance| {
        let p: Vec<String> = inst
            .model()
            .iter()
            .map(|m| format!("[{},{},{}]", m[12], m[13], m[14]))
            .collect();
        sheet.push(format!(r#"{{"label":"{label}","pos":[{}]}}"#, p.join(",")));
    };
    let none = [Goal::OFF; 3];
    inst.evaluate(&graph, &arm, &clips, &params, &none, 0.0)
        .unwrap();
    let base_local: Vec<_> = inst.local().to_vec();
    dump(&mut sheet, "walk (no IK)", &inst);
    let bone = |n: &str| arm.find(n).unwrap();
    let deg = 57.29578f32;

    let IkKind::Aim {
        axis, bone: hand, ..
    } = &profile.chains[ci("aimArmR")]
    else {
        panic!("aimArmR is not an aim chain")
    };
    let mut worst_aim = 0.0f32;
    for (yaw, pitch) in [
        (0.0f32, 0.0f32),
        (0.5, 0.1),
        (-0.5, 0.2),
        (0.9, -0.2),
        (0.0, 0.5),
    ] {
        let dir = [
            yaw.sin() * pitch.cos(),
            pitch.sin(),
            yaw.cos() * pitch.cos(),
        ];
        let mut g = none;
        g[gi("aim")] = Goal {
            weight: 1.0,
            flags: GOAL_DIRECTION,
            pos: dir,
            pole: [0.0; 3],
        };
        inst.evaluate(&graph, &arm, &clips, &params, &g, 0.0)
            .unwrap();
        let err = angle(axis_dir(&inst.model()[*hand], *axis), dir);
        worst_aim = worst_aim.max(err);
        println!(
            "aim yaw {yaw:+.1} pitch {pitch:+.1}: error {:.3} deg",
            err * deg
        );
        if yaw == 0.5 {
            dump(&mut sheet, "walk + aim arm (yaw 0.5)", &inst)
        }
        for n in [
            "pelvis", "thigh_l", "calf_l", "thigh_r", "calf_r", "foot_l", "foot_r",
        ] {
            let b = bone(n);
            assert!(
                qangle_between(base_local[b].r, inst.local()[b].r) < 1e-3,
                "{n} changed"
            );
        }
    }
    let IkKind::Aim {
        axis: laxis,
        bone: lhead,
        ..
    } = &profile.chains[ci("aimBody")]
    else {
        panic!("aimBody is not an aim chain")
    };
    let mut g = none;
    let ldir = norm([-0.6, 0.1, 0.8]);
    g[gi("look")] = Goal {
        weight: 1.0,
        flags: GOAL_DIRECTION,
        pos: ldir,
        pole: [0.0; 3],
    };
    inst.evaluate(&graph, &arm, &clips, &params, &g, 0.0)
        .unwrap();
    let lerr = angle(axis_dir(&inst.model()[*lhead], *laxis), ldir);
    println!("look: error {:.3} deg", lerr * deg);
    dump(&mut sheet, "walk + look left", &inst);
    let shoulder = pos(&inst.model()[bone("upperarm_r")]);
    let mut worst_reach = 0.0f32;
    for off in [[0.1f32, -0.1, 0.4], [-0.2, 0.0, 0.35], [0.0, 0.2, 0.3]] {
        let target = add(shoulder, off);
        let mut g = none;
        g[gi("hand")] = Goal {
            weight: 1.0,
            flags: GOAL_HAS_POLE,
            pos: target,
            pole: add(target, [-0.5, -0.3, -0.3]),
        };
        inst.evaluate(&graph, &arm, &clips, &params, &g, 0.0)
            .unwrap();
        let e = len(sub(pos(&inst.model()[bone("hand_r")]), target));
        worst_reach = worst_reach.max(e);
        println!("reach {off:?}: hand error {e:.4} m");
    }
    dump(&mut sheet, "walk + hand reach", &inst);
    let mut g = none;
    for goal in ["aim", "look"] {
        g[gi(goal)] = Goal {
            weight: 1.0,
            flags: GOAL_DIRECTION,
            pos: norm([0.3, 0.1, 1.0]),
            pole: [0.0; 3],
        };
    }
    inst.evaluate(&graph, &arm, &clips, &[4.5, 0.6], &g, 0.0)
        .unwrap();
    dump(&mut sheet, "run + aim + look", &inst);
    println!(
        "RESULT worst aim {:.3} deg, worst reach {:.4} m, look {:.3} deg",
        worst_aim * deg,
        worst_reach,
        lerr * deg
    );
    let q = |s: &str| format!("\"{s}\"");
    let names_json: Vec<String> = arm.rig.bones.iter().map(|b| q(&b.name)).collect();
    let parents: Vec<String> = arm
        .rig
        .bones
        .iter()
        .map(|b| b.parent.map_or("null".into(), |p| p.to_string()))
        .collect();
    std::fs::write(
        &a[5],
        format!(
            r#"{{"names":[{}],"parent":[{}],"sheet":[{}]}}"#,
            names_json.join(","),
            parents.join(","),
            sheet.join(",")
        ),
    )
    .unwrap();
}
