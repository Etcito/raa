//! Benchmark: 24 characters of a rig (the MetaHuman skeleton when the file is readable, else a synthetic 342-bone tree)
//! with a blend1d locomotion layer, an upper-body masked layer, an additive layer, two two-bone arms and an aim chain.
//! `cargo run --release --example bench [mh_skel.json]` in bricks/anim (the clock is read here, never in a crate).
use raa_anim::{JsonValue, parse};
use raa_anim_graph::layered::{Armature, BakedClip, GOAL_DIRECTION, Goal, Graph, Instance, Trs};
use std::time::Instant;

fn field<'a>(v: &'a JsonValue, k: &str) -> Option<&'a JsonValue> {
    match v {
        JsonValue::Object(f) => f.iter().find(|(n, _)| n == k).map(|(_, v)| v),
        _ => None,
    }
}
fn num(v: Option<&JsonValue>) -> f32 {
    match v {
        Some(JsonValue::Number(x)) => *x as f32,
        _ => 0.0,
    }
}

fn load(path: &str) -> Option<Armature> {
    let v = parse(&std::fs::read_to_string(path).ok()?).ok()?;
    let JsonValue::Array(j) = field(&v, "joints")? else {
        return None;
    };
    let world = |x: &JsonValue| -> [f32; 3] {
        let w = field(x, "world_m");
        let at = |k: usize| match w {
            Some(JsonValue::Array(a)) => num(a.get(k)),
            _ => 0.0,
        };
        [at(0), at(1), at(2)]
    };
    let (mut names, mut parent, mut rest) = (vec![], vec![], vec![]);
    for x in j {
        let JsonValue::String(n) = field(x, "name")? else {
            return None;
        };
        names.push(n.clone());
        let p = num(field(x, "parent")) as i64;
        parent.push(if p < 0 { None } else { Some(p as usize) });
        let w = world(x);
        let pw = if p < 0 {
            [0.0; 3]
        } else {
            world(&j[p as usize])
        };
        rest.push(Trs {
            t: [w[0] - pw[0], w[1] - pw[1], w[2] - pw[2]],
            r: [0.0, 0.0, 0.0, 1.0],
            s: [1.0; 3],
        });
    }
    Armature::new(names, parent, rest).ok()
}

fn synthetic(n: usize) -> Armature {
    let names = (0..n).map(|i| format!("b{i}")).collect();
    let parent = (0..n)
        .map(|i| {
            if i == 0 {
                None
            } else {
                Some((if i > 8 { i / 3 } else { (i - 1) / 2 }).min(i - 1))
            }
        })
        .collect();
    let rest = (0..n)
        .map(|i| Trs {
            t: [0.0, 0.05 * (i % 3) as f32 + 0.02, 0.0],
            r: [0.0, 0.0, 0.0, 1.0],
            s: [1.0; 3],
        })
        .collect();
    Armature::new(names, parent, rest).unwrap()
}

fn clip(arm: &Armature, name: &str, seed: f32) -> BakedClip {
    let len = 60u32;
    let mut frames = vec![];
    for t in 0..=len {
        for b in 0..arm.len() {
            let a = 0.2 * ((t as f32 / len as f32) * 6.28 + b as f32 * 0.1 + seed).sin();
            let (s, c) = (a * 0.5).sin_cos();
            let k = 1.0 / (0.3f32 * 0.3 + 1.0 + 0.2 * 0.2).sqrt();
            let mut x = arm.rest[b];
            x.r = [0.3 * k * s, k * s, 0.2 * k * s, c];
            frames.push(x);
        }
    }
    BakedClip::new(name, 30.0, len, arm.len(), frames).unwrap()
}

fn main() {
    let path = std::env::args()
        .nth(1)
        .unwrap_or("/mnt/q/tarzan/tarzan-motion/refs/mh/mhc_base_male/mh_skel.json".into());
    let from_file = load(&path);
    let file = from_file.is_some();
    let arm = from_file.unwrap_or_else(|| synthetic(342));
    let has = |n: &str| arm.find(n).is_some();
    let (up, lo, hand, sp, head) = if has("upperarm_l") {
        ("upperarm_l", "lowerarm_l", "hand_l", "spine_02", "head")
    } else {
        ("b4", "b14", "b43", "b3", "b7")
    };
    let (up2, lo2, hand2) = if has("upperarm_r") {
        ("upperarm_r", "lowerarm_r", "hand_r")
    } else {
        ("b5", "b16", "b49")
    };
    let json = format!(
        r#"{{"format":"etcito.anim-graph","version":1,"params":[{{"name":"speed"}},{{"name":"phase"}},{{"name":"lean"}}],"goals":["l","r","aim"],
        "masks":[{{"name":"upper","entries":[{{"bone":"{sp}","subtree":true,"feather":2}}]}}],
        "layers":[{{"source":{{"kind":"blend1d","param":"speed","points":[{{"at":0,"clip":"a"}},{{"at":4,"clip":"b"}}]}},"timing":{{"param":"phase"}}}},
                  {{"source":{{"kind":"clip","clip":"b"}},"mask":"upper","weight":0.5}},
                  {{"source":{{"kind":"pose","clip":"a","phase":{{"param":"lean"}}}},"mode":"additive","mask":"upper","weight":0.5}}],
        "ik":[{{"kind":"twoBone","goal":"l","chain":["{up}","{lo}","{hand}"]}},{{"kind":"twoBone","goal":"r","chain":["{up2}","{lo2}","{hand2}"]}},
              {{"kind":"aim","goal":"aim","aimBone":"{head}","axis":[0,1,0],"bones":[{{"bone":"{sp}","weight":0.5,"limitDeg":40}},{{"bone":"{head}","weight":0.5,"limitDeg":60}}]}}]}}"#
    );
    let clips = [clip(&arm, "a", 0.0), clip(&arm, "b", 1.0)];
    let g = Graph::from_json(&json, &arm, &["a".into(), "b".into()]).unwrap();
    let mut insts: Vec<Instance> = (0..24).map(|_| Instance::new(&arm, &g)).collect();
    let goals = [
        Goal {
            weight: 1.0,
            flags: 0,
            pos: [0.4, 1.3, 0.3],
            pole: [0.0; 3],
        },
        Goal {
            weight: 1.0,
            flags: 0,
            pos: [-0.4, 1.3, 0.3],
            pole: [0.0; 3],
        },
        Goal {
            weight: 1.0,
            flags: GOAL_DIRECTION,
            pos: [1.0, 0.2, 0.3],
            pole: [0.0; 3],
        },
    ];
    println!(
        "bones {} (file {})",
        arm.len(),
        if file { "mh_skel.json" } else { "synthetic" }
    );
    for _ in 0..50 {
        for (i, inst) in insts.iter_mut().enumerate() {
            inst.evaluate(&g, &arm, &clips, &[2.0, i as f32 * 0.1, 0.5], &goals, 0.016)
                .unwrap();
        }
    }
    let frames = 500;
    let t0 = Instant::now();
    let mut sink = 0.0f32;
    for f in 0..frames {
        for (i, inst) in insts.iter_mut().enumerate() {
            inst.evaluate(
                &g,
                &arm,
                &clips,
                &[2.0 + (f as f32 * 0.01).sin(), (f + i) as f32 * 0.02, 0.5],
                &goals,
                0.016,
            )
            .unwrap();
            sink += inst.skin()[6][4];
        }
    }
    let per_frame = t0.elapsed().as_secs_f64() * 1000.0 / frames as f64;
    println!(
        "24 characters: {per_frame:.3} ms per frame ({:.1} us per character), checksum {sink}",
        per_frame * 1000.0 / 24.0
    );
}
