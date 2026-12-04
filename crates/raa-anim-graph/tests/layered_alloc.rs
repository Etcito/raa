//! `Instance::evaluate` allocates nothing, on a 342-bone character with every feature in use; equal inputs give equal bits.
use raa_alloc_count::{CountingAlloc, allocations};
use raa_anim_graph::layered::{
    Armature, BakedClip, GOAL_DIRECTION, Goal, Graph, Instance, Profile, Trs,
};

#[global_allocator]
static COUNT: CountingAlloc = CountingAlloc;

/// The allocation counter is process-wide: the tests of this file run one at a time.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

const N: usize = 342;

fn rest(i: usize) -> Trs {
    Trs {
        t: [0.0, 0.05 * (i % 3) as f32 + 0.02, 0.0],
        r: [0.0, 0.0, 0.0, 1.0],
        s: [1.0; 3],
    }
}

fn armature() -> Armature {
    let names = (0..N).map(|i| format!("b{i}")).collect();
    let parent = (0..N)
        .map(|i| {
            if i == 0 {
                None
            } else {
                Some((if i > 8 { i / 3 } else { (i - 1) / 2 }).min(i - 1))
            }
        })
        .collect();
    Armature::new(names, parent, (0..N).map(rest).collect()).unwrap()
}

fn clip(arm: &Armature, name: &str, seed: f32) -> BakedClip {
    let len = 60u32;
    let mut frames = vec![];
    for t in 0..=len {
        for b in 0..arm.len() {
            let a = 0.2
                * ((t as f32 / len as f32) * std::f32::consts::TAU + b as f32 * 0.1 + seed).sin();
            let mut x = arm.rest[b];
            let (s, c) = (a * 0.5).sin_cos();
            let k = 1.0 / (0.09f32 + 1.0 + 0.04).sqrt();
            x.r = [0.3 * k * s, k * s, 0.2 * k * s, c];
            let l = (x.r[0] * x.r[0] + x.r[1] * x.r[1] + x.r[2] * x.r[2] + x.r[3] * x.r[3]).sqrt();
            x.r = x.r.map(|v| v / l);
            frames.push(x);
        }
    }
    BakedClip::new(name, 30.0, len, arm.len(), frames).unwrap()
}

const PROFILE: &str = r#"{"format":"etcito.anim-rig","version":1,"rig":"synthetic",
  "masks":[{"name":"upper","entries":[{"bone":"b3","subtree":true,"feather":2},{"bone":"b43","subtree":true,"weight":0}]}],
  "chains":[{"name":"armL","kind":"twoBone","bones":["b4","b14","b43"]},
            {"name":"aimBody","kind":"aim","aimBone":"b7","axis":[0,1,0],"bones":[{"bone":"b3","weight":0.5,"limitDeg":40},{"bone":"b7","weight":0.5,"limitDeg":60}]},
            {"name":"twL","kind":"twist","source":"b14","end":"b43","bones":[{"bone":"b42","weight":0.33},{"bone":"b44","weight":0.66}]},
            {"name":"twU","kind":"twist","source":"b4","end":"b14","driver":"source","bones":[{"bone":"b12","weight":0.6}]}]}"#;

const GRAPH: &str = r#"{"format":"etcito.anim-graph","version":1,"params":[{"name":"speed"},{"name":"phase"},{"name":"lean"}],"goals":["l","aim"],
  "layers":[{"source":{"kind":"blend1d","param":"speed","points":[{"at":0,"clip":"a"},{"at":4,"clip":"b"}]},"timing":{"param":"phase"}},
            {"source":{"kind":"clip","clip":"b"},"mask":"upper","weight":0.5},
            {"source":{"kind":"pose","clip":"a","phase":{"param":"lean"}},"mode":"additive","mask":"upper","weight":0.5}],
  "ik":[{"chain":"armL","goal":"l"},{"chain":"aimBody","goal":"aim"}]}"#;

fn goals() -> [Goal; 2] {
    [
        Goal {
            weight: 1.0,
            flags: 0,
            pos: [0.4, 1.3, 0.3],
            pole: [0.0; 3],
        },
        Goal {
            weight: 1.0,
            flags: GOAL_DIRECTION,
            pos: [1.0, 0.2, 0.3],
            pole: [0.0; 3],
        },
    ]
}

#[test]
fn evaluate_allocates_nothing_and_is_reproducible() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let arm = armature();
    let clips = [clip(&arm, "a", 0.0), clip(&arm, "b", 1.0)];
    let names = ["a".to_string(), "b".to_string()];
    let profile = Profile::from_json(PROFILE, &arm).unwrap();
    let graph = Graph::from_json_with(GRAPH, Some(&profile), &arm, &names).unwrap();
    let mut inst = Instance::new(&arm, &graph);
    let goals = goals();
    for f in 0..10 {
        inst.evaluate(
            &graph,
            &arm,
            &clips,
            &[2.0, f as f32 * 0.02, 0.5],
            &goals,
            0.016,
        )
        .unwrap();
    }
    let before = allocations();
    for f in 0..100 {
        inst.evaluate(
            &graph,
            &arm,
            &clips,
            &[2.0, f as f32 * 0.02, 0.5],
            &goals,
            0.016,
        )
        .unwrap();
    }
    assert_eq!(allocations() - before, 0, "evaluate allocated");

    // Two fresh instances fed the same inputs produce the same bits.
    let run = || {
        let mut i = Instance::new(&arm, &graph);
        for f in 0..20 {
            i.evaluate(
                &graph,
                &arm,
                &clips,
                &[1.5, f as f32 * 0.03, 0.2],
                &goals,
                0.016,
            )
            .unwrap();
        }
        i.skin()
            .iter()
            .flatten()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    };
    assert_eq!(run(), run());
    // The pass did something: the aimed bones moved away from the rest.
    assert!(inst.local()[7].r[..3].iter().any(|v| v.abs() > 1e-4));
    // Both twist chains ran (the profile's twist chains run when the graph has no `twists` field).
    assert_eq!(graph.twists.len(), 2);
}

const GRAPH_V2: &str = r#"{"format":"etcito.anim-graph","version":2,"params":[{"name":"x"},{"name":"y"},{"name":"go"}],
  "layers":[{"source":{"kind":"states","states":[
      {"name":"move","motion":{"kind":"blend2d","x":"x","y":"y","points":[{"at":[0,0],"clip":"a"},{"at":[1,0],"clip":"b"},{"at":[0,1],"clip":"b","yaw":90},{"at":[1,1],"clip":"a"}]}},
      {"name":"still","motion":{"kind":"pose","clip":"a","phase":0.5}}],
    "transitions":[{"from":"move","to":"still","when":[{"param":"go","op":"<","value":0.5}],"duration":0.1},
                   {"from":"still","to":"move","when":[{"param":"go","op":">=","value":0.5}],"duration":0.1}]}},
    {"source":{"kind":"blend2d","x":"y","y":"x","points":[{"at":[0,0],"clip":"a"},{"at":[2,0],"clip":"b"},{"at":[0,2],"clip":"a"}]},"mode":"additive","weight":0.5,"fade":0.2}]}"#;

#[test]
fn version_2_sources_allocate_nothing() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let arm = armature();
    let clips = [clip(&arm, "a", 0.0), clip(&arm, "b", 1.0)];
    let names = ["a".to_string(), "b".to_string()];
    let graph = Graph::from_json(GRAPH_V2, &arm, &names).unwrap();
    let mut inst = Instance::new(&arm, &graph);
    let input = |f: usize| [(f % 13) as f32 * 0.1, (f % 7) as f32 * 0.2 - 0.3, ((f / 9) % 2) as f32];
    for f in 0..20 {
        inst.evaluate(&graph, &arm, &clips, &input(f), &[], 0.016).unwrap();
    }
    let mut state = [0.0f32; 2 + 8 * 2];
    let before = allocations();
    for f in 0..200 {
        inst.evaluate(&graph, &arm, &clips, &input(f), &[], 0.016).unwrap();
        if f == 100 {
            inst.save_state(&mut state);
            inst.load_state(&state).unwrap();
        }
    }
    assert_eq!(allocations() - before, 0, "evaluate, save_state or load_state allocated");
}
