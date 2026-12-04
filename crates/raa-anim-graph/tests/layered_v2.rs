//! `etcito.anim-graph` version 2: the `blend2d` and `states` layer sources, the version handling (version 1 files load
//! and evaluate unchanged) and the instance state (`save_state` / `load_state`: snapshot, restore, rollback).
use raa_anim_graph::layered::{Armature as Rig, BakedClip as Clip, Graph, Instance, MachineState, Profile, Trs};

type Q = [f32; 4];
const QID: Q = [0.0, 0.0, 0.0, 1.0];

fn rig() -> Rig {
    let t = |y: f32| Trs { t: [0.0, y, 0.0], r: QID, s: [1.0; 3] };
    Rig::new(vec!["root".into(), "spine".into()], vec![None, Some(0)], vec![t(1.0), t(0.4)]).unwrap()
}

fn rz(angle: f32) -> Q {
    let (s, c) = (angle * 0.5).sin_cos();
    [0.0, 0.0, s, c]
}

/// The spine turned about Z by `angle(tick)` at every tick of a `len`-tick clip (30 Hz).
fn clip(rig: &Rig, name: &str, len: u32, angle: impl Fn(u32) -> f32) -> Clip {
    let mut frames = Vec::new();
    for tick in 0..=len {
        frames.push(rig.rest[0]);
        let mut x = rig.rest[1];
        x.r = rz(angle(tick));
        frames.push(x);
    }
    Clip::new(name, 30.0, len, rig.len(), frames).unwrap()
}

fn spine(inst: &Instance) -> f32 {
    let q = inst.local()[1].r;
    2.0 * q[2].atan2(q[3])
}

fn names(n: &[&str]) -> Vec<String> {
    n.iter().map(|s| s.to_string()).collect()
}

fn graph(rig: &Rig, json: &str, clips: &[&str]) -> Graph {
    Graph::from_json(json, rig, &names(clips)).unwrap()
}

fn refusal(rig: &Rig, json: &str, clips: &[&str]) -> String {
    Graph::from_json(json, rig, &names(clips)).unwrap_err()
}

fn bits(inst: &Instance) -> Vec<u32> {
    inst.skin().iter().flatten().map(|v| v.to_bits()).collect()
}

const GRID: &str = r#"{"format":"etcito.anim-graph","version":2,"params":[{"name":"x"},{"name":"y"}],
  "layers":[{"source":{"kind":"blend2d","x":"x","y":"y","points":[
    {"at":[0,0],"clip":"a"},{"at":[1,0],"clip":"b"},{"at":[0,1],"clip":"c"},{"at":[1,1],"clip":"d"}]}}]}"#;

#[test]
fn version_1_files_load_unchanged_and_version_2_sources_need_version_2() {
    let rig = rig();
    let clips = [clip(&rig, "a", 10, |t| t as f32 * 0.05), clip(&rig, "b", 20, |_| 0.7)];
    let v1 = r#"{"format":"etcito.anim-graph","version":1,"params":[{"name":"s"}],
      "layers":[{"source":{"kind":"blend1d","param":"s","points":[{"at":0,"clip":"a"},{"at":1,"clip":"b"}]},"fade":0.1}]}"#;
    let v2 = v1.replace(r#""version":1"#, r#""version":2"#);
    let (g1, g2) = (graph(&rig, v1, &["a", "b"]), graph(&rig, &v2, &["a", "b"]));
    assert_eq!(g1, g2, "a version 1 graph resolves to the same graph as version 2");
    let (mut i1, mut i2) = (Instance::new(&rig, &g1), Instance::new(&rig, &g2));
    for f in 0..30 {
        let s = [(f as f32 * 0.07).fract()];
        i1.evaluate(&g1, &rig, &clips, &s, &[], 0.016).unwrap();
        i2.evaluate(&g2, &rig, &clips, &s, &[], 0.016).unwrap();
        assert_eq!(bits(&i1), bits(&i2));
    }
    let e = refusal(&rig, &GRID.replace(r#""version":2"#, r#""version":1"#), &["a", "b", "c", "d"]);
    assert!(e.starts_with("/layers/0/source/kind: 'blend2d' needs version 2"), "{e}");
    let e = refusal(&rig, &GRID.replace(r#""version":2"#, r#""version":3"#), &["a", "b", "c", "d"]);
    assert_eq!(e, "/version: expected 1 to 2");
    let e = Profile::from_json(r#"{"format":"etcito.anim-rig","version":2}"#, &rig).unwrap_err();
    assert_eq!(e, "/version: expected 1");
}

#[test]
fn blend2d_is_barycentric_in_its_delaunay_triangle_and_projects_outside_the_hull() {
    let rig = rig();
    let clips = [
        clip(&rig, "a", 10, |_| 0.0),
        clip(&rig, "b", 10, |_| 0.4),
        clip(&rig, "c", 10, |_| 0.8),
        clip(&rig, "d", 10, |_| 1.2),
    ];
    let g = graph(&rig, GRID, &["a", "b", "c", "d"]);
    let mut inst = Instance::new(&rig, &g);
    let at = |inst: &mut Instance, x: f32, y: f32| {
        inst.evaluate(&g, &rig, &clips, &[x, y], &[], 0.0).unwrap();
        spine(inst)
    };
    // A point weighs 1.
    for (x, y, want) in [(0.0, 0.0, 0.0), (1.0, 0.0, 0.4), (0.0, 1.0, 0.8), (1.0, 1.0, 1.2)] {
        assert!((at(&mut inst, x, y) - want).abs() < 1e-5, "point ({x}, {y})");
    }
    // On an edge: the two end points; inside: three points (angles about one axis blend nearly linearly).
    assert!((at(&mut inst, 0.5, 0.0) - 0.2).abs() < 0.01);
    assert!((at(&mut inst, 0.0, 0.5) - 0.4).abs() < 0.01);
    let mid = at(&mut inst, 0.25, 0.25);
    assert!((mid - 0.3).abs() < 0.02, "barycentric (0.5 a, 0.25 b, 0.25 c): {mid}");
    // Outside the hull: the projection onto the nearest hull edge.
    assert!((at(&mut inst, 2.0, 0.0) - at(&mut inst, 1.0, 0.0)).abs() < 1e-6);
    assert!((at(&mut inst, 0.5, -3.0) - 0.2).abs() < 0.01);
    // Continuous across the shared diagonal of the two triangles.
    let (p, q) = (at(&mut inst, 0.5 - 1e-4, 0.5 - 1e-4), at(&mut inst, 0.5 + 1e-4, 0.5 + 1e-4));
    assert!((p - q).abs() < 1e-3, "{p} vs {q}");
    // Deterministic: two instances, same bits.
    let mut other = Instance::new(&rig, &g);
    at(&mut other, 0.3, 0.6);
    at(&mut inst, 0.3, 0.6);
    assert_eq!(bits(&inst), bits(&other));
}

#[test]
fn blend2d_points_share_one_phase_with_blended_durations() {
    let rig = rig();
    // The same normalized curve in all three clips (angle = phase), durations 10 and 30 ticks.
    let ramp = |len: u32| move |t: u32| t as f32 / len as f32;
    let clips = [clip(&rig, "short", 10, ramp(10)), clip(&rig, "long", 30, ramp(30)), clip(&rig, "c", 30, ramp(30))];
    let g = graph(
        &rig,
        r#"{"format":"etcito.anim-graph","version":2,"params":[{"name":"x"},{"name":"y"}],
      "layers":[{"loop":false,"source":{"kind":"blend2d","x":"x","y":"y","points":[
        {"at":[0,0],"clip":"short"},{"at":[1,0],"clip":"long"},{"at":[0,1],"clip":"c"}]}}]}"#,
        &["short", "long", "c"],
    );
    let mut inst = Instance::new(&rig, &g);
    inst.evaluate(&g, &rig, &clips, &[0.5, 0.0], &[], 0.1).unwrap();
    // seconds = 0.5 * 1/3 + 0.5 * 1 = 2/3: the phase advanced 0.1 / (2/3) = 0.15.
    assert!((spine(&inst) - 0.15).abs() < 2e-3, "{}", spine(&inst));
}

#[test]
fn blend2d_refusals_keep_a_pointer() {
    let rig = rig();
    let c = ["a", "b", "c"];
    let doc = |points: &str| {
        format!(
            r#"{{"format":"etcito.anim-graph","version":2,"params":[{{"name":"x"}},{{"name":"y"}}],
          "layers":[{{"source":{{"kind":"blend2d","x":"x","y":"y","points":[{points}]}}}}]}}"#
        )
    };
    let e = refusal(&rig, &doc(r#"{"at":[0,0],"clip":"a"},{"at":[1,0],"clip":"b"}"#), &c);
    assert!(e.starts_with("/layers/0/source/points: 2 points: 3 to 16"), "{e}");
    let e = refusal(&rig, &doc(r#"{"at":[0,0],"clip":"a"},{"at":[1,0],"clip":"b"},{"at":[2,0],"clip":"c"}"#), &c);
    assert!(e.starts_with("/layers/0/source/points: 2D points must span an area"), "{e}");
    let e = refusal(&rig, &doc(r#"{"at":[0,0],"clip":"a"},{"at":[0,0],"clip":"b"},{"at":[2,0],"clip":"c"}"#), &c);
    assert!(e.contains("distinct"), "{e}");
    let e = refusal(&rig, &doc(r#"{"at":[0],"clip":"a"},{"at":[1,0],"clip":"b"},{"at":[0,1],"clip":"c"}"#), &c);
    assert_eq!(e, "/layers/0/source/points/0/at: expected [x, y]");
    let e = refusal(&rig, &doc(r#"{"at":[0,0],"clip":"a"},{"at":[1,0],"clip":"b"},{"at":[0,1],"clip":"zz"}"#), &c);
    assert_eq!(e, "/layers/0/source/points/2/clip: no clip 'zz' provided");
    let e = refusal(
        &rig,
        &doc(r#"{"at":[0,0],"clip":"a"},{"at":[1,0],"clip":"b"},{"at":[0,1],"clip":"c"}"#).replace(r#""y":"y""#, r#""y":"q""#),
        &c,
    );
    assert_eq!(e, "/layers/0/source/y: unknown parameter 'q'");
}

const MACHINE: &str = r#"{"format":"etcito.anim-graph","version":2,"params":[{"name":"speed"},{"name":"hit"}],
  "layers":[{"source":{"kind":"states","initial":"idle","states":[
      {"name":"idle","motion":{"kind":"clip","clip":"idle"}},
      {"name":"run","motion":{"kind":"clip","clip":"run"}},
      {"name":"hit","motion":{"kind":"clip","clip":"hit"},"loop":false}],
    "transitions":[
      {"from":"*","to":"hit","when":[{"param":"hit","op":">","value":0.5}],"duration":0},
      {"from":"idle","to":"run","when":[{"param":"speed","op":">","value":0.5}],"duration":0.2},
      {"from":"run","to":"idle","when":[{"param":"speed","op":"<=","value":0.5}],"duration":0},
      {"from":"hit","to":"idle","exit":1,"duration":0.1}]}}]}"#;

fn machine_clips(rig: &Rig) -> [Clip; 3] {
    [clip(rig, "idle", 30, |_| 0.0), clip(rig, "run", 30, |_| 0.8), clip(rig, "hit", 10, |_| -0.5)]
}

#[test]
fn a_state_machine_switches_on_conditions_with_a_cross_fade() {
    let rig = rig();
    let clips = machine_clips(&rig);
    let g = graph(&rig, MACHINE, &["idle", "run", "hit"]);
    let mut inst = Instance::new(&rig, &g);
    let step = |inst: &mut Instance, speed: f32, hit: f32, dt: f32| {
        inst.evaluate(&g, &rig, &clips, &[speed, hit], &[], dt).unwrap();
        spine(inst)
    };
    assert!(step(&mut inst, 0.0, 0.0, 0.1).abs() < 1e-5);
    assert_eq!(inst.machine_state(0).map(|m| m.current), Some(0));
    // The transition fires: the fade starts on the previous state's pose, half way after half its duration, done after it.
    assert!(step(&mut inst, 1.0, 0.0, 0.1).abs() < 1e-5);
    let m = inst.machine_state(0).unwrap();
    assert_eq!((m.current, m.previous, m.duration), (1, Some(0), 0.2));
    assert!((step(&mut inst, 1.0, 0.0, 0.1) - 0.4).abs() < 0.02);
    assert!((step(&mut inst, 1.0, 0.0, 0.1) - 0.8).abs() < 1e-5);
    assert_eq!(inst.machine_state(0).unwrap().previous, None);
    // A cut (duration 0) switches in the same frame.
    assert!(step(&mut inst, 0.0, 0.0, 0.1).abs() < 1e-5);
    // An any-state transition listed first wins; the one-shot state leaves at its end (exit 1), not before.
    assert!((step(&mut inst, 1.0, 1.0, 0.1) + 0.5).abs() < 1e-5);
    assert_eq!(inst.machine_state(0).unwrap().current, 2);
    assert!((step(&mut inst, 1.0, 0.0, 0.2) + 0.5).abs() < 1e-5, "phase 0.6 of the one-shot");
    step(&mut inst, 1.0, 0.0, 0.2);
    let m = inst.machine_state(0).unwrap();
    assert_eq!((m.current, m.previous), (0, Some(2)), "left at its end, fading from it");
    // A layer that is not a machine has no machine state.
    assert_eq!(Instance::new(&rig, &graph(&rig, GRID, &["a", "b", "c", "d"])).machine_state(0), None);
}

#[test]
fn a_synced_transition_keeps_the_phase_and_states_can_blend() {
    let rig = rig();
    let ramp = |t: u32| t as f32 / 30.0;
    let clips = [clip(&rig, "walk", 30, ramp), clip(&rig, "run", 30, ramp), clip(&rig, "lean", 30, |_| 0.6)];
    let g = graph(
        &rig,
        r#"{"format":"etcito.anim-graph","version":2,"params":[{"name":"speed"}],
      "layers":[{"source":{"kind":"states","states":[
          {"name":"walk","motion":{"kind":"clip","clip":"walk"}},
          {"name":"run","motion":{"kind":"blend1d","param":"speed","points":[{"at":1,"clip":"run"},{"at":3,"clip":"run"}]},"rate":2}],
        "transitions":[{"from":"walk","to":"run","when":[{"param":"speed","op":">=","value":1}],"duration":0,"sync":true}]}}]}"#,
        &["walk", "run", "lean"],
    );
    let mut inst = Instance::new(&rig, &g);
    inst.evaluate(&g, &rig, &clips, &[0.0], &[], 0.3).unwrap();
    assert!((spine(&inst) - 0.3).abs() < 2e-3);
    inst.evaluate(&g, &rig, &clips, &[1.0], &[], 0.3).unwrap();
    assert!((spine(&inst) - 0.6).abs() < 2e-3, "run starts at walk's phase: {}", spine(&inst));
    inst.evaluate(&g, &rig, &clips, &[1.0], &[], 0.1).unwrap();
    assert!((spine(&inst) - 0.8).abs() < 2e-3, "the run state's rate 2: {}", spine(&inst));
}

#[test]
fn machine_refusals_keep_a_pointer() {
    let rig = rig();
    let c = ["idle", "run", "hit"];
    let e = refusal(&rig, &MACHINE.replace(r#""to":"run","when""#, r#""to":"walk","when""#), &c);
    assert_eq!(e, "/layers/0/source/transitions/1/to: no state 'walk'");
    let e = refusal(&rig, &MACHINE.replace(r#"{"name":"run""#, r#"{"name":"idle""#), &c);
    assert!(e.starts_with("/layers/0/source/states/1/name: duplicate"), "{e}");
    let e = refusal(&rig, &MACHINE.replace(r#""op":"<=""#, r#""op":"=<""#), &c);
    assert_eq!(e, "/layers/0/source/transitions/2/when/0/op: expected >, >=, <, <=, == or !=");
    let e = refusal(&rig, &MACHINE.replace(r#""from":"hit","to":"idle""#, r#""from":"idle","to":"idle""#), &c);
    assert_eq!(e, "/layers/0/source/transitions/3/to: a transition to the state it leaves");
    let e = refusal(&rig, &MACHINE.replace(r#""exit":1"#, r#""exit":2"#), &c);
    assert_eq!(e, "/layers/0/source/transitions/3/exit: expected a phase from 0 to 1");
    let e = refusal(
        &rig,
        &MACHINE.replace(r#""motion":{"kind":"clip","clip":"run"}"#, r#""motion":{"kind":"states","states":[]}"#),
        &c,
    );
    assert_eq!(e, "/layers/0/source/states/1/motion/kind: a state's motion cannot be another state machine");
    let e = refusal(&rig, &MACHINE.replace(r#""initial":"idle""#, r#""initial":"nope""#), &c);
    assert_eq!(e, "/layers/0/source/initial: no state 'nope'");
}

#[test]
fn save_and_load_state_replay_bit_identically() {
    let rig = rig();
    let clips = [
        clip(&rig, "idle", 30, |t| 0.01 * t as f32),
        clip(&rig, "run", 24, |t| 0.5 + 0.02 * t as f32),
        clip(&rig, "hit", 10, |t| -0.03 * t as f32),
    ];
    let json = r#"{"format":"etcito.anim-graph","version":2,"params":[{"name":"speed"},{"name":"hit"},{"name":"w"}],
      "layers":[{"source":{"kind":"states","states":[
          {"name":"idle","motion":{"kind":"clip","clip":"idle"}},
          {"name":"run","motion":{"kind":"clip","clip":"run"}},
          {"name":"hit","motion":{"kind":"clip","clip":"hit"},"loop":false}],
        "transitions":[
          {"to":"hit","when":[{"param":"hit","op":">","value":0.5}],"duration":0.05},
          {"from":"idle","to":"run","when":[{"param":"speed","op":">","value":0.5}],"duration":0.3},
          {"from":"run","to":"idle","when":[{"param":"speed","op":"<","value":0.5}],"duration":0.25},
          {"from":"hit","to":"idle","exit":1,"duration":0.1}]}},
        {"source":{"kind":"clip","clip":"run"},"weight":{"param":"w"},"fade":0.3,"mode":"additive"}]}"#;
    let g = graph(&rig, json, &["idle", "run", "hit"]);
    let input = |f: usize| [((f / 7) % 2) as f32, if f % 23 == 5 { 1.0 } else { 0.0 }, ((f / 11) % 2) as f32];
    let mut inst = Instance::new(&rig, &g);
    for f in 0..40 {
        inst.evaluate(&g, &rig, &clips, &input(f), &[], 1.0 / 60.0).unwrap();
    }
    let mut saved = vec![0.0; inst.state_len()];
    assert_eq!(inst.save_state(&mut saved), saved.len());
    assert_eq!(saved.len(), 2 + 8 * 2);
    let run = |inst: &mut Instance| {
        (40..80)
            .map(|f| {
                inst.evaluate(&g, &rig, &clips, &input(f), &[], 1.0 / 60.0).unwrap();
                bits(inst)
            })
            .collect::<Vec<_>>()
    };
    let first = run(&mut inst);
    // Rollback: restore the snapshot on the same instance, replay the same inputs.
    inst.load_state(&saved).unwrap();
    assert_eq!(run(&mut inst), first, "replay after restore");
    // A fresh instance of the same graph restored from the snapshot gives the same frames.
    let mut other = Instance::new(&rig, &g);
    other.load_state(&saved).unwrap();
    assert_eq!(run(&mut other), first, "restore into another instance");
    // Refusals leave the state unchanged.
    let mut now = vec![0.0; inst.state_len()];
    inst.save_state(&mut now);
    assert!(inst.load_state(&saved[..saved.len() - 1]).is_err());
    let mut bad = saved.clone();
    bad[2 + 2] = 7.0;
    assert!(inst.load_state(&bad).unwrap_err().contains("out of range"));
    let mut bad = saved.clone();
    bad[2 + 8 + 2] = 0.0;
    assert!(inst.load_state(&bad).unwrap_err().contains("not a state machine"));
    let mut after = vec![0.0; inst.state_len()];
    inst.save_state(&mut after);
    assert_eq!(after, now);
    // The machine state is plain data.
    let m: MachineState = inst.machine_state(0).unwrap();
    assert!(m.current < 3);
}
