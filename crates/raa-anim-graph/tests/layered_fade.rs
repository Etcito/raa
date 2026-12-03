//! Layer cross-fades (`fade`) and stride timing (`timing.unit: "stride"`) of the layered evaluator.
use raa_anim_graph::layered::{Armature as Rig, BakedClip as Clip, Graph, Instance, Trs};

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

/// The spine turned about Z by `angle(tick)` at every tick of a `len`-tick clip.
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

fn spine_angle(inst: &Instance) -> f32 {
    let q = inst.local()[1].r;
    2.0 * q[2].atan2(q[3])
}

fn graph(rig: &Rig, json: &str, clips: &[&str]) -> Graph {
    Graph::from_json(json, rig, &clips.iter().map(|s| s.to_string()).collect::<Vec<_>>()).unwrap()
}

#[test]
fn fade_eases_the_weight_in_and_out_on_the_last_pose() {
    let rig = rig();
    let clips = [clip(&rig, "lean", 10, |_| 0.6)];
    let g = graph(&rig, r#"{"format":"etcito.anim-graph","version":1,"params":[{"name":"w"}],
        "layers":[{"source":{"kind":"clip","clip":"lean"},"weight":{"param":"w"},"fade":0.2}]}"#, &["lean"]);
    let mut inst = Instance::new(&rig, &g);
    inst.evaluate(&g, &rig, &clips, &[1.0], &[], 0.1).unwrap();
    assert!((spine_angle(&inst) - 0.3).abs() < 0.02, "half way in after half the fade: {}", spine_angle(&inst));
    inst.evaluate(&g, &rig, &clips, &[1.0], &[], 0.1).unwrap();
    assert!((spine_angle(&inst) - 0.6).abs() < 1e-3, "fully in after the fade");
    inst.evaluate(&g, &rig, &clips, &[0.0], &[], 0.1).unwrap();
    assert!((spine_angle(&inst) - 0.3).abs() < 0.02, "half way out");
    inst.evaluate(&g, &rig, &clips, &[0.0], &[], 0.1).unwrap();
    assert!(spine_angle(&inst).abs() < 1e-3, "out after the fade");
}

#[test]
fn a_selector_change_cross_fades_from_the_previous_pose() {
    let rig = rig();
    let clips = [clip(&rig, "a", 10, |_| 0.2), clip(&rig, "b", 10, |_| 0.8)];
    let g = graph(&rig, r#"{"format":"etcito.anim-graph","version":1,"params":[{"name":"sel"}],
        "layers":[{"source":{"kind":"blend1d","param":"sel","points":[{"at":1,"clip":"a"},{"at":2,"clip":"b"}]},"fade":0.2}]}"#, &["a", "b"]);
    let mut inst = Instance::new(&rig, &g);
    inst.evaluate(&g, &rig, &clips, &[1.0], &[], 1.0).unwrap();
    assert!((spine_angle(&inst) - 0.2).abs() < 1e-3);
    inst.evaluate(&g, &rig, &clips, &[2.0], &[], 0.1).unwrap();
    assert!((spine_angle(&inst) - 0.5).abs() < 0.02, "half way from a to b: {}", spine_angle(&inst));
    inst.evaluate(&g, &rig, &clips, &[2.0], &[], 0.1).unwrap();
    assert!((spine_angle(&inst) - 0.8).abs() < 1e-3, "on b after the fade");
    // a continuous blend (shared clip) never starts a cross-fade
    inst.evaluate(&g, &rig, &clips, &[1.5], &[], 0.0).unwrap();
    assert!((spine_angle(&inst) - 0.5).abs() < 0.02, "plain blend: {}", spine_angle(&inst));
}

#[test]
fn without_fade_a_layer_follows_its_weight_at_once() {
    let rig = rig();
    let clips = [clip(&rig, "lean", 10, |_| 0.6)];
    let g = graph(&rig, r#"{"format":"etcito.anim-graph","version":1,"params":[{"name":"w"}],
        "layers":[{"source":{"kind":"clip","clip":"lean"},"weight":{"param":"w"}}]}"#, &["lean"]);
    let mut inst = Instance::new(&rig, &g);
    inst.evaluate(&g, &rig, &clips, &[1.0], &[], 0.01).unwrap();
    assert!((spine_angle(&inst) - 0.6).abs() < 1e-3);
    inst.evaluate(&g, &rig, &clips, &[0.0], &[], 0.01).unwrap();
    assert!(spine_angle(&inst).abs() < 1e-3);
}

#[test]
fn stride_timing_advances_the_phase_by_distance_over_stride() {
    let rig = rig();
    let mut walk = clip(&rig, "walk", 10, |t| 0.1 * t as f32);
    walk.stride = 2.0;
    let mut run = clip(&rig, "run", 10, |t| 0.1 * t as f32);
    run.stride = 4.0;
    let g = graph(&rig, r#"{"format":"etcito.anim-graph","version":1,"params":[{"name":"speed"}],
        "layers":[{"source":{"kind":"blend1d","param":"speed","points":[{"at":1,"clip":"walk"},{"at":3,"clip":"run"}]},
        "timing":{"param":"speed","unit":"stride"},"loop":false}]}"#, &["walk", "run"]);
    let clips = [walk, run];
    let mut inst = Instance::new(&rig, &g);
    // 1 m/s on the 2 m walk stride for 0.5 s: a quarter cycle (tick 2.5 of 10)
    inst.evaluate(&g, &rig, &clips, &[1.0], &[], 0.5).unwrap();
    assert!((spine_angle(&inst) - 0.25).abs() < 1e-3, "{}", spine_angle(&inst));
    // 2 m/s half way between the strides (3 m): 0.75 m more = another quarter cycle
    inst.evaluate(&g, &rig, &clips, &[2.0], &[], 0.375).unwrap();
    assert!((spine_angle(&inst) - 0.5).abs() < 1e-3, "{}", spine_angle(&inst));
    // standing still keeps the phase
    inst.evaluate(&g, &rig, &clips, &[0.0], &[], 0.5).unwrap();
    assert!((spine_angle(&inst) - 0.5).abs() < 1e-3);
}

#[test]
fn fade_and_unit_are_validated() {
    let rig = rig();
    let clips = ["lean".to_string()];
    let bad_fade = r#"{"format":"etcito.anim-graph","version":1,"layers":[{"source":{"kind":"clip","clip":"lean"},"fade":-1}]}"#;
    assert!(Graph::from_json(bad_fade, &rig, &clips).unwrap_err().to_string().contains("/layers/0/fade"));
    let bad_unit = r#"{"format":"etcito.anim-graph","version":1,"params":[{"name":"s"}],"layers":[{"source":{"kind":"clip","clip":"lean"},"timing":{"param":"s","unit":"m"}}]}"#;
    assert!(Graph::from_json(bad_unit, &rig, &clips).unwrap_err().to_string().contains("stride"));
}

#[test]
fn a_blend_point_yaw_turns_the_root_of_its_clip() {
    let t = |x: f32, y: f32, z: f32| Trs { t: [x, y, z], r: QID, s: [1.0; 3] };
    let rig = Rig::new(vec!["root".into(), "pelvis".into()], vec![None, Some(0)], vec![t(0.0, 0.0, 0.0), t(0.0, 1.0, 0.0)]).unwrap();
    // the clip moves the root 0.5 m forward (+Z)
    let mut frames = Vec::new();
    for _ in 0..=4 {
        frames.push(t(0.0, 0.0, 0.5));
        frames.push(t(0.0, 1.0, 0.0));
    }
    let clips = [Clip::new("step", 30.0, 4, 2, frames).unwrap()];
    let g = graph(&rig, r#"{"format":"etcito.anim-graph","version":1,"params":[{"name":"p"}],
        "layers":[{"source":{"kind":"blend1d","param":"p","points":[{"at":1,"clip":"step"},{"at":2,"clip":"step","yaw":180},{"at":3,"clip":"step","yaw":90}]}}]}"#, &["step"]);
    let mut inst = Instance::new(&rig, &g);
    let mut root = |p: f32| {
        inst.evaluate(&g, &rig, &clips, &[p], &[], 0.0).unwrap();
        let l = inst.local()[0];
        (l.t, l.r)
    };
    let (t1, _) = root(1.0);
    assert!((t1[2] - 0.5).abs() < 1e-6);
    let (t2, r2) = root(2.0);
    assert!((t2[2] + 0.5).abs() < 1e-6 && t2[0].abs() < 1e-6, "turned 180: {t2:?}");
    assert!((r2[1].abs() - 1.0).abs() < 1e-6, "{r2:?}");
    let (t3, _) = root(3.0);
    assert!((t3[0] - 0.5).abs() < 1e-6 && t3[2].abs() < 1e-6, "turned 90 (+Z to +X): {t3:?}");
    let bad = r#"{"format":"etcito.anim-graph","version":1,"params":[{"name":"p"}],"layers":[{"source":{"kind":"blend1d","param":"p","points":[{"at":1,"clip":"step","yaw":45}]}}]}"#;
    assert!(Graph::from_json(bad, &rig, &["step".to_string()]).unwrap_err().to_string().contains("/points/0/yaw"));
}
