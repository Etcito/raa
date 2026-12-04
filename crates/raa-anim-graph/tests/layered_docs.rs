//! Layered documents: the bone cap, native documents, raa.rig / raa.clip baking, refusals.
use raa_anim::{Clip, MAX_BONES, Rig};
use raa_anim_graph::layered::{
    Armature, BakedClip, Graph, Instance, Profile, native_clip, native_skeleton,
};

fn chain_skeleton(n: usize) -> String {
    let bones: Vec<String> = (0..n)
        .map(|i| {
            format!(
                r#"{{"name":"b{i}","parent":{},"t":[0,0.01,0],"r":[0,0,0,1],"s":[1,1,1]}}"#,
                if i == 0 {
                    "null".to_string()
                } else {
                    format!("\"b{}\"", i - 1)
                }
            )
        })
        .collect();
    format!(
        r#"{{"format":"etcito.anim-skeleton","version":1,"bones":[{}]}}"#,
        bones.join(",")
    )
}

#[test]
fn native_documents_carry_a_metahuman_sized_skeleton_and_the_new_cap() {
    for n in [342, MAX_BONES] {
        let arm = native_skeleton(&chain_skeleton(n)).unwrap();
        assert_eq!(arm.len(), n);
    }
    let e = native_skeleton(&chain_skeleton(MAX_BONES + 1)).unwrap_err();
    assert!(e.contains("at most"), "{e}");
    let arm = native_skeleton(&chain_skeleton(342)).unwrap();
    let c = native_clip(
        r#"{"format":"etcito.anim-clip","version":1,"name":"c","lengthTicks":10,"loop":true,"tracks":[
           {"bone":"b5","channel":"rotation","keys":[{"tick":0,"v":[0,0,0,1]},{"tick":10,"v":[0,0,0.7071068,0.7071068]}]}]}"#,
        &arm,
    )
    .unwrap();
    assert!(c.looping);
    let mut out = arm.rest.clone();
    c.sample_phase(0.5, true, &mut out);
    let angle = |q: [f32; 4]| 2.0 * q[3].abs().clamp(0.0, 1.0).acos();
    assert!((angle(out[5].r) - core::f32::consts::FRAC_PI_4).abs() < 5e-3);
    assert!(
        angle(out[6].r) < 1e-6,
        "an untracked bone keeps its rest rotation"
    );
    let e = native_clip(r#"{"format":"etcito.anim-clip","version":1,"lengthTicks":1,"tracks":[{"bone":"zz","channel":"rotation","keys":[{"tick":0,"v":[0,0,0,1]}]}]}"#, &arm).unwrap_err();
    assert!(e.starts_with("/tracks/0/bone"), "{e}");
}

#[test]
fn a_342_bone_raa_rig_and_its_clip_bake_and_evaluate() {
    let n = 342;
    let bones: Vec<String> = (0..n)
        .map(|i| {
            format!(
                r#"{{"name":"j{i}","parent":{},"rest":{{"t":[0,0.01,0],"r":[0,0,0,1],"s":[1,1,1]}}}}"#,
                if i == 0 { "null".to_string() } else { format!("\"j{}\"", (i - 1) / 2) }
            )
        })
        .collect();
    let rig = Rig::load(&format!(
        r#"{{"format":"raa.rig","version":1,"name":"mh","bones":[{}]}}"#,
        bones.join(",")
    ))
    .unwrap();
    // One track per bone and channel: 3 * 342 tracks, past the old 256-track cap.
    let tracks: Vec<String> = (0..n)
        .flat_map(|i| {
            ["translation", "rotation", "scale"].map(|c| {
                let v = match c { "rotation" => "[0,0,0,1]", _ if c == "scale" => "[1,1,1]", _ => "[0,0.01,0]" };
                format!(r#"{{"bone":"j{i}","channel":"{c}","keys":[{{"tick":0,"v":{v},"interp":"LINEAR"}},{{"tick":12,"v":{v},"interp":"LINEAR"}}]}}"#)
            })
        })
        .collect();
    let clip_text = format!(
        r#"{{"format":"raa.clip","version":2,"name":"idle","rig":"mh","lengthTicks":12,"loop":true,"rootMotion":"none","tracks":[{}],"events":[]}}"#,
        tracks.join(",")
    );
    let clip = Clip::load(&clip_text, &rig).unwrap();
    assert_eq!(clip.tracks.len(), 3 * n);
    let arm = Armature::from_raa(rig).unwrap();
    let baked = BakedClip::bake(&arm, "idle", &clip).unwrap();
    assert_eq!(baked.frames.len(), 13 * n);
    assert!(baked.looping);
    let graph = Graph::from_json(
        r#"{"format":"etcito.anim-graph","version":1,"layers":[{"source":{"kind":"clip","clip":"idle"}}]}"#,
        &arm,
        &["idle".to_string()],
    )
    .unwrap();
    let mut inst = Instance::new(&arm, &graph);
    inst.evaluate(&graph, &arm, &[baked], &[], &[], 0.016)
        .unwrap();
    // Evaluating the rest-valued clip equals the rig rest pose, bone for bone.
    let rest = arm.rig.rest_pose().unwrap();
    for b in 0..n {
        for (x, y) in inst.skin()[b].iter().zip(&rest.skin[b]) {
            assert!((x - y).abs() < 1e-5);
        }
    }
}

#[test]
fn profile_and_graph_refusals_keep_a_pointer() {
    let arm = native_skeleton(&chain_skeleton(8)).unwrap();
    let e = Profile::from_json(r#"{"format":"etcito.anim-rig","version":1,"masks":[{"name":"m","entries":[{"bone":"zz"}]}]}"#, &arm).unwrap_err();
    assert!(e.starts_with("/masks/0/entries/0/bone"), "{e}");
    let e = Profile::from_json(r#"{"format":"etcito.anim-rig","version":1,"chains":[{"name":"c","kind":"twoBone","bones":["b0","b2","b3"]}]}"#, &arm).unwrap_err();
    assert!(e.starts_with("/chains/0/bones"), "{e}");
    let e = Graph::from_json(r#"{"format":"etcito.anim-graph","version":1,"ik":[{"goal":"g","chain":"c"}],"goals":["g"]}"#, &arm, &[]).unwrap_err();
    assert!(e.starts_with("/ik/0/chain"), "{e}");
    let e =
        Graph::from_json(r#"{"format":"etcito.anim-graph","version":3}"#, &arm, &[]).unwrap_err();
    assert!(e.starts_with("/version"), "{e}");
    let e = Graph::from_json("{", &arm, &[]).unwrap_err();
    assert!(e.starts_with("/:"), "{e}");
}

/// A leg skeleton `humanoid` whose joint positions scale by `k` (equal rest rotations), Z-up root like the game rigs.
fn leg_rig(k: f64) -> Rig {
    Rig::load(&format!(
        r#"{{"format":"raa.rig","version":1,"name":"humanoid","bones":[
  {{"name":"root","parent":null,"rest":{{"t":[0,0,0],"r":[-0.7071067811865476,0,0,0.7071067811865476],"s":[1,1,1]}}}},
  {{"name":"pelvis","parent":"root","rest":{{"t":[0,{y},{z}],"r":[0,0,0,1],"s":[1,1,1]}}}},
  {{"name":"thigh_l","parent":"pelvis","rest":{{"t":[{x},0,0],"r":[0,0,0,1],"s":[1,1,1]}}}},
  {{"name":"calf_l","parent":"thigh_l","rest":{{"t":[0,0,{c}],"r":[0,0,0,1],"s":[1,1,1]}}}},
  {{"name":"foot_l","parent":"calf_l","rest":{{"t":[0,0,{f}],"r":[0,0,0,1],"s":[1,1,1]}}}}]}}"#,
        y = 0.02 * k,
        z = k,
        x = 0.1 * k,
        c = -0.5 * k,
        f = -0.45 * k
    ))
    .unwrap()
}

#[test]
fn a_shared_clip_drives_two_rigs_of_different_pelvis_height() {
    let rot = r#"[{"tick":0,"v":[0,0,0,1],"interp":"LINEAR"},{"tick":6,"v":[0.3826834,0,0,0.9238795],"interp":"LINEAR"},{"tick":12,"v":[0,0,0,1],"interp":"LINEAR"}]"#;
    let text = format!(
        r#"{{"format":"raa.clip","version":3,"name":"walk","rig":"humanoid","lengthTicks":12,"loop":true,"rootMotion":"none",
"retarget":{{"mode":"skeleton","refPelvisHeight":1}},"meta":{{"stride":1.4}},
"tracks":[{{"bone":"pelvis","channel":"translation","keys":[{{"tick":0,"v":[0,0.02,1],"interp":"LINEAR"}},{{"tick":6,"v":[0,0.02,0.9],"interp":"LINEAR"}},{{"tick":12,"v":[0,0.02,1],"interp":"LINEAR"}}]}},
{{"bone":"thigh_l","channel":"rotation","keys":{rot}}},{{"bone":"calf_l","channel":"rotation","keys":{rot}}}],"events":[]}}"#
    );
    let mut feet = Vec::new();
    let mut rotations = Vec::new();
    for k in [1.0, 0.75] {
        let rig = leg_rig(k);
        let clip = Clip::load(&text, &rig).unwrap();
        let arm = Armature::from_raa(rig).unwrap();
        let baked = BakedClip::bake(&arm, "walk", &clip).unwrap();
        assert!((baked.scale - k as f32).abs() < 1e-6);
        let graph = Graph::from_json(
            r#"{"format":"etcito.anim-graph","version":1,"layers":[{"source":{"kind":"clip","clip":"walk"}}]}"#,
            &arm,
            &["walk".to_string()],
        )
        .unwrap();
        let mut inst = Instance::new(&arm, &graph);
        let mut f = Vec::new();
        let mut r = Vec::new();
        for _ in 0..10 {
            inst.evaluate(&graph, &arm, std::slice::from_ref(&baked), &[], &[], 0.05)
                .unwrap();
            let m = inst.model()[4];
            f.push([m[12], m[13], m[14]]);
            r.push(inst.local().iter().map(|l| l.r).collect::<Vec<_>>());
        }
        feet.push(f);
        rotations.push(r);
    }
    for (a, b) in feet[0].iter().zip(&feet[1]) {
        for c in 0..3 {
            assert!((a[c] * 0.75 - b[c]).abs() < 1e-5, "{a:?} {b:?}");
        }
    }
    for (a, b) in rotations[0].iter().zip(&rotations[1]) {
        for (qa, qb) in a.iter().zip(b) {
            for c in 0..4 {
                assert!((qa[c] - qb[c]).abs() < 1e-6);
            }
        }
    }
}
