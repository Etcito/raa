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
        Graph::from_json(r#"{"format":"etcito.anim-graph","version":2}"#, &arm, &[]).unwrap_err();
    assert!(e.starts_with("/version"), "{e}");
    let e = Graph::from_json("{", &arm, &[]).unwrap_err();
    assert!(e.starts_with("/:"), "{e}");
}
