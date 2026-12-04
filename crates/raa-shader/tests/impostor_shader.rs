//! Naga (CPU) validation of the octahedral impostor bake and runtime modules.

use std::borrow::Cow;

use raa_shader::{
    Composer, IMPOSTOR_ATLAS_VISIBILITY, ImpostorStage, MaterialFnId, MaterialFnRegistry, PassKind,
    SHADOW_CASTER_VISIBILITY, SlotId, SlotProvider, StageVisibility, VariantKey,
};

fn composer() -> Composer {
    let sources = [
        "fn raa_slot_deform(p: vec3<f32>, n: vec3<f32>, x: InstanceExtraGpu, t: f32) -> VertexMaterialOutput { return VertexMaterialOutput(p, n); }",
        "fn raa_slot_shadow(p: vec3<f32>, n: vec3<f32>, f: vec4<f32>) -> f32 { return 1.0; }",
        "fn raa_slot_ao(f: vec4<f32>) -> f32 { return 1.0; }",
        "fn raa_slot_ambient(s: MaterialOutput, c: ShadeCtx) -> vec3<f32> { return vec3<f32>(0.0); }",
        "fn raa_slot_direct(s: MaterialOutput, c: ShadeCtx, l: vec3<f32>, r: vec3<f32>) -> vec3<f32> { return vec3<f32>(0.0); }",
        "fn raa_slot_transmission(s: MaterialOutput, c: ShadeCtx) -> vec3<f32> { return vec3<f32>(0.0); }",
        "fn raa_slot_fog(color: vec3<f32>, p: vec3<f32>, c: ShadeCtx) -> vec3<f32> { return color; }",
        "fn raa_slot_local_visibility(i: u32, p: vec3<f32>, n: vec3<f32>, d: vec3<f32>, distance: f32) -> f32 { return 1.0; }",
        "fn raa_slot_indirect(s: MaterialOutput, c: ShadeCtx) -> vec3<f32> { return vec3<f32>(0.0); }",
    ];
    let mut composer = Composer::new();
    for (slot, source) in SlotId::ALL.into_iter().zip(sources) {
        composer
            .add_slot(SlotProvider {
                slot,
                priority: 0,
                provider: "test",
                wgsl: Cow::Borrowed(source),
            })
            .unwrap();
    }
    composer
}

fn locations(module: &naga::Module, entry: &str) -> Vec<u32> {
    let function = &module
        .entry_points
        .iter()
        .find(|e| e.name == entry)
        .expect("entry point")
        .function;
    let result = function.result.as_ref().expect("result");
    let naga::TypeInner::Struct { members, .. } = &module.types[result.ty].inner else {
        return Vec::new();
    };
    members
        .iter()
        .filter_map(|m| match m.binding {
            Some(naga::Binding::Location { location, .. }) => Some(location),
            _ => None,
        })
        .collect()
}

#[test]
fn bake_validates_with_four_targets_and_the_billboard_vertex_stage() {
    let composer = composer();
    let mut registry = MaterialFnRegistry::new();
    let vertex = registry.register_builtin("vertex", "fn material_main(in: MaterialInput) -> MaterialOutput { return raa_default_output(in); }\nfn material_vertex(in: VertexMaterialInput) -> VertexMaterialOutput { return VertexMaterialOutput(in.local_position, in.normal); }").unwrap();
    for material_fn in [MaterialFnId::STANDARD, vertex] {
        let key = VariantKey {
            material_fn,
            pass: PassKind::Prepass,
            msaa: 1,
            flags: 0,
        };
        let source = composer.compose_impostor_bake(&registry, &key).unwrap();
        Composer::validate(&source).unwrap_or_else(|e| panic!("{e}"));
        let module = naga::front::wgsl::parse_str(&source).unwrap();
        assert_eq!(locations(&module, "fs_main"), [0, 1, 2, 3]);
    }
}

#[test]
fn forward_layer_modes_validate_with_their_target_counts() {
    use raa_shader::{
        VARIANT_FLAG_FORWARD_LAYER_INTERLACED as INTERLACED,
        VARIANT_FLAG_FORWARD_LAYER_SIGNALS as SIGNALS, VARIANT_FLAG_FORWARD_LAYERS as LAYERS,
    };
    for (flags, targets) in [(LAYERS, 4), (LAYERS | INTERLACED, 5), (LAYERS | SIGNALS, 6)] {
        let source = composer()
            .compose_impostor(&MaterialFnRegistry::new(), ImpostorStage::Forward, 1, flags)
            .unwrap();
        Composer::validate(&source).unwrap_or_else(|e| panic!("{flags:#x}: {e}"));
        let module = naga::front::wgsl::parse_str(&source).unwrap();
        assert_eq!(
            locations(&module, "fs_main"),
            (0..targets).collect::<Vec<u32>>()
        );
    }
}

#[test]
fn runtime_stages_validate() {
    let composer = composer();
    let registry = MaterialFnRegistry::new();
    for (stage, msaa) in [
        (ImpostorStage::Prepass, 1),
        (ImpostorStage::Forward, 1),
        (ImpostorStage::Forward, 4),
        (ImpostorStage::Shadow, 1),
    ] {
        let source = composer
            .compose_impostor(&registry, stage, msaa, 0)
            .unwrap();
        Composer::validate(&source).unwrap_or_else(|e| panic!("{stage:?}: {e}"));
        let module = naga::front::wgsl::parse_str(&source).unwrap();
        assert_eq!(module.entry_points.len(), 2, "{stage:?}");
        let atlas: Vec<_> = module
            .global_variables
            .iter()
            .filter(|(_, v)| v.name.as_deref().is_some_and(|n| n.starts_with("raa_imp_")))
            .filter_map(|(_, v)| v.binding.as_ref().map(|b| (b.group, b.binding)))
            .collect();
        // Normal, surface and emissive are layers of binding 1; bindings 2 and 3 are unused.
        assert_eq!(
            atlas,
            [0, 1, 4, 5].map(|b| (stage.atlas_group(), b)).to_vec(),
            "one shared bind group"
        );
    }
}

/// `(group, binding, is_vertex_stage)` of every resource each entry point statically uses,
/// helper functions included: what WebGPU matches against the layout's visibility.
fn static_uses(source: &str) -> Vec<(u32, u32, bool)> {
    let module = naga::front::wgsl::parse_str(source).unwrap();
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap();
    let mut uses = Vec::new();
    for (index, entry) in module.entry_points.iter().enumerate() {
        let function = info.get_entry_point(index);
        for (handle, variable) in module.global_variables.iter() {
            if let Some(binding) = &variable.binding
                && !function[handle].is_empty()
            {
                let vertex = entry.stage == naga::ShaderStage::Vertex;
                uses.push((binding.group, binding.binding, vertex));
            }
        }
    }
    uses
}

fn allows(v: StageVisibility, vertex: bool) -> bool {
    if vertex { v.vertex } else { v.fragment }
}

#[test]
fn every_static_use_is_visible_in_its_layout() {
    use raa_shader::{
        VARIANT_FLAG_FORWARD_LAYER_INTERLACED as INTERLACED,
        VARIANT_FLAG_FORWARD_LAYER_SIGNALS as SIGNALS, VARIANT_FLAG_FORWARD_LAYERS as LAYERS,
    };
    let composer = composer();
    let registry = MaterialFnRegistry::new();
    for (stage, flags) in [
        (ImpostorStage::Prepass, 0),
        (ImpostorStage::Forward, 0),
        (ImpostorStage::Forward, LAYERS),
        (ImpostorStage::Forward, LAYERS | INTERLACED),
        (ImpostorStage::Forward, LAYERS | SIGNALS),
        (ImpostorStage::Shadow, 0),
    ] {
        let source = composer
            .compose_impostor(&registry, stage, 1, flags)
            .unwrap();
        let uses = static_uses(&source);
        let shadow = stage == ImpostorStage::Shadow;
        for &(group, binding, vertex) in &uses {
            let at = format!("{stage:?} {flags:#x} ({group}, {binding}) vertex {vertex}");
            if group == stage.atlas_group() {
                assert!(
                    allows(IMPOSTOR_ATLAS_VISIBILITY[binding as usize], vertex),
                    "{at}"
                );
            } else if shadow && group == 2 {
                assert_eq!(binding, 0, "{at}");
                assert!(allows(SHADOW_CASTER_VISIBILITY, vertex), "{at}");
            } else if group == 0 {
                // raa-lit's frame layout: binding 8 alone is vertex only.
                assert!(vertex || binding != 8, "{at}");
            } else {
                // The opaque lighting group: camera fragments only, without the opaque
                // colour and depth 9 and 10; the shadow layout has no group 1.
                assert!(group == 1 && !shadow && !vertex, "{at}");
                assert!(binding != 9 && binding != 10, "{at}");
            }
        }
        if shadow {
            assert!(
                uses.contains(&(2, 0, false)),
                "the shadow fragment reads the caster"
            );
        }
    }
}
