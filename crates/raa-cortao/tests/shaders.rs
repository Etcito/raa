//! Portability of the WGSL port, checked on the CPU with Naga (the validator wgpu runs), with
//! no optional capability: every module parses and validates, each entry stays inside the
//! default WebGPU compute limits, and the uniform layout is the one the CPU packs.

use raa_cortao::{FILTER_WGSL, MAIN_WGSL, PREPASS_WGSL, params::PARAMS_SIZE};

fn validated(name: &str, source: &str) -> (naga::Module, naga::valid::ModuleInfo) {
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(source)));
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(source)));
    (module, info)
}

/// (binding, kind) of every resource entry point `index` uses.
fn used(
    module: &naga::Module,
    info: &naga::valid::ModuleInfo,
    index: usize,
) -> Vec<(u32, &'static str)> {
    let function = info.get_entry_point(index);
    let mut out: Vec<(u32, &'static str)> = module
        .global_variables
        .iter()
        .filter(|(handle, _)| !function[*handle].is_empty())
        .map(|(_, global)| {
            let binding = global.binding.expect("every global is a resource");
            assert_eq!(binding.group, 0);
            let kind = match (&global.space, &module.types[global.ty].inner) {
                (naga::AddressSpace::Uniform, _) => "uniform",
                (
                    _,
                    naga::TypeInner::Image {
                        class: naga::ImageClass::Storage { .. },
                        ..
                    },
                ) => "storage",
                (_, naga::TypeInner::Image { .. }) => "sampled",
                other => panic!("unexpected resource {other:?}"),
            };
            (binding.binding, kind)
        })
        .collect();
    out.sort_unstable();
    out
}

#[test]
fn every_module_validates_within_default_webgpu_compute_limits() {
    type Entry = (&'static str, [u32; 2], &'static [u32]);
    let modules: [(&str, &str, &[Entry]); 3] = [
        (
            "prepass",
            PREPASS_WGSL,
            &[
                ("cortao_prepass", [8, 8], &[0, 1, 2, 3, 4, 5, 6]),
                ("cortao_prepass_tail", [8, 8], &[0, 7, 8, 9, 10, 11]),
            ],
        ),
        (
            "main",
            MAIN_WGSL,
            &[("cortao_main", [16, 16], &[0, 1, 2, 3, 4])],
        ),
        (
            "filter",
            FILTER_WGSL,
            &[("cortao_filter", [8, 8], &[0, 1, 2, 3, 4])],
        ),
    ];
    for (name, source, entries) in modules {
        let (module, info) = validated(name, source);
        assert_eq!(module.entry_points.len(), entries.len(), "{name}");
        for (index, entry) in module.entry_points.iter().enumerate() {
            let (expected, size, bindings) = entries[index];
            assert_eq!(entry.name, expected);
            assert_eq!(entry.stage, naga::ShaderStage::Compute);
            assert_eq!(entry.workgroup_size, [size[0], size[1], 1]);
            // maxComputeInvocationsPerWorkgroup 256, edge 256.
            assert!(size[0] * size[1] <= 256);
            let resources = used(&module, &info, index);
            let listed: Vec<u32> = resources.iter().map(|r| r.0).collect();
            assert_eq!(listed, bindings, "{expected}");
            let count = |kind| resources.iter().filter(|r| r.1 == kind).count();
            assert!(count("storage") <= 4, "{expected}: storage textures");
            assert!(count("sampled") <= 16, "{expected}: sampled textures");
            assert_eq!(count("uniform"), 1, "{expected}");
        }
    }
}

#[test]
fn no_module_asks_for_subgroups_or_16_bit_types() {
    for source in [PREPASS_WGSL, MAIN_WGSL, FILTER_WGSL] {
        for word in ["subgroup", "enable ", "f16", "sampler"] {
            let code = source.lines().map(|l| l.split("//").next().unwrap_or(""));
            assert!(!code.into_iter().any(|l| l.contains(word)), "{word}");
        }
    }
}

#[test]
fn the_uniform_layout_is_the_packed_layout() {
    for (name, source) in [
        ("prepass", PREPASS_WGSL),
        ("main", MAIN_WGSL),
        ("filter", FILTER_WGSL),
    ] {
        let (module, _) = validated(name, source);
        let (members, span) = module
            .types
            .iter()
            .find_map(|(_, ty)| match (&ty.name, &ty.inner) {
                (Some(n), naga::TypeInner::Struct { members, span }) if n == "CortaoParams" => {
                    Some((members, *span))
                }
                _ => None,
            })
            .expect("CortaoParams");
        assert_eq!(span as usize, PARAMS_SIZE, "{name}");
        let offsets: Vec<(&str, u32)> = members
            .iter()
            .map(|m| (m.name.as_deref().unwrap_or(""), m.offset))
            .collect();
        assert_eq!(
            offsets,
            [
                ("frame", 0),
                ("grid", 16),
                ("place", 32),
                ("depth", 48),
                ("unproject", 64),
                ("project", 80),
                ("trace", 96),
                ("shade", 112),
                ("blur", 128),
                ("samples", 144),
            ]
        );
    }
}
