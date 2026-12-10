//! WGSL composition of the baseline modules (S52): the baseline prelude re-declares the material
//! names of the full prelude over WebGL2-legal resources, so a registered material function
//! composes unchanged: prelude + LIB + function + common + pass.

/// The baseline prelude (bindings, S11 structs, material helpers).
pub const PRELUDE_WGSL: &str = include_str!("wgsl/prelude.wgsl");
/// Shading helpers shared by every module.
pub const COMMON_WGSL: &str = include_str!("wgsl/common.wgsl");
/// Forward pass entry points (static and skinned vertex, one fragment).
pub const PASS_WGSL: &str = include_str!("wgsl/pass.wgsl");
/// Sky entry points.
pub const SKY_WGSL: &str = include_str!("wgsl/sky.wgsl");
/// Particle entry points.
pub const PARTICLES_WGSL: &str = include_str!("wgsl/particles.wgsl");
/// The post chain (bloom, grade, FXAA): a standalone module with its own bindings.
pub const POST_WGSL: &str = include_str!("wgsl/post.wgsl");

/// The forward module of the material function whose WGSL is `material`.
pub fn material_module(material: &str) -> String {
    [
        PRELUDE_WGSL,
        raa_shader::LIB_WGSL,
        material,
        COMMON_WGSL,
        PASS_WGSL,
    ]
    .join("\n")
}

/// The sky module.
pub fn sky_module() -> String {
    [PRELUDE_WGSL, COMMON_WGSL, SKY_WGSL].join("\n")
}

/// The particle module.
pub fn particle_module() -> String {
    [PRELUDE_WGSL, COMMON_WGSL, PARTICLES_WGSL].join("\n")
}

/// The post chain module (bloom, composite + grade, FXAA).
pub fn post_module() -> String {
    POST_WGSL.to_string()
}

/// Parses and validates `src` with naga; the error text names line and column.
pub fn validate(src: &str) -> Result<(), String> {
    let module = naga::front::wgsl::parse_str(src).map_err(|e| e.emit_to_string(src))?;
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .map(|_| ())
    .map_err(|e| e.emit_to_string(src))
}

#[cfg(test)]
mod tests {
    use super::*;

    const STANDARD: &str = "fn material_main(in: MaterialInput) -> MaterialOutput {\n    return raa_default_output(in);\n}\n";

    // A user function in the style of the sdfm graph library: material words, textures, the
    // instance tint and the LIB noise.
    const GRAPH: &str = "fn material_main(in: MaterialInput) -> MaterialOutput {
    var o = raa_default_output(in);
    let base = raa_material_data_base(in.record);
    let k = raa_material_f32(base + 1u);
    let t = raa_texture_grad(raa_material_word(base), in.uv, dpdx(in.uv), dpdy(in.uv));
    let n = raa_fbm3(in.position * k, 3);
    o.base_color = mix(t.rgb, mat_instance_tint.rgb, mat_instance_tint_set) * (0.5 + 0.5 * n);
    o.normal = raa_perturb_normal(in.normal, in.tangent, vec3<f32>(0.0, 0.0, 1.0));
    o.emissive = vec3<f32>(raa_luma(o.base_color)) * in.time * 0.0;
    return o;
}
";

    fn glsl(name: &str, src: &str) {
        let module = naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(src)));
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(src)));
        let options = naga::back::glsl::Options {
            version: naga::back::glsl::Version::Embedded {
                version: 300,
                is_webgl: true,
            },
            ..Default::default()
        };
        assert!(!module.entry_points.is_empty(), "{name}: no entry point");
        for ep in &module.entry_points {
            let pipeline = naga::back::glsl::PipelineOptions {
                shader_stage: ep.stage,
                entry_point: ep.name.clone(),
                multiview: None,
            };
            let mut out = String::new();
            naga::back::glsl::Writer::new(
                &mut out,
                &module,
                &info,
                &options,
                &pipeline,
                naga::proc::BoundsCheckPolicies::default(),
            )
            .and_then(|mut w| w.write())
            .unwrap_or_else(|e| panic!("{name}::{}: GLSL ES 3.00: {e}", ep.name));
            assert!(out.contains("#version 300 es"), "{name}::{}", ep.name);
            // A uniform block holding an array of structs costs ANGLE D3D11 (FXC) ~100 s per pipeline: vec4 arrays only.
            for line in out
                .lines()
                .filter(|l| l.contains("uniform") && l.contains('{') && l.contains('['))
            {
                let member = line.split('{').nth(1).unwrap_or("").trim_start();
                assert!(
                    member.starts_with("vec4 ")
                        || member.starts_with("uvec4 ")
                        || member.starts_with("ivec4 "),
                    "{name}::{}: uniform array of structs: {line}",
                    ep.name
                );
            }
        }
    }

    #[test]
    fn modules_validate_and_translate_to_glsl_es_300() {
        glsl("standard", &material_module(STANDARD));
        glsl("graph", &material_module(GRAPH));
        for b in crate::liquids::BASELINE_BUILTINS {
            glsl(b.name, &material_module(b.wgsl));
        }
        glsl("sky", &sky_module());
        glsl("particles", &particle_module());
        glsl("post", &post_module());
    }

    #[test]
    fn no_module_declares_storage() {
        for src in [material_module(STANDARD), sky_module(), particle_module(), post_module()] {
            assert!(!src.contains("var<storage"));
        }
    }
}
