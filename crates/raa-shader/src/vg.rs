//! S32 virtualized-geometry surface declarations (raa-shader-vg): the group-2 outputs of
//! `vg.resolve` and the `MaterialInput` of a virtualized pixel. [`VG_SURFACE_WGSL`] declares
//! the four group-2 bindings (`raa_vg_ids`, `raa_vg_normal`, `raa_vg_uv_motion_albedo`,
//! `raa_vg_shade: VgShadeGpu`) and `raa_vg_material_input`, which reads the
//! surface with `textureLoad` only (never sampling or derivatives) and rebuilds the S10
//! `MaterialInput` so an unchanged material function can shade it. Both VG pass kinds
//! compose this module after [`DEPTH_WGSL`](crate::DEPTH_WGSL).

/// S32 group-2 surface declarations: `VgShadeGpu` (16 B), `RaaVgSurface`,
/// `raa_vg_default_tangent`, the four group-2 bindings and
/// `fn raa_vg_material_input(frag: vec4<f32>) -> RaaVgSurface`. A pixel with no virtualized
/// surface or another material function reports `covered = false` with a zero input and
/// reads no record. Depends on [`PRELUDE_WGSL`](crate::PRELUDE_WGSL) for `FrameGpu`,
/// `MaterialInput`, `raa_instance`, `raa_extras`, `raa_materials` and `RAA_FLAG_DOUBLE_SIDED`.
pub const VG_SURFACE_WGSL: &str = r#"// RAA VG surface (S32): group-2 outputs of vg.resolve as a MaterialInput.
struct VgShadeGpu {
    material_fn: u32,
    debug_view: u32,
    pad0: u32,
    pad1: u32,
}

struct RaaVgSurface {
    covered: bool,
    input: MaterialInput,
    slot: u32,
    depth: f32,
    motion: vec2<f32>,
}

@group(2) @binding(0) var raa_vg_ids: texture_2d<u32>;
@group(2) @binding(1) var raa_vg_normal: texture_2d<f32>;
// The uv/motion (layer 0) and colour (layer 1) outputs share one two-layer Rgba32Float texture
// (same format and size; textureLoad returns the stored texel as from two 2D textures) so
// vg.shade stays within 16 fragment sampled textures beside groups 0 and 1. Binding 3 is unused.
@group(2) @binding(2) var raa_vg_uv_motion_albedo: texture_2d_array<f32>;
const RAA_VG_UV_MOTION_LAYER: i32 = 0;
const RAA_VG_ALBEDO_LAYER: i32 = 1;
@group(2) @binding(4) var<uniform> raa_vg_shade: VgShadeGpu;

// Duff et al. 2017 ("Building an Orthonormal Basis, Revisited"), w = 1; a zero or
// non-finite normal reads as +Z (raa-mesh `default_tangent`).
fn raa_vg_default_tangent(n: vec3<f32>) -> vec4<f32> {
    let raa_vg_len = length(n);
    var raa_vg_n = vec3<f32>(0.0, 0.0, 1.0);
    if (raa_vg_len > 0.0 && raa_vg_len < 1.0e30) {
        raa_vg_n = n / raa_vg_len;
    }
    let raa_vg_sign = select(-1.0, 1.0, raa_vg_n.z >= 0.0);
    let raa_vg_a = -1.0 / (raa_vg_sign + raa_vg_n.z);
    let raa_vg_b = raa_vg_n.x * raa_vg_n.y * raa_vg_a;
    return vec4<f32>(
        1.0 + raa_vg_sign * raa_vg_n.x * raa_vg_n.x * raa_vg_a,
        raa_vg_sign * raa_vg_b,
        -raa_vg_sign * raa_vg_n.x,
        1.0,
    );
}

// Old cluster sections carry no tangent. Their reconstructed tangent is the one a linear tangent
// stream cross(RAA_VG_TANGENT_AXIS, n) of the mesh normals interpolates to, moved by the model
// as the forward vertex stage moves its tangent: model * cross(axis, n_local), w = +1, where
// n_local is the world normal brought back to mesh space (the model's transpose undoes the
// inverse-transpose). The axis is raa-sdfm's REST_TANGENT_AXIS, (1, 2, 3) / sqrt(14)
// (packages/raa-sdfm/src/field-shading.js): its field shading rebuilds the rest frame from
// this tangent, so both paths turn the SDF gradient the same way. At the axis itself the
// Frisvad tangent of the normal stands in.
const RAA_VG_TANGENT_AXIS = vec3<f32>(0.267261242, 0.534522484, 0.801783726);

fn raa_vg_tangent(model: mat3x3<f32>, world_normal: vec3<f32>) -> vec4<f32> {
    let raa_vg_local = transpose(model) * world_normal;
    let raa_vg_len = length(raa_vg_local);
    if (!(raa_vg_len > 0.0) || raa_vg_len > 1.0e30) {
        return raa_vg_default_tangent(world_normal);
    }
    let raa_vg_t = cross(RAA_VG_TANGENT_AXIS, raa_vg_local / raa_vg_len);
    if (dot(raa_vg_t, raa_vg_t) < 1.0e-12) {
        return raa_vg_default_tangent(world_normal);
    }
    return vec4<f32>(model * raa_vg_t, 1.0);
}

fn raa_vg_unpack_tangent(word: u32) -> vec4<f32> {
    let oct = vec2<f32>(f32(word & 32767u), f32((word >> 15u) & 32767u)) * (2.0 / 32767.0) - 1.0;
    let z = 1.0 - abs(oct.x) - abs(oct.y);
    let sign = select(vec2<f32>(-1.0), vec2<f32>(1.0), oct >= vec2<f32>(0.0));
    let xy = select((1.0 - abs(oct.yx)) * sign, oct, z >= 0.0);
    return vec4<f32>(normalize(vec3<f32>(xy, z)), select(1.0, -1.0, (word & 0x40000000u) != 0u));
}

fn raa_vg_material_input(frag: vec4<f32>) -> RaaVgSurface {
    var raa_vg_out: RaaVgSurface;
    let raa_vg_pixel = vec2<i32>(frag.xy);
    let raa_vg_ids_word = textureLoad(raa_vg_ids, raa_vg_pixel, 0);
    if (raa_vg_ids_word.x == 0u || raa_vg_ids_word.y != raa_vg_shade.material_fn) {
        var raa_vg_zero: MaterialInput;
        raa_vg_out.covered = false;
        raa_vg_out.input = raa_vg_zero;
        raa_vg_out.slot = 0u;
        raa_vg_out.depth = 1.0;
        raa_vg_out.motion = vec2<f32>(0.0);
        return raa_vg_out;
    }
    let raa_vg_slot = raa_vg_ids_word.x - 1u;
    let raa_vg_depth = bitcast<f32>(raa_vg_ids_word.w);
    let raa_vg_uv_motion_word =
        textureLoad(raa_vg_uv_motion_albedo, raa_vg_pixel, RAA_VG_UV_MOTION_LAYER, 0);
    let raa_vg_normal_word = textureLoad(raa_vg_normal, raa_vg_pixel, 0);
    let raa_vg_ndc = vec2<f32>(
        frag.x * raa_frame.viewport.z * 2.0 - 1.0,
        1.0 - frag.y * raa_frame.viewport.w * 2.0,
    );
    let raa_vg_view = raa_frame.inv_proj * vec4<f32>(raa_vg_ndc, raa_vg_depth, 1.0);
    let raa_vg_position =
        (raa_frame.inv_view * vec4<f32>(raa_vg_view.xyz / raa_vg_view.w, 1.0)).xyz;
    let raa_vg_inst = raa_instance(raa_vg_slot);
    let raa_vg_record = raa_materials[raa_vg_inst.material_index];
    // The normal matrix holds the inverse-transpose columns, so transposing it inverts the
    // model's upper 3x3.
    let raa_vg_basis = mat3x3<f32>(
        raa_vg_inst.normal0.xyz,
        raa_vg_inst.normal1.xyz,
        raa_vg_inst.normal2.xyz,
    );
    let raa_vg_local_position =
        transpose(raa_vg_basis) * (raa_vg_position - raa_vg_inst.model3.xyz);
    var raa_vg_normal = normalize(raa_vg_normal_word.xyz);
    let raa_vg_model = mat3x3<f32>(
        raa_vg_inst.model0.xyz,
        raa_vg_inst.model1.xyz,
        raa_vg_inst.model2.xyz,
    );
    // The tangent follows the stored (unflipped) normal, as the forward tangent stream does.
    let raa_vg_tangent_word = raa_vg_ids_word.z;
    var raa_vg_tangent_value: vec4<f32>;
    if (raa_vg_tangent_word & 0x80000000u) != 0u {
        raa_vg_tangent_value = raa_vg_unpack_tangent(raa_vg_tangent_word);
    } else {
        raa_vg_tangent_value = raa_vg_tangent(raa_vg_model, raa_vg_normal);
    }
    let raa_vg_front_facing = raa_vg_normal_word.w > 0.0;
    if (!raa_vg_front_facing && (raa_vg_record.header.z & RAA_FLAG_DOUBLE_SIDED) != 0u) {
        raa_vg_normal = -raa_vg_normal;
    }
    var raa_vg_input: MaterialInput;
    raa_vg_input.position = raa_vg_position;
    raa_vg_input.local_position = raa_vg_local_position;
    raa_vg_input.normal = raa_vg_normal;
    raa_vg_input.tangent = raa_vg_tangent_value;
    raa_vg_input.uv = raa_vg_uv_motion_word.xy;
    // The resolved albedo holds the interpolated per-vertex colour, linear rgba at f32 (white
    // without a stream; the section's shading colour when it has one), unless a debug view
    // replaced it: exactly the forward path's colour varying.
    var raa_vg_color = vec4<f32>(1.0);
    if (raa_vg_shade.debug_view == 0u) {
        raa_vg_color = textureLoad(raa_vg_uv_motion_albedo, raa_vg_pixel, RAA_VG_ALBEDO_LAYER, 0);
    }
    raa_vg_input.color = raa_vg_color;
    raa_vg_input.view_dir = normalize(raa_frame.camera_pos.xyz - raa_vg_position);
    raa_vg_input.time = raa_frame.camera_pos.w;
    raa_vg_input.front_facing = raa_vg_front_facing;
    raa_vg_input.frag_coord = frag;
    raa_vg_input.instance_params = raa_extras[raa_vg_slot].params;
    raa_vg_input.record = raa_vg_record;
    raa_vg_out.covered = true;
    raa_vg_out.input = raa_vg_input;
    raa_vg_out.slot = raa_vg_slot;
    raa_vg_out.depth = raa_vg_depth;
    raa_vg_out.motion = raa_vg_uv_motion_word.zw;
    return raa_vg_out;
}
"#;

#[cfg(test)]
mod tests {
    use crate::{
        CLOUD_SHADOW_WGSL, Composer, DEPTH_WGSL, LIB_WGSL, MaterialFnId, MaterialFnRegistry,
        PRELUDE_WGSL, VG_SURFACE_WGSL,
    };

    const PROBE: &str = "
@fragment
fn probe(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let raa_vg_surface = raa_vg_material_input(frag);
    let o = material_main(raa_vg_surface.input);
    return vec4<f32>(o.base_color * select(0.0, 1.0, raa_vg_surface.covered), o.opacity);
}";

    fn module() -> String {
        let reg = MaterialFnRegistry::new();
        let standard = &reg.get(MaterialFnId::STANDARD).expect("raa.standard").wgsl;
        format!(
            "{PRELUDE_WGSL}\n{LIB_WGSL}\n{CLOUD_SHADOW_WGSL}\n{standard}\n\
             {DEPTH_WGSL}\n{VG_SURFACE_WGSL}\n{PROBE}"
        )
    }

    #[test]
    fn surface_declarations_validate_with_the_standard_material() {
        if let Err(e) = Composer::validate(&module()) {
            panic!("{}: {}", e.code, e.message);
        }
    }

    #[test]
    fn group_two_holds_the_three_textures_and_the_shade_record() {
        let source = module();
        let m = naga::front::wgsl::parse_str(&source).expect("parse");
        let global = |name: &str| {
            m.global_variables
                .iter()
                .find(|(_, v)| v.name.as_deref() == Some(name))
                .map(|(_, v)| v)
                .unwrap_or_else(|| panic!("{name} declared"))
        };
        let sampled = |kind: naga::ScalarKind, arrayed: bool| naga::TypeInner::Image {
            dim: naga::ImageDimension::D2,
            arrayed,
            class: naga::ImageClass::Sampled { kind, multi: false },
        };
        // uv/motion and colour are the two layers of binding 2; binding 3 stays unused.
        let mut seen = Vec::new();
        for (index, (name, kind, arrayed)) in [
            ("raa_vg_ids", naga::ScalarKind::Uint, false),
            ("raa_vg_normal", naga::ScalarKind::Float, false),
            ("raa_vg_uv_motion_albedo", naga::ScalarKind::Float, true),
        ]
        .into_iter()
        .enumerate()
        {
            let var = global(name);
            assert_eq!(var.space, naga::AddressSpace::Handle);
            assert_eq!(
                var.binding,
                Some(naga::ResourceBinding {
                    group: 2,
                    binding: index as u32,
                }),
                "{name}"
            );
            assert_eq!(m.types[var.ty].inner, sampled(kind, arrayed), "{name}");
            seen.push(index as u32);
        }
        let shade = global("raa_vg_shade");
        assert_eq!(shade.space, naga::AddressSpace::Uniform);
        assert_eq!(
            shade.binding,
            Some(naga::ResourceBinding {
                group: 2,
                binding: 4,
            })
        );
        let (handle, ty) = m
            .types
            .iter()
            .find(|(_, t)| t.name.as_deref() == Some("VgShadeGpu"))
            .expect("VgShadeGpu");
        assert_eq!(shade.ty, handle);
        let naga::TypeInner::Struct { members, span } = &ty.inner else {
            panic!("VgShadeGpu is a struct");
        };
        assert_eq!(*span, 16);
        assert_eq!(
            members
                .iter()
                .map(|m| m.name.as_deref())
                .collect::<Vec<_>>(),
            [
                Some("material_fn"),
                Some("debug_view"),
                Some("pad0"),
                Some("pad1")
            ]
        );
        let mut layouter = naga::proc::Layouter::default();
        layouter.update(m.to_ctx()).expect("layout");
        assert_eq!(layouter[handle].size, 16);
        seen.push(4);
        let mut all: Vec<u32> = m
            .global_variables
            .iter()
            .filter_map(|(_, v)| v.binding.as_ref())
            .filter(|b| b.group == 2)
            .map(|b| b.binding)
            .collect();
        all.sort_unstable();
        assert_eq!(all, seen);
    }
}
