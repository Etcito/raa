//! The liquid material functions on the baseline path (S52): `raa.liquid.water` keeps the full engine's name and record
//! layout (raa-liquid `builtins.rs`, so a host's desc maps unchanged) over a cheap PS3-style shader (`wgsl/water.wgsl`):
//! no transmission pass, no OIT, no vertex displacement. A material using it is drawn in the transparent batch.

use raa_lit::FLAG_TRANSPARENT;
use raa_matfn::{BuiltinFn, DrawClass, ParamKind, ParamSpec};

const fn wave(name: &'static str, default: [f32; 4], slot: usize) -> ParamSpec {
    ParamSpec { name, kind: ParamKind::Vec4, default, slot: (slot, 0) }
}

const fn float(name: &'static str, default: f32, slot: (usize, usize)) -> ParamSpec {
    ParamSpec { name, kind: ParamKind::Float, default: [default, 0.0, 0.0, 0.0], slot }
}

/// The parameters of raa-liquid's water, same names, defaults and slots (the waves are accepted and unused here).
static WATER_PARAMS: [ParamSpec; 12] = [
    wave("wave0", [0.05, 2.2, 0.3, 0.6], 0),
    wave("wave1", [0.03, 1.2, 1.4, 0.5], 1),
    wave("wave2", [0.016, 0.7, -0.7, 0.4], 2),
    wave("wave3", [0.008, 0.42, 2.4, 0.35], 3),
    wave("speeds", [1.8533, 1.3688, 1.0454, 0.8098], 4),
    ParamSpec { name: "deepColor", kind: ParamKind::Color, default: [0.0, 0.42, 0.62, 0.0], slot: (5, 0) },
    float("clarity", 0.6, (5, 3)),
    ParamSpec { name: "shallowColor", kind: ParamKind::Color, default: [0.3, 0.9, 0.82, 0.0], slot: (6, 0) },
    float("foamWidth", 0.3, (6, 3)),
    float("foamAmount", 0.9, (7, 0)),
    float("detailStrength", 0.03, (7, 1)),
    float("detailScale", 1.4, (7, 2)),
];

/// Material functions the baseline adds to the S11 built-ins (pass as `ExtraBuiltins` when mapping a desc).
pub static BASELINE_BUILTINS: &[BuiltinFn] = &[BuiltinFn {
    name: "raa.liquid.water",
    wgsl: include_str!("wgsl/water.wgsl"),
    params: &WATER_PARAMS,
    flags: FLAG_TRANSPARENT,
    class: DrawClass::Transparent,
}];

#[cfg(test)]
mod tests {
    use super::*;
    use raa_matfn::{Blend, ExtraBuiltins, MaterialFnRegistry, StandardOverrides, SurfaceDesc};

    #[test]
    fn a_puddle_desc_maps_to_the_transparent_water_stand_in() {
        let mut reg = MaterialFnRegistry::new();
        raa_matfn::register_builtins(&mut reg).unwrap();
        for b in BASELINE_BUILTINS {
            reg.register_builtin(b.name, b.wgsl).unwrap();
        }
        let mut extras = ExtraBuiltins::default();
        extras.push(BASELINE_BUILTINS);
        // sdfm's puddleMaterial (src/app/paramesh/puddle-impacts.ts).
        let desc = SurfaceDesc {
            function: "raa.liquid.water".into(),
            params: vec![
                ("wave0".into(), vec![0.0, 1.0, 0.0, 0.0]),
                ("clarity".into(), vec![0.92]),
                ("deepColor".into(), vec![0.1, 0.29, 0.34]),
                ("shallowColor".into(), vec![0.48, 0.77, 0.76]),
                ("foamWidth".into(), vec![0.003]),
                ("foamAmount".into(), vec![0.0]),
                ("detailStrength".into(), vec![0.002]),
            ],
            blend: Blend::Transmissive,
            overrides: StandardOverrides {
                transmission: Some(1.0),
                ior: Some(1.33),
                thickness: Some(0.06),
                roughness: Some(0.04),
                ..StandardOverrides::default()
            },
            ..SurfaceDesc::default()
        };
        let m = raa_matfn::map_desc_with(&desc, &reg, &extras, |_| true).unwrap();
        assert!(m.flags & FLAG_TRANSPARENT != 0);
        assert!((m.params[5][3] - 0.92).abs() < 1e-6, "{:?}", m.params[5]);
    }
}
