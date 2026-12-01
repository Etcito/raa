//! Graph controls for the existing spherical capture and forward lighting.

use raa_sdf_trace::mesh::{SPHERICAL_GI_NAME, SphericalGiSettings};

use crate::catalog::{
    Category, FeatureId, NodeFamily, NodeTypeSpec, ParamBinding, ParamKind, ParamSpec, ParamValue,
    PortSpec, PortType, Rebuild, ShaderStage, SizeSpec, StageBudget,
};
use crate::error::{Issue, Severity, Stage};
use crate::format::{GraphDoc, NodeDoc};
use crate::mesh_indirect::{
    SPHERICAL_INPUT, SPHERICAL_OUTPUT, SPHERICAL_SOURCE, mesh_grid_consumer,
};
use crate::validate::ValidateCtx;

use crate::runtime_lighting::{ISOLATION, SPHERICAL, SPHERICAL_TYPE, spherical_get, spherical_set};

const FORWARD: &str = "pass.forward";
const DEBUG_OPTIONS: &[&str] = &["off", "boundaries", "occupancy", "age", "light-hash"];
const SUN_REFRESH_OPTIONS: &[&str] = &["reshade", "recapture"];

pub fn family() -> Box<dyn NodeFamily> {
    Box::new(RuntimeLighting)
}

struct RuntimeLighting;

impl NodeFamily for RuntimeLighting {
    fn name(&self) -> &'static str {
        "runtime_lighting"
    }

    fn node_types(&self) -> Vec<NodeTypeSpec> {
        let defaults = SphericalGiSettings::default();
        let params = [
            (
                "sphereSubdivision",
                "Sphere subdivision",
                ParamKind::Int,
                Some((0.0, 6.0)),
                &[][..],
                Rebuild::Resources,
            ),
            (
                "exponentialPower",
                "Radial exponent",
                ParamKind::Number,
                Some((0.0, 2.0)),
                &[][..],
                Rebuild::Resources,
            ),
            (
                "clipStart",
                "Inner radius",
                ParamKind::Number,
                Some((0.0, f64::from(f32::MAX))),
                &[][..],
                Rebuild::Resources,
            ),
            (
                "zMax",
                "Outer radius",
                ParamKind::Number,
                Some((0.0, f64::from(f32::MAX))),
                &[][..],
                Rebuild::Resources,
            ),
            (
                "channelMask",
                "Sky, sun and local light mask",
                ParamKind::Int,
                Some((0.0, 7.0)),
                &[][..],
                Rebuild::None,
            ),
            (
                "debug",
                "Spherical diagnostic",
                ParamKind::Enum,
                None,
                DEBUG_OPTIONS,
                Rebuild::None,
            ),
            (
                "maxProbes",
                "Probe budget",
                ParamKind::Int,
                Some((16.0, 4096.0)),
                &[][..],
                Rebuild::Resources,
            ),
            (
                "captureFaces",
                "Captured faces per frame",
                ParamKind::Int,
                Some((1.0, 1024.0)),
                &[][..],
                Rebuild::None,
            ),
            (
                "captureMs",
                "Capture GPU ms per frame",
                ParamKind::Number,
                Some((0.0, 50.0)),
                &[][..],
                Rebuild::None,
            ),
            (
                "burstMs",
                "Burst capture GPU ms",
                ParamKind::Number,
                Some((0.0, 50.0)),
                &[][..],
                Rebuild::None,
            ),
            (
                "probeCache",
                "Cached probes",
                ParamKind::Int,
                Some((0.0, 4096.0)),
                &[][..],
                Rebuild::Resources,
            ),
            (
                "skySamples",
                "Sky samples per texel",
                ParamKind::Int,
                Some((0.0, 64.0)),
                &[][..],
                Rebuild::None,
            ),
            (
                "lightSamples",
                "Local light samples per texel",
                ParamKind::Int,
                Some((0.0, 64.0)),
                &[][..],
                Rebuild::None,
            ),
            (
                "parallaxRange",
                "Parallax patch range",
                ParamKind::Number,
                Some((0.0, 10000.0)),
                &[][..],
                Rebuild::None,
            ),
            (
                "sphereDirect",
                "Sphere-only direct lighting",
                ParamKind::Bool,
                None,
                &[][..],
                Rebuild::None,
            ),
            (
                "directSunRange",
                "Cascaded sun range",
                ParamKind::Number,
                Some((0.0, 10000.0)),
                &[][..],
                Rebuild::None,
            ),
            (
                "frontProbes",
                "Probes on the normal side (experimental)",
                ParamKind::Bool,
                None,
                &[][..],
                Rebuild::None,
            ),
            (
                "autoRange",
                "Outer radius from scene bounds",
                ParamKind::Bool,
                None,
                &[][..],
                Rebuild::None,
            ),
            (
                "screenAo",
                "Screen AO (GTAO) on the spherical irradiance",
                ParamKind::Bool,
                None,
                &[][..],
                Rebuild::None,
            ),
            (
                "sunRefresh",
                "Sun direction change",
                ParamKind::Enum,
                None,
                SUN_REFRESH_OPTIONS,
                Rebuild::None,
            ),
            (
                "sunFaces",
                "Re-shaded faces per frame",
                ParamKind::Int,
                Some((6.0, 24576.0)),
                &[][..],
                Rebuild::None,
            ),
            (
                "skyTransfer",
                "Sky SH transfer",
                ParamKind::Bool,
                None,
                &[][..],
                Rebuild::None,
            ),
            (
                "lightReach",
                "Per-face light reach test",
                ParamKind::Bool,
                None,
                &[][..],
                Rebuild::None,
            ),
            (
                "lightThreshold",
                "Light reach threshold",
                ParamKind::Number,
                Some((0.0, 1000.0)),
                &[][..],
                Rebuild::None,
            ),
            (
                "insideCapture",
                "Probes inside solids capture from past the solid",
                ParamKind::Bool,
                None,
                &[][..],
                Rebuild::None,
            ),
        ];
        vec![NodeTypeSpec {
            id: SPHERICAL_TYPE,
            version: 1,
            category: Category::Gi,
            label: "Spherical GI",
            description: "Capture free-space probes on a camera-centred spherical grid and sample them with parallax and visibility.",
            pass: Some(SPHERICAL_GI_NAME),
            contributor: false,
            default_order: 58,
            multi_instance: false,
            side_effect: false,
            required_in_graph: false,
            inputs: vec![],
            outputs: vec![lookup_port(SPHERICAL_OUTPUT, &[], false)],
            params: params
                .into_iter()
                .map(|(key, label, kind, range, options, rebuild)| {
                    let mut spec = setting(
                        SPHERICAL,
                        key,
                        label,
                        kind,
                        spherical_get(defaults, key).expect("spherical setting"),
                        options,
                    );
                    if let Some((min, max)) = range {
                        spec.min = Some(min);
                        spec.max = Some(max);
                    }
                    if matches!(spec.kind, ParamKind::Int) {
                        spec.step = Some(1.0);
                    }
                    if matches!(key, "clipStart" | "zMax") {
                        spec.unit = "m";
                    }
                    spec.rebuild = rebuild;
                    spec
                })
                .collect(),
            // The spherical capture kernel is the larger of the two compute entry points.
            budgets: vec![StageBudget {
                stage: ShaderStage::Compute,
                sampled_textures: 1,
                samplers: 1,
                storage_textures: 0,
                storage_buffers: 7,
                uniform_buffers: 2,
            }],
            upgrade: |from, _| Err(format!("no upgrade from version {from}")),
            family: self.name(),
        }]
    }

    fn extend_types(&self, types: &mut Vec<NodeTypeSpec>) {
        if let Some(forward) = types.iter_mut().find(|node| node.id == FORWARD) {
            forward.inputs.push(spherical_lookup_input());
            forward.params.push(setting(
                ISOLATION,
                "lightingOutput",
                "Lighting output",
                ParamKind::Enum,
                ParamValue::Enum("combined".into()),
                &[
                    "combined",
                    "direct",
                    "indirect",
                    "shadow",
                    "layers",
                    "layers-signals",
                    "layers-interlaced",
                ],
            ));
            forward.params.push(setting(
                ISOLATION,
                "localShadows",
                "Local shadows",
                ParamKind::Enum,
                ParamValue::Enum("authored".into()),
                &["authored", "screen-space"],
            ));
        }
        if let Some(ao) = types.iter_mut().find(|node| node.id == "pass.ao.gtao") {
            ao.params.push(setting(
                FeatureId::Gtao,
                "indirectDiffuse",
                "Attenuate indirect diffuse",
                ParamKind::Bool,
                ParamValue::Bool(false),
                &[],
            ));
            ao.params.push(setting(
                FeatureId::Gtao,
                "algorithm",
                "Algorithm",
                ParamKind::Enum,
                ParamValue::Enum("gtao".into()),
                &["gtao", "cortao"],
            ));
        }
    }

    fn validate_links(&self, doc: &GraphDoc, issues: &mut Vec<Issue>) {
        validate_links(doc, issues);
    }

    fn validate_node(
        &self,
        node: &NodeDoc,
        spec: &NodeTypeSpec,
        _: &ValidateCtx<'_>,
        issues: &mut Vec<Issue>,
    ) {
        if spec.id != SPHERICAL_TYPE {
            return;
        }
        let mut settings = SphericalGiSettings::default();
        for (key, value) in &node.params {
            let Some(param) = spec.params.iter().find(|param| param.key == key) else {
                return;
            };
            let Ok(value) = ParamValue::from_json(&param.kind, value) else {
                return;
            };
            if spherical_set(&mut settings, key, &value).is_err() {
                // The catalog reports individual kind, key and range errors.
                return;
            }
        }
        if let Err(error) = settings.validate() {
            issues.push(Issue {
                code: "graph.param_range",
                severity: Severity::Error,
                stage: Stage::Structure,
                node: Some(node.id.clone()),
                port: None,
                param: Some("zMax".into()),
                link: None,
                message: error.message().into(),
                fix: "Set zMax greater than clipStart and use a representable radial grid.".into(),
            });
        }
    }
}

fn setting(
    feature: FeatureId,
    key: &'static str,
    label: &'static str,
    kind: ParamKind,
    default: ParamValue,
    options: &'static [&'static str],
) -> ParamSpec {
    ParamSpec {
        key,
        label,
        group: "Lighting",
        kind,
        default,
        min: None,
        max: None,
        step: None,
        options,
        unit: "",
        rebuild: Rebuild::None,
        primary: false,
        unstated_range: false,
        binding: ParamBinding::Setting { feature, key },
        source: "runtime_lighting.rs",
    }
}

pub(crate) fn spherical_lookup_input() -> PortSpec {
    lookup_port(SPHERICAL_INPUT, SPHERICAL_SOURCE, true)
}

fn lookup_port(
    key: &'static str,
    default_source: &'static [&'static str],
    absent_ok: bool,
) -> PortSpec {
    PortSpec {
        key,
        label: "Spherical irradiance lookup",
        ty: PortType::Buffer,
        format: None,
        size: SizeSpec::Scale(1.0),
        mips: 1,
        layers: 1,
        required: false,
        default_source,
        absent_ok,
        generic: false,
        history: false,
        slot: None,
    }
}

/// Only shader stages with a dedicated spherical binding can read this buffer.
fn validate_links(doc: &GraphDoc, issues: &mut Vec<Issue>) {
    for (index, link) in doc.links.iter().enumerate() {
        let source = doc.nodes.iter().find(|node| node.id == link.from.node);
        if link.from.port != SPHERICAL_OUTPUT
            || !source.is_some_and(|node| node.type_id == SPHERICAL_TYPE)
        {
            continue;
        }
        let target = doc.nodes.iter().find(|node| node.id == link.to.node);
        if link.to.port == SPHERICAL_INPUT
            && target
                .is_some_and(|node| node.type_id == FORWARD || mesh_grid_consumer(&node.type_id))
        {
            continue;
        }
        issues.push(Issue {
            code: "graph.fixed_wiring",
            severity: Severity::Error,
            stage: Stage::Structure,
            node: Some(link.to.node.clone()),
            port: Some(link.to.port.clone()),
            param: None,
            link: Some(index as u32),
            message: "The spherical lookup buffer requires a dedicated lighting binding.".into(),
            fix: "Connect lookup to sphericalLookup on forward or a mesh trace stage with a spherical input.".into(),
        });
    }
}
