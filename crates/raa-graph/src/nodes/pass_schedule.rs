//! Family `pass_schedule`: `pass.schedule`, the per-pass temporal schedule of a recipe. Each
//! schedulable signal pass gets a period (1, 2 or 4 frames) and a phase: it records on frames
//! `n % period == phase` and its output is held on the others, so different phases stagger the
//! passes over the frames (shadows on A, AO on B, ...). No port, no pipeline entry: the
//! `pass_schedule` extension sets raa-pipeline `PassSchedules` on the lit renderer.

use raa_pipeline::{PassSchedule, PassSchedules};

use crate::catalog::{
    Category, NodeFamily, NodeTypeSpec, ParamBinding, ParamKind, ParamSpec, ParamValue, Rebuild,
};

/// The node type id.
pub const TYPE: &str = "pass.schedule";

/// The `<pass>Period` options.
pub const PERIODS: [&str; 3] = ["1", "2", "4"];

/// `(key prefix, group)` of the scheduled passes, in [`PassSchedules`] field order.
pub const PASSES: [(&str, &str); 6] = [
    ("cascades", "Sun shadow cascades (shadow.csm)"),
    ("ao", "Ambient occlusion (ao.gtao)"),
    ("contact", "Contact shadows (shadow.contact)"),
    ("giResolve", "DDGI screen resolve (gi.ddgi)"),
    ("giUpdate", "DDGI probe update batches (gi.ddgi)"),
    ("forward", "Forward shading (forward; pass.taa reprojects the skipped frames)"),
];

const PERIOD_KEYS: [&str; 6] = [
    "cascadesPeriod",
    "aoPeriod",
    "contactPeriod",
    "giResolvePeriod",
    "giUpdatePeriod",
    "forwardPeriod",
];
const PHASE_KEYS: [&str; 6] = [
    "cascadesPhase",
    "aoPhase",
    "contactPhase",
    "giResolvePhase",
    "giUpdatePhase",
    "forwardPhase",
];

const ROUND_ROBIN_KEY: &str = "cascadesRoundRobin";

pub fn family() -> Box<dyn NodeFamily> {
    Box::new(PassScheduleFamily)
}

struct PassScheduleFamily;

fn param(
    key: &'static str,
    label: &'static str,
    group: &'static str,
    kind: ParamKind,
    default: ParamValue,
) -> ParamSpec {
    let int = kind == ParamKind::Int;
    ParamSpec {
        key,
        label,
        group,
        kind,
        default,
        min: int.then_some(0.0),
        max: int.then_some(3.0),
        step: int.then_some(1.0),
        options: if int { &[] } else { &PERIODS },
        unit: if int { "" } else { "frames" },
        rebuild: Rebuild::None,
        primary: false,
        unstated_range: false,
        binding: ParamBinding::Node,
        source: "crates/raa-pipeline/src/interlace.rs",
    }
}

/// The schedules of a `pass.schedule` node's parameters (absent ones at their default).
pub fn schedules_from_params(params: &[(String, ParamValue)]) -> PassSchedules {
    let of = |i: usize| {
        let mut period = 1;
        let mut phase = 0;
        for (key, value) in params {
            match value {
                ParamValue::Enum(v) if key == PERIOD_KEYS[i] => period = v.parse().unwrap_or(1),
                ParamValue::Int(v) if key == PHASE_KEYS[i] => phase = (*v).max(0) as u32,
                ParamValue::Number(v) if key == PHASE_KEYS[i] => phase = v.max(0.0) as u32,
                _ => {}
            }
        }
        PassSchedule::new(period, phase)
    };
    let round_robin = params
        .iter()
        .any(|(key, value)| key == ROUND_ROBIN_KEY && *value == ParamValue::Bool(true));
    PassSchedules {
        cascades: of(0),
        cascades_round_robin: round_robin,
        ao: of(1),
        contact: of(2),
        gi_resolve: of(3),
        gi_update: of(4),
        forward: of(5),
    }
}

impl NodeFamily for PassScheduleFamily {
    fn name(&self) -> &'static str {
        "pass_schedule"
    }

    fn node_types(&self) -> Vec<NodeTypeSpec> {
        let mut params = Vec::new();
        for (i, (_, group)) in PASSES.iter().enumerate() {
            params.push(param(
                PERIOD_KEYS[i],
                "Rendered every",
                group,
                ParamKind::Enum,
                ParamValue::Enum("1".into()),
            ));
            params.push(param(
                PHASE_KEYS[i],
                "On frame (n mod period)",
                group,
                ParamKind::Int,
                ParamValue::Int(0),
            ));
        }
        let mut round_robin = param(
            ROUND_ROBIN_KEY,
            "One cascade per frame (round-robin)",
            PASSES[0].1,
            ParamKind::Bool,
            ParamValue::Bool(false),
        );
        round_robin.options = &[];
        round_robin.unit = "";
        params.insert(2, round_robin);
        vec![NodeTypeSpec {
            id: TYPE,
            version: 1,
            category: Category::Lighting,
            label: "Per-pass schedule",
            description: "The temporal schedule of the lighting signal passes: each one is rendered every 1, 2 or 4 frames on its own phase and its last output is held in between (sun cascades with their matrices, AO, contact shadows, DDGI screen resolve), so the work of a frame is staggered (e.g. cascades on even frames, AO on odd ones). The forward shading itself can be scheduled: on its off frames only the prepass runs and pass.taa reprojects the previous image with the new depth and motion (the graph needs a pass.taa). The DDGI probe update is time-sliced by pass.gi.ddgi budgetMs.",
            pass: None,
            contributor: false,
            default_order: 5,
            multi_instance: false,
            side_effect: true,
            required_in_graph: false,
            inputs: vec![],
            outputs: vec![],
            params,
            budgets: vec![],
            upgrade: |from, _| Err(format!("no upgrade from version {from}")),
            family: self.name(),
        }]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::Catalog;

    #[test]
    fn schedule_node_params_map_to_pass_schedules() {
        let c = Catalog::build();
        let node = c.node(TYPE).expect("schedule node");
        assert_eq!(node.params.len(), 13);
        let params = vec![
            ("cascadesPeriod".to_string(), ParamValue::Enum("2".into())),
            ("aoPeriod".to_string(), ParamValue::Enum("2".into())),
            ("aoPhase".to_string(), ParamValue::Int(1)),
            ("giResolvePeriod".to_string(), ParamValue::Enum("4".into())),
            ("giResolvePhase".to_string(), ParamValue::Int(3)),
        ];
        let s = schedules_from_params(&params);
        assert_eq!(s.cascades, PassSchedule { period: 2, phase: 0 });
        assert_eq!(s.ao, PassSchedule { period: 2, phase: 1 });
        assert_eq!(s.contact, PassSchedule::default());
        assert_eq!(s.gi_resolve, PassSchedule { period: 4, phase: 3 });
        assert!(schedules_from_params(&[]).is_default());
    }
}
