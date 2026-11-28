//! Executor extension `pass_schedule`: sets the per-pass temporal schedules of the plan's
//! `pass.schedule` node on the lit renderer; a plan without the node, and `clear`, restore
//! every pass on every frame.

use raa_pipeline::PassSchedules;

use crate::error::Issue;
use crate::exec::{ExecExtension, FeatureHandles};
use crate::plan::GraphPlan;
use crate::registry::pass_schedule::{TYPE, schedules_from_params};

pub fn extension() -> Box<dyn ExecExtension> {
    Box::new(PassScheduleExtension)
}

struct PassScheduleExtension;

impl ExecExtension for PassScheduleExtension {
    fn name(&self) -> &'static str {
        "pass_schedule"
    }

    fn apply(
        &mut self,
        plan: &GraphPlan,
        _previous: Option<&GraphPlan>,
        h: &mut FeatureHandles<'_>,
    ) -> Result<(), Vec<Issue>> {
        let schedules = plan
            .nodes
            .iter()
            .find(|node| node.type_id == TYPE)
            .map(|node| schedules_from_params(&node.params))
            .unwrap_or_default();
        if let Some(lit) = h.lit.as_deref_mut() {
            lit.set_pass_schedules(schedules);
        }
        Ok(())
    }

    fn clear(&mut self, h: &mut FeatureHandles<'_>) {
        if let Some(lit) = h.lit.as_deref_mut() {
            lit.set_pass_schedules(PassSchedules::default());
        }
    }
}
