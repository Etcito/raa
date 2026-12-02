//! Animation graph brick for RAA (S19): document model, refusals and caps.
//! Written from the S19 contract; Sketchbook `GraphEntity` is not ported.
//! The public tick is [`GraphRuntime::step`]; its ordering is documented in `runtime`.
//!
//! [`layered`] is the second evaluator of this crate: the parameter-driven, allocation-free layered pose
//! (masks, additive layers, 1D blends, two-bone and aim IK, skin matrices) that drives a presentation frame. It is
//! presentation, never part of the S19 simulation tick above (see its module docs for what is deterministic).

pub mod blend_weights;
pub mod canon;
pub mod decode;
pub mod error;
pub mod layered;
pub mod layers;
pub mod load;
pub mod model;
pub mod motion;
pub mod output;
pub mod params;
pub mod runtime;
pub mod scenario;
pub mod scenario_data;
pub mod snapshot;
pub mod state;
pub mod transitions;
pub mod triangulation;

pub use blend_weights::{BlendWeight, evaluate, evaluate_1d, evaluate_2d};
pub use canon::{graph_value, to_canonical};
pub use decode::{GraphParts, decode_conditions, decode_document};
pub use error::{GraphError, codes};
pub use load::{Compiled, decode_graph};
pub use model::{
    BlendPoint, BlendSpace, CondOp, Condition, GRAPH_CAPS, Graph, GraphCaps, GraphRootMotion,
    Layer, Machine, Num, Param, ParamType, State, Transition, WILDCARD,
};
pub use motion::{Contribution, blend_local};
pub use output::{GraphEvent, RootDelta, TickOut};
pub use runtime::{Frame, GraphRuntime};
pub use scenario::{
    Rollback, RouteEntry, SCENARIO_TICKS, ScenarioEvent, ScenarioRun, ScenarioTick, run,
    run_penguin,
};
pub use triangulation::{Triangulation, triangulate};
pub use {
    params::{ParamValue, Params},
    state::{Crossfade, GraphState, LayerState},
};
