//! The WebGL2 render graph family (ARCHITECTURE.md S52): the `gl.*` node catalog, validation of a `target: "webgl2"`
//! `raa.render-graph` document, the stock tier graphs and the `BaselineConfig` a valid graph sets.
//! STUB: the interface below is fixed; the bodies land with the catalog card.

use raa_graph::error::Issue;
use raa_graph::format::GraphDoc;
use raa_loader::json::JsonValue;

use crate::config::BaselineConfig;

/// The document `target` of the family.
pub const TARGET: &str = "webgl2";

/// A parsed, validated WebGL2 graph and the configuration it sets.
#[derive(Clone, Debug)]
pub struct GlGraph {
    pub doc: GraphDoc,
    pub config: BaselineConfig,
    /// Warnings of a valid graph (errors make `load` fail).
    pub warnings: Vec<Issue>,
}

/// The `raa.render-graph-catalog` JSON of the family (with `"target": "webgl2"`; starters = the stock tier graphs).
pub fn catalog_json() -> JsonValue {
    JsonValue::Null
}

/// The stock tier graphs: (name, JSON text).
pub fn starters() -> Vec<(&'static str, &'static str)> {
    Vec::new()
}

/// Parse stage: the document object, `target` must be "webgl2".
pub fn parse_value(_value: &JsonValue) -> Result<GraphDoc, Vec<Issue>> {
    Err(Vec::new())
}

/// Structure validation against the family catalog; issues sorted, errors and warnings.
pub fn validate(_doc: &GraphDoc) -> Vec<Issue> {
    Vec::new()
}

/// The configuration a valid graph sets (absent optional nodes = off, absent settings nodes = defaults).
pub fn config_of(_doc: &GraphDoc) -> BaselineConfig {
    BaselineConfig::default()
}

/// Parse + validate + config. Any error-severity issue gives `Err(all issues)`.
pub fn load(value: &JsonValue) -> Result<GlGraph, Vec<Issue>> {
    let doc = parse_value(value)?;
    let issues = validate(&doc);
    let config = config_of(&doc);
    Ok(GlGraph { doc, config, warnings: issues })
}

/// The canonical JSON of a document, with `"target": "webgl2"`.
pub fn doc_to_json(_doc: &GraphDoc) -> JsonValue {
    JsonValue::Null
}
