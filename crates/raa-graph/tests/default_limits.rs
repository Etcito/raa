//! Graph passes build and record on a device with WebGPU's default limits (`software_gpu` holds
//! exactly `wgpu::Limits::default()`): an engine that asks a large adapter for its maximum would
//! hide a layout over the defaults until a default-limits browser invalidates the whole frame.
#![cfg(not(target_arch = "wasm32"))]

use raa_core::testing::{block_on, skip, software_gpu};
use raa_core::{FrameGraph, GpuContext, MaterialId, OffscreenTarget, wgpu};
use raa_geom::builtin::DebugCube;
use raa_geom::{GeometryProvider, MeshData, ParamValue, Params, Quality};
use raa_graph::exec::{FeatureHandles, GraphExecutor, HandleSet, NodeStats};
use raa_graph::learned::{AreaPilot, AreaPilotPackage, AreaPilotRect};
use raa_lit::{AttributedMesh, LitOptions, LitRenderer};
use raa_pipeline::Pipeline;
use raa_scene::{RenderList, Scene, Transform};
use std::{cell::RefCell, rc::Rc};

const SIZE: (u32, u32) = (64, 48);
const SURFACE: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

fn default_gpu(test: &str) -> Option<GpuContext> {
    let Some(gpu) = software_gpu() else {
        skip(test, "software_gpu returned None");
        return None;
    };
    assert_eq!(
        gpu.limits(),
        wgpu::Limits::default(),
        "software_gpu must hold the WebGPU default limits"
    );
    Some(gpu)
}

/// Applies `text` with a lit renderer (msaa 1) and a debug cube, renders `frames` frames inside
/// a validation error scope and returns the executor stats of the last frame.
fn render(gpu: &GpuContext, text: &str, frames: u32) -> Vec<NodeStats> {
    let errors = gpu.device().push_error_scope(wgpu::ErrorFilter::Validation);
    let pipeline = Rc::new(RefCell::new(Pipeline::new(gpu, SURFACE, false)));
    let mut lit = LitRenderer::new(
        gpu,
        &pipeline,
        LitOptions {
            max_instances: 16,
            max_materials: 4,
            msaa: 1,
        },
    )
    .expect("lit renderer");
    let mut mesh = MeshData::new();
    DebugCube
        .generate(
            &Params::new().with("half", ParamValue::Scalar(0.5)),
            Quality::LOD0,
            &mut mesh,
        )
        .expect("debug cube");
    let asset = lit
        .upload(gpu, &AttributedMesh::from_mesh(mesh))
        .expect("upload cube");
    let mesh_id = lit.submesh_ids(asset).expect("cube submesh")[0];
    let mut scene = Scene::with_capacity(1, 1);
    scene.camera.set_viewport(SIZE.0, SIZE.1);
    let node = scene
        .add_node(None, Transform::IDENTITY)
        .expect("cube node");
    scene
        .add_instance(node, mesh_id, MaterialId(0))
        .expect("cube instance");
    let mut handles = HandleSet::default();
    let mut executor = GraphExecutor::new();
    let plan = raa_graph::plan::plan_from_json(text).expect("plan");
    {
        let mut h = FeatureHandles {
            gpu,
            pipeline: &pipeline,
            handles: &mut handles,
            viewports: 1,
            msaa: 1,
            lit: Some(&mut lit),
        };
        let result = executor.set_plan(plan, None, &mut h);
        assert!(result.ok, "refused: {:?}", result.issues);
    }
    let mut graph = FrameGraph::new(SURFACE);
    Pipeline::install(&pipeline, &mut graph);
    graph.compile().expect("compile");
    let target = OffscreenTarget::new(gpu, SIZE.0, SIZE.1, SURFACE);
    let (mut list, mut tags, mut slots) = (RenderList::with_capacity(1), Vec::new(), Vec::new());
    for _ in 0..frames {
        {
            let mut h = FeatureHandles {
                gpu,
                pipeline: &pipeline,
                handles: &mut handles,
                viewports: 1,
                msaa: 1,
                lit: Some(&mut lit),
            };
            executor.frame(&mut h).expect("executor frame");
        }
        lit.prepare(gpu, &mut scene, &mut list, &mut tags, &mut slots)
            .expect("prepare lit scene");
        let commands = graph
            .execute(gpu, target.view(), target.size())
            .expect("frame");
        gpu.queue().submit([commands]);
        graph.notify_submitted();
        gpu.device()
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("device poll");
    }
    let error = block_on(errors.pop());
    assert!(error.is_none(), "GPU validation error: {error:?}");
    executor.stats()
}

fn ran(stats: &[NodeStats], id: &str) -> bool {
    stats
        .iter()
        .find(|node| node.node == id)
        .unwrap_or_else(|| panic!("no stats for `{id}`"))
        .ran
}

/// A `compute.wgsl` node at the graph budget (RG_LIMITS = the WebGPU defaults): 16 sampled
/// image inputs and 4 storage outputs beside its params, frame and sampler.
#[test]
fn compute_node_at_the_graph_budget_fits_the_webgpu_default_limits() {
    let name = "compute_node_at_the_graph_budget_fits_the_webgpu_default_limits";
    let Some(gpu) = default_gpu(name) else { return };
    let budget = raa_graph::validate::GraphLimits::CORE;
    let inputs: Vec<String> = (0..budget.sampled_textures)
        .map(|i| format!(r#"{{"key":"i{i}","type":"image2d"}}"#))
        .collect();
    let outputs: Vec<String> = (0..budget.storage_textures)
        .map(|i| format!(r#"{{"key":"o{i}","type":"image2d","format":"rgba16float"}}"#))
        .collect();
    let mut links: Vec<String> = (0..budget.sampled_textures)
        .map(|i| format!(r#"{{"from":"prepass.normal","to":"calc.i{i}"}}"#))
        .collect();
    links.extend(
        [
            ("calc.o0", "show.src"),
            ("show.color", "tonemap.color"),
            ("tonemap.color", "out.color"),
        ]
        .map(|(from, to)| format!(r#"{{"from":"{from}","to":"{to}"}}"#)),
    );
    let text = format!(
        r#"{{"format":"raa.render-graph","version":1,"name":"Compute budget",
          "nodes":[{{"id":"prepass","type":"pass.prepass"}},{{"id":"forward","type":"pass.forward"}},
            {{"id":"tonemap","type":"pass.tonemap"}},{{"id":"out","type":"output.display"}},
            {{"id":"calc","type":"compute.wgsl","inputs":[{}],"outputs":[{}],"math":null,
              "wgsl":"fn rg_main(p: vec2<u32>) {{}}"}},
            {{"id":"show","type":"view.image"}}],
          "links":[{}]}}"#,
        inputs.join(","),
        outputs.join(","),
        links.join(",")
    );
    let stats = render(&gpu, &text, 2);
    assert!(ran(&stats, "calc"), "the compute node did not dispatch");
}

/// The FP32 area inference pilot (`stem` .. `head`, 4 storage buffers and a uniform) builds and
/// dispatches on the default device. Its NHWC activations bound the scene extent: 1920x1080
/// fits the default 128 MiB storage binding, 2560x1440 is refused before any allocation.
#[test]
fn area_pilot_fits_the_webgpu_default_limits() {
    let name = "area_pilot_fits_the_webgpu_default_limits";
    let Some(gpu) = default_gpu(name) else { return };
    let defaults = wgpu::Limits::default();
    assert!(
        AreaPilotRect::full(1920, 1080)
            .check_limits(&defaults)
            .is_ok()
    );
    let refused = AreaPilotRect::full(2560, 1440).check_limits(&defaults);
    assert!(
        refused.is_err_and(|e| e.to_string()
            == "core.limit: the area inference pilot needs maxStorageBufferBindingSize \
                ≥ 235929600, the device has 134217728"),
        "2560x1440 must be refused with a readable reason"
    );
    let errors = gpu.device().push_error_scope(wgpu::ErrorFilter::Validation);
    let pilot = block_on(AreaPilot::prepare(
        &gpu,
        AreaPilotRect::full(SIZE.0, SIZE.1),
        AreaPilotPackage::embedded(),
    ))
    .expect("area pilot");
    let mut encoder = gpu.device().create_command_encoder(&Default::default());
    pilot.record_real_frame(&mut encoder, None);
    gpu.queue().submit([encoder.finish()]);
    gpu.device()
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("device poll");
    let error = block_on(errors.pop());
    assert!(error.is_none(), "GPU validation error: {error:?}");
}

/// A forward lightingOutput over the colour-attachment budget is refused when the graph is
/// applied, naming the limit, and changes nothing: "layers-interlaced" writes 5 Rgba16Float
/// targets (40 bytes per sample, default 32), so a default-limits device never reaches a forward
/// recording that fails every frame. "layers" (32 bytes) is accepted.
#[test]
fn forward_layers_over_the_attachment_budget_are_refused_when_applied() {
    use raa_graph::catalog::Catalog;
    use raa_graph::format::parse_graph;
    use raa_graph::validate::{GraphLimits, ValidateCtx};
    let name = "forward_layers_over_the_attachment_budget_are_refused_when_applied";
    let Some(gpu) = default_gpu(name) else { return };
    let pipeline = Rc::new(RefCell::new(Pipeline::new(&gpu, SURFACE, false)));
    let options = LitOptions {
        msaa: 1,
        ..LitOptions::default()
    };
    let mut lit = LitRenderer::new(&gpu, &pipeline, options).expect("lit renderer");
    let mut handles = HandleSet::default();
    let catalog = Catalog::build();
    let installed = |_: &str| true;
    let engine_options = [("msaa", raa_graph::catalog::ParamValue::Int(1))];
    let ctx = ValidateCtx {
        catalog: &catalog,
        limits: GraphLimits::CORE,
        installed: &installed,
        viewports: 1,
        engine_options: &engine_options,
    };
    let graph = |output: &str| {
        parse_graph(&format!(
            r#"{{"format":"raa.render-graph","version":1,"name":"layers","nodes":[
                {{"id":"prepass","type":"pass.prepass"}},
                {{"id":"forward","type":"pass.forward","params":{{"lightingOutput":"{output}"}}}},
                {{"id":"tonemap","type":"pass.tonemap"}},
                {{"id":"out","type":"output.display"}}],
              "links":[{{"from":"forward.color","to":"tonemap.color"}},
                {{"from":"tonemap.color","to":"out.color"}}]}}"#
        ))
        .expect("graph parses")
    };
    let mut executor = GraphExecutor::new();
    let mut h = FeatureHandles {
        gpu: &gpu,
        pipeline: &pipeline,
        handles: &mut handles,
        viewports: 1,
        msaa: 1,
        lit: Some(&mut lit),
    };
    let refused = executor.set_graph(graph("layers-interlaced"), &ctx, &mut h);
    assert!(
        !refused.ok,
        "layers-interlaced accepted on a default-limits device"
    );
    let messages: Vec<_> = refused.issues.iter().map(|i| i.message.as_str()).collect();
    assert!(
        messages.contains(
            &"core.limit: lightingOutput: the \"layers-interlaced\" forward output needs \
              maxColorAttachmentBytesPerSample ≥ 40, the device has 32"
        ),
        "{messages:?}"
    );
    assert!(
        refused
            .issues
            .iter()
            .any(|i| i.param.as_deref() == Some("lightingOutput")),
        "the refusal names the param: {:?}",
        refused.issues
    );
    assert_eq!(
        h.lit.as_deref().map(LitRenderer::forward_layers),
        Some(raa_lit::ForwardLayers::Off)
    );
    let accepted = executor.set_graph(graph("layers"), &ctx, &mut h);
    assert!(accepted.ok, "layers refused: {:?}", accepted.issues);
    assert_eq!(
        h.lit.as_deref().map(LitRenderer::forward_layers),
        Some(raa_lit::ForwardLayers::Layers)
    );
    executor.clear_graph(&mut h).expect("clear graph");
}
