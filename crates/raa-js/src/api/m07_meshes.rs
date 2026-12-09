//! m07 mesh API (S13): attributed meshes from JS typed arrays (`addMesh`, `updateMesh`),
//! their counts, sub-meshes and bounds (`meshInfo`) and instances drawing each sub-mesh
//! with its own material (`addMeshInstance`).
//!
//! Mesh refusals keep their `mesh.*` code; an unknown sub-mesh material handle throws
//! `api.unknown_handle`; a malformed `MeshDesc` (missing array, wrong array type,
//! non-number field) throws `api.invalid_argument`.

use js_sys::{Array, Float32Array, Object, Reflect, Uint8Array, Uint32Array};
use raa_core::{GpuContext, MaterialId, RaaError};
use raa_math::Vec3;
use raa_mesh::{AttributedMesh, Colors, MeshError, SubMesh, from_js_arrays};
use raa_web::FrameInput;
use wasm_bindgen::{JsCast, prelude::*};

use crate::convert::{INVALID_ARGUMENT, UNKNOWN_HANDLE, api_error, js};
use crate::engine::{Engine, InstallCtx};
use crate::state::{EngineState, MeshEntry, MeshOrigin};
use super::m07_mesh_cloth::MeshCloth;
use super::m07_mesh_debris::MeshDebris;

pub(crate) fn install(ctx: &mut InstallCtx<'_>) -> Result<(), RaaError> {
    let _ = ctx;
    Ok(())
}

/// Nothing per frame: the groups of updated meshes are rebuilt by the engine
/// (`EngineState::rebuild_dirty_groups`) right after the api files' `frame`.
pub(crate) fn frame(
    _st: &mut EngineState,
    _gpu: &GpuContext,
    _input: &FrameInput,
) -> Result<(), RaaError> {
    Ok(())
}

fn invalid(message: String) -> RaaError {
    api_error(INVALID_ARGUMENT, message)
}

/// A `mesh.*` refusal with its code kept.
fn mesh_error(e: &MeshError) -> RaaError {
    api_error(e.code(), e.message.clone())
}

/// The value at `key`, or None when it is missing, undefined or null.
pub(crate) fn field(obj: &JsValue, key: &str) -> Result<Option<JsValue>, RaaError> {
    if !obj.is_object() {
        return Err(invalid(format!(
            "expected an object holding '{key}', got a non-object"
        )));
    }
    let v = Reflect::get(obj, &JsValue::from_str(key))
        .map_err(|_| invalid(format!("cannot read '{key}'")))?;
    Ok(if v.is_undefined() || v.is_null() {
        None
    } else {
        Some(v)
    })
}

pub(crate) fn optional_f32s(desc: &JsValue, key: &str) -> Result<Option<Vec<f32>>, RaaError> {
    field(desc, key)?
        .map(|v| {
            v.dyn_ref::<Float32Array>()
                .map(Float32Array::to_vec)
                .ok_or_else(|| invalid(format!("'{key}' must be a Float32Array")))
        })
        .transpose()
}

pub(crate) fn required_f32s(desc: &JsValue, key: &str) -> Result<Vec<f32>, RaaError> {
    optional_f32s(desc, key)?.ok_or_else(|| invalid(format!("'{key}' is required")))
}

pub(crate) fn indices(desc: &JsValue) -> Result<Vec<u32>, RaaError> {
    let v = field(desc, "indices")?.ok_or_else(|| invalid("'indices' is required".into()))?;
    v.dyn_ref::<Uint32Array>()
        .map(Uint32Array::to_vec)
        .ok_or_else(|| invalid("'indices' must be a Uint32Array".into()))
}

/// Vertex colours: a Float32Array is linear rgba, a Uint8Array sRGB rgba8.
pub(crate) enum OwnedColors {
    Linear(Vec<f32>),
    Srgb8(Vec<u8>),
}

impl OwnedColors {
    pub(crate) fn as_colors(&self) -> Colors<'_> {
        match self {
            Self::Linear(c) => Colors::Linear(c),
            Self::Srgb8(c) => Colors::Srgb8(c),
        }
    }
}

pub(crate) fn colors(desc: &JsValue) -> Result<Option<OwnedColors>, RaaError> {
    let Some(v) = field(desc, "colors")? else {
        return Ok(None);
    };
    if let Some(f) = v.dyn_ref::<Float32Array>() {
        return Ok(Some(OwnedColors::Linear(f.to_vec())));
    }
    if let Some(b) = v.dyn_ref::<Uint8Array>() {
        return Ok(Some(OwnedColors::Srgb8(b.to_vec())));
    }
    Err(invalid(
        "'colors' must be a Float32Array (linear) or a Uint8Array (sRGB rgba8)".into(),
    ))
}

/// A sub-mesh index field: a number that is a non-negative integer in u32 range
/// (`mesh.submesh_range` otherwise).
pub(crate) fn submesh_u32(sub: &JsValue, i: u32, key: &str) -> Result<u32, RaaError> {
    let x = field(sub, key)?
        .ok_or_else(|| invalid(format!("'subMeshes[{i}].{key}' is required")))?
        .as_f64()
        .ok_or_else(|| invalid(format!("'subMeshes[{i}].{key}' must be a number")))?;
    if x.fract() == 0.0 && (0.0..=f64::from(u32::MAX)).contains(&x) {
        Ok(x as u32)
    } else {
        Err(api_error(
            "mesh.submesh_range",
            format!("subMeshes[{i}].{key} must be a non-negative integer index, got {x}"),
        ))
    }
}

/// The material behind a JS material handle number (`api.unknown_handle`).
fn material_handle(st: &EngineState, i: u32, v: &JsValue) -> Result<MaterialId, RaaError> {
    let h = v
        .as_f64()
        .ok_or_else(|| invalid(format!("'subMeshes[{i}].material' must be a number")))?;
    if h.fract() == 0.0 && (0.0..=f64::from(u32::MAX)).contains(&h) {
        st.material(h as u32)
    } else {
        Err(api_error(
            UNKNOWN_HANDLE,
            format!("subMeshes[{i}].material: unknown material handle {h}"),
        ))
    }
}

/// `subMeshes` with material handles resolved; empty when absent (one sub-mesh over all
/// indices).
fn submeshes(st: &EngineState, desc: &JsValue) -> Result<Vec<SubMesh>, RaaError> {
    let Some(v) = field(desc, "subMeshes")? else {
        return Ok(Vec::new());
    };
    if !Array::is_array(&v) {
        return Err(invalid("'subMeshes' must be an Array".into()));
    }
    let a: &Array = v.unchecked_ref();
    let mut out = Vec::with_capacity(a.length() as usize);
    for i in 0..a.length() {
        let sub = a.get(i);
        if !sub.is_object() {
            return Err(invalid(format!("'subMeshes[{i}]' must be an object")));
        }
        let material = field(&sub, "material")?
            .map(|m| material_handle(st, i, &m))
            .transpose()?;
        out.push(SubMesh {
            first_index: submesh_u32(&sub, i, "first")?,
            index_count: submesh_u32(&sub, i, "count")?,
            material,
        });
    }
    Ok(out)
}

/// Reads an S13 `MeshDesc` into a validated attributed mesh (`raa_mesh::from_js_arrays`).
fn mesh_desc(st: &EngineState, desc: &JsValue) -> Result<AttributedMesh, RaaError> {
    let positions = required_f32s(desc, "positions")?;
    let normals = required_f32s(desc, "normals")?;
    let uvs = optional_f32s(desc, "uvs")?;
    let tangents = optional_f32s(desc, "tangents")?;
    let colors = colors(desc)?;
    let indices = indices(desc)?;
    let submeshes = submeshes(st, desc)?;
    from_js_arrays(
        &positions,
        &normals,
        uvs.as_deref(),
        tangents.as_deref(),
        colors.as_ref().map(OwnedColors::as_colors),
        &indices,
        &submeshes,
    )
    .map_err(|e| mesh_error(&e))
}

/// Sets `key` on a fresh plain object; this cannot throw, so the result is ignored.
fn set(obj: &Object, key: &str, value: &JsValue) {
    let _ = Reflect::set(obj, &JsValue::from_str(key), value);
}

fn vec3_to_js(v: Vec3) -> JsValue {
    [v.x, v.y, v.z]
        .iter()
        .map(|&c| JsValue::from(c))
        .collect::<Array>()
        .into()
}

/// The JS handle of material `id`, or null for a material without one (the default
/// material).
fn material_to_js(st: &EngineState, id: Option<MaterialId>) -> JsValue {
    id.and_then(|id| st.materials.iter().find(|&(_, &m)| m == id))
        .map_or(JsValue::NULL, |(h, _)| JsValue::from(h))
}

#[wasm_bindgen(js_class = Engine)]
impl Engine {
    /// Uploads an S13 `MeshDesc` (`positions`, `normals`, `indices`, optional `uvs`,
    /// `tangents`, `colors` (Float32Array linear or Uint8Array sRGB rgba8) and
    /// `subMeshes: [{first, count, material?}]`) and returns its mesh handle. Refusals:
    /// the `mesh.*` codes of S13, `api.unknown_handle` for a sub-mesh material.
    #[wasm_bindgen(js_name = addMesh)]
    pub fn add_mesh(&mut self, desc: JsValue) -> Result<u32, JsValue> {
        self.with_state(|gpu, st| {
            let mut mesh = mesh_desc(st, &desc)?;
            let skin_desc = js::skin_desc(&desc)?;
            // A skinned mesh's tangents are generated once here: the lit upload, the skin's rest
            // view and its vertex inputs each generated them again on a copy of the mesh (the
            // soldier's first pose spent ~160 ms there, on the main thread).
            if skin_desc.joints.is_some() {
                mesh.ensure_tangents();
            }
            let skin = skin_desc.to_skin(&mesh)?;
            let edges = mesh_edges(&desc, &mesh)?;
            let trace_vertex_colors = js::optional_bool(&desc, "traceVertexColors")?.unwrap_or(true);
            let lit = st.lit.upload(gpu, &mesh)?;
            if let Some(edges) = edges {
                st.lit.handle().set_mesh_edges(lit, &mesh, &edges);
            }
            st.set_skin(lit, skin);
            let handle = st.meshes.insert(MeshEntry {
                lit,
                origin: MeshOrigin::M07,
            });
            st.retain_mesh_source(handle, &mesh, trace_vertex_colors);
            Ok(handle)
        })
    }

    /// Replaces the geometry and sub-meshes of mesh `id` (any mesh handle) with a
    /// `MeshDesc`. Its instance groups are rebuilt at the next frame, keeping node,
    /// visibility and tag. A refused desc changes nothing.
    #[wasm_bindgen(js_name = updateMesh)]
    pub fn update_mesh(&mut self, id: u32, desc: JsValue) -> Result<(), JsValue> {
        self.with_state(|gpu, st| {
            let entry = st.mesh(id)?;
            let mut mesh = mesh_desc(st, &desc)?;
            let skin_desc = js::skin_desc(&desc)?;
            // A skinned mesh's tangents are generated once here: the lit upload, the skin's rest
            // view and its vertex inputs each generated them again on a copy of the mesh (the
            // soldier's first pose spent ~160 ms there, on the main thread).
            if skin_desc.joints.is_some() {
                mesh.ensure_tangents();
            }
            let skin = skin_desc.to_skin(&mesh)?;
            let edges = mesh_edges(&desc, &mesh)?;
            let trace_vertex_colors = js::optional_bool(&desc, "traceVertexColors")?.unwrap_or(true);
            st.lit.update(gpu, entry.lit, &mesh)?;
            MeshCloth::forget(st, id);
            MeshDebris::forget(st, id);
            st.retain_mesh_source(id, &mesh, trace_vertex_colors);
            if let Some(edges) = edges {
                st.lit.handle().set_mesh_edges(entry.lit, &mesh, &edges);
            }
            st.set_skin(entry.lit, skin);
            st.mark_mesh_dirty(entry.lit);
            Ok(())
        })
    }

    /// Streams new object-space positions and normals into an existing mesh `id` without
    /// changing its vertex count, index topology, sub-meshes, materials or instance
    /// handles. The S1 stream-0 GPU buffer is rewritten in place (no new buffer, bind
    /// group or pipeline), the S10 attributes (uv, tangent, colour) are kept, and the
    /// bounds returned by `meshInfo` and used by culling are recomputed from `positions`.
    /// Normals are normalised like `addMesh`; every value must be finite and every normal
    /// non-zero. Call once per frame before `render`. Skinned meshes are refused: streaming
    /// changes rest geometry and does not rebuild skin palettes/rest records.
    /// Throws `api.unknown_handle`, `render.invalid_mesh` (`mesh.surface_length`,
    /// `mesh.not_finite`, `mesh.invalid_normal`) and `api.invalid_argument` for a skinned
    /// mesh.
    #[wasm_bindgen(js_name = setMeshSurface)]
    pub fn set_mesh_surface(
        &mut self,
        id: u32,
        positions: Float32Array,
        normals: Float32Array,
    ) -> Result<(), JsValue> {
        self.with_state(|gpu, st| {
            let entry = st.mesh(id)?;
            if MeshDebris::contains(st, id) || MeshCloth::contains(st, id) {
                return Err(invalid("setMeshSurface cannot overwrite an active GPU mesh".into()));
            }
            if st.skin(entry.lit).is_some() {
                return Err(api_error(
                    INVALID_ARGUMENT,
                    "setMeshSurface: skinned meshes are not supported (streaming changes rest geometry)",
                ));
            }
            let positions = positions.to_vec();
            let normals = normals.to_vec();
            st.lit.update_surface(gpu, entry.lit, &positions, &normals)?;
            st.update_mesh_surface_source(id, &positions, &normals);
            Ok(())
        })
    }

    /// `{vertices, triangles, subMeshes: [{first, count, material: handle | null}],
    /// bounds: {min: Vec3, max: Vec3}}` of mesh `id`.
    #[wasm_bindgen(js_name = meshInfo)]
    pub fn mesh_info(&self, id: u32) -> Result<JsValue, JsValue> {
        self.with_state(|_, st| {
            let entry = st.mesh(id)?;
            let info = st.lit.info(entry.lit).ok_or_else(|| {
                api_error(
                    "render.unknown_mesh",
                    format!(
                        "lit mesh {} of mesh handle {id} does not exist",
                        entry.lit.0
                    ),
                )
            })?;
            let subs: Array = info
                .submeshes
                .iter()
                .map(|s| {
                    let o = Object::new();
                    set(&o, "first", &JsValue::from(s.first_index));
                    set(&o, "count", &JsValue::from(s.index_count));
                    set(&o, "material", &material_to_js(st, s.material));
                    JsValue::from(o)
                })
                .collect();
            let bounds = Object::new();
            set(&bounds, "min", &vec3_to_js(info.bounds.min));
            set(&bounds, "max", &vec3_to_js(info.bounds.max));
            let out = Object::new();
            set(&out, "vertices", &JsValue::from(info.vertices));
            set(&out, "triangles", &JsValue::from(info.triangles));
            set(&out, "subMeshes", &subs);
            set(&out, "bounds", &bounds);
            Ok(out.into())
        })
    }

    /// Draws `mesh` at `node` with each sub-mesh's own material (the default material
    /// when it has none) and returns the instance handle (an instance group).
    #[wasm_bindgen(js_name = addMeshInstance)]
    pub fn add_mesh_instance(&mut self, node: u32, mesh: u32) -> Result<u32, JsValue> {
        self.with_state(|_, st| {
            let node = st.node(node)?;
            let mesh = st.mesh(mesh)?;
            st.add_instance_group(node, mesh.lit, None)
        })
    }

    /// Render option, default off. Off: every instance draws each sub-mesh with its own
    /// material (the per-face assignment of the mesh, as before). On: every instance draws
    /// all its sub-meshes with the object's single material: the one `setInstanceMaterial`
    /// gave it, else the material of its sub-mesh with the most indices (the default
    /// material when that sub-mesh has none). The meshes and their sub-mesh materials are
    /// never changed; switching back restores the per sub-mesh materials. An instance of v0
    /// `addInstance(node, mesh, material)` keeps drawing that material either way.
    ///
    /// With `instance`: that instance's own setting, which wins over the global one; `null`
    /// makes it follow the global setting again. Without `instance`, `enabled` must be a
    /// boolean. Throws `api.invalid_argument` (global `null`), `api.unknown_handle`,
    /// `scene.stale_instance`.
    #[wasm_bindgen(js_name = setSingleMaterial)]
    pub fn set_single_material(
        &mut self,
        enabled: Option<bool>,
        instance: Option<u32>,
    ) -> Result<(), JsValue> {
        self.with_state(|_, st| match (instance, enabled) {
            (Some(h), on) => st.set_instance_single_material(h, on),
            (None, Some(on)) => st.set_single_material(on),
            (None, None) => Err(api_error(
                INVALID_ARGUMENT,
                "setSingleMaterial(null) needs an instance: the global setting is a boolean",
            )),
        })
    }

    /// The object's single material of `instance`, drawn on all its sub-meshes while
    /// `setSingleMaterial(true)` is on; `null` (or undefined) clears it (the sub-mesh with
    /// the most indices decides). Ignored while the option is off.
    /// Throws `api.unknown_handle` (instance or material), `scene.stale_instance`.
    #[wasm_bindgen(js_name = setInstanceMaterial)]
    pub fn set_instance_material(
        &mut self,
        instance: u32,
        material: Option<u32>,
    ) -> Result<(), JsValue> {
        self.with_state(|_, st| {
            let material = material.map(|m| st.material(m)).transpose()?;
            let single_material = st.single_material;
            let group = st.instance_group_mut(instance)?;
            group.check_live()?;
            if group.object_material == material {
                return Ok(());
            }
            group.object_material = material;
            if group.material.is_none() && group.single.unwrap_or(single_material) {
                st.rebuild_instance_group(instance)?;
            }
            Ok(())
        })
    }
}

/// Validate edge pairs before mutating any uploaded geometry.
fn mesh_edges(desc: &JsValue, mesh: &AttributedMesh) -> Result<Option<Vec<u32>>, RaaError> {
    let Some(value) = field(desc, "edges")? else {
        return Ok(None);
    };
    let edges = value
        .dyn_ref::<Uint32Array>()
        .ok_or_else(|| invalid("'edges' must be a Uint32Array".into()))?
        .to_vec();
    if edges.len() % 2 != 0 || edges.iter().any(|&i| i as usize >= mesh.vertex_count()) {
        return Err(invalid(
            "'edges' must contain pairs of valid vertex indices".into(),
        ));
    }
    Ok(Some(edges))
}
