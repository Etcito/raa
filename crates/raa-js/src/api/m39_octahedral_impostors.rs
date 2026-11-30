//! m39 octahedral mesh impostors: `prepareOctahedralImpostor`, automatic LOD groups and
//! the per-view placement batch. State logic is `raa_impostor::groups`; capture, atlas
//! and draws are raa-lit's `impostor` module.

#[cfg(target_arch = "wasm32")]
pub(crate) use web::{claimed_instances, frame, install};

#[cfg(target_arch = "wasm32")]
mod web {
    use std::cell::RefCell;
    use std::collections::BTreeSet;
    use std::rc::Rc;

    use raa_core::RaaError;

    use crate::api::m37_billboard_bake::{expand_tags, root_frame};
    use crate::convert::{DISPOSED, api_error};
    use crate::engine::{Engine, InstallCtx};
    use crate::state::EngineState;
    use js_sys::{Array, Object, Promise, Reflect, Uint8Array};
    use raa_core::{GpuContext, MaterialId};
    use raa_impostor::groups::{
        Acquire, AssetIdentity, AssetStore, ImpostorGroupConfig, ImpostorGroupRecord,
        ImpostorGroupRegistry, ImpostorLevel, projected_pixels,
    };
    use raa_lit::impostor::lift;
    use raa_lit::{ImpostorBakeInput, ImpostorData, ImpostorPlacement};
    use raa_math::{Mat4, Vec3};
    use raa_web::FrameInput;
    use wasm_bindgen::{JsCast, prelude::*};
    use wasm_bindgen_futures::{JsFuture, future_to_promise};

    type Store = Rc<RefCell<AssetStore<Promise>>>;

    /// The groups and the placement list reused every frame.
    #[derive(Default)]
    struct Groups {
        registry: ImpostorGroupRegistry,
        placements: Vec<ImpostorPlacement>,
        /// Camera impostor pipelines were recorded and nothing was left compiling. Until
        /// then the full geometry stays visible: with async pipelines wgpu drops the
        /// draws of a pipeline that is still compiling.
        drawable: bool,
    }

    fn invalid(message: impl Into<String>) -> RaaError {
        lift(raa_impostor::invalid(message))
    }

    pub(crate) fn install(ctx: &mut InstallCtx<'_>) -> Result<(), RaaError> {
        ctx.features
            .insert::<Store>(Rc::new(RefCell::new(AssetStore::default())));
        ctx.features.insert(Groups::default());
        Ok(())
    }

    pub(crate) fn frame(
        st: &mut EngineState,
        gpu: &GpuContext,
        _input: &FrameInput,
    ) -> Result<(), RaaError> {
        if gpu.ensure_live().is_err()
            && let Some(store) = st.features.get::<Store>()
        {
            store.borrow_mut().invalidate();
        }
        Ok(())
    }

    /// The instances whose visibility impostor groups own.
    pub(crate) fn claimed_instances(st: &EngineState) -> BTreeSet<u32> {
        st.features.get::<Groups>().map_or_else(BTreeSet::new, |g| {
            g.registry
                .groups
                .values()
                .flat_map(|r| r.config.full.iter().copied())
                .collect()
        })
    }

    fn set_visibility(st: &mut EngineState, list: &[(u32, bool)]) {
        for &(handle, visible) in list {
            if let Ok(group) = st.instances.get_mut(handle) {
                let _ = group.set_visible(&mut st.scene, visible);
            }
        }
    }

    /// One group under the installed camera: selects the level, shows or hides the full
    /// instances and appends the placement. Allocates only on failure.
    fn prepare_record(
        st: &mut EngineState,
        record: &mut ImpostorGroupRecord,
        view: usize,
        viewport_height: u32,
        placements: &mut Vec<ImpostorPlacement>,
    ) -> Result<u8, &'static str> {
        let info = st
            .lit
            .impostor_info(record.config.atlas)
            .ok_or("the impostor atlas is not resident")?;
        let world = st
            .nodes
            .get_ref(record.config.root)
            .ok()
            .and_then(|&node| st.scene.world(node).ok())
            .ok_or("the group root is not a live scene node")?;
        for &handle in &record.config.full {
            if st.instances.get_ref(handle).map_or(true, |g| g.stale) {
                return Err("a full instance is not live");
            }
        }
        let camera = st.scene.camera;
        let scale = [Vec3::X, Vec3::Y, Vec3::Z]
            .map(|axis| world.transform_vector(axis).length())
            .into_iter()
            .fold(0.0, f32::max);
        let (pixels, inside) = projected_pixels(
            world.transform_point(Vec3::from_array(info.center)),
            info.radius * scale,
            camera.eye,
            camera.fov_y_rad,
            camera.ortho_height,
            viewport_height,
        );
        let level = record.select(view, pixels, inside);
        let moved = record.track_world(view, world);
        // A placement the caller hid entirely draws nothing.
        if level == 1 && record.original.iter().any(|&(_, visible)| visible) {
            placements.push(ImpostorPlacement {
                asset: record.config.atlas,
                world,
                cast_shadow: record.config.cast_shadow,
                moved,
            });
        }
        Ok(level)
    }

    fn prepare_groups(st: &mut EngineState, gpu: &GpuContext, view: u8) -> Result<(), RaaError> {
        let view = usize::from(view.min(3));
        let (_, height) = crate::api::m36_billboard_groups::viewport_size(st, view);
        // Moved out while the engine state is borrowed; moving allocates nothing.
        let Some(mut groups) = st.features.get_mut::<Groups>().map(std::mem::take) else {
            return Ok(());
        };
        groups.placements.clear();
        if !groups.drawable {
            // Counters of the view recorded since the previous preparation.
            let recorded = st.lit.impostor_stats().draws;
            groups.drawable = recorded.prepass > 0
                && recorded.forward > 0
                && wgpu::webgpu::async_pipelines::stats().pending == 0;
        }
        if !groups.registry.groups.is_empty() {
            st.scene.update_world();
        }
        for record in groups.registry.groups.values_mut() {
            let level = match prepare_record(st, record, view, height, &mut groups.placements) {
                Ok(level) => level,
                Err(message) => {
                    record.fail(message);
                    0
                }
            };
            // The placement is submitted (which requests the pipelines) either way.
            let level = if level == 1 && !groups.drawable {
                record.status.level = 0;
                record.status.ready = false;
                0
            } else {
                level
            };
            for &(handle, visible) in &record.original {
                if let Ok(group) = st.instances.get_mut(handle) {
                    let _ = group.set_visible(&mut st.scene, level == 0 && visible);
                }
            }
        }
        st.lit.set_impostor_placements(gpu, &groups.placements);
        if let Some(slot) = st.features.get_mut::<Groups>() {
            *slot = groups;
        }
        Ok(())
    }

    impl EngineState {
        /// The per-view hook, after this view's camera and before its `lit.prepare`.
        pub(crate) fn prepare_impostor_groups(
            &mut self,
            gpu: &GpuContext,
            view: u8,
        ) -> Result<(), RaaError> {
            prepare_groups(self, gpu, view)
        }
    }

    fn field(obj: &JsValue, key: &str) -> Result<Option<JsValue>, RaaError> {
        if !obj.is_object() {
            return Err(invalid("an impostor description must be an object"));
        }
        let v = Reflect::get(obj, &JsValue::from_str(key))
            .map_err(|_| invalid(format!("cannot read '{key}'")))?;
        Ok((!v.is_undefined() && !v.is_null()).then_some(v))
    }

    fn required(obj: &JsValue, key: &str) -> Result<JsValue, RaaError> {
        field(obj, key)?.ok_or_else(|| invalid(format!("'{key}' is required")))
    }

    fn number(obj: &JsValue, key: &str) -> Result<f64, RaaError> {
        required(obj, key)?
            .as_f64()
            .ok_or_else(|| invalid(format!("'{key}' must be a number")))
    }

    fn whole(v: f64, name: &str) -> Result<u32, RaaError> {
        if v.fract() == 0.0 && (0.0..=f64::from(u32::MAX)).contains(&v) {
            Ok(v as u32)
        } else {
            Err(invalid(format!("'{name}' must be a whole number, got {v}")))
        }
    }

    fn integer(obj: &JsValue, key: &str) -> Result<u32, RaaError> {
        whole(number(obj, key)?, key)
    }

    fn handles(obj: &JsValue, key: &str) -> Result<Vec<u32>, RaaError> {
        let v = required(obj, key)?;
        if !Array::is_array(&v) {
            return Err(invalid(format!("'{key}' must be an array of handles")));
        }
        let a: &Array = v.unchecked_ref();
        a.iter()
            .map(|item| {
                whole(
                    item.as_f64()
                        .ok_or_else(|| invalid(format!("'{key}' must hold numbers")))?,
                    key,
                )
            })
            .collect()
    }

    fn flag(obj: &JsValue, key: &str, default: bool) -> Result<bool, RaaError> {
        field(obj, key)?.map_or(Ok(default), |v| {
            v.as_bool()
                .ok_or_else(|| invalid(format!("'{key}' must be a boolean")))
        })
    }

    fn budget_bytes(mib: f64) -> Result<u64, RaaError> {
        if mib.is_finite() && mib > 0.0 && mib <= 65536.0 {
            Ok((mib * 1_048_576.0) as u64)
        } else {
            Err(invalid(format!(
                "'budgetMiB' must be positive and finite, got {mib}"
            )))
        }
    }

    enum Source {
        /// A persisted bake.
        Data(Vec<u8>),
        /// Live draws: instance handles and the object frame node.
        Scene { instances: Vec<u32>, root: u32 },
    }

    struct Request {
        identity: AssetIdentity,
        source: Source,
    }

    fn parse_request(desc: &JsValue) -> Result<Request, RaaError> {
        let key = required(desc, "key")?
            .as_string()
            .filter(|k| !k.is_empty())
            .ok_or_else(|| invalid("'key' must be a non-empty string"))?;
        let grid = integer(desc, "grid")?;
        let resolution = integer(desc, "resolution")?;
        raa_lit::impostor::check_bake(grid, resolution)?;
        let identity = AssetIdentity {
            key,
            grid,
            resolution,
            material: field(desc, "material")?
                .map(|_| integer(desc, "material"))
                .transpose()?,
            budget_bytes: budget_bytes(number(desc, "budgetMiB")?)?,
            persist: flag(desc, "persist", false)?,
        };
        let source = match field(desc, "data")? {
            Some(data) => Source::Data(
                data.dyn_ref::<Uint8Array>()
                    .ok_or_else(|| invalid("'data' must be a Uint8Array"))?
                    .to_vec(),
            ),
            None => Source::Scene {
                instances: handles(desc, "instances")?,
                root: integer(desc, "root")?,
            },
        };
        Ok(Request { identity, source })
    }

    fn bake_input(
        st: &mut EngineState,
        identity: &AssetIdentity,
        instances: &[u32],
        root: u32,
    ) -> Result<ImpostorBakeInput, RaaError> {
        st.scene.update_world();
        let root_world: Mat4 = root_frame(root, |h| {
            st.nodes
                .get_ref(h)
                .ok()
                .and_then(|&node| st.scene.world(node).ok())
        })
        .map_err(|e| invalid(e.to_string()))?;
        let tags = expand_tags(instances, |h| {
            st.instances
                .get_ref(h)
                .ok()
                .filter(|group| !group.stale)
                .map(|group| group.tag)
        })
        .map_err(|e| invalid(e.to_string()))?;
        let material: Option<MaterialId> = identity
            .material
            .map(|h| {
                st.materials
                    .get_ref(h)
                    .copied()
                    .map_err(|_| invalid(format!("material {h} is not live")))
            })
            .transpose()?;
        Ok(ImpostorBakeInput {
            tags,
            root_world,
            grid: identity.grid,
            resolution: identity.resolution,
            material,
        })
    }

    /// Publishes a finished asset for the waiters of `token`.
    fn publish(
        st: &mut EngineState,
        gpu: &GpuContext,
        store: &Store,
        token: u64,
        identity: &AssetIdentity,
        data: &ImpostorData,
    ) -> Result<u32, RaaError> {
        gpu.ensure_live()?;
        let handle = st.lit.publish_impostor(gpu, data, identity.budget_bytes)?;
        let blob = identity.persist.then(|| data.encode());
        if !store.borrow_mut().complete(token, handle, blob) {
            st.lit.release_impostor(gpu, handle);
            return Err(invalid(
                "the impostor bake was invalidated before completion",
            ));
        }
        Ok(handle)
    }

    fn error_to_js(error: &RaaError) -> JsValue {
        raa_web::error_to_js(error)
    }

    fn disposed() -> JsValue {
        error_to_js(&api_error(DISPOSED, "the engine was disposed"))
    }

    fn group_config(desc: &JsValue) -> Result<Option<ImpostorGroupConfig>, RaaError> {
        if desc.is_null() || desc.is_undefined() {
            return Ok(None);
        }
        let level = match field(desc, "level")? {
            None => ImpostorLevel::Auto,
            Some(v) if v.as_string().as_deref() == Some("auto") => ImpostorLevel::Auto,
            Some(v) if v.as_f64() == Some(0.0) => ImpostorLevel::Full,
            Some(v) if v.as_f64() == Some(1.0) => ImpostorLevel::Impostor,
            Some(_) => return Err(invalid("'level' must be 'auto', 0 or 1")),
        };
        Ok(Some(ImpostorGroupConfig {
            root: integer(desc, "root")?,
            full: handles(desc, "full")?,
            atlas: integer(desc, "atlas")?,
            switch_pixels: number(desc, "switchPixels")? as f32,
            hysteresis_pixels: number(desc, "hysteresisPixels")? as f32,
            level,
            cast_shadow: flag(desc, "castShadow", true)?,
        }))
    }

    fn apply_group(st: &mut EngineState, id: &str, desc: &JsValue) -> Result<(), RaaError> {
        let config = group_config(desc)?;
        let store = st
            .features
            .get::<Store>()
            .cloned()
            .ok_or_else(|| invalid("impostors are not installed"))?;
        let foreign = crate::api::m36_billboard_groups::claimed_instances(st);
        let Some(mut groups) = st.features.get_mut::<Groups>().map(std::mem::take) else {
            return Err(invalid("impostors are not installed"));
        };
        let result = groups.registry.set(
            id,
            config,
            |root| st.nodes.get_ref(root).is_ok(),
            |h| {
                st.instances
                    .get_ref(h)
                    .ok()
                    .filter(|g| !g.stale)
                    .map(|g| g.visible)
            },
            |atlas| store.borrow().is_ready(atlas),
            &foreign,
        );
        if let Some(slot) = st.features.get_mut::<Groups>() {
            *slot = groups;
        }
        set_visibility(st, &result.map_err(lift)?);
        Ok(())
    }

    fn set(obj: &Object, key: &str, value: impl Into<JsValue>) {
        let _ = Reflect::set(obj, &JsValue::from_str(key), &value.into());
    }

    fn stats_value(st: &mut EngineState) -> JsValue {
        let s = st.lit.impostor_stats();
        let obj = Object::new();
        let pending = st
            .features
            .get::<Store>()
            .map_or(0, |store| store.borrow().pending_count());
        set(&obj, "assets", s.assets);
        set(&obj, "pendingBakes", pending as u32);
        set(&obj, "atlasPages", s.atlas_pages);
        set(&obj, "atlasBytes", s.atlas_bytes as f64);
        set(&obj, "atlasBudgetBytes", s.atlas_budget_bytes as f64);
        set(&obj, "atlasAllocations", s.atlas_allocations);
        set(
            &obj,
            "instanceBufferAllocations",
            s.instance_buffer_allocations,
        );
        set(&obj, "reservedBlocks", s.resident_blocks as f64);
        set(&obj, "rectangleBlocks", s.rectangle_blocks as f64);
        set(&obj, "reservedTexels", (s.resident_blocks * 16) as f64);
        set(&obj, "rectangleTexels", (s.rectangle_blocks * 16) as f64);
        set(&obj, "occupiedTexels", s.covered_texels as f64);
        set(&obj, "packedBlockRows", s.shaped_rows as f64);
        set(&obj, "rectanglePackedBlockRows", s.rectangle_rows as f64);
        set(&obj, "instances", s.draws.instances);
        set(&obj, "shadowInstances", s.draws.shadow_instances);
        set(&obj, "sources", s.draws.sources);
        set(&obj, "prepassDrawCalls", s.draws.prepass);
        set(&obj, "forwardDrawCalls", s.draws.forward);
        set(&obj, "shadowDrawCalls", s.draws.shadow);
        set(&obj, "shadowLayers", s.draws.shadow_layers);
        set(&obj, "trianglesPerInstance", 2u32);
        let drawable = st.features.get::<Groups>().is_some_and(|g| g.drawable);
        set(&obj, "pipelinesReady", drawable);
        obj.into()
    }

    #[wasm_bindgen(js_class = Engine)]
    impl Engine {
        /// Bakes (or shares, or imports) the octahedral impostor of `desc` and resolves
        /// with its atlas handle once it is resident. All GPU capture work is submitted by
        /// this call; the read-back, the CPU processing and the upload follow
        /// asynchronously, outside frames.
        #[wasm_bindgen(js_name = prepareOctahedralImpostor)]
        pub fn prepare_octahedral_impostor(&self, desc: JsValue) -> Promise {
            let submission = (|| -> Result<Promise, JsValue> {
                let request = parse_request(&desc).map_err(|e| error_to_js(&e))?;
                let (gpu, rc) = self.bake_context()?;
                let mut guard = rc.borrow_mut();
                let st = guard.as_mut().ok_or_else(disposed)?;
                let store = st
                    .features
                    .get::<Store>()
                    .cloned()
                    .ok_or_else(|| error_to_js(&invalid("impostors are not installed")))?;
                let identity = request.identity;
                let acquired = store.borrow_mut().acquire(&identity);
                let token = match acquired {
                    Acquire::Ready(handle) => {
                        return Ok(Promise::resolve(&JsValue::from(handle)));
                    }
                    Acquire::Join(shared) => {
                        return Ok(future_to_promise(
                            async move { JsFuture::from(shared).await },
                        ));
                    }
                    Acquire::Start(token) => token,
                };
                let capture = match request.source {
                    Source::Data(bytes) => {
                        let result = ImpostorData::decode(&bytes).map_err(lift).and_then(|data| {
                            if data.grid != identity.grid || data.resolution != identity.resolution
                            {
                                return Err(invalid(
                                    "'data' was baked with another grid or resolution",
                                ));
                            }
                            publish(st, &gpu, &store, token, &identity, &data)
                        });
                        return match result {
                            Ok(handle) => Ok(Promise::resolve(&JsValue::from(handle))),
                            Err(e) => {
                                store.borrow_mut().fail(token);
                                Err(error_to_js(&e))
                            }
                        };
                    }
                    Source::Scene { instances, root } => {
                        match bake_input(st, &identity, &instances, root) {
                            Ok(input) => st.lit.bake_impostor(&gpu, &mut st.scene, input),
                            Err(e) => {
                                store.borrow_mut().fail(token);
                                return Err(error_to_js(&e));
                            }
                        }
                    }
                };
                drop(guard);
                let shared_store = Rc::clone(&store);
                let promise = future_to_promise(async move {
                    let data = capture.await;
                    let mut guard = rc.borrow_mut();
                    let Some(st) = guard.as_mut() else {
                        shared_store.borrow_mut().invalidate();
                        return Err(disposed());
                    };
                    data.and_then(|data| publish(st, &gpu, &shared_store, token, &identity, &data))
                        .map(JsValue::from)
                        .map_err(|e| {
                            if e.code() == "core.gpu" {
                                shared_store.borrow_mut().invalidate();
                            } else {
                                shared_store.borrow_mut().fail(token);
                            }
                            error_to_js(&e)
                        })
                });
                store.borrow_mut().set_promise(token, promise.clone());
                Ok(promise)
            })();
            submission.unwrap_or_else(|e| Promise::reject(&e))
        }

        /// Registers or replaces the automatic LOD group `id` of one placement, or
        /// removes it with null.
        #[wasm_bindgen(js_name = setOctahedralImpostorGroup)]
        pub fn set_octahedral_impostor_group(
            &mut self,
            id: &str,
            desc: JsValue,
        ) -> Result<(), JsValue> {
            self.with_state(|_, st| apply_group(st, id, &desc))
        }

        #[wasm_bindgen(js_name = octahedralImpostorGroupState)]
        pub fn octahedral_impostor_group_state(&self, id: &str) -> Result<JsValue, JsValue> {
            self.with_state(|_, st| {
                let Some(record) = st
                    .features
                    .get::<Groups>()
                    .and_then(|g| g.registry.groups.get(id))
                else {
                    return Ok(JsValue::NULL);
                };
                let obj = Object::new();
                set(&obj, "level", record.status.level);
                set(&obj, "ready", record.status.ready);
                set(
                    &obj,
                    "error",
                    record
                        .status
                        .error
                        .as_deref()
                        .map_or(JsValue::NULL, JsValue::from_str),
                );
                Ok(obj.into())
            })
        }

        /// Drops one reference of `atlas`; the last one detaches its groups to full
        /// geometry and frees its atlas blocks.
        #[wasm_bindgen(js_name = releaseOctahedralImpostor)]
        pub fn release_octahedral_impostor(&mut self, atlas: u32) -> Result<(), JsValue> {
            self.with_state(|gpu, st| {
                let store = st
                    .features
                    .get::<Store>()
                    .cloned()
                    .ok_or_else(|| invalid("impostors are not installed"))?;
                let last = store.borrow_mut().release(atlas).map_err(lift)?;
                if last {
                    let restore = st
                        .features
                        .get_mut::<Groups>()
                        .map_or_else(Vec::new, |g| g.registry.detach_atlas(atlas));
                    set_visibility(st, &restore);
                    st.lit.release_impostor(gpu, atlas);
                }
                Ok(())
            })
        }

        /// The versioned persisted form of an asset prepared with `persist`. The host owns
        /// storage and must key it by the source's content revisions.
        #[wasm_bindgen(js_name = exportOctahedralImpostor)]
        pub fn export_octahedral_impostor(&self, atlas: u32) -> Result<Uint8Array, JsValue> {
            self.with_state(|_, st| {
                let store = st
                    .features
                    .get::<Store>()
                    .ok_or_else(|| invalid("impostors are not installed"))?;
                let store = store.borrow();
                Ok(Uint8Array::from(store.data(atlas).map_err(lift)?))
            })
        }

        #[wasm_bindgen(js_name = setOctahedralImpostorAtlasBudget)]
        pub fn set_octahedral_impostor_atlas_budget(&mut self, mib: f64) -> Result<(), JsValue> {
            self.with_state(|_, st| st.lit.set_impostor_atlas_budget(budget_bytes(mib)?))
        }

        /// Residency, atlas occupancy and the draws of the last prepared view.
        #[wasm_bindgen(js_name = octahedralImpostorStats)]
        pub fn octahedral_impostor_stats(&self) -> Result<JsValue, JsValue> {
            self.with_state(|_, st| Ok(stats_value(st)))
        }
    }
}
