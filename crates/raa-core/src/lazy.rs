//! [`Lazy`]: a GPU object (a pipeline, usually) built the first time a frame needs it.
//!
//! Why: a browser keeps a bounded cache of compiled WebGPU pipelines (Chrome: 6 MB per
//! profile, least recently used first). An engine that compiles every pass of every feature
//! at init (disabled post effects, the GI modes that are not selected, particles in a scene
//! without emitters) fills that cache with pipelines no frame binds and evicts the ones the
//! frame does use, which are then compiled again at every page load (2026-11-18: 40 of the
//! 125 pipelines of a 4-cube SDF Modeler scene were never bound, ~1.5 MB of compiled cache).
//! A feature keeps the cheap objects (layouts, buffers) eager and wraps each pipeline in a
//! `Lazy`, so a pass that never records never compiles.

use std::cell::OnceCell;
use std::fmt;

/// A value built by `build` on the first [`Lazy::get`] and kept after that.
pub struct Lazy<T> {
    cell: OnceCell<T>,
    build: Box<dyn Fn() -> T>,
}

impl<T> Lazy<T> {
    /// A value `build` makes on first use. `build` owns what it needs (the device and the
    /// layouts and modules it reads are cheap clones in wgpu).
    pub fn new(build: impl Fn() -> T + 'static) -> Self {
        Self {
            cell: OnceCell::new(),
            build: Box::new(build),
        }
    }

    /// The value, built now on the first call.
    pub fn get(&self) -> &T {
        self.cell.get_or_init(|| (self.build)())
    }

    /// True once the value was built.
    pub fn is_built(&self) -> bool {
        self.cell.get().is_some()
    }
}

/// A compute pipeline of `module`'s `entry` over the bind group layouts `groups` (a pipeline
/// layout of its own) with the override `constants`, built on its first use.
pub fn lazy_compute_pipeline(
    device: &wgpu::Device,
    label: &str,
    module: &wgpu::ShaderModule,
    entry: &str,
    groups: &[Option<&wgpu::BindGroupLayout>],
    constants: &[(&'static str, f64)],
) -> Lazy<wgpu::ComputePipeline> {
    let (device, module) = (device.clone(), module.clone());
    let (label, entry) = (label.to_owned(), entry.to_owned());
    let groups: Vec<Option<wgpu::BindGroupLayout>> = groups.iter().map(|g| g.cloned()).collect();
    let constants = constants.to_vec();
    Lazy::new(move || {
        let refs: Vec<Option<&wgpu::BindGroupLayout>> = groups.iter().map(Option::as_ref).collect();
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(&label),
            bind_group_layouts: &refs,
            immediate_size: 0,
        });
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(&label),
            layout: Some(&layout),
            module: &module,
            entry_point: Some(&entry),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &constants,
                ..Default::default()
            },
            cache: None,
        })
    })
}

/// Runs `f` with the compute pipelines it creates marked per-frame (the async pipeline mode,
/// `wgpu::webgpu::async_pipelines::per_frame`): made while a frame records, a pass redone every
/// frame skips its dispatches while they compile instead of building them a second time,
/// synchronously, on the browser's GPU thread at the first use (a hitch, and a menu that stops
/// drawing while the level's shaders compile behind it). Not for one-shot work.
pub fn per_frame_pipelines<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(target_arch = "wasm32")]
    {
        wgpu::webgpu::async_pipelines::per_frame(f)
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        f()
    }
}

/// Runs `f` with the pipelines it creates built synchronously at once: one-shot work that
/// submits right after creating its pipeline (an install-time bake) would otherwise compile it
/// twice (an asynchronous request, then a synchronous build at the first use).
pub fn immediate_pipelines<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(target_arch = "wasm32")]
    {
        wgpu::webgpu::async_pipelines::immediate(f)
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        f()
    }
}

impl<T> fmt::Debug for Lazy<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Lazy")
            .field("built", &self.is_built())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::Lazy;
    use std::cell::Cell;
    use std::rc::Rc;

    #[test]
    fn builds_once_on_first_get() {
        let calls = Rc::new(Cell::new(0));
        let counter = calls.clone();
        let lazy = Lazy::new(move || {
            counter.set(counter.get() + 1);
            7
        });
        assert!(!lazy.is_built());
        assert_eq!(calls.get(), 0);
        assert_eq!(*lazy.get(), 7);
        assert_eq!(*lazy.get(), 7);
        assert_eq!(calls.get(), 1);
        assert!(lazy.is_built());
    }
}

/// New material variants composed per recorded frame while pipelines are created
/// asynchronously (0 = no limit). Composing one variant (a 100-180 KB module) costs the
/// main thread tens of milliseconds; a frame that met a dozen new variants at once (a level's
/// first frame, the hidden warm-up) held the page for 0.3-0.6 s. Past the budget the variant's
/// draws are skipped for this frame, like the draws of a pipeline still compiling.
static VARIANT_BUDGET: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1);
static VARIANT_BUILDS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Sets the per-frame budget of new material variants (0 = no limit).
pub fn set_variant_budget(per_frame: u32) {
    VARIANT_BUDGET.store(per_frame, std::sync::atomic::Ordering::Relaxed);
}

/// The per-frame budget of new material variants (0 = no limit).
pub fn variant_budget() -> u32 {
    VARIANT_BUDGET.load(std::sync::atomic::Ordering::Relaxed)
}

/// Starts a recorded frame's variant budget.
pub fn begin_frame_variants() {
    VARIANT_BUILDS.store(0, std::sync::atomic::Ordering::Relaxed);
}

/// Whether a new material variant may be composed now: always outside the asynchronous
/// frame path (install, bakes, immediate scopes, native), else within the frame's budget.
/// A `true` while deferring takes one unit of the budget.
pub fn take_variant_build() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    #[cfg(target_arch = "wasm32")]
    let deferring = wgpu::webgpu::async_pipelines::defers_in_frame();
    #[cfg(not(target_arch = "wasm32"))]
    let deferring = false;
    let budget = VARIANT_BUDGET.load(Relaxed);
    if !deferring || budget == 0 {
        return true;
    }
    VARIANT_BUILDS.fetch_add(1, Relaxed) < budget
}

static DEFERRED_DRAWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Counts a draw skipped because its variant was left for a later frame.
pub fn note_deferred_draw() {
    DEFERRED_DRAWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Draws skipped because their variant was left for a later frame, since the last
/// [`reset_deferred_draws`]: a host warm-up renders the next frame at once while it is not 0.
pub fn deferred_draws() -> u64 {
    DEFERRED_DRAWS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Clears [`deferred_draws`].
pub fn reset_deferred_draws() {
    DEFERRED_DRAWS.store(0, std::sync::atomic::Ordering::Relaxed);
}

/// Whether shader modules may skip the main-thread naga validation: they are created on the
/// asynchronous frame path, where a module the browser refuses fails its pipeline's
/// asynchronous creation (logged, counted in `failed`, its draws skipped) instead.
pub fn skip_module_validation() -> bool {
    #[cfg(target_arch = "wasm32")]
    {
        wgpu::webgpu::async_pipelines::defers_in_frame()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        false
    }
}
