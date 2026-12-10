import type { CelSettings, CelState } from './types/m27-cel';
import type { RenderGraphCatalog, RenderGraphDoc, RenderGraphIssue } from './types/m32-render-graph';
export type { CelDither, CelSettings, CelState } from './types/m27-cel';

// Hand-written types of @etcito/raa 0.1.0 (public API v0). The wasm-bindgen output in
// pkg/*.d.ts is an implementation detail and is not re-exported.
//
// Conventions: right-handed, Y up, the camera looks down -Z, lengths in metres, angles in
// radians unless the name says `Deg`, times in milliseconds. Matrices are column-major.
// Colours are linear RGB unless documented as sRGB. Every failure throws a RaaError.

/** A 3-component vector `[x, y, z]` (metres for positions, unitless for directions). */
export type Vec3 = [number, number, number];

/** A rotation quaternion `[x, y, z, w]`; the identity is `[0, 0, 0, 1]`. */
export type Quat = [number, number, number, number];

/**
 * The 8 primitive kinds. All are centred at the origin; axial kinds use the Y axis.
 * Parameters (metres) per kind:
 * - `sphere`: `{ radius }`, radius > 0
 * - `box`: `{ halfExtents: Vec3 }`, each > 0
 * - `roundBox`: `{ halfExtents: Vec3, radius }`, 0 <= radius <= min(halfExtents)
 * - `capsule`: `{ radius, halfHeight }`, radius > 0, halfHeight >= 0
 * - `cylinder`: `{ radius, halfHeight }`, both > 0
 * - `cone`: `{ radius, halfHeight, radiusTop? }`, radius and radiusTop >= 0 and not both 0,
 *   halfHeight > 0; base radius at y = -halfHeight, top radius (default 0, a point) at +halfHeight
 *
 * A raa.prims asset may also give the published v0 names (box `size`, capsule and cylinder
 * `height`, cone `radiusBottom` and `radiusTop`); the loader maps them to these.
 * - `torus`: `{ majorRadius, minorRadius }`, 0 < minorRadius < majorRadius; ring in XZ
 * - `ellipsoid`: `{ radii: Vec3 }`, each > 0
 */
export type PrimKind =
  | 'sphere'
  | 'box'
  | 'roundBox'
  | 'capsule'
  | 'cylinder'
  | 'cone'
  | 'torus'
  | 'ellipsoid';

/** Options of {@link RaaModule.createEngine}. Every field is optional. */
export interface EngineOptions {
  /** Capacity of nodes and instances. Default 16384. */
  maxInstances?: number;
  /** Maximum number of materials (asset materials included). Default 256. */
  maxMaterials?: number;
  /** GPU adapter preference. Default 'high-performance'. Another value throws `api.invalid_argument`. */
  powerPreference?: 'high-performance' | 'low-power';
  /** Set false to require a hardware adapter. Default true. */
  allowSoftware?: boolean;
  /**
   * The device limits requested. 'adapter' (default): every limit the adapter offers.
   * 'default': the WebGPU default limits, so any GPU runs as the smallest conformant device
   * (a feature that needs more is refused with a `core.limit` error naming the limit).
   * Another value throws `api.invalid_argument`.
   */
  limits?: 'adapter' | 'default';
  /**
   * The backend (ARCHITECTURE.md S52). 'webgpu' (default): WebGPU only, the full engine. 'auto': WebGL2 and the baseline
   * render path when navigator.gpu is missing, no adapter or device is granted, the adapter is a software fallback, the GPU is
   * Apple / mobile (Mali, Adreno, PowerVR, ...) or the device is iOS / Android; WebGPU elsewhere. 'webgl': WebGL2 always.
   */
  gfx?: 'auto' | 'webgpu' | 'webgl';
  /** 'baseline' on WebGPU: the lightest tier (forward, no compute). WebGL2 is always 'baseline'. Default 'full'. */
  renderPath?: 'full' | 'baseline';
  /** Options of the baseline engine (phones and tablets start from smaller ones). */
  baseline?: BaselineOptions;
  /**
   * A WebGL2 render graph (`target: 'webgl2'`, object or JSON text) for a baseline engine: its creation fields (atlas,
   * texture cap, MSAA, caps, sun shadow, governor) replace the phone defaults, then the engine runs it
   * (`setRenderGraph`). `baseline` options still win. An invalid graph is refused with a console warning (the engine
   * starts with its defaults; `renderGraphIssues()` lists why). Ignored by the full engine.
   */
  webgl2Graph?: RenderGraphDoc | string;
}

/** Options of the baseline render path (crate raa-baseline). */
export interface BaselineOptions {
  /** 1 or 4. Default 4 (1 on phones and tablets). */
  msaa?: number;
  /** Texture atlas side in texels. Default 4096 (2048 on phones and tablets); textures that do not fit are halved. */
  atlasSize?: number;
  /** The light cap of a cluster. Default 12 (8 on phones and tablets); the governor lowers it to 4. */
  lightsPerCluster?: number;
  /** Default 4096 (1024 on phones and tablets). */
  maxParticles?: number;
  /** The governor follows the frame interval with the render scale, then the light cap. Default true. */
  autoScale?: boolean;
  /** The governor's frame budget. Default 30 ms. */
  frameBudgetMs?: number;
  /** The governor's lowest render scale. Default 0.5. */
  minScale?: number;
  /** The sun's shadow map side. Default 2048 (1024 on phones and tablets); 0 = no sun shadow. */
  shadowSize?: number;
  /** How far the sun's shadow reaches from the camera. Default 45 m (30 on phones and tablets). */
  shadowDistance?: number;
  /** Material textures are halved to at most this side. Default 0 = no cap (512 on phones and tablets, whose atlas is 2048). */
  textureMaxSide?: number;
}

/** The device class of {@link deviceClass}: which WebGL2 tier graph suits this device. */
export type DeviceTier = 'phone-low' | 'phone' | 'integrated' | 'discrete';

export interface DeviceClass {
  tier: DeviceTier;
  /** Why ('override', 'phone with 3 GB of memory', 'discrete GPU nvidia ...', ...). */
  reason: string;
  /** The GPU name read (WebGPU adapter info, else the WebGL renderer; '' when hidden). */
  gpu: string;
  /** navigator.deviceMemory, or null. */
  memoryGb: number | null;
  /** navigator.hardwareConcurrency, or null. */
  cores: number | null;
  /** A phone or tablet user agent (iPadOS touch included). */
  mobile: boolean;
}

/** The baseline creation options a WebGL2 render graph sets ({@link webgl2GraphOptions}). */
export interface Webgl2GraphOptions {
  atlasSize: number;
  textureMaxSide: number;
  msaa: number;
  lightsPerCluster: number;
  maxParticles: number;
  autoScale: boolean;
  frameBudgetMs: number;
  minScale: number;
  shadowSize: number;
  shadowDistance: number;
}

/** The result of the baseline engine's `setRenderGraph` for a WebGL2 render graph. */
export interface Webgl2RenderGraphResult {
  ok: boolean;
  issues: RenderGraphIssue[];
  /** GPU objects rebuilt (MSAA targets and pipelines, cluster texture, shadow maps, post chain). */
  rebuilt: number;
  /** Fields only a new engine applies (`materials.atlas_size`, `materials.texture_max_side`); they keep their creation values. */
  needsNewEngine: string[];
}

/** RGBM8 baked light probes of the baseline engine ({@link Engine.setBakedProbes}). */
export interface BakedProbesDesc {
  /** World position of probe (0, 0, 0). */
  origin: Vec3;
  /** Metres between probes per axis, each > 0. */
  spacing: Vec3;
  /** Probes per axis, whole numbers >= 1. */
  dims: Vec3;
  /** 18 floats per probe (ambient cube +X, -X, +Y, -Y, +Z, -Z, linear rgb each), probe x + nx * (y + ny * z). */
  cubes: Float32Array | number[];
}

/** What createEngine chose ({@link Engine.backendChoice}, {@link RaaModule.lastBackendChoice}). */
export interface BackendChoice {
  backend: 'webgpu' | 'webgl2';
  renderPath: 'full' | 'baseline';
  /** Why (e.g. 'gfx=webgl', 'navigator.gpu is unavailable', 'GPU apple metal-3: WebGPU too slow for the full engine'). */
  reason: string;
  /** The adapter or WebGL renderer name ('' when hidden). */
  gpu: string;
  /** A phone or tablet user agent. */
  mobile: boolean;
}

/** A material description for {@link Engine.addMaterial} and {@link Engine.setMaterial}. */
export interface MaterialDesc {
  /** Base colour, sRGB in [0, 1] (converted to linear). Required. */
  color: Vec3;
  /** Roughness in [0, 1]. Default 0.6. */
  roughness?: number;
  /** Metallic in [0, 1]. Default 0. */
  metallic?: number;
  /** Emissive colour, linear RGB, each >= 0. Default [0, 0, 0]. */
  emissive?: Vec3;
  /** 'flat' = unlit base + emissive; 'pbr' = lit PBR-lite. Default 'pbr'. */
  model?: 'flat' | 'pbr';
}

/** A camera description for {@link Engine.setCamera}. The aspect follows the canvas. */
export interface CameraDesc {
  /** Camera position (metres). Required unless position is supplied. */
  eye?: Vec3;
  /** Alias for eye. Takes precedence when both are supplied. */
  position?: Vec3;
  projection?: 'perspective' | 'orthographic';
  /** Vertical orthographic span in metres; default 10. */
  orthoHeight?: number;
  /** Point looked at (metres); must differ from `eye`. Required. */
  target: Vec3;
  /** Up direction. Default [0, 1, 0]. */
  up?: Vec3;
  /** Vertical field of view in degrees, in (0, 180). Default 60. */
  fovYDeg?: number;
  /** Near plane distance (metres), > 0; orthographic also accepts 0. Default 0.1. */
  near?: number;
  /** Far plane distance (metres), > near. Default 200. */
  far?: number;
}

/** The directional light for {@link Engine.setLight}. All fields are required. */
export interface LightDesc {
  /** Direction the light travels (normalised by the engine; must be non-zero). */
  direction: Vec3;
  /** Linear RGB colour. */
  color: Vec3;
  /** Intensity multiplier, >= 0. */
  intensity: number;
}

/** The ambient term for {@link Engine.setAmbient}. All fields are required. */
export interface AmbientDesc {
  /** Linear RGB colour. */
  color: Vec3;
  /** Intensity multiplier, >= 0. */
  intensity: number;
}

/** The GPU adapter the engine runs on, as reported by WebGPU. */
export interface AdapterInfo {
  /** Adapter vendor (may be empty). */
  vendor: string;
  /** Adapter architecture (may be empty). */
  architecture: string;
  /** Adapter device (may be empty). */
  device: string;
  /** Adapter description (may be empty). */
  description: string;
  /** True when the browser handed out a fallback (software) adapter. */
  isFallbackAdapter: boolean;
}

/** Frame statistics returned by {@link Engine.stats}. */
export interface FrameStats {
  /** The adapter in use. */
  adapter: AdapterInfo;
  /**
   * True for a hardware GPU: not a fallback adapter and no adapter field matches
   * swiftshader, llvmpipe, lavapipe, software or basic render.
   */
  hardware: boolean;
  /** Milliseconds (navigation-relative) at which frame 0's GPU work completed; null before that. */
  firstFrameMs: number | null;
  /** Number of frames rendered so far. */
  frames: number;
  /** Median CPU time per frame in milliseconds (update + record + submit). */
  cpuMsMedian: number;
  /** 95th percentile CPU time per frame in milliseconds. */
  cpuMsP95: number;
  /** Instances drawn in the last frame. */
  instances: number;
  /** Draw calls in the last frame. */
  drawCalls: number;
  /** Triangles drawn in the last frame. */
  triangles: number;
  /** Heap allocations in the last frame when an allocation counter is linked, else null. */
  allocsPerFrameTotal: number | null;
}

/** Correlation keys supplied by the caller and shared with browser evidence. */
export interface FrameTraceContext {
  /** Non-blank identifier of the observed view. */
  viewId: string;
  /** Non-blank identifier of the trial. */
  trialId: string;
  /** Non-blank identifier of this presentation attempt within the view and trial. */
  presentId: string;
  /** Timestamp from this window's performance.now() when this frame's inputs were finalized. */
  inputCutoffMs: number;
  /** Non-blank ID of the keyboard or scripted event applied in this frame, if any. */
  eventId?: string | null;
  /** The accepted KeyboardEvent.timeStamp, supplied together with eventId and acceptedMs. */
  eventMs?: number | null;
  /** performance.now() when the key was accepted, at or before inputCutoffMs. */
  acceptedMs?: number | null;
}

/**
 * CPU observations for one render attempt. Stage timestamps use this window's performance.now()
 * clock. A null stage timestamp means the attempt stopped before that step.
 */
export interface FrameTrace extends FrameTraceContext {
  eventId: string | null;
  eventMs: number | null;
  acceptedMs: number | null;
  /** Frame clock passed to renderInstrumented, which may be a scripted time. */
  nowMs: number;
  /** performance.timeOrigin, in milliseconds since the Unix epoch. */
  timeOriginMs: number;
  renderStartMs: number;
  acquireStartMs: number | null;
  /** When the acquire call returned, including on failure. */
  acquireEndMs: number | null;
  /** Start of the final surface queue submission. */
  submitStartMs: number | null;
  /** Return from the final surface queue submission. */
  submitEndMs: number | null;
  /** Zero-based runtime frame index assigned on surface submission. */
  frameIndex: number | null;
  /** When the runtime selected the real frame for handoff to the browser. */
  presentSelectedMs: number | null;
  /** When the handoff returned. Browser refresh feedback can be joined separately by the IDs. */
  presentReturnedMs: number | null;
  error: { code: string; message: string } | null;
}

/** The result of {@link Engine.loadPrimsAsset}. */
export interface AssetInfo {
  /** Asset handle, for {@link Engine.spawnAsset}. */
  id: number;
  /** The asset's `name`. */
  name: string;
  /** Total triangles generated at the load quality (after booleans). */
  triangles: number;
  /** The asset's triangle budget (default 1500). */
  budget: number;
  /** Mesh handles, one per asset mesh, baked into asset space. */
  meshes: number[];
  /** Material handles, in the asset's material order. */
  materials: number[];
  /** Anchor name to its asset-space matrix: 16 floats, column-major. */
  anchors: Record<string, Float32Array>;
}

/** The result of {@link Engine.spawnAsset}. All handles are new. */
export interface SpawnedAsset {
  /** The new root node handle. */
  root: number;
  /** One identity child node handle per asset mesh, in mesh order. */
  nodes: number[];
  /** One instance handle per child node, in mesh order. */
  instances: number[];
}

/**
 * Every error thrown by the engine. `message` is `"<code>: <human message>"`.
 * Codes are stable, of the form `<area>.<snake_case>`:
 * - `api.invalid_argument`, `api.unknown_param`, `api.unknown_handle`,
 *   `api.length_mismatch`, `api.disposed`
 * - `geom.unknown_kind`, `geom.missing_param`, `geom.invalid_param`, `geom.invalid_mesh`
 * - `material.invalid`, `material.unknown_id`, `material.unknown`
 * - `scene.stale_node`, `scene.stale_instance`, `scene.parent_cycle`
 * - `render.too_many_materials`
 * - `core.no_adapter`, `core.request_device`, `core.surface`, `core.resource`,
 *   `core.gpu`, `core.unsupported`; a lost or destroyed GPUDevice is
 *   `core.gpu: device lost (<reason>)` and every later engine call refuses;
 *   `core.limit: <feature> needs <limit> ≥ N, the device has M` when a feature needs more
 *   than the device's limits (e.g. a render graph forward `lightingOutput` of
 *   `"layers-interlaced"` on a default-limits device; as a graph issue, `param` names it)
 * - prims asset loader codes, kept as is: `json.*`, `format.*`, `schema.*`, `value.*`,
 *   `id.*`, `material.unknown`, `kind.unknown`, `kind.params`, `cap.nodes`, `cap.depth`,
 *   `cap.budget`, `collision.*`, `boolean.unsupported`, `boolean.csg.*`, `loader.*`
 */
export interface RaaError extends Error {
  /** The stable error code. */
  code: string;
  /** Always 'RaaError'. */
  name: 'RaaError';
}

/**
 * One engine: one canvas, one scene, a forward renderer. Handles (meshes, materials,
 * nodes, instances, assets) are plain numbers, starting at 1, increasing, never reused.
 * An unknown or removed handle throws `api.unknown_handle`. Handles of descendants and
 * instances removed through {@link Engine.removeNode} throw `scene.stale_node` or
 * `scene.stale_instance`. After {@link Engine.dispose} every method throws `api.disposed`.
 */
export interface Engine {
  /** 'webgpu' or 'webgl2' (set by createEngine). */
  readonly backend?: 'webgpu' | 'webgl2';
  /** 'full' or 'baseline' (S52: forward, no compute; methods the baseline lacks answer neutral defaults). */
  readonly renderPath?: 'full' | 'baseline';
  /** Why createEngine chose this backend. */
  readonly backendChoice?: BackendChoice;
  /**
   * Baseline engine only (WebGL2 render graphs, S52): the configuration in force, grouped like the `gl.*` nodes
   * (materials, forward, sunShadow, spotShadow, ambient, baked, sky, fog, tonemap, bloom/grade/fxaa or null, governor,
   * particles). The full engine has no such method.
   */
  baselineConfig?(): Record<string, unknown>;
  /**
   * Baseline engine only: per-vertex baked light of `instance` (gl.baked), RGBM8 (`meshVertexCount(mesh) * 4` bytes,
   * L = rgb / 255 * a / 255 * 8, linear). `indirect` replaces the ambient, `direct` (gl.baked mode 'all') the sun and
   * local lights; both null clears it. Units: diffuse = base x L x (1 - metallic).
   * @throws RaaError `api.invalid_argument` (another length), `api.unknown_handle`.
   */
  setBakedLighting?(instance: number, indirect: Uint8Array | null, direct: Uint8Array | null): void;
  /** Baseline engine only: the probe grid the instances without baked light take their ambient from (gl.baked probes); null clears it. */
  setBakedProbes?(desc: BakedProbesDesc | null): void;
  /** Baseline engine only: the vertex count of `mesh`. @throws RaaError `api.unknown_handle`. */
  meshVertexCount?(mesh: number): number;
  /** Offline single-view area trace. Planes are tightly packed little-endian raw RGBA16F
   * plus metric R32F, normal RGBA16F and motion RGBA16F when guides are requested. */
  captureAreaSample(nowMs: number, seed: number, guides: boolean): Promise<{
    size: [width: number, height: number];
    lightIndex: number;
    lightGeneration: number;
    planes: Uint8Array[];
  }>;

  /**
   * Adds a material and returns its handle.
   * @throws RaaError `material.invalid`, `api.invalid_argument`, `render.too_many_materials`.
   */
  addMaterial(desc: MaterialDesc): number;

  /**
   * Replaces the material behind `id`.
   * @throws RaaError `api.unknown_handle`, `material.invalid`, `api.invalid_argument`.
   */
  setMaterial(id: number, desc: MaterialDesc): void;

  /**
   * Generates a primitive, uploads it and returns its mesh handle.
   * @param kind One of the 8 {@link PrimKind} names.
   * @param params Exactly the kind's parameters in metres (see {@link PrimKind}); an extra
   *   key throws `api.unknown_param`, a missing one `geom.missing_param`.
   * @param segments Tessellation quality, default 24 (LOD0); rounded and clamped to [3, 256].
   * @throws RaaError `geom.unknown_kind`, `geom.missing_param`, `geom.invalid_param`,
   *   `api.unknown_param`, `api.invalid_argument`.
   */
  primitiveMesh(kind: PrimKind, params: Record<string, number | Vec3>, segments?: number): number;

  /**
   * Frees a mesh; its handle is never reused.
   * @throws RaaError `api.unknown_handle`.
   */
  removeMesh(id: number): void;

  /**
   * Loads a prims v0 asset (JSON text) at `segments` with the 8 primitive kinds (strict)
   * and CSG booleans. Registers its materials and its meshes (baked into asset space).
   * @param json The asset text (format `raa.prims`, version 0).
   * @param segments Tessellation quality, default 24 (LOD0); rounded and clamped to [3, 256].
   * @throws RaaError with the loader's code (for example `kind.unknown`, `cap.budget`,
   *   `boolean.csg.*`), or `render.too_many_materials`.
   */
  loadPrimsAsset(json: string, segments?: number): AssetInfo;

  /**
   * Spawns a loaded asset: a new root node under `parent` (a root when absent), one
   * identity child node per asset mesh, each with one instance of that mesh and material.
   * @throws RaaError `api.unknown_handle`, `scene.stale_node`.
   */
  spawnAsset(asset: number, parent?: number | null): SpawnedAsset;

  /**
   * Adds a node and returns its handle.
   * @param parent Parent node handle, or null for a root.
   * @param t Translation in metres, default [0, 0, 0].
   * @param r Rotation quaternion [x, y, z, w], default [0, 0, 0, 1].
   * @param s Scale, default [1, 1, 1].
   * @throws RaaError `api.unknown_handle`, `scene.stale_node`, `api.invalid_argument`.
   */
  addNode(
    parent: number | null,
    t?: Vec3 | Float32Array,
    r?: Quat | Float32Array,
    s?: Vec3 | Float32Array,
  ): number;

  /**
   * Sets the local transform of `node`: translation `t` (metres), rotation `r`
   * [x, y, z, w], scale `s`.
   * @throws RaaError `api.unknown_handle`, `scene.stale_node`, `api.invalid_argument`.
   */
  setTransform(
    node: number,
    t: Vec3 | Float32Array,
    r: Quat | Float32Array,
    s: Vec3 | Float32Array,
  ): void;

  /**
   * Sets many local transforms at once, without allocating in steady state.
   * @param nodes Node handles.
   * @param trs 10 floats per node: t (3, metres), r (4, [x, y, z, w]), s (3).
   * @throws RaaError `api.length_mismatch` when `trs.length !== 10 * nodes.length`;
   *   `api.unknown_handle`, `scene.stale_node`, `api.invalid_argument` for an entry
   *   (nodes before the failing entry keep their new transform).
   */
  setTransforms(nodes: Uint32Array, trs: Float32Array): void;

  /**
   * Marks `node` and its descendants dynamic (excluded from the mesh-trace soup/BVH) or
   * static. Dynamic instances still render, cast shadows and receive lighting; moving them
   * does not rebuild the mesh-trace geometry. Toggling is a one-time geometry change.
   * @throws RaaError `api.unknown_handle`.
   */
  setNodeDynamic(node: number, dynamic: boolean): void;

  /**
   * Removes `node`, its subtree and their instances. Handles of removed descendants and
   * instances then throw `scene.stale_node` or `scene.stale_instance`.
   * @throws RaaError `api.unknown_handle`, `scene.stale_node`.
   */
  removeNode(node: number): void;

  /**
   * Draws `mesh` with `material` at `node` and returns the instance handle.
   * @throws RaaError `api.unknown_handle`, `scene.stale_node`.
   */
  addInstance(node: number, mesh: number, material: number): number;

  /**
   * Removes an instance; its handle is never reused.
   * @throws RaaError `api.unknown_handle`, `scene.stale_instance`.
   */
  removeInstance(id: number): void;

  /**
   * Shows or hides an instance (visible by default).
   * @throws RaaError `api.unknown_handle`, `scene.stale_instance`.
   */
  setVisible(id: number, visible: boolean): void;

  /**
   * Captures the scene's opaque meshes for one planar mirror. The receiver is
   * an undeformed opaque mesh with a face on the given world-space plane
   * `nx*x + ny*y + nz*z + d = 0`. The normal points toward the reflecting side.
   * Pass null to clear the mirror. The receiver keeps its original material.
   */
  setPlanarReflection(instance: number, plane: [number, number, number, number] | Float32Array): void;
  setPlanarReflection(instance: null): void;

  /**
   * Sets the camera.
   * @throws RaaError `api.invalid_argument` (fovYDeg outside (0, 180), near <= 0,
   *   far <= near, eye equal to target).
   */
  setCamera(desc: CameraDesc): void;
  /** Override camera jitter independently of TAA. Pass null to follow TAA enablement. */
  setCameraJitter(enabled: boolean | null): void;

  /**
   * Rotates the orbit camera and zooms it.
   * @param dYawRad Yaw delta in radians.
   * @param dPitchRad Pitch delta in radians (pitch clamped to +-89 degrees).
   * @param zoomFactor Multiplies the orbit distance, > 0 (1 = no zoom).
   * @throws RaaError `api.invalid_argument`.
   */
  orbit(dYawRad: number, dPitchRad: number, zoomFactor: number): void;

  /**
   * Replaces the orbit camera (default target [0, 0, 0], distance 6).
   * @param target Orbit centre in metres.
   * @param distance Distance to the target in metres, > 0.
   * @param yawRad Yaw in radians.
   * @param pitchRad Pitch in radians (clamped to +-89 degrees).
   * @throws RaaError `api.invalid_argument`.
   */
  setOrbit(target: Vec3 | Float32Array, distance: number, yawRad: number, pitchRad: number): void;

  /**
   * Sets the directional light.
   * @throws RaaError `api.invalid_argument` (zero direction, negative intensity).
   */
  setLight(desc: LightDesc): void;

  /**
   * Sets the ambient term.
   * @throws RaaError `api.invalid_argument` (negative intensity).
   */
  setAmbient(desc: AmbientDesc): void;

  /**
   * Resizes the canvas backing store in pixels (0 clamps to 1); the camera aspect follows.
   * @throws RaaError `api.disposed`.
   */
  resize(width: number, height: number): void;

  /**
   * Renders one frame.
   * @param nowMs Current time in milliseconds (for example the requestAnimationFrame time).
   * @throws RaaError `core.surface`, `core.gpu`, `api.disposed`.
   */
  render(nowMs: number): void;
  /** Resolves after all previously submitted GPU work completes. */
  submittedWorkDone(): Promise<void>;

  /** Same switch as {@link RaaModule.setAsyncPipelines}. */
  setAsyncPipelines(on: boolean): void;
  /**
   * Async pipeline counters. `pending`: still compiling; `pendingInstall`: the part made
   * outside a frame (render graph / feature install) — do not render while it is above 0, a
   * pass may use such a pipeline only once (a bake). Frame-path pipelines (lazy passes,
   * material variants) only make their pass skip draws/dispatches while they compile.
   * The skip counters and `maxCompileMs` count since {@link Engine.resetPipelineCounters}.
   */
  pipelineStats(): {
    enabled: boolean;
    pending: number;
    pendingInstall: number;
    createdAsync: number;
    createdSync: number;
    forcedSync: number;
    failed: number;
    skippedDraws: number;
    skippedDispatches: number;
    maxCompileMs: number;
    /** Labels of the pipelines whose passes skipped draws (since the last reset). */
    skippedLabels: string[];
  };
  /** Clears the skip counters and `maxCompileMs` of {@link Engine.pipelineStats}. */
  resetPipelineCounters(): void;
  /**
   * Pipeline warm-up: while on, the camera draws every instance (no frustum test), so a frame
   * requests the pipeline variants of every material of the scene. Render such frames hidden.
   */
  setPipelineWarmup(on: boolean): void;

  /**
   * Renders one frame through the same path as render() and returns its timing record.
   * A rendering failure returns the partial record with its error.
   * @throws RaaError `api.disposed` or `api.invalid_argument` for invalid context or time.
   */
  renderInstrumented(nowMs: number, context: FrameTraceContext): FrameTrace;
  /** Warm this device's optional native-resolution prediction passes. */
  preparePrediction(): boolean;
  /** Opt in to an experimental fitted cutoff-guided residual. */
  setGeneratedFrameModel(manifest: string, weights: Uint8Array): { kind: string; weightsSha256: string };
  clearGeneratedFrameModel(): void;
  /** Register a package for a graph's frame-generation node by immutable ID. */
  registerGeneratedFrameModel(id: string, manifest: string, weights: Uint8Array): void;
  /** Counters for the graph-selected learned camera decoder. */
  generatedFrameModelStats(): { model: string | null; weightsSha256: string | null; recorded: number; dispatches: number; presented: number };
  /** Prewarms analytic camera reprojection for the selected frame-generation graph node. */
  prepareCameraPrediction(): boolean;
  /** True only when a static, fully covered same-eye target was admitted before the deadline. */
  submitCameraPrediction(snapshot: unknown, sourceId: number, deadlineMs: number, measuredCostMs: number): boolean;
  /** Asynchronously observes the exact candidate’s validation. The deadline still applies at presentation. */
  cameraPredictionReady(snapshot: unknown): Promise<boolean>;
  /** CPU-clock trace of the latest checked prediction. Durations are not GPU timestamps. */
  cameraPredictionTiming(): { cutoffMs: number; deadlineMs: number; reserveMs: number; checkedMs: number;
    recordedMs: number | null; submittedMs: number | null; validatedMs: number | null; status: string } | null;
  disablePrediction(): void;

  /** Submit cutoff-time target depth, RGBA32F motion, lighting mask and RGBA32F repair HDR. */
  submitPrediction(snapshot: { revision: number; target: { tick: number; phase: number } },
    sourceId: number, deadlineMs: number, measuredCostMs: number, depthTolerance: number,
    refreshLimit: number, depth: Float32Array, motion: Float32Array, lighting: Uint32Array,
    repairHdr: Float32Array): boolean;
  supportsSplitPresentation(): boolean;
  /** Retire retained images after a cut or graph/model change. */
  resetPresentation(): void;
  /** Produce a retained real frame, when the surface supports it and capacity is available. */
  produceReal(nowMs: number, snapshot: { revision: number; target: { tick: number; phase: number } }): number | undefined;
  /** Select a completed image. Compose the current HUD after selection. */
  presentReady(snapshot: { revision: number; target: { tick: number; phase: number } }):
    { realFrameId: number; predicted: boolean; learned: boolean } | undefined;

  /**
   * Frame statistics, the adapter and the hardware flag.
   * @throws RaaError `api.disposed`.
   */
  stats(): FrameStats;

  /**
   * Renders one frame at `nowMs` (milliseconds) and resolves to true when any pixel
   * differs from the clear colour.
   * @throws RaaError `core.gpu`, `api.disposed` (as a rejection).
   */
  probeNonEmpty(nowMs: number): Promise<boolean>;

  /** Releases the GPU objects and the scene; every later call throws `api.disposed`. */
  dispose(): void;
}

/** What {@link loadRaa} resolves to. Each call of loadRaa returns an independent object. */
export interface RaaModule {
  /** IDs of the nodes reached by the render planner, including implicit dependencies. */
  readonly activeRenderGraphNodes: (doc: RenderGraphDoc) => string[];
  /** The package version, '0.1.0'. */
  readonly version: '0.1.0';
  /**
   * Creates an engine on `canvas` at its current width and height (pixels).
   * @param options Engine options; omitted fields take their defaults.
   * @throws RaaError (as a rejection) `api.invalid_argument`, `core.no_adapter`,
   *   `core.request_device`, `core.surface`.
   */
  readonly createEngine: (canvas: HTMLCanvasElement, options?: EngineOptions) => Promise<Engine>;
  /** The backend createEngine would choose for these options (no canvas is touched). */
  readonly chooseBackend: (options?: Pick<EngineOptions, 'gfx' | 'renderPath' | 'powerPreference'>) => Promise<BackendChoice>;
  /**
   * Creates new render/compute pipelines with createRenderPipelineAsync /
   * createComputePipelineAsync (true) instead of the synchronous calls (false, the default),
   * for every engine of the page. Call it before createEngine so install-time pipelines are
   * asynchronous too. See {@link Engine.pipelineStats}.
   */
  readonly setAsyncPipelines: (on: boolean) => void;
  /** {@link webgl2RenderGraphCatalog}. */
  readonly webgl2RenderGraphCatalog: () => RenderGraphCatalog;
  /** {@link validateWebgl2RenderGraph}. */
  readonly validateWebgl2RenderGraph: (doc: RenderGraphDoc | string) => RenderGraphIssue[];
  /** {@link webgl2GraphOptions}. */
  readonly webgl2GraphOptions: (doc: RenderGraphDoc | string) => Webgl2GraphOptions;
  /** {@link deviceClass}. */
  readonly deviceClass: (opts?: { tier?: DeviceTier }) => Promise<DeviceClass>;
}

/**
 * The `raa.render-graph-catalog` of the WebGL2 family (`gl.*` node types; the stock tier graphs WebGL2 Desktop /
 * Laptop / Phone / Phone low as starters). Needs a resolved {@link loadRaa}.
 */
export function webgl2RenderGraphCatalog(): RenderGraphCatalog;
/** The issues of a WebGL2 render graph (errors and warnings; empty = valid and clean), without an engine. */
export function validateWebgl2RenderGraph(doc: RenderGraphDoc | string): RenderGraphIssue[];
/** The baseline creation options a valid WebGL2 render graph sets. @throws RaaError `graph.invalid`. */
export function webgl2GraphOptions(doc: RenderGraphDoc | string): Webgl2GraphOptions;
/**
 * The device class that picks a WebGL2 tier graph. Phones and tablets: 'phone-low' with navigator.deviceMemory <= 3,
 * hardwareConcurrency <= 4 or an old mobile GPU (Mali-T / G5x, Adreno 3xx-5xx, PowerVR), else 'phone'. Desktops:
 * 'discrete' for NVIDIA / GeForce / RTX / GTX / Quadro, AMD Radeon RX / Pro, Intel Arc; else 'integrated'.
 * `{ tier }` overrides the answer (another value throws `api.invalid_argument`).
 */
export function deviceClass(opts?: { tier?: DeviceTier }): Promise<DeviceClass>;

/**
 * Initialises the wasm module (idempotent) and returns a fresh, frozen {@link RaaModule}.
 * @param options `wasm`: the module's bytes or a compiled `WebAssembly.Module`, used instead of
 *   `wasmUrl` with nothing fetched (Node loads the package this way). `wasmUrl`: where to fetch
 *   the .wasm; default `pkg/raa_js_bg.wasm` next to index.js. Calls share the first call's
 *   instantiation, so these options apply only to the call that instantiates the module.
 */
/** The choice of the last createEngine, or null. */
export function lastBackendChoice(): BackendChoice | null;
export function loadRaa(options?: {
  wasm?: BufferSource | WebAssembly.Module;
  wasmUrl?: string | URL;
}): Promise<RaaModule>;

/** Editor display mode. Overrides are independent of selection. */
export type WireframeMode = 'off' | 'overlay' | 'only';
export interface MeshDesc {
  /** Optional polygon edge pairs; absent uses unique triangle-index edges. */
  edges?: Uint32Array;
  /** S18: 4 joint indices per vertex, each < 256; paired with weights. */
  joints?: Uint16Array;
  /** S18: 4 finite non-negative weights per vertex, sum within 1e-4 of 1. */
  weights?: Float32Array;
}
export interface Engine {
  /** Global default, or an instance override; inherit restores the global default. */
  setWireframe(mode: WireframeMode | 'inherit', instance?: number): void;
  /** Enables selection with an sRGB colour; null disables it. Multiple selections allowed. */
  setSelectionOutline(instance: number, desc: { color?: Vec3 } | null): void;
  /**
   * Mesh-space model(pose) * inverse_bind matrices, column-major, in joint order.
   * Exactly 16 * (1 + max(mesh.joints)) finite floats. Unposed instances draw rest.
   * See docs/api/m18-skinning.md and types/m18-skinning.d.ts for validation codes.
   */
  setSkinPose(instance: number, matrices: Float32Array): void;
  /**
   * Pose slices in instances order, no padding; each uses its mesh's joint count.
   * Validates the whole batch before updating. See setSkinPose for matrix layout.
   */
  setSkinPoses(instances: Uint32Array, matrices: Float32Array): void;
  /**
   * Uploads an rgba image into the material texture atlas and returns its id, sampled in
   * material WGSL by `raa_texture(id, uv)` (level 0) or `raa_texture_grad(id, uv, duv_dx,
   * duv_dy)` (the mip chain). `mips` (default true) and `srgb` (default false) choose the
   * chain. Ids are reused once removed. See docs/api/m22-textures.md.
   * @throws RaaError `texture.invalid` (data length is not width * height * 4, or a side is 0
   *   or over 4096), `texture.atlas_full` (no room left), `api.invalid_argument` (a `mips` or
   *   `srgb` that is not a boolean).
   */
  addTexture(desc: TextureData): number;
  /** Dimensions and layer count supported by the device's exact-size material storage. */
  pagedTextureLimits(): { maxWidth: number; maxHeight: number; maxArrayLayers: number };
  /** Frees a texture; it then samples (0, 0, 0, 0). An unknown or removed id does nothing. */
  removeTexture(id: number): void;
  /**
   * Stores a block of material data words (group 0 binding 6) and returns its base word
   * offset, given to a surface material as `SurfaceMaterialDesc.data` and read in its
   * material function by `raa_material_word(raa_material_data_base(in.record) + i)` /
   * `raa_material_f32(...)`. A Float32Array is stored as its bits. See
   * docs/api/m25-material-data.md.
   * @throws RaaError `material.data_invalid` (no word), `material.data_full` (past the
   *   device's storage binding size), `api.invalid_argument`.
   */
  addMaterialData(words: Uint32Array | Float32Array | Int32Array): number;
  /**
   * Overwrites the live block at `base` with exactly as many words as it holds.
   * @throws RaaError `material.data_invalid` (unknown base, other length), `api.invalid_argument`.
   */
  setMaterialData(base: number, words: Uint32Array | Float32Array | Int32Array): void;
  /** Frees the block at `base`; its words read zero. An unknown or removed base does nothing. */
  removeMaterialData(base: number): void;
}
/**
 * An rgba image, rows top first: `width * height * 4` components. Bytes are stored as is
 * (raa_texture returns them / 255; decode sRGB colour with raa_srgb_to_linear); floats are
 * clamped to [0, 1] and quantized to 8 bits.
 */
export interface TextureData {
  width: number;
  height: number;
  data: Uint8Array | Uint8ClampedArray | Float32Array;
  /** Upload the mip chain (levels 1..4) for raa_texture_grad. Default true; false: level 0 only. */
  mips?: boolean;
  /** Average the chain in linear light (sRGB colour images). Default false. */
  srgb?: boolean;
  /** Store at its exact dimensions in growing material pages. The WGSL material texture helpers sample these IDs. */
  storage?: 'paged';
}

export interface Engine {
  /** Merge controls, enable cel.resolve, select linear tonemap at 0 EV with display dither off. */
  setCel(settings: CelSettings): void;
  /** A fresh object containing all cel controls. */
  getCel(): CelState;
}
