// @etcito/raa entry point. The engine itself is the wasm-bindgen output of the raa-js
// crate in ./pkg/ (built by scripts/build-package.sh). Types live in index.d.ts.
import init, { Engine } from './pkg/raa_js.js';
import * as glue from './pkg/raa_js.js';

// Pure weather text parsing/formatting (no Engine, GPU or service); declared in types/m08-sky-ibl.d.ts.
export { parseWeatherText, formatWeatherText } from './sky-weather.js';

const VERSION = '0.5.0';

// Editor controls are native Engine methods: updateMesh, setWireframe,
// setSelectionOutline and setCamera (perspective or orthographic). Returning
// the native object preserves the synchronous, validated setter contract.
//
// Material textures are native Engine methods too: addTexture({ width, height, data })
// returns the id that material functions sample with raa_texture(id, uv), and
// removeTexture(id) frees it (docs/api/m22-textures.md).
//
// Trace scene methods are native Engine methods (docs/api/m23-sdf-trace.md).
//
// Material data words as well: addMaterialData(words) returns the base a surface material
// carries as `data`, read in WGSL by raa_material_word / raa_material_f32
// (docs/api/m25-material-data.md).

// The one instantiation of the wasm module. wasm-bindgen's init only skips instantiating once a
// previous call has FINISHED: two overlapping calls each instantiate the module and the second
// replaces the glue's exports, so engines made by the first then call into the other instance's
// memory and closure table ("memory access out of bounds", "table index is out of bounds",
// "closure invoked recursively or after being dropped": sdfm card 7126, runs 12681-12791).
let ready = null;

/**
 * Initialises the wasm module and returns a RaaModule.
 *
 * Every call, overlapping or not, shares the first call's instantiation; a failed one is
 * forgotten so a later call can try again. Each call returns a new, independent, frozen
 * RaaModule object.
 *
 * @param {{ wasm?: BufferSource | WebAssembly.Module, wasmUrl?: string | URL }} [options]
 * @returns {Promise<import('./index.d.ts').RaaModule>}
 */
export async function loadRaa(options = {}) {
  ready ??= init({
    module_or_path:
      options.wasm ?? options.wasmUrl ?? new URL('./pkg/raa_js_bg.wasm', import.meta.url),
  }).catch((error) => {
    ready = null;
    throw error;
  });
  await ready;
  return Object.freeze({
    version: VERSION,
    activeRenderGraphNodes: (doc) => glue.activeRenderGraphNodes(doc),
    createEngine: (canvas, opts) => createEngine(canvas, opts ?? {}),
    chooseBackend: (opts) => chooseBackend(opts ?? {}),
    setAsyncPipelines: (on) => glue.setAsyncPipelines(on),
    clusterBakeRevision: () => glue.clusterBakeRevision(),
    bakeClusters: (input) => glue.bakeClusters(input),
    createClusterBake: (input) => clusterBake(input),
    validateClusters: (section) => glue.validateClusters(section),
    clusterCutMesh: (section, errorMetres) => glue.clusterCutMesh(section, errorMetres),
    webgl2RenderGraphCatalog: () => glue.webgl2RenderGraphCatalog(),
    validateWebgl2RenderGraph: (doc) => glue.validateWebgl2RenderGraph(doc),
    webgl2GraphOptions: (doc) => glue.webgl2GraphOptions(doc),
    deviceClass: (opts) => deviceClass(opts ?? {}),
  });
}

// ---------------------------------------------------------------------------------------------
// Backend selection (ARCHITECTURE.md S52): the full engine on WebGPU, or the baseline engine
// (forward, no compute, no storage buffers) on WebGL2 or, as the lightest tier, on WebGPU.

/** GPU vendors / architectures whose WebGPU runs the full engine too slowly: the baseline is the default there. */
const BASELINE_GPU = /apple|arm|mali|qualcomm|adreno|imagination|powervr|img tec|samsung|xclipse|broadcom|videocore/i;
const MOBILE_UA = /iphone|ipad|ipod|android|mobile/i;

function userAgent() {
  return typeof navigator === 'undefined' ? '' : String(navigator.userAgent ?? '');
}

/** iPadOS 13+ reports a desktop Mac user agent; touch points tell them apart. */
function appleTouch() {
  return typeof navigator !== 'undefined' && /macintosh/i.test(userAgent()) && (navigator.maxTouchPoints ?? 0) > 1;
}

let webglProbe = null;

/** Whether WebGL2 works and the unmasked renderer name, probed once on a throwaway context that is released at once (Chrome
 *  keeps 16 live WebGL contexts and loses the oldest beyond: probes must never pile up). */
function probeWebgl() {
  if (webglProbe !== null) return webglProbe;
  webglProbe = { ok: false, renderer: '' };
  try {
    const canvas = typeof OffscreenCanvas !== 'undefined' ? new OffscreenCanvas(1, 1)
      : typeof document !== 'undefined' ? document.createElement('canvas') : null;
    const gl = canvas?.getContext('webgl2') ?? null;
    if (gl) {
      const ext = gl.getExtension('WEBGL_debug_renderer_info');
      webglProbe = { ok: true, renderer: String(gl.getParameter(ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER) ?? '') };
      gl.getExtension('WEBGL_lose_context')?.loseContext();
    }
  } catch {
    // no WebGL2
  }
  return webglProbe;
}

const webgl2Available = () => probeWebgl().ok;
const webglRenderer = () => probeWebgl().renderer;

/**
 * Decides the backend and render path before any canvas context exists (a canvas holds one
 * context kind). `opts.gfx`: 'webgpu' (default: WebGPU only), 'auto' or 'webgl'; `opts.renderPath`: 'full'
 * (default on WebGPU) or 'baseline' (always on WebGL2). Auto picks WebGL2 + baseline when
 * navigator.gpu is missing, no adapter or device is granted, the adapter is a fallback adapter,
 * an Apple or mobile GPU (vendor/architecture), or the user agent is iOS / Android without a
 * desktop GPU. Resolves `{ backend: 'webgpu'|'webgl2', renderPath: 'full'|'baseline', reason, gpu }`.
 */
async function chooseBackend(opts) {
  const gfx = opts.gfx ?? 'webgpu';
  if (gfx !== 'auto' && gfx !== 'webgpu' && gfx !== 'webgl') {
    throw raaError('api.invalid_argument', `gfx must be 'auto', 'webgpu' or 'webgl', got ${String(gfx)}`);
  }
  const path = opts.renderPath ?? null;
  if (path !== null && path !== 'full' && path !== 'baseline') {
    throw raaError('api.invalid_argument', `renderPath must be 'full' or 'baseline', got ${String(path)}`);
  }
  const webgl = (reason, gpu = '') => {
    if (!webgl2Available()) {
      throw raaError('core.no_adapter', `${reason}, and WebGL2 is unavailable too`);
    }
    return { backend: 'webgl2', renderPath: 'baseline', reason, gpu: gpu || webglRenderer() };
  };
  if (gfx === 'webgl') return webgl('gfx=webgl');
  const gpuApi = typeof navigator === 'undefined' ? undefined : navigator.gpu;
  if (!gpuApi) {
    if (gfx === 'webgpu') throw raaError('core.no_adapter', 'gfx=webgpu but navigator.gpu is unavailable');
    return webgl('navigator.gpu is unavailable');
  }
  let adapter = null;
  try {
    adapter = await gpuApi.requestAdapter({ powerPreference: opts.powerPreference ?? 'high-performance' });
  } catch {
    adapter = null;
  }
  if (!adapter) {
    if (gfx === 'webgpu') throw raaError('core.no_adapter', 'gfx=webgpu but no WebGPU adapter was granted');
    return webgl('no WebGPU adapter was granted');
  }
  const info = adapter.info ?? {};
  const gpu = [info.vendor, info.architecture, info.device, info.description].filter((v) => v).join(' ');
  const full = (reason) => ({ backend: 'webgpu', renderPath: path ?? 'full', reason, gpu });
  if (gfx === 'webgpu') return full('gfx=webgpu');
  if (adapter.isFallbackAdapter || info.isFallbackAdapter) return webgl('the WebGPU adapter is a software fallback', gpu);
  const ua = userAgent();
  if (/iphone|ipad|ipod/i.test(ua) || appleTouch()) return webgl('iOS / iPadOS', gpu);
  if (BASELINE_GPU.test(gpu)) return webgl(`GPU ${gpu}: WebGPU too slow for the full engine`, gpu);
  if (!gpu && /mac os x|macintosh/i.test(ua)) return webgl('macOS (adapter info hidden)');
  if (MOBILE_UA.test(ua)) return webgl('mobile device', gpu);
  return full('desktop WebGPU');
}

function raaError(code, message) {
  const error = new Error(`${code}: ${message}`);
  error.name = 'RaaError';
  error.code = code;
  return error;
}

/** What the baseline engine answers for full-engine methods it does not implement (queries need a shape). */
const BASELINE_DEFAULTS = {
  pipelineStats: () => ({ enabled: false, pending: 0, pendingInstall: 0, createdAsync: 0, createdSync: 0, forcedSync: 0,
    failed: 0, skippedDraws: 0, skippedDispatches: 0, deferredDraws: 0, maxCompileMs: 0, skippedLabels: [] }),
  passes: () => [],
  // setRenderGraph, renderGraph, renderGraphActive, renderGraphIssues and renderGraphCatalog are BaselineEngine's own
  // (WebGL2 render graphs, S52): the facade passes them through.
  renderGraphStats: () => null,
  renderGraphSelection: () => null,
  renderGraphOwnedSetters: () => [],
  supportsSplitPresentation: () => false,
  supportsVirtualGeometryTangents: () => false,
  presentReady: () => undefined,
  produceReal: () => undefined,
  virtualGeometry: () => ({ enabled: false }),
  virtualGeometryStats: () => ({ enabled: false, instances: 0, clusters: 0, drawnClusters: 0, drawnTriangles: 0, pending: 0 }),
  instanceVirtualGeometry: () => false,
  globalIllumination: () => ({ enabled: false }),
  giStats: () => ({ enabled: false, allocatedBytes: 0 }),
  giQuality: () => ({ resolution: 64, levels: 3, probeRays: 6 }),
  ddgiGiStats: () => null,
  ddgiWarmupStatus: () => ({ running: false, done: true }),
  sphericalGiStats: () => null,
  octahedralImpostorStats: () => ({ instances: 0, pipelinesReady: true, forwardDrawCalls: 0, trianglesPerInstance: 0 }),
  octahedralImpostorGroupState: () => null,
  billboardGroupState: () => null,
  foliageGroupState: () => null,
  activeLights: () => [],
  lightStats: () => null,
  droppedLightReferences: () => 0,
  passGpuTimings: () => ({ status: 'unavailable', reason: 'baseline render path' }),
  cameraPredictionReady: () => Promise.resolve(false),
  cameraPredictionTiming: () => null,
  generatedFrameModelStats: () => ({ model: null, weightsSha256: null, recorded: 0, dispatches: 0, presented: 0 }),
  neuralReconstructionStats: () => null,
  meshClothStats: () => null,
  meshClothEvents: () => [],
  meshClusters: () => null,
  skinStats: () => ({ posed: 0, paletteWrites: 0, dispatches: 0, overlays: 0 }),
  sky: () => null,
  weather: () => null,
  timeOfDay: () => null,
  skyWeatherDiagnostics: () => null,
  waits: () => [],
  cancelled: () => false,
  renderedWhilePending: () => 0,
  warmup: () => Promise.resolve(),
  submitCameraPrediction: () => false,
  prepareCameraPrediction: () => false,
  preparePrediction: () => false,
  uiPipelinesReady: () => true,
  capabilities: () => ({ coreWebGpu: false, features: [], msaa: 1, hdrFormat: 'none', maxStorageBufferBindingSize: 0 }),
};

/** The full engine's v0 material (`color` sRGB, `roughness`, `metallic`, `emissive`, `model` 'flat' | 'pbr') as the
 *  surface material the baseline engine takes. */
function surfaceOfV0(desc) {
  const d = desc ?? {};
  const out = { color: d.color };
  for (const k of ['roughness', 'metallic', 'emissive']) if (d[k] !== undefined) out[k] = d[k];
  if (d.model === 'flat') out.unlit = true;
  return out;
}

/** A rejected promise for the full-engine asset bakes the WebGL2 baseline does not have (no compute): the host's
 *  presentation records a 'failed' state once and keeps the source meshes drawn. Answering `undefined` made
 *  `bake.id` / `asset.id` throw inside the hosts' own catch block. */
const baselineNoBake = (what) => () => Promise.reject(
  raaError('raa.unsupported', `${what} is not available on the WebGL2 baseline render path: the source meshes stay drawn`));

/** Full-engine methods the baseline engine answers through one of its own (a game's cloth, debris or helper
 *  materials are v0 materials: without these the call returned undefined and the host retried it every frame). */
const BASELINE_ADAPTERS = {
  bakeBillboard: () => baselineNoBake('billboard bake'),
  prepareFoliage: () => baselineNoBake('foliage preparation'),
  addMaterial: (engine) => (desc) => engine.addSurfaceMaterial(surfaceOfV0(desc)),
  setMaterial: (engine) => (id, desc) => engine.setSurfaceMaterial(id, surfaceOfV0(desc)),
};

/** Wraps the baseline engine: its own methods pass through; any other Engine method is answered by
 *  BASELINE_ADAPTERS, BASELINE_DEFAULTS or ignored (returns undefined), counted in `unsupportedCalls()`. */
function baselineFacade(engine) {
  const unsupported = new Map();
  const cache = new Map();
  return new Proxy(engine, {
    get(target, prop) {
      if (prop === 'unsupportedCalls') return () => Object.fromEntries(unsupported);
      if (typeof prop === 'string' && Object.hasOwn(BASELINE_ADAPTERS, prop) && Reflect.get(target, prop) === undefined) {
        let a = cache.get(prop);
        if (a === undefined) { a = BASELINE_ADAPTERS[prop](target); cache.set(prop, a); }
        return a;
      }
      const own = Reflect.get(target, prop);
      if (own !== undefined || typeof prop !== 'string' || prop === 'then') {
        return typeof own === 'function' ? own.bind(target) : own;
      }
      let f = cache.get(prop);
      if (f === undefined) {
        const answer = BASELINE_DEFAULTS[prop];
        f = (...args) => {
          unsupported.set(prop, (unsupported.get(prop) ?? 0) + 1);
          return answer === undefined ? undefined : answer(...args);
        };
        cache.set(prop, f);
      }
      return f;
    },
  });
}

/** `opts.trace` or globalThis.__raaTrace === true: every method call is counted in globalThis.__raaTraceLog
 *  ({counts, first: {name: argument shapes}}), for finding what a host uses. */
function traced(engine) {
  const log = (globalThis.__raaTraceLog ??= { counts: {}, first: {} });
  const shape = (v) => {
    if (v === null || v === undefined) return String(v);
    if (ArrayBuffer.isView(v)) return `${v.constructor.name}(${v.length})`;
    if (Array.isArray(v)) return `[${v.length}]`;
    if (typeof v === 'object') return `{${Object.keys(v).slice(0, 24).join(',')}}`;
    return typeof v === 'string' ? JSON.stringify(v.slice(0, 40)) : String(v);
  };
  return new Proxy(engine, {
    get(target, prop) {
      const v = Reflect.get(target, prop);
      if (typeof v !== 'function' || typeof prop !== 'string') return v;
      return (...args) => {
        log.counts[prop] = (log.counts[prop] ?? 0) + 1;
        if (prop === 'addMaterialFunction') (log.materialFunctions ??= []).push({ name: args[0], wgsl: args[1] });
        if (!(prop in log.first)) log.first[prop] = args.map(shape).join(', ');
        // The last plain arguments of every setter (settings, not geometry): what the host asked for.
        if (prop.startsWith('set') && args.every((a) => a === null || typeof a !== 'object' || (!ArrayBuffer.isView(a) && JSON.stringify(a).length < 4000))) {
          (log.last ??= {})[prop] = args;
        }
        return v.apply(target, args);
      };
    },
  });
}

/** The baseline options of a phone or tablet: a smaller atlas, no MSAA (the governor keeps the scale), fewer lights per
 *  cluster and particles (mobile memory and thermal budgets). Explicit options win. */
const MOBILE_BASELINE = { atlasSize: 2048, msaa: 1, lightsPerCluster: 8, maxParticles: 1024, frameBudgetMs: 30, shadowSize: 1024, shadowDistance: 30, textureMaxSide: 512 };

function isMobile() {
  return MOBILE_UA.test(userAgent()) || appleTouch();
}

/** The creation options of a WebGL2 render graph, or null (with a console warning) when it is invalid. */
function graphCreationOptions(graph) {
  try {
    return glue.webgl2GraphOptions(graph);
  } catch (error) {
    console.warn(`raa: the WebGL2 render graph is invalid, the baseline engine starts with its defaults: ${error?.message ?? error}`);
    return null;
  }
}

async function createEngine(canvas, opts) {
  const { gfx, renderPath, trace, pipeline, baseline, webgl2Graph, ...engineOptions } = opts;
  const choice = await chooseBackend({ gfx, renderPath, powerPreference: engineOptions.powerPreference });
  const info = Object.freeze({ ...choice, mobile: isMobile() });
  let engine;
  if (choice.renderPath === 'baseline') {
    if (typeof glue.BaselineEngine !== 'function') throw raaError('core.unsupported', 'this build has no baseline engine');
    // A WebGL2 render graph (S52) sets the creation options (atlas, texture cap, MSAA, caps, sun shadow, governor) in place
    // of the phone defaults; explicit `baseline` options still win.
    const hasGraph = webgl2Graph !== undefined && webgl2Graph !== null;
    const graphOptions = hasGraph ? graphCreationOptions(webgl2Graph) : null;
    const tuned = { ...(info.mobile && !graphOptions ? MOBILE_BASELINE : {}), ...engineOptions, ...(graphOptions ?? {}), ...(baseline ?? {}), backend: choice.backend };
    if (info.mobile && !graphOptions && engineOptions.msaa !== undefined && baseline?.msaa === undefined) tuned.msaa = MOBILE_BASELINE.msaa;
    engine = await glue.BaselineEngine.create(canvas, tuned);
    if (hasGraph) {
      // An invalid graph changes nothing; its issues stay readable through renderGraphIssues().
      try {
        const result = engine.setRenderGraph(webgl2Graph);
        if (!result.ok && graphOptions) {
          console.warn(`raa: the WebGL2 render graph was refused: ${result.issues.map((i) => `${i.code}: ${i.message}`).join('; ')}`);
        }
      } catch (error) {
        console.warn(`raa: the WebGL2 render graph was refused: ${error?.message ?? error}`);
      }
    }
  } else {
    engine = await Engine.create(canvas, engineOptions);
    if (pipeline !== undefined) {
      const result = engine.setFrozenRenderGraph(pipeline);
      if (!result.ok) {
        engine.dispose();
        throw new Error(result.issues.map(({ code, message }) => `${code}: ${message}`).join('\n'));
      }
    }
  }
  lastChoice = info;
  // Plain properties on the wasm-bindgen object, read through the baseline facade too.
  Object.defineProperty(engine, 'backend', { value: choice.backend, configurable: true });
  Object.defineProperty(engine, 'renderPath', { value: choice.renderPath, configurable: true });
  Object.defineProperty(engine, 'backendChoice', { value: info, configurable: true });
  if (choice.renderPath === 'baseline') engine = baselineFacade(engine);
  return trace === true || globalThis.__raaTrace === true ? traced(engine) : engine;
}

let lastChoice = null;

// ---------------------------------------------------------------------------------------------
// WebGL2 render graphs (ARCHITECTURE.md S52): the `gl.*` family the baseline engine runs. These need a loadRaa() that has
// resolved (the wasm is instantiated by then); no engine is needed.

/** The `raa.render-graph-catalog` of the WebGL2 family (`target: 'webgl2'`, the stock tier graphs as starters). */
export function webgl2RenderGraphCatalog() {
  return glue.webgl2RenderGraphCatalog();
}

/** The issues of a WebGL2 render graph (object or JSON text): errors and warnings, empty when valid and clean. */
export function validateWebgl2RenderGraph(doc) {
  return glue.validateWebgl2RenderGraph(doc);
}

/** The baseline creation options a valid WebGL2 render graph sets; throws `graph.invalid` for an invalid one. */
export function webgl2GraphOptions(doc) {
  return glue.webgl2GraphOptions(doc);
}

// ---------------------------------------------------------------------------------------------
// Device class: which WebGL2 tier graph suits this device.

const DEVICE_TIERS = ['phone-low', 'phone', 'integrated', 'discrete'];
/** Mobile GPUs of the low tier: Mali-T and Mali-G5x, Adreno 3xx-5xx, PowerVR. */
const OLD_MOBILE_GPU = /mali-t|mali-g5\d|adreno[^0-9]*[345]\d\d\b|powervr/i;
/** Discrete desktop GPUs: NVIDIA, AMD Radeon RX / Pro, Intel Arc (WebGPU architecture xe-hpg / xe2-hpg). */
const DISCRETE_GPU = /nvidia|geforce|\brtx\b|\bgtx\b|quadro|radeon\s*(\(tm\)\s*)?(rx|pro)\b|\barc\b|\bxe2?-hpg\b/i;
/** AMD APUs whose names look discrete ("Radeon RX Vega 11 Graphics", "Radeon Graphics"): integrated. */
const APU_GPU = /radeon\s*(\(tm\)\s*)?(rx\s*)?vega\s*\d+\s*graphics|radeon\s*(\(tm\)\s*)?graphics/i;

let gpuNameProbe = null;

/** The GPU name: the WebGPU adapter info when navigator.gpu exists (and names more than a vendor), else the WebGL
 *  renderer of the cached probe. */
function gpuName() {
  gpuNameProbe ??= (async () => {
    let name = '';
    const gpuApi = typeof navigator === 'undefined' ? undefined : navigator.gpu;
    if (gpuApi) {
      try {
        const adapter = await gpuApi.requestAdapter({ powerPreference: 'high-performance' });
        const info = adapter?.info ?? {};
        name = [info.vendor, info.architecture, info.device, info.description].filter((v) => v).join(' ');
      } catch {
        name = '';
      }
    }
    // A vendor alone (Chrome hides the device name) cannot tell an AMD APU from a Radeon RX: ask WebGL too.
    if (!name || /^\s*(amd|ati|intel|apple|unknown)?\s*\S*\s*$/i.test(name) && !DISCRETE_GPU.test(name)) {
      const gl = webglRenderer();
      if (gl) name = name ? `${name} | ${gl}` : gl;
    }
    return name;
  })();
  return gpuNameProbe;
}

/**
 * The device class that picks a WebGL2 tier graph: `{ tier: 'phone-low'|'phone'|'integrated'|'discrete', reason, gpu,
 * memoryGb, cores, mobile }`. Phones and tablets (mobile UA, iOS / iPadOS touch) are 'phone-low' with
 * navigator.deviceMemory <= 3, hardwareConcurrency <= 4 or an old mobile GPU (Mali-T / G5x, Adreno 3xx-5xx, PowerVR),
 * else 'phone'; desktops are 'discrete' when the GPU names NVIDIA / GeForce / RTX / GTX / Quadro, AMD Radeon RX / Pro or
 * Intel Arc, else 'integrated' (Intel UHD / Iris, AMD APU, Apple M-series, unknown). `{ tier }` overrides the answer.
 */
export async function deviceClass(opts = {}) {
  const nav = typeof navigator === 'undefined' ? {} : navigator;
  const mobile = isMobile();
  const memoryGb = typeof nav.deviceMemory === 'number' ? nav.deviceMemory : null;
  const cores = typeof nav.hardwareConcurrency === 'number' ? nav.hardwareConcurrency : null;
  const gpu = await gpuName();
  const facts = { gpu, memoryGb, cores, mobile };
  const tier = opts?.tier;
  if (tier !== undefined && tier !== null) {
    if (!DEVICE_TIERS.includes(tier)) {
      throw raaError('api.invalid_argument', `tier must be one of ${DEVICE_TIERS.join(', ')}, got ${String(tier)}`);
    }
    return { tier, reason: 'override', ...facts };
  }
  if (mobile) {
    if (memoryGb !== null && memoryGb <= 3) return { tier: 'phone-low', reason: `phone with ${memoryGb} GB of memory`, ...facts };
    if (cores !== null && cores <= 4) return { tier: 'phone-low', reason: `phone with ${cores} cores`, ...facts };
    if (OLD_MOBILE_GPU.test(gpu)) return { tier: 'phone-low', reason: `old mobile GPU ${gpu}`, ...facts };
    return { tier: 'phone', reason: 'phone or tablet', ...facts };
  }
  if (DISCRETE_GPU.test(gpu) && !APU_GPU.test(gpu)) return { tier: 'discrete', reason: `discrete GPU ${gpu}`, ...facts };
  return { tier: 'integrated', reason: gpu ? `integrated or unknown GPU ${gpu}` : 'GPU name hidden', ...facts };
}

/** The choice of the last createEngine ({backend, renderPath, reason, gpu}), or null. */
export function lastBackendChoice() {
  return lastChoice;
}

/**
 * The Brotli stream of a WOFF2 font for the `decompressed` field of a `uiCoreCreate` font entry. Needs a loadRaa() that has
 * resolved (the wasm is instantiated by then).
 * @param {Uint8Array} bytes
 * @returns {Uint8Array}
 */
export function uiWoff2Stream(bytes) {
  return glue.uiWoff2Stream(bytes);
}

/**
 * A frame-time quality governor (crate raa-governor): `push(frameMs)` per frame answers the new ladder level or -1. Needs a
 * loadRaa() that has resolved. Types: types/m42-quality-governor.d.ts.
 * @param {import('./types/m42-quality-governor.d.ts').QualityGovernorOptions} options
 */
export function createQualityGovernor(options) {
  return new glue.QualityGovernor(options);
}

/** A freed bake refuses every call (S31): `vg.invalid` naming `bake`. */
function freedError() {
  const error = new Error('bake: the bake was freed');
  error.name = 'RaaError';
  error.code = 'vg.invalid';
  return error;
}

// The wasm class is looked up when the bake is created, not when index.js is imported: the
// load-once test replaces the glue with a stub that has no cluster exports.
function clusterBake(input) {
  const bake = new glue.ClusterBake(input);
  let freed = false;
  const live = () => {
    if (freed) throw freedError();
  };
  return {
    step: (budgetMs) => {
      live();
      return bake.step(budgetMs);
    },
    progress: () => {
      live();
      return bake.progress();
    },
    result: () => {
      live();
      return bake.result();
    },
    free: () => {
      if (freed) return;
      freed = true;
      bake.free();
    },
  };
}
