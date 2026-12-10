// deviceClass(): the tier rules that pick a WebGL2 tier graph (S52), with a stubbed navigator and WebGL probe.
import assert from 'node:assert/strict';
import { copyFile, mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import test from 'node:test';

const here = dirname(fileURLToPath(import.meta.url));
let dir;
let loads = 0;

test.before(async () => {
  dir = await mkdtemp(join(tmpdir(), 'raa-device-class-'));
  await mkdir(join(dir, 'pkg'));
  await copyFile(join(here, '..', 'index.js'), join(dir, 'index.js'));
  await copyFile(join(here, '..', 'sky-weather.js'), join(dir, 'sky-weather.js'));
  await writeFile(join(dir, 'pkg', 'raa_js.js'), `
    export default async function init() {}
    export class Engine {}
    export const created = [];
    export function webgl2GraphOptions(doc) {
      if (doc.bad) throw new Error('graph.invalid: bad graph');
      return { msaa: 1, atlasSize: 2048, shadowSize: 1024 };
    }
    export class BaselineEngine {
      static async create(canvas, options) {
        const e = new BaselineEngine();
        e.options = options;
        e.graphs = [];
        created.push(e);
        return e;
      }
      setRenderGraph(doc) {
        this.graphs.push(doc);
        return doc.bad ? { ok: false, issues: [{ code: 'graph.bad', message: 'bad' }] } : { ok: true, issues: [] };
      }
      renderGraphActive() { return this.graphs.length > 0 && !this.graphs.at(-1).bad; }
    }
  `);
});
test.after(async () => {
  await rm(dir, { recursive: true, force: true });
});

const saved = { navigator: Object.getOwnPropertyDescriptor(globalThis, 'navigator'), offscreen: globalThis.OffscreenCanvas };

/** deviceClass of a fresh module (the GPU name is cached per module) on this navigator and WebGL renderer. */
async function classify(nav, { webgl = '', opts } = {}) {
  Object.defineProperty(globalThis, 'navigator', { value: nav, configurable: true, writable: true });
  globalThis.OffscreenCanvas = class {
    getContext() {
      if (!webgl) return null;
      return {
        RENDERER: 1,
        getExtension: (name) => (name === 'WEBGL_debug_renderer_info' ? { UNMASKED_RENDERER_WEBGL: 2 } : { loseContext() {} }),
        getParameter: (p) => (p === 2 ? webgl : 'WebKit WebGL'),
      };
    }
  };
  try {
    const raa = await import(`${pathToFileURL(join(dir, 'index.js'))}?n=${loads++}`);
    return await raa.deviceClass(opts);
  } finally {
    if (saved.navigator) Object.defineProperty(globalThis, 'navigator', saved.navigator);
    else delete globalThis.navigator;
    globalThis.OffscreenCanvas = saved.offscreen;
  }
}

const gpuOf = (vendor, architecture = '', device = '', description = '') => ({
  requestAdapter: async () => ({ info: { vendor, architecture, device, description } }),
});
const ANDROID = 'Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 Chrome/131.0 Mobile Safari/537.36';
const WINDOWS = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0 Safari/537.36';
const MAC = 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 Version/18.0 Safari/605.1.15';

test('phones: low memory, few cores or an old mobile GPU are phone-low, others phone', async () => {
  const phone = (extra, webgl) => classify({ userAgent: ANDROID, deviceMemory: 8, hardwareConcurrency: 8, ...extra }, { webgl });
  assert.equal((await phone({ deviceMemory: 3 }, 'Adreno (TM) 740')).tier, 'phone-low');
  assert.equal((await phone({ hardwareConcurrency: 4 }, 'Adreno (TM) 740')).tier, 'phone-low');
  assert.equal((await phone({}, 'Mali-G52 MC2')).tier, 'phone-low');
  assert.equal((await phone({}, 'Mali-T880')).tier, 'phone-low');
  assert.equal((await phone({}, 'Adreno (TM) 506')).tier, 'phone-low');
  assert.equal((await phone({}, 'PowerVR Rogue GE8320')).tier, 'phone-low');
  const modern = await phone({}, 'Adreno (TM) 740');
  assert.equal(modern.tier, 'phone');
  assert.deepEqual([modern.memoryGb, modern.cores, modern.mobile, modern.gpu], [8, 8, true, 'Adreno (TM) 740']);
  assert.equal((await phone({}, 'Mali-G715 Immortalis MC11')).tier, 'phone');
  // iPadOS reports a Mac user agent: touch points make it a tablet (no deviceMemory in Safari).
  const ipad = await classify({ userAgent: MAC, maxTouchPoints: 5, hardwareConcurrency: 8 }, { webgl: 'Apple GPU' });
  assert.deepEqual([ipad.tier, ipad.mobile, ipad.memoryGb], ['phone', true, null]);
});

test('desktops: NVIDIA, Radeon RX / Pro and Intel Arc are discrete, APUs and iGPUs integrated', async () => {
  const desk = (webgl, gpu) => classify({ userAgent: WINDOWS, deviceMemory: 8, hardwareConcurrency: 16, gpu }, { webgl });
  const discrete = [
    'ANGLE (NVIDIA, NVIDIA GeForce RTX 3090 (0x00002204) Direct3D11 vs_5_0 ps_5_0, D3D11)',
    'ANGLE (NVIDIA, Quadro P2000 Direct3D11 vs_5_0 ps_5_0, D3D11)',
    'ANGLE (AMD, AMD Radeon RX 7900 XTX (0x0000744C) Direct3D11 vs_5_0 ps_5_0, D3D11)',
    'ANGLE (AMD, AMD Radeon Pro W6800 Direct3D11 vs_5_0 ps_5_0, D3D11)',
    'ANGLE (Intel, Intel(R) Arc(TM) A770 Graphics Direct3D11 vs_5_0 ps_5_0, D3D11)',
  ];
  for (const name of discrete) assert.equal((await desk(name)).tier, 'discrete', name);
  const integrated = [
    'ANGLE (Intel, Intel(R) UHD Graphics 630 Direct3D11 vs_5_0 ps_5_0, D3D11)',
    'ANGLE (Intel, Intel(R) Iris(R) Xe Graphics Direct3D11 vs_5_0 ps_5_0, D3D11)',
    'ANGLE (AMD, AMD Radeon(TM) Graphics Direct3D11 vs_5_0 ps_5_0, D3D11)',
    'ANGLE (AMD, AMD Radeon(TM) RX Vega 11 Graphics Direct3D11 vs_5_0 ps_5_0, D3D11)',
    'Apple M2',
    '',
  ];
  for (const name of integrated) assert.equal((await desk(name)).tier, 'integrated', name);
  // WebGPU adapter info decides when it names the architecture; a vendor alone asks WebGL too.
  assert.equal((await desk('', gpuOf('nvidia', 'ampere'))).tier, 'discrete');
  assert.equal((await desk('', gpuOf('intel', 'xe-hpg'))).tier, 'discrete');
  assert.equal((await desk('', gpuOf('intel', 'gen-12lp'))).tier, 'integrated');
  const amd = await desk('ANGLE (AMD, AMD Radeon RX 6600 Direct3D11 vs_5_0 ps_5_0, D3D11)', gpuOf('amd', 'rdna-2'));
  assert.equal(amd.tier, 'discrete');
  assert.match(amd.gpu, /^amd rdna-2 \| ANGLE/);
  assert.equal((await desk('ANGLE (AMD, AMD Radeon(TM) Graphics)', gpuOf('amd', 'rdna-2'))).tier, 'integrated');
  // A Mac is a desktop (no touch points).
  assert.equal((await classify({ userAgent: MAC, maxTouchPoints: 0 }, { webgl: 'Apple M3 Pro' })).tier, 'integrated');
});

test('{ tier } overrides the answer and is checked', async () => {
  const nav = { userAgent: WINDOWS, hardwareConcurrency: 16 };
  const forced = await classify(nav, { webgl: 'NVIDIA GeForce RTX 4090', opts: { tier: 'phone-low' } });
  assert.deepEqual([forced.tier, forced.reason, forced.mobile], ['phone-low', 'override', false]);
  await assert.rejects(classify(nav, { opts: { tier: 'laptop' } }), (e) => e.code === 'api.invalid_argument');
});

test('createEngine takes the creation options of a webgl2Graph, explicit baseline options win, then runs it', async () => {
  Object.defineProperty(globalThis, 'navigator', { value: { userAgent: ANDROID }, configurable: true, writable: true });
  globalThis.OffscreenCanvas = class {
    getContext() {
      return { RENDERER: 1, getExtension: () => ({ loseContext() {} }), getParameter: () => 'Adreno (TM) 740' };
    }
  };
  const warn = console.warn;
  const warnings = [];
  console.warn = (m) => warnings.push(m);
  try {
    const raa = await import(`${pathToFileURL(join(dir, 'index.js'))}?n=${loads++}`);
    const { created } = await import(pathToFileURL(join(dir, 'pkg', 'raa_js.js')));
    const module = await raa.loadRaa();
    const graph = { format: 'raa.render-graph', version: 1, target: 'webgl2', name: 'g', nodes: [], links: [] };
    const engine = await module.createEngine({}, { gfx: 'webgl', webgl2Graph: graph, baseline: { shadowSize: 512 } });
    const made = created.at(-1);
    // The graph's options replace the phone defaults (atlas 2048 / msaa 1 also phone values; lightsPerCluster absent).
    assert.equal(made.options.lightsPerCluster, undefined);
    assert.deepEqual([made.options.msaa, made.options.atlasSize, made.options.shadowSize], [1, 2048, 512]);
    assert.deepEqual(made.graphs, [graph]);
    assert.equal(engine.renderGraphActive(), true, 'the facade reaches the baseline engine\'s own method');
    assert.equal(warnings.length, 0);
    // An invalid graph: phone defaults, a warning, and the graph is still handed over (its issues stay readable).
    await module.createEngine({}, { gfx: 'webgl', webgl2Graph: { bad: true } });
    assert.equal(created.at(-1).options.lightsPerCluster, 8);
    assert.equal(created.at(-1).graphs.length, 1);
    assert.equal(warnings.length, 1);
  } finally {
    console.warn = warn;
    if (saved.navigator) Object.defineProperty(globalThis, 'navigator', saved.navigator);
    else delete globalThis.navigator;
    globalThis.OffscreenCanvas = saved.offscreen;
  }
});
