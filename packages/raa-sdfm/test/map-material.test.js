import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { mapMaterial, mapGraphLibrary, mapLibraryMaterial } from '../src/map-material.js';
import { canonicalJson, sha256Hex } from '../src/canonical.js';
import { SdfmError } from '../src/errors.js';

// Fixtures: MamaMaterial objects whose body, helpers and constants come from a MAMA 864ebc3 compile.
// compiled-basic: a constant-only output node. compiled-unmappable: noise -> mix_color, three helpers plus MAMA's base
// and noise WGSL, 22 binding-7 words; tests derive the refused variants from it.
const fixture = (name) => JSON.parse(readFileSync(new URL(`./fixtures/${name}.json`, import.meta.url), 'utf8'));

/** A copy of `m` with one helper's WGSL (or the body) replaced, and its key left as is. */
function withHelper(m, wgsl) {
  return { ...m, helpers: [...m.helpers, { id: 'injected', wgsl }] };
}

function expectUnmappable(m, token) {
  assert.throws(() => mapMaterial(m), (e) => {
    assert.ok(e instanceof SdfmError);
    assert.equal(e.code, 'sdfm.material_unmappable');
    assert.ok(e.message.startsWith('sdfm.material_unmappable: '));
    assert.ok(e.message.includes(`'${m.name}'`), `message names the material: ${e.message}`);
    assert.ok(e.message.includes(token), `message names ${token}: ${e.message}`);
    return true;
  });
}

test('fixture keys are the sha256 of canonicalJson({ body, helpers, constants, fields })', async () => {
  for (const name of ['compiled-basic', 'compiled-unmappable']) {
    const m = fixture(name);
    const { body, helpers, constants, fields } = m;
    assert.equal(m.key, await sha256Hex(canonicalJson({ body, helpers, constants, fields })));
  }
});

test('basic material maps onto material_main with an opaque desc', () => {
  const m = fixture('compiled-basic');
  const r = mapMaterial(m);
  assert.equal(r.functionName, 'sdfm.' + m.key.slice(0, 16));
  assert.deepEqual(r.desc, { function: r.functionName, blend: 'opaque' });
  assert.ok(r.wgsl.includes('fn material_main(in: MaterialInput) -> MaterialOutput {'));
  assert.ok(r.wgsl.includes('var out = raa_default_output(in);'));
  assert.ok(!/\bMaterialFull\b/.test(r.wgsl), 'MaterialFull is renamed');
  assert.match(r.wgsl, /struct SdfmMaterialFull \{ base_color: vec3<f32>, metallic: f32, roughness: f32, emissive: vec3<f32>, height: f32 \}/);
  assert.ok(!('params' in r), 'S11 user functions take no params');
});

test('functionName is stable and depends only on the key', () => {
  const m = fixture('compiled-unmappable');
  const a = mapMaterial(m);
  const b = mapMaterial(fixture('compiled-unmappable'));
  assert.equal(a.functionName, b.functionName);
  assert.equal(a.wgsl, b.wgsl);
  assert.equal(a.functionName, 'sdfm.914aaa9f632122e9');
  assert.equal(mapMaterial({ ...m, name: 'renamed' }).functionName, a.functionName);
  assert.equal(mapMaterial({ ...m, name: 'renamed' }).wgsl, a.wgsl);
  assert.notEqual(mapMaterial(fixture('compiled-basic')).functionName, a.functionName);
});

test('binding-7 reads become indices of an inlined SDFM_K', () => {
  const m = fixture('compiled-unmappable');
  const r = mapMaterial(m);
  assert.ok(m.body.includes('bitcast<f32>(extra_words[b + 3u])'), 'the fixture reads binding 7');
  assert.ok(r.wgsl.includes(`const SDFM_K = array<u32, ${m.constants.length}>(${m.constants.map((w) => `${w}u`).join(', ')});`));
  assert.ok(!r.wgsl.includes('extra_words'));
  assert.ok(r.wgsl.includes('var sc = bitcast<f32>(SDFM_K[3u]);'), 'float reads keep bitcast<f32>');
  assert.ok(r.wgsl.includes('let tri = SDFM_K[6u] == 1u;'), 'u32 reads stay u32');
  assert.ok(r.wgsl.includes('mat_pat_noise(qj, P, SDFM_K[5u], SDFM_K[4u])'));
  // the same rewrite applies inside helpers
  const h = mapMaterial(withHelper(m, 'fn sdfm_probe(b: u32) -> f32 { return bitcast<f32>(extra_words[b + 21u]); }'));
  assert.ok(h.wgsl.includes('return bitcast<f32>(SDFM_K[21u]);'));
});

test('helpers are inlined in order', () => {
  const m = fixture('compiled-unmappable');
  const r = mapMaterial(m);
  let at = -1;
  for (const h of m.helpers) {
    const i = r.wgsl.indexOf(`// MAMA helper ${h.id}\n`);
    assert.ok(i > at, `helper ${h.id} inlined after the previous one`);
    at = i;
  }
  for (const fn of ['fn mat_blend(', 'fn mat_tri_weights(', 'fn mat_pat_noise(', 'fn fbm3(', 'fn pcg_hash(']) {
    assert.ok(r.wgsl.includes(fn), fn);
  }
  assert.ok(at < r.wgsl.indexOf('fn sdfm_graph('));
});

test('fields with a MaterialOutput counterpart are copied, the others dropped', () => {
  const r = mapMaterial(fixture('compiled-basic'));
  assert.deepEqual(r.dropped, ['height']);
  for (const f of ['base_color', 'metallic', 'roughness', 'emissive']) assert.ok(r.wgsl.includes(`  out.${f} = m.${f};`), f);
  assert.ok(!r.wgsl.includes('out.height'));
});

test('a constant read past the constants block is refused', () => {
  const m = fixture('compiled-basic');
  expectUnmappable({ ...m, constants: m.constants.slice(0, 5) }, 'extra_words[b + 5u]');
});

test('a binding-7 read that is not a graph constant is refused', () => {
  const m = fixture('compiled-basic');
  expectUnmappable(withHelper(m, 'fn sdfm_probe(i: u32) -> u32 { return extra_words[i]; }'), 'extra_words');
});

for (const [token, wgsl] of [
  ['@group', '@group(3) @binding(0) var<private> sdfm_x: f32;'],
  ['@binding', 'var<private> @binding(0) sdfm_x: f32;'],
  ['@vertex', '@vertex fn sdfm_vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }'],
  ['@fragment', '@fragment fn sdfm_fs() {}'],
  ['@compute', '@compute @workgroup_size(1) fn sdfm_cs() {}'],
  ['var<storage', 'var<storage, read> sdfm_x: array<f32>;'],
  ['var<uniform', 'var<uniform> sdfm_x: vec4<f32>;'],
  ['var<workgroup', 'var<workgroup> sdfm_x: f32;'],
  ['enable', 'enable f16;'],
  ['override', 'override sdfm_x: f32 = 1.0;'],
]) {
  test(`forbidden token ${token} is refused`, () => {
    expectUnmappable(withHelper(fixture('compiled-basic'), wgsl), `'${token}'`);
  });
}

test('forbidden words inside comments are not tokens', () => {
  const r = mapMaterial(withHelper(fixture('compiled-basic'), '// enable override @group var<storage\n/* @vertex /* nested */ */\n'));
  assert.ok(r.wgsl.includes('// enable override'));
});

test('a raa_ identifier in MAMA text is refused', () => {
  const m = fixture('compiled-basic');
  expectUnmappable(withHelper(m, 'fn raa_hash3(p: vec3<f32>) -> f32 { return 0.0; }'), 'raa_hash3');
  expectUnmappable({ ...m, body: m.body.replace('mat_clamp01(', 'raa_luma(vec3f(') }, 'raa_luma');
});

test('more than 65536 bytes is refused', () => {
  const big = `const SDFM_PAD: f32 = 0.0;\n${'// pad\n'.repeat(10000)}`;
  expectUnmappable(withHelper(fixture('compiled-basic'), big), '65536');
});

test('malformed MamaMaterial inputs are refused', () => {
  const m = fixture('compiled-basic');
  expectUnmappable({ ...m, key: 'abc' }, "'key'");
  expectUnmappable({ ...m, body: '  return vec3f(0.0);\n' }, "'body'");
  expectUnmappable({ ...m, constants: [1.5] }, "'constants'");
  expectUnmappable({ ...m, fields: [...m.fields, 'sparkle'] }, "'sparkle'");
  assert.throws(() => mapMaterial(null), { code: 'sdfm.material_unmappable' });
});

test('mapMaterial: options.maskTexture reads the masks from the texture at the mesh uv (its id is the data word)', () => {
  const m = fixture('compiled-unmappable');
  const plain = mapMaterial(m), masked = mapMaterial(m, { maskTexture: 5 });
  assert.equal(plain.words, undefined);
  assert.notEqual(masked.functionName, plain.functionName);
  assert.deepEqual([Array.from(masked.words), masked.maskWord], [[5], 0]);
  assert.ok(masked.wgsl.includes('sdfm_texture_masks(raa_material_word(raa_material_data_base(in.record)), in.uv)'));
  assert.ok(masked.wgsl.includes('fn sdfm_texture_masks(id: u32, uv: vec2<f32>) -> SdfmMatMasks {'));
  assert.ok(plain.wgsl.includes('SdfmMatMasks(0.5, 1.0, 1.0, 0.0, 1.0));'), 'without a texture: the neutral masks');
  assert.throws(() => mapMaterial(m, { maskTexture: 1.5 }), SdfmError);
});

test('mapMaterial: options.dataConstants shares one function per graph shape (constants and mask id are data words)', () => {
  const m = fixture('compiled-unmappable');
  // Same graph, other constants (another colour): one function text, two data blocks.
  const other = { ...m, key: 'f'.repeat(64), constants: m.constants.map((w, i) => (i === 0 ? (w ^ 0x00010000) >>> 0 : w)) };
  const a = mapMaterial(m, { dataConstants: true }), b = mapMaterial(other, { dataConstants: true });
  assert.equal(a.functionName, b.functionName);
  assert.equal(a.wgsl, b.wgsl);
  assert.match(a.functionName, /^sdfm\.w[0-9a-f]{16}$/);
  assert.ok(!a.wgsl.includes('SDFM_K'), 'no inlined constants');
  assert.ok(a.wgsl.includes('raa_material_word('), 'constants read as material data words');
  assert.deepEqual(Array.from(a.words), [...m.constants, 0], 'the constants, then the mask word (0 = neutral)');
  assert.equal(a.maskWord, m.constants.length);
  assert.notDeepEqual(Array.from(a.words), Array.from(b.words));
  assert.equal(a.desc.function, a.functionName);
  // A graph that reads no mask: the mask word is never read, a mask texture changes only the data.
  const masked = mapMaterial(m, { dataConstants: true, maskTexture: 0 });
  assert.equal(masked.wgsl, a.wgsl);
  assert.equal(masked.words[masked.maskWord], 1, 'texture id 0 is stored as 1');
  assert.ok(!a.wgsl.includes('sdfm_word_masks'));
  // A graph that reads a mask: the same text with or without a texture; the word selects it (0 = neutral fallback).
  const worn = { ...m, body: m.body.replace(/return\s+MaterialFull\s*\(/, 'let worn = mk.cavity;\n  return MaterialFull(') };
  const bare = mapMaterial(worn, { dataConstants: true }), textured = mapMaterial(worn, { dataConstants: true, maskTexture: 7 });
  assert.equal(bare.wgsl, textured.wgsl);
  assert.equal(bare.functionName, textured.functionName);
  assert.deepEqual([bare.words[bare.maskWord], textured.words[textured.maskWord]], [0, 8]);
  assert.ok(bare.wgsl.includes(`sdfm_word_masks(raa_material_word(raa_material_data_base(in.record) + ${m.constants.length}u), in.uv)`));
  assert.ok(bare.wgsl.includes('fn sdfm_texture_masks(id: u32, uv: vec2<f32>)'));
  // Without the option nothing changes: inlined constants, no words.
  assert.equal(mapMaterial(m).words, undefined);
});

test('mapMaterial dataConstants keeps the inlined form refusals: a read past the constants, a helper reading binding 7', () => {
  const m = fixture('compiled-unmappable');
  assert.throws(() => mapMaterial({ ...m, body: `let bad = extra_words[b + ${m.constants.length}u];\n${m.body}` }, { dataConstants: true }), /reads past/);
  assert.throws(() => mapMaterial(withHelper(m, 'fn texel(i: u32) -> u32 { return extra_words[i]; }'), { dataConstants: true }), /extra_words/);
  const dynamic = mapMaterial({ ...m, body: `let i = b + 1u;\n  let w = extra_words[i];\n  ${m.body}` }, { dataConstants: true });
  assert.ok(dynamic.wgsl.includes('let w = sdfm_word(i);'), 'a dynamic read is a material data read');
});

test('mapGraphLibrary: one function for several graph shapes; a library material reads [graph, mask, constants]', () => {
  const noise = fixture('compiled-unmappable'), basic = fixture('compiled-basic');
  const other = { ...noise, key: 'e'.repeat(64), constants: noise.constants.map((w, i) => (i === 0 ? (w ^ 1) >>> 0 : w)) };
  const { libraries, refused } = mapGraphLibrary([noise, basic, other, noise]);
  assert.deepEqual(refused, []);
  assert.equal(libraries.length, 1);
  const [lib] = libraries;
  assert.equal(lib.shapes.length, 2, 'two shapes: the noise one (twice, two colours) and the constant one');
  assert.match(lib.functionName, /^sdfm\.l[0-9a-f]{16}$/);
  assert.ok(lib.wgsl.includes('switch raa_material_word(base)'));
  assert.ok(lib.wgsl.includes('fn sdfm_graph_0(') && lib.wgsl.includes('fn sdfm_graph_1('));
  // Helpers once each, whatever the number of shapes using them.
  for (const h of noise.helpers) assert.equal(lib.wgsl.split(`// MAMA helper ${h.id}\n`).length, 2, h.id);
  const a = mapLibraryMaterial(libraries, noise), b = mapLibraryMaterial(libraries, other, { maskTexture: 4 }), c = mapLibraryMaterial(libraries, basic);
  assert.equal(a.functionName, lib.functionName);
  assert.equal(b.desc.function, lib.functionName);
  assert.equal(c.wgsl, lib.wgsl);
  const shapeOf = (m) => mapMaterial(m, { dataConstants: true }).functionName;
  assert.deepEqual([a.graph, c.graph], [lib.shapes.indexOf(shapeOf(noise)), lib.shapes.indexOf(shapeOf(basic))]);
  assert.deepEqual(Array.from(a.words), [a.graph, 0, ...noise.constants]);
  assert.deepEqual([b.words[0], b.words[b.maskWord]], [a.graph, 5]);
  // Same library text whatever the order or repeats of the representatives.
  assert.equal(mapGraphLibrary([basic, other]).libraries[0].wgsl, lib.wgsl);
  // A shape outside the libraries maps on its own.
  const outside = { ...basic, key: 'd'.repeat(64), body: basic.body.replace(/return\s+MaterialFull\s*\(/, 'let unused = 1.0;\n  return MaterialFull(') };
  assert.match(mapLibraryMaterial(libraries, outside).functionName, /^sdfm\.w/);
});

test('mapGraphLibrary refuses a shape reading the player colour and one whose helper differs from another shape\'s', () => {
  const noise = fixture('compiled-unmappable'), basic = fixture('compiled-basic');
  const tint = { ...basic, name: 'tinted', key: 'c'.repeat(64), body: basic.body.replace(/return\s+MaterialFull\s*\(/, 'let tint = mat_instance_tint;\n  return MaterialFull('), helpers: [...basic.helpers, { id: 'tint', wgsl: 'var<private> mat_instance_tint: vec3<f32>;' }] };
  const h = noise.helpers[0];
  const clash = { ...basic, name: 'clashing', key: 'b'.repeat(64), helpers: [...basic.helpers, { id: h.id, wgsl: `${h.wgsl}\nfn extra_helper() {}` }] };
  const { libraries, refused } = mapGraphLibrary([noise, tint, clash]);
  assert.equal(libraries[0].shapes.length, 1);
  assert.equal(refused.length, 2);
  assert.match(refused.find((r) => r.name === 'tinted').reason, /player colour/);
  // Of the two shapes sharing a helper id with different texts, the first in shape order stays, the other is refused.
  assert.match(refused.find((r) => r.name !== 'tinted').reason, new RegExp(`helper '${h.id}' differs`));
});
