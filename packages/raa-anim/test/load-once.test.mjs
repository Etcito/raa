import assert from 'node:assert/strict';
import { copyFile, mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import test from 'node:test';

test('overlapping callers share animation initialization and can retry a failure', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'raa-anim-load-once-'));
  try {
    await mkdir(join(dir, 'pkg'));
    await copyFile(new URL('../index.js', import.meta.url), join(dir, 'index.js'));
    await writeFile(join(dir, 'pkg', 'raa_anim_js.js'), `
      export let runs = 0;
      let instance = 0;
      export default async function init() {
        const attempt = ++runs;
        await new Promise(resolve => setTimeout(resolve, 10));
        if (attempt === 1) throw new Error('module unavailable');
        instance = attempt;
      }
      export const brickInfo = () => ({ instance });
      export const loadRig = () => ({ instance });
      export const loadClip = rig => ({ instance: rig.instance });
      export const sampleClip = clip => {
        if (clip.instance !== instance) throw new Error('stale clip');
        return instance;
      };
      export const clipRetargetScale = () => 1;
      export const selftest = () => null;
      export const loadGraph = () => null;
      export const ik = {};
      export class JiggleWorld {}
    `);
    const { loadRaaAnim } = await import(pathToFileURL(join(dir, 'index.js')));
    const glue = await import(pathToFileURL(join(dir, 'pkg', 'raa_anim_js.js')));
    const bytes = new Uint8Array();
    const failed = await Promise.allSettled([loadRaaAnim(bytes), loadRaaAnim(bytes)]);
    assert.deepEqual(failed.map(result => result.status), ['rejected', 'rejected']);
    assert.equal(glue.runs, 1);

    const first = loadRaaAnim(bytes);
    const second = loadRaaAnim(bytes);
    const api = await first;
    const clip = api.loadClip(api.loadRig(''), '');
    await second;
    await loadRaaAnim(bytes);
    assert.equal(glue.runs, 2);
    assert.equal(api.sampleClip(clip, 0), 2);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});
