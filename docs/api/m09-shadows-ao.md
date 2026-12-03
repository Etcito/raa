# RAA API m09: shadows and ambient occlusion

Additions of chain milestone 3 to `@etcito/raa`: soft cascaded sun shadows, horizon-based ambient
occlusion (GTAO) and screen-space contact shadows. Types:
`packages/raa/types/m09-shadows-ao.d.ts` (appended to `index.d.ts` when the package is staged, so
the `Engine` interface merges with its v0 declaration).

Everything in `docs/API.md` (v0), `docs/api/m07-meshes-hdr.md` and `docs/api/m08-sky-ibl.md` stays
valid. Conventions are those of v0: right-handed, Y up, the camera looks down -Z, metres, radians,
front faces counter-clockwise. Colours are scene-referred **linear HDR** RGB triples unless a
field says otherwise. Every failure throws a `RaaError` whose `code` is listed per method; after
`dispose` every method throws `api.disposed`.

## Rendering model

Three rows of the pipeline take part (`S12`), each enabled by default and each feeding the forward
pass through group 1 (`S10`):

| order | name | role | what it does |
|---|---|---|---|
| 20 | `shadow.csm` | pass | Renders a stable 4-cascade sun shadow map before `prepass`. |
| 40 | `ao.gtao` | pass | Computes full-resolution ambient occlusion after `prepass`, before `forward`. |
| 45 | `shadow.contact` | pass | Computes 24-step screen-space contact shadows after `prepass`, before `forward`. |

The forward pass reads the shadow map and comparison sampler, the AO texture and the contact
texture. `setShadows`, `setAo` and `setContactShadows` change the parameters of their pass;
enabling and disabling a feature stays `setPassEnabled('shadow.csm' | 'ao.gtao' |
'shadow.contact', on)` (codes `pipeline.unknown_pass`, `pipeline.required_pass`).

### Disabling with `setPassEnabled`

- `setPassEnabled('shadow.csm', false)`: the shadow resources reset to dummies (no sun shadow),
  so only ambient and image-based lighting remain.
- `setPassEnabled('ao.gtao', false)`: the AO texture resets to 1, so creases receive the full
  ambient light.
- `setPassEnabled('shadow.contact', false)`: the contact texture resets to 1, so small objects
  lose their grounding shadow.

## Shadow settings

### `ShadowSettings`

```ts
interface ShadowSettings {
  softness?: number;                    // > 0 and <= 16, multiplier of the sun angular radius
  distance?: number;                    // metres, > 0
  resolution?: 512 | 1024 | 2048 | 4096;      // texels, edge length of one cascade
  filter?: number;                      // metres, 0..0.5, minimum PCF radius
  split?: number;                       // 0..1, practical split weight
  spread?: boolean;                     // with cover: splits over the visible scene
  mode?: 'csm' | 'vsm';                 // cascades (default) or virtual shadow map
  vsmPages?: 1024 | 2048 | 4096;        // VSM page pool (128 x 128 pages)
  vsmBudget?: number;                   // 16..768, VSM pages rendered per frame
  vsmBias?: number;                     // -2..2, VSM level bias
  mask?: boolean;                       // screen-space sun mask before the forward
  maskScale?: 1 | 2;                    // mask resolution divisor: 1 full, 2 half
  maskPeriod?: 1 | 2 | 4;               // frames between full mask resolves
  vsmMarkPeriod?: 1 | 2 | 4;            // frames between VSM page markings
}
```

The argument of `setShadows`. Every field is optional and merged over the current values. The
algorithm is a **4-cascade stable cascaded shadow map (CSM) with percentage-closer soft shadows
(PCSS)**: the view frustum is split with the practical split scheme (`split`, default 0.875; with `cover` and `spread` the splits run over `[near, min(far, cover distance, 4 x distance)]`), each cascade
renders into one slice of a `Depth32Float` array, and the sampled cascade is snapped to whole
texels in light space so the map does not swim as the camera moves. PCSS widens the penumbra with
occluder distance, never narrower than `filter` metres (and 1.5 texels of the cascade), so the
edge keeps one world softness across cascades (16 blocker + 32 bilinear-comparison PCF samples
in a per-pixel rotated Poisson disk, turned with the camera jitter under TAA, slope bias 2.0, constant bias 2, normal offset
1.5 texels) and a 10% blend band hides the cascade boundary.

| field | unit | default | valid range | meaning |
|---|---|---|---|---|
| `softness` | - | `1` | > 0 and <= 16 | Multiplier of the sun's angular radius used as the PCSS penumbra; 1 matches the real sun (0.0047 rad), larger values widen the soft shadow. |
| `distance` | metres | `60` | > 0 | Distance from the camera to the far cascade split. |
| `resolution` | texels | `2048` | `1024`, `2048` or `4096` | Edge length of one cascade's shadow map. |
| `filter` | metres | `0.015625` | 0 to 0.5 | Minimum PCF radius, the same world size in every cascade (at least 1.5 texels of each). |
| `split` | - | `0.875` | 0 to 1 | Practical split weight (0 uniform, 1 logarithmic). |
| `spread` | - | `true` | boolean | With `cover`: spread the splits over the scene the camera can see instead of `[near, distance]`. |
| `mode` | - | `'csm'` | `'csm'`, `'vsm'` | `vsm`: virtual shadow map (below) instead of the cascades. |
| `vsmPages` | pages | `2048` | `1024`, `2048`, `4096` | VSM physical pool of 128 x 128 Depth32Float pages (2048 = 128 MB). |
| `vsmBudget` | pages | `256` | 16 to 768 | VSM pages rendered per frame at most. |
| `vsmBias` | levels | `0` | -2 to 2 | VSM level bias (negative: finer levels, more pages). |
| `mask` | - | `false` | boolean | Resolve the sun shadow into a screen-space mask before the forward (one texel read per pixel instead of the PCSS kernel). |
| `maskScale` | - | `1` | `1`, `2` | Mask resolution divisor: 1 full, 2 half (depth-aware upsample). |
| `vsmMarkPeriod` | frames | `1` | `1`, `2`, `4` | The VSM page marking pass runs every N frames (the page cache keeps the last requests). |
| `maskPeriod` | frames | `1` | `1`, `2`, `4` | Frames between full mask resolves; in between the mask is reprojected. |

**Virtual shadow map** (`mode: 'vsm'`): 8 clipmap levels of 16384 x 16384 virtual texels around the
camera in sun space (level 0 texel 1/1024 m, doubling per level), paged in 128 x 128 pages. A
compute pass marks, from the prepass depth, the pages each visible pixel needs at the level whose
texel matches its footprint (about one texel per pixel), plus the pages its filter reaches, at
that level and at the filter level two levels coarser; the
request set is read back asynchronously and the CPU allocates pool pages (free list, then least
recently requested), renders the missing pages through up to 3 windows of 16 x 16 pages per frame
(the cascade layers; both the lit and the virtualized-geometry casters, scissored to the pages)
and copies them into the pool layers of the same array, with the page tables. Pages are cached
while the sun and the casters stay still; a moved caster re-renders only the pages under its
light-space footprint, a new sun direction or scene depth range drops them all. Until a page is
resident the pixel uses the finest resident coarser level, else a scene-wide coarse map in
cascade layer 3 (also used by the sun shafts and planar reflections). Same PCSS kernel as the
cascades with page translation through the 2 x 2 page block around the kernel (read once per
pixel), minimum radius 1.5 texels (the `filter` floor is not used); a penumbra wider than 16
texels is filtered at the filter level (same world radius, 16x fewer texels, no 48-texel cap).

**Screen-space sun mask** (`mask: true`, owned pass `shadow.csm#mask`, order 46 between `shadow.contact`
and `forward`): the sun shadow (CSM or VSM, the exact kernel of the in-forward path) is resolved once per
visible pixel from the prepass depth and normal into a mask texture; the forward then reads one texel
instead of running the PCSS kernel. The mask replaces the lighting's group-1 binding 8 (the contact
texture) by a texture holding (contact shadow, sun visibility, view depth, 2) per pixel, so the contact
shadows are carried by the same texel. A fragment whose view depth equals the stored one takes the
stored visibility; any other fragment (blended OIT fragments, foliage, MSAA edge samples of another
surface) keeps the in-forward kernel. `maskScale` 2 resolves at half resolution (one texel per 2 x 2
pixels, depth-aware 2 x 2 upsample to full resolution; a pixel with no matching neighbour is resolved
itself). `maskPeriod` P resolves every P-th frame: the frames in between reproject the last resolved
visibility through its stored view-projection and resolve only the pixels that moved on their own
(motion vector differs from the camera's), were disoccluded or find no matching depth in the history; a
moved sun resolves at once. Both cut the pass cost; every option is a node param of `pass.shadow.csm`.

A wrong type, a non-finite number or a value outside its range throws `shadow.invalid` naming the
field.

### `setShadows`

`engine.setShadows(settings: ShadowSettings): void`

Validates `settings` and merges it over the current values (omitted fields keep their current
value). A refusal changes nothing. Codes: `shadow.invalid` (a field is out of range, non-finite or
of the wrong type; the message names the field), `api.invalid_argument` (the argument is not an
object), `api.feature_missing` (no shadow feature is installed).

## Ambient occlusion

### `AoSettings`

```ts
interface AoSettings {
  radius?: number;     // metres, > 0 and <= 10
  intensity?: number;  // [0, 1]
  power?: number;      // > 0 and <= 8
  slices?: number;     // whole number, 1..8 (GTAO)
  steps?: number;      // whole number, 1..16 (GTAO)
  algorithm?: 'gtao' | 'cortao';        // default 'gtao'
  cortaoSamples?: number;               // whole number, 1..32 (CORTAO)
}
```

The argument of `setAo`. Every field is optional and merged over the current values. The
algorithm is **full-resolution ground-truth ambient occlusion (GTAO)**: 4 slices x 8 steps per
side over the depth buffer, followed by **2 separable 7-tap depth-aware denoise passes** that
smooth the raw signal without bleeding across depth edges.

| field | unit | default | valid range | meaning |
|---|---|---|---|---|
| `radius` | metres | `0.8` | > 0 and <= 10 | World-space sampling radius. |
| `intensity` | - | `0.6` | `[0, 1]` | Strength of the AO darkening: 0 leaves the ambient light unchanged, 1 applies it fully. |
| `power` | - | `1.0` | > 0 and <= 8 | Exponent shaping the AO falloff. |
| `slices` | directions | `4` | whole, 1..8 | Sampling effort: slice directions per pixel. |
| `steps` | samples | `8` | whole, 1..16 | Sampling effort: horizon samples per side of a slice. |
| `algorithm` | - | `'gtao'` | `'gtao'`, `'cortao'` | The technique (see below). |
| `cortaoSamples` | samples | `16` | whole, 1..32 | CORTAO only: occluder samples per pixel. |

`slices` and `steps` are the AO quality: the pass costs about `slices x steps` samples per pixel,
so `2 x 4` is about a quarter of the default and noisier (the denoise passes smooth part of it).
They are stored apart from the look (`radius`, `intensity`, `power`), so a quality choice and a
look set later never overwrite each other.

A wrong type, a non-finite number or a value outside its range throws `ao.invalid` naming the
field. A non-string `algorithm` throws `api.invalid_argument`.

`algorithm: 'cortao'` replaces GTAO and its denoise with
[CORTAO](https://github.com/theagentd/CORTAO) (Circular Occluder Ray-Traced AO, MIT, Daniel
Isheden), ported in `crates/raa-cortao`: a prepass packs linear depth and the normal into a
mipped `r32uint` texture, the main pass traces 16 rays per pixel against circular occluders
(`cortaoSamples` of them), and its sparse 13-tap filter follows. `radius`, `intensity` and
`power` keep their meaning (`intensity: 1, power: 1` is CORTAO's physical result); `slices` and
`steps` are ignored. The AO textures, the lighting slot, `indirectDiffuse` and the pixel-scale
upsample are the same. The upstream filter is a prefilter meant to precede temporal
antialiasing, and the noise changes every frame, as GTAO's does. No bent normal is produced.

### `setAo`

`engine.setAo(settings: AoSettings): void`

Validates `settings` and merges it over the current values. A refusal changes nothing. Codes:
`ao.invalid` (a field is out of range, non-finite or of the wrong type; the message names the
field), `api.invalid_argument` (the argument is not an object), `api.feature_missing` (no ambient
occlusion feature is installed).

## Contact shadows

### `ContactShadowSettings`

```ts
interface ContactShadowSettings {
  distance?: number;   // metres, > 0 and <= 5
  thickness?: number;  // metres, > 0 and <= 1
  intensity?: number;  // [0, 1]
}
```

The argument of `setContactShadows`. Every field is optional and merged over the current values.
The algorithm is **24-step screen-space contact shadows**: a ray is marched in screen space from
each fragment towards the sun against the depth buffer, and a hit within `thickness` darkens the
fragment; this grounds small objects and sharpens the shadow at contact where the cascaded shadow
map is too coarse.

| field | unit | default | valid range | meaning |
|---|---|---|---|---|
| `distance` | metres | `0.35` | > 0 and <= 5 | Maximum screen-space ray-march distance. |
| `thickness` | metres | `0.05` | > 0 and <= 1 | Assumed occluder thickness. |
| `intensity` | - | `1` | `[0, 1]` | Strength of the contact darkening. |

A wrong type, a non-finite number or a value outside its range throws `shadow.invalid` naming the
field.

### `setContactShadows`

`engine.setContactShadows(settings: ContactShadowSettings): void`

Validates `settings` and merges it over the current values. A refusal changes nothing. Codes:
`shadow.invalid` (a field is out of range, non-finite or of the wrong type; the message names the
field), `api.invalid_argument` (the argument is not an object), `api.feature_missing` (no contact
shadow feature is installed).

## Refusals

| code | thrown by | when |
|---|---|---|
| `shadow.invalid` | `setShadows`, `setContactShadows` | A `ShadowSettings` or `ContactShadowSettings` field is out of range, non-finite or of the wrong type; the message names the field. |
| `ao.invalid` | `setAo` | An `AoSettings` field is out of range, non-finite or of the wrong type; the message names the field. |
| `api.invalid_argument` | `setShadows`, `setAo`, `setContactShadows` | The argument is not an object. |
| `api.feature_missing` | `setShadows`, `setAo`, `setContactShadows` | The shadow, ambient occlusion or contact shadow feature is not installed in this engine. |
| `api.disposed` | all | Any method after `dispose`. |

## Example

```js
const engine = await raa.createEngine(canvas, { msaa: 4, toneMapper: 'agx' });
engine.setShadows({ softness: 2, distance: 80, resolution: 4096 });
engine.setAo({ radius: 1.0, intensity: 0.9, power: 1.5 });
engine.setContactShadows({ distance: 0.5, thickness: 0.08, intensity: 1 });
console.log(engine.passes().map((p) => p.name));
engine.setPassEnabled('ao.gtao', false); // keep the sun shadows, drop the ambient occlusion
```
