# raa-cortao

The core of CORTAO (Circular Occluder Ray-Traced Ambient Occlusion) for RAA: the WGSL port,
the CPU parameter derivation and the occluder lookup table. `raa-gtao` runs it as
`algorithm: "cortao"` of the `ao.gtao` passes. The crate has no `wgpu` dependency, so all of
its tests are CPU tests: `cargo test -p raa-cortao`.

## Source and license

Derived from the [CORTAO Reference Implementation](https://github.com/theagentd/CORTAO)
v1.0.3 by Daniel Isheden, commit `420b168`, MIT License, Copyright (c) 2026 Daniel Isheden.
The notice is in `LICENSE-CORTAO` and must stay with copies of this crate. The rest of RAA
keeps its own license.

| upstream | here |
|---|---|
| `src/shaders/CORTAOBase.h` | `src/wgsl/common.wgsl`, `src/rules.rs` |
| `src/shaders/CORTAOPrepass.h` | `src/wgsl/prepass.wgsl` |
| `src/shaders/CORTAOMainPass.h` | `src/wgsl/main.wgsl` |
| `src/shaders/CORTAOFilterPass.h` | `src/wgsl/filter.wgsl` |
| `src/CORTAOParameters.h` | `src/params.rs` |
| `utils/generators/OccluderLookupTableGenerator.py` | `src/lut.rs` |

## Configuration ported

16 rays; the 24x24x16 `r16uint` occluder table (upstream's recommendation for 16 rays), which
`tests/core.rs` checks byte for byte against the shipped file (by hash); 10 packed normal
bits; 32-bit floats; occlusion output only; perspective and orthographic; filter with
`CORTAO_LARGE_FILTER` and `CORTAO_FILTER_SYMMETRY` (both upstream reference integrations);
16 samples by default (the reference integrations), 1..32; the default tuning of
`CORTAOConfigurationParameters`, of which only the radius is exposed. Upstream uses no
subgroup operation, so there is one code path and it needs core WebGPU only.

## Deviations

WebGPU:

1. Prepass in two dispatches. Upstream writes 8 mips at once; WebGPU guarantees 4 storage
   textures per stage. The second dispatch continues the same per-texel chain from mip 3.
2. Integer textures cannot be sampled: `textureLoad` emulates the nearest, border-0 sample
   (nearest mip, ties up) and the nearest, clamp-to-edge table lookup.
3. The filter's gathers are four loads each, 0 outside the image.
4. The per-sample constants that upstream folds into an unrolled loop (`CORTAO_SAMPLE_COUNT`)
   are computed on the CPU into a uniform table. The sample count is a runtime value, so the
   loop is not unrolled by definition. This may cost performance next to the native shaders.
5. `countOneBits` and the 32-bit ray mask are core WGSL.

Guards where upstream's result is undefined (no change elsewhere):

6. Frisvad basis and normal encode guard their pole at z = -1; decode clamps the square root
   argument; the table coordinate scale is finite at the pole (the mask still discards it).
7. The loaded normal is normalised (upstream requires unit input); a zero normal faces the
   viewer.
8. Empty (sky, off-screen) samples are skipped explicitly. In perspective the radius test
   already rejects them; with an orthographic camera near the surface it does not.
9. `pow(0, power)` is taken as 0.

RAA integration:

10. Sky is `depth >= 1` (RAA's standard-Z clear) rather than upstream's sign test of the depth
    scale, which misreads standard-Z orthographic depth. Sky texels are written as 1;
    upstream leaves them unwritten.
11. The output callback applies `ao.gtao`'s `1 - intensity * (1 - visibility^power)`.
    `intensity = 1, power = 1` is the unmodified result; RAA's default intensity is 0.6.
12. The depth constants come from the matrix terms, not from separate near and far values.
13. Pixels per AO texel above 1 (an RAA option, no upstream equivalent): the main pass traces
    the block's representative pixel against the full-resolution packed data, the filter runs
    on the AO grid guided by those pixels, then RAA's bilinear or depth-aware upsample.
14. The random seed is a hash of the frame index modulo 1024: animated like GTAO's noise and
    reproducible. The raw AO and the filtered `r32float` are not quantised to 8 bits.

Kept as upstream, although it looks odd: in the orthographic path the mip bias does not
include the radius.

## Not ported

Bent normals (both variants and their table), 8 and 32 rays, the un-tabled per-ray loop, the
5-tap filter, 16-bit arithmetic and the Shader Model 6.7 workarounds. No temporal filter: the
upstream filter is a prefilter that expects one downstream.
