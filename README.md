# RAA: Render Anything Anywhere

RAA is a WebGPU rendering engine written in Rust and compiled to WebAssembly. It loads primitive assets and turns their primitive descriptions into polygons during loading, so asset files can describe geometry without shipping baked meshes.

Status: M6 — public API v0 frozen. Part of the Etcito game stack (GameSaloon, gamesaloon-rollback, Royal Fiesta).

## Crates

- `raa-alloc-count`: counting allocator for test, benchmark, and opted-in demo binaries.
- `raa-bench`: frame preparation and allocation benchmarks.
- `raa-cluster`: CPU cluster-DAG builder for virtualized geometry: packed records, sliced bake and cut.
- `raa-core`: GPU context, resources, and frame graph.
- `raa-csg`: mesh Boolean operations used by asset loading.
- `raa-geom`: mesh data, geometry providers, registry, and analysis.
- `raa-js`: frozen wasm-bindgen `Engine` API.
- `raa-loader`: prims v0 parser, loader registry, asset construction, and Boolean delegation.
- `raa-lit`: lit renderer (prep, buffers, prepass and forward passes).
- `raa-material`: material descriptions and shared shading code.
- `raa-math`: engine vector, quaternion, and matrix types.
- `raa-mesh`: attributed meshes (uv, tangent, colour) validated from JS data.
- `raa-pipeline`: configurable pass pipeline, targets and the HDR chain.
- `raa-prims`: the eight built-in primitive geometry providers.
- `raa-render`: forward renderer and CPU frame preparation.
- `raa-shader`: WGSL composer, material functions and slot providers.
- `raa-tonemap`: exposure, AgX/ACES tone mapping and the final canvas pass.
- `raa-vg`: virtualized geometry: settings (S31), path eligibility and the CPU scene pool (S32).

## Lookdev

- [M2 local lights, frame/motion interfaces and resource reservations](docs/API.md#m2-stable-interfaces-and-extension-reservations)
  extend API v0; the sun still uses `setLight(LightDesc)`.
- [Lights page and managed job commands](docs/gpu-client.md) describe the seven
  on/off presets, metadata selection and ignored capture outputs.
- `scripts/build-lookdev.sh` builds the lookdev page from the packed `@etcito/raa` package.
- `node scripts/lookdev-capture.mjs --milestone m07` captures every scene variant of a milestone on the GPU client.
- `raa-scene`: scene graph, camera, lights, instances, and render list.
- `raa-web`: browser runtime, frame statistics, and JavaScript error conversion.
- `raa-ext-test` (`tests/raa-ext-test`): integration coverage for geometry and render-pass extensions.

## JavaScript package and example

The [`@etcito/raa` package](packages/raa/README.md) exposes the frozen v0 JavaScript API. The basic example in [`examples/basic`](examples/basic/) loads a primitive asset and renders primitive instances using the package.

## Build and check

```sh
scripts/check.sh [--quick]
cargo test --workspace
```

Regenerate a demo (for example, `m3-prims`) and capture it with the GPU client:

```sh
scripts/build-web.sh demos/<name>
node scripts/gpu-capture.mjs <name>
```

Regenerate the package and basic example, then capture the example for M6:

```sh
bash scripts/build-package.sh
node scripts/gpu-capture.mjs example-basic --input examples/basic/gpu-input.json --milestone m6
```

Run a milestone proof with the bundled Node runtime:

```sh
node proofs/mN-*.mjs
```

## Releases

Each release attaches a built npm tarball, with the wasm included, to its GitHub Release. Consumers install it by URL and need no Rust toolchain:

```sh
npm install https://github.com/Etcito/raa/releases/download/v0.1.0/etcito-raa-0.1.0.tgz
```

The asset URL pattern is `https://github.com/Etcito/raa/releases/download/v<version>/etcito-raa-<version>.tgz`. The same release carries `SHA256SUMS`; check the tarball with `sha256sum -c SHA256SUMS`.

To cut a release (maintainers):

1. Bump the versions in `packages/raa/package.json` and `packages/raa-sdfm/package.json`, `VERSION` in `packages/raa/index.js` and `[workspace.package] version` in `Cargo.toml`, then commit.
2. Build locally (releases are compiled on our machines; GitHub runs no workflow): `bash scripts/check.sh`, then `bash scripts/build-package.sh --tag v<version>`. It needs `wasm-bindgen` at the version pinned in `Cargo.lock`, and it refuses a tag that differs from the package version. The outputs are `release/etcito-raa-<version>.tgz`, `release/etcito-raa-sdfm-<version>.tgz` and `release/SHA256SUMS`. Both package versions must match.
3. Tag and push the tag (`git tag -a v<version> && git push origin v<version>`), then create the GitHub Release with the three built files: `gh release create v<version> release/etcito-raa-<version>.tgz release/etcito-raa-sdfm-<version>.tgz release/SHA256SUMS --verify-tag --title v<version> --generate-notes`. Check the tarballs for local paths and secrets before publishing.

## Git hook

Install the repository pre-commit asset check:

```sh
git config core.hooksPath scripts/hooks
```

## Documentation and licence

- [Public API v0](docs/API.md)
- [Architecture notes for contributors](docs/ARCHITECTURE-notes.md)
- Etcito software: [ETCITO LICENSE v1.1](LICENSE). See [Licensing](LICENSING.md) for examples and third-party material.

## Development builds of the Rust/wasm bricks

Development builds: `/root/nmc/tools/brick-build.sh raa [--out <dir>]` (profile `wasm-dev`: opt-level 2, no LTO, incremental; one shared locked cache in `/root/nmc/sandbox-cache/cargo/raa/target`, 40 GB cap for all repos; cold about 2 min, one-crate edit seconds). Release (`--profile release`, RAA_PROFILE=release) only for publishing and timing: a dev brick records `"profile":"dev"` (bricks.json) and the standalone/release paths refuse it. Never set a private `CARGO_TARGET_DIR` and never run a bare `cargo build` in a fresh checkout. Notes: /root/nmc/temp/build-cache/README.md
