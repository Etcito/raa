# UI stream contract (version 1)

The pure-data interface between the UI core (uaa, Rust/wasm) and the raa UI brick (`raa-ui`).
Source of truth for the numbers: `crates/raa-ui-stream/src/lib.rs` (module `layout`), which also holds the
writer, the validators and the tests. The shader side is uaa's `ITEM_WGSL` / `TEXT_WGSL`
(`uaa/src/render/webgpu/shaders.ts`), whose `Instance` and `TextInstance` structs these records are, word for word.

Conventions: little-endian 32-bit words; an f32 field is stored as its bit pattern in a u32 buffer. Colours are
linear light, straight alpha (the shaders premultiply). Lengths are css px unless a field says target px.
Target px = css px x pixel ratio, rounded as `round(size * ratio)`.

## Flows

1. Resource stream (rare): per asset, and the MSDF atlas. Never sent per frame.
2. Frame command buffer (every frame): one fixed-capacity region, rewritten in place.

### Asset block (magic `UIA1`)
Header of 16 words (`asset::*`): magic, version, handle, hash lo/hi, then the length in words of seven sections
that follow in this order: `segs` (f32, 4 per segment), `cells` (u32), `windings` (i32), `gridHeaders`
(16 u32 each), `itemHeaders` (4 u32: grid, first paint, part count, effect), `paints` (96 f32 each), `effects`
(48 f32 each). Everything inside is asset-local (grid index, paint index, effect index, absolute offsets inside the
asset's own `cells`/`windings`). The consumer concatenates assets into its GPU pools and remembers each handle's
`AssetBases`; `rebase_instance` adds them to an instance's words 0..2. A block is immutable: a changed asset is a new
hash and a new block; the old handle is released explicitly. `AssetView::parse` checks every reference.
The field meanings (paint kinds, stops, effect records, shape-grid header) are the header comments of
`uaa/src/render/webgpu/upload.ts`, kept in step by the parity tests (uaa core crate, step 2).

### Atlas
MSDF pages are `ATLAS_SIZE` (1024) square rgba8unorm, 48 px em, range 16 px. The stream sends dirty rects:
`AtlasRect` (page, x, y, w, h) followed by `w*h*4` tightly packed bytes. A new page is implied by the first rect
that names it (pages are numbered from 0, densely).

### Frame buffer (magic `UIF1`)
`FrameLayout {max_batches, max_instances, max_glyphs, max_paints}` fixes the section offsets, so the producer
allocates once (a growth is a new layout, announced out of band and rare) and `FrameWriter` only writes:

| section | record | words |
|---|---|---|
| header | viewport css w/h, pixel ratio, counts, section offsets, total, flags | 16 |
| batches | kind (0 items, 1 text), atlas page, first, count, scissor x y w h (target px) | 8 |
| instances | item quad (160 B), asset handle at word 36 | 40 |
| glyphs | glyph quad (144 B): quad, uv, fill, outline, shadow, paint xf, outline width, px range, pass, paint, opacity | 36 |
| paints | frame paint records (gradient text fills), glyph paint word = `FRAME_PAINT_BIT | n` | 96 |

Draw order is batch order; a batch is one draw of `count` instances from `first` in one scissor. An item batch uses
the asset pipeline over the pooled buffers, a text batch uses the text pipeline and its page's bind group. Consecutive
compatible batches are merged by the writer. The consumer uploads only the used prefix of each section.

### Opacity, transform, clip
The producer (UI core) resolves widget transforms, opacity multiplication and clips: an instance carries the
inverse command transform and the final opacity; the clip is the batch scissor (axis aligned, in target px).
Rotated clips are not part of v1.

## Versioning
`VERSION` is in both magics' headers. A consumer refuses a higher version (`StreamError::Version`) and accepts all
lower ones it still knows. A layout change (record size, field move) bumps it; adding a flag bit in `H_FLAGS` does
not. Unknown flags must be zero.

## Allocation
`FrameWriter` borrows the caller's slice and writes records in place; slots are zeroed on hand-out; no heap use. The
producer reuses one `Vec<u32>`/wasm memory region per `FrameLayout`; JS sees it as a `Uint32Array` view and calls
`submit` with no copy (step 3).

## Option widgets (document version 4) in the UI core API
The `toggle`, `stepper`, `slider` and `keycapture` widgets of a version 4 `uaa.ui-doc` (format: uaa README, "UI document
format") are lowered by `raa-ui-core` into the existing records (asset plates with their states, slot text runs, a
progress-style clipped fill): nothing in this stream contract, the brick or the WGSL changes. A stepper's arrows are slot
runs of the `label` slot; at an end without `wrap` their opacity word is the command opacity times 0.35.
The value lives in the host; the widgets only report (bindings in `crates/raa-js/src/api/m41_ui_core.rs`):
- `uiCoreEvents()` adds `{kind: 'change', screen, widget, action, value, code?}` (toggle 0/1, stepper option index, slider
  value snapped to `min + k * step`, keycapture 0 with the captured `code`) and `{kind: 'capture', screen, widget, action,
  on}` (a keycapture starts or stops waiting for a key). The host applies `value` with `uiCoreBind` / `uiCoreSet`.
- Left/right on a focused toggle, stepper or slider change its value instead of moving the focus; up/down navigate.
- `uiCoreInput('capture', code)` hands the next key to the capturing keycapture (`change` then `capture` off); `''` or a
  `back` input cancels (`capture` off, no `back`). While capturing, nav, activate and pointer presses are swallowed.
- `uiCoreCapturing()`: the capturing widget id or undefined. Typings: `packages/raa/types/m40-ui.d.ts`.
