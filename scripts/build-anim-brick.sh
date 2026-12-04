#!/usr/bin/env bash
# Builds the raw C-ABI animation brick (bricks/anim, crate raa-anim-brick) and stages it:
#   scripts/build-anim-brick.sh [--out <dir>]      default dist/anim-brick -> <dir>/raa-anim.wasm
# The brick is a standalone package (its own workspace; path dependencies on std-only crates), so it needs only
# cargo + rustc with wasm32-unknown-unknown and node (no wasm-bindgen, no wgpu, no network). The ABI check fails on any
# import and on a missing or extra export (the list below is the ABI of the layered evaluator, bricks/anim/src/abi.rs).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_ARG="dist/anim-brick"
while [ $# -gt 0 ]; do
  case "$1" in
    --out) [ $# -ge 2 ] || { echo "usage: build-anim-brick.sh [--out <dir>]" >&2; exit 2; }; OUT_ARG="$2"; shift 2 ;;
    --out=*) OUT_ARG="${1#*=}"; shift ;;
    *) echo "usage: build-anim-brick.sh [--out <dir>]" >&2; exit 2 ;;
  esac
done
NODE="${NODE:-node}"
case "$OUT_ARG" in /*) OUT="$OUT_ARG" ;; dist/anim-brick) OUT="$ROOT/dist/anim-brick" ;; *) OUT="$PWD/$OUT_ARG" ;; esac
if [ -z "${RUSTC:-}" ] && command -v rustc >/dev/null; then RUSTC="$(command -v rustc)"; export RUSTC; fi
source "$ROOT/scripts/brick-profile.sh"
cd "$ROOT/bricks/anim"
TARGET_DIR="$(cargo metadata --no-deps --format-version 1 | "$NODE" -e '
  console.log(JSON.parse(require("fs").readFileSync(0, "utf8")).target_directory);')"
echo "== cargo build --profile $BRICK_PROFILE --target wasm32-unknown-unknown (bricks/anim)"
cargo build --profile "$BRICK_PROFILE" --target wasm32-unknown-unknown
WASM="$TARGET_DIR/wasm32-unknown-unknown/$BRICK_PROFILE/raa_anim_brick.wasm"
[ -f "$WASM" ] || { echo "build-anim-brick.sh: expected wasm not found: $WASM" >&2; exit 1; }
"$NODE" --input-type=module - "$WASM" <<'JS'
import { readFileSync } from 'node:fs';
const expected = new Set(['ae_abi', 'ae_max_bones', 'ae_alloc', 'ae_free', 'ae_error_ptr', 'ae_error_len', 'ae_model_new',
  'ae_model_clip', 'ae_model_profile', 'ae_model_graph', 'ae_instance_new', 'ae_instance_free', 'ae_evaluate',
  'ae_skin_ptr', 'ae_model_matrices_ptr', 'ae_bone_index', 'ae_param_index', 'ae_goal_index', 'ae_clip_scale', 'ae_goal_rotation', 'ae_goal_space', 'ae_goal_axis',
  'ae_state_len', 'ae_state_save', 'ae_state_load']);
const mod = new WebAssembly.Module(readFileSync(process.argv[2]));
let bad = false;
for (const i of WebAssembly.Module.imports(mod)) { console.error(`ABI check: import ${i.module}.${i.name} (${i.kind})`); bad = true; }
const exps = WebAssembly.Module.exports(mod);
const funcs = new Set(exps.filter((e) => e.kind === 'function').map((e) => e.name));
for (const n of funcs) if (!expected.has(n)) { console.error(`ABI check: extra export ${n}`); bad = true; }
for (const n of expected) if (!funcs.has(n)) { console.error(`ABI check: missing export ${n}`); bad = true; }
if (!exps.some((e) => e.kind === 'memory' && e.name === 'memory')) { console.error('ABI check: memory export missing'); bad = true; }
if (bad) process.exit(1);
console.log(`ABI check: ${funcs.size} functions, no import`);
JS
mkdir -p "$OUT"
cp "$WASM" "$OUT/raa-anim.wasm"
echo "$BRICK_PROFILE_LABEL" > "$OUT/raa-anim.profile"
echo "build-anim-brick.sh: ok ($OUT/raa-anim.wasm, profile $BRICK_PROFILE_LABEL)"
