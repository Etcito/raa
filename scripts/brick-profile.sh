# Sourced by the build scripts. RAA_PROFILE=release (default) | dev selects the cargo profile of the wasm bricks.
#   BRICK_PROFILE       cargo profile name (wasm-release | wasm-dev), also the target sub directory
#   BRICK_PROFILE_LABEL release | dev, recorded in bricks.json / raa-sizes.json
case "${RAA_PROFILE:-release}" in
  release | wasm-release) BRICK_PROFILE=wasm-release; BRICK_PROFILE_LABEL=release ;;
  dev | wasm-dev) BRICK_PROFILE=wasm-dev; BRICK_PROFILE_LABEL=dev ;;
  *) echo "RAA_PROFILE must be release or dev (got '${RAA_PROFILE}')" >&2; exit 2 ;;
esac
export BRICK_PROFILE BRICK_PROFILE_LABEL
[ "$BRICK_PROFILE_LABEL" = release ] || echo "== RAA_PROFILE=dev: DEVELOPMENT build (opt-level 2, no LTO). Not for publishing or timing." >&2
