//! The ABI on the host: only the paths that need no host pointer (a wasm module has 32-bit pointers; the full
//! round trip through `ae_alloc` runs in node, `test/abi.test.mjs`).
use raa_anim_brick::abi::*;

#[test]
fn abi_roundtrip() {
    assert_eq!(ae_abi(), 1);
    assert_eq!(ae_max_bones(), 1024);
    // An empty document is refused with a message, and unknown ids are refused, never trapped.
    assert!(ae_model_new(0, 0) < 0);
    assert!(ae_error_len() > 0);
    assert!(ae_instance_new(7) < 0);
    assert_eq!(ae_skin_ptr(3), 0);
    assert_eq!(ae_bone_index(1, 0, 0), -1);
    assert_eq!(ae_clip_scale(5, 0), -1.0);
    assert!(ae_state_len(9) < 0);
    assert!(ae_state_save(9, 0, 0) < 0);
    assert!(ae_state_load(9, 0, 0) < 0);
    ae_instance_free(9);
}
