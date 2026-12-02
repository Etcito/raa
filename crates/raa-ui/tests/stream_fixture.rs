//! The TypeScript stream renderer's output (uaa `scripts/parity/stream-fixture.ts`, basic doc at 2x)
//! against the Rust contract and pools: every block parses, every frame parses, every instance's
//! asset is resident and its rebased indices land inside the pooled buffers.
//! Set RAA_UI_FULL_ASSETS=<full-assets.json> (second output of the script) to also check the big blocks.
use raa_ui::Pools;
use raa_ui_stream::{AssetView, FrameView, layout as l, rebase_instance};

fn b64(s: &str) -> Vec<u8> {
    let val = |c: u8| match c {
        b'A'..=b'Z' => c - b'A',
        b'a'..=b'z' => c - b'a' + 26,
        b'0'..=b'9' => c - b'0' + 52,
        b'+' => 62,
        b'/' => 63,
        _ => 255,
    };
    let mut out = Vec::new();
    let mut acc = 0u32;
    let mut bits = 0;
    for c in s.bytes().filter(|c| *c != b'=') {
        acc = (acc << 6) | u32::from(val(c));
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    out
}

fn words(s: &str) -> Vec<u32> {
    b64(s)
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[test]
fn ts_stream_output_is_accepted_and_rebases_inside_the_pools() {
    let golden: serde_json::Value =
        serde_json::from_str(include_str!("stream_basic.json")).unwrap();
    let mut pools = Pools::default();
    let mut counts = std::collections::HashMap::new();
    let full: Option<Vec<String>> = std::env::var("RAA_UI_FULL_ASSETS")
        .ok()
        .map(|p| serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap());
    for (i, a) in golden["assets"].as_array().unwrap().iter().enumerate() {
        let handle = a["handle"].as_u64().unwrap() as u32;
        let block = match (&a["block"], &full) {
            (serde_json::Value::String(s), _) => words(s),
            (_, Some(f)) => words(&f[i]),
            _ => continue,
        };
        let view = AssetView::parse(&block).expect("block parses");
        assert_eq!(view.handle, handle);
        counts.insert(handle, view.counts());
        pools.insert(&block).unwrap();
        let lens: Vec<u64> = a["lens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();
        assert_eq!(lens[0] as usize, view.segs.len());
    }
    assert!(!counts.is_empty(), "at least the small assets are stored");
    // Pool-level invariants of the rebased grids.
    for h in pools.grid_headers.chunks_exact(l::GRID_HEADER_U32) {
        let n = h[l::GRID_COLS] as usize * h[l::GRID_ROWS] as usize + 1;
        let starts = &pools.cells[h[l::GRID_CELL_START_OFF] as usize..][..n];
        assert!(starts.windows(2).all(|w| w[0] <= w[1]));
        assert!(*starts.last().unwrap() as usize <= pools.cells.len());
        let segs =
            &pools.cells[h[l::GRID_CELL_SEGS_OFF] as usize..h[l::GRID_SEG_PART_OFF] as usize];
        assert!(segs.iter().all(|s| (*s as usize) < pools.segs.len() / 4));
    }
    let frames = golden["frames"].as_array().unwrap();
    assert_eq!(
        frames[0], frames[1],
        "an unchanged draw list gives the same frame"
    );
    let frame = words(frames[0].as_str().unwrap());
    let v = FrameView::parse(&frame).expect("frame parses");
    assert_eq!(v.pixel_ratio, 2.0);
    assert!(!v.batches.is_empty() && !v.instances.is_empty() && !v.glyphs.is_empty());
    let pages: Vec<u64> = golden["atlas"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["rect"][0].as_u64().unwrap())
        .collect();
    for g in v.glyphs.chunks_exact(l::GLYPH_U32) {
        assert!(pages.contains(&0) && g[l::G_PASS] <= 2);
    }
    for b in v.batches.chunks_exact(l::BATCH_U32) {
        if b[l::B_KIND] == l::BATCH_TEXT {
            assert!(pages.contains(&u64::from(b[l::B_PAGE])));
        }
    }
    let total_grids = pools.grid_headers.len() / l::GRID_HEADER_U32;
    for inst in v.instances.chunks_exact(l::INSTANCE_U32) {
        let handle = inst[l::I_ASSET];
        let Some(bases) = pools.bases(handle) else {
            assert!(
                full.is_none() || counts.contains_key(&handle),
                "handle {handle} resident when all blocks are known"
            );
            continue;
        };
        let mut i = inst.to_vec();
        rebase_instance(&mut i, bases);
        let (grids, _, paints, effects) = counts[&handle];
        assert!((inst[l::I_GRID] as usize) < grids && (i[l::I_GRID] as usize) < total_grids);
        assert!(inst[l::I_PAINT] as usize + inst[l::I_PARTS] as usize <= paints);
        assert!((inst[l::I_EFFECT] as usize) < effects);
        let quad: Vec<f32> = i[l::I_QUAD..l::I_QUAD + 4]
            .iter()
            .map(|w| f32::from_bits(*w))
            .collect();
        assert!(quad[0] <= quad[2] && quad[1] <= quad[3]);
    }
}
