//! The UI brick builds and draws on a device with WebGPU's default limits (`software_gpu` holds
//! exactly `wgpu::Limits::default()`): the item layout binds 7 storage buffers in the fragment
//! stage, one below the default 8.
#![cfg(not(target_arch = "wasm32"))]

use raa_core::testing::{block_on, skip, software_gpu};
use raa_ui::UiBrick;

fn words(s: &str) -> Vec<u32> {
    let val = |c: u8| match c {
        b'A'..=b'Z' => c - b'A',
        b'a'..=b'z' => c - b'a' + 26,
        b'0'..=b'9' => c - b'0' + 52,
        b'+' => 62,
        _ => 63,
    };
    let (mut bytes, mut acc, mut bits) = (Vec::new(), 0u32, 0);
    for c in s.bytes().filter(|c| *c != b'=') {
        acc = (acc << 6) | u32::from(val(c));
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            bytes.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[test]
fn ui_brick_fits_the_webgpu_default_limits() {
    let name = "ui_brick_fits_the_webgpu_default_limits";
    let Some(gpu) = software_gpu() else {
        skip(name, "software_gpu returned None");
        return;
    };
    assert_eq!(gpu.limits(), wgpu::Limits::default());
    let golden: serde_json::Value =
        serde_json::from_str(include_str!("stream_basic.json")).unwrap();
    let frame = words(golden["frames"][0].as_str().unwrap());
    let size = (1280, 800);
    let errors = gpu.device().push_error_scope(wgpu::ErrorFilter::Validation);
    // The present shader differs for sRGB and linear surfaces.
    for format in [
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureFormat::Bgra8UnormSrgb,
    ] {
        let mut ui = UiBrick::new(gpu.device(), gpu.queue(), format);
        for asset in golden["assets"].as_array().unwrap() {
            if let Some(block) = asset["block"].as_str() {
                ui.set_asset(&words(block)).expect("asset block");
            }
        }
        for rect in golden["atlas"].as_array().unwrap() {
            let rect: Vec<u32> = rect["rect"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            let bytes = vec![255u8; (rect[3] * rect[4] * 4) as usize];
            ui.atlas_rect(&rect, &bytes).expect("atlas rect");
        }
        ui.submit_frame(&frame).expect("frame");
        let output = gpu.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("ui output"),
            size: wgpu::Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = output.create_view(&Default::default());
        let mut encoder = gpu.device().create_command_encoder(&Default::default());
        ui.encode(&mut encoder, &view, size);
        gpu.queue().submit([encoder.finish()]);
        let stats = ui.stats();
        assert_eq!(stats.frames_drawn, 1, "{format:?}");
        assert!(stats.draws > 0, "{format:?}: no batch drawn");
    }
    gpu.device()
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("device poll");
    let error = block_on(errors.pop());
    assert!(error.is_none(), "GPU validation error: {error:?}");
}
