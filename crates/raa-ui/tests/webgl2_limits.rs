//! The UI brick builds and draws on a device holding exactly WebGL2's downlevel limits (no storage
//! buffers, 2048 texture rows): it switches to its texture-backed mode, every pipeline and bind
//! group validates and two frames (the second one incremental) encode without a validation error.
#![cfg(not(target_arch = "wasm32"))]

use raa_core::testing::{block_on, skip, software_gpu};
use raa_ui::{DataMode, UiBrick};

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
fn ui_brick_draws_with_webgl2_downlevel_limits() {
    let name = "ui_brick_draws_with_webgl2_downlevel_limits";
    let Some(gpu) = software_gpu() else {
        skip(name, "software_gpu returned None");
        return;
    };
    let limits = wgpu::Limits::downlevel_webgl2_defaults();
    let request = gpu.adapter().request_device(&wgpu::DeviceDescriptor {
        label: Some("raa-ui webgl2 limits"),
        required_limits: limits.clone(),
        ..Default::default()
    });
    let (device, queue) = match block_on(request) {
        Ok(pair) => pair,
        Err(e) => {
            skip(name, &format!("webgl2 limits refused: {e}"));
            return;
        }
    };
    assert_eq!(device.limits().max_storage_buffers_per_shader_stage, 0);
    let golden: serde_json::Value =
        serde_json::from_str(include_str!("stream_basic.json")).unwrap();
    let frames: Vec<Vec<u32>> = golden["frames"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| words(f.as_str().unwrap()))
        .collect();
    let size = (1280, 800);
    let errors = device.push_error_scope(wgpu::ErrorFilter::Validation);
    for format in [
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    ] {
        let mut ui = UiBrick::new(&device, &queue, format);
        assert_eq!(ui.data_mode(), DataMode::Texture);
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
        // An image widget's texture with its mips, as the image path creates it.
        ui.image_texture(0, 64, 32, 3);
        for level in 0..3u32 {
            let (w, h) = ((64u32 >> level).max(1), (32u32 >> level).max(1));
            ui.image_level(0, level, &vec![128u8; (w * h * 4) as usize])
                .expect("image level");
        }
        let output = device.create_texture(&wgpu::TextureDescriptor {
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
        for frame in frames.iter().cycle().take(frames.len().max(2)) {
            ui.submit_frame(frame).expect("frame");
            let mut encoder = device.create_command_encoder(&Default::default());
            ui.encode(&mut encoder, &view, size);
            queue.submit([encoder.finish()]);
        }
        let stats = ui.stats();
        assert_eq!(
            stats.frames_drawn as usize,
            frames.len().max(2),
            "{format:?}"
        );
        assert!(stats.draws > 0, "{format:?}: no batch drawn");
        assert_eq!(stats.data_overflows, 0, "{format:?}");
    }
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("device poll");
    let error = block_on(errors.pop());
    assert!(error.is_none(), "GPU validation error: {error:?}");
}

/// Draws the golden frame 0 with `device` into an `Rgba8Unorm` output and reads it back.
fn draw_frame0(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    size: (u32, u32),
) -> (DataMode, Vec<u8>) {
    let golden: serde_json::Value =
        serde_json::from_str(include_str!("stream_basic.json")).unwrap();
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let mut ui = UiBrick::new(device, queue, format);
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
        // A deterministic MSDF-ish pattern so text coverage varies.
        let bytes: Vec<u8> = (0..rect[3] * rect[4] * 4)
            .map(|i| (i * 37 % 256) as u8)
            .collect();
        ui.atlas_rect(&rect, &bytes).expect("atlas rect");
    }
    ui.submit_frame(&words(golden["frames"][0].as_str().unwrap()))
        .expect("frame");
    let output = device.create_texture(&wgpu::TextureDescriptor {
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
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(size.0 * size.1 * 4),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let view = output.create_view(&Default::default());
    let mut encoder = device.create_command_encoder(&Default::default());
    // An opaque grey under the overlay, as a presented frame would be.
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: None,
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: &view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color {
                    r: 0.2,
                    g: 0.2,
                    b: 0.2,
                    a: 1.0,
                }),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    ui.encode(&mut encoder, &view, size);
    encoder.copy_texture_to_buffer(
        output.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buf,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(size.0 * 4),
                rows_per_image: Some(size.1),
            },
        },
        output.size(),
    );
    queue.submit([encoder.finish()]);
    buf.slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.expect("map"));
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("device poll");
    let pixels = buf.slice(..).get_mapped_range().expect("mapped").to_vec();
    (ui.data_mode(), pixels)
}

/// The texture-backed mode draws what the storage mode draws (the accessors read the same words):
/// the 8-bit sRGB intermediate target allows small quantisation differences only.
#[test]
fn texture_mode_draws_what_storage_mode_draws() {
    let name = "texture_mode_draws_what_storage_mode_draws";
    let Some(gpu) = software_gpu() else {
        skip(name, "software_gpu returned None");
        return;
    };
    let request = gpu.adapter().request_device(&wgpu::DeviceDescriptor {
        label: Some("raa-ui webgl2 limits"),
        required_limits: wgpu::Limits::downlevel_webgl2_defaults(),
        ..Default::default()
    });
    let (device, queue) = match block_on(request) {
        Ok(pair) => pair,
        Err(e) => {
            skip(name, &format!("webgl2 limits refused: {e}"));
            return;
        }
    };
    let size = (1280, 800);
    let (storage_mode, storage) = draw_frame0(gpu.device(), gpu.queue(), size);
    let (texture_mode, texture) = draw_frame0(&device, &queue, size);
    assert_eq!(storage_mode, DataMode::Storage);
    assert_eq!(texture_mode, DataMode::Texture);
    let background = [51u8, 51, 51, 255];
    let drawn = storage
        .chunks_exact(4)
        .filter(|p| p.iter().zip(background).any(|(a, b)| a.abs_diff(b) > 2))
        .count();
    assert!(drawn > 1000, "the frame drew only {drawn} pixels");
    let (mut sum, mut far) = (0u64, 0usize);
    for (a, b) in storage.chunks_exact(4).zip(texture.chunks_exact(4)) {
        let d = a
            .iter()
            .zip(b)
            .map(|(x, y)| x.abs_diff(*y))
            .max()
            .unwrap_or(0);
        sum += u64::from(d);
        if d > 8 {
            far += 1;
        }
    }
    let n = storage.len() / 4;
    let mean = sum as f64 / n as f64;
    eprintln!("{name}: {drawn} drawn pixels, mean max-channel diff {mean:.4}, {far} pixels > 8");
    assert!(mean < 0.5, "mean difference {mean}");
    assert!(
        far * 1000 < drawn,
        "{far} of {drawn} drawn pixels differ by more than 8"
    );
}
