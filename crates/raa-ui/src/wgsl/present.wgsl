
@group(0) @binding(0) var tex: texture_2d<f32>;

struct PresentOut { @builtin(position) pos: vec4f }

@vertex
fn vs_present(@builtin(vertex_index) vi: u32) -> PresentOut {
  var xy = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  var o: PresentOut;
  o.pos = vec4f(xy[vi], 0.0, 1.0);
  return o;
}

fn encode_srgb(c: vec3f) -> vec3f {
  return select(1.055 * pow(c, vec3f(1.0 / 2.4)) - 0.055, c * 12.92, c <= vec3f(0.0031308));
}

// Linear premultiplied rgba16float -> un-premultiply -> sRGB -> re-premultiply.
@fragment
fn fs_present(i: PresentOut) -> @location(0) vec4f {
  let c = textureLoad(tex, vec2i(floor(i.pos.xy)), 0);
  let a = clamp(c.a, 0.0, 1.0);
  if (a <= 0.0) { return vec4f(0.0); }
  let rgb = encode_srgb(clamp(c.rgb / a, vec3f(0.0), vec3f(1.0)));
  return vec4f(rgb * a, a);
}
