// Frame uses the renderer's existing 768-byte uniform (S10 FrameGpu).
struct Frame { vp: mat4x4<f32>, rest: array<vec4<f32>,44> }
@group(0) @binding(0) var<uniform> frame: Frame;
@group(1) @binding(0) var depth: texture_depth_2d;
@group(1) @binding(1) var mask: texture_2d<f32>;
// The overlays draw at the display extent, after the upscale and tone mapping: `display` is the
// colour target in pixels and `scene` the scene-grid scale (scene extent / display extent) at
// which the scene depth is read.
struct View { display: vec2<f32>, scene: vec2<f32> }
@group(1) @binding(2) var<uniform> view: View;
// The unjittered view-projection (FrameGpu @576): a temporally jittered or upscaled scene must
// not move the overlays by a sub-pixel offset every frame.
fn camera() -> mat4x4<f32> {
    return mat4x4<f32>(frame.rest[32],frame.rest[33],frame.rest[34],frame.rest[35]);
}
// The scene depth under display pixel `p` (nearest scene texel).
fn scene_depth(p:vec2<f32>) -> f32 {
    let size=vec2<i32>(textureDimensions(depth));
    let q=clamp(vec2<i32>(p*view.scene),vec2<i32>(0),size-vec2<i32>(1));
    return textureLoad(depth,q,0);
}
// Display pixels per scene texel (1 at native scale).
fn texel() -> f32 {
    return max(1.0/max(min(view.scene.x,view.scene.y),0.0001),1.0);
}
struct In {
    @location(0) p: vec3<f32>, @location(1) q: vec3<f32>,
    @location(2) m0: vec4<f32>, @location(3) m1: vec4<f32>,
    @location(4) m2: vec4<f32>, @location(5) m3: vec4<f32>,
    @location(6) wire: vec4<f32>, @location(7) outline: vec4<f32>,
}
struct Out {
    @builtin(position) p: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) @interpolate(linear) side: f32,
}
fn display(c:vec3<f32>) -> vec3<f32> {
    // sRGB surfaces perform their own output encoding.
    if bitcast<vec4<u32>>(frame.rest[22]).x == 0u {
        return select(c/12.92,pow((c+0.055)/1.055,vec3<f32>(2.4)),c>vec3<f32>(0.04045));
    }
    return c;
}
@vertex fn vs_wire(v:In, @builtin(vertex_index) k:u32) -> Out {
    let world=mat4x4<f32>(v.m0,v.m1,v.m2,v.m3);
    var a=camera()*world*vec4<f32>(v.p,1);
    var b=camera()*world*vec4<f32>(v.q,1);
    // Clip segments to the near plane before the perspective divide.
    if a.z<0 && b.z>=0 {a=mix(a,b,-a.z/(b.z-a.z));}
    if b.z<0 && a.z>=0 {b=mix(b,a,-b.z/(a.z-b.z));}
    var o:Out;
    if a.z<0 || b.z<0 || a.w<=0 || b.w<=0 {
        o.p=vec4<f32>(2,2,2,1);o.color=vec4<f32>(0);o.side=0;return o;
    }
    let size=max(view.display,vec2<f32>(1));
    let delta=(b.xy/b.w-a.xy/a.w)*size;
    let n=vec2<f32>(-delta.y,delta.x)/max(length(delta),0.00001);
    let corners=array<vec2<f32>,6>(vec2<f32>(0,-1),vec2<f32>(1,-1),vec2<f32>(0,1),vec2<f32>(0,1),vec2<f32>(1,-1),vec2<f32>(1,1));
    let c=corners[k];
    var p=mix(a,b,c.x);
    p=vec4<f32>(p.xy+n*c.y*2.5/size*p.w,p.zw);
    var color=vec3<f32>(0.05,0.06,0.08);
    if v.wire.w>1.5 {
        color=select(vec3<f32>(0.65,0.72,0.82),color,dot(v.wire.rgb,vec3<f32>(0.2126,0.7152,0.0722))>0.5);
    }
    o.p=p;o.color=vec4<f32>(display(color),1);o.side=c.y*1.25;return o;
}
fn visible(p:vec4<f32>) -> bool {
    let z=scene_depth(p.xy);
    // A slope-scaled tolerance handles quantisation on steep surfaces; a coarser scene grid
    // (reduced render scale) reads the depth up to half a scene texel away.
    let t=texel();
    return p.z <= z + clamp((0.5+t)*(abs(dpdx(p.z))+abs(dpdy(p.z))),0.000002,0.00005*t);
}
@fragment fn fs_wire(v:Out) -> @location(0) vec4<f32> {
    if !visible(v.p) {discard;}
    let alpha=1.0-smoothstep(0.55,1.25,abs(v.side));
    return vec4<f32>(v.color.rgb,alpha);
}
struct MaskIn {
    @location(0) p:vec3<f32>,
    @location(2) m0:vec4<f32>,@location(3) m1:vec4<f32>,
    @location(4) m2:vec4<f32>,@location(5) m3:vec4<f32>,
    @location(6) wire:vec4<f32>, @location(7) outline:vec4<f32>,
}
fn geometry(v:MaskIn, color:vec4<f32>) -> Out {
    var o:Out;
    o.p=camera()*mat4x4<f32>(v.m0,v.m1,v.m2,v.m3)*vec4<f32>(v.p,1);
    o.color=color;o.side=0;return o;
}
@vertex fn vs_mask(v:MaskIn) -> Out {return geometry(v,v.outline);}
@vertex fn vs_only(v:MaskIn) -> Out {return geometry(v,vec4<f32>(v.wire.rgb,1));}
fn surface_visible(p:vec4<f32>) -> bool {
    // The surface rasterised again at the display extent and without jitter lies up to half a
    // scene texel (plus the jitter) off the depth sample: the tolerance follows its slope.
    let slope=abs(dpdx(p.z))+abs(dpdy(p.z));
    return p.z <= scene_depth(p.xy)+0.000002+(0.5+texel())*slope;
}
@fragment fn fs_only(v:Out) -> @location(0) vec4<f32> {
    if !surface_visible(v.p) {discard;}
    // Match tonemap's display background exactly, without its surface transform.
    return v.color;
}
@fragment fn fs_mask(v:Out) -> @location(0) vec4<f32> {
    if !surface_visible(v.p) {discard;}
    return v.color;
}
@vertex fn vs_full(@builtin(vertex_index) i:u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32((i<<1u)&2u)*2-1,f32(i&2u)*2-1,0,1);
}
@fragment fn fs_outline(@builtin(position) p:vec4<f32>) -> @location(0) vec4<f32> {
    let coord=vec2<i32>(p.xy);
    if textureLoad(mask,coord,0).a>0 {discard;}
    let size=vec2<i32>(textureDimensions(mask));
    var coverage=0.0;
    var color=vec3<f32>(0);
    for(var y=-3;y<=3;y++) {for(var x=-3;x<=3;x++) {
        let q=coord+vec2<i32>(x,y);
        if any(q<vec2<i32>(0)) || any(q>=size) {continue;}
        let c=textureLoad(mask,q,0);
        let a=c.a*(1-smoothstep(2.0,3.0,length(vec2<f32>(f32(x),f32(y)))));
        if a>coverage {coverage=a;color=c.rgb;}
    }}
    return vec4<f32>(display(color),coverage);
}
