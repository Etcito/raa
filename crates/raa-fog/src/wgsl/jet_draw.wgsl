// Depth-clipped raymarch of the directional flame jet. The simulation lives in
// a local frame (+z along the nozzle); this shader rotates the view ray into
// that frame, so the volume stays connected to the weapon whatever its aim.
struct JetControls {
    origin:vec4f,   // xyz origin, w strength
    forward:vec4f,  // xyz unit direction, w length
    right:vec4f,    // xyz unit cross axis, w half width
    up:vec4f,       // xyz unit cross axis, w seed
    clock:vec4f,    // x dt, y time, z reset, w opacity
    world_up:vec4f, // xyz world up in the local frame, w unused
}
@group(1) @binding(0) var<uniform> jet: JetControls;
@group(1) @binding(1) var atlas: texture_3d<f32>;
@group(1) @binding(2) var filt: sampler;
@group(1) @binding(3) var scene_depth: texture_depth_2d;

const extent=vec3f(48,48,80);
const atlas_size=vec3f(96,48,80);
const bank=vec3f(48,0,0);

fn hash31(p:vec3f)->f32 { return fract(sin(dot(p,vec3f(127.1,311.7,74.7)))*43758.5453); }

fn world(uv:vec2f,z:f32)->vec3f {
    let v=raa_frame.inv_proj*vec4f(uv*vec2f(2,-2)+vec2f(-1,1),z,1);
    return (raa_frame.inv_view*vec4f(v.xyz/v.w,1)).xyz;
}

// RGB emission per metre, alpha extinction per metre. Fuel defines the
// luminous reaction sheet; heat colours it from orange edges to a hot core.
fn medium(cell:vec3f,time:f32,seed:f32)->vec4f {
    if(any(cell<vec3f(0))||any(cell>extent)){return vec4f(0);}
    let q=clamp(cell,vec3f(0.5),extent-0.5);
    let heat=textureSampleLevel(atlas,filt,q/atlas_size,0).w;
    let mass=textureSampleLevel(atlas,filt,(q+bank)/atlas_size,0);
    let soot=mass.x;
    let fuel=mass.z;
    let noise=hash31(floor(q*0.65)+vec3f(seed,time*3.1,time*1.7));
    if(max(fuel,soot)<0.002){return vec4f(0);}
    let fold=(noise-0.5)*0.16+(hash31(floor(q*1.7)+vec3f(time*2.3,seed,time*1.1))-0.5)*0.10;
    let front=fuel+fold;
    let lit=smoothstep(0.02,0.14,heat);
    let mantle=smoothstep(0.03,0.10,front)*(1.0-smoothstep(0.16,0.42,front))*lit;
    let core=smoothstep(0.20,0.50,front)*smoothstep(0.18,0.62,heat);
    let reaction=(1.15*mantle+1.75*core)*sqrt(clamp(fuel*2.0,0.0,1.0));
    let fire_sigma=reaction*0.42;
    let swirl=noise*0.55+hash31(floor(q*0.9)+vec3f(time*0.7,seed,0))*0.45;
    let smoke_sigma=soot*0.36*smoothstep(0.24,0.74,swirl);
    // Cool combustion products stay orange; only the narrow core reaches the
    // yellow-white heat of fresh fuel.
    let orange=mix(vec3f(2.9,0.055,0.004),vec3f(5.1,0.42,0.012),smoothstep(0.06,0.34,front));
    let core_glow=mix(vec3f(5.9,1.15,0.03),vec3f(6.8,4.9,1.65),smoothstep(0.35,0.88,heat+fold));
    let glow=mix(orange,core_glow,core);
    let soot_color=mix(vec3f(0.018,0.020,0.024),vec3f(0.19,0.185,0.18),0.45+0.55*swirl)+
                   vec3f(0.95,0.075,0.012)*clamp(heat*1.3,0.0,1.0);
    return vec4f(fire_sigma*glow+smoke_sigma*soot_color,fire_sigma+smoke_sigma);
}

@fragment fn fs_main(@builtin(position) pixel:vec4f)->@location(0) vec4f {
    let uv=pixel.xy/vec2f(textureDimensions(scene_depth));
    let depth=textureLoad(scene_depth,vec2i(pixel.xy),0);
    // A zero scene depth is clear sky in this pass: integrate the volume to the far plane
    // instead of dropping the plume on every sky pixel.
    let hit_depth=select(min(depth,0.99999),0.99999,depth<=0.0);
    let ray_origin=world(uv,0);
    let displacement=world(uv,hit_depth)-ray_origin;
    let max_ray=length(displacement);
    if(!(max_ray>1e-6)){return vec4f(0);}
    let ray_dir=displacement/max_ray;

    let origin=jet.origin.xyz;
    let rel=ray_origin-origin;
    let lo=vec3f(dot(rel,jet.right.xyz),dot(rel,jet.up.xyz),dot(rel,jet.forward.xyz));
    let ld=vec3f(dot(ray_dir,jet.right.xyz),dot(ray_dir,jet.up.xyz),dot(ray_dir,jet.forward.xyz));
    let half_width=max(jet.right.w,0.02);
    let length=max(jet.forward.w,0.05);
    let low=vec3f(-half_width,-half_width,0.0);
    let high=vec3f(half_width,half_width,length);
    let parallel=abs(ld)<vec3f(1e-8);
    let reciprocal=1.0/select(ld,vec3f(1),parallel);
    let a=(low-lo)*reciprocal;
    let b=(high-lo)*reciprocal;
    let near=select(min(a,b),vec3f(0),parallel);
    let far=select(max(a,b),vec3f(max_ray),parallel);
    let enter=max(max(near.x,near.y),max(near.z,0.0));
    let leave=min(min(far.x,far.y),min(far.z,max_ray));
    if(!(leave>enter)){return vec4f(0);}

    let time=jet.clock.y;
    let seed=jet.up.w;
    let display=jet.clock.w;
    let phase=0.12+0.76*fract(52.9829189*fract(dot(floor(pixel.xy),vec2f(0.06711056,0.00583715))));
    let span=leave-enter;
    let count=u32(clamp(ceil(span/0.05),1.0,96.0));
    let ds=span/f32(count);
    var light=vec3f(0);var trans=1.0;
    for(var k=0u;k<count;k++){
        let t=enter+(f32(k)+phase)*ds;
        let p=ray_origin+ray_dir*t;
        let l=vec3f(dot(p-origin,jet.right.xyz),dot(p-origin,jet.up.xyz),dot(p-origin,jet.forward.xyz));
        let cell=vec3f((l.x/half_width*0.5+0.5)*48.0,
                       (l.y/half_width*0.5+0.5)*48.0,
                       (l.z/length)*80.0);
        // Alpha is the visible taper, separate from the fuel feed: a released
        // stream stops injecting while its existing gas fades without a pop.
        let summed=medium(cell,time,seed)*display;
        if(summed.w>1e-6){
            let opacity=1.0-exp(-summed.w*ds);
            light+=trans*opacity*summed.rgb/summed.w;
            trans*=1.0-opacity;
            if(trans<0.012){break;}
        }
    }
    return vec4f(light,1.0-trans);
}
