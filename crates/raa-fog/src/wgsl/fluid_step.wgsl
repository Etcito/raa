// Slab zero stores planar velocity (xz) and density in w. Each subsequent 24-slice
// block holds one local 32x48x24 flame. Its right bank stores density and pressure.
struct Controls { sources: array<vec4f,5>, clock: vec4f }
@group(0) @binding(0) var<uniform> control: Controls;
@group(0) @binding(1) var previous: texture_3d<f32>;
@group(0) @binding(2) var linear_sampler: sampler;
@group(0) @binding(3) var updated: texture_storage_3d<rgba16float, write>;

fn read_field(cell: vec3f, extent: vec3f, offset: vec3f) -> vec4f {
    let safe = clamp(cell, vec3f(0), extent - 1);
    return textureSampleLevel(previous, linear_sampler, (offset + safe + 0.5) / vec3f(64,64,97), 0);
}
@compute @workgroup_size(4,4,4)
fn step(@builtin(global_invocation_id) id: vec3u) {
    if (id.z >= 97u || id.y >= 64u || id.x >= 64u) { return; }
    let dt = control.clock.x;
    let time = control.clock.y;
    if (id.z == 0u) {
        if (control.sources[0].w == 0) { return; }
        if((u32(control.clock.z)&1u)!=0u){ textureStore(updated,vec3i(id),vec4f(0)); return; }
        let p = vec3f(id);
        let size = vec3f(64,64,1);
        let v = textureLoad(previous, vec3i(id),0);
        let a = read_field(p - vec3f(v.xy * dt,0),size,vec3f(0));
        let xy = (p.xy - vec2f(32)) / 32;
        let jet = exp(-dot(xy,xy)*72.0);
        // Two counter-rotating vortices carry the injection away from the vent.
        var force = vec2f(1.9,0.7);
        for (var i = 0; i < 2; i++) {
            let sign = f32(i)*2-1;
            let delta = xy - vec2f(0.16 + 0.08*sin(time*0.5),sign*0.22);
            force += vec2f(-delta.y,delta.x)*sign*27*exp(-dot(delta,delta)*4);
        }
        let here=vec3i(id); let ex=vec3i(1,0,0); let ey=vec3i(0,1,0);
        let hi=vec3i(63,63,0);
        let l=textureLoad(previous,clamp(here-ex,vec3i(0),hi),0);
        let r=textureLoad(previous,clamp(here+ex,vec3i(0),hi),0);
        let b=textureLoad(previous,clamp(here-ey,vec3i(0),hi),0);
        let u=textureLoad(previous,clamp(here+ey,vec3i(0),hi),0);
        let div=(r.x-l.x+u.y-b.y)*0.5;
        let pressure=(r.z+l.z+b.z+u.z-div)*0.25;
        let drift = (a.xy + dt * force - vec2f(r.z-l.z,u.z-b.z)*0.5) / (1+dt*0.55);
        let rim = smoothstep(0.0,0.13,1-max(abs(xy.x),abs(xy.y)));
        let d = min(2.0,a.w*exp(-dt*0.26)+jet*dt*2.1*control.sources[0].w)*rim;
        textureStore(updated,vec3i(id),vec4f(drift,pressure,d));
        return;
    }
    if (id.x >= 32u || id.y >= 48u) { return; }
    let slot = (id.z-1u)/24u + 1u;
    if (control.sources[slot].w <= 0) { return; }
    if((u32(control.clock.z)&(1u<<slot))!=0u){
        textureStore(updated,vec3i(id),vec4f(0));
        textureStore(updated,vec3i(id)+vec3i(32,0,0),vec4f(0)); return;
    }
    let extent = vec3f(32,48,24);
    let offset = vec3f(0,0,f32((slot-1u)*24u + 1u));
    let scalar = offset + vec3f(32,0,0);
    let p = vec3f(id)-offset;
    let v = textureLoad(previous,vec3i(id),0).xyz;
    let back = p-v*dt;
    let field = read_field(back,extent,offset);
    let mass = read_field(back,extent,scalar);
    let local = (p+0.5)/extent;
    let t = time + f32(slot)*1.9;
    // Three warm zones at pelvis, rib cage and shoulders leave air between the limbs.
    let centre = vec2f(0.5+0.045*sin(t*3.3+local.y*11),0.5+0.04*cos(2.7*t+local.y*9));
    let radial = (local.xz-centre)*vec2f(1,0.86);
    let rib = vec2f(abs(radial.x)-0.175,radial.y);
    let spine = exp(-dot(radial,radial)*170)*exp(-pow(abs(local.y-0.34)*3.6,2));
    let arms = exp(-dot(rib,rib)*210)*exp(-pow(abs(local.y-0.57)*11,2));
    let leg = vec2f(abs(radial.x)-0.095,radial.y);
    let legs=exp(-dot(leg,leg)*285)*exp(-pow(abs(local.y-0.17)*6,2));
    let flicker=0.72+0.28*sin(t*7.1+radial.x*39+local.y*16)*cos(radial.y*32-t*3.5);
    let burn = (spine*0.55+arms+legs*0.65)*control.sources[slot].w*flicker;
    let heat = min(2.1,field.w*exp(-dt*1.9)+dt*burn*5.3);
    let density = min(2.0,mass.x*exp(-dt*0.95)+dt*burn*3.4);
    let curl = vec3f(sin(local.y*14-t*3.0)+cos(local.z*9+t),0,
                     cos(local.y*12-t*2.3)+sin(local.x*12+t));
    let ex=vec3i(1,0,0); let ey=vec3i(0,1,0); let ez=vec3i(0,0,1);
    let lo=vec3i(offset); let hi=lo+vec3i(extent)-1; let here=vec3i(id);
    let l=clamp(here-ex,lo,hi); let r=clamp(here+ex,lo,hi);
    let b=clamp(here-ey,lo,hi); let u=clamp(here+ey,lo,hi);
    let n=clamp(here-ez,lo,hi); let f=clamp(here+ez,lo,hi);
    let div = (textureLoad(previous,r,0).x-textureLoad(previous,l,0).x
              +textureLoad(previous,u,0).y-textureLoad(previous,b,0).y
              +textureLoad(previous,f,0).z-textureLoad(previous,n,0).z)*0.5;
    let bank=vec3i(32,0,0);
    let pl=textureLoad(previous,l+bank,0).y; let pr=textureLoad(previous,r+bank,0).y;
    let pb=textureLoad(previous,b+bank,0).y; let pu=textureLoad(previous,u+bank,0).y;
    let pn=textureLoad(previous,n+bank,0).y; let pf=textureLoad(previous,f+bank,0).y;
    let pressure=(pl+pr+pb+pu+pn+pf-div)/6;
    let velocity=(field.xyz + dt*(curl*heat*15 + vec3f(0,heat*39,0)) -
                 vec3f(pr-pl,pu-pb,pf-pn)*0.5)/(1+dt*0.65);
    let edge=clamp(min(min(local.x,1-local.x),min(local.z,1-local.z))*15,0,1)*
             clamp((1-local.y)*13,0,1);
    textureStore(updated,here,vec4f(velocity,heat*edge));
    textureStore(updated,here+bank,vec4f(density*edge,pressure,0,0));
}
