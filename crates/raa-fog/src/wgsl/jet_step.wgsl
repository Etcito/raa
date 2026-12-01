// A directional gas jet in its own local frame: +z is the nozzle direction,
// x/y are the two cross-stream axes. State lives in x < 48; the matching bank
// at x + 48 stores soot, pressure, fuel and vorticity.
struct JetControls {
    origin:vec4f,   // xyz origin, w strength
    forward:vec4f,  // xyz unit direction, w length
    right:vec4f,    // xyz unit cross axis, w half width
    up:vec4f,       // xyz unit cross axis, w seed
    clock:vec4f,    // x dt, y time, z reset, w unused
    world_up:vec4f, // xyz world up in the local frame, w unused
}
@group(0) @binding(0) var<uniform> jet: JetControls;
@group(0) @binding(1) var previous: texture_3d<f32>;
@group(0) @binding(2) var linear_sampler: sampler;
@group(0) @binding(3) var updated: texture_storage_3d<rgba16float, write>;

const extent=vec3f(48,48,80);
const atlas=vec3f(96,48,80);
const bank=vec3i(48,0,0);

fn read_field(cell: vec3f, offset: vec3f) -> vec4f {
    let safe = clamp(cell, vec3f(0), extent - 1);
    return textureSampleLevel(previous, linear_sampler, (offset + safe + 0.5) / atlas, 0);
}

fn hash11(v:f32)->f32 { return fract(sin(v*127.1)*43758.5453); }
fn hash31(p:vec3f)->f32 { return fract(sin(dot(p,vec3f(127.1,311.7,74.7)))*43758.5453); }

// A moving, incompressible-looking curl field: the visible eddies never sit still.
fn stirred(p:vec3f,t:f32)->vec3f {
    return vec3f(cos(p.y*1.7+t*0.9)-sin(p.z*1.3-t),
                 sin(p.z*1.1+t*0.7)-cos(p.x*1.7+t*0.8),
                 cos(p.x*1.4-t*0.8)-sin(p.y*1.25+t));
}

// Fuel enters at the nozzle in a narrow hot core and widens into a cone.
// The pulses are seeded by the weapon so the same trigger repeats, but they
// advance with the wall clock for nonstatic turbulence.
fn jet_source(pos:vec3f,time:f32,seed:f32)->f32 {
    let rel=pos.xy-vec2f(0.5);
    let r=length(rel)*2.0;
    let z=clamp(pos.z,0.0,1.0);
    // Inject only a short fuel-rich core at the nozzle; the leading edge must
    // advect and burn downstream instead of filling the whole cone at once.
    let radius=mix(0.040,0.16,smoothstep(0.0,0.24,z));
    let radial=exp(-pow(r/max(radius,0.018),3.0));
    let base=smoothstep(0.0,0.012,z);
    let fade=1.0-smoothstep(0.18,0.40,z);
    let pulse=0.68+0.32*sin(time*14.0+seed*7.0+z*13.0+r*9.0);
    let grain=0.66+0.34*sin(dot(pos,vec3f(31,37,53))+time*9.0+seed);
    return radial*base*fade*pulse*grain;
}

@compute @workgroup_size(4,4,4)
fn step(@builtin(global_invocation_id) id:vec3u) {
    if(id.x>=48u||id.y>=48u||id.z>=80u){return;}
    let here=vec3i(id);
    let dt=jet.clock.x;
    let time=jet.clock.y;
    let reset=(u32(jet.clock.z)&1u)!=0u;
    let pos=(vec3f(id)+0.5)/extent;
    let state=select(textureLoad(previous,here,0),vec4f(0),reset);
    let mass=select(textureLoad(previous,here+bank,0),vec4f(0),reset);
    // Semi-Lagrangian advection in this normalised local domain. `pos` and the
    // explicit backtrace are texel-centre coordinates; read_field adds the
    // single half-texel needed for a texture sample.
    let back=pos-state.xyz*dt;
    let carried=select(read_field(back*extent-vec3f(0.5),vec3f(0)),vec4f(0),reset);
    let carried_mass=select(read_field(back*extent-vec3f(0.5),vec3f(f32(bank.x),0,0)),vec4f(0),reset);
    let strength=jet.origin.w;
    let source=jet_source(pos,time,jet.up.w)*strength;
    let z=pos.z;
    // Fuel burns over its advected lifetime. The base stays fuel-rich; the far
    // end has already converted it into heat and soot.
    let previous_fuel=carried_mass.z;
    let fuel=max(max(0.0,previous_fuel-dt*(0.55+0.55*smoothstep(0.05,0.55,previous_fuel))),min(1.0,source));
    let heat=max(carried.w*exp(-dt*1.35),fuel*(0.80+0.50*smoothstep(0.1,0.7,fuel)));
    let soot_make=smoothstep(0.08,0.26,fuel)*(1.0-smoothstep(0.34,0.72,fuel));
    let hot_soot=smoothstep(0.22,0.62,fuel)*smoothstep(0.12,0.5,heat);
    let soot=min(1.8,carried_mass.x*exp(-dt*0.62)+dt*(soot_make*0.70+hot_soot*0.30));

    // Neighbours give the local vorticity and the heat gradient used by
    // confinement, so the rolling front survives advection.
    let lo=vec3i(0); let hi=vec3i(47,47,79);
    let l=clamp(here-vec3i(1,0,0),lo,hi); let r=clamp(here+vec3i(1,0,0),lo,hi);
    let b=clamp(here-vec3i(0,1,0),lo,hi); let u=clamp(here+vec3i(0,1,0),lo,hi);
    let n=clamp(here-vec3i(0,0,1),lo,hi); let f=clamp(here+vec3i(0,0,1),lo,hi);
    let alive=select(0.0,1.0,reset);
    let dx=(textureLoad(previous,r,0)-textureLoad(previous,l,0))*alive;
    let dy=(textureLoad(previous,u,0)-textureLoad(previous,b,0))*alive;
    let dz=(textureLoad(previous,f,0)-textureLoad(previous,n,0))*alive;
    let omega=vec3f(dy.z-dz.y,dz.x-dx.z,dx.y-dy.x)*0.5;
    let grad=vec3f(textureLoad(previous,r,0).w-textureLoad(previous,l,0).w,
                   textureLoad(previous,u,0).w-textureLoad(previous,b,0).w,
                   textureLoad(previous,f,0).w-textureLoad(previous,n,0).w)*alive;
    let confinement=cross(grad/max(length(grad),0.001),omega)*0.55;
    let turbulent=(stirred(pos*7.0+vec3f(0,0,time*0.22),time*1.7)
                  +stirred(pos*14.5,time*2.3)*0.30)*clamp(heat+soot*0.6,0.0,1.3);
    // World up expressed in the jet frame bends the plume as it slows.
    let buoyancy=jet.world_up.xyz*heat*7.5;
    // A widening cone seeds the rolling expansion around the hot core.
    let radial=vec3f(pos.x-0.5,pos.y-0.5,0.0);
    let expansion=radial*fuel*(2.0+4.0*smoothstep(0.0,0.5,z));
    let swirl=vec3f(-radial.y,radial.x,0.0)*source*5.0;
    let force=buoyancy+expansion+swirl+turbulent*2.6+confinement;
    let speed=mix(0.0,3.4,source)*smoothstep(0.0,0.08,z);
    let velocity=clamp((carried.xyz+dt*(force+vec3f(0,0,speed)))/(1.0+dt*0.85),vec3f(-8),vec3f(8));
    let edge=smoothstep(0.0,0.06,min(min(pos.x,1.0-pos.x),min(pos.y,1.0-pos.y)))*
             smoothstep(0.0,0.03,pos.z)*(1.0-smoothstep(0.94,1.0,pos.z));
    textureStore(updated,here,vec4f(velocity,heat*edge));
    textureStore(updated,here+bank,vec4f(soot*edge,0.0,fuel*edge,length(omega)));
}

fn pressure_stage(id:vec3u,subtract_gradient:bool) {
    if(id.x>=48u||id.y>=48u||id.z>=80u){return;}
    let here=vec3i(id);
    if((u32(jet.clock.z)&1u)!=0u){
        // First step already cleared and injected; seed pressure with zero and
        // keep the fresh velocity, heat, soot and fuel.
        let state=textureLoad(previous,here,0);
        let mass=textureLoad(previous,here+bank,0);
        textureStore(updated,here,vec4f(state.xyz,state.w));
        textureStore(updated,here+bank,vec4f(mass.x,0.0,mass.z,0.0));
        return;
    }
    let lo=vec3i(0); let hi=vec3i(47,47,79);
    let l=clamp(here-vec3i(1,0,0),lo,hi); let r=clamp(here+vec3i(1,0,0),lo,hi);
    let b=clamp(here-vec3i(0,1,0),lo,hi); let u=clamp(here+vec3i(0,1,0),lo,hi);
    let n=clamp(here-vec3i(0,0,1),lo,hi); let f=clamp(here+vec3i(0,0,1),lo,hi);
    let pl=textureLoad(previous,l+bank,0).y; let pr=textureLoad(previous,r+bank,0).y;
    let pb=textureLoad(previous,b+bank,0).y; let pu=textureLoad(previous,u+bank,0).y;
    let pn=textureLoad(previous,n+bank,0).y; let pf=textureLoad(previous,f+bank,0).y;
    let div=0.5*(textureLoad(previous,r,0).x-textureLoad(previous,l,0).x+
                 textureLoad(previous,u,0).y-textureLoad(previous,b,0).y+
                 textureLoad(previous,f,0).z-textureLoad(previous,n,0).z);
    let state=textureLoad(previous,here,0);
    let mass=textureLoad(previous,here+bank,0);
    // Burning fuel expands the gas; projecting that divergence out turns it
    // into the rolling outward motion around the jet.
    let expansion=mass.z*0.9;
    let pressure=select((pl+pr+pb+pu+pn+pf-div+expansion)/6.0,mass.y,subtract_gradient);
    let v=state.xyz-select(vec3f(0),0.5*vec3f(pr-pl,pu-pb,pf-pn),subtract_gradient);
    textureStore(updated,here,vec4f(v,state.w));
    textureStore(updated,here+bank,vec4f(mass.x,pressure,mass.zw));
}
@compute @workgroup_size(4,4,4) fn relax(@builtin(global_invocation_id) id:vec3u){pressure_stage(id,false);}
@compute @workgroup_size(4,4,4) fn project(@builtin(global_invocation_id) id:vec3u){pressure_stage(id,true);}
