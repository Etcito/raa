struct Controls { sources: array<vec4f,5>, clock: vec4f, anchors:array<vec4f,32>, shifts:array<vec4f,4>, reaction:vec4f, transport:vec4f, forces:vec4f, optics:vec4f, ground:vec4f, wake:array<vec4f,2>, ground_box:vec4f }
@group(0) @binding(0) var<uniform> control: Controls;
@group(0) @binding(1) var previous: texture_3d<f32>;
@group(0) @binding(2) var linear_sampler: sampler;
@group(0) @binding(3) var updated: texture_storage_3d<rgba16float, write>;

fn read_field(cell: vec3f, extent: vec3f, offset: vec3f) -> vec4f {
    let safe = clamp(cell, vec3f(0), extent - 1);
    return textureSampleLevel(previous, linear_sampler, (offset + safe + 0.5) / vec3f(128,96,193), 0);
}
const extent=vec3f(64,96,48);
const domain=vec3f(2.4,3.8,1.95);
const bank=vec3i(64,0,0);
const reference_anchors=array<vec4f,8>(
  vec4f(0,0.72,0.05,0.12),vec4f(0.03,1.08,0.11,0.12),
  vec4f(-0.24,1.24,0.08,0.095),vec4f(0.25,1.17,-0.03,0.09),
  vec4f(-0.33,0.91,0.14,0.082),vec4f(0.34,0.91,0.08,0.077),
  vec4f(-0.12,0.32,-0.03,0.10),vec4f(0.13,0.41,0.06,0.093));

// Bounded curl of a moving vector potential. Vorticity confinement below
// reinforces the rotational structure carried in the velocity field itself.
fn stirred(p:vec3f,t:f32)->vec3f{
    return vec3f(cos(p.y*1.7+t*0.9)-sin(p.z*1.3-t),
                 sin(p.z*1.1+t*0.7)-cos(p.x*1.7+t*0.8),
                 cos(p.x*1.4-t*0.8)-sin(p.y*1.25+t));
}
fn injected(pos:vec3f, slot:u32,time:f32)->f32{
    var value=0.0;var authored=false;
    let base=(slot-1u)*8u;
    for(var i=0u;i<8u;i++){authored=authored || control.anchors[base+i].w>0;}
    for(var i=0u;i<8u;i++){
       let a=select(reference_anchors[i],control.anchors[base+i],authored);
       if(a.w<=0){continue;}
       let parent_index=array<u32,8>(0u,0u,1u,1u,2u,3u,0u,0u)[i];
       let parent=select(reference_anchors[parent_index],control.anchors[base+parent_index],authored);
       let limb=select(vec3f(0),parent.xyz-a.xyz,parent.w>0.0);
       let t=clamp(dot(pos-a.xyz,limb)/max(dot(limb,limb),0.0001),0.0,1.0);
       let centre=a.xyz+limb*t;
       let radius=mix(a.w,max(parent.w,a.w*0.6),t)*select(1.0,0.69,i>=6u);
       let rel=(pos-centre)/clamp(radius,0.025,0.36);
       let d=dot(rel,rel);
       // Separate packets of rich gas lift off adjacent parts of the body on
       // different phases; the advected concentration determines where they burn.
       let cycle=sin(time*(4.8+0.33*f32(i))+f32(i)*2.4+t*4.5);
       let pulse=0.36+0.64*smoothstep(-0.66,0.76,cycle);
       // Uneven fuel on the curved limb surface leaves air between neighbouring tongues.
       let shell=exp(-abs(sqrt(d)-0.69)*1.7);
       let grain=0.76+0.24*sin(dot(pos,vec3f(21,16,-19))+time*2.6);
       let feeding=select(1.0,0.56,i>=6u);
       value=max(value,shell*pulse*grain*feeding);

    }
    return value;
}
@compute @workgroup_size(4,4,4)
fn step(@builtin(global_invocation_id) id: vec3u) {
    if (id.z >= 193u || id.y >= 96u || id.x >= 64u) { return; }
    let dt = control.clock.x;
    let time = control.clock.y;
    if (id.z == 0u) {
        if (id.y>=64u || control.sources[0].w == 0) { return; }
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
            force += vec2f(-delta.y,delta.x)*sign*27*exp(-dot(delta,delta)*4)*control.ground.z;
        }
        let boxed=control.ground_box.w>0.0;
        let half_size=select(vec2f(4),control.ground_box.xz*0.5,boxed);
        let world=control.sources[0].xz + xy*half_size;
        let delta=world-control.wake[0].xz;
        let radius=control.wake[0].w;
        let speed=length(control.wake[1].xz);
        var wake_amount=0.0;
        let vertical_distance=abs(control.sources[0].y-control.wake[0].y);
        let wake_reaches_sheet=select(vertical_distance<1.4,vertical_distance<=control.ground_box.y*0.5+0.12,boxed);
        if(radius>0.005 && speed>0.001 && wake_reaches_sheet){
           let along=control.wake[1].xz/speed;
           let behind=clamp(-dot(delta,along),0.0,radius*3.0);
           let crosswind=delta+behind*along;
           wake_amount=exp(-dot(crosswind,crosswind)/max(0.001,radius*radius))*
                       exp(-behind/max(0.001,radius*2))*control.wake[1].w;
           let normal=vec2f(-along.y,along.x);
           force+=8.0*wake_amount*(control.wake[1].xz+normal*dot(normal,crosswind)/radius*speed*3);
        }
        let here=vec3i(id); let ex=vec3i(1,0,0); let ey=vec3i(0,1,0);
        let hi=vec3i(63,63,0);
        let l=textureLoad(previous,clamp(here-ex,vec3i(0),hi),0);
        let r=textureLoad(previous,clamp(here+ex,vec3i(0),hi),0);
        let b=textureLoad(previous,clamp(here-ey,vec3i(0),hi),0);
        let u=textureLoad(previous,clamp(here+ey,vec3i(0),hi),0);
        let pressure=v.z;
        let spin=(r.y-l.y-u.x+b.x)*0.5;
        let rolled=vec2f(-(u.z-b.z),r.z-l.z)*spin*0.45*control.ground.z;
        let drift = (a.xy + dt * (force+rolled)) / (1+dt*0.55);
        let rim = smoothstep(0.0,0.13,1-max(abs(xy.x),abs(xy.y)));
        let d = min(2.0,a.w*exp(-dt*(control.ground.y+3*wake_amount))+jet*dt*control.ground.x*control.sources[0].w)*rim;
        textureStore(updated,vec3i(id),vec4f(drift,pressure,d));
        return;
    }
    let slot=(id.z-1u)/48u+1u;
    if(control.sources[slot].w<=0){return;}
    let here=vec3i(id);
    if((u32(control.clock.z)&(1u<<slot))!=0u){
       textureStore(updated,here,vec4f(0));textureStore(updated,here+bank,vec4f(0));return;
    }
    let offset=vec3f(0,0,f32((slot-1u)*48u+1u));
    let p=vec3f(id)-offset;
    let shift=control.shifts[slot-1u].xyz*extent/domain;
    let velocity_at=read_field(p+shift,extent,offset).xyz;
    let back=p+shift-dt*velocity_at;
    let inside=all(back>=vec3f(0)) && all(back<extent);
    let field=select(vec4f(0),read_field(back,extent,offset),inside);
    let scalar=select(vec4f(0),read_field(back,extent,offset+vec3f(bank)),inside);
    let local=(p+0.5)/extent;
    let pos=local*domain-vec3f(domain.x*0.5,0.18,domain.z*0.5);
    let spatial=pos+control.sources[slot].xyz;
    let source=injected(pos,slot,time)*control.sources[slot].w*control.reaction.x;
    // Fractional reactant burns over its advected lifetime. Hot fresh reactions
    // heat the gas; depleted reactants create the upper soot plume.
    let previous_fuel=scalar.z;
    let fuel=max(max(0.0,previous_fuel-dt*(0.49+0.43*smoothstep(0.09,0.64,previous_fuel))/control.reaction.y),min(1.0,source));
    let heat=max(field.w*exp(-dt*control.transport.y),fuel*control.reaction.w*(0.65+0.35*smoothstep(0.15,0.78,fuel)));
    let soot_make=smoothstep(0.065,0.19,fuel)*(1-smoothstep(0.24,0.55,fuel));
    // Conversion to soot starts at the reaction sheet; material leaving an
    // active limb then has smoke to advect before the fuel is fully depleted.
    let hot_soot=smoothstep(0.18,0.56,fuel)*smoothstep(0.12,0.52,heat);
    let soot=min(1.9,scalar.x*exp(-dt*control.transport.z)+dt*control.reaction.z*(soot_make*0.58+hot_soot*0.30));
    let lo=vec3i(offset);let hi=lo+vec3i(extent)-1;
    let l=clamp(here-vec3i(1,0,0),lo,hi);let r=clamp(here+vec3i(1,0,0),lo,hi);
    let b=clamp(here-vec3i(0,1,0),lo,hi);let u=clamp(here+vec3i(0,1,0),lo,hi);
    let n=clamp(here-vec3i(0,0,1),lo,hi);let f=clamp(here+vec3i(0,0,1),lo,hi);
    let dx=textureLoad(previous,r,0)-textureLoad(previous,l,0);
    let dy=textureLoad(previous,u,0)-textureLoad(previous,b,0);
    let dz=textureLoad(previous,f,0)-textureLoad(previous,n,0);
    let omega=vec3f(dy.z-dz.y,dz.x-dx.z,dx.y-dy.x)*0.5;
    let grad=vec3f(textureLoad(previous,r+bank,0).w-textureLoad(previous,l+bank,0).w,
                   textureLoad(previous,u+bank,0).w-textureLoad(previous,b+bank,0).w,
                   textureLoad(previous,f+bank,0).w-textureLoad(previous,n+bank,0).w);
    let confinement=cross(grad/max(length(grad),0.001),omega);
    let turbulent=(stirred(spatial*6.1,time*1.6)+stirred(spatial*12.8,time*2.1)*0.26)*control.forces.y;
    let buoyancy=vec3f(0,((heat+fuel*0.26+min(0.34,soot*0.33))*control.transport.w),0);
    let shred=cross(vec3f(dx.w,dy.w,dz.w),stirred(spatial*5.7,time*1.8));
    // A hot rising column entrains ambient air. The large eddies persist
    // into the cooler soot cap and carry it laterally as buoyancy declines.
    let cap=smoothstep(0.27,0.72,local.y)*clamp(soot*1.6+heat*0.28,0,1);
    // Cooler air shears across the buoyant core. The two sides of the
    // plume acquire different velocities as warm soot rolls into ambient gas.
    let height=local.y;
    let shear=vec3f(2.45*sin(4.6*height+0.67*time+spatial.z),0,
                    1.35*cos(4.1*height-0.51*time+spatial.x));
    let roll=stirred(spatial*2.15,time*0.68)*vec3f(1.8,0.66,1.25)+shear;
    // Entrain the surrounding air as well as the smoke. Counter-rotating
    // cells draw air in below the smoke head and carry hot gas out across
    // its upper edge. Their unequal lift breaks the axis of the rising plume.
    let lift=fract(time*0.47);
    let centre_y=1.48+lift*1.60;
    let envelope=sin(3.14159*lift);
    let crosswind=0.18*sin(time*1.17+pos.y*0.87);
    var eddy=vec3f(0);
    for(var side=0u;side<2u;side++){
        let sign=f32(side)*2.0-1.0;
        let r=vec3f((pos.x-crosswind-sign*0.27)/0.48,
                    (pos.y-centre_y-sign*0.19)/0.57,(pos.z-sign*0.08)/0.49);
        let weight=exp(-1.34*dot(r,r))*envelope;
        eddy+=sign*weight*vec3f(r.y,-r.x,0.32*r.y);
    }
    let force=buoyancy + control.forces.y*(1.65*cap*roll+5.7*eddy) +
              turbulent*clamp(heat+soot*0.72,0,1.2)+
              (confinement+shred*6)*control.forces.x;
    let velocity=clamp((field.xyz+dt*force)/(1+dt*control.transport.x),vec3f(-70),vec3f(100));
    let edge=smoothstep(0.0,0.10,min(min(local.x,1-local.x),min(local.z,1-local.z)))*
             smoothstep(0.0,0.13,1-local.y);
    textureStore(updated,here,vec4f(velocity,heat*edge));
    textureStore(updated,here+bank,vec4f(soot*edge,scalar.y,fuel*edge,length(omega)));
}

fn pressure_stage(id:vec3u,subtract_gradient:bool) {
    if(id.z>=193u || id.x>=64u || id.y>=96u){return;}
    if(id.z==0u){
        if(id.y>=64u || control.sources[0].w<=0){return;}
        let p=vec3i(id);let hi=vec3i(63,63,0);
        let l=textureLoad(previous,clamp(p-vec3i(1,0,0),vec3i(0),hi),0);
        let r=textureLoad(previous,clamp(p+vec3i(1,0,0),vec3i(0),hi),0);
        let b=textureLoad(previous,clamp(p-vec3i(0,1,0),vec3i(0),hi),0);
        let u=textureLoad(previous,clamp(p+vec3i(0,1,0),vec3i(0),hi),0);
        let field=textureLoad(previous,p,0);
        let v=field.xy-select(vec2f(0),vec2f(r.z-l.z,u.z-b.z)*0.5,subtract_gradient);
        let div=(r.x-l.x+u.y-b.y)*0.5;
        let pressure=select((r.z+l.z+u.z+b.z-div)*0.25,field.z,subtract_gradient);
        textureStore(updated,p,vec4f(v,pressure,field.w));return;
    }
    let slot=(id.z-1u)/48u+1u;
    if(control.sources[slot].w<=0){return;}
    let here=vec3i(id);let lo=vec3i(0,0,i32((slot-1u)*48u+1u));let hi=lo+vec3i(extent)-1;
    let l=clamp(here-vec3i(1,0,0),lo,hi);let r=clamp(here+vec3i(1,0,0),lo,hi);
    let b=clamp(here-vec3i(0,1,0),lo,hi);let u=clamp(here+vec3i(0,1,0),lo,hi);
    let n=clamp(here-vec3i(0,0,1),lo,hi);let f=clamp(here+vec3i(0,0,1),lo,hi);
    let pl=textureLoad(previous,l+bank,0).y;let pr=textureLoad(previous,r+bank,0).y;
    let pb=textureLoad(previous,b+bank,0).y;let pu=textureLoad(previous,u+bank,0).y;
    let pn=textureLoad(previous,n+bank,0).y;let pf=textureLoad(previous,f+bank,0).y;
    let div=0.5*(textureLoad(previous,r,0).x-textureLoad(previous,l,0).x+
                 textureLoad(previous,u,0).y-textureLoad(previous,b,0).y+
                 textureLoad(previous,f,0).z-textureLoad(previous,n,0).z);
    let state=textureLoad(previous,here,0);let mass=textureLoad(previous,here+bank,0);
    let expansion=mass.z*control.forces.z;
    let pressure=select((pl+pr+pb+pu+pn+pf-div+expansion)/6,mass.y,subtract_gradient);
    let v=state.xyz-select(vec3f(0),0.5*vec3f(pr-pl,pu-pb,pf-pn),subtract_gradient);
    textureStore(updated,here,vec4f(v,state.w));
    textureStore(updated,here+bank,vec4f(mass.x,pressure,mass.zw));
}
@compute @workgroup_size(4,4,4) fn relax(@builtin(global_invocation_id) id:vec3u){pressure_stage(id,false);}
@compute @workgroup_size(4,4,4) fn project(@builtin(global_invocation_id) id:vec3u){pressure_stage(id,true);}
