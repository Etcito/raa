// Group 0 uses the RAA frame binding. Group 1 is local to this pass.
struct FluidControls { sources: array<vec4f,5>, clock: vec4f }
@group(1) @binding(0) var<uniform> fluid: FluidControls;
@group(1) @binding(1) var atlas: texture_3d<f32>;
@group(1) @binding(2) var filt: sampler;
@group(1) @binding(3) var scene_depth: texture_depth_2d;
@group(1) @binding(4) var subcell: texture_3d<f32>;
// Hardware wrap interpolates continuously between the last and first lattice cells.
fn detail(p:vec3f)->vec3f {
    return textureSampleLevel(subcell,filt,p,0).xyz;
}

@vertex fn vs_main(@builtin(vertex_index) index:u32) -> @builtin(position) vec4f {
    let p=vec2f(f32((index<<1u)&2u),f32(index&2u));
    return vec4f(p*2-1,0,1);
}
fn world(uv: vec2f,z:f32)->vec3f {
    let v=raa_frame.inv_proj*vec4f(uv*vec2f(2,-2)+vec2f(-1,1),z,1);
    return (raa_frame.inv_view*vec4f(v.xyz/v.w,1)).xyz;
}
@fragment fn fs_main(@builtin(position) pixel:vec4f)->@location(0) vec4f {
    let uv=pixel.xy/vec2f(textureDimensions(scene_depth));
    let depth=textureLoad(scene_depth,vec2i(pixel.xy),0);
    let origin=world(uv,0);
    let end=world(uv,min(depth,0.99999));
    let dir=normalize(end-origin);
    let max_ray=length(end-origin);
    let reciprocal=sign(dir+vec3f(1e-12))/max(abs(dir),vec3f(1e-8));
    var entries:array<f32,5>;
    var exits:array<f32,5>;
    for(var i=0u;i<5u;i++){
        entries[i]=1e18;
        if(fluid.sources[i].w<=0){continue;}
        let size=select(vec3f(1.65,2.85,1.4),vec3f(8,0.55,8),i==0u);
        let low=fluid.sources[i].xyz-size*vec3f(0.5,0,0.5);
        let a=(low-origin)*reciprocal; let b=(low+size-origin)*reciprocal;
        let near=min(a,b);let far=max(a,b);
        let enter=max(max(near.x,near.y),max(near.z,0.0));
        let leave=min(min(far.x,far.y),min(far.z,max_ray));
        if(leave>enter){entries[i]=enter;exits[i]=leave;}
    }
    var light=vec3f(0);var trans=1.0;
    for(var layer=0u;layer<5u;layer++){
        var slot=0u;
        for(var j=1u;j<5u;j++){if(entries[j]<entries[slot]){slot=j;}}
        let enter=entries[slot]; if(enter>1e17){break;} entries[slot]=1e18;
        let size=select(vec3f(1.65,2.85,1.4),vec3f(8,0.55,8),slot==0u);
        let low=fluid.sources[slot].xyz-size*vec3f(0.5,0,0.5);
        let span=exits[slot]-enter;
        let count=clamp(u32(ceil(span/select(0.052,0.15,slot==0u))),1u,55u);
        let ds=span/f32(count);
        for(var k=0u;k<count;k++){
            let cell=(origin+dir*(enter+(f32(k)+0.5)*ds)-low)/size;
            var extinction=0.0;var emission=vec3f(0);
            if(slot==0u){
                let clock=fluid.clock.y;
                let coarse=detail(cell*vec3f(0.64,0.09,0.62)-vec3f(clock*0.018,0,clock*0.005));
                let wisps=detail(cell*vec3f(1.48,0.20,1.55)+coarse*0.07-vec3f(clock*0.029,0,0));
                let smokeUV=cell.xz+(coarse.rg-0.5)*0.11+(wisps.rb-0.5)*0.035;
                let d=textureSampleLevel(atlas,filt,vec3f(clamp(smokeUV,vec2f(0.008),vec2f(0.992)),0.5/97),0).w;
                let ceiling=clamp(0.07+d*0.43+(coarse.r-0.5)*0.9,0.05,0.95);
                extinction=d*3.6*smoothstep(0.31,0.65,coarse.g*0.6+wisps.r*0.4)*(1-smoothstep(0.01,ceiling,cell.y));
                emission=vec3f(0.31,0.35,0.38)*(0.28+coarse.b*0.95+wisps.g*0.22+cell.y*0.3);
            }else{
                let clock=fluid.clock.y;
                let coarse=detail(cell*vec3f(0.51,0.21,0.48)-vec3f(0,clock*0.035,0));
                let fine=detail(cell*vec3f(1.26,0.42,1.19)+coarse*0.12-vec3f(0,clock*0.072,0));
                let tongue=cell+(coarse-0.5)*vec3f(0.35,0.09,0.31)+(fine-0.5)*vec3f(0.09,0.023,0.08);
                let coord=(clamp(tongue*vec3f(32,48,24),vec3f(0.5),vec3f(31.5,47.5,23.5))
                         +vec3f(0,0,f32(1u+(slot-1u)*24u)))/vec3f(64,64,97);
                let temp=textureSampleLevel(atlas,filt,coord,0).w;
                let density=textureSampleLevel(atlas,filt,coord+vec3f(0.5,0,0),0).x;
                let wrinkles=(fine.r-0.50)*0.78+(coarse.g-0.52)*0.94;
                let front=temp*1.35 + wrinkles - cell.y*0.46;
                let burning=smoothstep(0.22,0.37,front);
                let core=smoothstep(0.34,0.81,front);
                let soot=density*(1-burning)*0.8;
                let glowing=density*burning*(2.4+fine.g*2);
                extinction=glowing+soot;
                let fire=vec3f(4.1,0.19,0.006)+vec3f(2.6,2.25,0.09)*core+
                         vec3f(0.8,0.85,0.42)*smoothstep(0.70,1.29,front);
                emission=(soot*vec3f(0.08,0.074,0.072)+glowing*fire)/max(extinction,0.001);
            }
            let opacity=1-exp(-extinction*ds);
            light+=trans*opacity*emission; trans*=1-opacity;
            if(trans<0.012){break;}
        }
        if(trans<0.012){break;}
    }
    return vec4f(light,1-trans);
}
