// Group 0 uses the RAA frame binding. Group 1 is local to this pass.
struct FluidControls { sources: array<vec4f,5>, clock: vec4f, anchors:array<vec4f,32>, shifts:array<vec4f,4>, reaction:vec4f,transport:vec4f,forces:vec4f,optics:vec4f,ground:vec4f,wake:array<vec4f,2>, ground_box:vec4f }
@group(1) @binding(0) var<uniform> fluid: FluidControls;
@group(1) @binding(1) var atlas: texture_3d<f32>;
@group(1) @binding(2) var filt: sampler;
@group(1) @binding(3) var scene_depth: texture_depth_2d;
@group(1) @binding(4) var subcell: texture_3d<f32>;
// Hardware wrap interpolates continuously between the last and first lattice cells.
fn detail(p:vec3f)->vec3f {
    return textureSampleLevel(subcell,filt,p,0).xyz;
}

fn domain_size(i:u32)->vec3f { return select(vec3f(2.4,3.8,1.95),select(vec3f(8,0.67,8),fluid.ground_box.xyz,fluid.ground_box.w>0.0),i==0u); }
fn domain_low(i:u32,size:vec3f)->vec3f {
    if (i==0u && fluid.ground_box.w>0.0) { return fluid.sources[i].xyz-size*0.5; }
    return fluid.sources[i].xyz-size*vec3f(0.5,0,0.5)-vec3f(0,select(0.18,0.0,i==0u),0);
}
fn world(uv: vec2f,z:f32)->vec3f {
    let v=raa_frame.inv_proj*vec4f(uv*vec2f(2,-2)+vec2f(-1,1),z,1);
    return (raa_frame.inv_view*vec4f(v.xyz/v.w,1)).xyz;
}

// RGB is emission per metre; alpha is extinction per metre. Coefficients of
// overlapping media add at a sample before the Beer-Lambert integral.
fn medium(slot:u32, cell:vec3f)->vec4f {
    let time=fluid.clock.y;
    if(slot==0u){
        let planar=textureSampleLevel(atlas,filt,vec3f((clamp(cell.xz*64,vec2f(0.5),vec2f(63.5)))/vec2f(128,96),0.5/193),0);
        let drift=planar.xy*0.003;
        let coarse=detail(cell*vec3f(0.52,0.16,0.55)-vec3f(time*0.018+drift.x,0,time*0.007+drift.y));
        let curls=detail(cell*vec3f(1.38,0.21,1.23)+coarse*0.12-vec3f(time*0.03,0,time*0.01));
        let sample_uv=clamp((cell.xz+(coarse.xy-0.5)*0.095+(curls.rb-0.5)*0.035)*64,vec2f(0.5),vec2f(63.5));
        let coord=vec3f(sample_uv/vec2f(128,96),0.5/193);
        let d=textureSampleLevel(atlas,filt,coord,0).w;
        let bulge=clamp(0.12+0.44*d+(coarse.b-0.5)*0.64+(curls.r-0.5)*0.22,0.015,0.93);
        let sheet=(1-smoothstep(bulge*0.22,bulge,cell.y))*smoothstep(0.0,0.08,cell.y+0.05);
        let sigma=d*fluid.ground.w*sheet*smoothstep(0.17,0.75,0.55*coarse.r+0.45*curls.g);
        if(sigma<0.0001){return vec4f(0);}
        let ahead=textureSampleLevel(atlas,filt,vec3f(clamp(sample_uv+vec2f(-2.0,1.3),vec2f(0.5),vec2f(63.5))/vec2f(128,96),0.5/193),0).w;
        let sun=exp(-ahead*max(0.0,bulge-cell.y)*fluid.optics.z);
        let shade=mix(vec3f(0.105,0.135,0.16),vec3f(0.61,0.65,0.68),sun);
        return vec4f(sigma*shade*(0.72+0.4*coarse.b),sigma);
    }
    let extent=vec3f(64,96,48);
    let atlas_size=vec3f(128,96,193);
    let offset=vec3f(0,0,f32(1u+(slot-1u)*48u));
    let pos=cell*vec3f(2.4,3.8,1.95)+fluid.sources[slot].xyz;
    let coarse=detail(pos*vec3f(0.255,0.145,0.241)-vec3f(0,time*0.032,0));
    let fine=detail(pos*vec3f(0.81,0.41,0.79)+coarse*0.064-vec3f(0,time*0.071,0));
    // Sub-voxel displacement follows the resolved field. No emission exists
    // outside advected reactants; smooth margins keep the bounds invisible.
    let q=clamp(cell*extent+(coarse-0.5)*7.8+(fine-0.5)*2.85,vec3f(0.5),extent-0.5);
    let coord=(q+offset)/atlas_size;
    let heat=textureSampleLevel(atlas,filt,coord,0).w;
    let mass=textureSampleLevel(atlas,filt,coord+vec3f(0.5,0,0),0);
    let flame=mass.z;
    let soot=mass.x;
    if(max(flame,soot)<0.001){return vec4f(0);}
    let filament=detail(pos*vec3f(1.3,0.56,1.35)+fine*0.09-vec3f(0,time*0.092,0));
    // Resolved fuel between the rich core and cooler air forms the luminous
    // flame brush. Fold its thin surface with two correlated turbulence scales.
    let fold=(coarse.b-0.5)*0.23+(fine.r-0.5)*0.19+(filament.z-0.5)*0.12;
    let front=flame+fold;
    let lit=smoothstep(0.055,0.135,heat);
    let mantle=smoothstep(0.035,0.105,front)*(1-smoothstep(0.15,0.32,front))*lit;
    let core=smoothstep(0.21,0.43,front)*smoothstep(0.19,0.53,heat);
    let reaction=(1.38*mantle+core)*sqrt(clamp(flame*2.0,0,1));
    let fire_sigma=fluid.optics.w*reaction;
    let swirl=coarse.g*0.52+fine.b*0.32+filament.r*0.16;
    let smoke_sigma=soot*fluid.optics.y*smoothstep(0.24,0.73,swirl);
    let orange=mix(vec3f(2.65,0.014,0.002),vec3f(5.3,0.40,0.008),
                   smoothstep(0.10,0.35,front));
    let core_glow=mix(vec3f(5.6,1.0,0.03),vec3f(6.3,4.1,1.25),
                      smoothstep(0.51,0.92,heat+fold));
    let glow=mix(orange,core_glow,core)*fluid.optics.x;
    var sunlight=1.0;
    if(smoke_sigma>0.018 && fluid.optics.z>0.0){
        let ray=vec3f(-1.8,3.4,1.9);
        var optical_depth=0.0;
        for(var j=1u;j<=3u;j++){
            let light_q=clamp(q+ray*f32(j*j),vec3f(0.5),extent-0.5);
            optical_depth+=textureSampleLevel(atlas,filt,(light_q+offset)/atlas_size+vec3f(0.5,0,0),0).x*0.19;
        }
        sunlight=exp(-1.47*optical_depth*fluid.optics.z);
    }
    // The cooler soot above the reaction zone receives light from below.
    // Use neighbouring resolved flame and heat, so an unlit plume stays cool.
    let under=(max(q-vec3f(0,8,0),vec3f(0.5))+offset)/atlas_size;
    let below=textureSampleLevel(atlas,filt,under+vec3f(0.5,0,0),0).z;
    let ember_coord=(max(q-vec3f(0,19,0),vec3f(0.5))+offset+vec3f(64,0,0))/atlas_size;
    let deep_flame=textureSampleLevel(atlas,filt,ember_coord,0).z;
    let scatter=clamp(1.04*sqrt(max(below,0))+0.55*sqrt(max(deep_flame,0))+0.52*heat,0,1);
    // Thin faces of a soot billow receive sky light; shielded layers retain
    // the darker carbon core and receive local red light from burning fuel.
    let sky=pow(sunlight,1.6)*mix(0.72,1.15,smoothstep(0.25,0.72,swirl));
    let soot_color=mix(vec3f(0.012,0.014,0.019),vec3f(0.17,0.178,0.19),sky)*(1.0-0.74*scatter)+
                   vec3f(1.37,0.088,0.011)*scatter*fluid.optics.x;
    return vec4f(fire_sigma*glow+smoke_sigma*soot_color,fire_sigma+smoke_sigma);

}

@fragment fn fs_main(@builtin(position) pixel:vec4f)->@location(0) vec4f {
    let uv=pixel.xy/vec2f(textureDimensions(scene_depth));
    let depth=textureLoad(scene_depth,vec2i(pixel.xy),0);
    if (depth<=0.0) {return vec4f(0);}
    let origin=world(uv,0);
    let displacement=world(uv,min(depth,0.99999))-origin;
    let max_ray=length(displacement);
    if (!(max_ray>1e-6)) {return vec4f(0);}
    let dir=displacement/max_ray;
    let parallel=abs(dir)<vec3f(1e-8);
    let reciprocal=1.0/select(dir,vec3f(1),parallel);

    var entries:array<f32,5>;
    var exits:array<f32,5>;
    var lows:array<vec3f,5>;
    var scales:array<vec3f,5>;
    var field_mask=0u;
    var t=max_ray;
    for(var i=0u;i<5u;i++){
        if(fluid.sources[i].w<=0){continue;}
        let size=domain_size(i);
        let low=domain_low(i,size);
        let high=low+size;
        if(any(parallel & ((origin<low)|(origin>high)))){continue;}
        let a=(low-origin)*reciprocal; let b=(high-origin)*reciprocal;
        let near=select(min(a,b),vec3f(0),parallel);
        let far=select(max(a,b),vec3f(max_ray),parallel);
        let enter=max(max(near.x,near.y),max(near.z,0.0));
        let leave=min(min(far.x,far.y),min(far.z,max_ray));
        if(leave>enter){
            entries[i]=enter; exits[i]=leave; lows[i]=low; scales[i]=1.0/size;
            field_mask|=1u<<i; t=min(t,enter);
        }
    }
    var light=vec3f(0);var trans=1.0;
    // Stratify neighbouring rays. A fixed screen-space phase suppresses coherent
    // slicing without temporal shimmer when simulation time advances.
    let sample_phase=0.14+0.72*fract(52.9829189*fract(dot(floor(pixel.xy),vec2f(0.06711056,0.00583715))));
    // At most ten endpoints. Skip empty spans; inside each span the source set
    // is constant. Most rays have just one field, requiring one sample per step.
    for(var segment=0u;segment<10u && t<max_ray && trans>=0.012;segment++){
        var candidates=field_mask;
        var active_mask=0u;
        var next_t=max_ray;
        while(candidates!=0u){
            let i=firstTrailingBit(candidates);
            candidates &= candidates-1u;
            if(entries[i]>t){ next_t=min(next_t,entries[i]); }
            else if(exits[i]>t){
                active_mask|=1u<<i;
                next_t=min(next_t,exits[i]);
            }
        }
        if(active_mask!=0u){
            let span=next_t-t;
            let stride=select(0.027,0.082,active_mask==1u);
            let count=u32(clamp(ceil(span/stride),1.0,104.0));
            let ds=span/f32(count);
            for(var k=0u;k<count;k++){
                let pos=origin+dir*(t+(f32(k)+sample_phase)*ds);
                var summed=vec4f(0);
                var bits=active_mask;
                while(bits!=0u){
                    let i=firstTrailingBit(bits);
                    bits &= bits-1u;
                    summed+=medium(i,(pos-lows[i])*scales[i]);
                }
                if(summed.w>1e-6){
                    let opacity=1-exp(-summed.w*ds);
                    light+=trans*opacity*summed.rgb/summed.w;
                    trans*=1-opacity;
                    if(trans<0.012){break;}
                }
            }
        }
        t=next_t;
    }
    return vec4f(light,1-trans);
}
