// A box entirely beyond one homogeneous clip plane covers no pixel. A box
// crossing the eye plane has an unbounded projection, so retain the full view.
@vertex fn vs_main(@builtin(vertex_index) vertex:u32) -> @builtin(position) vec4f {
    var bounds_min=vec2f(1);
    var bounds_max=vec2f(-1);
    for(var i=0u;i<5u;i++){
        if(fluid.sources[i].w<=0){continue;}
        let size=domain_size(i);
        let origin=domain_low(i,size);
        var common_plane=63u;
        var crosses_eye=false;
        var lo=vec2f(1);
        var hi=vec2f(-1);
        for(var corner=0u;corner<8u;corner++){
            let unit=vec3f(f32(corner&1u),f32((corner>>1u)&1u),f32(corner>>2u));
            let clip=raa_frame.view_proj*vec4f(origin+size*unit,1);
            var outside=select(0u,1u,clip.x < -clip.w) | select(0u,2u,clip.x > clip.w);
            outside|=select(0u,4u,clip.y < -clip.w) | select(0u,8u,clip.y > clip.w);
            outside|=select(0u,16u,clip.z < 0) | select(0u,32u,clip.z > clip.w);
            common_plane&=outside;
            if(clip.w<=0.0001){crosses_eye=true;}
            else{
                let ndc=clip.xy/clip.w;
                lo=min(lo,ndc);hi=max(hi,ndc);
            }
        }
        if(common_plane!=0u){continue;}
        if(crosses_eye){lo=vec2f(-1);hi=vec2f(1);}
        bounds_min=min(bounds_min,lo);
        bounds_max=max(bounds_max,hi);
    }
    if(any(bounds_max<bounds_min)){return vec4f(0,0,0,1);}
    let corners=array<vec2f,6>(vec2f(0,0),vec2f(1,0),vec2f(1,1),
                               vec2f(0,0),vec2f(1,1),vec2f(0,1));
    let pos=mix(max(bounds_min,vec2f(-1)),min(bounds_max,vec2f(1)),corners[vertex]);
    return vec4f(pos,0,1);
}
