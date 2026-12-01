// Screen-space bounds of the oriented jet box, plus the far/eye-plane guards
// used by the other fluid volumes. JetControls and the group binding come from
// jet_draw.wgsl, which is concatenated before this file.
@vertex fn vs_main(@builtin(vertex_index) vertex:u32) -> @builtin(position) vec4f {
    // Live bound is the visible alpha, not the fuel feed: a released jet still fades on screen.
    if(jet.clock.w<=0.0){return vec4f(0,0,0,1);}
    let origin=jet.origin.xyz;
    let forward=jet.forward.xyz;
    let length=jet.forward.w;
    let half_width=jet.right.w;
    var bounds_min=vec2f(1);
    var bounds_max=vec2f(-1);
    var common_plane=63u;
    var crosses_eye=false;
    for(var i=0u;i<8u;i++){
        let tip=select(0.0,1.0,(i&4u)!=0u);
        let sx=select(-1.0,1.0,(i&1u)!=0u);
        let sy=select(-1.0,1.0,(i&2u)!=0u);
        let world=origin+jet.right.xyz*(sx*half_width)+jet.up.xyz*(sy*half_width)+forward*(tip*length);
        let clip=raa_frame.view_proj*vec4f(world,1);
        var outside=select(0u,1u,clip.x < -clip.w) | select(0u,2u,clip.x > clip.w);
        outside|=select(0u,4u,clip.y < -clip.w) | select(0u,8u,clip.y > clip.w);
        outside|=select(0u,16u,clip.z < 0) | select(0u,32u,clip.z > clip.w);
        common_plane&=outside;
        if(clip.w<=0.0001){crosses_eye=true;}
        else{
            let ndc=clip.xy/clip.w;
            bounds_min=min(bounds_min,ndc);bounds_max=max(bounds_max,ndc);
        }
    }
    if(common_plane!=0u){return vec4f(0,0,0,1);}
    if(crosses_eye){bounds_min=vec2f(-1);bounds_max=vec2f(1);}
    if(any(bounds_max<bounds_min)){return vec4f(0,0,0,1);}
    let corners=array<vec2f,6>(vec2f(0,0),vec2f(1,0),vec2f(1,1),
                               vec2f(0,0),vec2f(1,1),vec2f(0,1));
    let pos=mix(max(bounds_min,vec2f(-1)),min(bounds_max,vec2f(1)),corners[vertex]);
    return vec4f(pos,0,1);
}
