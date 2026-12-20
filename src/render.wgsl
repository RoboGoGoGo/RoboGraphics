struct Camera {
    view: mat4x4f,
    light_view: mat4x4f,
    eye: vec4f,
    forward: vec4f,
    sun: vec4f,
    key: vec4f,
    sky: vec4f,
    ground: vec4f,
    fill: vec4f,
}
@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var shadow_map: texture_depth_2d;
@group(0) @binding(2) var shadow_sampler: sampler_comparison;

struct Vertex {
    @location(0) p: vec3f,
    @location(1) n: vec3f,
    @location(2) x: vec4f,
    @location(3) y: vec4f,
    @location(4) z: vec4f,
    @location(5) center: vec4f,
    @location(6) paint: vec4f,
    @location(7) surface: vec4f,
}

struct Varying {
    @builtin(position) clip: vec4f,
    @location(0) world: vec3f,
    @location(1) normal: vec3f,
    @location(2) local: vec3f,
    @location(3) @interpolate(flat) paint: vec4f,
    @location(4) @interpolate(flat) surface: vec4f,
}

fn rotate(v: Vertex) -> mat3x3f {
    return mat3x3f(v.x.xyz,v.y.xyz,v.z.xyz);
}

struct Shadow {
    @builtin(position) clip: vec4f,
    @location(0) @interpolate(flat) finish: f32,
}

// Screen-door coverage. One visibility decision for every sensor attachment.
fn covered(p: vec2f, finish:f32, alpha:f32) -> bool {
    let coverage = (1. - 2.*fract(finish))*alpha;
    let threshold = fract(52.982*fract(dot(floor(p),vec2f(.06711056,.00583715))));
    return coverage > threshold;
}

@vertex fn light_vertex(v: Vertex) -> Shadow {
    return Shadow(camera.light_view * vec4f(rotate(v) * v.p + v.center.xyz, 1.),v.surface.z);
}

@fragment fn light_fragment(v:Shadow) {
    if (!covered(v.clip.xy,v.finish,1.)) { discard; }
}

fn to_camera(v: Vertex) -> Varying {
    var o: Varying;
    o.world = rotate(v) * v.p + v.center.xyz;
    o.clip = camera.view * vec4f(o.world, 1.);
    o.normal = rotate(v) * v.n;
    o.local = v.p;
    o.paint = v.paint;
    o.surface = v.surface;
    return o;
}

fn visibility(p:vec3f, n:vec3f) -> f32 {
    let texel = 1. / f32(textureDimensions(shadow_map).x);
    let light = camera.light_view * vec4f(p + n * camera.forward.w * texel, 1.);
    let uv = light.xy * vec2f(.5,-.5) + .5;
    if (any(uv < vec2f(0.)) || any(uv > vec2f(1.)) || light.z < 0. || light.z > 1.) {return 1.;}
    var s = 0.;
    for (var i = -1; i<=1; i++) {
        for (var j = -1; j<=1; j++) {
            s += textureSampleCompareLevel(shadow_map,shadow_sampler,uv+vec2f(f32(i),f32(j))*camera.key.w*texel, light.z-.00007);
        }
    }
    return s / 9.;
}

fn hash(p:vec2f) -> f32 {
    var q = fract(p.xyx * vec3f(.1031,.11369,.13787));
    q += dot(q,q.yzx + 19.19);
    return fract((q.x+q.y)*q.z);
}

fn noise(x:vec2f) -> f32 {
    let cell = floor(x);
    let f = fract(x);
    let u = f*f*(3.-2.*f);
    return mix(mix(hash(cell),hash(cell+vec2f(1.,0.)),u.x),
               mix(hash(cell+vec2f(0.,1.)),hash(cell+vec2f(1.)),u.x),u.y);
}

// Local material coordinates keep the finish attached to a moving part.
fn grain(p:vec3f, kind:f32, scale:f32) -> f32 {
    if (kind < .5) {return 1.;}
    var uv = vec2f(p.x+p.y,p.z)*scale;
    if (kind < 2.5) {
        if(kind > 1.5){uv = uv.yx;}
        let bend = noise(uv*vec2f(28.,12.))*.006 + noise(uv*57.)*.0009;
        let g = vec2f(uv.x+bend,uv.y);
        let broad = noise(g*vec2f(120.,11.));
        let fiber = noise(g*vec2f(1100.,36.));
        return .60 + .43*broad + .35*fiber + .10*sin(1900.*g.x + 9.*broad);
    }
    let st = vec2f(p.x+.33*p.z,p.y+p.z)*scale;
    if(kind<3.5) {return .84+.32*noise(st*vec2f(18.,1900.));}
    if(kind<4.5) {return .77 + .25*noise(st*19.) + .19*noise(st*960.);}
    if(kind<5.5) {
        let weave=sin(2300.*st.x)*sin(2300.*st.y);
        return .91+.18*weave+.18*noise(st*530.);
    }
    return .88+.24*noise(st*1400.);
}

// Approximate sky and studio softboxes for image-independent specular reflections.
fn studio(ray:vec3f, rough:f32)->vec3f {
    let c=cos(camera.ground.w);
    let s=sin(camera.ground.w);
    let d=vec3f(c*ray.x-s*ray.y,s*ray.x+c*ray.y,ray.z);
    let sky = mix(camera.ground.rgb*vec3f(.085,.071,.065)/vec3f(.13,.11,.10),
                  camera.sky.rgb*vec3f(.52,.64,.79)/vec3f(.51,.58,.71),smoothstep(-.35,.45,d.z));
    let band = smoothstep(.78-.5*rough, .92, abs(d.x)) * smoothstep(-.6,.2,d.z);
    let strip = smoothstep(.88-rough*.4,.99,dot(d,normalize(vec3f(-.32,-.85,.42))));
    return camera.sky.w*(sky + (1.-rough)*(1.75*band+3.*strip));
}

struct Frame {
    @location(0) color:vec4f,
    @location(1) depth:f32,
    @location(2) id:u32,
    @location(3) normal:vec4f,
}

@vertex fn vertex(v:Vertex) -> Varying {return to_camera(v);}

@fragment fn fragment(v: Varying) -> Frame {
    if (!covered(v.clip.xy,v.surface.z,1.)) { discard; }
    return shade(v,vec3f(1.),vec2f(1.));
}

fn shade(v: Varying, albedo:vec3f, params:vec2f) -> Frame {
    let view = select(normalize(camera.eye.xyz - v.world),-camera.forward.xyz,camera.view[3][3]==1. && all(vec3f(camera.view[0][3],camera.view[1][3],camera.view[2][3])==vec3f(0.)));
    var n = normalize(v.normal);
    if (dot(n,view)<0.) {n = -n;}
    let l = camera.sun.xyz;
    let h = normalize(l+view);
    let nl = max(0.,dot(n,l));
    let nv = max(.001,dot(n,view));
    let nh = max(0.,dot(n,h));
    let vh = clamp(dot(view,h),0.,1.);
    let rough = max(.05,v.surface.x*params.x);
    let metal = v.surface.y*params.y;
    let base = albedo * v.paint.xyz * grain(v.local,floor(v.surface.z)%8.,v.surface.w);
    let f0 = mix(vec3f(.04),base,metal);
    // Cook-Torrance BRDF with GGX distribution and Schlick masking and Fresnel.
    let a = rough*rough;
    let a2 = a*a;
    let k = (rough+1.)*(rough+1.)/8.;
    let q = nh*nh*(a2-1.)+1.;
    let distribution = a2/(3.14159265*q*q);
    let mask = 1./(4.*mix(nv,1.,k)*mix(nl,1.,k));
    let f = f0 + (1.-f0)*pow(1.-vh,5.);
    let diffuse = base*(1.-metal);
    let direct = ((1.-f)*diffuse/3.14159265 + f*distribution*mask)*nl*camera.sun.w;
    let ambient = mix(camera.ground.rgb,camera.sky.rgb,n.z*.5+.5) + camera.fill.rgb * max(0.,dot(n,normalize(vec3f(-l.xy,0.35))));
    let reflected = studio(reflect(-view,n),rough)*(f0+(1.-f0)*pow(1.-nv,5.));
    var shadow = 1.;
    if (camera.forward.w > 0.) {shadow = visibility(v.world,n);}
    let indirect = (diffuse*ambient+reflected) * mix(.42,1.,mix(1.,shadow,smoothstep(0.,.48,nl)));
    let radiance = (direct*shadow*camera.key.rgb+indirect)*camera.eye.w;
    let tone = (radiance*(2.51*radiance+.03))/(radiance*(2.43*radiance+.59)+.14);
    var out:Frame;
    out.color = vec4f(pow(clamp(tone,vec3f(0.),vec3f(1.)),vec3f(1./2.2)),1.);
    out.depth = dot(v.world-camera.eye.xyz,camera.forward.xyz);
    out.id = u32(v.paint.w);
    out.normal = vec4f(n*.5+.5,1.);
    return out;
}


@group(1) @binding(0) var albedo_map: texture_2d<f32>;
@group(1) @binding(1) var surface_sampler: sampler;
@group(1) @binding(2) var properties_map: texture_2d<f32>;

struct Textured {
    @builtin(position) clip: vec4f,
    @location(0) world: vec3f,
    @location(1) normal: vec3f,
    @location(2) local: vec3f,
    @location(3) @interpolate(flat) paint: vec4f,
    @location(4) @interpolate(flat) surface: vec4f,
    @location(5) uv: vec2f,
}

@vertex fn textured_vertex(v:Vertex,@location(8) uv:vec2f) -> Textured {
    let o=to_camera(v);
    return Textured(o.clip,o.world,o.normal,o.local,o.paint,o.surface,uv);
}

@fragment fn textured_fragment(v:Textured) -> Frame {
    let color=textureSample(albedo_map,surface_sampler,v.uv);
    let rm=textureSample(properties_map,surface_sampler,v.uv).gb;
    if (!covered(v.clip.xy,v.surface.z,select(step(.5,color.a),color.a,v.surface.z>=8.))) { discard; }
    return shade(Varying(v.clip,v.world,v.normal,v.local,v.paint,v.surface),color.rgb,rm);
}

struct Mask {
    @builtin(position) clip: vec4f,
    @location(0) uv: vec2f,
    @location(1) @interpolate(flat) finish:f32,
}

@vertex fn mask_vertex(v:Vertex,@location(8) uv:vec2f) -> Mask {
    return Mask(camera.light_view * vec4f(rotate(v) * v.p + v.center.xyz,1.),uv,v.surface.z);
}

@fragment fn mask_fragment(v:Mask) {
    let alpha=textureSample(albedo_map,surface_sampler,v.uv).a;
    if (!covered(v.clip.xy,v.finish,select(step(.5,alpha),alpha,v.finish>=8.))) { discard; }
}
