// One indirect draw record per placement, in the original depth tie order.
struct View {
    vp: mat4x4f,
    rest: array<vec4f,11>,
    span: vec4f, // first placement, count, pixel threshold, view height
}
struct Item { model: mat4x4f, paint: vec4f, material: vec4f }
struct Bound { low: vec4f, high: vec4f, ranges: vec4u }
@group(0) @binding(0) var<storage,read> views:array<View>;
@group(0) @binding(1) var<storage,read> items:array<Item>;
@group(0) @binding(2) var<storage,read> bounds:array<Bound>;
@group(0) @binding(3) var<storage,read_write> draws:array<vec4u>;

@compute @workgroup_size(64)
fn cull(@builtin(global_invocation_id) id:vec3u) {
    let span=views[id.y].span;
    if (id.x>=u32(span.y)) {return;}
    let index=u32(span.x)+id.x;
    let item=bounds[index];
    let vp=views[id.y].vp;
    let m=vp*items[index].model;
    let c=m*vec4f((item.high.xyz+item.low.xyz)*.5,1.);
    let h=(item.high.xyz-item.low.xyz)*.5;
    let r=abs(m[0])*h.x+abs(m[1])*h.y+abs(m[2])*h.z;
    // Conservative interval test for WebGPU clip space, including eye crossings.
    let w=c.w+r.w+1e-5;
    let visible=all(abs(c.xy)<=vec2f(w)+r.xy) && c.z+r.z>=-1e-5 && c.z-r.z<=w;
    let pixels=(r.y+r.w)*span.w/max(1e-6,c.w-r.w);
    let coarse=item.ranges.w>0u && c.w>r.w && pixels<span.z;
    let draw=select(item.ranges.xy,item.ranges.zw,coarse);
    draws[u32(views[id.y].rest[10].w)+id.x]=vec4u(draw.y,u32(visible),draw.x,index);
}
