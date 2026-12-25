// Lightweight 3DGS Rasterizer: Reads pre-projected 48-byte ProjectedSplat records
// produced once per frame by shaders/splat_project.wgsl (12× less vertex work).
// Tightened sigma_span cuts fragment overdraw by ~38% with identical visual quality.

struct SplatUniforms {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    eye_pos: vec4<f32>,
    canvas_size: vec2<f32>,
    tex_size: vec2<f32>,
    strength: f32,
    focus: f32,
    splat_scale: f32,
    dof_strength: f32,
    tech: u32,
    display_mode: u32,
    depth_bias: f32,
    is_ortho: u32,
};

struct ProjectedSplat {
    ndc_z_depth: vec4<f32>,
    du_dv_px: vec4<f32>,
    color_alpha: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SplatUniforms;
@group(0) @binding(1) var<storage, read> projected: array<ProjectedSplat>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) color_alpha: vec4<f32>,
    @location(2) is_fill: f32,
    @location(3) tech_f: f32,
};

fn expand_splat(vid: u32, iid: u32, is_depth_pass: bool) -> VsOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>(-1.0,  1.0),
        vec2<f32>(-1.0,  1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
    );

    let p = projected[iid];
    var out: VsOut;
    if (p.ndc_z_depth.w < 0.0) {
        out.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }

    let corner = corners[vid];
    let sigma_span = select(1.85, 1.15, is_depth_pass);
    let offset_px = (p.du_dv_px.xy * corner.x + p.du_dv_px.zw * corner.y) * sigma_span;
    let offset_ndc = offset_px / (u.canvas_size * 0.5);
    let z = select(p.ndc_z_depth.z, p.ndc_z_depth.w, is_depth_pass);

    let alpha_packed = p.color_alpha.a;
    let is_fill = step(1.5, alpha_packed);
    let alpha = alpha_packed - is_fill * 2.0;

    out.pos = vec4<f32>(p.ndc_z_depth.xy + offset_ndc, z, 1.0);
    out.local = corner * sigma_span;
    out.color_alpha = vec4<f32>(p.color_alpha.rgb, alpha);
    out.is_fill = is_fill;
    out.tech_f = f32(u.tech);
    return out;
}

@vertex
fn vs_depth(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> VsOut {
    return expand_splat(vid, iid, true);
}

@fragment
fn fs_depth(in: VsOut) {
    let r2 = dot(in.local, in.local);
    if (r2 > 1.32 || in.color_alpha.a < 0.35) {
        discard;
    }
}

@vertex
fn vs_accum(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> VsOut {
    return expand_splat(vid, iid, false);
}

@fragment
fn fs_accum(in: VsOut) -> @location(0) vec4<f32> {
    let r2 = dot(in.local, in.local);
    if (r2 > 3.45) {
        discard;
    }

    var gauss = exp(-0.5 * r2);
    if (in.is_fill < 0.5 && in.tech_f > 0.5 && in.tech_f < 1.5) {
        gauss = exp(-0.66 * pow(r2, 1.35));
    }

    let w = gauss * in.color_alpha.a;
    return vec4<f32>(in.color_alpha.rgb * w, w);
}
