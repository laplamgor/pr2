// Pass 3 Resolve Shader: Normalizes accumulated linear Rgba16Float buffer
// into crisp premultiplied alpha RGBA, with optional:
// - Depth-aware Screen-Space Depth of Field (SS DoF) using the hardware Depth32Float buffer
// - Linear -> sRGB encoding when the target format is non-sRGB (e.g. iced_wgpu Bgra8Unorm).

struct ResolveUniforms {
    encode_srgb: u32,
    ss_dof: u32,
    is_ortho: u32,
    _pad0: u32,
    focus_view_z: f32,
    dof_strength: f32,
    canvas_size: vec2<f32>,
};

@group(0) @binding(0) var accum_tex: texture_2d<f32>;
@group(0) @binding(1) var accum_sampler: sampler;
@group(0) @binding(2) var<uniform> resolve_u: ResolveUniforms;
@group(0) @binding(3) var depth_tex: texture_depth_2d;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

fn linear_to_srgb_ch(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    return select(
        1.055 * pow(x, 1.0 / 2.4) - 0.055,
        x * 12.92,
        x <= 0.0031308,
    );
}

fn linear_to_srgb(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        linear_to_srgb_ch(rgb.r),
        linear_to_srgb_ch(rgb.g),
        linear_to_srgb_ch(rgb.b),
    );
}

fn sample_view_z(uv: vec2<f32>) -> f32 {
    let dim = vec2<i32>(textureDimensions(depth_tex));
    let px = clamp(vec2<i32>(uv * vec2<f32>(dim)), vec2<i32>(0), dim - vec2<i32>(1));
    let d = textureLoad(depth_tex, px, 0);
    if (d >= 0.999) {
        return 24.0;
    }
    if (d < 0.52) {
        return (d / 0.48) * 24.0 + 0.005;
    }
    let t = clamp((d - 0.55) / 0.40, 0.0, 1.0);
    return mix(1.2, 16.0, t);
}

fn fetch_lin_rgba(uv: vec2<f32>) -> vec4<f32> {
    let acc = textureSampleLevel(accum_tex, accum_sampler, uv, 0.0);
    if (acc.a <= 1e-4) {
        return vec4<f32>(0.0);
    }
    let rgb_lin = acc.rgb / max(acc.a, 1e-5);
    let alpha = smoothstep(0.0, 0.42, acc.a);
    return vec4<f32>(rgb_lin, alpha);
}

fn compute_coc_px(view_z: f32) -> f32 {
    let rel = abs(view_z - resolve_u.focus_view_z) / max(resolve_u.focus_view_z, 0.35);
    return clamp(rel * resolve_u.dof_strength * 30.0, 0.0, 18.0);
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var p = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(-1.0,  1.0),
        vec2<f32>( 3.0,  1.0),
    );
    var out: VsOut;
    let xy = p[vid];
    out.pos = vec4<f32>(xy, 0.0, 1.0);
    out.uv = vec2<f32>((xy.x + 1.0) * 0.5, (1.0 - xy.y) * 0.5);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let center = fetch_lin_rgba(in.uv);
    if (center.a <= 1e-4) {
        return vec4<f32>(0.0);
    }

    var rgb_lin = center.rgb;

    // Depth-aware Screen-Space Depth of Field (16-tap Vogel spiral disc).
    if (resolve_u.ss_dof == 1u) {
        let z_c = sample_view_z(in.uv);
        let coc_c = compute_coc_px(z_c);
        if (coc_c > 0.6) {
            let inv_canvas = 1.0 / max(resolve_u.canvas_size, vec2<f32>(1.0));
            let hash = fract(sin(dot(in.pos.xy, vec2<f32>(12.9898, 78.233))) * 43758.5453);
            let rot_ang = hash * 6.2831853;
            var sum_rgb = center.rgb;
            var sum_w = 1.0;
            let golden = 2.39996323;
            for (var i = 1; i <= 16; i = i + 1) {
                let fi = f32(i);
                let r = sqrt(fi / 16.0) * coc_c;
                let theta = fi * golden + rot_ang;
                let uv_s = clamp(
                    in.uv + vec2<f32>(cos(theta), sin(theta)) * r * inv_canvas,
                    vec2<f32>(0.001),
                    vec2<f32>(0.999),
                );
                let s = fetch_lin_rgba(uv_s);
                if (s.a <= 1e-3) {
                    continue;
                }
                let z_s = sample_view_z(uv_s);
                let coc_s = compute_coc_px(z_s);
                var w = s.a;
                if (z_s < z_c - 0.10 && coc_s < coc_c * 0.5) {
                    w *= 0.08;
                }
                let luma = dot(s.rgb, vec3<f32>(0.299, 0.587, 0.114));
                w *= 1.0 + luma * luma * 0.35;
                sum_rgb += s.rgb * w;
                sum_w += w;
            }
            rgb_lin = sum_rgb / max(sum_w, 1e-4);
        }
    }

    var rgb = rgb_lin;
    if (resolve_u.encode_srgb == 1u) {
        rgb = linear_to_srgb(rgb_lin);
    }
    return vec4<f32>(rgb * center.a, center.a);
}
