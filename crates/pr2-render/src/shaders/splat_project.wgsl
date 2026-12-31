// Compute Projection Prepass: Projects & frustum-culls every 3D Gaussian Splat
// EXACTLY ONCE per frame (instead of 12× per splat in vertex shaders).
// Output: compact 48-byte ProjectedSplat array read by vs_depth & vs_accum.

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

struct GaussianSplat {
    pos_alpha: vec4<f32>,
    u_axis_depth: vec4<f32>,
    v_axis_scale: vec4<f32>,
    color_flags: vec4<f32>,
};

struct ProjectedSplat {
    ndc_z_depth: vec4<f32>, // xy = ndc_c, z = base_z, w = depth_pass_z (< 0.0 if culled)
    du_dv_px: vec4<f32>,    // xy = du_px, zw = dv_px
    color_alpha: vec4<f32>, // rgb = linear color (display_mode baked), a = alpha (+2.0 if infill)
};

@group(0) @binding(0) var<uniform> u: SplatUniforms;
@group(0) @binding(1) var<storage, read> splats: array<GaussianSplat>;
@group(0) @binding(2) var<storage, read_write> projected: array<ProjectedSplat>;

fn project_clip(p: vec3<f32>) -> vec4<f32> {
    return u.proj * (u.view * vec4<f32>(p, 1.0));
}

@compute @workgroup_size(64)
fn cs_project(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= arrayLength(&splats)) {
        return;
    }

    let s = splats[idx];
    let raw_depth = s.u_axis_depth.w;
    let cell_size = max(1.0, s.v_axis_scale.w);
    let flags = s.color_flags.w;
    let is_world3d = flags > 1.5;
    let is_fill = select(0.0, 1.0, flags > 0.5 && !is_world3d);

    let base_dist = max(u.eye_pos.w, 0.5);
    var world_pos: vec3<f32>;
    var u_axis = s.u_axis_depth.xyz;
    var v_axis = s.v_axis_scale.xyz;

    if (is_world3d) {
        // Transform is baked into u.view = V * M on the CPU.
        world_pos = s.pos_alpha.xyz;
    } else if (u.is_ortho == 0u) {
        let d_floor = 0.10;
        let disp = d_floor + (1.0 - d_floor) * raw_depth;
        let true_ray_scale = clamp(0.55 / max(disp, 0.05), 0.10, 6.5);
        let relief = clamp(u.strength / 0.055, 0.0, 2.0);
        let ray_scale = mix(1.0, true_ray_scale, min(relief, 1.0))
            * select(1.0, pow(true_ray_scale, (relief - 1.0) * 0.45), relief > 1.0);
        world_pos = vec3<f32>(
            s.pos_alpha.x * ray_scale,
            s.pos_alpha.y * ray_scale,
            base_dist * (1.0 - ray_scale),
        );
        u_axis *= ray_scale;
        v_axis *= ray_scale;
    } else {
        let z_world = (raw_depth - 0.5) * u.strength * 14.0;
        world_pos = vec3<f32>(s.pos_alpha.x, s.pos_alpha.y, z_world);
    }

    let view_pos = u.view * vec4<f32>(world_pos, 1.0);
    let clip_c = u.proj * view_pos;
    if (u.is_ortho == 0u && (-view_pos.z <= 0.005 || clip_c.w <= 0.005)) {
        projected[idx].ndc_z_depth = vec4<f32>(0.0, 0.0, 0.0, -1.0);
        return;
    }

    let inv_w = 1.0 / max(clip_c.w, 1e-4);
    let ndc_c = clip_c.xy * inv_w;
    if (abs(ndc_c.x) > 1.35 || abs(ndc_c.y) > 1.35) {
        projected[idx].ndc_z_depth = vec4<f32>(0.0, 0.0, 0.0, -1.0);
        return;
    }

    let clip_u = project_clip(world_pos + u_axis);
    let clip_v = project_clip(world_pos + v_axis);
    let half_canvas = u.canvas_size * 0.5;
    var du_px = ((clip_u.xy / max(clip_u.w, 1e-4)) - ndc_c) * half_canvas;
    var dv_px = ((clip_v.xy / max(clip_v.w, 1e-4)) - ndc_c) * half_canvas;

    if (is_world3d) {
        // True 3D ellipsoid -> 2D EWA covariance eigen-decomposition.
        let w_axis = normalize(cross(u_axis, v_axis) + vec3<f32>(0.0, 0.0, 1e-6)) * s.u_axis_depth.w;
        let clip_w = project_clip(world_pos + w_axis);
        let dw_px = ((clip_w.xy / max(clip_w.w, 1e-4)) - ndc_c) * half_canvas;

        let cov_a = du_px.x * du_px.x + dv_px.x * dv_px.x + dw_px.x * dw_px.x + 0.3;
        let cov_b = du_px.x * du_px.y + dv_px.x * dv_px.y + dw_px.x * dw_px.y;
        let cov_c = du_px.y * du_px.y + dv_px.y * dv_px.y + dw_px.y * dw_px.y + 0.3;

        let mid = 0.5 * (cov_a + cov_c);
        let diff = 0.5 * (cov_a - cov_c);
        let det_term = sqrt(max(0.0, diff * diff + cov_b * cov_b));
        let lam1 = mid + det_term;
        let lam2 = mid - det_term;
        let r1 = sqrt(max(0.1, lam1));
        let r2 = sqrt(max(0.1, lam2));

        var e1: vec2<f32>;
        if (abs(cov_b) < 1e-5) {
            e1 = select(vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), cov_a >= cov_c);
        } else {
            e1 = normalize(vec2<f32>(cov_b, lam1 - cov_a));
        }
        let e2 = vec2<f32>(-e1.y, e1.x);
        du_px = e1 * r1;
        dv_px = e2 * r2;
    }

    let scale = max(0.35, u.splat_scale);
    du_px *= scale;
    dv_px *= scale;

    // Clamp projected axis length so near-plane splats never stall the rasterizer.
    let max_axis_px = max(u.canvas_size.x, u.canvas_size.y) * 0.35;
    let raw_lu = length(du_px);
    if (raw_lu > max_axis_px) { du_px *= max_axis_px / raw_lu; }
    let raw_lv = length(dv_px);
    if (raw_lv > max_axis_px) { dv_px *= max_axis_px / raw_lv; }

    let len_u = length(du_px);
    let len_v = length(dv_px);
    if (!is_world3d && u.tech == 1u && is_fill < 0.5) {
        let min_axis = 0.35;
        if (len_u < min_axis) { du_px = normalize(du_px + vec2<f32>(1e-4, 0.0)) * min_axis; }
        if (len_v < min_axis) { dv_px = normalize(dv_px + vec2<f32>(0.0, 1e-4)) * min_axis; }
    }

    let lin_z = clamp((-view_pos.z - 0.005) / 24.0, 0.0, 1.0);
    var base_z: f32;
    var depth_z: f32;
    if (is_world3d) {
        base_z = clamp(lin_z * 0.48, 0.0, 0.499);
        depth_z = clamp(base_z + u.depth_bias * 0.48, 0.0, 0.9999);
    } else {
        let lod_z = log2(cell_size) * 0.00025;
        let base_z_real = clamp(lin_z * 0.48 + lod_z, 0.0, 0.499);
        let base_z_fill = clamp(0.55 + (1.0 - raw_depth) * 0.40 + lod_z, 0.55, 0.975);
        base_z = select(base_z_real, base_z_fill, is_fill > 0.5);
        let bias = select(
            u.depth_bias * 0.48 * (1.0 + 0.14 * log2(cell_size)),
            u.depth_bias * 1.1,
            is_fill > 0.5,
        );
        depth_z = clamp(base_z + bias, 0.0, 0.9999);
    }

    var rgb = s.color_flags.rgb;
    if (u.display_mode == 1u) {
        let d = select(raw_depth, 1.0 - lin_z, is_world3d);
        rgb = vec3<f32>(d, pow(d, 1.2) * 0.85, 1.0 - d * 0.35);
    } else if (u.display_mode == 2u) {
        let normal_w = normalize(cross(u_axis, v_axis) + vec3<f32>(0.0, 0.0, 1e-6));
        rgb = normal_w * 0.5 + vec3<f32>(0.5);
    }

    let alpha_packed = select(s.pos_alpha.w, s.pos_alpha.w + 2.0, is_fill > 0.5);
    projected[idx].ndc_z_depth = vec4<f32>(ndc_c, base_z, depth_z);
    projected[idx].du_dv_px = vec4<f32>(du_px, dv_px);
    projected[idx].color_alpha = vec4<f32>(rgb, alpha_packed);
}
