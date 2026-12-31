// Adaptive Textured Surface Mesh Shader (Tier 2):
// Renders smooth continuous regions of a single-image wallpaper in 1 pass (~1× overdraw,
// native hardware Early-Z, 100% original CG lineart sharpness), sharing the exact same
// depth & world-space unprojection as compute-projected 3DGS cliff/infill splats.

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

@group(0) @binding(0) var<uniform> u: SplatUniforms;
@group(0) @binding(1) var color_tex: texture_2d<f32>;
@group(0) @binding(2) var color_sampler: sampler;

struct VsIn {
    @location(0) uv_depth: vec4<f32>, // xy = uv, z = raw_depth
};

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) raw_depth: f32,
    @location(2) world_pos: vec3<f32>,
};

@vertex
fn vs_mesh(in: VsIn) -> VsOut {
    let uv = in.uv_depth.xy;
    let raw_depth = in.uv_depth.z;
    let tex_aspect = u.tex_size.x / max(u.tex_size.y, 1.0);
    let sx = (uv.x - 0.5) * tex_aspect;
    let sy = 0.5 - uv.y;
    let base_dist = max(u.eye_pos.w, 0.5);

    var world_pos: vec3<f32>;
    if (u.is_ortho == 0u) {
        let d_floor = 0.10;
        let disp = d_floor + (1.0 - d_floor) * raw_depth;
        let true_ray_scale = clamp(0.55 / max(disp, 0.05), 0.10, 6.5);
        let relief = clamp(u.strength / 0.055, 0.0, 2.0);
        let ray_scale = mix(1.0, true_ray_scale, min(relief, 1.0))
            * select(1.0, pow(true_ray_scale, (relief - 1.0) * 0.45), relief > 1.0);
        world_pos = vec3<f32>(sx * ray_scale, sy * ray_scale, base_dist * (1.0 - ray_scale));
    } else {
        let z_world = (raw_depth - 0.5) * u.strength * 14.0;
        world_pos = vec3<f32>(sx, sy, z_world);
    }

    let view_pos = u.view * vec4<f32>(world_pos, 1.0);
    var clip = u.proj * view_pos;
    if (u.is_ortho == 0u && (-view_pos.z <= 0.005 || clip.w <= 0.005)) {
        clip = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    } else {
        let lin_z = clamp((-view_pos.z - 0.005) / 24.0, 0.0, 1.0);
        clip.z = clamp(lin_z * 0.48, 0.0, 0.499) * clip.w;
    }

    var out: VsOut;
    out.pos = clip;
    out.uv = uv;
    out.raw_depth = raw_depth;
    out.world_pos = world_pos;
    return out;
}

@fragment
fn fs_mesh(in: VsOut) -> @location(0) vec4<f32> {
    let sampled = textureSample(color_tex, color_sampler, in.uv);
    if (sampled.a < 0.05) {
        discard;
    }

    var rgb = sampled.rgb; // Rgba8UnormSrgb converts automatically to linear!
    if (u.display_mode == 1u) {
        let d = in.raw_depth;
        rgb = vec3<f32>(d, pow(d, 1.2) * 0.85, 1.0 - d * 0.35);
    } else if (u.display_mode == 2u) {
        // Screen-space Y runs top-to-bottom while world Y runs bottom-to-top, so
        // cross(dpdy, dpdx) points outward (+Z) to match splat_project.wgsl.
        let n = normalize(cross(dpdy(in.world_pos), dpdx(in.world_pos)) + vec3<f32>(0.0, 0.0, 1e-6));
        rgb = n * 0.5 + vec3<f32>(0.5);
    }

    return vec4<f32>(rgb, 1.0);
}
