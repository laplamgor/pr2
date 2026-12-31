use bytemuck::{Pod, Zeroable};
use pr2_core::{Foreground3dAsset, InfillMode, LayerAsset};

/// 64-byte world-space oriented 3D Gaussian surfel (`flags = 0.0` real, `1.0` infill).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GaussianSplat {
    /// World `(x, y, z)` and opacity `a ∈ [0, 1]`.
    /// For depth-layer surfels, `z = 0.0` and actual relief Z is computed dynamically
    /// in `splat.wgsl` from `u_axis_depth[3]` so `strength`/`focus` sliders need zero rebuild.
    pub pos_alpha: [f32; 4],
    /// World tangent axis `u` (scaled by radius `rx`) and `raw_depth ∈ [0, 1]`.
    pub u_axis_depth: [f32; 4],
    /// World tangent axis `v` (scaled by radius `ry`) and quadtree `cell_size`.
    pub v_axis_scale: [f32; 4],
    /// Linear RGB color + `flags` (`0.0` = real surface, `1.0` = disocclusion infill).
    pub color_flags: [f32; 4],
}

pub const FLAG_REAL: f32 = 0.0;
pub const FLAG_INFILL: f32 = 1.0;
pub const FLAG_WORLD3D: f32 = 2.0;

/// Pack a normalized true-3DGS `.ply` foreground asset into `GaussianSplat` records
/// tagged with `FLAG_WORLD3D` for full 3D EWA covariance projection in `splat_project.wgsl`.
pub fn build_world3d_splats(fg: &Foreground3dAsset, max_splats: usize) -> Vec<GaussianSplat> {
    if fg.splats.is_empty() || max_splats == 0 {
        return Vec::new();
    }
    let total = fg.splats.len();
    let count = total.min(max_splats);
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let idx = if total > max_splats {
            (i as u64 * total as u64 / max_splats as u64) as usize
        } else {
            i
        };
        let s = &fg.splats[idx];
        out.push(GaussianSplat {
            pos_alpha: [s.pos[0], s.pos[1], s.pos[2], s.alpha],
            u_axis_depth: [s.u_axis[0], s.u_axis[1], s.u_axis[2], s.w_scale],
            v_axis_scale: [s.v_axis[0], s.v_axis[1], s.v_axis[2], 1.0],
            color_flags: [s.color[0], s.color[1], s.color[2], FLAG_WORLD3D],
        });
    }
    out
}

#[inline]
fn srgb_to_linear_u8(v: u8) -> f32 {
    let c = v as f32 / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn srgb_to_linear_f(v: f32) -> f32 {
    let c = (v / 255.0).clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn vec3_norm(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-8);
    [v[0] / len, v[1] / len, v[2] / len]
}

#[inline]
fn vec3_cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

struct BuildCtx<'a> {
    layer: &'a LayerAsset,
    w: usize,
    h: usize,
    tex_aspect: f32,
    world_per_px: f32,
    out: Vec<GaussianSplat>,
    base_stride: usize,
    /// Edge-snapped depth (no "flying pixel" values stranded mid-cliff).
    depth: Vec<f32>,
}

/// Window radius (px) used to detect depth cliffs.
const CLIFF_RADIUS: usize = 3;
/// Minimum normalized depth range inside the window to count as a cliff.
const CLIFF_RANGE: f32 = 0.05;
/// Difference between neighbours above which a central difference is a cliff, not a slope.
const CLIFF_STEP: f32 = 0.03;

/// Separable sliding-window min/max over a row-major buffer.
fn window_min_max(src: &[f32], w: usize, h: usize, r: usize) -> (Vec<f32>, Vec<f32>) {
    let mut hmin = vec![0.0f32; w * h];
    let mut hmax = vec![0.0f32; w * h];
    for y in 0..h {
        let row = &src[y * w..(y + 1) * w];
        for x in 0..w {
            let a = x.saturating_sub(r);
            let b = (x + r).min(w - 1);
            let (mut mn, mut mx) = (f32::MAX, f32::MIN);
            for &v in &row[a..=b] {
                mn = mn.min(v);
                mx = mx.max(v);
            }
            hmin[y * w + x] = mn;
            hmax[y * w + x] = mx;
        }
    }
    let mut vmin = vec![0.0f32; w * h];
    let mut vmax = vec![0.0f32; w * h];
    for y in 0..h {
        let a = y.saturating_sub(r);
        let b = (y + r).min(h - 1);
        for x in 0..w {
            let (mut mn, mut mx) = (f32::MAX, f32::MIN);
            for yy in a..=b {
                mn = mn.min(hmin[yy * w + x]);
                mx = mx.max(hmax[yy * w + x]);
            }
            vmin[y * w + x] = mn;
            vmax[y * w + x] = mx;
        }
    }
    (vmin, vmax)
}

/// Depth-edge snapping. Monocular depth nets (Depth Pro 2 included) output
/// anti-aliased silhouettes: pixels on a foreground/background boundary get an
/// *in-between* depth, so their splats float in empty space between the two
/// surfaces ("flying pixels") and show up as stray dots when the camera tilts.
/// Every pixel that sits clearly between the local min and max of a cliff is
/// snapped to whichever side it is closer to. Smooth slopes never reach the
/// cliff range, so real surface relief is untouched.
pub fn snap_depth_edges(raw: &[f32], w: usize, h: usize) -> Vec<f32> {
    let depth: Vec<f32> = raw.iter().map(|d| d.clamp(0.0, 1.0)).collect();
    if w < 3 || h < 3 {
        return depth;
    }
    let (mn, mx) = window_min_max(&depth, w, h, CLIFF_RADIUS);
    let mut out = depth.clone();
    for i in 0..w * h {
        let range = mx[i] - mn[i];
        if range < CLIFF_RANGE {
            continue;
        }
        let d = depth[i];
        let lo = d - mn[i];
        let hi = mx[i] - d;
        // Pixels already hugging one side keep their own relief.
        if lo < range * 0.15 || hi < range * 0.15 {
            continue;
        }
        out[i] = if lo < hi { mn[i] } else { mx[i] };
    }
    out
}

/// Cliff-aware derivative: across a discontinuity use the one-sided difference
/// on the smooth side so edge surfels are not tilted to bridge the gap.
#[inline]
fn cliff_aware_diff(dm: f32, d0: f32, dp: f32) -> f32 {
    let fwd = dp - d0;
    let bwd = d0 - dm;
    if (fwd - bwd).abs() > CLIFF_STEP {
        if fwd.abs() < bwd.abs() { fwd } else { bwd }
    } else {
        (fwd + bwd) * 0.5
    }
}

impl<'a> BuildCtx<'a> {
    #[inline]
    fn px_rgba(&self, x: usize, y: usize) -> [u8; 4] {
        let o = (y * self.w + x) * 4;
        [
            self.layer.color_rgba[o],
            self.layer.color_rgba[o + 1],
            self.layer.color_rgba[o + 2],
            self.layer.color_rgba[o + 3],
        ]
    }

    #[inline]
    fn px_depth(&self, x: usize, y: usize) -> f32 {
        self.depth[y * self.w + x]
    }

    #[inline]
    fn px_luma(&self, x: usize, y: usize) -> f32 {
        let c = self.px_rgba(x, y);
        (0.299 * c[0] as f32 + 0.587 * c[1] as f32 + 0.114 * c[2] as f32) / 255.0
    }

    #[inline]
    fn to_world_xy(&self, cx: f32, cy: f32) -> (f32, f32) {
        let wx = (cx / self.w as f32 - 0.5) * self.tex_aspect;
        let wy = 0.5 - cy / self.h as f32;
        (wx, wy)
    }

    /// Compute edge-flow tangent angle `[0, π)`, coherence `[0, 1]`, and depth gradients `(dgx, dgy)`.
    fn structure_tensor(&self, x0: usize, y0: usize, size: usize) -> (f32, f32, f32, f32) {
        let mut jxx = 0.0f32;
        let mut jxy = 0.0f32;
        let mut jyy = 0.0f32;
        let mut dgx_sum = 0.0f32;
        let mut dgy_sum = 0.0f32;
        let mut cnt = 0.0f32;

        let x_end = (x0 + size).min(self.w);
        let y_end = (y0 + size).min(self.h);

        for y in y0..y_end {
            let ym = y.saturating_sub(1);
            let yp = (y + 1).min(self.h - 1);
            for x in x0..x_end {
                let xm = x.saturating_sub(1);
                let xp = (x + 1).min(self.w - 1);

                let lx = (self.px_luma(xp, y) - self.px_luma(xm, y)) * 0.5;
                let ly = (self.px_luma(x, yp) - self.px_luma(x, ym)) * 0.5;
                let d0 = self.px_depth(x, y);
                let dx = cliff_aware_diff(self.px_depth(xm, y), d0, self.px_depth(xp, y));
                let dy = cliff_aware_diff(self.px_depth(x, ym), d0, self.px_depth(x, yp));

                let gx = lx + dx * 2.2;
                let gy = ly + dy * 2.2;

                jxx += gx * gx;
                jxy += gx * gy;
                jyy += gy * gy;
                dgx_sum += dx;
                dgy_sum += dy;
                cnt += 1.0;
            }
        }

        let inv = 1.0 / cnt.max(1.0);
        let dgx = dgx_sum * inv;
        let dgy = dgy_sum * inv;

        let trace = jxx + jyy;
        if trace < 1e-5 {
            return (0.0, 0.0, dgx, dgy);
        }
        let diff = jxx - jyy;
        let root = (diff * diff + 4.0 * jxy * jxy).sqrt();
        let coh = (root / trace).clamp(0.0, 1.0);
        let grad_angle = 0.5 * (2.0 * jxy).atan2(diff);
        let mut tangent_angle = grad_angle + std::f32::consts::FRAC_PI_2;
        if tangent_angle < 0.0 {
            tangent_angle += std::f32::consts::PI;
        }
        if tangent_angle >= std::f32::consts::PI {
            tangent_angle -= std::f32::consts::PI;
        }
        (tangent_angle, coh, dgx, dgy)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_leaf(
        &mut self,
        x0: usize,
        y0: usize,
        size: usize,
        mean_r: f32,
        mean_g: f32,
        mean_b: f32,
        mean_a: f32,
        mean_d: f32,
    ) {
        if mean_a < 8.0 {
            return;
        }
        let x_end = (x0 + size).min(self.w);
        let y_end = (y0 + size).min(self.h);
        let cx = (x0 as f32 + x_end as f32) * 0.5;
        let cy = (y0 as f32 + y_end as f32) * 0.5;
        let (wx, wy) = self.to_world_xy(cx, cy);

        let (angle, coh, dgx, dgy) = self.structure_tensor(x0, y0, size);

        let eff_size = (size * self.base_stride) as f32;
        let base_r_px = if size == 1 {
            0.54 * self.base_stride as f32
        } else {
            0.58 * eff_size
        };

        let edge_boost = if coh > 0.25 { (coh - 0.25) / 0.75 } else { 0.0 };
        let rx_w = (base_r_px * (1.0 + 0.42 * edge_boost)).clamp(0.35, 16.0) * self.world_per_px;
        let ry_w = (base_r_px * (1.0 - 0.24 * edge_boost)).clamp(0.32, 16.0) * self.world_per_px;

        // 2D image-space tangent & bitangent (Y flipped for world +Y up).
        let (sa, ca) = angle.sin_cos();
        let t2 = [ca, -sa];
        let b2 = [sa, ca];

        // True inverse-disparity 3D world-space surface derivative matching `perspective_ray_scale`:
        // z(d) = base_dist * (1 - 0.55 / disp), so dz/dd = base_dist * 0.55 * 0.90 / disp^2.
        let normal = if self.layer.has_real_depth {
            let disp = (0.10 + 0.90 * mean_d.clamp(0.0, 1.0)).max(0.10);
            let base_dist = 1.45f32;
            let dz_dd = base_dist * 0.55 * 0.90 / (disp * disp);
            let scale = (dz_dd / self.world_per_px.max(1e-5)) * 0.012;
            vec3_norm([
                (-dgx * scale).clamp(-3.2, 3.2),
                (dgy * scale).clamp(-3.2, 3.2),
                1.0,
            ])
        } else {
            [0.0, 0.0, 1.0]
        };

        // Compensate foreshortening on steep receding surfaces so angled surfels tile without gaps.
        let slope_boost = (1.0 / normal[2].max(0.32)).min(2.6);

        // Project 2D edge-flow axes onto the 3D surface tangent plane.
        let t_dot_n = t2[0] * normal[0] + t2[1] * normal[1];
        let u_dir = vec3_norm([
            t2[0] - normal[0] * t_dot_n,
            t2[1] - normal[1] * t_dot_n,
            -normal[2] * t_dot_n,
        ]);
        let v_dir = vec3_norm(vec3_cross(normal, u_dir));
        let flip = if v_dir[0] * b2[0] + v_dir[1] * b2[1] < 0.0 {
            -1.0
        } else {
            1.0
        };

        let u_axis = [
            u_dir[0] * rx_w * slope_boost,
            u_dir[1] * rx_w * slope_boost,
            u_dir[2] * rx_w * slope_boost,
        ];
        let v_axis = [
            v_dir[0] * ry_w * flip * slope_boost,
            v_dir[1] * ry_w * flip * slope_boost,
            v_dir[2] * ry_w * flip * slope_boost,
        ];

        self.out.push(GaussianSplat {
            pos_alpha: [wx, wy, 0.0, (mean_a / 255.0).clamp(0.0, 1.0)],
            u_axis_depth: [u_axis[0], u_axis[1], u_axis[2], mean_d.clamp(0.0, 1.0)],
            v_axis_scale: [v_axis[0], v_axis[1], v_axis[2], eff_size],
            color_flags: [
                srgb_to_linear_f(mean_r),
                srgb_to_linear_f(mean_g),
                srgb_to_linear_f(mean_b),
                FLAG_REAL,
            ],
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_fill_splat(
        &mut self,
        cx: f32,
        cy: f32,
        r_lin: f32,
        g_lin: f32,
        b_lin: f32,
        depth: f32,
        radius_px: f32,
        cell_size: f32,
    ) {
        let (wx, wy) = self.to_world_xy(cx, cy);
        let rw = radius_px * self.world_per_px;
        self.out.push(GaussianSplat {
            pos_alpha: [wx, wy, 0.0, 1.0],
            u_axis_depth: [rw, 0.0, 0.0, depth.clamp(0.0, 1.0)],
            v_axis_scale: [0.0, rw, 0.0, cell_size],
            color_flags: [r_lin, g_lin, b_lin, FLAG_INFILL],
        });
    }

    fn infill_scale(&self) -> f32 {
        (self.h as f32 / 900.0).max(1.0)
    }

    /// Multi-scale 4-level Push-Pull Gaussian pyramid background diffusion inpainting (`InfillMode::Diffusion`).
    /// Strictly samples valid background pixels and propagates smooth color + far depth
    /// into regions occluded behind foreground silhouettes.
    fn emit_diffusion_inpaint(&mut self) {
        let scale = self.infill_scale();
        let grid_div = (4.0 * scale).round().max(4.0) as usize;
        let gw = (self.w / grid_div).max(8);
        let gh = (self.h / grid_div).max(8);
        let n = gw * gh;

        // Sample depth & color into quarter-res grid.
        let mut depth_grid = vec![0.0f32; n];
        let mut color_grid = vec![[0.0f32; 3]; n];
        let mut valid_alpha = vec![false; n];

        for gy in 0..gh {
            let sy = ((gy * self.h) / gh).min(self.h - 1);
            for gx in 0..gw {
                let sx = ((gx * self.w) / gw).min(self.w - 1);
                let idx = gy * gw + gx;
                let c = self.px_rgba(sx, sy);
                if c[3] >= 8 {
                    valid_alpha[idx] = true;
                    depth_grid[idx] = self.px_depth(sx, sy);
                    color_grid[idx] = [
                        srgb_to_linear_u8(c[0]),
                        srgb_to_linear_u8(c[1]),
                        srgb_to_linear_u8(c[2]),
                    ];
                }
            }
        }

        // Mark pixels sitting on the foreground side of a steep depth cliff as occluded holes.
        // radius 4 in quarter-res ≈ 16 px in full-res.
        let win_r = 4isize;
        let mut hole_mask = vec![false; n];
        for gy in 0..gh {
            let y0 = (gy as isize - win_r).max(0) as usize;
            let y1 = (gy as isize + win_r).min(gh as isize - 1) as usize;
            for gx in 0..gw {
                let idx = gy * gw + gx;
                if !valid_alpha[idx] {
                    hole_mask[idx] = true;
                    continue;
                }
                let x0 = (gx as isize - win_r).max(0) as usize;
                let x1 = (gx as isize + win_r).min(gw as isize - 1) as usize;
                let mut d_min = depth_grid[idx];
                for yy in (y0..=y1).step_by(2) {
                    for xx in (x0..=x1).step_by(2) {
                        let j = yy * gw + xx;
                        if valid_alpha[j] && depth_grid[j] < d_min {
                            d_min = depth_grid[j];
                        }
                    }
                }
                if depth_grid[idx] - d_min > 0.045 {
                    hole_mask[idx] = true;
                }
            }
        }

        // Build 4-level push-pull pyramid: (r*w, g*w, b*w, d*w, w).
        type Level = (usize, usize, Vec<[f32; 5]>);
        let mut l0 = vec![[0.0f32; 5]; n];
        for i in 0..n {
            if !hole_mask[i] && valid_alpha[i] {
                let c = color_grid[i];
                l0[i] = [c[0], c[1], c[2], depth_grid[i], 1.0];
            }
        }
        let mut levels: Vec<Level> = vec![(gw, gh, l0)];

        // PUSH (downsample valid background colors & depths)
        for _ in 0..4 {
            let (pw, ph, ref prev) = *levels.last().unwrap();
            let nw = (pw / 2).max(1);
            let nh = (ph / 2).max(1);
            let mut next = vec![[0.0f32; 5]; nw * nh];
            for y in 0..nh {
                for x in 0..nw {
                    let mut acc = [0.0f32; 5];
                    for oy in 0..2 {
                        let py = (y * 2 + oy).min(ph - 1);
                        for ox in 0..2 {
                            let px = (x * 2 + ox).min(pw - 1);
                            let v = prev[py * pw + px];
                            if v[4] > 0.0 {
                                for k in 0..5 {
                                    acc[k] += v[k];
                                }
                            }
                        }
                    }
                    if acc[4] > 1e-6 {
                        let inv = 1.0 / acc[4];
                        next[y * nw + x] = [
                            acc[0] * inv,
                            acc[1] * inv,
                            acc[2] * inv,
                            acc[3] * inv,
                            1.0,
                        ];
                    }
                }
            }
            levels.push((nw, nh, next));
            if nw <= 2 || nh <= 2 {
                break;
            }
        }

        // PULL (fill holes smoothly from coarse background pyramid back to level 0)
        for lvl in (0..levels.len() - 1).rev() {
            let (cw, ch, coarse) = levels[lvl + 1].clone();
            let (fw, fh, ref mut fine) = levels[lvl];
            for y in 0..fh {
                let cy = (y / 2).min(ch - 1);
                for x in 0..fw {
                    let idx = y * fw + x;
                    if fine[idx][4] <= 0.0 {
                        let cx = (x / 2).min(cw - 1);
                        let mut acc = [0.0f32; 5];
                        for oy in -1isize..=1 {
                            let sy = (cy as isize + oy).clamp(0, ch as isize - 1) as usize;
                            for ox in -1isize..=1 {
                                let sx = (cx as isize + ox).clamp(0, cw as isize - 1) as usize;
                                let v = coarse[sy * cw + sx];
                                if v[4] > 0.0 {
                                    for k in 0..5 {
                                        acc[k] += v[k];
                                    }
                                }
                            }
                        }
                        if acc[4] > 1e-6 {
                            let inv = 1.0 / acc[4];
                            fine[idx] = [
                                acc[0] * inv,
                                acc[1] * inv,
                                acc[2] * inv,
                                acc[3] * inv,
                                1.0,
                            ];
                        }
                    }
                }
            }
        }

        // Emit soft overlapping diffusion-inpainted surfels across occluded holes.
        let (_, _, ref filled) = levels[0];
        let step_x = (self.w as f32) / (gw as f32);
        let step_y = (self.h as f32) / (gh as f32);
        for gy in (0..gh).step_by(2) {
            for gx in (0..gw).step_by(2) {
                let idx = gy * gw + gx;
                if !hole_mask[idx] {
                    continue;
                }
                let v = filled[idx];
                if v[4] <= 0.0 {
                    continue;
                }
                let fx = (gx as f32 + 0.5) * step_x;
                let fy = (gy as f32 + 0.5) * step_y;
                let fill_d = (v[3] - 0.02).clamp(0.0, 0.96);
                self.emit_fill_splat(
                    fx,
                    fy,
                    v[0],
                    v[1],
                    v[2],
                    fill_d,
                    11.5 * scale,
                    16.0 * scale,
                );
            }
        }
    }

    /// Iterative boundary-marching extrapolation (`InfillMode::Telea`).
    /// Propagates color + far depth inward from valid background edges in 6 concentric rings
    /// weighted by inverse distance & depth similarity to preserve straight structures (railings/trunks).
    fn emit_telea_inpaint(&mut self) {
        let scale = self.infill_scale();
        let grid_div = (4.0 * scale).round().max(4.0) as usize;
        let gw = (self.w / grid_div).max(8);
        let gh = (self.h / grid_div).max(8);
        let n = gw * gh;

        let mut depth_grid = vec![0.0f32; n];
        let mut color_grid = vec![[0.0f32; 3]; n];
        let mut valid = vec![false; n];
        let mut hole_mask = vec![false; n];

        for gy in 0..gh {
            let sy = ((gy * self.h) / gh).min(self.h - 1);
            for gx in 0..gw {
                let sx = ((gx * self.w) / gw).min(self.w - 1);
                let idx = gy * gw + gx;
                let c = self.px_rgba(sx, sy);
                if c[3] >= 8 {
                    valid[idx] = true;
                    depth_grid[idx] = self.px_depth(sx, sy);
                    color_grid[idx] = [
                        srgb_to_linear_u8(c[0]),
                        srgb_to_linear_u8(c[1]),
                        srgb_to_linear_u8(c[2]),
                    ];
                }
            }
        }

        let win_r = 4isize;
        for gy in 0..gh {
            let y0 = (gy as isize - win_r).max(0) as usize;
            let y1 = (gy as isize + win_r).min(gh as isize - 1) as usize;
            for gx in 0..gw {
                let idx = gy * gw + gx;
                if !valid[idx] {
                    hole_mask[idx] = true;
                    continue;
                }
                let x0 = (gx as isize - win_r).max(0) as usize;
                let x1 = (gx as isize + win_r).min(gw as isize - 1) as usize;
                let mut d_min = depth_grid[idx];
                for yy in (y0..=y1).step_by(2) {
                    for xx in (x0..=x1).step_by(2) {
                        let j = yy * gw + xx;
                        if valid[j] && depth_grid[j] < d_min {
                            d_min = depth_grid[j];
                        }
                    }
                }
                if depth_grid[idx] - d_min > 0.045 {
                    hole_mask[idx] = true;
                }
            }
        }
        for i in 0..n {
            if hole_mask[i] {
                valid[i] = false;
            }
        }

        // March inward 6 rings from valid background boundaries.
        let mut next_valid = valid.clone();
        let mut next_color = color_grid.clone();
        let mut next_depth = depth_grid.clone();
        let step_x = (self.w as f32) / (gw as f32);
        let step_y = (self.h as f32) / (gh as f32);

        for _ring in 0..6 {
            let mut changed = false;
            for gy in 0..gh {
                for gx in 0..gw {
                    let idx = gy * gw + gx;
                    if valid[idx] {
                        continue;
                    }
                    let mut sr = 0.0f32;
                    let mut sg = 0.0f32;
                    let mut sb = 0.0f32;
                    let mut sd = 0.0f32;
                    let mut sw = 0.0f32;
                    let mut min_d = 1.0f32;
                    for oy in -2isize..=2 {
                        let sy = (gy as isize + oy).clamp(0, gh as isize - 1) as usize;
                        for ox in -2isize..=2 {
                            if ox == 0 && oy == 0 {
                                continue;
                            }
                            let sx = (gx as isize + ox).clamp(0, gw as isize - 1) as usize;
                            let j = sy * gw + sx;
                            if valid[j] {
                                min_d = min_d.min(depth_grid[j]);
                            }
                        }
                    }
                    for oy in -2isize..=2 {
                        let sy = (gy as isize + oy).clamp(0, gh as isize - 1) as usize;
                        for ox in -2isize..=2 {
                            if ox == 0 && oy == 0 {
                                continue;
                            }
                            let sx = (gx as isize + ox).clamp(0, gw as isize - 1) as usize;
                            let j = sy * gw + sx;
                            if valid[j] {
                                let dist2 = (ox * ox + oy * oy) as f32;
                                let d_diff = (depth_grid[j] - min_d).max(0.0);
                                let w = 1.0 / (dist2 * (1.0 + d_diff * 35.0));
                                sr += color_grid[j][0] * w;
                                sg += color_grid[j][1] * w;
                                sb += color_grid[j][2] * w;
                                sd += depth_grid[j] * w;
                                sw += w;
                            }
                        }
                    }
                    if sw > 1e-6 {
                        let inv = 1.0 / sw;
                        next_color[idx] = [sr * inv, sg * inv, sb * inv];
                        next_depth[idx] = sd * inv;
                        next_valid[idx] = true;
                        changed = true;
                    }
                }
            }
            valid.clone_from(&next_valid);
            color_grid.clone_from(&next_color);
            depth_grid.clone_from(&next_depth);
            if !changed {
                break;
            }
        }

        for gy in (0..gh).step_by(2) {
            for gx in (0..gw).step_by(2) {
                let idx = gy * gw + gx;
                if !hole_mask[idx] || !valid[idx] {
                    continue;
                }
                let fx = (gx as f32 + 0.5) * step_x;
                let fy = (gy as f32 + 0.5) * step_y;
                let fill_d = (depth_grid[idx] - 0.022).clamp(0.0, 0.96);
                let c = color_grid[idx];
                self.emit_fill_splat(
                    fx,
                    fy,
                    c[0],
                    c[1],
                    c[2],
                    fill_d,
                    10.5 * scale,
                    16.0 * scale,
                );
            }
        }
    }

    /// Cinematic dream-blur atmospheric bokeh infill (`InfillMode::DreamBlur`).
    fn emit_dream_blur_inpaint(&mut self) {
        self.emit_diffusion_inpaint();
        let scale = self.infill_scale();
        let block = (24.0 * scale).round().max(24.0) as usize;
        let inner_step = (2.0 * scale).round().max(2.0) as usize;
        for y0 in (0..self.h).step_by(block) {
            let y_end = (y0 + block).min(self.h);
            for x0 in (0..self.w).step_by(block) {
                let x_end = (x0 + block).min(self.w);
                let mut d_min = 1.0f32;
                let mut sr = 0.0f32;
                let mut sg = 0.0f32;
                let mut sb = 0.0f32;
                let mut cnt = 0.0f32;
                for y in (y0..y_end).step_by(inner_step) {
                    for x in (x0..x_end).step_by(inner_step) {
                        let c = self.px_rgba(x, y);
                        if c[3] >= 8 {
                            d_min = d_min.min(self.px_depth(x, y));
                        }
                    }
                }
                for y in (y0..y_end).step_by(inner_step) {
                    for x in (x0..x_end).step_by(inner_step) {
                        let c = self.px_rgba(x, y);
                        if c[3] >= 8 && self.px_depth(x, y) <= d_min + 0.05 {
                            sr += c[0] as f32;
                            sg += c[1] as f32;
                            sb += c[2] as f32;
                            cnt += 1.0;
                        }
                    }
                }
                if cnt > 0.0 {
                    let cx = (x0 as f32 + x_end as f32) * 0.5;
                    let cy = (y0 as f32 + y_end as f32) * 0.5;
                    let fill_d = (d_min - 0.042).clamp(0.0, 0.94);
                    self.emit_fill_splat(
                        cx,
                        cy,
                        srgb_to_linear_f(sr / cnt),
                        srgb_to_linear_f(sg / cnt),
                        srgb_to_linear_f(sb / cnt),
                        fill_d,
                        25.0 * scale,
                        24.0 * scale,
                    );
                }
            }
        }
    }

    /// Coarse far-depth connecting underlay + subtle outer border skirt (resolution-independent).
    fn emit_far_underlay(&mut self) {
        let scale = self.infill_scale();
        let block = (16.0 * scale).round().max(16.0) as usize;
        let inner_step = scale.round().max(1.0) as usize;
        for y0 in (0..self.h).step_by(block) {
            let y_end = (y0 + block).min(self.h);
            for x0 in (0..self.w).step_by(block) {
                let x_end = (x0 + block).min(self.w);

                let mut d_min = 1.0f32;
                let mut found = false;
                for y in (y0..y_end).step_by(inner_step) {
                    for x in (x0..x_end).step_by(inner_step) {
                        if self.px_rgba(x, y)[3] >= 8 {
                            let d = self.px_depth(x, y);
                            if d < d_min {
                                d_min = d;
                            }
                            found = true;
                        }
                    }
                }
                if !found {
                    continue;
                }

                let mut sr = 0.0f32;
                let mut sg = 0.0f32;
                let mut sb = 0.0f32;
                let mut cnt = 0.0f32;
                for y in (y0..y_end).step_by(inner_step) {
                    for x in (x0..x_end).step_by(inner_step) {
                        let c = self.px_rgba(x, y);
                        if c[3] >= 8 && self.px_depth(x, y) <= d_min + 0.03 {
                            sr += c[0] as f32;
                            sg += c[1] as f32;
                            sb += c[2] as f32;
                            cnt += 1.0;
                        }
                    }
                }
                if cnt == 0.0 {
                    continue;
                }

                let cx = (x0 as f32 + x_end as f32) * 0.5;
                let cy = (y0 as f32 + y_end as f32) * 0.5;
                let fill_depth = (d_min - 0.036).clamp(0.0, 0.94);
                self.emit_fill_splat(
                    cx,
                    cy,
                    srgb_to_linear_f(sr / cnt),
                    srgb_to_linear_f(sg / cnt),
                    srgb_to_linear_f(sb / cnt),
                    fill_depth,
                    16.0 * scale,
                    24.0 * scale,
                );
            }
        }

        // Subtle outer border skirt so edge parallax pulls matching color instead of black.
        let step = (12.0 * scale).round().max(12.0) as usize;
        let w_last = self.w - 1;
        let h_last = self.h - 1;
        for x in (0..self.w).step_by(step) {
            for &y in &[0usize, h_last] {
                let c = self.px_rgba(x, y);
                if c[3] >= 8 {
                    let d = (self.px_depth(x, y) - 0.036).clamp(0.0, 0.94);
                    self.emit_fill_splat(
                        x as f32,
                        y as f32,
                        srgb_to_linear_u8(c[0]),
                        srgb_to_linear_u8(c[1]),
                        srgb_to_linear_u8(c[2]),
                        d,
                        18.0 * scale,
                        24.0 * scale,
                    );
                }
            }
        }
        for y in (step..h_last).step_by(step) {
            for &x in &[0usize, w_last] {
                let c = self.px_rgba(x, y);
                if c[3] >= 8 {
                    let d = (self.px_depth(x, y) - 0.036).clamp(0.0, 0.94);
                    self.emit_fill_splat(
                        x as f32,
                        y as f32,
                        srgb_to_linear_u8(c[0]),
                        srgb_to_linear_u8(c[1]),
                        srgb_to_linear_u8(c[2]),
                        d,
                        18.0 * scale,
                        24.0 * scale,
                    );
                }
            }
        }
    }

    fn process_cell(&mut self, x0: usize, y0: usize, size: usize) {
        let x_end = (x0 + size).min(self.w);
        let y_end = (y0 + size).min(self.h);
        if x0 >= x_end || y0 >= y_end {
            return;
        }

        let mut sr = 0.0f32;
        let mut sg = 0.0f32;
        let mut sb = 0.0f32;
        let mut sa = 0.0f32;
        let mut sd = 0.0f32;
        let mut min_a = 255u8;
        let mut max_a = 0u8;
        let mut cnt = 0.0f32;
        let mut opaque_cnt = 0.0f32;

        for y in y0..y_end {
            for x in x0..x_end {
                let c = self.px_rgba(x, y);
                let d = self.px_depth(x, y);
                let a = c[3];
                min_a = min_a.min(a);
                max_a = max_a.max(a);
                sa += a as f32;
                if a >= 8 {
                    sr += c[0] as f32;
                    sg += c[1] as f32;
                    sb += c[2] as f32;
                    sd += d;
                    opaque_cnt += 1.0;
                }
                cnt += 1.0;
            }
        }

        if max_a < 8 || opaque_cnt == 0.0 {
            return;
        }

        let mean_r = sr / opaque_cnt;
        let mean_g = sg / opaque_cnt;
        let mean_b = sb / opaque_cnt;
        let mean_a = sa / cnt;
        let mean_d = sd / opaque_cnt;

        if size <= self.base_stride {
            self.emit_leaf(x0, y0, size, mean_r, mean_g, mean_b, mean_a, mean_d);
            return;
        }

        if max_a.saturating_sub(min_a) <= 14 {
            let color_tol = match size {
                16 => 9.0,
                8 => 7.5,
                4 => 9.5,
                _ => 11.5,
            };
            let depth_tol = match size {
                16 => 0.008,
                8 => 0.006,
                4 => 0.008,
                _ => 0.011,
            };

            let mut max_c_err = 0.0f32;
            let mut max_d_err = 0.0f32;
            'scan: for y in y0..y_end {
                for x in x0..x_end {
                    let c = self.px_rgba(x, y);
                    let err_c = (c[0] as f32 - mean_r)
                        .abs()
                        .max((c[1] as f32 - mean_g).abs())
                        .max((c[2] as f32 - mean_b).abs());
                    let err_d = (self.px_depth(x, y) - mean_d).abs();
                    if err_c > max_c_err {
                        max_c_err = err_c;
                    }
                    if err_d > max_d_err {
                        max_d_err = err_d;
                    }
                    if max_c_err > color_tol || max_d_err > depth_tol {
                        break 'scan;
                    }
                }
            }

            if max_c_err <= color_tol && max_d_err <= depth_tol {
                self.emit_leaf(x0, y0, size, mean_r, mean_g, mean_b, mean_a, mean_d);
                return;
            }
        }

        let half = size / 2;
        self.process_cell(x0, y0, half);
        self.process_cell(x0 + half, y0, half);
        self.process_cell(x0, y0 + half, half);
        self.process_cell(x0 + half, y0 + half, half);
    }
}

/// Build content-adaptive multi-scale oriented 3D surfels from an RGBA + depth layer.
pub fn build_layer_splats(
    layer: &LayerAsset,
    max_splats: usize,
    infill: InfillMode,
) -> Vec<GaussianSplat> {
    let w = layer.width as usize;
    let h = layer.height as usize;
    if w < 2 || h < 2 {
        return Vec::new();
    }

    let active_px = layer
        .color_rgba
        .chunks_exact(4)
        .filter(|px| px[3] >= 8)
        .count()
        .max(1);
    let mut base_stride = 1usize;
    while base_stride < 16
        && w.div_ceil(base_stride) * h.div_ceil(base_stride) > max_splats.saturating_mul(2)
    {
        base_stride *= 2;
    }
    let tex_aspect = w as f32 / h as f32;
    let world_per_px = 1.0 / h as f32;

    let mut ctx = BuildCtx {
        layer,
        w,
        h,
        tex_aspect,
        world_per_px,
        out: Vec::with_capacity((active_px / 3).min(max_splats)),
        base_stride,
        depth: if layer.has_real_depth {
            snap_depth_edges(&layer.depth_f32, w, h)
        } else {
            layer.depth_f32.iter().map(|d| d.clamp(0.0, 1.0)).collect()
        },
    };

    let tile = 16usize;
    for y0 in (0..h).step_by(tile) {
        for x0 in (0..w).step_by(tile) {
            ctx.process_cell(x0, y0, tile);
        }
    }

    if !layer.is_foreground && layer.has_real_depth {
        match infill {
            InfillMode::Off => {}
            InfillMode::Diffusion => {
                ctx.emit_diffusion_inpaint();
                ctx.emit_far_underlay();
            }
            InfillMode::Telea => {
                ctx.emit_telea_inpaint();
                ctx.emit_far_underlay();
            }
            InfillMode::DreamBlur => {
                ctx.emit_dream_blur_inpaint();
                ctx.emit_far_underlay();
            }
        }
    }

    if max_splats > 0 && ctx.out.len() > max_splats {
        let len = ctx.out.len();
        let mut decimated = Vec::with_capacity(max_splats);
        for i in 0..max_splats {
            let idx = (i as u128 * len as u128 / max_splats as u128) as usize;
            decimated.push(ctx.out[idx]);
        }
        return decimated;
    }

    ctx.out
}

/// Build ONLY depth-cliff silhouette edge splats + disocclusion infill splats
/// for `SplatTech::MeshHybrid` (deduplicated & adaptively merged 4×4→2×2→1×1).
pub fn build_cliff_and_infill_splats(layer: &LayerAsset, infill: InfillMode) -> Vec<GaussianSplat> {
    use crate::mesh_builder::{MESH_GRID_X, MESH_GRID_Y};
    build_cliff_and_infill_splats_with_grid(layer, infill, MESH_GRID_X, MESH_GRID_Y)
}

/// Same as `build_cliff_and_infill_splats`, matching a custom mesh grid resolution.
pub fn build_cliff_and_infill_splats_with_grid(
    layer: &LayerAsset,
    infill: InfillMode,
    max_gx: usize,
    max_gy: usize,
) -> Vec<GaussianSplat> {
    let w = layer.width as usize;
    let h = layer.height as usize;
    if w < 2 || h < 2 {
        return Vec::new();
    }

    let tex_aspect = w as f32 / h as f32;
    let world_per_px = 1.0 / h as f32;
    let (depth, cliff_mask) = if layer.has_real_depth {
        crate::mesh_builder::prepare_smooth_mesh_depth(&layer.depth_f32, w, h)
    } else {
        (
            layer.depth_f32.iter().map(|d| d.clamp(0.0, 1.0)).collect(),
            vec![false; w * h],
        )
    };

    let mut ctx = BuildCtx {
        layer,
        w,
        h,
        tex_aspect,
        world_per_px,
        out: Vec::with_capacity(48_000),
        base_stride: 1,
        depth,
    };

    // Emit crisp surfels for every subdivided mesh micro-quad that
    // `build_surface_mesh_with_grid` skipped because of a cliff. Mark a
    // deduplicated boolean mask first, then adaptively merge homogeneous
    // 4×4 / 2×2 interior patches while keeping real edges at crisp 1×1.
    if layer.has_real_depth {
        use crate::mesh_builder::{
            MESH_CLIFF_DELTA, quad_is_valid, sample_bilinear, sample_cliff,
        };
        let gx = max_gx.min(w - 1).max(1);
        let gy = ((gx * h) / w).clamp(1, max_gy).min(h - 1);
        let inv_gx = 1.0 / gx as f32;
        let inv_gy = 1.0 / gy as f32;
        let row_stride = gx + 1;
        let mut grid_depths = vec![0.0f32; row_stride * (gy + 1)];
        let mut grid_cliffs = vec![false; row_stride * (gy + 1)];
        for iy in 0..=gy {
            let v = iy as f32 * inv_gy;
            for ix in 0..=gx {
                let u = ix as f32 * inv_gx;
                grid_depths[iy * row_stride + ix] = sample_bilinear(&ctx.depth, w, h, u, v);
                grid_cliffs[iy * row_stride + ix] = sample_cliff(&cliff_mask, w, h, u, v);
            }
        }

        let sub_delta = MESH_CLIFF_DELTA * 0.5;
        let w_last = (w - 1) as f32;
        let h_last = (h - 1) as f32;
        let mut need_cliff = vec![false; w * h];

        for iy in 0..gy {
            let v0 = iy as f32 * inv_gy;
            let v1 = (iy + 1) as f32 * inv_gy;
            let vm = 0.5 * (v0 + v1);
            for ix in 0..gx {
                let i00 = iy * row_stride + ix;
                let i10 = i00 + 1;
                let i01 = i00 + row_stride;
                let i11 = i01 + 1;

                let (d00, d10, d01, d11) = (
                    grid_depths[i00],
                    grid_depths[i10],
                    grid_depths[i01],
                    grid_depths[i11],
                );
                let (c00, c10, c01, c11) = (
                    grid_cliffs[i00],
                    grid_cliffs[i10],
                    grid_cliffs[i01],
                    grid_cliffs[i11],
                );
                if quad_is_valid(d00, d10, d01, d11, c00, c10, c01, c11, MESH_CLIFF_DELTA) {
                    continue;
                }

                let u0 = ix as f32 * inv_gx;
                let u1 = (ix + 1) as f32 * inv_gx;
                let um = 0.5 * (u0 + u1);
                let dm0 = sample_bilinear(&ctx.depth, w, h, um, v0);
                let dm1 = sample_bilinear(&ctx.depth, w, h, um, v1);
                let d0m = sample_bilinear(&ctx.depth, w, h, u0, vm);
                let d1m = sample_bilinear(&ctx.depth, w, h, u1, vm);
                let dmm = sample_bilinear(&ctx.depth, w, h, um, vm);
                let cm0 = sample_cliff(&cliff_mask, w, h, um, v0);
                let cm1 = sample_cliff(&cliff_mask, w, h, um, v1);
                let c0m = sample_cliff(&cliff_mask, w, h, u0, vm);
                let c1m = sample_cliff(&cliff_mask, w, h, u1, vm);
                let cmm = sample_cliff(&cliff_mask, w, h, um, vm);

                let ok0 = quad_is_valid(d00, dm0, d0m, dmm, c00, cm0, c0m, cmm, sub_delta);
                let ok1 = quad_is_valid(dm0, d10, dmm, d1m, cm0, c10, cmm, c1m, sub_delta);
                let ok2 = quad_is_valid(d0m, dmm, d01, dm1, c0m, cmm, c01, cm1, sub_delta);
                let ok3 = quad_is_valid(dmm, d1m, dm1, d11, cmm, c1m, cm1, c11, sub_delta);
                if ok0 && ok1 && ok2 && ok3 {
                    continue;
                }

                let x0 = ((u0 * w_last).floor() as usize).min(w - 1);
                let x1 = ((u1 * w_last).ceil() as usize).min(w - 1);
                let y0 = ((v0 * h_last).floor() as usize).min(h - 1);
                let y1 = ((v1 * h_last).ceil() as usize).min(h - 1);

                for y in y0..=y1 {
                    let pv = y as f32 / h_last.max(1.0);
                    let bottom = pv >= vm;
                    let row = y * w;
                    for x in x0..=x1 {
                        if ctx.px_rgba(x, y)[3] < 8 {
                            continue;
                        }
                        let pu = x as f32 / w_last.max(1.0);
                        let right = pu >= um;
                        let covered = match (right, bottom) {
                            (false, false) => ok0,
                            (true, false) => ok1,
                            (false, true) => ok2,
                            (true, true) => ok3,
                        };
                        if !covered {
                            need_cliff[row + x] = true;
                        }
                    }
                }
            }
        }

        // Adaptive 4×4 -> 2×2 -> 1×1 quadtree merge over deduplicated cliff mask.
        fn emit_cliff_cell(
            ctx: &mut BuildCtx<'_>,
            need_cliff: &[bool],
            x0: usize,
            y0: usize,
            size: usize,
        ) {
            let x_end = (x0 + size).min(ctx.w);
            let y_end = (y0 + size).min(ctx.h);
            if x0 >= x_end || y0 >= y_end {
                return;
            }
            if size == 1 {
                if need_cliff[y0 * ctx.w + x0] {
                    let c = ctx.px_rgba(x0, y0);
                    if c[3] >= 8 {
                        let d = ctx.px_depth(x0, y0);
                        ctx.emit_leaf(
                            x0,
                            y0,
                            1,
                            c[0] as f32,
                            c[1] as f32,
                            c[2] as f32,
                            c[3] as f32,
                            d,
                        );
                    }
                }
                return;
            }

            let mut any = false;
            let mut all = true;
            let mut sr = 0.0f32;
            let mut sg = 0.0f32;
            let mut sb = 0.0f32;
            let mut sa = 0.0f32;
            let mut sd = 0.0f32;
            let mut cnt = 0.0f32;
            let mut min_a = 255u8;
            let mut max_a = 0u8;
            for y in y0..y_end {
                let row = y * ctx.w;
                for x in x0..x_end {
                    if need_cliff[row + x] {
                        any = true;
                        let c = ctx.px_rgba(x, y);
                        sr += c[0] as f32;
                        sg += c[1] as f32;
                        sb += c[2] as f32;
                        sa += c[3] as f32;
                        sd += ctx.px_depth(x, y);
                        min_a = min_a.min(c[3]);
                        max_a = max_a.max(c[3]);
                        cnt += 1.0;
                    } else {
                        all = false;
                    }
                }
            }
            if !any {
                return;
            }
            if all && cnt > 0.0 && max_a.saturating_sub(min_a) <= 14 {
                let mean_r = sr / cnt;
                let mean_g = sg / cnt;
                let mean_b = sb / cnt;
                let mean_a = sa / cnt;
                let mean_d = sd / cnt;
                let color_tol = if size <= 2 { 20.0f32 } else { 12.0f32 };
                let depth_tol = 0.010f32;
                let mut ok = true;
                'check: for y in y0..y_end {
                    for x in x0..x_end {
                        let c = ctx.px_rgba(x, y);
                        let err_c = (c[0] as f32 - mean_r)
                            .abs()
                            .max((c[1] as f32 - mean_g).abs())
                            .max((c[2] as f32 - mean_b).abs());
                        let err_d = (ctx.px_depth(x, y) - mean_d).abs();
                        if err_c > color_tol || err_d > depth_tol {
                            ok = false;
                            break 'check;
                        }
                    }
                }
                if ok {
                    ctx.emit_leaf(x0, y0, size, mean_r, mean_g, mean_b, mean_a, mean_d);
                    return;
                }
            }

            let half = size / 2;
            emit_cliff_cell(ctx, need_cliff, x0, y0, half);
            emit_cliff_cell(ctx, need_cliff, x0 + half, y0, half);
            emit_cliff_cell(ctx, need_cliff, x0, y0 + half, half);
            emit_cliff_cell(ctx, need_cliff, x0 + half, y0 + half, half);
        }

        for y0 in (0..h).step_by(4) {
            for x0 in (0..w).step_by(4) {
                emit_cliff_cell(&mut ctx, &need_cliff, x0, y0, 4);
            }
        }

        if !layer.is_foreground {
            match infill {
                InfillMode::Off => {}
                InfillMode::Diffusion => {
                    ctx.emit_diffusion_inpaint();
                    ctx.emit_far_underlay();
                }
                InfillMode::Telea => {
                    ctx.emit_telea_inpaint();
                    ctx.emit_far_underlay();
                }
                InfillMode::DreamBlur => {
                    ctx.emit_dream_blur_inpaint();
                    ctx.emit_far_underlay();
                }
            }
        }
    }

    ctx.out
}

#[cfg(test)]
mod tests {
    use super::*;
    use pr2_core::build_demo_scene;
    use std::mem::size_of;

    #[test]
    fn depth_snap_removes_flying_pixels() {
        // 1-row step edge 0.2 -> 0.9 with an anti-aliased ramp in between.
        let w = 12;
        let h = 3;
        let row = [0.2, 0.2, 0.2, 0.2, 0.2, 0.37, 0.55, 0.72, 0.9, 0.9, 0.9, 0.9];
        let raw: Vec<f32> = (0..h).flat_map(|_| row).collect();
        let snapped = snap_depth_edges(&raw, w, h);
        for &d in &snapped[w..2 * w] {
            assert!((d - 0.2).abs() < 1e-4 || (d - 0.9).abs() < 1e-4, "flying depth {d}");
        }
        // A gentle slope is untouched.
        let slope: Vec<f32> = (0..w * h).map(|i| (i % w) as f32 * 0.004).collect();
        assert_eq!(snap_depth_edges(&slope, w, h), slope);
    }

    #[test]
    fn splat_is_64_bytes() {
        assert_eq!(size_of::<GaussianSplat>(), 64);
    }

    #[test]
    fn adaptive_quadtree_and_all_infill_modes() {
        let scene = build_demo_scene();
        let bg = &scene.layers[0];
        let raw_pixels = (bg.width * bg.height) as usize;
        let splats_off = build_layer_splats(bg, 1_600_000, InfillMode::Off);
        assert!(!splats_off.is_empty());
        assert!(splats_off.len() < raw_pixels);
        for mode in [
            InfillMode::Diffusion,
            InfillMode::Telea,
            InfillMode::DreamBlur,
        ] {
            let splats = build_layer_splats(bg, 1_600_000, mode);
            assert!(
                splats.len() > splats_off.len(),
                "mode {mode:?} should emit infill surfels"
            );
        }
    }

    #[test]
    fn noisy_high_res_layer_respects_max_splats_cap() {
        let w = 256u32;
        let h = 256u32;
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let n = (x.wrapping_mul(73) ^ y.wrapping_mul(151)) as u8;
                rgba.extend_from_slice(&[n, n.wrapping_mul(3), n.wrapping_add(97), 255]);
            }
        }
        let layer = LayerAsset::from_flat_image("Noisy", w, h, rgba);
        let max_splats = 4_000usize;
        let splats = build_layer_splats(&layer, max_splats, InfillMode::Off);
        assert!(!splats.is_empty());
        assert!(
            splats.len() <= max_splats,
            "expected <= {max_splats} splats, got {}",
            splats.len()
        );
        assert!(splats.len() * size_of::<GaussianSplat>() <= 128 * 1024 * 1024);
    }

    #[test]
    fn cliff_splats_cover_microquads_skipped_by_mesh_near_narrow_edges() {
        // 1080p-like grid: 640x360 mesh cells span ~3 px. Place an anti-aliased
        // foreground edge where a mesh vertex snaps to background while its 3×3
        // cliff-mask window still sees foreground. The mesh skips the adjacent
        // micro-quads (corner cliff flag), even though all coarse corner depths
        // are equal; cliff splats must cover those skipped regions too.
        let w = 1920usize;
        let h = 1080usize;
        let gx = crate::mesh_builder::MESH_GRID_X.min(w - 1).max(1);
        let vertex_x = (((gx / 2) as f32 / gx as f32) * (w - 1) as f32).round() as usize;
        let row = 540usize;
        let mut rgba = vec![180u8; w * h * 4];
        for px in rgba.chunks_exact_mut(4) {
            px[3] = 255;
        }
        let mut depth = vec![0.2f32; w * h];
        let i = row * w + vertex_x;
        depth[i] = 0.3; // snapped to 0.2 by prepare_smooth_mesh_depth
        for x in (vertex_x + 1)..=(vertex_x + 2).min(w - 1) {
            depth[row * w + x] = 0.9;
        }
        let layer = LayerAsset::from_raw("ThinEdge", w as u32, h as u32, rgba, depth, false);

        let (_, indices) = crate::mesh_builder::build_surface_mesh(&layer);
        assert!(!indices.is_empty(), "mesh should still cover smooth regions");

        let cliff_splats = build_cliff_and_infill_splats(&layer, InfillMode::Off);
        let covers_edge_row = cliff_splats.iter().any(|s| {
            // Recover source-space near the synthetic edge; world x/y are
            // normalized to aspect [-1..1], y up.
            let wx = s.pos_alpha[0];
            let wy = s.pos_alpha[1];
            let sx = (wx / (w as f32 / h as f32) + 0.5) * w as f32;
            let sy = (0.5 - wy) * h as f32;
            (sx - vertex_x as f32).abs() <= 1.5 && (sy - row as f32).abs() <= 1.5
        });
        assert!(
            covers_edge_row,
            "skipped cliff micro-quads must emit covering surfels (got {} cliff splats)",
            cliff_splats.len()
        );
    }

    #[test]
    fn infill_world_radius_is_resolution_independent() {
        let make_step_layer = |w: u32, h: u32| {
            let rgba = vec![180u8; (w * h * 4) as usize];
            let mut depth = Vec::with_capacity((w * h) as usize);
            for _y in 0..h {
                for x in 0..w {
                    depth.push(if x < w / 2 { 0.2 } else { 0.9 });
                }
            }
            LayerAsset::from_raw("Step", w, h, rgba, depth, false)
        };
        let lo = make_step_layer(1600, 900);
        let hi = make_step_layer(3200, 1800);
        let max_fill_r = |layer: &LayerAsset| {
            build_cliff_and_infill_splats(layer, InfillMode::Diffusion)
                .into_iter()
                .filter(|s| s.color_flags[3] > 0.5)
                .map(|s| s.u_axis_depth[0])
                .fold(0.0f32, f32::max)
        };
        let r_lo = max_fill_r(&lo);
        let r_hi = max_fill_r(&hi);
        assert!(r_lo > 0.0 && r_hi > 0.0);
        assert!(
            (r_lo - r_hi).abs() < 1e-4,
            "infill world radius should stay constant across resolutions: {r_lo} vs {r_hi}"
        );
    }

    #[test]
    fn world3d_splats_pack_flag_and_respect_cap() {
        let splats = (0..10)
            .map(|i| pr2_core::WorldSplat {
                pos: [i as f32 * 0.1, 0.0, 0.0],
                u_axis: [0.02, 0.0, 0.0],
                v_axis: [0.0, 0.02, 0.0],
                w_scale: 0.01,
                color: [0.5, 0.25, 0.75],
                alpha: 0.9,
            })
            .collect();
        let fg = Foreground3dAsset {
            name: "test.ply".into(),
            source_path: None,
            splats,
        };
        let packed = build_world3d_splats(&fg, 4);
        assert_eq!(packed.len(), 4);
        for p in &packed {
            assert_eq!(p.color_flags[3], FLAG_WORLD3D);
            assert!((p.u_axis_depth[3] - 0.01).abs() < 1e-6);
            assert!((p.pos_alpha[3] - 0.9).abs() < 1e-6);
        }
    }
}
