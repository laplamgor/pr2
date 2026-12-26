use crate::scene::{CameraMode, ProjectionMode};

/// Critically-damped spring parallax camera with idle-sleep detection.
/// When breathing is 0 and the cursor spring has settled, `is_settled()` returns
/// true so `pr2-daemon` skips GPU frame submissions entirely (0% GPU burn).
#[derive(Debug, Clone)]
pub struct ParallaxCamera {
    target_x: f32,
    target_y: f32,
    pos_x: f32,
    pos_y: f32,
    vel_x: f32,
    vel_y: f32,
    /// Underdamped pendulum afterswing offset & velocity (~2–3 s lively overshoot after cursor stops).
    swing_x: f32,
    swing_y: f32,
    swing_vx: f32,
    swing_vy: f32,
    time: f32,
}

impl Default for ParallaxCamera {
    fn default() -> Self {
        Self {
            target_x: 0.0,
            target_y: 0.0,
            pos_x: 0.0,
            pos_y: 0.0,
            vel_x: 0.0,
            vel_y: 0.0,
            swing_x: 0.0,
            swing_y: 0.0,
            swing_vx: 0.0,
            swing_vy: 0.0,
            time: 0.0,
        }
    }
}

impl ParallaxCamera {
    /// Set target cursor offset in normalized coordinates (`-1.0 ..= 1.0`).
    pub fn set_target(&mut self, x: f32, y: f32) {
        self.target_x = x.clamp(-1.0, 1.0);
        self.target_y = y.clamp(-1.0, 1.0);
    }

    /// Advance spring physics and optional idle breathing clock.
    pub fn step(&mut self, dt: f32, breathing: f32) {
        let dt = dt.clamp(0.0, 0.1);
        if breathing > 0.001 {
            self.time += dt;
        }

        // 1. Zero-lag critically-damped primary tracking (omega = 28 rad/s, ~35 ms response).
        let prev_x = self.pos_x;
        let prev_y = self.pos_y;
        let omega = 28.0f32;
        let e = (-omega * dt).exp();
        let dx = self.pos_x - self.target_x;
        let dy = self.pos_y - self.target_y;
        let c1x = self.vel_x + omega * dx;
        let c1y = self.vel_y + omega * dy;
        self.pos_x = self.target_x + (dx + c1x * dt) * e;
        self.pos_y = self.target_y + (dy + c1y * dt) * e;
        self.vel_x = (self.vel_x - c1x * omega * dt) * e;
        self.vel_y = (self.vel_y - c1y * omega * dt) * e;

        // 2. Underdamped pendulum afterswing (~2–3 s lively overshoot after cursor stops).
        let dpx = self.pos_x - prev_x;
        let dpy = self.pos_y - prev_y;
        self.swing_vx = (self.swing_vx + dpx * 1.15).clamp(-1.2, 1.2);
        self.swing_vy = (self.swing_vy + dpy * 1.15).clamp(-1.2, 1.2);

        let omega_s = 6.2f32;
        let zeta = 0.28f32;
        let omega_d = omega_s * (1.0 - zeta * zeta).sqrt();
        let decay = (-zeta * omega_s * dt).exp();
        let (sin_d, cos_d) = (omega_d * dt).sin_cos();

        let sx0 = self.swing_x;
        let sy0 = self.swing_y;
        let bx = (self.swing_vx + zeta * omega_s * sx0) / omega_d;
        let by = (self.swing_vy + zeta * omega_s * sy0) / omega_d;

        self.swing_x = (decay * (sx0 * cos_d + bx * sin_d)).clamp(-0.16, 0.16);
        self.swing_y = (decay * (sy0 * cos_d + by * sin_d)).clamp(-0.16, 0.16);
        self.swing_vx = decay
            * ((bx * omega_d - zeta * omega_s * sx0) * cos_d
                - (sx0 * omega_d + zeta * omega_s * bx) * sin_d);
        self.swing_vy = decay
            * ((by * omega_d - zeta * omega_s * sy0) * cos_d
                - (sy0 * omega_d + zeta * omega_s * by) * sin_d);

        // Snap tiny residuals to exact target so idle sleep engages cleanly (0% GPU).
        if (self.target_x - self.pos_x).abs() < 2e-4 && self.vel_x.abs() < 5e-4 {
            self.pos_x = self.target_x;
            self.vel_x = 0.0;
        }
        if (self.target_y - self.pos_y).abs() < 2e-4 && self.vel_y.abs() < 5e-4 {
            self.pos_y = self.target_y;
            self.vel_y = 0.0;
        }
        if self.swing_x.abs() < 4e-4 && self.swing_vx.abs() < 1e-3 {
            self.swing_x = 0.0;
            self.swing_vx = 0.0;
        }
        if self.swing_y.abs() < 4e-4 && self.swing_vy.abs() < 1e-3 {
            self.swing_y = 0.0;
            self.swing_vy = 0.0;
        }
    }

    /// Combined view offset (zero-lag spring + pendulum afterswing + optional breathing drift).
    pub fn offset(&self, breathing: f32) -> [f32; 2] {
        let bx = (self.time * 0.65).sin() * 0.22 * breathing;
        let by = (self.time * 1.10).sin() * 0.14 * breathing;
        [self.pos_x + self.swing_x + bx, self.pos_y + self.swing_y + by]
    }

    pub fn time(&self) -> f32 {
        self.time
    }

    /// Returns true when the camera and afterswing are completely stationary (0% idle GPU).
    pub fn is_settled(&self, breathing: f32) -> bool {
        breathing <= 0.001
            && (self.target_x - self.pos_x).abs() < 2e-4
            && (self.target_y - self.pos_y).abs() < 2e-4
            && self.vel_x.abs() < 5e-4
            && self.vel_y.abs() < 5e-4
            && self.swing_x.abs() < 4e-4
            && self.swing_y.abs() < 4e-4
            && self.swing_vx.abs() < 1e-3
            && self.swing_vy.abs() < 1e-3
    }
}

/// Interactive orbit / pan / dolly / free-fly camera for exploring 3DGS scenes in 3D space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FreeCamera {
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub target: [f32; 3],
}

impl Default for FreeCamera {
    fn default() -> Self {
        Self {
            yaw: 0.0,
            pitch: 0.0,
            distance: 2.0,
            target: [0.0, 0.0, 0.0],
        }
    }
}

impl FreeCamera {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    pub fn orbit(&mut self, dx_rad: f32, dy_rad: f32) {
        self.yaw += dx_rad;
        self.pitch = (self.pitch + dy_rad).clamp(-1.4, 1.4);
    }

    pub fn dolly(&mut self, delta: f32) {
        self.distance = (self.distance * (1.0 + delta).max(0.2)).clamp(0.35, 8.0);
    }

    /// World-space right, up, and forward (pointing from eye to target) unit vectors.
    pub fn basis(&self) -> ([f32; 3], [f32; 3], [f32; 3]) {
        let eye = self.eye_position();
        let fwd = vec3_norm(vec3_sub(self.target, eye));
        let world_up = [0.0, 1.0, 0.0];
        let right = vec3_norm(vec3_cross(fwd, world_up));
        let up = vec3_cross(right, fwd);
        (right, up, fwd)
    }

    pub fn pan(&mut self, dx: f32, dy: f32) {
        let (right, up, _) = self.basis();
        let scale = self.distance * 0.0016;
        for i in 0..3 {
            self.target[i] += (-right[i] * dx + up[i] * dy) * scale;
        }
    }

    /// Move target/camera along local basis vectors (WASD / QE free-fly).
    pub fn fly(&mut self, forward: f32, right_amt: f32, up_amt: f32, dt: f32) {
        let (right, up, fwd) = self.basis();
        let speed = 1.4 * dt * (self.distance * 0.5).clamp(0.4, 2.5);
        for i in 0..3 {
            self.target[i] += (fwd[i] * forward + right[i] * right_amt + up[i] * up_amt) * speed;
        }
    }

    pub fn eye_position(&self) -> [f32; 3] {
        let cp = self.pitch.cos();
        let sp = self.pitch.sin();
        let sy = self.yaw.sin();
        let cy = self.yaw.cos();
        [
            self.target[0] + self.distance * cp * sy,
            self.target[1] + self.distance * sp,
            self.target[2] + self.distance * cp * cy,
        ]
    }

    pub fn view_matrix(&self) -> [[f32; 4]; 4] {
        mat4_look_at_rh(self.eye_position(), self.target, [0.0, 1.0, 0.0])
    }
}

/// Column-major camera matrices ready for WGSL uniform upload.
#[derive(Debug, Clone, Copy)]
pub struct CameraMatrices {
    pub view: [[f32; 4]; 4],
    pub proj: [[f32; 4]; 4],
    pub view_proj: [[f32; 4]; 4],
    pub eye_pos: [f32; 3],
    pub base_dist: f32,
}

/// Shared inverse-disparity ray scale for perspective depth unprojection.
/// Fixed mid-plane (`raw_depth = 0.5`) stays at `ray_scale = 1.0` (`z = 0.0`)
/// so adjusting the Focus Plane never shifts the scene into the camera clip plane.
pub fn perspective_ray_scale(raw_depth: f32, strength: f32) -> f32 {
    let d_floor = 0.10f32;
    let disp = d_floor + (1.0 - d_floor) * raw_depth.clamp(0.0, 1.0);
    let disp_ref = 0.55f32;
    let true_ray_scale = (disp_ref / disp.max(0.05)).clamp(0.10, 6.5);
    let relief = (strength / 0.055).clamp(0.0, 2.0);
    let base = 1.0 + (true_ray_scale - 1.0) * relief.min(1.0);
    if relief > 1.0 {
        base * true_ray_scale.powf((relief - 1.0) * 0.45)
    } else {
        base
    }
}

/// Compute unified right-handed view + projection matrices (WebGPU depth `[0, 1]`)
/// for both Wallpaper parallax orbit and Free 3D viewer modes, supporting both
/// Perspective and Orthographic projection with exact cover-fit framing at 0° tilt.
#[allow(clippy::too_many_arguments)]
pub fn build_camera_matrices(
    camera_mode: CameraMode,
    projection: ProjectionMode,
    parallax_offset: [f32; 2],
    free_cam: &FreeCamera,
    canvas_aspect: f32,
    tex_aspect: f32,
    zoom: f32,
    fov_deg: f32,
    strength: f32,
    focus: f32,
    pivot_uv: [f32; 2],
) -> CameraMatrices {
    let canvas_aspect = canvas_aspect.max(0.05);
    let tex_aspect = tex_aspect.max(0.05);
    let zoom = zoom.max(0.2);

    // Cover-fit vertical half-height so a quad of size `tex_aspect × 1.0` at z = 0
    // fills the viewport cleanly regardless of window aspect ratio.
    let half_h_fit = if canvas_aspect > tex_aspect {
        (tex_aspect / canvas_aspect) * 0.5
    } else {
        0.5
    };
    let half_h = half_h_fit / zoom;
    let half_w = half_h * canvas_aspect;

    let fov_rad = fov_deg.clamp(12.0, 90.0).to_radians();
    let tan_half_fov = (fov_rad * 0.5).tan().max(0.05);
    let base_dist = half_h / tan_half_fov;

    let (eye_pos, view, ortho_half_h, ortho_half_w) = match camera_mode {
        CameraMode::Wallpaper => {
            let max_yaw = (0.09 + strength * 1.2).clamp(0.04, 0.28);
            let max_pitch = max_yaw * (canvas_aspect.min(1.0) / canvas_aspect.max(1.0)).max(0.55);

            // 3D pivot stays pinned on the neutral mid-plane (z = 0) so adjusting
            // the Focus Plane (SS DoF) never shifts camera Z or zoom.
            let wx = (pivot_uv[0].clamp(0.0, 1.0) - 0.5) * tex_aspect;
            let wy = 0.5 - pivot_uv[1].clamp(0.0, 1.0);
            let pivot = [wx, wy, 0.0];
            let _ = focus;

            // Inverted X & Y parallax: moving cursor left tilts camera right to peek around objects.
            let yaw = -parallax_offset[0] * max_yaw;
            let pitch = -parallax_offset[1] * max_pitch;
            let (sy, cy) = yaw.sin_cos();
            let (sp, cp) = pitch.sin_cos();

            // Orthonormal basis for R = R_y(yaw) * R_x(pitch).
            // At (0, 0), R = I and eye = [0, 0, base_dist] (zero jump for any pivot).
            let right = [cy, 0.0, -sy];
            let up = [sy * sp, cp, cy * sp];
            let back = [sy * cp, -sp, cy * cp];

            let off0 = [-pivot[0], -pivot[1], base_dist];
            let excess_x = (tex_aspect * 0.5 - half_w).max(0.0);
            let excess_y = (0.5 - half_h).max(0.0);
            let pan_x = (parallax_offset[0] * 0.65).clamp(-0.85, 0.85) * excess_x;
            let pan_y = (-parallax_offset[1] * 0.65).clamp(-0.85, 0.85) * excess_y;
            let eye = [
                pivot[0] + right[0] * off0[0] + up[0] * off0[1] + back[0] * off0[2] + pan_x,
                pivot[1] + right[1] * off0[0] + up[1] * off0[1] + back[1] * off0[2] + pan_y,
                pivot[2] + right[2] * off0[0] + up[2] * off0[1] + back[2] * off0[2],
            ];
            let v = [
                [right[0], up[0], back[0], 0.0],
                [right[1], up[1], back[1], 0.0],
                [right[2], up[2], back[2], 0.0],
                [-vec3_dot(right, eye), -vec3_dot(up, eye), -vec3_dot(back, eye), 1.0],
            ];
            (eye, v, half_h, half_w)
        }
        CameraMode::Free3D => {
            let eye = free_cam.eye_position();
            let tgt = free_cam.target;
            let v = mat4_look_at_rh(eye, tgt, [0.0, 1.0, 0.0]);
            let dist_scale = (free_cam.distance / 2.0).max(0.1);
            let oh = half_h * dist_scale;
            let ow = oh * canvas_aspect;
            (eye, v, oh, ow)
        }
        CameraMode::Original2D => {
            let eye = [0.0, 0.0, base_dist];
            let v = mat4_look_at_rh(eye, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
            (eye, v, half_h, half_w)
        }
    };

    let proj = match projection {
        ProjectionMode::Perspective => mat4_perspective_rh(fov_rad, canvas_aspect, 0.005, 80.0),
        ProjectionMode::Orthographic => mat4_orthographic_rh(
            -ortho_half_w,
            ortho_half_w,
            -ortho_half_h,
            ortho_half_h,
            -40.0,
            80.0,
        ),
    };

    let view_proj = mat4_mul(proj, view);
    CameraMatrices {
        view,
        proj,
        view_proj,
        eye_pos,
        base_dist,
    }
}

#[inline]
fn vec3_sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn vec3_dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn vec3_cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn vec3_norm(v: [f32; 3]) -> [f32; 3] {
    let len = vec3_dot(v, v).sqrt().max(1e-8);
    [v[0] / len, v[1] / len, v[2] / len]
}

/// Column-major 4×4 matrix multiply (`a * b`).
pub fn mat4_mul(a: [[f32; 4]; 4], b: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut out = [[0.0f32; 4]; 4];
    for c in 0..4 {
        for r in 0..4 {
            out[c][r] = a[0][r] * b[c][0]
                + a[1][r] * b[c][1]
                + a[2][r] * b[c][2]
                + a[3][r] * b[c][3];
        }
    }
    out
}

/// Right-handed look-at view matrix (column-major).
pub fn mat4_look_at_rh(eye: [f32; 3], target: [f32; 3], up: [f32; 3]) -> [[f32; 4]; 4] {
    let f = vec3_norm(vec3_sub(target, eye));
    let s = vec3_norm(vec3_cross(f, up));
    let u = vec3_cross(s, f);
    [
        [s[0], u[0], -f[0], 0.0],
        [s[1], u[1], -f[1], 0.0],
        [s[2], u[2], -f[2], 0.0],
        [-vec3_dot(s, eye), -vec3_dot(u, eye), vec3_dot(f, eye), 1.0],
    ]
}

/// Right-handed perspective projection matrix for WebGPU depth range `[0, 1]` (column-major).
pub fn mat4_perspective_rh(fov_y_rad: f32, aspect: f32, z_near: f32, z_far: f32) -> [[f32; 4]; 4] {
    let f = 1.0 / (fov_y_rad * 0.5).tan().max(1e-5);
    let nf = 1.0 / (z_near - z_far);
    [
        [f / aspect.max(1e-5), 0.0, 0.0, 0.0],
        [0.0, f, 0.0, 0.0],
        [0.0, 0.0, z_far * nf, -1.0],
        [0.0, 0.0, z_far * z_near * nf, 0.0],
    ]
}

/// Right-handed orthographic projection matrix for WebGPU depth range `[0, 1]` (column-major).
pub fn mat4_orthographic_rh(
    left: f32,
    right: f32,
    bottom: f32,
    top: f32,
    z_near: f32,
    z_far: f32,
) -> [[f32; 4]; 4] {
    let rl = 1.0 / (right - left);
    let tb = 1.0 / (top - bottom);
    let fn_ = 1.0 / (z_near - z_far);
    [
        [2.0 * rl, 0.0, 0.0, 0.0],
        [0.0, 2.0 * tb, 0.0, 0.0],
        [0.0, 0.0, fn_, 0.0],
        [
            -(right + left) * rl,
            -(top + bottom) * tb,
            z_near * fn_,
            1.0,
        ],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spring_converges_and_sleeps() {
        let mut cam = ParallaxCamera::default();
        assert!(cam.is_settled(0.0));
        cam.set_target(0.8, -0.5);
        assert!(!cam.is_settled(0.0));
        // Briefly overshoots / afterswings after rapid cursor move.
        for _ in 0..20 {
            cam.step(1.0 / 60.0, 0.0);
        }
        assert!(cam.swing_x.abs() > 0.0 || cam.swing_vx.abs() > 0.0);
        // Settles completely to exact target (0% idle GPU) within ~4 seconds.
        for _ in 0..260 {
            cam.step(1.0 / 60.0, 0.0);
        }
        assert!(cam.is_settled(0.0));
        let off = cam.offset(0.0);
        assert!((off[0] - 0.8).abs() < 1e-3);
        assert!((off[1] + 0.5).abs() < 1e-3);
    }

    #[test]
    fn breathing_keeps_camera_alive() {
        let mut cam = ParallaxCamera::default();
        assert!(!cam.is_settled(0.2));
        cam.step(1.0, 0.2);
        let off = cam.offset(0.2);
        assert!(off[0].abs() > 0.0 || off[1].abs() > 0.0);
    }

    #[test]
    fn free_camera_orbit_pan_dolly() {
        let mut fc = FreeCamera::default();
        fc.orbit(0.4, 2.0);
        assert!((fc.pitch - 1.4).abs() < 1e-5);
        fc.dolly(-0.5);
        assert!(fc.distance < 2.0);
        fc.pan(10.0, -5.0);
        assert!(fc.target[0].abs() > 0.0 || fc.target[1].abs() > 0.0);
        fc.reset();
        assert_eq!(fc, FreeCamera::default());
    }

    #[test]
    fn zero_tilt_frames_center_unit_quad() {
        let fc = FreeCamera::default();
        for proj in [ProjectionMode::Perspective, ProjectionMode::Orthographic] {
            let mats = build_camera_matrices(
                CameraMode::Wallpaper,
                proj,
                [0.0, 0.0],
                &fc,
                16.0 / 9.0,
                16.0 / 9.0,
                1.0,
                38.0,
                0.055,
                0.5,
                [0.5, 0.5],
            );
            // Project top-right corner of quad: (16/9 * 0.5, 0.5, 0.0, 1.0)
            let p = [16.0 / 9.0 * 0.5, 0.5, 0.0, 1.0];
            let m = mats.view_proj;
            let clip_x = m[0][0] * p[0] + m[1][0] * p[1] + m[2][0] * p[2] + m[3][0];
            let clip_y = m[0][1] * p[0] + m[1][1] * p[1] + m[2][1] * p[2] + m[3][1];
            let clip_w = m[0][3] * p[0] + m[1][3] * p[1] + m[2][3] * p[2] + m[3][3];
            assert!(((clip_x / clip_w) - 1.0).abs() < 1e-3, "proj={proj:?}");
            assert!(((clip_y / clip_w) - 1.0).abs() < 1e-3, "proj={proj:?}");
        }
    }

    #[test]
    fn pivot_point_stays_pinned_under_tilt() {
        let fc = FreeCamera::default();
        let tex_aspect = 16.0 / 9.0;
        let pivot_uv = [0.25, 0.7];
        let strength = 0.055;
        let project = |m: [[f32; 4]; 4], p: [f32; 3]| {
            let cx = m[0][0] * p[0] + m[1][0] * p[1] + m[2][0] * p[2] + m[3][0];
            let cy = m[0][1] * p[0] + m[1][1] * p[1] + m[2][1] * p[2] + m[3][1];
            let cw = m[0][3] * p[0] + m[1][3] * p[1] + m[2][3] * p[2] + m[3][3];
            (cx / cw, cy / cw)
        };
        let wx = (pivot_uv[0] - 0.5) * tex_aspect;
        let wy = 0.5 - pivot_uv[1];

        // 1. Orthographic: mid-plane pivot stays strictly pinned.
        let pivot_o = [wx, wy, 0.0];
        let o0 = build_camera_matrices(
            CameraMode::Wallpaper,
            ProjectionMode::Orthographic,
            [0.0, 0.0],
            &fc,
            tex_aspect,
            tex_aspect,
            1.0,
            38.0,
            strength,
            0.2,
            pivot_uv,
        );
        let o1 = build_camera_matrices(
            CameraMode::Wallpaper,
            ProjectionMode::Orthographic,
            [0.6, -0.4],
            &fc,
            tex_aspect,
            tex_aspect,
            1.0,
            38.0,
            strength,
            0.2,
            pivot_uv,
        );
        let (ox0, oy0) = project(o0.view_proj, pivot_o);
        let (ox1, oy1) = project(o1.view_proj, pivot_o);
        assert!((ox0 - ox1).abs() < 1e-4, "ortho pivot X drifted: {ox0} vs {ox1}");
        assert!((oy0 - oy1).abs() < 1e-4, "ortho pivot Y drifted: {oy0} vs {oy1}");

        // 2. Perspective: mid-plane pivot stays pinned modulo smooth overscan zoom.
        let pivot_p = [wx, wy, 0.0];
        let m0 = build_camera_matrices(
            CameraMode::Wallpaper,
            ProjectionMode::Perspective,
            [0.0, 0.0],
            &fc,
            tex_aspect,
            tex_aspect,
            1.0,
            38.0,
            strength,
            0.5,
            pivot_uv,
        );
        let m1 = build_camera_matrices(
            CameraMode::Wallpaper,
            ProjectionMode::Perspective,
            [0.6, -0.4],
            &fc,
            tex_aspect,
            tex_aspect,
            1.0,
            38.0,
            strength,
            0.5,
            pivot_uv,
        );
        let (x0, y0) = project(m0.view_proj, pivot_p);
        let (x1, y1) = project(m1.view_proj, pivot_p);
        let scale = m0.base_dist / m1.base_dist;
        assert!(
            (x0 * scale - x1).abs() < 1e-4,
            "persp pivot X drifted beyond overscan: {} vs {x1}",
            x0 * scale
        );
        assert!(
            (y0 * scale - y1).abs() < 1e-4,
            "persp pivot Y drifted beyond overscan: {} vs {y1}",
            y0 * scale
        );
    }

    #[test]
    fn wallpaper_zoom_stays_constant_across_cursor_movement() {
        let fc = FreeCamera::default();
        let dist = |offset: [f32; 2]| {
            build_camera_matrices(
                CameraMode::Wallpaper,
                ProjectionMode::Perspective,
                offset,
                &fc,
                16.0 / 9.0,
                16.0 / 9.0,
                1.0,
                38.0,
                0.055,
                0.5,
                [0.5, 0.5],
            )
            .base_dist
        };
        let d0 = dist([0.0, 0.0]);
        let d1 = dist([0.8, 0.0]);
        let d2 = dist([-1.0, 1.0]);
        assert!((d1 - d0).abs() < 1e-6, "zoom drifted at [0.8, 0.0]: {d0} vs {d1}");
        assert!((d2 - d0).abs() < 1e-6, "zoom drifted at [-1.0, 1.0]: {d0} vs {d2}");
    }

    #[test]
    fn aspect_mismatch_pans_within_excess_bounds() {
        let fc = FreeCamera::default();
        let canvas_w = 16.0f32 / 9.0;
        let max_yaw = 0.09f32;
        let max_pitch = max_yaw * (1.0 / canvas_w);
        let orbit_xy = |offset: [f32; 2], base_dist: f32| {
            let yaw = -offset[0] * max_yaw;
            let pitch = -offset[1] * max_pitch;
            let ox = base_dist * yaw.sin() * pitch.cos();
            let oy = -base_dist * pitch.sin();
            (ox, oy)
        };

        // 21:9 image on 16:9 screen: horizontal excess pan only, clamped to 85% of excess.
        let tex_wide = 21.0f32 / 9.0;
        let half_w_wide = 0.5 * canvas_w;
        let excess_x = (tex_wide * 0.5 - half_w_wide).max(0.0);
        let wide_right = build_camera_matrices(
            CameraMode::Wallpaper,
            ProjectionMode::Orthographic,
            [1.0, 0.0],
            &fc,
            canvas_w,
            tex_wide,
            1.0,
            38.0,
            0.0,
            0.5,
            [0.5, 0.5],
        );
        let (rox, roy) = orbit_xy([1.0, 0.0], wide_right.base_dist);
        let wide_pan_x = wide_right.eye_pos[0] - rox;
        let wide_pan_y = wide_right.eye_pos[1] - roy;
        assert!(wide_pan_x > 0.0);
        assert!(wide_pan_x <= excess_x);
        assert!(wide_pan_y.abs() < 1e-6);

        let wide_overshoot = build_camera_matrices(
            CameraMode::Wallpaper,
            ProjectionMode::Orthographic,
            [1.5, 0.0],
            &fc,
            canvas_w,
            tex_wide,
            1.0,
            38.0,
            0.0,
            0.5,
            [0.5, 0.5],
        );
        let (oox, _) = orbit_xy([1.5, 0.0], wide_overshoot.base_dist);
        let over_pan_x = wide_overshoot.eye_pos[0] - oox;
        assert!((over_pan_x - excess_x * 0.85).abs() < 1e-5);

        // 9:16 portrait image on 16:9 screen: vertical excess pan only.
        let tex_tall = 9.0f32 / 16.0;
        let half_h_tall = (tex_tall / canvas_w) * 0.5;
        let excess_y = (0.5 - half_h_tall).max(0.0);
        let tall_up = build_camera_matrices(
            CameraMode::Wallpaper,
            ProjectionMode::Orthographic,
            [0.0, -1.0],
            &fc,
            canvas_w,
            tex_tall,
            1.0,
            38.0,
            0.0,
            0.5,
            [0.5, 0.5],
        );
        let (tox, toy) = orbit_xy([0.0, -1.0], tall_up.base_dist);
        let tall_pan_x = tall_up.eye_pos[0] - tox;
        let tall_pan_y = tall_up.eye_pos[1] - toy;
        assert!(tall_pan_y > 0.0);
        assert!(tall_pan_y <= excess_y);
        assert!(tall_pan_x.abs() < 1e-6);

        // Matching 16:9 image on 16:9 screen: zero excess pan on both axes.
        let matched = build_camera_matrices(
            CameraMode::Wallpaper,
            ProjectionMode::Orthographic,
            [1.0, -1.0],
            &fc,
            canvas_w,
            canvas_w,
            1.0,
            38.0,
            0.0,
            0.5,
            [0.5, 0.5],
        );
        let (mox, moy) = orbit_xy([1.0, -1.0], matched.base_dist);
        assert!((matched.eye_pos[0] - mox).abs() < 1e-6);
        assert!((matched.eye_pos[1] - moy).abs() < 1e-6);
    }

    #[test]
    fn focus_plane_does_not_move_camera() {
        let fc = FreeCamera::default();
        for proj in [ProjectionMode::Perspective, ProjectionMode::Orthographic] {
            let m_near = build_camera_matrices(
                CameraMode::Wallpaper,
                proj,
                [0.4, -0.3],
                &fc,
                16.0 / 9.0,
                16.0 / 9.0,
                1.0,
                38.0,
                0.06,
                0.1,
                [0.3, 0.7],
            );
            let m_far = build_camera_matrices(
                CameraMode::Wallpaper,
                proj,
                [0.4, -0.3],
                &fc,
                16.0 / 9.0,
                16.0 / 9.0,
                1.0,
                38.0,
                0.06,
                0.9,
                [0.3, 0.7],
            );
            assert_eq!(m_near.eye_pos, m_far.eye_pos, "proj={proj:?}");
            assert_eq!(m_near.base_dist, m_far.base_dist, "proj={proj:?}");
            assert_eq!(m_near.view_proj, m_far.view_proj, "proj={proj:?}");
        }
    }
}
