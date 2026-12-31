use bytemuck::{Pod, Zeroable};
use pr2_core::LayerAsset;

/// Compact 16-byte vertex for the adaptive textured surface mesh.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct MeshVertex {
    pub uv_depth: [f32; 4], // [u, v, raw_depth, 0.0]
}

/// High-resolution base grid (~2.5 px per quad on 1600×900; ~4 px on 2500×1777).
/// Keeps skipped cliff micro-quads tiny around intricate edges (leaves, feathers, beads).
pub const MESH_GRID_X: usize = 640;
pub const MESH_GRID_Y: usize = 360;

/// Strict depth cliff threshold for base 640×360 quads.
/// Subdivided 2×2 micro-quads use half this (`0.018`) so depth ramps never form spikes.
pub const MESH_CLIFF_DELTA: f32 = 0.036;

/// Tight 3×3 neighborhood range above which a pixel is masked as part of a depth cliff.
pub const CLIFF_MASK_RANGE: f32 = 0.042;

/// Compute a smooth depth buffer (tight 3×3 cliff-only snap) plus a binary cliff-slope mask.
pub fn prepare_smooth_mesh_depth(raw: &[f32], w: usize, h: usize) -> (Vec<f32>, Vec<bool>) {
    let src: Vec<f32> = raw.iter().map(|d| d.clamp(0.0, 1.0)).collect();
    let mut out = src.clone();
    let mut is_cliff = vec![false; w * h];
    if w < 3 || h < 3 {
        return (out, is_cliff);
    }
    for y in 0..h {
        let ya = y.saturating_sub(1);
        let yb = (y + 1).min(h - 1);
        for x in 0..w {
            let xa = x.saturating_sub(1);
            let xb = (x + 1).min(w - 1);
            let (mut mn, mut mx) = (f32::MAX, f32::MIN);
            for yy in ya..=yb {
                let row = yy * w;
                for xx in xa..=xb {
                    let v = src[row + xx];
                    if v < mn {
                        mn = v;
                    }
                    if v > mx {
                        mx = v;
                    }
                }
            }
            let range = mx - mn;
            let i = y * w + x;
            if range > CLIFF_MASK_RANGE {
                is_cliff[i] = true;
                let d = src[i];
                let lo = d - mn;
                let hi = mx - d;
                if lo > range * 0.20 && hi > range * 0.20 {
                    out[i] = if lo < hi { mn } else { mx };
                }
            }
        }
    }
    (out, is_cliff)
}

#[inline]
pub(crate) fn sample_bilinear(buf: &[f32], w: usize, h: usize, u: f32, v: f32) -> f32 {
    let fx = (u * (w - 1) as f32).clamp(0.0, (w - 1) as f32);
    let fy = (v * (h - 1) as f32).clamp(0.0, (h - 1) as f32);
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let d00 = buf[y0 * w + x0];
    let d10 = buf[y0 * w + x1];
    let d01 = buf[y1 * w + x0];
    let d11 = buf[y1 * w + x1];
    let a = d00 + (d10 - d00) * tx;
    let b = d01 + (d11 - d01) * tx;
    a + (b - a) * ty
}

#[inline]
pub(crate) fn sample_cliff(mask: &[bool], w: usize, h: usize, u: f32, v: f32) -> bool {
    let px = ((u * (w - 1) as f32).round() as usize).min(w - 1);
    let py = ((v * (h - 1) as f32).round() as usize).min(h - 1);
    mask[py * w + px]
}

#[inline]
pub(crate) fn quad_is_valid(
    d00: f32,
    d10: f32,
    d01: f32,
    d11: f32,
    c00: bool,
    c10: bool,
    c01: bool,
    c11: bool,
    max_delta: f32,
) -> bool {
    if c00 || c10 || c01 || c11 {
        return false;
    }
    let d_min = d00.min(d10).min(d01).min(d11);
    let d_max = d00.max(d10).max(d01).max(d11);
    d_max - d_min <= max_delta
}

/// Build a high-resolution crack-free grid mesh over strictly smooth regions of `layer`.
/// Any quad touching a cliff pixel or exceeding `MESH_CLIFF_DELTA` is subdivided 2×2
/// with a tighter threshold (`0.018`); cliff seams are never bridged into spikes.
pub fn build_surface_mesh(layer: &LayerAsset) -> (Vec<MeshVertex>, Vec<u32>) {
    build_surface_mesh_with_grid(layer, MESH_GRID_X, MESH_GRID_Y)
}

/// Same as `build_surface_mesh`, using a custom maximum grid resolution (e.g. lighter
/// `160×90` grid for the smooth AI backfill plate).
pub fn build_surface_mesh_with_grid(
    layer: &LayerAsset,
    max_gx: usize,
    max_gy: usize,
) -> (Vec<MeshVertex>, Vec<u32>) {
    let w = layer.width as usize;
    let h = layer.height as usize;
    if w < 2 || h < 2 {
        return (Vec::new(), Vec::new());
    }

    let (depth_buf, cliff_mask) = if layer.has_real_depth {
        prepare_smooth_mesh_depth(&layer.depth_f32, w, h)
    } else {
        (
            layer.depth_f32.iter().map(|d| d.clamp(0.0, 1.0)).collect(),
            vec![false; w * h],
        )
    };

    let gx = max_gx.min(w - 1).max(1);
    let gy = ((gx * h) / w).clamp(1, max_gy).min(h - 1);

    let mut verts = Vec::with_capacity((gx + 1) * (gy + 1) + 4096);
    let mut depths = Vec::with_capacity((gx + 1) * (gy + 1));
    let mut cliffs = Vec::with_capacity((gx + 1) * (gy + 1));

    for iy in 0..=gy {
        let v = iy as f32 / gy as f32;
        for ix in 0..=gx {
            let u = ix as f32 / gx as f32;
            let d = sample_bilinear(&depth_buf, w, h, u, v);
            verts.push(MeshVertex {
                uv_depth: [u, v, d, 0.0],
            });
            depths.push(d);
            cliffs.push(sample_cliff(&cliff_mask, w, h, u, v));
        }
    }

    let row_stride = gx + 1;
    let mut indices = Vec::with_capacity(gx * gy * 6);
    let inv_gx = 1.0 / gx as f32;
    let inv_gy = 1.0 / gy as f32;
    let sub_delta = MESH_CLIFF_DELTA * 0.5;

    for iy_blk in (0..gy).step_by(2) {
        for ix_blk in (0..gx).step_by(2) {
            // Merge flat 2×2 blocks of smooth quads into a single quad (2 tris instead of 8).
            if ix_blk + 1 < gx && iy_blk + 1 < gy {
                let mut block_clean = true;
                let mut d_min = f32::MAX;
                let mut d_max = f32::MIN;
                'blk: for oy in 0..=2 {
                    let row = (iy_blk + oy) * row_stride;
                    for ox in 0..=2 {
                        let idx = row + ix_blk + ox;
                        if cliffs[idx] {
                            block_clean = false;
                            break 'blk;
                        }
                        let d = depths[idx];
                        if d < d_min {
                            d_min = d;
                        }
                        if d > d_max {
                            d_max = d;
                        }
                    }
                }
                if block_clean && (d_max - d_min) <= 0.012 {
                    let a = (iy_blk * row_stride + ix_blk) as u32;
                    let b = (iy_blk * row_stride + ix_blk + 2) as u32;
                    let c = ((iy_blk + 2) * row_stride + ix_blk) as u32;
                    let d = ((iy_blk + 2) * row_stride + ix_blk + 2) as u32;
                    indices.extend_from_slice(&[a, c, b, b, c, d]);
                    continue;
                }
            }

            let y_lim = (iy_blk + 2).min(gy);
            let x_lim = (ix_blk + 2).min(gx);
            for iy in iy_blk..y_lim {
                let v0 = iy as f32 * inv_gy;
                let v1 = (iy + 1) as f32 * inv_gy;
                let vm = 0.5 * (v0 + v1);
                for ix in ix_blk..x_lim {
                    let i00 = iy * row_stride + ix;
                    let i10 = i00 + 1;
                    let i01 = i00 + row_stride;
                    let i11 = i01 + 1;

                    let (d00, d10, d01, d11) =
                        (depths[i00], depths[i10], depths[i01], depths[i11]);
                    let (c00, c10, c01, c11) =
                        (cliffs[i00], cliffs[i10], cliffs[i01], cliffs[i11]);

                    if quad_is_valid(d00, d10, d01, d11, c00, c10, c01, c11, MESH_CLIFF_DELTA) {
                        let a = i00 as u32;
                        let b = i10 as u32;
                        let c = i01 as u32;
                        let d = i11 as u32;
                        indices.extend_from_slice(&[a, c, b, b, c, d]);
                    } else if layer.has_real_depth {
                        let u0 = ix as f32 * inv_gx;
                        let u1 = (ix + 1) as f32 * inv_gx;
                        let um = 0.5 * (u0 + u1);

                        let dm0 = sample_bilinear(&depth_buf, w, h, um, v0);
                        let dm1 = sample_bilinear(&depth_buf, w, h, um, v1);
                        let d0m = sample_bilinear(&depth_buf, w, h, u0, vm);
                        let d1m = sample_bilinear(&depth_buf, w, h, u1, vm);
                        let dmm = sample_bilinear(&depth_buf, w, h, um, vm);

                        let cm0 = sample_cliff(&cliff_mask, w, h, um, v0);
                        let cm1 = sample_cliff(&cliff_mask, w, h, um, v1);
                        let c0m = sample_cliff(&cliff_mask, w, h, u0, vm);
                        let c1m = sample_cliff(&cliff_mask, w, h, u1, vm);
                        let cmm = sample_cliff(&cliff_mask, w, h, um, vm);

                        let ok0 = quad_is_valid(d00, dm0, d0m, dmm, c00, cm0, c0m, cmm, sub_delta);
                        let ok1 = quad_is_valid(dm0, d10, dmm, d1m, cm0, c10, cmm, c1m, sub_delta);
                        let ok2 = quad_is_valid(d0m, dmm, d01, dm1, c0m, cmm, c01, cm1, sub_delta);
                        let ok3 = quad_is_valid(dmm, d1m, dm1, d11, cmm, c1m, cm1, c11, sub_delta);
                        if !(ok0 || ok1 || ok2 || ok3) {
                            continue;
                        }

                        let base = verts.len() as u32;
                        verts.extend_from_slice(&[
                            MeshVertex { uv_depth: [um, v0, dm0, 0.0] },
                            MeshVertex { uv_depth: [u0, vm, d0m, 0.0] },
                            MeshVertex { uv_depth: [um, vm, dmm, 0.0] },
                            MeshVertex { uv_depth: [u1, vm, d1m, 0.0] },
                            MeshVertex { uv_depth: [um, v1, dm1, 0.0] },
                        ]);
                        let (itm, ilm, ic, irm, ibm) =
                            (base, base + 1, base + 2, base + 3, base + 4);
                        if ok0 {
                            indices.extend_from_slice(&[i00 as u32, ilm, itm, itm, ilm, ic]);
                        }
                        if ok1 {
                            indices.extend_from_slice(&[itm, ic, i10 as u32, i10 as u32, ic, irm]);
                        }
                        if ok2 {
                            indices.extend_from_slice(&[ilm, i01 as u32, ic, ic, i01 as u32, ibm]);
                        }
                        if ok3 {
                            indices.extend_from_slice(&[ic, ibm, irm, irm, ibm, i11 as u32]);
                        }
                    }
                }
            }
        }
    }

    (verts, indices)
}
