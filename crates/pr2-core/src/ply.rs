use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Cursor, Read};
use std::path::{Path, PathBuf};

/// Spherical harmonics DC coefficient `Y_0^0 = 1 / (2 * sqrt(pi))`.
const SH_C0: f32 = 0.282_094_8;

/// Single world-space 3D Gaussian Splat parsed from a standard 3DGS `.ply` file
/// (e.g. exported by Apple FLiTo or other 3DGS generators).
#[derive(Debug, Clone, Copy)]
pub struct WorldSplat {
    /// Normalized centroid-centered position in `pr2` right-handed world space (+Y up, +Z toward viewer).
    pub pos: [f32; 3],
    /// Principal ellipsoid tangent axis `u` scaled by `s0` (in normalized scene units).
    pub u_axis: [f32; 3],
    /// Principal ellipsoid tangent axis `v` scaled by `s1` (in normalized scene units).
    pub v_axis: [f32; 3],
    /// Magnitude `s2` of the 3rd orthogonal ellipsoid axis `r2` (in normalized scene units).
    pub w_scale: f32,
    /// Linear RGB color.
    pub color: [f32; 3],
    /// Opacity in `[0, 1]`.
    pub alpha: f32,
}

/// Loaded true-3D foreground asset (centroid-centered and scaled to fit in a 1.0-unit cube).
#[derive(Debug, Clone)]
pub struct Foreground3dAsset {
    pub name: String,
    pub source_path: Option<PathBuf>,
    pub splats: Vec<WorldSplat>,
}

/// Transform applied to the 3D foreground layer on top of the 2.5D background.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Foreground3dTransform {
    pub scale: f32,
    pub offset: [f32; 3],
    pub yaw_deg: f32,
    pub pitch_deg: f32,
}

impl Default for Foreground3dTransform {
    fn default() -> Self {
        Self {
            scale: 0.65,
            offset: [0.0, 0.0, 0.35],
            yaw_deg: 0.0,
            pitch_deg: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlyFormat {
    Ascii,
    BinaryLittleEndian,
    BinaryBigEndian,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlyType {
    Char,
    UChar,
    Short,
    UShort,
    Int,
    UInt,
    Float,
    Double,
}

impl PlyType {
    fn from_str(s: &str) -> Option<Self> {
        match s {
            "char" | "int8" => Some(Self::Char),
            "uchar" | "uint8" => Some(Self::UChar),
            "short" | "int16" => Some(Self::Short),
            "ushort" | "uint16" => Some(Self::UShort),
            "int" | "int32" => Some(Self::Int),
            "uint" | "uint32" => Some(Self::UInt),
            "float" | "float32" => Some(Self::Float),
            "double" | "float64" => Some(Self::Double),
            _ => None,
        }
    }

    fn byte_len(self) -> usize {
        match self {
            Self::Char | Self::UChar => 1,
            Self::Short | Self::UShort => 2,
            Self::Int | Self::UInt | Self::Float => 4,
            Self::Double => 8,
        }
    }
}

#[derive(Debug, Clone)]
struct PlyProperty {
    name: String,
    ty: PlyType,
    offset: usize,
}

#[inline]
fn srgb_to_linear(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn read_binary_as_f32(buf: &[u8], ty: PlyType, big_endian: bool) -> f32 {
    if big_endian {
        match ty {
            PlyType::Char => (buf[0] as i8) as f32,
            PlyType::UChar => buf[0] as f32,
            PlyType::Short => i16::from_be_bytes([buf[0], buf[1]]) as f32,
            PlyType::UShort => u16::from_be_bytes([buf[0], buf[1]]) as f32,
            PlyType::Int => i32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]) as f32,
            PlyType::UInt => u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]) as f32,
            PlyType::Float => f32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]),
            PlyType::Double => {
                f64::from_be_bytes([
                    buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7],
                ]) as f32
            }
        }
    } else {
        match ty {
            PlyType::Char => (buf[0] as i8) as f32,
            PlyType::UChar => buf[0] as f32,
            PlyType::Short => i16::from_le_bytes([buf[0], buf[1]]) as f32,
            PlyType::UShort => u16::from_le_bytes([buf[0], buf[1]]) as f32,
            PlyType::Int => i32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as f32,
            PlyType::UInt => u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as f32,
            PlyType::Float => f32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]),
            PlyType::Double => {
                f64::from_le_bytes([
                    buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7],
                ]) as f32
            }
        }
    }
}

#[inline]
fn quat_to_basis_opencv_to_pr2(w: f32, x: f32, y: f32, z: f32) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let norm = (w * w + x * x + y * y + z * z).sqrt();
    let (w, x, y, z) = if norm > 1e-8 {
        (w / norm, x / norm, y / norm, z / norm)
    } else {
        (1.0, 0.0, 0.0, 0.0)
    };

    // Standard 3x3 rotation matrix columns (r0, r1, r2) from (w, x, y, z).
    let r0 = [
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y + w * z),
        2.0 * (x * z - w * y),
    ];
    let r1 = [
        2.0 * (x * y - w * z),
        1.0 - 2.0 * (x * x + z * z),
        2.0 * (y * z + w * x),
    ];
    let r2 = [
        2.0 * (x * z + w * y),
        2.0 * (y * z - w * x),
        1.0 - 2.0 * (x * x + y * y),
    ];

    // Apply OpenCV (+Y down, +Z forward) -> pr2 (+Y up, +Z toward viewer): (x, -y, -z).
    let flip = |v: [f32; 3]| [v[0], -v[1], -v[2]];
    let f0 = flip(r0);
    let f1 = flip(r1);
    let f2 = flip(r2);

    // Preserve right-handedness so cross(u, v) aligns with f2.
    let cx = f0[1] * f1[2] - f0[2] * f1[1];
    let cy = f0[2] * f1[0] - f0[0] * f1[2];
    let cz = f0[0] * f1[1] - f0[1] * f1[0];
    if cx * f2[0] + cy * f2[1] + cz * f2[2] < 0.0 {
        (f0, [-f1[0], -f1[1], -f1[2]], f2)
    } else {
        (f0, f1, f2)
    }
}

/// Load a standard 3D Gaussian Splatting `.ply` file (ascii, binary_little_endian, or binary_big_endian).
pub fn load_3dgs_ply(path: &Path) -> Result<Foreground3dAsset> {
    let bytes = std::fs::read(path)
        .with_context(|| format!("Failed to read PLY file: {}", path.display()))?;
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("foreground.ply")
        .to_string();
    let mut asset = parse_3dgs_ply_bytes(&bytes, name)?;
    asset.source_path = Some(path.to_path_buf());
    Ok(asset)
}

/// Parse 3D Gaussian Splatting `.ply` data from an in-memory byte slice.
pub fn parse_3dgs_ply_bytes(bytes: &[u8], name: String) -> Result<Foreground3dAsset> {
    let mut reader = BufReader::new(Cursor::new(bytes));
    let mut line = String::new();

    // First line must be "ply".
    reader.read_line(&mut line)?;
    if line.trim() != "ply" {
        bail!("Not a valid PLY file (missing 'ply' magic header)");
    }

    let mut format: Option<PlyFormat> = None;
    let mut vertex_count: usize = 0;
    let mut in_vertex_element = false;
    let mut properties: Vec<PlyProperty> = Vec::new();
    let mut stride: usize = 0;

    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            bail!("Unexpected EOF while reading PLY header");
        }
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with("comment") || trimmed.starts_with("obj_info") {
            continue;
        }
        if trimmed == "end_header" {
            break;
        }

        let parts: Vec<&str> = trimmed.split_whitespace().collect();
        match parts.first().copied() {
            Some("format") if parts.len() >= 2 => {
                format = match parts[1] {
                    "ascii" => Some(PlyFormat::Ascii),
                    "binary_little_endian" => Some(PlyFormat::BinaryLittleEndian),
                    "binary_big_endian" => Some(PlyFormat::BinaryBigEndian),
                    other => bail!("Unsupported PLY format: {other}"),
                };
            }
            Some("element") if parts.len() >= 3 => {
                if parts[1] == "vertex" {
                    vertex_count = parts[2]
                        .parse::<usize>()
                        .with_context(|| format!("Invalid vertex count: {}", parts[2]))?;
                    in_vertex_element = true;
                } else {
                    in_vertex_element = false;
                }
            }
            Some("property") if in_vertex_element && parts.len() >= 3 => {
                if parts[1] == "list" {
                    bail!("List properties inside PLY 'vertex' element are not supported");
                }
                let ty = PlyType::from_str(parts[1])
                    .with_context(|| format!("Unsupported PLY property type: {}", parts[1]))?;
                let prop_name = parts[2].to_string();
                let offset = stride;
                stride += ty.byte_len();
                properties.push(PlyProperty {
                    name: prop_name,
                    ty,
                    offset,
                });
            }
            _ => {}
        }
    }

    let format = format.context("Missing format specifier in PLY header")?;
    if vertex_count == 0 {
        bail!("PLY file contains zero vertices");
    }

    let prop_map: HashMap<&str, usize> = properties
        .iter()
        .enumerate()
        .map(|(i, p)| (p.name.as_str(), i))
        .collect();

    let idx_x = prop_map.get("x").copied().context("PLY missing property 'x'")?;
    let idx_y = prop_map.get("y").copied().context("PLY missing property 'y'")?;
    let idx_z = prop_map.get("z").copied().context("PLY missing property 'z'")?;

    let idx_dc = (
        prop_map.get("f_dc_0").copied(),
        prop_map.get("f_dc_1").copied(),
        prop_map.get("f_dc_2").copied(),
    );
    let idx_rgb = (
        prop_map.get("red").copied(),
        prop_map.get("green").copied(),
        prop_map.get("blue").copied(),
    );
    let idx_op = prop_map.get("opacity").copied();
    let idx_s = (
        prop_map.get("scale_0").copied(),
        prop_map.get("scale_1").copied(),
        prop_map.get("scale_2").copied(),
    );
    let idx_r = (
        prop_map.get("rot_0").copied(),
        prop_map.get("rot_1").copied(),
        prop_map.get("rot_2").copied(),
        prop_map.get("rot_3").copied(),
    );

    let data_offset = reader.stream_position()? as usize;
    let body = &bytes[data_offset..];

    let mut splats = Vec::with_capacity(vertex_count);
    let mut min_p = [f32::INFINITY; 3];
    let mut max_p = [f32::NEG_INFINITY; 3];
    let mut sum_p = [0.0f64; 3];

    let mut push_vertex = |get_val: &dyn Fn(usize) -> f32| {
        let raw_x = get_val(idx_x);
        let raw_y = get_val(idx_y);
        let raw_z = get_val(idx_z);
        if !raw_x.is_finite() || !raw_y.is_finite() || !raw_z.is_finite() {
            return;
        }

        let alpha = if let Some(io) = idx_op {
            let op = get_val(io);
            if !op.is_finite() {
                return;
            }
            1.0 / (1.0 + (-op).exp())
        } else {
            1.0
        };
        if alpha < 0.02 {
            return;
        }

        // Convert OpenCV (+Y down, +Z forward) -> pr2 world (+Y up, +Z toward viewer).
        let pos = [raw_x, -raw_y, -raw_z];

        let color = match idx_dc {
            (Some(i0), Some(i1), Some(i2)) => {
                let r = (0.5 + SH_C0 * get_val(i0)).clamp(0.0, 1.0);
                let g = (0.5 + SH_C0 * get_val(i1)).clamp(0.0, 1.0);
                let b = (0.5 + SH_C0 * get_val(i2)).clamp(0.0, 1.0);
                [srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b)]
            }
            _ => match idx_rgb {
                (Some(ir), Some(ig), Some(ib)) => {
                    let norm_r = if properties[ir].ty == PlyType::UChar { 255.0 } else { 1.0 };
                    let norm_g = if properties[ig].ty == PlyType::UChar { 255.0 } else { 1.0 };
                    let norm_b = if properties[ib].ty == PlyType::UChar { 255.0 } else { 1.0 };
                    [
                        srgb_to_linear(get_val(ir) / norm_r),
                        srgb_to_linear(get_val(ig) / norm_g),
                        srgb_to_linear(get_val(ib) / norm_b),
                    ]
                }
                _ => [0.8, 0.8, 0.8],
            },
        };

        let s0 = idx_s.0.map(|i| get_val(i).exp().clamp(1e-5, 10.0)).unwrap_or(0.005);
        let s1 = idx_s.1.map(|i| get_val(i).exp().clamp(1e-5, 10.0)).unwrap_or(0.005);
        let s2 = idx_s.2.map(|i| get_val(i).exp().clamp(1e-5, 10.0)).unwrap_or(0.005);

        let (r0, r1, _r2) = match idx_r {
            (Some(iw), Some(ix), Some(iy), Some(iz)) => {
                quat_to_basis_opencv_to_pr2(get_val(iw), get_val(ix), get_val(iy), get_val(iz))
            }
            _ => ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        };

        let u_axis = [r0[0] * s0, r0[1] * s0, r0[2] * s0];
        let v_axis = [r1[0] * s1, r1[1] * s1, r1[2] * s1];

        for k in 0..3 {
            min_p[k] = min_p[k].min(pos[k]);
            max_p[k] = max_p[k].max(pos[k]);
            sum_p[k] += pos[k] as f64;
        }
        splats.push(WorldSplat {
            pos,
            u_axis,
            v_axis,
            w_scale: s2,
            color,
            alpha,
        });
    };

    match format {
        PlyFormat::BinaryLittleEndian | PlyFormat::BinaryBigEndian => {
            let big_endian = format == PlyFormat::BinaryBigEndian;
            let needed = vertex_count.saturating_mul(stride);
            if body.len() < needed {
                bail!(
                    "PLY binary body truncated: expected {needed} bytes for {vertex_count} vertices, got {}",
                    body.len()
                );
            }
            for v in 0..vertex_count {
                let row = &body[v * stride..(v + 1) * stride];
                let get_val = |pi: usize| {
                    let p = &properties[pi];
                    read_binary_as_f32(&row[p.offset..p.offset + p.ty.byte_len()], p.ty, big_endian)
                };
                push_vertex(&get_val);
            }
        }
        PlyFormat::Ascii => {
            let mut body_reader = BufReader::new(Cursor::new(body));
            let mut vline = String::new();
            let mut vals = vec![0.0f32; properties.len()];
            for _ in 0..vertex_count {
                vline.clear();
                if body_reader.read_line(&mut vline)? == 0 {
                    break;
                }
                let t = vline.trim();
                if t.is_empty() {
                    continue;
                }
                for (i, tok) in t.split_whitespace().take(properties.len()).enumerate() {
                    vals[i] = tok.parse::<f32>().unwrap_or(0.0);
                }
                let get_val = |pi: usize| vals[pi];
                push_vertex(&get_val);
            }
        }
    }

    if splats.is_empty() {
        bail!("PLY file contained no visible splats (all opacity < 0.02 or invalid)");
    }

    // Center at centroid and scale uniformly so max AABB extent fits in a 1.0-unit cube.
    let inv_n = 1.0 / splats.len() as f64;
    let center = [
        (sum_p[0] * inv_n) as f32,
        (sum_p[1] * inv_n) as f32,
        (sum_p[2] * inv_n) as f32,
    ];
    let extent = [
        max_p[0] - min_p[0],
        max_p[1] - min_p[1],
        max_p[2] - min_p[2],
    ];
    let max_extent = extent[0].max(extent[1]).max(extent[2]).max(1e-4);
    let inv_ext = 1.0 / max_extent;

    for s in &mut splats {
        for k in 0..3 {
            s.pos[k] = (s.pos[k] - center[k]) * inv_ext;
            s.u_axis[k] *= inv_ext;
            s.v_axis[k] *= inv_ext;
        }
        s.w_scale *= inv_ext;
    }

    Ok(Foreground3dAsset {
        name,
        source_path: None,
        splats,
    })
}

trait StreamPos {
    fn stream_position(&mut self) -> std::io::Result<u64>;
}

impl<R: Read + std::io::Seek> StreamPos for BufReader<R> {
    fn stream_position(&mut self) -> std::io::Result<u64> {
        std::io::Seek::stream_position(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_binary_le_3dgs_ply_and_normalizes() {
        let mut buf = Vec::new();
        let header = concat!(
            "ply\n",
            "format binary_little_endian 1.0\n",
            "element vertex 3\n",
            "property float x\n",
            "property float y\n",
            "property float z\n",
            "property float f_dc_0\n",
            "property float f_dc_1\n",
            "property float f_dc_2\n",
            "property float opacity\n",
            "property float scale_0\n",
            "property float scale_1\n",
            "property float scale_2\n",
            "property float rot_0\n",
            "property float rot_1\n",
            "property float rot_2\n",
            "property float rot_3\n",
            "end_header\n",
        );
        buf.extend_from_slice(header.as_bytes());

        let push_f32 = |b: &mut Vec<u8>, v: f32| b.extend_from_slice(&v.to_le_bytes());
        // Vertex 0: visible, at (0, 2, 4) -> flipped (0, -2, -4)
        for v in [0.0, 2.0, 4.0, 0.0, 0.0, 0.0, 2.0, -2.0, -3.0, -4.0, 1.0, 0.0, 0.0, 0.0] {
            push_f32(&mut buf, v);
        }
        // Vertex 1: visible, at (2, 2, 4) -> flipped (2, -2, -4)
        for v in [2.0, 2.0, 4.0, 1.5, -1.0, 0.0, 0.0, -2.0, -2.0, -2.0, 1.0, 0.0, 0.0, 0.0] {
            push_f32(&mut buf, v);
        }
        // Vertex 2: culled by low opacity (sigmoid(-10) < 0.02)
        for v in [100.0, 100.0, 100.0, 0.0, 0.0, 0.0, -10.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0] {
            push_f32(&mut buf, v);
        }

        let asset = parse_3dgs_ply_bytes(&buf, "test.ply".into()).unwrap();
        assert_eq!(asset.splats.len(), 2, "low opacity splat should be culled");

        // Extent is 2.0 along X, centroid is (1, -2, -4) -> normalized positions (-0.5, 0, 0) and (0.5, 0, 0).
        assert!((asset.splats[0].pos[0] + 0.5).abs() < 1e-5);
        assert!((asset.splats[1].pos[0] - 0.5).abs() < 1e-5);
        assert!(asset.splats[0].pos[1].abs() < 1e-5);
        assert!(asset.splats[0].pos[2].abs() < 1e-5);

        // SH DC = 0 -> sRGB 0.5 -> linear ~0.214.
        assert!((asset.splats[0].color[0] - srgb_to_linear(0.5)).abs() < 1e-4);
        // Opacity = 0 -> sigmoid 0.5.
        assert!((asset.splats[1].alpha - 0.5).abs() < 1e-5);
        // Scales scaled by 1/2.0.
        let expected_u = (-2.0f32).exp() * 0.5;
        assert!((asset.splats[0].u_axis[0] - expected_u).abs() < 1e-5);
        assert!(asset.splats[0].w_scale > 0.0);
    }

    #[test]
    fn parses_ascii_ply_with_rgb_fallback() {
        let ascii = concat!(
            "ply\n",
            "format ascii 1.0\n",
            "element vertex 2\n",
            "property float x\n",
            "property float y\n",
            "property float z\n",
            "property uchar red\n",
            "property uchar green\n",
            "property uchar blue\n",
            "end_header\n",
            "0.0 0.0 0.0 255 0 128\n",
            "0.0 1.0 0.0 0 255 0\n",
        );
        let asset = parse_3dgs_ply_bytes(ascii.as_bytes(), "ascii.ply".into()).unwrap();
        assert_eq!(asset.splats.len(), 2);
        // Y is flipped: vertex 0 (y=0) is above vertex 1 (y=1 -> -1).
        assert!(asset.splats[0].pos[1] > asset.splats[1].pos[1]);
        assert!((asset.splats[0].color[0] - 1.0).abs() < 1e-5);
        assert!(asset.splats[0].color[1].abs() < 1e-5);
        assert!((asset.splats[1].color[1] - 1.0).abs() < 1e-5);
    }
}
