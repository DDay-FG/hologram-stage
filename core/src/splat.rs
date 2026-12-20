//! Renders 3D Gaussians, the kind FLiTo generates, straight into the views of a quilt.
//!
//! The Gaussians carry view-dependent colour as spherical harmonics, so each of the display's views
//! gets the colour meant for its own direction, which a mesh baked from them would lose. Views use
//! the same cameras as the rest of the core: they slide sideways and keep the focal plane fixed.
//!
//! Two things are particular to a light field display. Depth order is the same for every view,
//! because the cameras only move sideways, so a frame is sorted once. And each Gaussian is widened
//! horizontally by the distance its image moves between neighbouring views, which is the blur that
//! removes exactly the detail those views would disagree on and nothing else.

use crate::math;
use crate::quilt::{self, Layout};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

const MAX_GAUSSIANS: usize = 8_000_000;
/// Screen-space low-pass every splat gets, in square pixels, as in the antialiased 3DGS rasteriser.
const LOW_PASS: f32 = 0.3;
const MIN_ALPHA: f32 = 1.0 / 255.0;
const SH_C0: f32 = 0.282_094_8;
const SH_C1: f32 = 0.488_602_5;
const SH_C2: [f32; 5] = [1.092_548_4, -1.092_548_4, 0.315_391_57, -1.092_548_4, 0.546_274_2];
const SH_C3: [f32; 7] = [-0.590_043_6, 2.890_611_4, -0.457_045_8, 0.373_176_33, -0.457_045_8, 1.445_305_7, -0.590_043_6];

/// A set of Gaussians in its own object space, ready to render.
pub struct Cloud {
    pub positions: Vec<[f32; 3]>,
    /// Upper triangle of each covariance: xx, xy, xz, yy, yz, zz.
    covariances: Vec<[f32; 6]>,
    opacities: Vec<f32>,
    /// Spherical-harmonic coefficients, `coeffs` RGB triples per Gaussian.
    sh: Vec<f32>,
    coeffs: usize,
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

impl Cloud {
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// The colour a Gaussian shows when nothing depends on the view.
    pub fn base_color(&self, index: usize) -> [f32; 3] {
        let dc = &self.sh[index * self.coeffs * 3..][..3];
        [0, 1, 2].map(|c| (0.5 + SH_C0 * dc[c]).clamp(0.0, 1.0))
    }

    /// Reads a PLY in the layout of the original 3D Gaussian splatting code: little-endian floats,
    /// opacity as a logit, scale as a logarithm, and the higher harmonics channel by channel.
    pub fn from_ply(bytes: &[u8]) -> Result<Cloud, String> {
        let marker = b"end_header\n";
        let body = find(&bytes[..bytes.len().min(1 << 16)], marker).ok_or("not a PLY file: no header")? + marker.len();
        let head = std::str::from_utf8(&bytes[..body]).map_err(|_| "the PLY header is not text")?;
        if !head.starts_with("ply") || !head.lines().any(|l| l.trim() == "format binary_little_endian 1.0") {
            return Err("only binary little-endian PLY files are supported".into());
        }
        let (mut count, mut names, mut in_vertex) = (None, Vec::new(), false);
        for line in head.lines() {
            let words: Vec<&str> = line.split_whitespace().collect();
            match words.as_slice() {
                ["element", "vertex", n] if count.is_none() && names.is_empty() => {
                    count = n.parse::<usize>().ok();
                    in_vertex = true;
                }
                ["element", ..] => in_vertex = false,
                ["property", "float" | "float32", name] if in_vertex => names.push(*name),
                ["property", ..] if in_vertex => return Err("this PLY has properties that are not floats".into()),
                _ => {}
            }
        }
        let count = count.filter(|n| *n <= MAX_GAUSSIANS).ok_or("the PLY has no usable vertex count")?;
        let stride = names.len() * 4;
        if bytes.len() < body + count * stride {
            return Err("the PLY is shorter than its header says".into());
        }
        let column = |name: &str| names.iter().position(|n| *n == name).ok_or(format!("the PLY has no '{name}' property"));
        let group = |prefix: &str, n: usize| (0..n).map(|i| column(&format!("{prefix}{i}"))).collect::<Result<Vec<_>, _>>();
        let (xyz, dc) = ([column("x")?, column("y")?, column("z")?], group("f_dc_", 3)?);
        let (opacity, scale, rot) = (column("opacity")?, group("scale_", 3)?, group("rot_", 4)?);
        let rest_count = names.iter().filter(|n| n.starts_with("f_rest_")).count();
        let coeffs = 1 + rest_count / 3;
        if rest_count % 3 != 0 || ![1, 4, 9, 16].contains(&coeffs) {
            return Err(format!("unsupported spherical harmonics: {rest_count} extra coefficients"));
        }
        let rest = group("f_rest_", rest_count)?;

        let mut cloud = Cloud { positions: Vec::new(), covariances: Vec::new(), opacities: Vec::new(), sh: Vec::new(), coeffs };
        for record in bytes[body..body + count * stride].chunks_exact(stride) {
            let get = |c: usize| f32::from_le_bytes([record[c * 4], record[c * 4 + 1], record[c * 4 + 2], record[c * 4 + 3]]);
            let position = xyz.map(get);
            let alpha = 1.0 / (1.0 + (-get(opacity)).exp());
            let s = [get(scale[0]).exp(), get(scale[1]).exp(), get(scale[2]).exp()];
            let q = [get(rot[0]), get(rot[1]), get(rot[2]), get(rot[3])];
            let norm = q.iter().map(|v| v * v).sum::<f32>().sqrt();
            let usable = position.iter().chain(&s).all(|v| v.is_finite()) && norm.is_finite() && norm > 0.0;
            if !usable || !(alpha >= MIN_ALPHA) {
                continue;
            }
            let [w, x, y, z] = q.map(|v| v / norm);
            let r = [
                [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
                [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
                [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
            ];
            // Covariance is (R S)(R S)^T: rotate the squared scales into object space.
            let cov = |a: usize, b: usize| (0..3).map(|k| r[a][k] * r[b][k] * s[k] * s[k]).sum::<f32>();
            cloud.positions.push(position);
            cloud.covariances.push([cov(0, 0), cov(0, 1), cov(0, 2), cov(1, 1), cov(1, 2), cov(2, 2)]);
            cloud.opacities.push(alpha);
            cloud.sh.extend(dc.iter().map(|c| get(*c)));
            for k in 0..coeffs - 1 {
                // On disk: every coefficient of red, then green, then blue.
                cloud.sh.extend((0..3).map(|channel| get(rest[channel * (coeffs - 1) + k])));
            }
        }
        if cloud.is_empty() {
            return Err("the PLY holds no visible Gaussians".into());
        }
        Ok(cloud)
    }

    /// Loads a PLY once and keeps it until the file changes.
    pub fn load(path: &Path) -> Result<Arc<Cloud>, String> {
        static CACHE: Mutex<Option<HashMap<PathBuf, (SystemTime, Arc<Cloud>)>>> = Mutex::new(None);
        let name = path.display();
        let modified = std::fs::metadata(path).and_then(|m| m.modified()).map_err(|e| format!("cannot read {name}: {e}"))?;
        let mut guard = CACHE.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let cache = guard.get_or_insert_with(HashMap::new);
        if let Some((stamp, cloud)) = cache.get(path) {
            if *stamp == modified {
                return Ok(Arc::clone(cloud));
            }
        }
        let bytes = std::fs::read(path).map_err(|e| format!("cannot read {name}: {e}"))?;
        let cloud = Arc::new(Cloud::from_ply(&bytes).map_err(|e| format!("{name}: {e}"))?);
        // One hero and a few props is the normal case; a long session must not hold every file it ever saw.
        if cache.len() >= 8 {
            cache.clear();
        }
        cache.insert(path.to_path_buf(), (modified, Arc::clone(&cloud)));
        Ok(cloud)
    }

    fn color(&self, index: usize, dir: [f32; 3]) -> [f32; 3] {
        let sh = &self.sh[index * self.coeffs * 3..][..self.coeffs * 3];
        let [x, y, z] = dir;
        let mut basis = [0.0f32; 16];
        basis[0] = SH_C0;
        if self.coeffs > 1 {
            basis[1..4].copy_from_slice(&[-SH_C1 * y, SH_C1 * z, -SH_C1 * x]);
        }
        let (xx, yy, zz) = (x * x, y * y, z * z);
        if self.coeffs > 4 {
            let terms = [x * y, y * z, 2.0 * zz - xx - yy, x * z, xx - yy];
            (0..5).for_each(|i| basis[4 + i] = SH_C2[i] * terms[i]);
        }
        if self.coeffs > 9 {
            let terms = [
                y * (3.0 * xx - yy),
                x * y * z,
                y * (4.0 * zz - xx - yy),
                z * (2.0 * zz - 3.0 * xx - 3.0 * yy),
                x * (4.0 * zz - xx - yy),
                z * (xx - yy),
                x * (xx - 3.0 * yy),
            ];
            (0..7).for_each(|i| basis[9 + i] = SH_C3[i] * terms[i]);
        }
        [0, 1, 2].map(|c| (0.5 + (0..self.coeffs).map(|k| basis[k] * sh[k * 3 + c]).sum::<f32>()).max(0.0))
    }
}

/// A camera with Blender's axes: it looks along `-back`.
#[derive(Clone, Copy)]
pub struct Camera {
    pub position: [f64; 3],
    pub right: [f64; 3],
    pub up: [f64; 3],
    pub back: [f64; 3],
    /// Vertical field of view of the display's frame, in degrees.
    pub fov_deg: f64,
    pub aspect: f64,
}

/// A cloud placed in the scene. `matrix` maps object space to world space, row by row.
pub struct Object {
    pub cloud: Arc<Cloud>,
    pub matrix: [[f64; 4]; 4],
}

pub struct Shot {
    pub camera: Camera,
    /// Distance from the camera to the focal plane.
    pub focus: f64,
    pub cone_deg: f64,
    /// Width of the horizontal blur in view steps. Zero turns it off; one is the exact prefilter.
    pub prefilter: f64,
    pub layout: Layout,
}

pub enum Backdrop {
    Color([f32; 3]),
    /// A folder of `view_000.png`, ... tiles already rendered, which the Gaussians are drawn over.
    Tiles(PathBuf),
}

/// One Gaussian in the home camera's frame: `x` right, `y` up, `depth` forward.
struct Prepared {
    x: f32,
    y: f32,
    depth: f32,
    cov: [f32; 6],
    opacity: f32,
    /// Vector from the home camera to the Gaussian, in its object's own space, for the colour lookup.
    reach: [f32; 3],
    object: u32,
    index: u32,
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn apply(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [dot(m[0], v), dot(m[1], v), dot(m[2], v)]
}

fn inverse(m: &[[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let cofactor = |r: usize, c: usize| {
        let (r1, r2, c1, c2) = ((r + 1) % 3, (r + 2) % 3, (c + 1) % 3, (c + 2) % 3);
        m[r1][c1] * m[r2][c2] - m[r1][c2] * m[r2][c1]
    };
    let det = (0..3).map(|c| m[0][c] * cofactor(0, c)).sum::<f64>();
    if !det.is_finite() || det.abs() < 1e-300 {
        return None;
    }
    let mut out = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[c][r] = cofactor(r, c) / det;
        }
    }
    Some(out)
}

/// Moves every Gaussian into the home camera's frame and sorts them near to far. The result serves
/// every view of the frame. Also returns, per object, the camera's right axis in object space.
fn prepare(objects: &[Object], camera: &Camera) -> Result<(Vec<Prepared>, Vec<[f32; 3]>), String> {
    let axes = [camera.right, camera.up, camera.back];
    let mut prepared = Vec::with_capacity(objects.iter().map(|o| o.cloud.len()).sum());
    let mut rights = Vec::new();
    for (number, object) in objects.iter().enumerate() {
        let m = &object.matrix;
        let linear = [[m[0][0], m[0][1], m[0][2]], [m[1][0], m[1][1], m[1][2]], [m[2][0], m[2][1], m[2][2]]];
        let origin = [m[0][3], m[1][3], m[2][3]];
        let to_object = inverse(&linear).ok_or("an object's scale is zero, so it cannot be drawn")?;
        rights.push(apply(&to_object, camera.right).map(|v| v as f32));
        // Object space to camera space: the camera's axes as rows, times the object's matrix.
        let mut w = [[0.0f64; 3]; 3];
        for r in 0..3 {
            for c in 0..3 {
                w[r][c] = (0..3).map(|k| axes[r][k] * linear[k][c]).sum();
            }
        }
        for (index, (position, cov)) in object.cloud.positions.iter().zip(&object.cloud.covariances).enumerate() {
            let local = position.map(f64::from);
            let world = apply(&linear, local);
            let offset = [0, 1, 2].map(|k| world[k] + origin[k] - camera.position[k]);
            let depth = -dot(offset, camera.back);
            if !(depth > 1e-6) {
                continue;
            }
            let s = [[cov[0], cov[1], cov[2]], [cov[1], cov[3], cov[4]], [cov[2], cov[4], cov[5]]].map(|row| row.map(f64::from));
            // W S W^T, the covariance as the camera sees it.
            let ws: [[f64; 3]; 3] = std::array::from_fn(|r| std::array::from_fn(|c| (0..3).map(|k| w[r][k] * s[k][c]).sum()));
            let wsw = |a: usize, b: usize| (0..3).map(|k| ws[a][k] * w[b][k]).sum::<f64>() as f32;
            prepared.push(Prepared {
                x: dot(offset, camera.right) as f32,
                y: dot(offset, camera.up) as f32,
                depth: depth as f32,
                cov: [wsw(0, 0), wsw(0, 1), wsw(0, 2), wsw(1, 1), wsw(1, 2), wsw(2, 2)],
                opacity: object.cloud.opacities[index],
                reach: apply(&to_object, offset).map(|v| v as f32),
                object: number as u32,
                index: index as u32,
            });
        }
    }
    prepared.sort_unstable_by(|a, b| a.depth.total_cmp(&b.depth));
    Ok((prepared, rights))
}

/// Draws one view over `tile`, a top-down RGB image. `offset` is the camera's sideways move and
/// `blur` the horizontal prefilter, in pixels, of a point infinitely far behind the focal plane.
fn draw_view(prepared: &[Prepared], rights: &[[f32; 3]], objects: &[Object], shot: &Shot, offset: f32, blur: f32, tile: &mut [u8]) {
    let (width, height) = (shot.layout.tile_w as usize, shot.layout.tile_h as usize);
    let half = (shot.camera.fov_deg.to_radians() * 0.5).tan();
    let (fx, fy) = ((width as f64 * 0.5 / (half * shot.camera.aspect)) as f32, (height as f64 * 0.5 / half) as f32);
    let focus = shot.focus as f32;
    // The lens shift that keeps the focal plane's centre in the middle of the tile.
    let shift = -offset / focus;
    let mut color = vec![0.0f32; width * height * 3];
    let mut through = vec![1.0f32; width * height];
    for g in prepared {
        let (inv, x) = (1.0 / g.depth, g.x - offset);
        let (u, v) = (fx * (x * inv - shift) + width as f32 * 0.5, height as f32 * 0.5 - fy * g.y * inv);
        // Screen position's derivatives with respect to the camera-space position.
        let (jx, jxz, jy, jyz) = (fx * inv, fx * x * inv * inv, -fy * inv, -fy * g.y * inv * inv);
        let [cxx, cxy, cxz, cyy, cyz, czz] = g.cov;
        let a = jx * jx * cxx + 2.0 * jx * jxz * cxz + jxz * jxz * czz;
        let b = jx * jy * cxy + jx * jyz * cxz + jxz * jy * cyz + jxz * jyz * czz;
        let c = jy * jy * cyy + 2.0 * jy * jyz * cyz + jyz * jyz * czz;
        let sharp = (a * c - b * b).max(0.0);
        let spread = blur * (1.0 - focus * inv).abs();
        // A box as wide as the move between neighbouring views has a variance of its width squared over twelve.
        let (a, c) = (a + LOW_PASS + spread * spread / 12.0, c + LOW_PASS);
        let det = a * c - b * b;
        if !(det > 0.0) {
            continue;
        }
        // Widening a splat must not brighten it: keep the light it carries the same.
        let alpha = g.opacity * (sharp / det).sqrt();
        if !(alpha >= MIN_ALPHA) {
            continue;
        }
        // Beyond this squared distance the splat is too faint to change a pixel.
        let limit = (2.0 * (alpha / MIN_ALPHA).ln()).min(12.0);
        let (reach_x, reach_y) = ((limit * a).sqrt(), (limit * c).sqrt());
        if u + reach_x < 0.0 || v + reach_y < 0.0 || u - reach_x >= width as f32 || v - reach_y >= height as f32 {
            continue;
        }
        let (x0, x1) = ((u - reach_x).floor().max(0.0) as usize, ((u + reach_x).ceil() as usize).min(width - 1));
        let (y0, y1) = ((v - reach_y).floor().max(0.0) as usize, ((v + reach_y).ceil() as usize).min(height - 1));
        let (ia, ib, ic) = (c / det, -b / det, a / det);
        let right = rights[g.object as usize];
        let dir = [0, 1, 2].map(|k| g.reach[k] - offset * right[k]);
        let length = dir.iter().map(|d| d * d).sum::<f32>().sqrt();
        let rgb = objects[g.object as usize].cloud.color(g.index as usize, dir.map(|d| d / length));
        for py in y0..=y1 {
            let dy = py as f32 + 0.5 - v;
            for px in x0..=x1 {
                let dx = px as f32 + 0.5 - u;
                let power = -0.5 * (ia * dx * dx + ic * dy * dy) - ib * dx * dy;
                if power > 0.0 {
                    continue;
                }
                let coverage = (alpha * power.exp()).min(0.99);
                let pixel = py * width + px;
                let open = through[pixel];
                if coverage < MIN_ALPHA || open < 1e-4 {
                    continue;
                }
                let weight = coverage * open;
                color[pixel * 3] += rgb[0] * weight;
                color[pixel * 3 + 1] += rgb[1] * weight;
                color[pixel * 3 + 2] += rgb[2] * weight;
                through[pixel] = open * (1.0 - coverage);
            }
        }
    }
    for (pixel, open) in through.iter().enumerate() {
        for channel in 0..3 {
            let behind = tile[pixel * 3 + channel] as f32 / 255.0;
            let value = color[pixel * 3 + channel] + open * behind;
            tile[pixel * 3 + channel] = (value.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        }
    }
}

/// Renders every view of a frame and returns the quilt as top-down RGB.
pub fn render_quilt(shot: &Shot, objects: &[Object], backdrop: &Backdrop) -> Result<Vec<u8>, String> {
    let layout = &shot.layout;
    let views = layout.views();
    let usable = [shot.focus, shot.cone_deg, shot.prefilter, shot.camera.fov_deg, shot.camera.aspect].iter().all(|v| v.is_finite());
    if !usable || shot.focus <= 0.0 || shot.camera.aspect <= 0.0 || !(1.0..=175.0).contains(&shot.camera.fov_deg) {
        return Err("the camera for the Gaussians is not usable".into());
    }
    let (prepared, rights) = prepare(objects, &shot.camera)?;
    let blur = shot.prefilter * math::disparity_factor(views, shot.cone_deg, shot.camera.fov_deg, shot.camera.aspect, layout.tile_w);
    let tile_bytes = layout.tile_w as usize * layout.tile_h as usize * 3;
    let start = |view: u32| -> Result<Vec<u8>, String> {
        match backdrop {
            Backdrop::Color(rgb) => {
                let pixel = rgb.map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
                Ok(pixel.iter().copied().cycle().take(tile_bytes).collect())
            }
            Backdrop::Tiles(dir) => quilt::read_tile(&dir.join(format!("view_{view:03}.png")), layout),
        }
    };
    let workers = std::thread::available_parallelism().map_or(4, |n| n.get()).min(views as usize).max(1);
    let (prepared, rights) = (&prepared, &rights);
    let tiles: Vec<Result<Vec<(u32, Vec<u8>)>, String>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|worker| {
                let start = &start;
                scope.spawn(move || {
                    let mut done = Vec::new();
                    for view in (0..views).filter(|v| *v as usize % workers == worker) {
                        let mut tile = start(view)?;
                        let offset = math::view_offset(view, views, shot.cone_deg, shot.focus);
                        draw_view(prepared, rights, objects, shot, offset as f32, blur as f32, &mut tile);
                        done.push((view, tile));
                    }
                    Ok(done)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("a render thread failed".into()))).collect()
    });
    let mut quilt = layout.blank();
    for batch in tiles {
        for (view, tile) in batch? {
            layout.blit(&mut quilt, view, &tile);
        }
    }
    Ok(quilt)
}

/// Renders a frame's quilt to a PNG.
pub fn write_quilt(shot: &Shot, objects: &[Object], backdrop: &Backdrop, out: &Path) -> Result<(), String> {
    let quilt = render_quilt(shot, objects, backdrop)?;
    quilt::write_png(out, shot.layout.width(), shot.layout.height(), &quilt)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    const IDENTITY: [[f64; 4]; 4] = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];

    /// A PLY as FLiTo writes it, with degree-1 harmonics. Each Gaussian: position, sigma, RGB, opacity.
    pub(crate) fn ply(gaussians: &[([f32; 3], f32, [f32; 3], f32)]) -> Vec<u8> {
        let mut names: Vec<String> = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"].map(String::from).to_vec();
        names.extend((0..9).map(|i| format!("f_rest_{i}")));
        names.extend(["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"].map(String::from));
        let mut out = format!("ply\nformat binary_little_endian 1.0\nelement vertex {}\n", gaussians.len());
        names.iter().for_each(|name| out += &format!("property float {name}\n"));
        let mut bytes = (out + "end_header\n").into_bytes();
        for (position, sigma, rgb, opacity) in gaussians {
            let mut row = vec![position[0], position[1], position[2], 0.0, 0.0, 0.0];
            row.extend(rgb.map(|c| (c - 0.5) / SH_C0));
            row.extend([0.0; 9]);
            row.push((opacity / (1.0 - opacity)).ln());
            row.extend([sigma.ln(); 3]);
            row.extend([1.0, 0.0, 0.0, 0.0]);
            row.iter().for_each(|v| bytes.extend(v.to_le_bytes()));
        }
        bytes
    }

    /// A camera at the origin looking along +Y with Z up, as a Blender character faces it.
    fn shot(prefilter: f64) -> Shot {
        let camera = Camera { position: [0.0, 0.0, 0.0], right: [1.0, 0.0, 0.0], up: [0.0, 0.0, 1.0], back: [0.0, -1.0, 0.0], fov_deg: 14.0, aspect: 0.5625 };
        Shot { camera, focus: 8.0, cone_deg: 40.0, prefilter, layout: Layout::new(5, 1, 90, 160).unwrap() }
    }

    fn object(gaussians: &[([f32; 3], f32, [f32; 3], f32)]) -> Vec<Object> {
        vec![Object { cloud: Arc::new(Cloud::from_ply(&ply(gaussians)).unwrap()), matrix: IDENTITY }]
    }

    /// Centre of brightness and its horizontal and vertical spread, for one tile of a quilt.
    fn blob(quilt: &[u8], layout: &Layout, view: u32, channel: usize) -> (f64, f64, f64, f64) {
        let (x0, y0) = layout.origin(view);
        let (mut sum, mut sx, mut sy, mut sxx, mut syy) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for y in 0..layout.tile_h {
            for x in 0..layout.tile_w {
                let value = quilt[((y0 + y) * layout.width() + x0 + x) as usize * 3 + channel] as f64;
                let (px, py) = (x as f64 + 0.5, y as f64 + 0.5);
                sum += value;
                sx += value * px;
                sy += value * py;
                sxx += value * px * px;
                syy += value * py * py;
            }
        }
        let (cx, cy) = (sx / sum, sy / sum);
        (cx, cy, (sxx / sum - cx * cx).sqrt(), (syy / sum - cy * cy).sqrt())
    }

    #[test]
    fn reads_the_layout_flito_writes() {
        let cloud = Cloud::from_ply(&ply(&[([1.0, 2.0, 3.0], 0.1, [0.9, 0.5, 0.1], 0.8), ([0.0; 3], 0.1, [0.5; 3], 0.001)])).unwrap();
        assert_eq!((cloud.len(), cloud.coeffs), (1, 4), "an invisible Gaussian is dropped");
        assert_eq!(cloud.positions[0], [1.0, 2.0, 3.0]);
        assert!((cloud.opacities[0] - 0.8).abs() < 1e-6 && (cloud.covariances[0][0] - 0.01).abs() < 1e-6);
        let color = cloud.base_color(0);
        assert!((color[0] - 0.9).abs() < 1e-5 && (color[2] - 0.1).abs() < 1e-5);
        assert!(Cloud::from_ply(b"ply\nformat ascii 1.0\nend_header\n").is_err());
        assert!(Cloud::from_ply(b"not a ply").is_err());
        let mut short = ply(&[([0.0; 3], 0.1, [0.5; 3], 0.8)]);
        short.truncate(short.len() - 4);
        assert!(Cloud::from_ply(&short).unwrap_err().contains("shorter"));
    }

    #[test]
    fn harmonics_change_colour_with_direction() {
        let mut cloud = Cloud::from_ply(&ply(&[([0.0; 3], 0.1, [0.5; 3], 0.8)])).unwrap();
        // Red brightens toward +x: the degree-1 x coefficient carries a minus sign in the basis.
        cloud.sh[3 * 3] = -1.0;
        let (toward, away) = (cloud.color(0, [1.0, 0.0, 0.0]), cloud.color(0, [-1.0, 0.0, 0.0]));
        assert!(toward[0] > 0.9 && away[0] < 0.1 && (toward[1] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn focal_plane_stays_put_and_depth_slides_between_views() {
        let shot = shot(0.0);
        let layout = shot.layout;
        // Green on the focal plane, red well behind it, both on the camera's axis.
        let objects = object(&[([0.0, 8.0, 0.0], 0.02, [0.0, 1.0, 0.0], 0.95), ([0.0, 12.0, 0.0], 0.02, [1.0, 0.0, 0.0], 0.95)]);
        let quilt = render_quilt(&shot, &objects, &Backdrop::Color([0.0; 3])).unwrap();
        let (first, last) = (blob(&quilt, &layout, 0, 1), blob(&quilt, &layout, 4, 1));
        assert!((first.0 - 45.0).abs() < 0.05 && (last.0 - 45.0).abs() < 0.05 && (first.1 - 80.0).abs() < 0.05, "{first:?} {last:?}");
        // From the leftmost camera a point behind the focal plane sits left of centre, by the core's own disparity.
        let (left, right) = (blob(&quilt, &layout, 0, 0).0, blob(&quilt, &layout, 4, 0).0);
        let distance = math::camera_distance(shot.focus * (7f64.to_radians()).tan(), 14.0);
        let reach = math::view_offset(4, 5, 40.0, distance) * (1.0 - 8.0 / 12.0) * 90.0 / (2.0 * distance * 7f64.to_radians().tan() * 0.5625);
        assert!(left < 45.0 && right > 45.0 && ((right - 45.0) - reach).abs() < 0.3, "{left} {right} expected ±{reach}");
    }

    #[test]
    fn nearer_gaussians_hide_farther_ones_and_gaps_show_the_backdrop() {
        let shot = shot(0.0);
        let objects = object(&[([0.0, 9.0, 0.0], 0.2, [0.0, 1.0, 0.0], 0.99), ([0.0, 7.0, 0.0], 0.2, [1.0, 0.0, 0.0], 0.99)]);
        let quilt = render_quilt(&shot, &objects, &Backdrop::Color([0.0, 0.0, 1.0])).unwrap();
        let (x0, y0) = shot.layout.origin(2);
        let at = |x: u32, y: u32| &quilt[((y0 + y) * shot.layout.width() + x0 + x) as usize * 3..][..3];
        assert!(at(45, 80)[0] > 240 && at(45, 80)[1] < 15, "the near red one covers the green one: {:?}", at(45, 80));
        assert_eq!(at(2, 2), [0, 0, 255], "an empty corner is the backdrop");
    }

    #[test]
    fn the_prefilter_blurs_sideways_only_and_only_off_the_focal_plane() {
        let far = object(&[([0.0, 14.0, 0.0], 0.02, [1.0; 3], 0.9)]);
        let near = object(&[([0.0, 8.0, 0.0], 0.02, [1.0; 3], 0.9)]);
        let (plain, filtered) = (shot(0.0), shot(1.0));
        let layout = plain.layout;
        let render = |s: &Shot, o: &[Object]| blob(&render_quilt(s, o, &Backdrop::Color([0.0; 3])).unwrap(), &layout, 2, 0);
        let (a, b) = (render(&plain, &far), render(&filtered, &far));
        assert!(b.2 > a.2 * 1.5 && (b.3 - a.3).abs() < 0.05, "wider {} -> {}, as tall {} -> {}", a.2, b.2, a.3, b.3);
        let (c, d) = (render(&plain, &near), render(&filtered, &near));
        assert!((c.2 - d.2).abs() < 1e-3, "nothing on the focal plane is blurred");
    }

    #[test]
    fn objects_can_be_moved_scaled_and_refused() {
        let shot = shot(0.0);
        let mut objects = object(&[([0.0, 0.0, 0.0], 0.01, [1.0; 3], 0.9)]);
        // Twice the size, moved onto the focal plane and a little to the right.
        objects[0].matrix = [[2.0, 0.0, 0.0, 0.2], [0.0, 2.0, 0.0, 8.0], [0.0, 0.0, 2.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
        let quilt = render_quilt(&shot, &objects, &Backdrop::Color([0.0; 3])).unwrap();
        let seen = blob(&quilt, &shot.layout, 2, 0);
        let expected = 45.0 + 0.2 / (8.0 * 7f64.to_radians().tan() * 0.5625) * 45.0;
        assert!((seen.0 - expected).abs() < 0.1, "{} vs {expected}", seen.0);
        objects[0].matrix[0][0] = 0.0;
        objects[0].matrix[1][1] = 0.0;
        assert!(render_quilt(&shot, &objects, &Backdrop::Color([0.0; 3])).unwrap_err().contains("scale is zero"));
    }
}
