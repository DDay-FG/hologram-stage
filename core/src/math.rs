//! View geometry and depth budget for lenticular multi-view displays.
//!
//! Conventions: `size` is the half-height of the focal plane, `distance` is the
//! camera-to-focal-plane distance, and depths are measured from the camera plane
//! along the view axis. Disparity is in tile pixels between neighbouring views.

fn half_tan(deg: f64) -> f64 {
    (deg.to_radians() * 0.5).tan()
}

/// Distance that makes a focal plane of half-height `size` fill the vertical field of view.
pub fn camera_distance(size: f64, fov_deg: f64) -> f64 {
    size / half_tan(fov_deg)
}

/// Sideways camera offset of view `index`. Views are spaced evenly in angle across the cone.
pub fn view_offset(index: u32, views: u32, cone_deg: f64, distance: f64) -> f64 {
    if views < 2 {
        return 0.0;
    }
    let t = index as f64 / (views - 1) as f64 - 0.5;
    distance * (t * cone_deg.to_radians()).tan()
}

/// Lens shift that keeps the focal plane fixed, as a fraction of the focal plane height.
pub fn view_shift(offset: f64, size: f64) -> f64 {
    -offset / (2.0 * size)
}

/// Neighbour-view disparity, in tile pixels, of a point infinitely far behind the focal plane.
/// Uses the outermost pair of views, whose baseline is the widest, so limits derived from it
/// hold for every pair. Independent of scene scale.
pub fn disparity_factor(views: u32, cone_deg: f64, fov_deg: f64, aspect: f64, tile_w: u32) -> f64 {
    if views < 2 || aspect <= 0.0 {
        return 0.0;
    }
    let half = cone_deg.to_radians() * 0.5;
    let step = cone_deg.to_radians() / (views - 1) as f64;
    (half.tan() - (half - step).tan()) * tile_w as f64 / (2.0 * aspect * half_tan(fov_deg))
}

/// Signed disparity of a point at `depth`: negative in front of the focal plane, positive behind.
pub fn disparity(k: f64, distance: f64, depth: f64) -> f64 {
    k * (1.0 - distance / depth)
}

/// Nearest and farthest depths whose disparity stays within `limit_px`.
pub fn depth_limits(k: f64, distance: f64, limit_px: f64) -> (f64, f64) {
    if k <= 0.0 {
        return (0.0, f64::INFINITY);
    }
    let r = limit_px / k;
    let far = if r < 1.0 { distance / (1.0 - r) } else { f64::INFINITY };
    (distance / (1.0 + r), far)
}

/// Widest cone, within `[min_cone, max_cone]`, that keeps both depths within `limit_px`.
/// Returns the narrowest cone when the input cannot be fitted or is not usable.
#[allow(clippy::too_many_arguments)]
pub fn fit_cone(
    z_near: f64,
    z_far: f64,
    distance: f64,
    limit_px: f64,
    views: u32,
    fov_deg: f64,
    aspect: f64,
    tile_w: u32,
    min_cone: f64,
    max_cone: f64,
) -> f64 {
    if ![z_near, z_far, distance].iter().all(|v| v.is_finite()) || z_near <= 0.0 || z_far <= 0.0 {
        return min_cone.min(max_cone);
    }
    let worst = depth_spread(distance, z_near).max(depth_spread(distance, z_far));
    fit_cone_frames(&[worst], &[fov_deg], limit_px, views, aspect, tile_w, min_cone, max_cone)
}

/// How far a depth sits from the focal plane, as the share of the disparity factor it uses.
pub fn depth_spread(distance: f64, depth: f64) -> f64 {
    (1.0 - distance / depth).abs()
}

/// One cone for a whole shot: the widest, within `[min_cone, max_cone]`, that keeps every frame's
/// worst depth spread within `limit_px`. Each frame has its own field of view, so a zoom is honoured.
/// Returns the narrowest cone when the shot cannot be fitted or the input is not usable.
#[allow(clippy::too_many_arguments)]
pub fn fit_cone_frames(
    spread: &[f64],
    fov_deg: &[f64],
    limit_px: f64,
    views: u32,
    aspect: f64,
    tile_w: u32,
    min_cone: f64,
    max_cone: f64,
) -> f64 {
    let (low, high) = (min_cone.min(max_cone), max_cone);
    let finite = |values: &[f64]| values.iter().all(|v| v.is_finite());
    if spread.is_empty() || spread.len() != fov_deg.len() || !finite(spread) || !finite(fov_deg) || !finite(&[limit_px, low, high]) {
        return low;
    }
    let fits = |cone: f64| {
        spread.iter().zip(fov_deg).all(|(worst, fov)| disparity_factor(views, cone, *fov, aspect, tile_w) * worst <= limit_px)
    };
    if fits(high) {
        return high;
    }
    if !fits(low) {
        return low;
    }
    // Disparity grows with the cone, so bisect for the widest cone that still fits.
    let (mut inside, mut outside) = (low, high);
    for _ in 0..60 {
        let middle = 0.5 * (inside + outside);
        if fits(middle) {
            inside = middle;
        } else {
            outside = middle;
        }
    }
    inside
}

/// Focal half-height that frames a `width` by `height` subject with a margin on every side.
pub fn fit_size(width: f64, height: f64, aspect: f64, margin: f64) -> f64 {
    (height * 0.5).max(width / (2.0 * aspect)) * (1.0 + margin)
}

/// Tile size for a quilt scaled by `scale`. A video encoder needs both sides of the quilt even,
/// so a tile side is made even whenever an odd number of tiles runs along it.
pub fn tile_dims(quilt_w: u32, quilt_h: u32, cols: u32, rows: u32, scale: f64) -> Option<(u32, u32)> {
    if cols == 0 || rows == 0 || !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    let side = |quilt: u32, count: u32| {
        let size = ((quilt / count) as f64 * scale).round().max(2.0) as u32;
        size - (size % 2) * (count % 2)
    };
    Some((side(quilt_w, cols), side(quilt_h, rows)))
}

/// F-stop whose aperture is `strength` view steps wide. Depth of field then blurs away exactly the
/// detail that neighbouring views would disagree on, which softens what lies beyond the depth budget
/// and leaves the focal plane sharp. Assumes one scene unit is one metre.
pub fn assist_fstop(lens_mm: f64, distance: f64, cone_deg: f64, views: u32, strength: f64) -> f64 {
    const RANGE: (f64, f64) = (0.1, 128.0);
    if views < 2 {
        return RANGE.1;
    }
    let step = distance * (cone_deg.to_radians() / (views - 1) as f64).tan();
    let fstop = lens_mm * 1e-3 / (step * strength);
    if fstop.is_finite() && fstop > 0.0 {
        fstop.clamp(RANGE.0, RANGE.1)
    } else {
        RANGE.1
    }
}

/// Fills the gaps in a per-frame track and smooths it. A gap is a non-finite value: a frame where
/// nothing was in view. `segments[i]` names the camera on frame `i`, and nothing is carried across a
/// cut except to fill a camera that never saw anything. `radius` is in frames; zero only fills gaps.
/// Returns `None` when no frame has a value.
pub fn smooth_track(values: &[f64], segments: &[u32], radius: usize) -> Option<Vec<f64>> {
    if values.len() != segments.len() || !values.iter().any(|v| v.is_finite()) {
        return None;
    }
    let mut runs = Vec::new();
    let mut start = 0;
    for i in 1..=values.len() {
        if i == values.len() || segments[i] != segments[start] {
            runs.push(start..i);
            start = i;
        }
    }
    let mut filled = values.to_vec();
    for run in &runs {
        let known: Vec<usize> = run.clone().filter(|&i| values[i].is_finite()).collect();
        for i in run.clone().filter(|&i| !values[i].is_finite()) {
            let before = known.iter().rev().find(|&&k| k < i);
            let after = known.iter().find(|&&k| k > i);
            filled[i] = match (before, after) {
                (Some(&a), Some(&b)) => values[a] + (values[b] - values[a]) * (i - a) as f64 / (b - a) as f64,
                (Some(&a), None) | (None, Some(&a)) => values[a],
                (None, None) => f64::NAN,
            };
        }
    }
    // A camera that saw nothing on any of its frames borrows the nearest frame that has a value.
    for i in 0..filled.len() {
        if !filled[i].is_finite() {
            let nearest = (0..filled.len()).filter(|&j| values[j].is_finite()).min_by_key(|&j| j.abs_diff(i))?;
            filled[i] = values[nearest];
        }
    }
    let mut smooth = filled.clone();
    for run in runs.iter().filter(|_| radius > 0) {
        for i in run.clone() {
            let (low, high) = (i.saturating_sub(radius).max(run.start), (i + radius).min(run.end - 1));
            let (mut total, mut weight) = (0.0, 0.0);
            for j in low..=high {
                let w = (radius + 1 - j.abs_diff(i)) as f64;
                total += filled[j] * w;
                weight += w;
            }
            smooth[i] = total / weight;
        }
    }
    Some(smooth)
}

/// Shares of the depth samples by disparity band.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct DepthStats {
    pub count: u64,
    pub sharp: f64,
    pub soft: f64,
    pub broken: f64,
    /// Share of samples in front of the focal plane.
    pub front: f64,
}

pub fn depth_stats(depths: &[f64], distance: f64, k: f64, sharp_px: f64, soft_px: f64) -> DepthStats {
    let (mut count, mut sharp, mut soft, mut front) = (0u64, 0u64, 0u64, 0u64);
    for &depth in depths.iter().filter(|v| v.is_finite() && **v > 0.0) {
        count += 1;
        let d = disparity(k, distance, depth).abs();
        if d <= sharp_px {
            sharp += 1;
        } else if d <= soft_px {
            soft += 1;
        }
        if depth < distance {
            front += 1;
        }
    }
    if count == 0 {
        return DepthStats::default();
    }
    let share = |n: u64| n as f64 / count as f64;
    DepthStats { count, sharp: share(sharp), soft: share(soft), broken: share(count - sharp - soft), front: share(front) }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GO: (u32, f64, f64, f64, u32) = (66, 54.0, 14.0, 0.5625, 372);

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9 * (1.0 + a.abs().max(b.abs()))
    }

    #[test]
    fn views_are_symmetric_and_span_the_cone() {
        let d = camera_distance(1.0, 14.0);
        let first = view_offset(0, 66, 54.0, d);
        let last = view_offset(65, 66, 54.0, d);
        assert!(close(first, -last));
        assert!(close(last, d * 27f64.to_radians().tan()));
        assert_eq!(view_offset(0, 1, 54.0, d), 0.0);
    }

    #[test]
    fn shift_cancels_offset_at_the_focal_plane() {
        // A shift of one full height moves the view by 2 * size at the focal plane.
        let offset = 0.37;
        assert!(close(view_shift(offset, 1.5) * 2.0 * 1.5, -offset));
    }

    #[test]
    fn disparity_factor_is_the_widest_neighbour_pair() {
        let (views, cone, fov, aspect, tile_w) = GO;
        let k = disparity_factor(views, cone, fov, aspect, tile_w);
        assert!((k - 48.8).abs() < 0.3, "k = {k}");
        // It must equal the disparity produced by the two outermost cameras.
        let (size, depth) = (1.0, 1.0e9);
        let d = camera_distance(size, fov);
        let baseline = view_offset(views - 1, views, cone, d) - view_offset(views - 2, views, cone, d);
        let pixels = baseline * (1.0 - d / depth) * tile_w as f64 / (2.0 * size * aspect);
        assert!((k - pixels).abs() < 1e-6, "{k} vs {pixels}");
        // And it must exceed the centre pair's.
        let centre = view_offset(33, views, cone, d) - view_offset(32, views, cone, d);
        assert!(baseline > centre);
    }

    #[test]
    fn limits_invert_disparity() {
        let k = disparity_factor(GO.0, GO.1, GO.2, GO.3, GO.4);
        let d = 8.0;
        let (near, far) = depth_limits(k, d, 2.5);
        assert!(close(disparity(k, d, near), -2.5));
        assert!(close(disparity(k, d, far), 2.5));
        assert!(close(disparity(k, d, d), 0.0));
        assert!(depth_limits(k, d, k * 2.0).1.is_infinite());
    }

    #[test]
    fn fitted_cone_puts_the_worst_depth_on_the_limit() {
        let (views, _, fov, aspect, tile_w) = GO;
        let d = 8.0;
        let cone = fit_cone(7.0, 9.5, d, 2.5, views, fov, aspect, tile_w, 5.0, 54.0);
        assert!(cone > 5.0 && cone < 54.0);
        let k = disparity_factor(views, cone, fov, aspect, tile_w);
        let worst = disparity(k, d, 7.0).abs().max(disparity(k, d, 9.5).abs());
        assert!((worst - 2.5).abs() < 1e-6);
        // A flat subject keeps the full cone; a hopeless or unusable one gets the narrowest.
        assert_eq!(fit_cone(d, d, d, 2.5, views, fov, aspect, tile_w, 5.0, 54.0), 54.0);
        assert_eq!(fit_cone(0.5, 500.0, d, 2.5, views, fov, aspect, tile_w, 5.0, 54.0), 5.0);
        assert_eq!(fit_cone(-0.5, 9.0, d, 2.5, views, fov, aspect, tile_w, 5.0, 54.0), 5.0);
        assert_eq!(fit_cone(f64::NAN, 9.0, d, 2.5, views, fov, aspect, tile_w, 5.0, 54.0), 5.0);
        // A floor above the ceiling must not panic.
        assert_eq!(fit_cone(7.0, 9.5, d, 2.5, views, fov, aspect, tile_w, 60.0, 54.0), 54.0);
    }

    #[test]
    fn one_cone_fits_every_frame_of_a_shot() {
        let (views, _, _, aspect, tile_w) = GO;
        // The second frame is both deeper and zoomed in, so it decides the cone.
        let (spread, fov) = ([0.02, 0.09, 0.01], [14.0, 10.0, 14.0]);
        let cone = fit_cone_frames(&spread, &fov, 2.5, views, aspect, tile_w, 5.0, 54.0);
        let used: Vec<f64> = spread.iter().zip(fov).map(|(s, f)| disparity_factor(views, cone, f, aspect, tile_w) * s).collect();
        assert!((used[1] - 2.5).abs() < 1e-6 && used[0] < 2.5 && used[2] < 2.5, "{used:?}");
        assert_eq!(fit_cone_frames(&[], &[], 2.5, views, aspect, tile_w, 5.0, 54.0), 5.0);
        assert_eq!(fit_cone_frames(&[0.1], &[14.0, 14.0], 2.5, views, aspect, tile_w, 5.0, 54.0), 5.0);
        assert_eq!(fit_cone_frames(&[0.0, 0.0], &[14.0, 30.0], 2.5, views, aspect, tile_w, 5.0, 54.0), 54.0);
    }

    #[test]
    fn tiles_scale_and_keep_the_quilt_even() {
        assert_eq!(tile_dims(4092, 4092, 11, 6, 1.0), Some((372, 682)));
        assert_eq!(tile_dims(4092, 4092, 11, 6, 0.5), Some((186, 341)));
        // Eleven tiles of 93 would make an odd quilt, so the tile narrows to 92.
        assert_eq!(tile_dims(4092, 4092, 11, 6, 0.25), Some((92, 171)));
        assert_eq!(tile_dims(4092, 4092, 11, 6, 0.0001), Some((2, 2)));
        assert_eq!(tile_dims(4092, 4092, 0, 6, 1.0), None);
        assert_eq!(tile_dims(4092, 4092, 11, 6, f64::NAN), None);
    }

    #[test]
    fn assist_aperture_is_one_view_step() {
        let (lens, distance, cone, views) = (97.7, 4.0, 54.0, 66);
        let fstop = assist_fstop(lens, distance, cone, views, 1.0);
        let step = view_offset(33, views, cone, distance) - view_offset(32, views, cone, distance);
        assert!((lens * 1e-3 / fstop - step).abs() < 1e-4 * step, "aperture {} vs step {step}", lens * 1e-3 / fstop);
        assert!(close(assist_fstop(lens, distance, cone, views, 2.0) * 2.0, fstop));
        assert_eq!(assist_fstop(lens, 0.0, cone, views, 1.0), 128.0);
        assert_eq!(assist_fstop(lens, distance, cone, 1, 1.0), 128.0);
        assert_eq!(assist_fstop(lens, 1.0e9, cone, views, 1.0), 0.1);
    }

    #[test]
    fn tracks_fill_gaps_and_never_smooth_across_a_cut() {
        let nan = f64::NAN;
        // One camera: gaps are interpolated inside and held at the ends.
        let filled = smooth_track(&[nan, 2.0, nan, nan, 5.0, nan], &[0; 6], 0).unwrap();
        assert_eq!(filled, vec![2.0, 2.0, 3.0, 4.0, 5.0, 5.0]);
        // A cut between two cameras: each side keeps its own level however wide the smoothing.
        let cut = smooth_track(&[1.0, 1.0, 1.0, 9.0, 9.0, 9.0], &[0, 0, 0, 1, 1, 1], 5).unwrap();
        assert_eq!(cut, vec![1.0, 1.0, 1.0, 9.0, 9.0, 9.0]);
        // Smoothing spreads a step, keeps a constant, and stays between the extremes.
        let step = smooth_track(&[0.0, 0.0, 0.0, 6.0, 6.0, 6.0], &[0; 6], 1).unwrap();
        assert!(step[2] > 0.0 && step[3] < 6.0 && step[0] == 0.0 && step[5] == 6.0, "{step:?}");
        assert!(close(step[2] + step[3], 6.0));
        // A camera that never sees anything borrows the nearest value; a shot with none has no track.
        assert_eq!(smooth_track(&[nan, nan, 4.0], &[0, 0, 1], 3).unwrap(), vec![4.0, 4.0, 4.0]);
        assert!(smooth_track(&[nan, nan], &[0, 0], 2).is_none());
        assert!(smooth_track(&[1.0], &[0, 0], 2).is_none());
        assert!(smooth_track(&[], &[], 2).is_none());
    }

    #[test]
    fn fit_size_respects_the_tighter_dimension() {
        assert!(close(fit_size(1.0, 2.0, 0.5625, 0.0), 1.0));
        assert!(close(fit_size(2.0, 1.0, 0.5625, 0.0), 2.0 / (2.0 * 0.5625)));
        assert!(close(fit_size(1.0, 2.0, 0.5625, 0.1), 1.1));
    }

    #[test]
    fn stats_bucket_samples_by_disparity() {
        let k = 40.0;
        let d = 10.0;
        // Disparities: 0, about -0.4, about +3.6, about -10.
        let s = depth_stats(&[10.0, 9.9, 11.0, 8.0, f64::NAN, -1.0], d, k, 1.0, 2.5);
        assert_eq!(s.count, 4);
        assert!(close(s.sharp, 0.5) && close(s.soft, 0.0) && close(s.broken, 0.5) && close(s.front, 0.5));
        assert_eq!(depth_stats(&[], d, k, 1.0, 2.5), DepthStats::default());
    }
}
