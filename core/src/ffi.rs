//! C ABI used by the Blender shell through ctypes. Fallible calls return 0 on success
//! or a text length, and -1 on failure with the reason available from `lkg_last_error`.
//! Panics are caught at this boundary so a bug here cannot take the host down.

use crate::{bridge, command, encode, math, quilt};
use serde_json::json;
use std::cell::RefCell;
use std::ffi::{c_char, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;

thread_local! {
    static LAST_ERROR: RefCell<String> = const { RefCell::new(String::new()) };
}

fn guard(call: impl FnOnce() -> Result<i32, String>) -> i32 {
    let outcome = catch_unwind(AssertUnwindSafe(call)).unwrap_or_else(|_| Err("internal error in lkgcore".into()));
    outcome.unwrap_or_else(|message| {
        LAST_ERROR.with(|slot| *slot.borrow_mut() = message);
        -1
    })
}

unsafe fn text<'a>(pointer: *const c_char) -> Result<&'a str, String> {
    if pointer.is_null() {
        return Err("null text argument".into());
    }
    CStr::from_ptr(pointer).to_str().map_err(|_| "text argument is not valid UTF-8".into())
}

unsafe fn write_text(value: &str, buffer: *mut c_char, capacity: usize) -> Result<i32, String> {
    let bytes = value.as_bytes();
    if buffer.is_null() || bytes.len() >= capacity || bytes.len() > i32::MAX as usize {
        return Err(format!("output needs {} bytes, buffer holds {capacity}", bytes.len() + 1));
    }
    std::ptr::copy_nonoverlapping(bytes.as_ptr(), buffer.cast::<u8>(), bytes.len());
    *buffer.add(bytes.len()) = 0;
    Ok(bytes.len() as i32)
}

#[no_mangle]
pub extern "C" fn lkg_abi_version() -> u32 {
    2
}

/// # Safety
/// `buffer` must point to `capacity` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn lkg_last_error(buffer: *mut c_char, capacity: usize) -> i32 {
    let message = LAST_ERROR.with(|slot| slot.borrow().clone());
    write_text(&message, buffer, capacity).unwrap_or(-1)
}

#[no_mangle]
pub extern "C" fn lkg_camera_distance(size: f64, fov_deg: f64) -> f64 {
    math::camera_distance(size, fov_deg)
}

/// # Safety
/// `offsets` and `shifts` must each point to `views` writable doubles.
#[no_mangle]
pub unsafe extern "C" fn lkg_view_params(
    views: u32,
    cone_deg: f64,
    fov_deg: f64,
    size: f64,
    offsets: *mut f64,
    shifts: *mut f64,
) -> i32 {
    guard(|| {
        if offsets.is_null() || shifts.is_null() || views == 0 || size <= 0.0 {
            return Err("view parameters need output buffers, at least one view, and a positive size".into());
        }
        let distance = math::camera_distance(size, fov_deg);
        for index in 0..views {
            let offset = math::view_offset(index, views, cone_deg, distance);
            *offsets.add(index as usize) = offset;
            *shifts.add(index as usize) = math::view_shift(offset, size);
        }
        Ok(0)
    })
}

#[no_mangle]
pub extern "C" fn lkg_disparity_factor(views: u32, cone_deg: f64, fov_deg: f64, aspect: f64, tile_w: u32) -> f64 {
    math::disparity_factor(views, cone_deg, fov_deg, aspect, tile_w)
}

/// # Safety
/// `near` and `far` must point to writable doubles.
#[no_mangle]
pub unsafe extern "C" fn lkg_depth_limits(k: f64, distance: f64, limit_px: f64, near: *mut f64, far: *mut f64) -> i32 {
    guard(|| {
        if near.is_null() || far.is_null() {
            return Err("depth limits need output pointers".into());
        }
        (*near, *far) = math::depth_limits(k, distance, limit_px);
        Ok(0)
    })
}

/// # Safety
/// `depths` must point to `count` readable doubles and `out` to a writable `DepthStats`.
#[no_mangle]
pub unsafe extern "C" fn lkg_depth_stats(
    depths: *const f64,
    count: usize,
    distance: f64,
    k: f64,
    sharp_px: f64,
    soft_px: f64,
    out: *mut math::DepthStats,
) -> i32 {
    guard(|| {
        if out.is_null() || (depths.is_null() && count > 0) {
            return Err("depth statistics need input and output pointers".into());
        }
        let samples = if count == 0 { &[][..] } else { std::slice::from_raw_parts(depths, count) };
        *out = math::depth_stats(samples, distance, k, sharp_px, soft_px);
        Ok(0)
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn lkg_fit_cone(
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
    math::fit_cone(z_near, z_far, distance, limit_px, views, fov_deg, aspect, tile_w, min_cone, max_cone)
}

#[no_mangle]
pub extern "C" fn lkg_fit_size(width: f64, height: f64, aspect: f64, margin: f64) -> f64 {
    math::fit_size(width, height, aspect, margin)
}

/// # Safety
/// `dir` and `out` must be NUL-terminated UTF-8 paths.
#[no_mangle]
pub unsafe extern "C" fn lkg_compose_quilt(
    dir: *const c_char,
    cols: u32,
    rows: u32,
    tile_w: u32,
    tile_h: u32,
    out: *const c_char,
) -> i32 {
    guard(|| {
        let layout = quilt::Layout::new(cols, rows, tile_w, tile_h)?;
        quilt::compose_dir(Path::new(text(dir)?), &layout, Path::new(text(out)?))?;
        Ok(0)
    })
}

/// # Safety
/// `buffer` must point to `capacity` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn lkg_bridge_status(buffer: *mut c_char, capacity: usize) -> i32 {
    guard(|| write_text(&bridge::status()?.to_string(), buffer, capacity))
}

/// # Safety
/// `path` must be a NUL-terminated UTF-8 path and `buffer` must point to `capacity` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn lkg_bridge_cast(
    path: *const c_char,
    cols: u32,
    rows: u32,
    aspect: f64,
    views: u32,
    buffer: *mut c_char,
    capacity: usize,
) -> i32 {
    guard(|| write_text(&bridge::cast(text(path)?, cols, rows, aspect, views)?.to_string(), buffer, capacity))
}

/// # Safety
/// `spread` and `fov_deg` must each point to `count` readable doubles.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn lkg_fit_cone_frames(
    spread: *const f64,
    fov_deg: *const f64,
    count: usize,
    limit_px: f64,
    views: u32,
    aspect: f64,
    tile_w: u32,
    min_cone: f64,
    max_cone: f64,
) -> f64 {
    if spread.is_null() || fov_deg.is_null() || count == 0 {
        return min_cone.min(max_cone);
    }
    let (spread, fov_deg) = (std::slice::from_raw_parts(spread, count), std::slice::from_raw_parts(fov_deg, count));
    math::fit_cone_frames(spread, fov_deg, limit_px, views, aspect, tile_w, min_cone, max_cone)
}

/// # Safety
/// `values` and `segments` must each point to `count` readable items and `out` to `count` writable doubles.
#[no_mangle]
pub unsafe extern "C" fn lkg_smooth_track(values: *const f64, segments: *const u32, count: usize, radius: u32, out: *mut f64) -> i32 {
    guard(|| {
        if values.is_null() || segments.is_null() || out.is_null() || count == 0 {
            return Err("a focus track needs at least one frame".into());
        }
        let (values, segments) = (std::slice::from_raw_parts(values, count), std::slice::from_raw_parts(segments, count));
        let track = math::smooth_track(values, segments, radius as usize).ok_or("Nothing is in view on any frame")?;
        std::ptr::copy_nonoverlapping(track.as_ptr(), out, count);
        Ok(0)
    })
}

#[no_mangle]
pub extern "C" fn lkg_assist_fstop(lens_mm: f64, distance: f64, cone_deg: f64, views: u32, strength: f64) -> f64 {
    math::assist_fstop(lens_mm, distance, cone_deg, views, strength)
}

/// # Safety
/// `tile_w` and `tile_h` must point to writable integers.
#[no_mangle]
pub unsafe extern "C" fn lkg_tile_dims(quilt_w: u32, quilt_h: u32, cols: u32, rows: u32, scale: f64, tile_w: *mut u32, tile_h: *mut u32) -> i32 {
    guard(|| {
        if tile_w.is_null() || tile_h.is_null() {
            return Err("tile size needs output pointers".into());
        }
        (*tile_w, *tile_h) = math::tile_dims(quilt_w, quilt_h, cols, rows, scale).ok_or("the quilt layout is not usable")?;
        Ok(0)
    })
}

/// Parses a typed command into a JSON action. A command that is not understood is a failure whose
/// message, from `lkg_last_error`, is written for the person who typed it.
///
/// # Safety
/// `line` must be NUL-terminated UTF-8 and `buffer` must point to `capacity` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn lkg_parse_command(line: *const c_char, buffer: *mut c_char, capacity: usize) -> i32 {
    guard(|| write_text(&command::parse(text(line)?)?.to_string(), buffer, capacity))
}

/// Starts encoding a folder of quilt frames into a video. Returns a positive handle.
///
/// # Safety
/// `frames_dir` and `out` must be NUL-terminated UTF-8 paths.
#[no_mangle]
pub unsafe extern "C" fn lkg_encode_start(frames_dir: *const c_char, fps: f64, out: *const c_char) -> i32 {
    guard(|| {
        let id = encode::start(Path::new(text(frames_dir)?), fps, Path::new(text(out)?))?;
        i32::try_from(id).map_err(|_| "too many encodes in one session".into())
    })
}

/// Writes `{"state": "running" | "done" | "failed", ...}` for an encode.
///
/// # Safety
/// `buffer` must point to `capacity` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn lkg_encode_poll(id: u32, buffer: *mut c_char, capacity: usize) -> i32 {
    guard(|| {
        let report = match encode::poll(id)? {
            encode::Poll::Running(frames) => json!({ "state": "running", "frames": frames }),
            encode::Poll::Done(path) => json!({ "state": "done", "path": path.to_string_lossy() }),
            encode::Poll::Failed(error) => json!({ "state": "failed", "error": error }),
        };
        write_text(&report.to_string(), buffer, capacity)
    })
}

#[no_mangle]
pub extern "C" fn lkg_encode_cancel(id: u32) -> i32 {
    guard(|| {
        encode::cancel(id);
        Ok(0)
    })
}

/// Writes the path of the ffmpeg that would encode a video, or fails with how to install it.
///
/// # Safety
/// `buffer` must point to `capacity` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn lkg_ffmpeg_path(buffer: *mut c_char, capacity: usize) -> i32 {
    guard(|| write_text(&encode::ffmpeg()?.to_string_lossy(), buffer, capacity))
}
