"""ctypes bindings for lkgcore, the Rust core that holds the display math."""

import ctypes
import json
import os
from pathlib import Path

import numpy as np

_LIBRARY = Path(__file__).parent / "bin" / "liblkgcore.dylib"
_ABI = 2
_TEXT_CAPACITY = 1 << 16


class CoreError(RuntimeError):
    """Raised when the Rust core reports a failure."""


class DepthStats(ctypes.Structure):
    _fields_ = [("count", ctypes.c_uint64)] + [(name, ctypes.c_double) for name in ("sharp", "soft", "broken", "front")]


_lib = None


def _load():
    global _lib
    if _lib is not None:
        return _lib
    if not _LIBRARY.is_file():
        raise CoreError(f"Native core is missing: {_LIBRARY}")
    lib = ctypes.CDLL(str(_LIBRARY))
    f64, u32, i32, text, size = ctypes.c_double, ctypes.c_uint32, ctypes.c_int32, ctypes.c_char_p, ctypes.c_size_t
    f64p = ctypes.POINTER(f64)
    # Writable buffers are typed as char pointers so an immutable bytes object can never be passed.
    out = ctypes.POINTER(ctypes.c_char)
    signatures = {
        "lkg_abi_version": (u32, []),
        "lkg_last_error": (i32, [out, size]),
        "lkg_camera_distance": (f64, [f64, f64]),
        "lkg_view_params": (i32, [u32, f64, f64, f64, f64p, f64p]),
        "lkg_disparity_factor": (f64, [u32, f64, f64, f64, u32]),
        "lkg_depth_limits": (i32, [f64, f64, f64, f64p, f64p]),
        "lkg_depth_stats": (i32, [f64p, size, f64, f64, f64, f64, ctypes.POINTER(DepthStats)]),
        "lkg_fit_cone": (f64, [f64, f64, f64, f64, u32, f64, f64, u32, f64, f64]),
        "lkg_fit_size": (f64, [f64, f64, f64, f64]),
        "lkg_compose_quilt": (i32, [text, u32, u32, u32, u32, text]),
        "lkg_bridge_status": (i32, [out, size]),
        "lkg_bridge_cast": (i32, [text, u32, u32, f64, u32, out, size]),
        "lkg_fit_cone_frames": (f64, [f64p, f64p, size, f64, u32, f64, u32, f64, f64]),
        "lkg_smooth_track": (i32, [f64p, ctypes.POINTER(u32), size, u32, f64p]),
        "lkg_assist_fstop": (f64, [f64, f64, f64, u32, f64]),
        "lkg_tile_dims": (i32, [u32, u32, u32, u32, f64, ctypes.POINTER(u32), ctypes.POINTER(u32)]),
        "lkg_parse_command": (i32, [text, out, size]),
        "lkg_encode_start": (i32, [text, f64, text]),
        "lkg_encode_poll": (i32, [u32, out, size]),
        "lkg_encode_cancel": (i32, [u32]),
        "lkg_ffmpeg_path": (i32, [out, size]),
    }
    for name, (result, arguments) in signatures.items():
        function = getattr(lib, name)
        function.restype, function.argtypes = result, arguments
    if lib.lkg_abi_version() != _ABI:
        raise CoreError("Native core does not match this version of the extension; rebuild it")
    _lib = lib
    return lib


def _check(code):
    if code < 0:
        buffer = ctypes.create_string_buffer(_TEXT_CAPACITY)
        _load().lkg_last_error(buffer, len(buffer))
        raise CoreError(buffer.value.decode("utf-8", "replace") or "native core failed")
    return code


def _json_call(function, *arguments):
    buffer = ctypes.create_string_buffer(_TEXT_CAPACITY)
    _check(function(*arguments, buffer, len(buffer)))
    return json.loads(buffer.value.decode("utf-8"))


def camera_distance(size, fov_deg):
    return _load().lkg_camera_distance(size, fov_deg)


def view_params(views, cone_deg, fov_deg, size):
    """Per-view camera offsets and lens shifts (in focal-plane heights)."""
    offsets, shifts = (ctypes.c_double * views)(), (ctypes.c_double * views)()
    _check(_load().lkg_view_params(views, cone_deg, fov_deg, size, offsets, shifts))
    return list(offsets), list(shifts)


def disparity_factor(views, cone_deg, fov_deg, aspect, tile_w):
    return _load().lkg_disparity_factor(views, cone_deg, fov_deg, aspect, tile_w)


def depth_limits(k, distance, limit_px):
    near, far = ctypes.c_double(), ctypes.c_double()
    _check(_load().lkg_depth_limits(k, distance, limit_px, ctypes.byref(near), ctypes.byref(far)))
    return near.value, far.value


def depth_stats(depths, distance, k, sharp_px, soft_px):
    samples = np.ascontiguousarray(depths, dtype=np.float64)
    stats = DepthStats()
    pointer = samples.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    _check(_load().lkg_depth_stats(pointer, samples.size, distance, k, sharp_px, soft_px, ctypes.byref(stats)))
    return stats


def fit_cone(z_near, z_far, distance, limit_px, views, fov_deg, aspect, tile_w, min_cone, max_cone):
    return _load().lkg_fit_cone(z_near, z_far, distance, limit_px, views, fov_deg, aspect, tile_w, min_cone, max_cone)


def fit_size(width, height, aspect, margin):
    return _load().lkg_fit_size(width, height, aspect, margin)


def compose_quilt(tiles_dir, cols, rows, tile_w, tile_h, out_path):
    _check(_load().lkg_compose_quilt(os.fsencode(tiles_dir), cols, rows, tile_w, tile_h, os.fsencode(out_path)))


def bridge_status():
    return _json_call(_load().lkg_bridge_status)


def bridge_cast(path, cols, rows, aspect, views):
    return _json_call(_load().lkg_bridge_cast, os.fsencode(path), cols, rows, aspect, views)


def _doubles(values):
    array = np.ascontiguousarray(values, dtype=np.float64)
    return array, array.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def fit_cone_frames(spread, fov_deg, limit_px, views, aspect, tile_w, min_cone, max_cone):
    """One cone for a shot, from each frame's worst depth spread and field of view."""
    (spread, spread_p), (fov, fov_p) = _doubles(spread), _doubles(fov_deg)
    return _load().lkg_fit_cone_frames(spread_p, fov_p, min(spread.size, fov.size), limit_px, views, aspect, tile_w, min_cone, max_cone)


def smooth_track(values, segments, radius):
    """Fills gaps (NaN) in a per-frame track and smooths it without crossing a camera cut."""
    values, values_p = _doubles(values)
    segments = np.ascontiguousarray(segments, dtype=np.uint32)
    if values.size != segments.size:
        raise CoreError("a focus track and its cameras must be the same length")
    out = np.empty(values.size, dtype=np.float64)
    pointers = segments.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), out.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    _check(_load().lkg_smooth_track(values_p, pointers[0], values.size, max(int(radius), 0), pointers[1]))
    return out


def assist_fstop(lens_mm, distance, cone_deg, views, strength):
    return _load().lkg_assist_fstop(lens_mm, distance, cone_deg, views, strength)


def tile_dims(quilt_w, quilt_h, cols, rows, scale):
    width, height = ctypes.c_uint32(), ctypes.c_uint32()
    _check(_load().lkg_tile_dims(quilt_w, quilt_h, cols, rows, scale, ctypes.byref(width), ctypes.byref(height)))
    return width.value, height.value


def parse_command(line):
    """A typed command as an action dict. Raises CoreError with a message meant for the person typing."""
    return _json_call(_load().lkg_parse_command, line.encode("utf-8", "replace"))


def encode_start(frames_dir, fps, out_path):
    return _check(_load().lkg_encode_start(os.fsencode(frames_dir), fps, os.fsencode(out_path)))


def encode_poll(handle):
    return _json_call(_load().lkg_encode_poll, handle)


def encode_cancel(handle):
    _load().lkg_encode_cancel(handle)


def ffmpeg_path():
    """Path of the ffmpeg that encodes videos. Raises CoreError with install advice when there is none."""
    buffer = ctypes.create_string_buffer(_TEXT_CAPACITY)
    _check(_load().lkg_ffmpeg_path(buffer, len(buffer)))
    return buffer.value.decode("utf-8", "replace")
