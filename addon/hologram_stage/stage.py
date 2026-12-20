"""Scene-side plumbing: measuring a shot, placing cameras, and drawing the depth guide.

A key scene is a hero (the character) inside a scene, over a range of frames. The fit walks the
frames, keeps the focal plane on the hero, and chooses one view cone for the whole shot. The
display math (view offsets, lens shift, disparity, depth limits, cone fit, focus smoothing) lives
in the Rust core; what stays here is Blender plumbing.

Two rules protect the artist's work: nothing here writes to a camera the artist placed, and
rendering goes through a temporary camera that has no animation, constraints, or parent.
"""

import json
import math
from contextlib import contextmanager
from dataclasses import dataclass

import bpy
import numpy as np
from mathutils import Matrix, Vector

from . import core

GUIDE_TAG = "hologram_stage_guide"
GUIDE_KEY = "hologram_stage_guide_key"
CAMERA_TAG = "hologram_stage_camera"
MAX_SAMPLES = 200_000
# Depth samples kept per frame for the report and the cone fit.
KEPT_SAMPLES = 4096
# Rays across and down the centre view when measuring a scene's depth.
RAY_GRID = (48, 88)
# Fewer hero points in view than this and the frame focuses on the scene instead.
HERO_MIN_POINTS = 8
# Frames sampled when framing a hero across its whole animation.
MOTION_SAMPLES = 24
# Share of the hero's height kept, measured down from the top.
BAND = {"FULL": 1.0, "BUST": 0.40, "HEAD": 0.18}
MIN_EXTENT = 1e-6
# Settings that change what a fit produces. The cone and the focus offset are applied afterwards.
FIT_KEYS = ("focus_bias", "scene_focus", "focus_smooth", "fit_to", "auto_cone", "min_cone", "sharp_px", "soft_px",
            "cols", "rows", "quilt_w", "quilt_h", "aspect", "device_cone")


class StageError(RuntimeError):
    """A problem the user can fix, shown on the status line."""


@dataclass
class Sample:
    """What one frame of the shot looks like from its camera."""
    camera: str
    fov: float
    focus: float
    offset: float
    hero: np.ndarray
    world: np.ndarray


@dataclass
class Track:
    """A stored fit: the camera, field of view, and focal distance of every fitted frame."""
    frames: np.ndarray
    cameras: list
    fov: np.ndarray
    focus: np.ndarray
    signature: str


def settings(context):
    return context.scene.hologram_stage


def views(st):
    return st.cols * st.rows


def tile_size(st, scale=1.0):
    return core.tile_dims(st.quilt_w, st.quilt_h, st.cols, st.rows, scale)


def half_tan(fov_deg):
    return math.tan(math.radians(fov_deg) / 2.0)


def tagged(scene, tag, kind):
    return next((obj for obj in scene.objects if obj.get(tag) and obj.type == kind), None)


def shot_frames(scene):
    return list(range(scene.frame_start, scene.frame_end + 1, max(scene.frame_step, 1)))


def sync_device(st):
    """Reads quilt layout and view cone from the connected Looking Glass. Returns its name."""
    status = core.bridge_status()
    device = next((d for d in status.get("devices", []) if isinstance(d.get("calibration"), dict)), None)
    if device is None:
        raise StageError("Bridge is running but no Looking Glass is connected")
    # Validate everything before touching a setting, so a bad reply cannot leave a half-applied device.
    try:
        quilt = device["defaultQuilt"]
        cols, rows = int(quilt["tileX"]), int(quilt["tileY"])
        width, height, aspect = int(quilt["quiltX"]), int(quilt["quiltY"]), float(quilt["quiltAspect"])
        cone = float(device["calibration"]["viewCone"]["value"])
    except (KeyError, TypeError, ValueError) as error:
        raise StageError(f"Bridge described a display this version cannot read ({error!r})") from error
    if min(cols, rows) < 1 or width < cols or height < rows or aspect <= 0.0 or not 1.0 <= cone <= 120.0:
        raise StageError("Bridge described a display with an unusable quilt layout")
    first = not st.device_name
    st.cols, st.rows, st.quilt_w, st.quilt_h, st.aspect, st.device_cone = cols, rows, width, height, aspect, cone
    st.cone = cone if first else min(st.cone, cone)
    st.device_name = f"{device.get('hwid') or 'Looking Glass'} ({device.get('hardwareVersion') or '?'})"
    return st.device_name


def hero_objects(scene, st):
    """The hero's meshes: the object itself, everything parented under it, and meshes its rig deforms."""
    hero = st.hero
    if hero is None or hero.name not in scene.objects:
        return []
    family = {hero, *hero.children_recursive}
    if hero.type == "ARMATURE":
        family.update(obj for obj in scene.objects if any(m.type == "ARMATURE" and m.object == hero for m in obj.modifiers))
    return [obj for obj in family if obj.type == "MESH" and not obj.get(GUIDE_TAG)]


def mesh_points(depsgraph, objects, limit=MAX_SAMPLES):
    """World-space vertices of the evaluated meshes, thinned to about `limit`."""
    chunks = []
    for obj in objects:
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        try:
            count = len(mesh.vertices)
            local = np.empty(count * 3, dtype=np.float32)
            mesh.vertices.foreach_get("co", local)
        finally:
            evaluated.to_mesh_clear()
        # Thin each mesh before converting, so one huge sculpt cannot exhaust memory.
        local = local.reshape(count, 3)[:: count // limit + 1]
        world = np.array(evaluated.matrix_world, dtype=np.float64)
        chunks.append(local.astype(np.float64) @ world[:3, :3].T + world[:3, 3])
    if not chunks:
        return np.empty((0, 3))
    points = np.concatenate(chunks)
    points = points[np.isfinite(points).all(axis=1)]
    return points[:: len(points) // limit + 1]


def camera_frame(matrix_world):
    """Orthonormal rotation (columns: right, up, back) and position, free of scale and shear."""
    return np.array(matrix_world.to_quaternion().to_matrix(), dtype=np.float64), np.array(matrix_world.translation, dtype=np.float64)


def unscaled(matrix):
    return Matrix.LocRotScale(matrix.translation, matrix.to_quaternion(), None)


def vertical_fov(data, aspect):
    """Vertical field of view, in degrees, that this camera gives the display's frame. Read-only."""
    if data.type != "PERSP":
        raise StageError("The scene camera must be a perspective camera")
    if data.sensor_fit == "VERTICAL":
        half = data.sensor_height / (2.0 * data.lens)
    elif data.sensor_fit == "AUTO" and aspect <= 1.0:
        # Automatic fit puts the sensor on the frame's longer side, which is the height here.
        half = data.sensor_width / (2.0 * data.lens)
    else:
        half = data.sensor_width / (2.0 * data.lens * aspect)
    return math.degrees(2.0 * math.atan(half))


def depths_in_view(rotation, location, fov, aspect, clip_start, points):
    """Depths of the points that fall inside the centre view."""
    local = (points - location) @ rotation
    depth = -local[:, 2]
    half = half_tan(fov)
    inside = (depth > clip_start) & (np.abs(local[:, 0]) <= depth * half * aspect) & (np.abs(local[:, 1]) <= depth * half)
    return depth[inside]


def ray_depths(scene, depsgraph, rotation, location, fov, aspect):
    """Depths of the surfaces visible in the centre view, one ray per cell of RAY_GRID.

    Rays see what a render sees: large flat faces, instances, and occlusion all count.
    """
    origin, forward, half = Vector(location), -rotation[:, 2], half_tan(fov)
    across, down = RAY_GRID
    depths = []
    for row in range(down):
        y = ((row + 0.5) / down * 2.0 - 1.0) * half
        for column in range(across):
            x = ((column + 0.5) / across * 2.0 - 1.0) * half * aspect
            direction = Vector(rotation @ np.array([x, y, -1.0])).normalized()
            hit, point, *_ = scene.ray_cast(depsgraph, origin, direction)
            if hit:
                depths.append(float((np.array(point) - location) @ forward))
    depths = np.array(depths, dtype=np.float64)
    return depths[depths > 0.0]


def measure(context):
    """Measures the current frame: its camera, where the focal plane wants to be, and the depth in view."""
    scene, st = context.scene, settings(context)
    cam = scene.camera
    if cam is None:
        raise StageError("Add a camera and aim it at the scene, or press Frame Hero to create one")
    depsgraph = context.evaluated_depsgraph_get()
    eye = cam.evaluated_get(depsgraph)
    fov = vertical_fov(eye.data, st.aspect)
    if not 1.0 <= fov <= 175.0:
        raise StageError(f"Camera '{cam.name}' has a lens outside the range this display can use")
    rotation, location = camera_frame(eye.matrix_world)
    hero = depths_in_view(rotation, location, fov, st.aspect, eye.data.clip_start, mesh_points(depsgraph, hero_objects(scene, st)))
    world = ray_depths(scene, depsgraph, rotation, location, fov, st.aspect)
    if len(hero) >= HERO_MIN_POINTS:
        near, far = np.percentile(hero, [2.0, 98.0])
        focus = near + st.focus_bias * (far - near)
    elif len(world):
        near, far = np.percentile(world, [5.0, 95.0])
        focus = near + st.scene_focus * (far - near)
    else:
        focus = math.nan
    return Sample(cam.name, fov, float(focus), st.focus_offset, hero[:: len(hero) // KEPT_SAMPLES + 1], world)


def signature(st, frames):
    """Changes whenever a stored fit no longer matches the settings or the frame range."""
    values = [round(value, 6) if isinstance(value, float) else value for value in (getattr(st, key) for key in FIT_KEYS)]
    return json.dumps([st.hero.name if st.hero else "", frames[0], frames[-1], len(frames), values])


_parsed = ("", None)


def track(st):
    """The stored fit, or None when there is none or it cannot be read."""
    global _parsed
    if _parsed[0] != st.track:
        fitted = None
        try:
            raw = json.loads(st.track)
            fitted = Track(np.array(raw["frames"], dtype=np.int64), [str(name) for name in raw["cameras"]],
                           np.array(raw["fov"], dtype=np.float64), np.array(raw["focus"], dtype=np.float64), str(raw["signature"]))
            sized = len(fitted.frames) > 0 and len(fitted.frames) == len(fitted.cameras) == len(fitted.fov) == len(fitted.focus)
            # A track saved by someone else's file is data, so it is checked before it steers a camera.
            if not (sized and np.all(np.diff(fitted.frames) > 0) and np.isfinite(fitted.fov).all() and np.isfinite(fitted.focus).all()
                    and np.all((fitted.fov >= 1.0) & (fitted.fov <= 175.0)) and np.all(fitted.focus > 0.0)):
                fitted = None
        except (ValueError, KeyError, TypeError):
            fitted = None
        _parsed = (st.track, fitted)
    return _parsed[1]


def is_fresh(st, scene):
    fitted = track(st)
    return fitted is not None and fitted.signature == signature(st, shot_frames(scene))


def entry(st, frame):
    """Camera name, field of view, and focal distance for a frame, or None when the fit does not cover it."""
    fitted = track(st)
    if fitted is None or not fitted.frames[0] <= frame <= fitted.frames[-1]:
        return None
    index = int(np.searchsorted(fitted.frames, frame, side="right")) - 1
    return fitted.cameras[index], float(fitted.fov[index]), max(float(fitted.focus[index]) + st.focus_offset, MIN_EXTENT)


def fit(context, frames):
    """Generator. Measures every frame, then stores the focus track, the cone, and the report.

    Yields `(frames measured, total)` after each frame so the caller can show progress or stop.
    """
    scene = context.scene
    keep_frame, keep_camera = scene.frame_current, scene.camera
    samples = []
    try:
        for frame in frames:
            scene.frame_set(frame)
            samples.append(measure(context))
            yield len(samples), len(frames)
    finally:
        scene.frame_set(keep_frame)
        scene.camera = keep_camera
    apply_fit(context, frames, samples)


def _spread(focus, depths):
    if len(depths) == 0:
        return 0.0
    near, far = np.maximum(np.percentile(depths, [1.0, 99.0]), MIN_EXTENT)
    return max(abs(1.0 - focus / near), abs(1.0 - focus / far))


def apply_fit(context, frames, samples):
    scene, st = context.scene, settings(context)
    names = [sample.camera for sample in samples]
    cuts = np.cumsum([0] + [a != b for a, b in zip(names, names[1:])])
    focus = np.maximum(core.smooth_track([sample.focus for sample in samples], cuts, st.focus_smooth), MIN_EXTENT)
    aimed = np.maximum(focus + np.array([sample.offset for sample in samples]), MIN_EXTENT)
    fov = [sample.fov for sample in samples]
    count, tile_w = views(st), tile_size(st)[0]
    with_hero = [len(sample.hero) >= HERO_MIN_POINTS for sample in samples]
    if st.auto_cone:
        targets = [sample.hero if st.fit_to == "HERO" and seen else sample.world for sample, seen in zip(samples, with_hero)]
        spread = [_spread(distance, depths) for distance, depths in zip(aimed, targets)]
        st.cone = core.fit_cone_frames(spread, fov, st.soft_px, count, st.aspect, tile_w, st.min_cone, st.device_cone)

    hero_stats, scene_stats = [], []
    for frame, sample, distance, seen in zip(frames, samples, aimed, with_hero):
        k = core.disparity_factor(count, st.cone, sample.fov, st.aspect, tile_w)
        if seen:
            hero_stats.append((frame, core.depth_stats(sample.hero, distance, k, st.sharp_px, st.soft_px)))
        if len(sample.world):
            scene_stats.append(core.depth_stats(sample.world, distance, k, st.sharp_px, st.soft_px))
    report = {"frames": len(frames), "hero_frames": len(hero_stats), "cone": st.cone,
              "focus_min": float(aimed.min()), "focus_max": float(aimed.max())}
    if hero_stats:
        worst_frame, worst = min(hero_stats, key=lambda item: item[1].sharp + item[1].soft)
        report.update(hero_sharp=float(np.mean([s.sharp for _, s in hero_stats])), hero_held=worst.sharp + worst.soft, hero_worst_frame=worst_frame)
    if scene_stats:
        report.update({name: float(np.mean([getattr(s, name) for s in scene_stats])) for name in ("sharp", "soft", "broken", "front")})
    st.report = json.dumps(report)
    st.track = json.dumps({"frames": list(frames), "cameras": names, "fov": fov, "focus": focus.tolist(), "signature": signature(st, frames)})
    place_guide(scene)


def report(st):
    try:
        return json.loads(st.report) if st.report else {}
    except ValueError:
        return {}


def _guide_key(st, fov):
    return f"{st.cone:.4f}/{fov:.4f}/{st.sharp_px:.3f}/{st.soft_px:.3f}/{st.aspect:.5f}/{st.cols}x{st.rows}/{st.quilt_w}"


def build_guide(scene, fov):
    """Wire rectangles at the focal plane and at the sharp and soft limits, in units of the focal distance."""
    st = scene.hologram_stage
    k = core.disparity_factor(views(st), st.cone, fov, st.aspect, tile_size(st)[0])
    ratios = [1.0]
    for limit in (st.sharp_px, st.soft_px):
        ratios += [z for z in core.depth_limits(k, 1.0, limit) if math.isfinite(z) and z > 0.0]
    vertices, edges = [], []
    for z in ratios:
        base = len(vertices)
        vertices += [(-st.aspect * z, -z, -z), (st.aspect * z, -z, -z), (st.aspect * z, z, -z), (-st.aspect * z, z, -z)]
        edges += [(base + i, base + (i + 1) % 4) for i in range(4)]
    mesh = bpy.data.meshes.new("Hologram Volume")
    mesh.from_pydata(vertices, edges, [])
    guide = tagged(scene, GUIDE_TAG, "MESH")
    if guide is None:
        guide = bpy.data.objects.new("Hologram Volume", mesh)
        guide[GUIDE_TAG] = True
        scene.collection.objects.link(guide)
    else:
        stale, guide.data = guide.data, mesh
        if stale.users == 0:
            bpy.data.meshes.remove(stale)
    guide[GUIDE_KEY] = _guide_key(st, fov)
    guide.hide_render, guide.hide_select, guide.display_type = True, True, "WIRE"
    return guide


def place_guide(scene):
    """Moves the guide to the current frame's focal plane. Light enough to run on every frame change."""
    st = scene.hologram_stage
    now = entry(st, scene.frame_current)
    if now is None:
        return None
    name, fov, focus = now
    # The fitted camera, not the scene's: on a cut, Blender can switch the scene camera after this runs.
    cam = scene.objects.get(name)
    if cam is None:
        return None
    guide = tagged(scene, GUIDE_TAG, "MESH")
    if guide is None or guide.get(GUIDE_KEY) != _guide_key(st, fov):
        guide = build_guide(scene, fov)
    if guide.parent != cam:
        guide.parent = cam
    half = focus * half_tan(fov)
    # Follow the camera but not its scale, which artists change freely for viewport visibility.
    guide.matrix_world = unscaled(cam.matrix_world) @ Matrix.Diagonal((half, half, focus, 1.0))
    return guide


def hologram_camera(context):
    """The extension's own camera, so framing a hero never moves a camera the artist placed."""
    scene = context.scene
    cam = tagged(scene, CAMERA_TAG, "CAMERA")
    if cam is None:
        cam = bpy.data.objects.new("Hologram Camera", bpy.data.cameras.new("Hologram Camera"))
        cam[CAMERA_TAG] = True
        scene.collection.objects.link(cam)
        # Start from the current camera's direction, or look along +Y, the way Blender characters face.
        current = scene.camera
        cam.rotation_euler = current.matrix_world.to_euler() if current else (math.radians(90.0), 0.0, 0.0)
    scene.camera = cam
    context.view_layer.update()
    return cam


def _hero_points(context, members):
    """The hero's vertices now, or gathered across the animation when the framing should hold all of it."""
    scene, st = context.scene, settings(context)
    frames = shot_frames(scene)
    if not st.frame_motion or len(frames) < 2:
        return mesh_points(context.evaluated_depsgraph_get(), members)
    picked = sorted({frames[round(i * (len(frames) - 1) / (MOTION_SAMPLES - 1))] for i in range(MOTION_SAMPLES)})
    keep, chunks = scene.frame_current, []
    try:
        for frame in picked:
            scene.frame_set(frame)
            chunks.append(mesh_points(context.evaluated_depsgraph_get(), members, MAX_SAMPLES // len(picked)))
    finally:
        scene.frame_set(keep)
    return np.concatenate(chunks)


def frame_hero(context):
    """Places the extension's camera to frame the hero. Returns the camera."""
    scene, st = context.scene, settings(context)
    members = hero_objects(scene, st)
    if not members:
        raise StageError("Set a hero first: select the character and press Set Hero")
    points = _hero_points(context, members)
    if len(points) == 0:
        raise StageError("The hero has no mesh to frame")
    cam = hologram_camera(context)
    rotation, _ = camera_frame(cam.matrix_world)
    local = points @ rotation
    top = local[:, 1].max()
    band = local[local[:, 1] >= top - BAND[st.framing] * (top - local[:, 1].min())]
    low, high = band.min(axis=0), band.max(axis=0)
    if max(high[0] - low[0], high[1] - low[1]) < MIN_EXTENT:
        raise StageError("The hero is too small to frame")
    centre = (low[:2] + high[:2]) / 2.0
    # `high[2]` is the point nearest the camera; the bias walks the focal plane back from it.
    focal = high[2] - st.focus_bias * (high[2] - low[2])
    spread = np.abs(band[:, :2] - centre)
    size = core.fit_size(high[0] - low[0], high[1] - low[1], st.aspect, st.margin)
    for _ in range(3):
        # Parts in front of the focal plane look larger, so refit to their projected extent.
        dist = core.camera_distance(size, st.fov)
        scale = dist / np.maximum(focal + dist - band[:, 2], MIN_EXTENT)
        size = core.fit_size(2.0 * (spread[:, 0] * scale).max(), 2.0 * (spread[:, 1] * scale).max(), st.aspect, st.margin)
    eye = np.array([centre[0], centre[1], focal + core.camera_distance(size, st.fov)])
    data = cam.data
    data.type, data.sensor_fit, data.shift_x, data.shift_y = "PERSP", "VERTICAL", 0.0, 0.0
    data.lens = data.sensor_height / (2.0 * half_tan(st.fov))
    cam.matrix_world = Matrix.LocRotScale(Vector(rotation @ eye), cam.matrix_world.to_quaternion(), None)
    context.view_layer.update()
    return cam


def _copy_lens_blur(lens, eye, data):
    """Carries the artist's own depth of field onto the render camera, at the same physical aperture."""
    source, dof = lens.dof, data.dof
    dof.use_dof = source.use_dof
    if not source.use_dof:
        return
    distance = source.focus_distance
    if source.focus_object is not None:
        rotation, location = camera_frame(eye.matrix_world)
        distance = float((np.array(source.focus_object.matrix_world.translation) - location) @ -rotation[:, 2])
    dof.focus_object, dof.focus_distance = None, max(distance, MIN_EXTENT)
    dof.aperture_fstop = max(source.aperture_fstop * data.lens / lens.lens, 0.1)
    dof.aperture_blades, dof.aperture_rotation, dof.aperture_ratio = source.aperture_blades, source.aperture_rotation, source.aperture_ratio


@contextmanager
def view_rig(context):
    """A temporary camera for rendering views. Yields `(aim, view)`.

    `aim(camera, fov, focus)` takes up a fitted frame's camera and `view(index)` moves to one of its
    views. The rig has no animation, constraints, or parent, so nothing can undo a view's offset
    between placing it and rendering it.
    """
    scene, st = context.scene, settings(context)
    source = scene.camera
    data = bpy.data.cameras.new("Hologram View")
    rig = bpy.data.objects.new("Hologram View", data)
    scene.collection.objects.link(rig)
    # Markers bound to cameras would switch the scene camera away from the rig on a frame change.
    markers = [(marker, marker.camera) for marker in scene.timeline_markers if marker.camera is not None]
    pose = {}

    def aim(name, fov, focus):
        cam = scene.objects.get(name)
        if cam is None or cam.type != "CAMERA":
            raise StageError(f"Camera '{name}' is gone; fit the key scene again")
        eye = cam.evaluated_get(context.evaluated_depsgraph_get())
        data.type, data.sensor_fit, data.shift_y = "PERSP", "VERTICAL", 0.0
        data.lens = data.sensor_height / (2.0 * half_tan(fov))
        data.clip_start, data.clip_end = eye.data.clip_start, eye.data.clip_end
        if st.dof_assist:
            data.dof.use_dof, data.dof.focus_object, data.dof.focus_distance = True, None, focus
            data.dof.aperture_fstop = core.assist_fstop(data.lens, focus, st.cone, views(st), st.dof_strength)
        else:
            _copy_lens_blur(eye.data, eye, data)
        home = unscaled(eye.matrix_world)
        offsets, shifts = core.view_params(views(st), st.cone, fov, focus * half_tan(fov))
        pose.update(home=home, right=home.to_3x3().col[0].copy(), offsets=offsets, shifts=shifts)

    def view(index):
        placed = pose["home"].copy()
        placed.translation = pose["home"].translation + pose["right"] * pose["offsets"][index]
        rig.matrix_world, data.shift_x = placed, pose["shifts"][index]

    try:
        for marker, _ in markers:
            marker.camera = None
        scene.camera = rig
        yield aim, view
    finally:
        scene.camera = source
        for marker, camera in markers:
            marker.camera = camera
        bpy.data.objects.remove(rig, do_unlink=True)
        bpy.data.cameras.remove(data)


def tile_pixel_aspect(st, tile):
    """Tiles are not exactly the display's shape; non-square pixels keep the frame at its aspect."""
    stretch = st.aspect * tile[1] / tile[0]
    return max(stretch, 1.0), max(1.0 / stretch, 1.0)
