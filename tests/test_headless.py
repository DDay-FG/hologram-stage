"""End-to-end check inside Blender, no window needed.

    Blender -b --factory-startup --python tests/test_headless.py -- [--render] [--cast]

--render also renders previews and a short animated key scene with Eevee, cancels and resumes it,
and encodes the quilt video. --cast then shows the video on the connected display.
"""

import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

import hologram_stage
from hologram_stage import control, core, shot, stage

ARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
FRAMES = 12
passed = 0


def check(condition, label):
    global passed
    if not condition:
        raise AssertionError(label)
    passed += 1
    print("ok   " + label)


def run(text):
    return bpy.ops.hologram.command(command=text)


def refused(text, expected):
    """True when the command reports the expected error; Blender raises those to Python callers."""
    try:
        run(text)
    except RuntimeError as error:
        return expected in str(error) and control.STATUS.state == "FAILED" and expected in control.STATUS.line
    return False


def clear(scene):
    scene.camera = None
    for marker in list(scene.timeline_markers):
        scene.timeline_markers.remove(marker)
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    st = scene.hologram_stage
    for name in ("track", "report", "last_media"):
        setattr(st, name, "")
    st.hero, st.focus_offset, st.auto_cone, st.fit_to, st.focus_smooth, st.live = None, 0.0, True, "HERO", 0, False
    st.partial_done = st.partial_total = 0
    st.dof_assist, st.framing, st.frame_motion = True, "FULL", True


def add_camera(scene, name, location, tilt_deg, lens):
    camera = bpy.data.objects.new(name, bpy.data.cameras.new(name))
    scene.collection.objects.link(camera)
    camera.location, camera.rotation_euler, camera.data.lens = location, (math.radians(tilt_deg), 0.0, 0.0), lens
    bpy.context.view_layer.update()
    return camera


def camera_state(camera):
    data = camera.data
    return ([round(v, 5) for row in camera.matrix_world for v in row], data.lens, data.sensor_fit, data.sensor_width,
            data.sensor_height, data.shift_x, data.dof.use_dof, data.dof.aperture_fstop)


def build_key_scene(context):
    """A set with real depth, and a hero that walks away from the camera and across the frame."""
    scene = context.scene
    clear(scene)
    scene.frame_start, scene.frame_end, scene.frame_step = 1, FRAMES, 1
    # Four-vertex floor and wall: only rays can see surfaces this sparse.
    bpy.ops.mesh.primitive_plane_add(size=40.0, location=(0.0, 6.0, 0.0))
    bpy.ops.mesh.primitive_plane_add(size=40.0, location=(0.0, 16.0, 0.0), rotation=(math.radians(90.0), 0.0, 0.0))
    for x, y in ((-2.5, 3.0), (2.5, 7.0), (-3.0, 11.0)):
        bpy.ops.mesh.primitive_cube_add(size=1.5, location=(x, y, 0.75))
    bpy.ops.mesh.primitive_cylinder_add(radius=0.22, depth=1.4, location=(0.0, 0.0, 0.7))
    body = context.active_object
    body.name = "Hero Body"
    bpy.ops.mesh.primitive_monkey_add(size=0.5, location=(0.0, 0.0, 1.62))
    head = context.active_object
    context.view_layer.update()
    head.parent, head.matrix_parent_inverse = body, body.matrix_world.inverted()
    for frame, (x, y) in ((1, (-1.0, 0.0)), (FRAMES, (1.0, 4.0))):
        body.location.x, body.location.y = x, y
        body.keyframe_insert("location", frame=frame)
    sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
    scene.collection.objects.link(sun)
    sun.rotation_euler, sun.data.energy = (math.radians(55.0), 0.0, math.radians(-30.0)), 4.0
    camera = add_camera(scene, "Artist Camera", (0.0, -8.0, 1.6), 88.0, 50.0)
    # Animation and scale on the artist's camera must survive everything untouched.
    camera.scale = (2.0, 2.0, 2.0)
    camera.keyframe_insert("location", frame=1)
    scene.camera = camera
    scene.frame_set(1)
    for obj in bpy.data.objects:
        obj.select_set(obj == body)
    context.view_layer.objects.active = body
    return body, camera


def test_core():
    check(core.tile_dims(4092, 4092, 11, 6, 0.5) == (186, 341), "core: draft tiles are half size and keep the quilt even")
    check(core.parse_command("render draft") == {"do": "render", "quality": "DRAFT"}, "core: commands parse to actions")
    track = core.smooth_track([math.nan, 2.0, math.nan, 4.0], [0, 0, 0, 0], 0)
    check(np.allclose(track, [2.0, 2.0, 3.0, 4.0]), "core: focus tracks fill their gaps")
    try:
        core.smooth_track([math.nan, math.nan], [0, 0], 2)
        check(False, "core: an empty track is refused")
    except core.CoreError as error:
        check("Nothing is in view" in str(error), "core: an empty track is refused with a reason")


def test_interface():
    icons = set(bpy.types.UILayout.bl_rna.functions["operator"].parameters["icon"].enum_items.keys())
    used = set(hologram_stage.STATE_ICONS.values()) | {
        "TIME", "CANCEL", "ARMATURE_DATA", "VIEW_CAMERA", "FILE_REFRESH", "RENDER_STILL", "RENDER_ANIMATION", "PLAY", "REMOVE", "ADD",
        "TRIA_LEFT", "TRIA_RIGHT", "CONSOLE", "ERROR", "NONE"}
    check(used <= icons, f"interface: every icon exists in this Blender ({sorted(used - icons)})")
    check("placeholder" in bpy.types.UILayout.bl_rna.functions["prop"].parameters, "interface: the command box can show its hint")
    check("progress" in bpy.types.UILayout.bl_rna.functions, "interface: the progress bar exists")
    panels = ("HOLOGRAM_PT_stage", "HOLOGRAM_PT_focus", "HOLOGRAM_PT_framing", "HOLOGRAM_PT_output", "HOLOGRAM_PT_device", "HOLOGRAM_PT_activity")
    check(all(hasattr(bpy.types, name) for name in panels), "interface: all panels are registered")
    labels = [words for words in hologram_stage.TIPS]
    check(len(labels) == len(set(labels)) and all(core.parse_command(words)["do"] for words in labels), "interface: every button's words are a valid command")


def test_fit(context):
    scene, st = context.scene, stage.settings(context)
    body, artist = build_key_scene(context)
    before = camera_state(artist)
    check(refused("show", "Nothing has been rendered"), "showing before any render is refused")
    check(run("hero selected") == {"FINISHED"} and st.hero == body, "the selected object becomes the hero")
    scene.frame_set(5)
    check(run("fit") == {"FINISHED"} and control.STATUS.state == "DONE", f"fit: finished ({control.STATUS.line})")
    track = stage.track(st)
    check(len(track.frames) == FRAMES and set(track.cameras) == {"Artist Camera"}, "fit: every frame of the range is fitted")
    check(scene.frame_current == 5 and scene.camera == artist and camera_state(artist) == before, "fit: frame, camera, lens, and sensor are untouched")
    travel = track.focus[-1] - track.focus[0]
    check(np.all(np.diff(track.focus) > 0.0) and 3.5 < travel < 4.5, f"fit: the focal plane follows the hero as it walks away ({travel:.2f} of 4.00)")
    check(7.4 < track.focus[0] < 8.2, f"fit: focus starts just behind the hero's front ({track.focus[0]:.2f})")
    expected = math.degrees(2.0 * math.atan(36.0 / (2.0 * 50.0)))
    check(abs(track.fov[0] - expected) < 1e-4, f"fit: vertical view is {track.fov[0]:.1f} degrees")
    info = stage.report(st)
    check(info["hero_frames"] == FRAMES and info["hero_sharp"] > 0.9, f"fit: the hero is sharp ({info['hero_sharp']:.0%})")
    check(info["broken"] > 0.2 and abs(info["sharp"] + info["soft"] + info["broken"] - 1.0) < 1e-6, f"fit: the deep set is reported beyond the budget ({info['broken']:.0%})")
    hero_cone = st.cone

    guide = stage.tagged(scene, stage.GUIDE_TAG, "MESH")
    check(guide is not None and guide.parent == artist and guide.hide_render, "guide: follows the camera and never renders")
    reach = lambda: guide.matrix_world.to_scale().z
    check(abs(reach() - stage.entry(st, 5)[2]) < 1e-4, "guide: sits on the focal plane of the current frame")
    scene.frame_set(FRAMES)
    check(abs(reach() - track.focus[-1]) < 1e-4, "guide: moves with the focal plane when the frame changes")
    check(abs(guide.matrix_world.to_scale().x - track.focus[-1] * stage.half_tan(track.fov[-1])) < 1e-4, "guide: ignores the camera's scale")

    check(stage.is_fresh(st, scene), "fit: stays valid while nothing changes")
    st.focus_offset = 0.5
    check(abs(stage.entry(st, 1)[2] - (track.focus[0] + 0.5)) < 1e-6 and stage.is_fresh(st, scene), "focus offset applies without a new fit")
    st.focus_offset = 0.0

    st.focus_smooth = 3
    run("fit")
    eased = stage.track(st).focus
    check(eased[0] > track.focus[0] and eased[-1] < track.focus[-1] and np.all(np.diff(eased) > 0.0), "smoothing eases the focus without reordering it")
    st.fit_to = "SCENE"
    check(not stage.is_fresh(st, scene), "changing what the depth is fitted to marks the fit as out of date")
    run("fit")
    check(st.cone < hero_cone, f"fitting the whole scene narrows the cone ({st.cone:.1f} against {hero_cone:.1f})")
    st.fit_to = "HERO"

    run("hero none")
    run("fit")
    info = stage.report(st)
    check(info["hero_frames"] == 0 and "hero_sharp" not in info and "sharp" in info, "without a hero the focal plane follows the scene")

    # A cut to a second camera: the track names each frame's camera and never eases across the cut.
    st.hero, st.focus_smooth = body, 5
    close = add_camera(scene, "Close Camera", (0.0, -3.0, 1.4), 90.0, 35.0)
    for frame, camera in ((1, artist), (7, close)):
        scene.timeline_markers.new(f"cut {frame}", frame=frame).camera = camera
    scene.frame_set(2)
    run("fit")
    track = stage.track(st)
    check(track.cameras[:6] == ["Artist Camera"] * 6 and track.cameras[6:] == ["Close Camera"] * 6, "cut: each frame is fitted through its own camera")
    # Eased across the cut, the two sides would meet in the middle; kept apart, each side still rises.
    apart = track.focus[5] - track.focus[6] > 2.5 and np.all(np.diff(track.focus[:6]) > 0.0) and np.all(np.diff(track.focus[6:]) > 0.0)
    check(apart, f"cut: focus jumps with the cut instead of easing ({track.focus[5]:.2f} to {track.focus[6]:.2f})")
    check([m.camera.name for m in scene.timeline_markers] == ["Artist Camera", "Close Camera"] and scene.camera == artist, "cut: markers and the scene camera are restored")
    scene.frame_set(9)
    check(stage.tagged(scene, stage.GUIDE_TAG, "MESH").parent == close, "cut: the guide moves to the camera that is live")

    clear(scene)
    check(refused("fit", "Add a camera"), "fitting without a camera is refused")
    scene.camera = add_camera(scene, "Lonely", (0.0, 0.0, 0.0), 90.0, 50.0)
    check(refused("fit", "Nothing is in view"), "fitting an empty view is refused")
    check(refused("frame hero", "Set a hero first"), "framing without a hero is refused")


def in_frame(scene, camera, points):
    return all(0.0 <= v.x <= 1.0 and 0.0 <= v.y <= 1.0 and v.z > 0.0 for v in (world_to_camera_view(scene, camera, Vector(p)) for p in points))


def test_frame_hero(context):
    scene, st = context.scene, stage.settings(context)
    body, artist = build_key_scene(context)
    before = camera_state(artist)
    st.hero = body
    scene.render.resolution_x, scene.render.resolution_y = stage.tile_size(st)
    scene.render.pixel_aspect_x, scene.render.pixel_aspect_y = stage.tile_pixel_aspect(st, stage.tile_size(st))
    ends = {1: [(-1.0, 0.0, 0.0), (-1.0, 0.0, 1.85)], FRAMES: [(1.0, 4.0, 0.0), (1.0, 4.0, 1.85)]}

    st.frame_motion = False
    check(run("frame hero") == {"FINISHED"}, "frame hero: finished")
    cam = scene.camera
    check(cam != artist and cam.get(stage.CAMERA_TAG) and camera_state(artist) == before, "frame hero: uses the extension's own camera and leaves the artist's alone")
    check(in_frame(scene, cam, ends[1]) and not in_frame(scene, cam, ends[FRAMES]), "frame hero: framing one frame loses the hero later in the walk")
    check(stage.track(st) is not None and set(stage.track(st).cameras) == {cam.name}, "frame hero: the key scene is fitted through the new camera")
    wide = (cam.matrix_world.translation - body.matrix_world.translation).length
    st.framing = "HEAD"
    run("frame hero")
    check((cam.matrix_world.translation - body.matrix_world.translation).length < wide, "frame hero: a head framing moves in closer than a full body")

    st.frame_motion, st.framing = True, "FULL"
    run("frame hero")
    check(in_frame(scene, cam, ends[1]) and in_frame(scene, cam, ends[FRAMES]), "frame hero: framing the whole animation holds the hero at both ends")
    check(scene.frame_current == 1, "frame hero: the current frame is restored")
    check(len([o for o in scene.objects if o.get(stage.CAMERA_TAG)]) == 1, "frame hero: reuses its camera instead of adding more")


def test_rig(context):
    """Through the same rig a render uses: the focal plane's centre and corner must not move between views."""
    scene, st = context.scene, stage.settings(context)
    body, artist = build_key_scene(context)
    st.hero = body
    run("fit")
    frame = 6
    scene.frame_set(frame)
    name, fov, focus = stage.entry(st, frame)
    tile = stage.tile_size(st)
    scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = *tile, 100
    scene.render.pixel_aspect_x, scene.render.pixel_aspect_y = stage.tile_pixel_aspect(st, tile)
    before = camera_state(artist)
    axes = stage.unscaled(artist.matrix_world).to_3x3()
    half = focus * stage.half_tan(fov)
    centre = artist.matrix_world.translation - axes.col[2] * focus
    corner = centre + axes.col[0] * (half * st.aspect) + axes.col[1] * half
    worst, positions = 0.0, []
    with stage.view_rig(context) as (aim, view):
        rig = scene.camera
        aim(name, fov, focus)
        check(rig != artist and rig.parent is None and rig.animation_data is None, "rig: views render from a plain temporary camera")
        for index in (0, stage.views(st) // 2, stage.views(st) - 1):
            view(index)
            context.view_layer.update()
            positions.append(rig.matrix_world.translation.copy())
            (cx, cy), (kx, ky) = (world_to_camera_view(scene, rig, Vector(p))[:2] for p in (centre, corner))
            worst = max(worst, abs(cx - 0.5), abs(cy - 0.5), abs(kx - 1.0), abs(ky - 1.0))
        dof = rig.data.dof
        wanted = core.assist_fstop(rig.data.lens, focus, st.cone, stage.views(st), st.dof_strength)
        check(dof.use_dof and abs(dof.focus_distance - focus) < 1e-4 and abs(dof.aperture_fstop - wanted) < 1e-4, f"rig: softening focuses on the focal plane at f/{wanted:.2f}")
    check(worst < 1e-4, f"rig: focal plane is fixed across views (worst error {worst:.1e})")
    check((positions[2] - positions[0]).length > 1e-3, "rig: the camera really moves between views")
    check(scene.camera == artist and "Hologram View" not in bpy.data.objects and camera_state(artist) == before, "rig: gone afterwards, artist's camera untouched")

    # With softening off, the artist's own depth of field carries over at the same physical aperture.
    st.dof_assist = False
    artist.data.dof.use_dof, artist.data.dof.focus_distance, artist.data.dof.aperture_fstop = True, 9.0, 2.8
    with stage.view_rig(context) as (aim, view):
        aim(name, fov, focus)
        dof, lens = scene.camera.data.dof, scene.camera.data.lens
        check(dof.use_dof and abs(dof.focus_distance - 9.0) < 1e-5 and abs(lens / dof.aperture_fstop - 50.0 / 2.8) < 1e-3, "rig: the artist's depth of field keeps its aperture")
    artist.data.dof.use_dof = False
    st.dof_assist = True


def test_commands(context):
    scene, st = context.scene, stage.settings(context)
    body, artist = build_key_scene(context)
    check(run("hero hero body") == {"FINISHED"} and st.hero == body, "commands: a hero can be named without matching capitals")
    check(refused("hero Nobody", "No object named"), "commands: an unknown hero is refused")
    check(refused("focus farther", "Fit the key scene"), "commands: focus cannot move before a fit")
    run("fit")
    run("set cone 30")
    check(not st.auto_cone and abs(st.cone - 30.0) < 1e-5, "commands: set cone turns off the automatic fit")
    run("more depth")
    check(abs(st.cone - 36.0) < 1e-4, "commands: more depth widens the cone")
    run("less depth")
    check(abs(st.cone - 30.0) < 1e-4, "commands: less depth narrows it again")
    run("set cone 100")
    check(abs(st.cone - st.device_cone) < 1e-5, "commands: the cone never exceeds the display's")
    run("more depth")
    check("already" in control.STATUS.line, "commands: at the limit, more depth says so")
    run("set cone auto")
    check(st.auto_cone, "commands: set cone auto restores the automatic fit")
    run("focus farther")
    check(st.focus_offset > 0.0 and stage.is_fresh(st, scene), "commands: focus farther moves the offset and keeps the fit")
    run("focus nearer")
    check(abs(st.focus_offset) < 1e-5, "commands: focus nearer moves it back")
    run("frames 1 6")
    check((scene.frame_start, scene.frame_end) == (1, 6), "commands: frames sets the range")
    run("frame 4")
    check(scene.frame_current == 4, "commands: frame moves the playhead")
    check(refused("rendr", "Unknown command 'rendr'"), "commands: a typo is explained on the status line")
    check(refused("set cone 500", "from 1 to 120"), "commands: out-of-range values are refused")
    check(refused("__import__('os').system('id')", "Unknown command"), "commands: code is never run")
    run("help")
    check(control.STATUS.line.startswith("Commands:"), "commands: help lists the commands")
    check(len(control.STATUS.log) == control.LOG_LENGTH, "commands: the activity log keeps only the latest entries")

    # A running job blocks other actions, and cancelling it puts the scene back.
    scene.frame_set(3)
    control.begin(context, shot.Plan("FIT"))
    control.advance()
    check(control.busy() and control.STATUS.state == "FITTING", "job: reports that it is fitting")
    try:
        run("fit")
        blocked = False
    except RuntimeError as error:
        blocked = "Press Cancel" in str(error) and control.STATUS.state == "FITTING"
    check(blocked, "job: a second action is refused while one runs, and the progress line stays")
    run("cancel")
    check(not control.busy() and control.STATUS.state == "CANCELLED" and scene.frame_current == 3 and scene.camera == artist, "job: cancel stops it and restores the frame")


def tile_pixels(image, st, tile, view):
    pixels = np.array(image.pixels[:], dtype=np.float32).reshape(image.size[1], image.size[0], 4)
    column, row = view % st.cols, view // st.cols
    return pixels[row * tile[1]:(row + 1) * tile[1], column * tile[0]:(column + 1) * tile[0], :3]


def probe(video):
    tool = shutil.which("ffprobe") or "/opt/homebrew/bin/ffprobe"
    if not Path(tool).is_file():
        return None
    out = subprocess.run([tool, "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                          "stream=codec_name,width,height,nb_read_frames,pix_fmt", "-of", "json", str(video)], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)["streams"][0]


def test_render(context, have_device):
    scene, st = context.scene, stage.settings(context)
    body, artist = build_key_scene(context)
    before = camera_state(artist)
    st.hero, st.output_dir, st.quality, st.keep_frames = body, str(ROOT / "out"), "DRAFT", True
    scene.frame_end = 4
    render, image = scene.render, scene.render.image_settings
    render.engine = "BLENDER_EEVEE" if bpy.app.version >= (5, 0, 0) else "BLENDER_EEVEE_NEXT"
    scene.eevee.taa_render_samples = 8
    render.resolution_x, render.resolution_y, render.pixel_aspect_x, render.pixel_aspect_y = 1920, 1080, 1.0, 1.0
    image.file_format, image.color_depth = "OPEN_EXR", "32"
    for stale in (ROOT / "out").glob("untitled*"):
        shutil.rmtree(stale) if stale.is_dir() else stale.unlink()

    scene.frame_set(2)
    started = time.time()
    check(run("preview") == {"FINISHED"} and control.STATUS.state == "DONE", f"preview: finished ({control.STATUS.line})")
    elapsed = time.time() - started
    quilt, tile = Path(st.last_media), stage.tile_size(st, 0.5)
    loaded = bpy.data.images.load(str(quilt))
    check(tuple(loaded.size) == (tile[0] * st.cols, tile[1] * st.rows), f"preview: draft quilt is {loaded.size[0]} x {loaded.size[1]}")
    check(quilt.name == f"untitled_preview_qs{st.cols}x{st.rows}a{st.aspect:.4f}.png", f"preview: file is named {quilt.name}")
    first, last = tile_pixels(loaded, st, tile, 0), tile_pixels(loaded, st, tile, stage.views(st) - 1)
    # If only the lens shift changed, the outer views would slide off the subject and go flat.
    check(float(first.std()) > 0.02 and float(last.std()) > 0.02, "preview: both outer views show the scene")
    check(float(np.abs(first - last).mean()) > 1e-3, "preview: outer views differ, so there is parallax")
    restored = lambda: (render.resolution_x, render.resolution_y, render.pixel_aspect_x, image.file_format, image.color_depth)
    check(restored() == (1920, 1080, 1.0, "OPEN_EXR", "32") and scene.frame_current == 2, "preview: resolution, output format, and frame are restored")
    check(not (quilt.parent / "views").exists() or not list((quilt.parent / "views").glob("*.png")), "preview: view tiles are cleaned up")
    print(f"preview of {stage.views(st)} draft views in {elapsed:.1f} s: {quilt}")

    # Render the animation, stop after two frames, and resume.
    frames_dir = shot.shot_folder(st)
    control.begin(context, shot.Plan("RENDER", show=False))
    while control.advance() and st.partial_done < 2:
        pass
    check(control.busy() and control.STATUS.state == "RENDERING" and "About" in control.STATUS.line, f"render: reports progress ({control.STATUS.line})")
    run("cancel")
    check(control.STATUS.state == "CANCELLED" and "Resume Render" in control.STATUS.line, "render: cancel says how to continue")
    check(scene.camera == artist and "Hologram View" not in bpy.data.objects and restored() == (1920, 1080, 1.0, "OPEN_EXR", "32"), "render: cancel restores the camera and render settings")
    kept = frames_dir / "quilt_00000.png"
    stamp = kept.stat().st_mtime_ns
    check(st.partial_done == 2 and json.loads((frames_dir / "manifest.json").read_text())["done"] == 2, "render: two finished frames are on record")
    started = time.time()
    check(run("resume") == {"FINISHED"} and control.STATUS.state == "DONE", f"render: resume finished ({control.STATUS.line})")
    video = Path(st.last_media)
    check(video.name == f"untitled_qs{st.cols}x{st.rows}a{st.aspect:.4f}.mp4" and video.stat().st_size > 10_000, f"render: video is {video.name}")
    check(kept.stat().st_mtime_ns == stamp and (frames_dir / "quilt_00003.png").is_file(), "render: resume kept the finished frames and rendered the rest")
    check(st.partial_done == 0 and camera_state(artist) == before, "render: nothing is left pending and the artist's camera is untouched")
    stream = probe(video)
    if stream:
        size = (stream["width"], stream["height"], int(stream["nb_read_frames"]), stream["pix_fmt"])
        check(size == (tile[0] * st.cols, tile[1] * st.rows, 4, "yuv420p"), f"render: video is {stream['codec_name']} {size}")
    print(f"resumed 2 of 4 draft frames and encoded in {time.time() - started:.1f} s: {video}")

    # A full run at final quality cleans up after itself.
    st.keep_frames, scene.frame_end = False, 2
    check(run("render final") == {"FINISHED"} and "final quality" in control.STATUS.line, f"render: final quality finished ({control.STATUS.line})")
    stream = probe(video)
    if stream:
        check((stream["width"], stream["height"], int(stream["nb_read_frames"])) == (st.quilt_w, st.quilt_h, 2), "render: final video is the display's full quilt")
    check(not frames_dir.exists(), "render: quilt frames are removed once the video exists")
    if "--cast" in ARGS and have_device:
        check(run("show") == {"FINISHED"} and control.STATUS.state == "DONE", "show: Bridge accepted the quilt video")


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    hologram_stage.register()
    context = bpy.context
    st = stage.settings(context)
    try:
        print("device:", stage.sync_device(st), f"{st.cols}x{st.rows}", f"{st.quilt_w}x{st.quilt_h}", st.aspect, st.device_cone)
        have_device = True
        check(st.quilt_w % st.cols == 0 and st.quilt_h % st.rows == 0, "device: quilt divides evenly into tiles")
    except (core.CoreError, stage.StageError) as error:
        print("no device, using Looking Glass Go defaults:", error)
        have_device = False
    test_core()
    test_interface()
    test_fit(context)
    test_frame_hero(context)
    test_rig(context)
    test_commands(context)
    if "--render" in ARGS:
        test_render(context, have_device)
    hologram_stage.unregister()
    print(f"PASS {passed} checks")


try:
    main()
except Exception:
    import traceback

    traceback.print_exc()
    sys.exit(1)
