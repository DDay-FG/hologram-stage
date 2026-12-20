"""A job from fit to screen: fit the key scene, render every view of every frame, encode the quilt
video, and show it on the display.

Every stage is a generator that yields progress after one slice of work (one frame measured, one
view rendered). The caller decides the pace: the interface runs a slice per timer tick so it stays
alive and can cancel, and a script simply runs the generator to the end. Closing the generator at
any point restores the scene, because every change is undone in a `finally`.
"""

import hashlib
import json
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import bpy

from . import core, stage
from .stage import StageError

# Tile scale for each quality. A draft has a quarter of the pixels and is for checking on the display.
QUALITY = {"DRAFT": 0.5, "FINAL": 1.0}
# Render settings forced while views render, then restored.
RENDER_OVERRIDES = {"resolution_percentage": 100, "use_file_extension": True, "use_multiview": False, "use_border": False, "use_sequencer": False}
IMAGE_SETTINGS = ("media_type", "file_format", "color_mode", "color_depth", "compression", "quality")
MANIFEST = "manifest.json"


@dataclass
class Plan:
    """What a job should do. `kind` is FIT, PREVIEW (the current frame), or RENDER (the frame range)."""
    kind: str = "RENDER"
    quality: str = ""
    resume: bool = False
    # A preview reuses a fit that still matches the settings unless this is set.
    refit: bool = False
    show: bool = True


@dataclass
class Progress:
    state: str
    done: int
    total: int
    line: str


def _clock(seconds):
    seconds = int(round(seconds))
    return f"{seconds} s" if seconds < 90 else f"{seconds // 60} min {seconds % 60:02d} s"


def out_folder(st):
    folder = st.output_dir or "//hologram"
    if folder.startswith("//") and not bpy.data.filepath:
        return Path(tempfile.gettempdir()) / "hologram_stage"
    return Path(bpy.path.abspath(folder)).resolve()


def _stem():
    return Path(bpy.data.filepath).stem if bpy.data.filepath else "untitled"


def media_name(st, extension, tag=""):
    """File name with the Looking Glass suffix that tells players the quilt's columns, rows, and aspect."""
    return f"{_stem()}{tag}_qs{st.cols}x{st.rows}a{st.aspect:.4f}.{extension}"


def shot_folder(st):
    """Where a render keeps its quilt frames until the video is encoded."""
    return out_folder(st) / f"{_stem()}_frames"


def _write_manifest(folder, key, done, total):
    partial = folder / (MANIFEST + ".part")
    partial.write_text(json.dumps({"key": key, "done": done, "total": total}))
    partial.replace(folder / MANIFEST)


def _resume_point(folder, key, quilts):
    """How many leading frames of an interrupted render can be kept. Zero when it does not match this plan."""
    try:
        saved = json.loads((folder / MANIFEST).read_text())
        done = int(saved["done"])
    except (OSError, ValueError, KeyError, TypeError):
        return 0
    # A render that finished every frame and then failed to encode resumes straight at the encode.
    if saved.get("key") != key or saved.get("total") != len(quilts) or not 0 < done <= len(quilts):
        return 0
    return done if all(path.is_file() for path in quilts[:done]) else 0


def _plan_key(scene, st, frames, tile):
    """Identifies a render: same fit, cone, focus offset, frames, size, and engine means frames can be reused."""
    parts = [st.track, round(st.cone, 5), round(st.focus_offset, 6), frames, tile, scene.render.engine, st.dof_assist, round(st.dof_strength, 4)]
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def render_frames(context, frames, tile, quilts, skip=0, on_frame=None):
    """Generator. Renders each frame's views with the scene's own engine and composes `quilts[i]`.

    Yields `(frame index, views done)` after every view. Frames before `skip` are left as they are.
    """
    scene, st = context.scene, stage.settings(context)
    count = stage.views(st)
    tiles = quilts[0].parent / "views"
    tiles.mkdir(parents=True, exist_ok=True)
    render, image = scene.render, scene.render.image_settings
    saved = [(render, name, getattr(render, name)) for name in (
        "resolution_x", "resolution_y", "pixel_aspect_x", "pixel_aspect_y", "filepath", *RENDER_OVERRIDES)]
    saved += [(image, name, getattr(image, name)) for name in IMAGE_SETTINGS if hasattr(image, name)]
    keep_frame = scene.frame_current
    try:
        with stage.view_rig(context) as (aim, view):
            render.resolution_x, render.resolution_y = tile
            render.pixel_aspect_x, render.pixel_aspect_y = stage.tile_pixel_aspect(st, tile)
            for name, value in RENDER_OVERRIDES.items():
                setattr(render, name, value)
            if hasattr(image, "media_type"):
                image.media_type = "IMAGE"
            # Tiles are read straight back and deleted, so they skip compression.
            image.file_format, image.color_mode, image.color_depth, image.compression = "PNG", "RGB", "8", 0
            for index in range(skip, len(frames)):
                frame = frames[index]
                for number in range(count):
                    if number == 0 or scene.frame_current != frame:
                        # Also recovers when someone scrubs the timeline in the middle of a frame.
                        scene.frame_set(frame)
                        fitted = stage.entry(st, frame)
                        if fitted is None:
                            raise StageError(f"Frame {frame} has no fit; press Fit Key Scene")
                        aim(*fitted)
                    view(number)
                    render.filepath = str(tiles / f"view_{number:03d}")
                    bpy.ops.render.render(write_still=True)
                    yield index, number + 1
                core.compose_quilt(tiles, st.cols, st.rows, *tile, quilts[index])
                if on_frame:
                    on_frame(index)
    finally:
        for owner, name, value in saved:
            try:
                setattr(owner, name, value)
            except (AttributeError, TypeError):
                pass  # A setting that does not apply to the restored file format.
        scene.frame_set(keep_frame)
        for leftover in tiles.glob("view_*.png"):
            leftover.unlink(missing_ok=True)
        try:
            tiles.rmdir()
        except OSError:
            pass  # Something else is in the folder, so it stays.


def encode(frames_dir, fps, out, total):
    """Generator. Encodes the quilt frames into a video, yielding the number of frames encoded."""
    handle = core.encode_start(frames_dir, fps, out)
    try:
        while True:
            state = core.encode_poll(handle)
            if state["state"] != "running":
                handle = None
                if state["state"] == "failed":
                    raise StageError(f"Encoding failed: {state['error']}")
                return
            yield min(int(state["frames"]), total)
            time.sleep(0.05)
    finally:
        if handle is not None:
            core.encode_cancel(handle)


def show(st):
    """Shows the last render on the Looking Glass."""
    if not st.last_media or not Path(st.last_media).is_file():
        raise StageError("Nothing has been rendered yet")
    core.bridge_cast(st.last_media, st.cols, st.rows, st.aspect, stage.views(st))


def _shown(st, plan, saved):
    if not plan.show:
        return saved
    try:
        show(st)
    except (core.CoreError, StageError) as error:
        return f"{saved}. Not shown: {error}"
    return f"{saved}. Showing on the Looking Glass"


def describe_fit(st):
    report = stage.report(st)
    parts = [f"Fitted {report.get('frames', 0)} frames, view cone {st.cone:.1f}°"]
    if "hero_sharp" in report:
        parts.append(f"hero sharp on {report['hero_sharp']:.0%}")
    if "sharp" in report:
        parts.append(f"scene {report['sharp']:.0%} sharp and {report['broken']:.0%} beyond the depth budget")
    return ", ".join(parts)


def run(context, plan):
    """Generator for a whole job. Yields `Progress`; its return value is the sentence that reports the outcome."""
    scene, st = context.scene, stage.settings(context)
    frames = stage.shot_frames(scene)
    if not frames:
        raise StageError("The scene's frame range is empty")
    now, preview = scene.frame_current, plan.kind == "PREVIEW"
    if preview and not frames[0] <= now <= frames[-1]:
        raise StageError(f"Frame {now} is outside the scene's frame range, {frames[0]} to {frames[-1]}")
    if plan.kind == "RENDER":
        # Fail before the long render, not after it, when the video cannot be encoded.
        core.ffmpeg_path()
    if plan.kind != "PREVIEW" or plan.refit or not stage.is_fresh(st, scene):
        for done, total in stage.fit(context, frames):
            yield Progress("FITTING", done, total, f"Fitting frame {done} of {total}")
    if plan.kind == "FIT":
        return describe_fit(st)

    quality = plan.quality or ("DRAFT" if preview else st.quality)
    tile, count = stage.tile_size(st, QUALITY[quality]), stage.views(st)
    folder = out_folder(st)
    folder.mkdir(parents=True, exist_ok=True)
    if preview:
        out = folder / media_name(st, "png", "_preview")
        for _, done in render_frames(context, [now], tile, [out]):
            yield Progress("RENDERING", done, count, f"Rendering a preview of frame {now}, view {done} of {count}")
        st.last_media = str(out)
        return _shown(st, plan, f"Preview of frame {now} saved")

    shot = shot_folder(st)
    shot.mkdir(parents=True, exist_ok=True)
    quilts = [shot / f"quilt_{index:05d}.png" for index in range(len(frames))]
    key = _plan_key(scene, st, frames, tile)
    skip = _resume_point(shot, key, quilts) if plan.resume else 0
    if skip == len(frames):
        note = ""
    elif skip:
        note = f" Resumed at frame {frames[skip]}."
    else:
        note = " No partial render matches the scene as it is now, so this one started from the first frame." if plan.resume else ""
    # Frames from an earlier, longer render would otherwise be encoded into this one.
    for stale in set(shot.glob("quilt_*.png")) - set(quilts[:skip]):
        stale.unlink(missing_ok=True)
    st.partial_done, st.partial_total = skip, len(frames)

    def frame_done(index):
        _write_manifest(shot, key, index + 1, len(frames))
        st.partial_done = index + 1

    started, total = time.monotonic(), (len(frames) - skip) * count
    for index, done in render_frames(context, frames, tile, quilts, skip, frame_done) if total else ():
        finished = (index - skip) * count + done
        left = (time.monotonic() - started) / finished * (total - finished)
        line = f"Rendering frame {index + 1} of {len(frames)}, view {done} of {count}. About {_clock(left)} left.{note}"
        yield Progress("RENDERING", finished, total, line)

    video = folder / media_name(st, "mp4")
    fps = scene.render.fps / scene.render.fps_base / max(scene.frame_step, 1)
    for done in encode(shot, fps, video, len(frames)):
        yield Progress("ENCODING", done, len(frames), f"Encoding frame {done} of {len(frames)}")
    st.partial_done = st.partial_total = 0
    st.last_media = str(video)
    if not st.keep_frames:
        for path in (*quilts, shot / MANIFEST):
            path.unlink(missing_ok=True)
        try:
            shot.rmdir()
        except OSError:
            pass  # Something else is in the folder, so it stays.
    saved = f"Rendered {len(frames)} frames at {quality.lower()} quality in {_clock(time.monotonic() - started)}"
    return _shown(st, plan, saved)
