"""One place where every action runs, whether it came from a button, a shortcut, or a typed command.

Buttons carry the same words a person would type, so all three routes pass through the command
parser in the Rust core and end here. This module also holds the session's status: what is
happening now, how the last action ended, and a short activity log. The panel and the viewport
readout both draw it, so a person or an agent watching the screen finds every outcome in one place.
"""

import time
import traceback
from dataclasses import dataclass, field

import bpy

from . import core, shot, stage
from .shot import Plan
from .stage import StageError

# Failures a person can act on. They become the status line; anything else is a bug and is also printed.
EXPECTED = (StageError, core.CoreError, OSError, RuntimeError, ValueError, ReferenceError)
WORKING = ("FITTING", "RENDERING", "ENCODING")
LOG_LENGTH = 8
# How far one press of a depth or focus button moves its setting.
CONE_STEP = 1.2
FOCUS_STEP = 0.02
# Settings a typed command may change. The parser only produces these, and this is the second lock.
SETTABLE = frozenset({"focus_bias", "scene_focus", "focus_offset", "focus_smooth", "auto_cone", "cone", "min_cone", "sharp_px",
                      "soft_px", "margin", "framing", "quality", "fit_to", "live", "dof_assist", "dof_strength"})


@dataclass
class Status:
    """READY, a working state, or how the last action ended: DONE, FAILED, CANCELLED."""
    state: str = "READY"
    line: str = ""
    done: int = 0
    total: int = 0
    log: list = field(default_factory=list)


STATUS = Status()
_job = None


def busy():
    return _job is not None


def headline(scene):
    """The status sentence, or what to do next when nothing has happened yet."""
    if STATUS.line:
        return STATUS.line
    hero = scene.hologram_stage.hero
    if hero is None:
        return "Select the character and press Set Hero. Without a hero, Fit Key Scene follows the scene alone"
    return f"Hero is {hero.name}. Press Fit Key Scene"


def _redraw():
    manager = bpy.context.window_manager
    for window in manager.windows if manager else ():
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def _settle(state, line):
    """Records how an action ended."""
    STATUS.state, STATUS.line, STATUS.done, STATUS.total = state, line, 0, 0
    STATUS.log.append(f"{time.strftime('%H:%M:%S')}  {state}  {line}")
    del STATUS.log[:-LOG_LENGTH]
    _redraw()


def reset():
    """Forgets the session's status, for a newly opened file."""
    global STATUS
    abandon()
    STATUS.__init__()


def begin(context, plan):
    global _job
    if busy():
        raise StageError(f"Still {STATUS.state.lower()}. Press Cancel to stop it first")
    _job = shot.run(context, plan)
    STATUS.state, STATUS.line, STATUS.done, STATUS.total = "FITTING", "Starting", 0, 0
    _redraw()


def advance():
    """Runs one slice of the job. Returns False once it has finished, failed, or been cancelled."""
    global _job
    if _job is None:
        return False
    try:
        progress = next(_job)
    except StopIteration as finished:
        _job = None
        _settle("DONE", finished.value or "Done")
        return False
    except EXPECTED as error:
        _job = None
        _settle("FAILED", str(error))
        return False
    except Exception as error:  # A bug must still end the job and say so on screen.
        _job = None
        traceback.print_exc()
        _settle("FAILED", f"Unexpected error: {error!r}")
        return False
    STATUS.state, STATUS.line, STATUS.done, STATUS.total = progress.state, progress.line, progress.done, progress.total
    _redraw()
    return True


def abandon():
    """Stops the running job, restoring the scene. Returns True when there was one."""
    global _job
    job, _job = _job, None
    if job is None:
        return False
    try:
        job.close()
    except EXPECTED:
        traceback.print_exc()
    return True


def cancel(context):
    was = STATUS.line
    if not abandon():
        _settle("READY", "Nothing is running")
        return
    st = stage.settings(context)
    resume = " Resume Render continues from the next frame." if st.partial_done else ""
    _settle("CANCELLED", f"Stopped. Was: {was}{resume}")


def drain(context, plan):
    """Runs a whole job without returning to the interface. For scripts and tests."""
    begin(context, plan)
    while advance():
        pass
    if STATUS.state == "FAILED":
        raise StageError(STATUS.line)
    return STATUS.line


def _live(st, refit=False):
    """The preview that follows a change when live preview is on and there is something to preview."""
    if st.live and (refit or stage.track(st) is not None):
        return Plan("PREVIEW", refit=refit)
    return None


def _pick_hero(context, action):
    scene, st = context.scene, stage.settings(context)
    if action.get("pick") == "none":
        st.hero = None
        return "No hero. The focal plane follows the scene"
    if action.get("pick") == "selected":
        hero = context.view_layer.objects.active
        if hero is None or not hero.select_get():
            raise StageError("Select the character's rig or mesh first")
    else:
        name = action.get("name", "")
        hero = scene.objects.get(name) or next((obj for obj in scene.objects if obj.name.lower() == name.lower()), None)
        if hero is None:
            raise StageError(f"No object named '{name}' in this scene")
    if hero.get(stage.GUIDE_TAG) or hero.get(stage.CAMERA_TAG):
        raise StageError("That object belongs to Hologram Stage; pick the character")
    st.hero = hero
    return f"Hero is {hero.name}"


def _nudge(context, action):
    scene, st = context.scene, stage.settings(context)
    direction = 1 if action["direction"] > 0 else -1
    if action["what"] == "depth":
        wanted = st.cone * (CONE_STEP if direction > 0 else 1.0 / CONE_STEP)
        cone = min(max(wanted, 1.0), st.device_cone)
        if abs(cone - st.cone) < 1e-6:
            return f"View cone is already at the display's limit, {st.cone:.1f}°"
        st.auto_cone, st.cone = False, cone
        return f"View cone {cone:.1f}°. {'More depth, softer detail' if direction > 0 else 'Less depth, sharper detail'}"
    fitted = stage.entry(st, scene.frame_current)
    if fitted is None:
        raise StageError("Fit the key scene before moving the focus")
    # A step is a share of the fitted distance, not of the moved one, so nearer undoes farther exactly.
    st.focus_offset += direction * FOCUS_STEP * (fitted[2] - st.focus_offset)
    return f"Focal plane moved {'farther' if direction > 0 else 'nearer'}. Offset {st.focus_offset:+.3f}"


def _set(context, action):
    st = stage.settings(context)
    values = action.get("values", {})
    if not values or not set(values) <= SETTABLE:
        raise StageError("That setting cannot be changed from the command line")
    for name, value in values.items():
        setattr(st, name, min(value, st.device_cone) if name == "cone" else value)
    return "Set " + ", ".join(f"{name.replace('_', ' ')} to {getattr(st, name)}" for name in values)


def act(context, action):
    """Runs an action. Returns the job to start afterwards, as a `Plan`, or None when it is complete."""
    scene, st = context.scene, stage.settings(context)
    do = action.get("do")
    if do == "cancel":
        cancel(context)
        return None
    if busy():
        raise StageError(f"Still {STATUS.state.lower()}. Press Cancel to stop it first")
    plan = None
    if do == "help":
        line = action.get("text", "")
    elif do == "sync":
        line = f"Connected to {stage.sync_device(st)}"
    elif do == "hero":
        line = _pick_hero(context, action)
    elif do == "frames":
        scene.frame_start, scene.frame_end = action["start"], action["end"]
        line = f"Frame range is {scene.frame_start} to {scene.frame_end}"
    elif do == "goto":
        scene.frame_set(action["frame"])
        line, plan = f"At frame {scene.frame_current}", _live(st)
    elif do == "set":
        line, plan = _set(context, action), _live(st)
    elif do == "nudge":
        line, plan = _nudge(context, action), _live(st)
    elif do == "show":
        shot.show(st)
        line = "Showing on the Looking Glass"
    elif do == "frame_hero":
        cam = stage.frame_hero(context)
        line, plan = f"Framed {st.hero.name} with {cam.name}", _live(st, refit=True) or Plan("FIT")
    elif do == "fit":
        line, plan = "", _live(st, refit=True) or Plan("FIT")
    elif do == "preview":
        line, plan = "", Plan("PREVIEW")
    elif do == "render":
        line, plan = "", Plan("RENDER", quality=action.get("quality", ""), resume=bool(action.get("resume")))
    else:
        raise StageError(f"Unknown action {do!r}")
    if line:
        _settle("DONE", line)
    return plan


def command(context, text):
    """Runs one typed command. Raises with a message for the person when it cannot; returns a `Plan` or None."""
    try:
        return act(context, core.parse_command(text))
    except EXPECTED as error:
        # A refusal while a job runs must not replace that job's progress on the status line.
        if not busy():
            _settle("FAILED", str(error))
        raise
