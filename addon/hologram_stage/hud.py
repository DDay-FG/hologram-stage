"""The viewport readout: one card, always in the same place, that says what is happening.

It exists for whoever is watching the screen instead of the panel: an artist looking at the model,
or an agent following a live view of the desktop. The state is a single capitalised word from a
fixed set, the sentence under it says what happened or what to do next, and nothing here depends
on hovering, opening a menu, or reading a tooltip.
"""

import textwrap

import blf
import bpy
import gpu
from gpu_extras.batch import batch_for_shader

from . import control

WIDTH, PADDING, TOP_CLEARANCE = 640, 16, 78
STATE_SIZE, LINE_SIZE, HINT_SIZE = 24, 15, 12
BACKGROUND = (0.07, 0.08, 0.10, 0.86)
TEXT, DIM = (0.96, 0.97, 0.98, 1.0), (0.66, 0.70, 0.76, 1.0)
ACCENT = {
    "READY": (0.55, 0.60, 0.68, 1.0),
    "FITTING": (1.00, 0.72, 0.20, 1.0),
    "RENDERING": (1.00, 0.72, 0.20, 1.0),
    "ENCODING": (1.00, 0.72, 0.20, 1.0),
    "DONE": (0.35, 0.85, 0.50, 1.0),
    "FAILED": (1.00, 0.36, 0.33, 1.0),
    "CANCELLED": (0.80, 0.62, 0.40, 1.0),
}
SHORTCUTS = "F5 Fit    F6 Preview    F7 Render    F8 Show    Esc Cancel"
WORKING_HINT = "Esc or Cancel stops it. Frames already rendered are kept"

_handle = None


def _rect(x, y, width, height, color):
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    corners = [(x, y), (x + width, y), (x + width, y + height), (x, y + height)]
    batch = batch_for_shader(shader, "TRIS", {"pos": corners}, indices=[(0, 1, 2), (0, 2, 3)])
    shader.bind()
    shader.uniform_float("color", color)
    batch.draw(shader)


def _text(x, y, size, color, text):
    blf.size(0, size)
    blf.color(0, *color)
    blf.position(0, x, y, 0)
    blf.draw(0, text)


def summary(scene, st):
    """One line that places the viewer: the hero, the frame range, and the cone."""
    hero = st.hero.name if st.hero else "no hero"
    return f"Hero: {hero}   Frames {scene.frame_start} to {scene.frame_end}   Cone {st.cone:.1f}°"


def draw():
    context = bpy.context
    st = getattr(context.scene, "hologram_stage", None)
    region = context.region
    if st is None or not st.show_hud or region is None:
        return
    status, scale = control.STATUS, context.preferences.system.ui_scale
    width = min(WIDTH * scale, region.width - 40 * scale)
    if width < 200 * scale:
        return
    pad, state_size, line_size, hint_size = PADDING * scale, STATE_SIZE * scale, LINE_SIZE * scale, HINT_SIZE * scale
    working = status.state in control.WORKING
    lines = textwrap.wrap(control.headline(context.scene), max(int((width - 2 * pad) / (line_size * 0.52)), 20))[:4]
    room = max(int((width - 2 * pad) / (hint_size * 0.52)), 20)
    hints = [textwrap.shorten(hint, room) for hint in ((WORKING_HINT,) if working else (summary(context.scene, st), SHORTCUTS))]
    height = pad * 2 + state_size + (line_size * 1.45) * len(lines) + (hint_size * 1.5) * len(hints) + (10 * scale if working else 0) + 8 * scale
    x, top = (region.width - width) / 2, region.height - TOP_CLEARANCE * scale
    accent = ACCENT.get(status.state, ACCENT["READY"])

    gpu.state.blend_set("ALPHA")
    _rect(x, top - height, width, height, BACKGROUND)
    _rect(x, top - height, 5 * scale, height, accent)
    cursor = top - pad - state_size * 0.8
    _text(x + pad + 4 * scale, cursor, state_size, accent, status.state)
    for line in lines:
        cursor -= line_size * 1.45
        _text(x + pad + 4 * scale, cursor, line_size, TEXT, line)
    if working:
        cursor -= 12 * scale
        bar = width - 2 * pad - 4 * scale
        share = min(max(status.done / status.total, 0.0), 1.0) if status.total else 0.0
        _rect(x + pad + 4 * scale, cursor, bar, 5 * scale, (1.0, 1.0, 1.0, 0.14))
        _rect(x + pad + 4 * scale, cursor, bar * share, 5 * scale, accent)
    for line in hints:
        cursor -= hint_size * 1.5
        _text(x + pad + 4 * scale, cursor, hint_size, DIM, line)
    gpu.state.blend_set("NONE")


def register():
    global _handle
    if _handle is None and not bpy.app.background:
        _handle = bpy.types.SpaceView3D.draw_handler_add(draw, (), "WINDOW", "POST_PIXEL")


def unregister():
    global _handle
    if _handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_handle, "WINDOW")
        _handle = None
