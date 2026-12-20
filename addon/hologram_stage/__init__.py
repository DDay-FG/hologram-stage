"""Hologram Stage: animated key scenes for Looking Glass displays.

A thin shell. Properties, one operator, and the panels live here. Scene plumbing is in `stage`,
the job from fit to screen is in `shot`, actions and status are in `control`, the viewport readout
is in `hud`, and the display math, command parser, encoder, and Bridge link run in the Rust core.

Every button runs a command, the same words a person can type or say. The words on a button are
unique on the panel, nothing needs a menu or a hover, and every action ends with its outcome on
the status line. That is what lets a person and a screen-driving agent share the controls.
"""

import textwrap

import bpy
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty

from . import control, hud, stage

OPERATOR = "hologram.command"
STATE_ICONS = {"READY": "INFO", "DONE": "CHECKMARK", "FAILED": "ERROR", "CANCELLED": "CANCEL"}
# Function keys Blender leaves free. Each runs the same command as its button.
SHORTCUTS = (("F5", "fit"), ("F6", "preview"), ("F7", "render"), ("F8", "show"))
TIPS = {
    "hero selected": "Make the selected object the hero. The focal plane follows it through the animation",
    "frame hero": "Frame the hero with the Hologram Camera. Cameras you placed are left alone",
    "fit": "Measure every frame: keep the focal plane on the hero and choose one view cone for the shot",
    "preview": "Render the current frame as a draft and show it on the Looking Glass",
    "render": "Fit, render every view of every frame, encode the quilt video, and show it",
    "resume": "Continue an interrupted render from the first frame that is missing",
    "show": "Show the last preview or render on the Looking Glass",
    "cancel": "Stop the running job. Frames already rendered are kept for Resume Render",
    "less depth": "Narrow the view cone: less depth, sharper detail",
    "more depth": "Widen the view cone: more depth, softer detail",
    "focus nearer": "Move the focal plane toward the camera",
    "focus farther": "Move the focal plane away from the camera",
    "sync": "Read the quilt layout and view cone from the connected Looking Glass",
}
_keys = []


def _run_typed(window, text):
    area = next((a for a in window.screen.areas if a.type == "VIEW_3D"), None) if window else None
    region = next((r for r in area.regions if r.type == "WINDOW"), None) if area else None
    if region is not None:
        with bpy.context.temp_override(window=window, area=area, region=region):
            bpy.ops.hologram.command("INVOKE_DEFAULT", command=text)


def _typed(self, context):
    """Runs the command line when Enter is pressed. The work waits for a timer so it has a full context."""
    text = self.command.strip()
    if text:
        self.command = ""
        window = context.window or next(iter(context.window_manager.windows), None)
        bpy.app.timers.register(lambda: _run_typed(window, text), first_interval=0.0)


class HologramStageSettings(bpy.types.PropertyGroup):
    hero: PointerProperty(
        name="Hero", type=bpy.types.Object, poll=lambda _self, obj: obj.type in {"MESH", "ARMATURE", "EMPTY"},
        description="The character. The focal plane follows it, and its meshes are everything parented to it or deformed by it",
    )
    # Device values. Defaults are a Looking Glass Go; Sync Device replaces them with the connected display's.
    device_name: StringProperty(name="Device")
    cols: IntProperty(name="Columns", default=11, min=1)
    rows: IntProperty(name="Rows", default=6, min=1)
    quilt_w: IntProperty(name="Quilt Width", default=4092, min=1)
    quilt_h: IntProperty(name="Quilt Height", default=4092, min=1)
    aspect: FloatProperty(name="Aspect", default=0.5625, min=0.01)
    device_cone: FloatProperty(name="Device View Cone", default=54.0, min=1.0, max=120.0)

    cone: FloatProperty(
        name="View Cone", default=54.0, min=1.0, max=120.0,
        description="Angle the views span, in degrees. Narrower means shallower depth and a sharper image",
    )
    auto_cone: BoolProperty(
        name="Fit Depth to Device", default=True,
        description="Choose the widest view cone that keeps the fitted subject within the soft limit on every frame",
    )
    min_cone: FloatProperty(name="Narrowest Cone", default=12.0, min=1.0, max=120.0)
    fit_to: EnumProperty(
        name="Fit Depth To",
        items=[("HERO", "Hero", "Keep the hero within the depth budget and let the scene fall away behind it"),
               ("SCENE", "Scene", "Keep everything in view within the depth budget, which flattens deep scenes")],
        default="HERO",
    )
    focus_bias: FloatProperty(
        name="Hero Focus", default=0.25, min=0.0, max=1.0, subtype="FACTOR",
        description="Where the focal plane sits between the front (0) and back (1) of the hero",
    )
    scene_focus: FloatProperty(
        name="Scene Focus", default=0.35, min=0.0, max=1.0, subtype="FACTOR",
        description="Where the focal plane sits between the near (0) and far (1) parts of the scene on frames without the hero",
    )
    focus_offset: FloatProperty(
        name="Focus Offset", default=0.0, unit="LENGTH",
        description="Moves the focal plane away from the camera (positive) or toward it. Keyframe it for a focus pull",
    )
    focus_smooth: IntProperty(
        name="Focus Smoothing", default=12, min=0, max=240,
        description="Frames over which the focal plane eases as the hero moves. It never eases across a camera cut",
    )
    dof_assist: BoolProperty(
        name="Soften Beyond Budget", default=True,
        description="Add depth of field, on the render camera only, sized so that it blurs exactly the detail neighbouring views would disagree on",
    )
    dof_strength: FloatProperty(name="Softening", default=1.0, min=0.1, max=8.0, description="Aperture width in view steps")
    sharp_px: FloatProperty(name="Sharp Limit", default=1.0, min=0.1, description="Neighbour-view disparity, in tile pixels, that still reads as sharp")
    soft_px: FloatProperty(name="Soft Limit", default=2.5, min=0.1, description="Neighbour-view disparity, in tile pixels, beyond which detail breaks up")

    framing: EnumProperty(
        name="Framing",
        items=[("FULL", "Full Body", ""), ("BUST", "Bust", ""), ("HEAD", "Head", "")],
        default="FULL",
    )
    margin: FloatProperty(name="Margin", default=0.08, min=0.0, max=1.0, subtype="FACTOR")
    fov: FloatProperty(name="Field of View", default=14.0, min=1.0, max=175.0, description="Vertical field of view of the Hologram Camera, in degrees")
    frame_motion: BoolProperty(
        name="Frame Whole Animation", default=True,
        description="Frame everywhere the hero goes during the frame range, not only where it is now",
    )

    quality: EnumProperty(
        name="Quality",
        items=[("DRAFT", "Draft", "Half-size views: a quarter of the render time"), ("FINAL", "Final", "The display's full quilt")],
        default="FINAL",
    )
    live: BoolProperty(
        name="Preview After Changes", default=True,
        description="After a fit or an adjustment, render a draft of the current frame and show it on the Looking Glass",
    )
    show_hud: BoolProperty(name="Status in Viewport", default=True, description="Show the status card at the top of the 3D viewport")
    keep_frames: BoolProperty(name="Keep Quilt Frames", default=False, description="Keep the quilt image of every frame after the video is encoded")
    output_dir: StringProperty(name="Output", subtype="DIR_PATH", default="//hologram", options={"PATH_SUPPORTS_BLEND_RELATIVE"})
    command: StringProperty(
        name="Command", update=_typed, options={"SKIP_SAVE"},
        description="Type a command and press Enter. Type help for the list",
    )

    # Written by the extension. Plain text on purpose: a path subtype would let Blender rewrite it.
    last_media: StringProperty(options={"HIDDEN"})
    track: StringProperty(options={"HIDDEN"})
    report: StringProperty(options={"HIDDEN"})
    partial_done: IntProperty(options={"HIDDEN"})
    partial_total: IntProperty(options={"HIDDEN"})


class HOLOGRAM_OT_command(bpy.types.Operator):
    """Runs one Hologram Stage command. Jobs run a slice per timer tick so Blender stays responsive."""

    bl_idname = OPERATOR
    bl_label = "Hologram Command"
    bl_description = "Run a Hologram Stage command"
    bl_options = {"REGISTER", "UNDO"}

    command: StringProperty(options={"SKIP_SAVE"})
    _timer = None

    @classmethod
    def description(cls, _context, properties):
        return TIPS.get(properties.command, cls.bl_description)

    def _plan(self, context, level):
        try:
            return True, control.command(context, self.command)
        except control.EXPECTED as error:
            self.report({level}, str(error))
            return False, None

    def execute(self, context):
        """The blocking route, for scripts and tests. Failures raise to the caller."""
        ran, plan = self._plan(context, "ERROR")
        if ran and plan is not None:
            try:
                control.drain(context, plan)
            except control.EXPECTED as error:
                self.report({"ERROR"}, str(error))
                return {"CANCELLED"}
        return {"FINISHED"} if ran else {"CANCELLED"}

    def invoke(self, context, _event):
        # Failures go to the status line and Blender's status bar, never to a pop-up that needs dismissing.
        ran, plan = self._plan(context, "WARNING")
        if not ran or plan is None:
            return {"FINISHED"} if ran else {"CANCELLED"}
        try:
            control.begin(context, plan)
        except control.EXPECTED as error:
            self.report({"WARNING"}, str(error))
            return {"CANCELLED"}
        self._timer = context.window_manager.event_timer_add(0.02, window=context.window)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type == "ESC" and event.value == "PRESS" and control.busy():
            control.cancel(context)
        elif event.type != "TIMER" or control.advance():
            return {"PASS_THROUGH"}
        context.window_manager.event_timer_remove(self._timer)
        return {"FINISHED"} if control.STATUS.state == "DONE" else {"CANCELLED"}


def _button(layout, text, command, icon="NONE", scale=1.5):
    row = layout.row()
    row.scale_y = scale
    row.operator(OPERATOR, text=text, icon=icon).command = command


def _pair(layout, left, right, scale=1.5):
    row = layout.row(align=True)
    row.scale_y = scale
    for text, command, icon in (left, right):
        row.operator(OPERATOR, text=text, icon=icon).command = command


class HOLOGRAM_PT_stage(bpy.types.Panel):
    bl_label = "Hologram Stage"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Hologram"

    def draw(self, context):
        layout, scene, st, status = self.layout, context.scene, stage.settings(context), control.STATUS
        working = control.busy()

        box = layout.box()
        column = box.column(align=True)
        column.label(text=status.state, icon=STATE_ICONS.get(status.state, "TIME"))
        for line in textwrap.wrap(control.headline(scene), 44)[:6]:
            column.label(text=line)
        if working:
            share = status.done / status.total if status.total else 0.0
            box.progress(factor=min(max(share, 0.0), 1.0), text=f"{share:.0%}")
            _button(box, "Cancel", "cancel", "CANCEL", 1.6)

        actions = layout.column()
        actions.enabled = not working
        actions.prop(st, "hero")
        _pair(actions, ("Set Hero", "hero selected", "ARMATURE_DATA"), ("Frame Hero", "frame hero", "VIEW_CAMERA"))
        _button(actions, "Fit Key Scene", "fit", "FILE_REFRESH")
        _pair(actions, ("Preview Frame", "preview", "RENDER_STILL"), ("Render Key Scene", "render", "RENDER_ANIMATION"))
        if st.partial_done:
            where = "encode only" if st.partial_done >= st.partial_total else f"frame {st.partial_done + 1} of {st.partial_total}"
            _button(actions, f"Resume Render ({where})", "resume", "RENDER_ANIMATION")
        if st.last_media:
            _button(actions, "Show on Looking Glass", "show", "PLAY")
        actions.separator()
        _pair(actions, ("Less Depth", "less depth", "REMOVE"), ("More Depth", "more depth", "ADD"), 1.3)
        _pair(actions, ("Focus Nearer", "focus nearer", "TRIA_LEFT"), ("Focus Farther", "focus farther", "TRIA_RIGHT"), 1.3)
        actions.prop(st, "command", text="", icon="CONSOLE", placeholder="Type a command, such as: render draft")

        info = stage.report(st)
        if info:
            column = layout.box().column(align=True)
            if "hero_sharp" in info:
                column.label(text=f"Hero: {info['hero_sharp']:.0%} sharp across {info['hero_frames']} frames")
                column.label(text=f"Weakest frame {info['hero_worst_frame']}: {info['hero_held']:.0%} within the soft limit")
            if "sharp" in info:
                column.label(text=f"Scene: {info['sharp']:.0%} sharp, {info['soft']:.0%} soft, {info['broken']:.0%} beyond")
                if info["broken"] > 0.05:
                    softened = "Depth of field softens what lies beyond"
                    column.label(text=softened if st.dof_assist else "Turn on Soften Beyond Budget, or use Less Depth", icon="NONE" if st.dof_assist else "ERROR")
            column.label(text=f"View cone {st.cone:.1f}°   Focus {info['focus_min']:.3g} to {info['focus_max']:.3g}")
            if not stage.is_fresh(st, scene):
                column.label(text="Settings changed since this fit", icon="ERROR")


class Section:
    """A collapsed sub-panel. Everyday work stays on the main panel; these hold what is set once."""

    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Hologram"
    bl_parent_id = "HOLOGRAM_PT_stage"
    bl_options = {"DEFAULT_CLOSED"}
    fields = ()

    def draw(self, context):
        layout, st = self.layout, stage.settings(context)
        layout.use_property_split = True
        layout.enabled = not control.busy()
        for name in self.fields:
            layout.prop(st, name, expand=name in {"fit_to", "framing", "quality"})


class HOLOGRAM_PT_focus(Section, bpy.types.Panel):
    bl_label = "Focus and Depth"
    fields = ("fit_to", "focus_bias", "scene_focus", "focus_offset", "focus_smooth", "auto_cone", "cone", "min_cone",
              "dof_assist", "dof_strength", "sharp_px", "soft_px")


class HOLOGRAM_PT_framing(Section, bpy.types.Panel):
    bl_label = "Hero Framing"
    fields = ("framing", "margin", "fov", "frame_motion")


class HOLOGRAM_PT_output(Section, bpy.types.Panel):
    bl_label = "Output"
    fields = ("quality", "live", "show_hud", "keep_frames", "output_dir")


class HOLOGRAM_PT_device(Section, bpy.types.Panel):
    bl_label = "Device"

    def draw(self, context):
        layout, st = self.layout, stage.settings(context)
        layout.label(text=st.device_name or "Looking Glass Go defaults")
        layout.label(text=f"{st.cols} x {st.rows} views, {st.quilt_w} x {st.quilt_h}, cone {st.device_cone:.0f}°")
        row = layout.row()
        row.enabled = not control.busy()
        row.operator(OPERATOR, text="Sync Device", icon="FILE_REFRESH").command = "sync"


class HOLOGRAM_PT_activity(Section, bpy.types.Panel):
    bl_label = "Activity"

    def draw(self, _context):
        column = self.layout.column(align=True)
        for entry in reversed(control.STATUS.log) if control.STATUS.log else ("Nothing yet",):
            for line in textwrap.wrap(entry, 46)[:3]:
                column.label(text=line)


CLASSES = (
    HologramStageSettings,
    HOLOGRAM_OT_command,
    HOLOGRAM_PT_stage,
    HOLOGRAM_PT_focus,
    HOLOGRAM_PT_framing,
    HOLOGRAM_PT_output,
    HOLOGRAM_PT_device,
    HOLOGRAM_PT_activity,
)


@persistent
def _frame_changed(scene, *_):
    """Keeps the depth guide on the focal plane while scrubbing or playing. Never during a render."""
    if control.busy() or bpy.app.is_job_running("RENDER"):
        return
    try:
        stage.place_guide(scene)
    except control.EXPECTED:
        pass  # A guide that cannot be placed on this frame is not worth interrupting playback for.


@persistent
def _file_loading(*_):
    control.reset()


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.hologram_stage = PointerProperty(type=HologramStageSettings)
    bpy.app.handlers.frame_change_post.append(_frame_changed)
    bpy.app.handlers.load_pre.append(_file_loading)
    hud.register()
    addon = bpy.context.window_manager.keyconfigs.addon
    if addon is not None:
        keymap = addon.keymaps.new(name="3D View", space_type="VIEW_3D")
        for key, command in SHORTCUTS:
            item = keymap.keymap_items.new(OPERATOR, key, "PRESS")
            item.properties.command = command
            _keys.append((keymap, item))


def unregister():
    control.abandon()
    for keymap, item in _keys:
        keymap.keymap_items.remove(item)
    _keys.clear()
    hud.unregister()
    bpy.app.handlers.load_pre.remove(_file_loading)
    bpy.app.handlers.frame_change_post.remove(_frame_changed)
    del bpy.types.Scene.hologram_stage
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
