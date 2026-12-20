"""Logs the extension's status line while Blender's interface is driven by hand or by an agent.

    Blender demo/key_scene.blend --python tests/watch_gui.py -- [command ...]

Every change of state is appended to /tmp/hologram_gui.log. Commands given after `--` are run one
after another through the same operator the buttons use, each waiting for the one before it.
"""

import sys
import time
from pathlib import Path

import bpy

LOG = Path("/tmp/hologram_gui.log")
QUEUE = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
seen = {"state": None, "line": None, "sent": None}


def control():
    return next((module for name, module in sys.modules.items() if name.endswith("hologram_stage.control")), None)


def note(text):
    with LOG.open("a") as log:
        log.write(f"{time.strftime('%H:%M:%S')}  {text}\n")


def tick():
    module = control()
    window = next(iter(bpy.context.window_manager.windows), None)
    if module is None or window is None:
        return 0.25
    status = module.STATUS
    # Log every change of state, and the progress line a few times a job rather than every view.
    if status.state != seen["state"] or (status.line != seen["line"] and status.state not in module.WORKING):
        note(f"{status.state:<10} {status.line}")
    elif status.state in module.WORKING and status.total and status.done * 4 // status.total != seen.get("quarter"):
        seen["quarter"] = status.done * 4 // status.total
        note(f"{status.state:<10} {status.line}")
    seen["state"], seen["line"] = status.state, status.line
    if QUEUE and not module.busy() and seen["sent"] != "waiting":
        area = next(a for a in window.screen.areas if a.type == "VIEW_3D")
        region = next(r for r in area.regions if r.type == "WINDOW")
        command = QUEUE.pop(0)
        note(f"> {command}")
        if command == "@tab":
            # Not a command: shows the Hologram tab, which only a real pointer could otherwise open.
            sidebar = next(r for r in area.regions if r.type == "UI")
            try:
                sidebar.active_panel_category = "Hologram"
            except (AttributeError, TypeError) as error:
                note(f"cannot switch tab: {error}")
            area.tag_redraw()
            return 0.25
        with bpy.context.temp_override(window=window, area=area, region=region):
            bpy.ops.hologram.command("INVOKE_DEFAULT", command=command)
    return 0.25


LOG.write_text("")
bpy.app.timers.register(tick, first_interval=1.0, persistent=True)
