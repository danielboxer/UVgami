from pathlib import Path

import bpy.utils.previews

ICON_FOLDER = Path(__file__).parent.parent / "icons"
_previews = None


def load_custom_icons():
    global _previews
    _previews = bpy.utils.previews.new()
    for path in sorted(ICON_FOLDER.glob("*.png")):
        _previews.load(path.stem, str(path), "IMAGE")


def unload_custom_icons():
    global _previews
    bpy.utils.previews.remove(_previews)
    _previews = None


def custom_icon(name):
    return _previews[name]


def icon_keywords(icon):
    if icon in _previews:
        return {"icon_value": _previews[icon].icon_id}
    return {"icon": icon}
