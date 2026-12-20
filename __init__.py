# Copyright (C) 2022-2026 Daniel Boxer
# See LICENSE for more information
#
# UVgami is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# UVgami is distributed in the hope that it will be useful, but
# WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
# General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with UVgami. If not, see <https://www.gnu.org/licenses/>.

import addon_utils
import bpy

from .src.engines import ENGINES
from .src.ops.fix_tools import (
    UVGAMI_OT_combine_islands,
    UVGAMI_OT_quadrify,
    UVGAMI_OT_relax_area,
    UVGAMI_OT_relax_island,
    UVGAMI_OT_unwrap_area,
    UVGAMI_OT_unwrap_island,
)
from .src.ops.grid import (
    UVGAMI_OT_add_grid,
    UVGAMI_OT_remove_grid,
)
from .src.ops.guides import (
    UVGAMI_OT_clear_draw,
    UVGAMI_OT_draw_guides,
    UVGAMI_OT_exit_draw,
    # UVGAMI_OT_seed_restrictions,
)
from .src.ops.info import (
    UVGAMI_OT_clear_summary,
    UVGAMI_OT_open_logs,
)
from .src.ops.misc import (
    UVGAMI_OT_expand,
    UVGAMI_OT_open_preferences,
    UVGAMI_OT_reset_setting,
    UVGAMI_OT_reset_settings,
)
from .src.ops.pack import UVGAMI_OT_pack
from .src.ops.plan import (
    UVGAMI_OT_plan,
    UVGAMI_OT_stop_plan,
    remove_isolation_before_save,
    restore_isolation_after_save,
    stop_plan,
)
from .src.ops.split_island import (
    UVGAMI_OT_split_island,
    UVGAMI_OT_stop_split_island,
    stop_split_island,
)
from .src.ops.start import UVGAMI_OT_start
from .src.ops.stop import (
    UVGAMI_OT_cancel,
    UVGAMI_OT_cancel_all,
    UVGAMI_OT_cancel_background,
    UVGAMI_OT_stop,
)
from .src.ops.viewer import UVGAMI_OT_view_unwrap
from .src.ui.panels import (
    UVGAMI_PT_advanced,
    UVGAMI_PT_grid,
    UVGAMI_PT_island_settings,
    UVGAMI_PT_island_uv,
    UVGAMI_PT_main,
    UVGAMI_PT_misc,
    UVGAMI_PT_pack,
    UVGAMI_PT_speed,
)
from .src.ui.props import (
    UVGAMI_AP_preferences,
    UVGAMI_PG_properties,
)
from .src.unwrap.manager import manager
from .src.utils.custom_icons import load_custom_icons, unload_custom_icons

engine_classes = tuple(
    dict.fromkeys(cls for engine in ENGINES.values() for cls in engine.classes)
)


classes = (
    UVGAMI_OT_start,
    UVGAMI_OT_stop,
    UVGAMI_OT_cancel_all,
    UVGAMI_OT_cancel_background,
    UVGAMI_OT_expand,
    UVGAMI_OT_open_preferences,
    UVGAMI_OT_add_grid,
    UVGAMI_OT_draw_guides,
    # UVGAMI_OT_seed_restrictions,
    UVGAMI_OT_exit_draw,
    UVGAMI_OT_clear_draw,
    UVGAMI_OT_plan,
    UVGAMI_OT_stop_plan,
    UVGAMI_OT_pack,
    UVGAMI_OT_unwrap_island,
    UVGAMI_OT_relax_island,
    UVGAMI_OT_quadrify,
    UVGAMI_OT_combine_islands,
    UVGAMI_OT_split_island,
    UVGAMI_OT_stop_split_island,
    UVGAMI_OT_unwrap_area,
    UVGAMI_OT_relax_area,
    UVGAMI_OT_cancel,
    UVGAMI_OT_remove_grid,
    UVGAMI_OT_view_unwrap,
    UVGAMI_OT_reset_setting,
    UVGAMI_OT_reset_settings,
    UVGAMI_OT_clear_summary,
    UVGAMI_OT_open_logs,
    UVGAMI_PT_main,
    UVGAMI_PT_advanced,
    UVGAMI_PT_island_uv,
    UVGAMI_PT_island_settings,
    UVGAMI_PT_speed,
    UVGAMI_PT_misc,
    UVGAMI_PT_pack,
    UVGAMI_PT_grid,
    # engine groups must register before the main group that points to them
    *engine_classes,
    UVGAMI_PG_properties,
    UVGAMI_AP_preferences,
)


@bpy.app.handlers.persistent
def _on_load_pre(*args):
    # load_post runs after the old file's objects are gone
    manager.shutdown()
    stop_plan()
    stop_split_island()


addon_keymaps = []


def register():
    # add-ons with the old uvgami id register the same classes and Scene.uvgami
    for name in bpy.context.preferences.addons.keys():
        is_old_id = name.startswith("bl_ext.") and name.endswith(".uvgami")
        if is_old_id and name != __package__:
            addon_utils.disable(name, default_set=True, refresh_handled=True)
    load_custom_icons()
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.uvgami = bpy.props.PointerProperty(type=UVGAMI_PG_properties)
    bpy.app.handlers.load_pre.append(_on_load_pre)
    bpy.app.handlers.save_pre.append(remove_isolation_before_save)
    bpy.app.handlers.save_post.append(restore_isolation_after_save)
    # blender has no add-on keyconfig in background mode
    keyconfig = bpy.context.window_manager.keyconfigs.addon
    if keyconfig is not None:
        keymap = keyconfig.keymaps.new(name="Weight Paint", space_type="EMPTY")
        clear = keymap.keymap_items.new("uvgami.clear_draw", "R", "PRESS", alt=True)
        exit_paint = keymap.keymap_items.new("uvgami.exit_draw", "ESC", "PRESS")
        addon_keymaps.extend([(keymap, clear), (keymap, exit_paint)])


def unregister():
    for keymap, item in addon_keymaps:
        keymap.keymap_items.remove(item)
    addon_keymaps.clear()
    manager.shutdown()
    stop_plan()
    stop_split_island()
    if _on_load_pre in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(_on_load_pre)
    if remove_isolation_before_save in bpy.app.handlers.save_pre:
        bpy.app.handlers.save_pre.remove(remove_isolation_before_save)
        bpy.app.handlers.save_post.remove(restore_isolation_after_save)
    del bpy.types.Scene.uvgami
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
    unload_custom_icons()
