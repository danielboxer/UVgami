import bpy
import gpu
import numpy
from gpu_extras.batch import batch_for_shader
from mathutils.bvhtree import BVHTree

from ..no_bpy import islands_from_uvs
from ..no_bpy.split_island import IslandCuts
from ..utils.mesh import set_loop_uvs
from ..utils.ui import draw_status_hints
from .fix_tools import FixError, IslandMesh


class SplitPreview:
    def __init__(self, obj, *, sync):
        bpy.ops.object.mode_set(mode="OBJECT")
        try:
            self.source = source = IslandMesh(obj.data)
            visible = numpy.array(
                [not face.hide and (sync or face.select) for face in obj.data.polygons],
                dtype=bool,
            )
        finally:
            bpy.ops.object.mode_set(mode="EDIT")
        self.groups = islands_from_uvs(
            source.mesh.corners, source.mesh.totals, source.coordinates
        )
        island = numpy.full(len(visible), -1, dtype=numpy.int64)
        for index, group in enumerate(self.groups):
            if visible[group].all():
                island[group] = index
        labels = island[source.triangle_faces]
        self.labels = labels[labels >= 0]
        self.current = None
        self.path = None
        if len(self.labels):
            points = numpy.column_stack(
                (source.coordinates, numpy.zeros(len(source.coordinates)))
            )
            self.tree = BVHTree.FromPolygons(
                points.tolist(),
                source.triangles[labels >= 0].tolist(),
                all_triangles=True,
            )

    def hover(self, cursor):
        _, _, triangle, _ = self.tree.ray_cast((*cursor, 1), (0, 0, -1))
        if triangle is None:
            self.path = None
            return
        island = self.labels[triangle]
        if island != self.current:
            self.current = island
            self.geometry = geometry = self.source.geometry(self.groups[island])
            self.cuts = IslandCuts(
                geometry.mesh,
                self.source.coordinates[geometry.indices],
                geometry.triangles,
            )
        self.path = self.cuts.preview(cursor)

    def apply(self, obj):
        result = self.cuts.split()
        if result is None:
            raise FixError("Can't split the island along this line, try another one")
        self.source.coordinates[self.geometry.indices] = result
        bpy.ops.object.mode_set(mode="OBJECT")
        try:
            set_loop_uvs(obj.data, self.source.coordinates)
        finally:
            bpy.ops.object.mode_set(mode="EDIT")


class SplitMode:
    def __init__(self, context, preview):
        self.obj = context.active_object
        self.sync = context.scene.tool_settings.use_uv_select_sync
        self.preview = preview
        self.area = context.area
        self.region = next(
            region for region in context.area.regions if region.type == "WINDOW"
        )
        self.workspace = context.workspace
        self.handler = bpy.types.SpaceImageEditor.draw_handler_add(
            draw_split_cut, (), "WINDOW", "POST_PIXEL"
        )


_split_mode = None


def is_split_island_active():
    return _split_mode is not None


def stop_split_island():
    global _split_mode
    if _split_mode is None:
        return
    bpy.types.SpaceImageEditor.draw_handler_remove(_split_mode.handler, "WINDOW")
    _split_mode.workspace.status_text_set(None)
    _split_mode.area.tag_redraw()
    _split_mode = None


def draw_split_cut():
    mode = _split_mode
    if mode is None or mode.preview is None or bpy.context.area != mode.area:
        return
    path = mode.preview.path
    if path is None:
        return
    # blender 5.3 polylines draw nothing usable in the image editor's view space
    points = numpy.array(
        [mode.region.view2d.view_to_region(*point, clip=False) for point in path],
        dtype=numpy.float32,
    )
    shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    batch = batch_for_shader(
        shader,
        "LINES",
        {"pos": numpy.stack((points[:-1], points[1:]), axis=1).reshape(-1, 2)},
    )
    shader.bind()
    shader.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
    shader.uniform_bool("lineSmooth", True)
    for width, color in ((5, (0, 0, 0, 1)), (3, (1, 0.65, 0, 1))):
        shader.uniform_float("lineWidth", width)
        shader.uniform_float("color", color)
        batch.draw(shader)


def _draw_split_status(header, context):
    draw_status_hints(
        header.layout,
        [
            ("Split Island", ["MOUSE_LMB"]),
            ("Exit", ["MOUSE_RMB", "EVENT_ESC"]),
        ],
        context,
    )


NAVIGATION_EVENTS = {
    "MIDDLEMOUSE",
    "WHEELUPMOUSE",
    "WHEELDOWNMOUSE",
    "TRACKPADPAN",
    "TRACKPADZOOM",
}


class UVGAMI_OT_split_island(bpy.types.Operator):
    bl_idname = "uvgami.split_island"
    bl_label = "Split Island"
    bl_description = "Click islands to cut them in two"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        return (
            _split_mode is None
            and context.mode == "EDIT_MESH"
            and context.area is not None
            and context.area.type == "IMAGE_EDITOR"
            and context.space_data.mode == "UV"
            and context.active_object.data.uv_layers.active is not None
        )

    def invoke(self, context, event):
        global _split_mode
        preview = SplitPreview(
            context.active_object, sync=context.scene.tool_settings.use_uv_select_sync
        )
        if not len(preview.labels):
            self.report({"WARNING"}, "Show a complete UV island to split")
            return {"CANCELLED"}
        _split_mode = SplitMode(context, preview)
        context.workspace.status_text_set(_draw_split_status)
        context.window_manager.modal_handler_add(self)
        context.area.tag_redraw()
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        mode = _split_mode
        if mode is None:
            return {"CANCELLED"}
        if (
            event.type in {"ESC", "RIGHTMOUSE"}
            and event.value == "PRESS"
            or context.mode != "EDIT_MESH"
            or context.active_object != mode.obj
        ):
            stop_split_island()
            return {"CANCELLED"}
        if event.type in NAVIGATION_EVENTS:
            return {"PASS_THROUGH"}
        region = mode.region
        x, y = event.mouse_x - region.x, event.mouse_y - region.y
        # blender's window region spans the whole area under an overlapping sidebar
        over_side_region = any(
            other.type != "WINDOW"
            and other.x <= event.mouse_x < other.x + other.width
            and other.y <= event.mouse_y < other.y + other.height
            for other in mode.area.regions
        )
        inside = (
            not over_side_region and 0 <= x < region.width and 0 <= y < region.height
        )
        if not inside or event.type not in {"MOUSEMOVE", "LEFTMOUSE"}:
            # panel buttons, menus and undo can change the uvs under the preview
            if mode.preview is not None and (event.value == "PRESS" or not inside):
                mode.preview = None
                mode.area.tag_redraw()
            return {"PASS_THROUGH"}
        if mode.preview is None:
            mode.preview = SplitPreview(mode.obj, sync=mode.sync)
            if not len(mode.preview.labels):
                mode.preview = None
                return {"RUNNING_MODAL"}
        mode.preview.hover(region.view2d.region_to_view(x, y))
        mode.area.tag_redraw()
        if event.type != "LEFTMOUSE" or event.value != "PRESS":
            return {"RUNNING_MODAL"}
        if mode.preview.path is None:
            return {"RUNNING_MODAL"}
        try:
            mode.preview.apply(mode.obj)
        except FixError as error:
            self.report({"WARNING"}, str(error))
            return {"RUNNING_MODAL"}
        bpy.ops.ed.undo_push(message="Split Island")
        mode.preview = None
        return {"RUNNING_MODAL"}


class UVGAMI_OT_stop_split_island(bpy.types.Operator):
    bl_idname = "uvgami.stop_split_island"
    bl_label = "Split Island"
    bl_description = "Stop splitting islands"

    @classmethod
    def poll(cls, context):
        return _split_mode is not None

    def execute(self, context):
        stop_split_island()
        return {"FINISHED"}
