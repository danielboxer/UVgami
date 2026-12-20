import bpy

# from mathutils import Vector
# from ..guides import exposure_weights
from ..guides import SEAM_RESTRICTIONS_GROUP, painted_weight_by_vertex
from ..utils.mesh import validate_obj
from ..utils.ui import draw_status_hints

# def _set_group_weights(obj, weights):
#     vertex_groups = obj.vertex_groups
#     if SEAM_RESTRICTIONS_GROUP not in vertex_groups:
#         vertex_groups.new(name=SEAM_RESTRICTIONS_GROUP)
#     group = vertex_groups[SEAM_RESTRICTIONS_GROUP]

#     unweighted = []
#     for index, weight in weights.items():
#         if weight > 0:
#             group.add([index], weight, "REPLACE")
#         else:
#             unweighted.append(index)
#     if unweighted:
#         group.remove(unweighted)


_old_mode = None
_old_active_group = None


def is_draw_active():
    active_object = bpy.context.active_object
    if active_object is None:
        return False
    vertex_groups = active_object.vertex_groups
    if SEAM_RESTRICTIONS_GROUP not in vertex_groups:
        return False
    return (
        active_object.mode == "WEIGHT_PAINT"
        and vertex_groups.active_index == vertex_groups[SEAM_RESTRICTIONS_GROUP].index
    )


FIRST_DRAW_STRENGTH = 0.2

PAINT_STATUS_HINTS = [
    ("Paint", ["MOUSE_LMB"]),
    ("Erase", ["EVENT_CTRL", "MOUSE_LMB"]),
    ("Radius", ["EVENT_F"]),
    ("Clear", ["EVENT_ALT", "EVENT_R"]),
    ("Finish", ["EVENT_ESC"]),
]


def _draw_paint_status(header, context):
    from bl_ui.space_statusbar import STATUSBAR_HT_header

    # blender's mode menu leaves weight paint without clearing the status text
    if not is_draw_active():
        STATUSBAR_HT_header._draw_orig(header, context)
        return
    draw_status_hints(header.layout, PAINT_STATUS_HINTS, context)


def _enter_draw_mode(context, obj):
    vertex_groups = obj.vertex_groups
    if not is_draw_active():
        global _old_mode
        _old_mode = obj.mode
        global _old_active_group
        _old_active_group = vertex_groups.active_index

    bpy.ops.object.mode_set(mode="WEIGHT_PAINT")
    if SEAM_RESTRICTIONS_GROUP not in vertex_groups:
        vertex_groups.new(name=SEAM_RESTRICTIONS_GROUP)
        brush = context.tool_settings.weight_paint.brush
        brush.blend = "ADD"
        brush.strength = FIRST_DRAW_STRENGTH
    vertex_groups.active_index = vertex_groups[SEAM_RESTRICTIONS_GROUP].index
    context.workspace.status_text_set(_draw_paint_status)


def _exit_draw_mode(context, obj):
    vertex_groups = obj.vertex_groups
    if _old_active_group is not None:
        vertex_groups.active_index = _old_active_group
    # addon reloads clear _old_mode
    bpy.ops.object.mode_set(mode=_old_mode or "OBJECT")
    context.workspace.status_text_set(None)
    painted = painted_weight_by_vertex(obj).values()
    if not any(weight > 0 for weight in painted):
        vertex_groups.remove(vertex_groups[SEAM_RESTRICTIONS_GROUP])


class UVGAMI_OT_draw_guides(bpy.types.Operator):
    bl_idname = "uvgami.draw_guides"
    bl_label = "Paint Seam Weights"
    bl_description = "Paint red where you want fewer seams"
    bl_options = {"UNDO"}

    def execute(self, context):
        active_obj = context.active_object
        if is_draw_active():
            _exit_draw_mode(context, active_obj)
            return {"FINISHED"}
        if active_obj is None:
            self.report({"ERROR"}, "No object selected")
            return {"CANCELLED"}
        if not validate_obj(self, active_obj, report=True):
            return {"CANCELLED"}

        _enter_draw_mode(context, active_obj)
        return {"FINISHED"}


# def _view_weights(obj, rv3d):
#     view_dir = rv3d.view_rotation @ Vector((0, 0, -1))
#     view_pos = rv3d.view_matrix.inverted().translation
#     matrix = obj.matrix_world
#     normal_matrix = matrix.to_3x3().inverted().transposed()

#     weights = {}
#     for v in obj.data.vertices:
#         normal = (normal_matrix @ v.normal).normalized()
#         if rv3d.is_perspective:
#             toward_viewer = (view_pos - matrix @ v.co).normalized()
#         else:
#             toward_viewer = -view_dir
#         facing = normal.dot(toward_viewer)
#         # fade past the silhouette so seams land on the true back
#         weights[v.index] = min(max((facing + 0.25) / 0.75, 0.0), 1.0) ** 2
#     return weights


# FREE_FRACTION = 0.5


# def _rank_normalize(weights):
#     # a mostly-convex mesh gives a near-uniform high map, which slows the engine
#     order = sorted(weights, key=weights.get)
#     n = len(order)
#     if n < 2:
#         return dict.fromkeys(weights, 0.0)
#     return {
#         index: max(0.0, (rank / (n - 1) - FREE_FRACTION) / (1 - FREE_FRACTION))
#         for rank, index in enumerate(order)
#     }


# class UVGAMI_OT_seed_restrictions(bpy.types.Operator):
#     bl_idname = "uvgami.seed_restrictions"
#     bl_label = "Seed Restrictions"
#     bl_options = {"UNDO"}

#     mode: bpy.props.EnumProperty(
#         items=[
#             ("VIEW", "From View", ""),
#             ("CREVICES", "Crevices", ""),
#             ("BOTH", "Both", ""),
#         ]
#     )

#     @classmethod
#     def description(cls, context, properties):
#         base = {
#             "VIEW": (
#                 "Restrict the side of the mesh facing the current view"
#                 " so seams are placed on the back"
#             ),
#             "CREVICES": (
#                 "Restrict exposed areas so seams are placed in crevices"
#                 " and hidden pockets"
#             ),
#             "BOTH": (
#                 "Restrict areas that are facing the current view and exposed,"
#                 " so seams are placed on the back and in crevices"
#             ),
#         }[properties.mode]
#         return base + ". Replaces existing restrictions"

#     def execute(self, context):
#         rv3d = context.region_data
#         if self.mode != "CREVICES" and rv3d is None:
#             self.report({"ERROR"}, "Only available in the 3D viewport")
#             return {"CANCELLED"}
#         if context.mode == "EDIT_MESH":
#             bpy.ops.object.mode_set(mode="OBJECT")

#         for obj in context.selected_objects:
#             if not validate_obj(self, obj):
#                 continue

#             if self.mode == "VIEW":
#                 weights = _view_weights(obj, rv3d)
#             elif self.mode == "CREVICES":
#                 weights = _rank_normalize(exposure_weights(obj))
#             else:
#                 view = _view_weights(obj, rv3d)
#                 exposure = exposure_weights(obj)
#                 weights = _rank_normalize({i: view[i] * exposure[i] for i in view})
#             _set_group_weights(obj, weights)

#         active = context.active_object
#         if active is not None and validate_obj(self, active):
#             _enter_draw_mode(context, active)
#         else:
#             context.scene.uvgami.use_weights = True
#         return {"FINISHED"}


def clear_weights(obj):
    vertex_groups = obj.vertex_groups
    if SEAM_RESTRICTIONS_GROUP not in vertex_groups:
        return
    group = vertex_groups[SEAM_RESTRICTIONS_GROUP]
    if obj != bpy.context.active_object or not is_draw_active():
        vertex_groups.remove(group)
        return
    for vertex in obj.data.vertices:
        for membership in vertex.groups:
            if membership.group == group.index:
                membership.weight = 0
                break


class UVGAMI_OT_exit_draw(bpy.types.Operator):
    bl_idname = "uvgami.exit_draw"
    bl_label = "Exit"
    bl_description = "Go back to previous mode"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        return is_draw_active()

    def execute(self, context):
        _exit_draw_mode(context, context.active_object)
        return {"FINISHED"}


class UVGAMI_OT_clear_draw(bpy.types.Operator):
    bl_idname = "uvgami.clear_draw"
    bl_label = "Clear"
    bl_description = "Clear the painted weights"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        return is_draw_active()

    def execute(self, context):
        clear_weights(context.active_object)
        return {"FINISHED"}
