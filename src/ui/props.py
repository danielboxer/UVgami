import multiprocessing
from collections import namedtuple

import bpy

from ..engines import ENGINES, active_engine, installed_engines
from ..engines.optcuts.install import PROXY_MODE_DEFAULT
from ..guides import SEAM_RESTRICTIONS_GROUP
from ..utils.paths import get_addon_id
from ..utils.ui import is_non_default, only_active, setting_group_and_name
from ..utils.uvgami_tools import SUPPORTS_SEGMENTATION_DETAIL

IconAndLabel = namedtuple("IconAndLabel", "icon label")

WEIGHTS_SETTING = "weights"

SETTING_ICONS_AND_LABELS = {
    "priority": IconAndLabel("priority", "Priority"),
    "split_regions": IconAndLabel("regions", "Regions"),
    "import_uvs": IconAndLabel("import-uvs", "Import UVs"),
    WEIGHTS_SETTING: IconAndLabel("seam-restrictions", "Seam Weights"),
    "proxy_mode": IconAndLabel("proxy", "Proxy"),
    "stack_similar": IconAndLabel("LINKED", "Stack Similar"),
    "symmetry": IconAndLabel("symmetry", "Symmetry"),
    "unwrap_timeout": IconAndLabel("TIME", "Timeout"),
    "keep_quads": IconAndLabel("keep-quads", "Keep Quads"),
    "transfer_uvs": IconAndLabel("MOD_DATA_TRANSFER", "Transfer UVs"),
    "material_seams": IconAndLabel("MATERIAL", "Material Seams"),
}


def _setting_entry(props, path, *, supported):
    icon, label = SETTING_ICONS_AND_LABELS[path]
    return icon, label, path, supported and is_non_default(props, path)


PRIORITY_LABELS = {
    "LESS_STRETCH": "Reduce Stretch",
    "BALANCED": "Balanced",
    "FEWER_SEAMS": "Reduce Seams",
}


def _priority_entry(props):
    return (
        SETTING_ICONS_AND_LABELS["priority"].icon,
        PRIORITY_LABELS[props.priority],
        "priority",
        is_non_default(props, "priority"),
    )


def _join_halves_suffix(props):
    return ", Join Halves " + ("On" if props.join_halves else "Off")


def unwrap_settings(props, objects):
    engine = active_engine(props.engine)
    import_uvs_shown = engine.supports_import_uvs and not engine.import_uvs_ignored(
        props
    )
    painted = any(SEAM_RESTRICTIONS_GROUP in obj.vertex_groups for obj in objects)
    segmentation_icon, segmentation_label = SETTING_ICONS_AND_LABELS["split_regions"]
    segmentation_label += " On" if props.split_regions else " Off"
    if SUPPORTS_SEGMENTATION_DETAIL:
        segmentation_label += f", Detail {props.segmentation_detail:.1f}×"
    symmetry_icon, symmetry_label = SETTING_ICONS_AND_LABELS["symmetry"]
    if engine.keeps_plane_vertices_on_u_zero:
        symmetry_label += " On" if props.symmetry else " Off"
        symmetry_label += _join_halves_suffix(props)
    return engine.active_settings(props) + only_active(
        (
            _priority_entry(props),
            (
                segmentation_icon,
                segmentation_label,
                "split_regions",
                engine.supports_regions
                and (
                    is_non_default(props, "split_regions")
                    or is_non_default(props, "segmentation_detail")
                ),
            ),
            _setting_entry(props, "import_uvs", supported=import_uvs_shown),
            (
                *SETTING_ICONS_AND_LABELS[WEIGHTS_SETTING],
                WEIGHTS_SETTING,
                engine.supports_guided and painted,
            ),
            _setting_entry(props, "proxy_mode", supported=engine.supports_proxy),
            _setting_entry(props, "stack_similar", supported=True),
            (
                symmetry_icon,
                symmetry_label,
                "symmetry",
                is_non_default(props, "symmetry")
                or (
                    engine.keeps_plane_vertices_on_u_zero
                    and is_non_default(props, "join_halves")
                ),
            ),
            _setting_entry(props, "unwrap_timeout", supported=True),
            _setting_entry(props, "keep_quads", supported=engine.supports_keep_quads),
            _setting_entry(
                props, "material_seams", supported=engine.supports_material_seams
            ),
            _setting_entry(props, "transfer_uvs", supported=True),
        )
    )


SETTING_VALUES = {
    "unwrap_timeout": lambda props: f"{props.unwrap_timeout} min",
    "proxy_mode": lambda props: props.proxy_mode.capitalize(),
}


def setting_with_value(props, path):
    if path == WEIGHTS_SETTING:
        return f"{SETTING_ICONS_AND_LABELS[path].label}: Painted"
    group, name = setting_group_and_name(props, path)
    label = (
        group.bl_rna.properties[name].name
        if "." in path
        else SETTING_ICONS_AND_LABELS[path].label
    )
    value = getattr(group, name)
    if path in SETTING_VALUES:
        shown = SETTING_VALUES[path](props)
    elif isinstance(value, bool):
        shown = "On" if value else "Off"
    else:
        shown = bpy.types.UILayout.enum_item_name(group, name, value)
    if path == "split_regions" and SUPPORTS_SEGMENTATION_DETAIL:
        shown += f", Detail {props.segmentation_detail:.1f}×"
    if (
        path == "symmetry"
        and active_engine(props.engine).keeps_plane_vertices_on_u_zero
    ):
        shown += _join_halves_suffix(props)
    return f"{label}: {shown}"


def describe_settings(props, settings):
    parts = []
    for _, label, path in settings:
        value = SETTING_VALUES.get(path)
        parts.append(f"{label} {value(props)}" if value else label)
    return ", ".join(parts)


def fix_settings(props):
    return only_active(
        (
            _priority_entry(props),
            _setting_entry(props, "proxy_mode", supported=True),
            _setting_entry(props, "unwrap_timeout", supported=True),
        )
    )


# blender requires a dynamic enum's item strings to stay referenced
_ENGINE_ITEMS = {
    engine.id: (engine.id, engine.label, engine.description, engine.enum_value)
    for engine in ENGINES.values()
}
# blender prints a warning on every redraw when an enum has no items
NO_ENGINE_ITEM = ("NONE", "No engine installed", "", 0)


def _engine_items(self, context):
    installed = installed_engines()
    if not installed:
        return [NO_ENGINE_ITEM]
    return [_ENGINE_ITEMS[engine.id] for engine in installed]


def _engine_get(self):
    stored = self.get("engine", -1)
    installed = installed_engines()
    if any(engine.enum_value == stored for engine in installed):
        return stored
    return installed[0].enum_value if installed else 0


def _engine_set(self, value):
    self["engine"] = value


def _segmentation_detail_get(self):
    if not SUPPORTS_SEGMENTATION_DETAIL:
        return 1.0
    return self.get("segmentation_detail", 1.0)


def _segmentation_detail_set(self, value):
    from ..ops.plan import change_segmentation_detail

    detail = round(value, 1)
    if detail != _segmentation_detail_get(self):
        change_segmentation_detail(self, detail)


UNWRAP_TIMEOUT_DEFAULT_MINUTES = 60


class UVGAMI_PG_properties(bpy.types.PropertyGroup):
    engine: bpy.props.EnumProperty(
        name="Engine",
        description="The unwrapping engine to use",
        items=_engine_items,
        get=_engine_get,
        set=_engine_set,
    )
    priority: bpy.props.EnumProperty(
        name="Priority",
        description="Whether to aim for less stretching or fewer seams",
        items=(
            (
                "LESS_STRETCH",
                "Reduce Stretch",
                "Least stretching, but the most seams and the slowest unwrap",
            ),
            ("BALANCED", "Balanced", "Low stretching with moderate seams"),
            ("FEWER_SEAMS", "Reduce Seams", "Fewest seams, with visible stretching"),
        ),
        default="BALANCED",
    )
    split_regions: bpy.props.BoolProperty(
        name="",
        description="Split each part into regions that are unwrapped separately",
        default=True,
    )
    segmentation_detail: bpy.props.FloatProperty(
        name="Detail",
        description="Each part is split into more regions at higher values",
        min=0.5,
        max=4.0,
        default=1.0,
        precision=1,
        step=10,
        options=set(),
        get=_segmentation_detail_get,
        set=_segmentation_detail_set,
    )
    import_uvs: bpy.props.BoolProperty(
        name="", description="Start from the model's UV map"
    )
    keep_quads: bpy.props.BoolProperty(
        name="",
        description="Keep quads and n-gons in the output",
        default=True,
    )
    material_seams: bpy.props.BoolProperty(
        name="",
        description="Cut seams and split regions where the material changes",
    )
    max_cores: bpy.props.IntProperty(
        name="",
        description="How many meshes to unwrap at the same time",
        default=multiprocessing.cpu_count(),
        max=multiprocessing.cpu_count(),
        min=1,
    )
    unwrap_timeout: bpy.props.IntProperty(
        name="",
        description="Maximum time in minutes for each unwrap. Set to 0 to disable",
        min=0,
        max=120,
        default=UNWRAP_TIMEOUT_DEFAULT_MINUTES,
    )
    area_expand: bpy.props.IntProperty(
        name="",
        description="Grow the selected area by this many face rings",
        min=0,
        max=10,
        default=1,
    )
    stack_similar: bpy.props.BoolProperty(
        name="",
        description="Unwrap repeated pieces once and stack the copies",
    )
    proxy_mode: bpy.props.EnumProperty(
        name="Proxy",
        description=(
            "Unwrap a low poly copy and transfer its seams to the original,"
            " which is much faster on high poly meshes"
        ),
        items=(
            (
                "AUTO",
                "Auto",
                "Use a low poly copy for large organic parts and very large hard surface parts",
            ),
            ("ON", "On", "Use a low poly copy for every part over 5000 triangles"),
            ("OFF", "Off", "Unwrap every part at full resolution"),
        ),
        default=PROXY_MODE_DEFAULT,
    )
    # weight_mode: bpy.props.EnumProperty(
    #     name="Mode",
    #     description="What the painted weights do",
    #     items=(
    #         ("SEAMS", "Avoid Seams", "Keep seams off the painted faces"),
    #         (
    #             "STRETCH",
    #             "Reduce Stretching",
    #             "Prioritize the painted faces to have less stretching"
    #             " relative to the other faces",
    #         ),
    #     ),
    #     default="SEAMS",
    # )
    symmetry: bpy.props.BoolProperty(
        name="Symmetry",
        description="Mirror the UV map on symmetrical meshes",
        default=True,
    )
    # sym_axes: bpy.props.EnumProperty(
    #     name="Axes",
    #     description=(
    #         "The axis of symmetry of the input mesh."
    #         " Hold down Shift to select or deselect multiple axes"
    #     ),
    #     items=(
    #         ("X", "X", "X axis"),
    #         ("Y", "Y", "Y axis"),
    #         ("Z", "Z", "Z axis"),
    #     ),
    #     default={"X"},
    #     options={"ENUM_FLAG"},
    # )
    # sym_overlap: bpy.props.BoolProperty(
    #     name="Overlap",
    #     description=(
    #         "Overlap the two halves in UV space."
    #         " Only for meshes that are perfectly symmetrical"
    #     ),
    #     default=False,
    # )
    join_halves: bpy.props.BoolProperty(
        name="Join Halves",
        description="Join symmetrical halves when possible",
        default=True,
    )
    grid_type: bpy.props.EnumProperty(
        name="Grid Type",
        description="The type of grid material to add",
        items=(
            ("UV", "UV", "Normal UV grid"),
            ("COLOUR", "Colour", "Coloured UV grid"),
        ),
    )
    grid_res: bpy.props.IntProperty(
        name="Resolution",
        description="The resolution of the grid texture in pixels",
        default=1024,
        subtype="PIXEL",
        min=1,
        max=16384,
    )
    auto_grid: bpy.props.BoolProperty(
        name="Auto Grid", description="Automatically add a UV grid after unwrapping"
    )
    margin: bpy.props.FloatProperty(
        name="",
        description="The space between UV islands",
        min=0,
        max=1,
        default=0.001,
        precision=3,
    )
    combine_uvs: bpy.props.BoolProperty(
        name="Combine UVs",
        description="Pack UVs of all selected objects into a single UV map",
    )
    fix_scale: bpy.props.BoolProperty(
        name="Average Islands Scale",
        description="Scale UV islands based on their actual size",
        default=True,
    )
    pack_after_unwrap: bpy.props.BoolProperty(
        name="Pack After Unwrap",
        description="Automatically pack UVs after each unwrap finishes",
        default=True,
    )
    transfer_uvs: bpy.props.BoolProperty(
        name="",
        description=(
            "Transfer the UV map from the output mesh to the original input mesh"
        ),
        default=False,
    )

    # @property
    # def reduce_stretching(self):
    #     return self.use_weights and self.weight_mode == "STRETCH"


for engine in ENGINES.values():
    if engine.property_group is None:
        continue
    UVGAMI_PG_properties.__annotations__[engine.id.lower()] = bpy.props.PointerProperty(
        type=engine.property_group
    )


class UVGAMI_AP_preferences(bpy.types.AddonPreferences):
    bl_idname = get_addon_id()

    autosave: bpy.props.BoolProperty(
        name="Autosave",
        description=("Automatically save the Blender file before unwrapping"),
        default=False,
    )
    show_popup: bpy.props.BoolProperty(
        name="Show Popup",
        description="Show a popup when all meshes are finished unwrapping",
        default=False,
    )

    def draw(self, context):
        layout = self.layout

        box = layout.box()
        row = box.row()
        row.label(text="General", icon="PREFERENCES")

        grid = box.grid_flow(row_major=True, columns=2, even_columns=True)

        row = grid.row()
        row.label(icon="FILE_TICK")
        row.prop(self, "autosave")

        row = grid.row()
        row.label(icon="WINDOW")
        row.prop(self, "show_popup")

        box.separator()

        row = box.row()
        row.operator(
            "uvgami.reset_settings", text="Reset Settings", icon="FILE_REFRESH"
        )

        installable = [
            engine for engine in ENGINES.values() if engine.has_install_controls
        ]
        if not installable:
            return

        box = layout.box()
        row = box.row()
        row.label(text="Engines", icon="TOOL_SETTINGS")

        for engine in installable:
            engine_box = box.box()
            row = engine_box.row()
            row.label(text=engine.label, icon=engine.icon)
            row = engine_box.row()
            row.active = False
            row.label(text=engine.description)
            engine.draw_prefs(engine_box)
