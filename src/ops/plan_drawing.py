import math
from collections import namedtuple

import blf
import bpy
import gpu
import numpy
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Vector

from ..unwrap.progress_bar import draw_bar
from ..utils.custom_icons import custom_icon

AXIS_COLORS = {
    "X": (1.0, 0.23, 0.33),
    "Y": (0.54, 0.83, 0.0),
    "Z": (0.16, 0.56, 0.9),
}

Shape = namedtuple(
    "Shape",
    [
        "kind",
        "positions",
        "indices",
        "color",
        "nudge",
        "line_width",
        "uvs",
        "on_top",
        "normals",
    ],
    defaults=(None, False, None),
)
_shader = None
_line_shader = None
_checker_shader = None
_glow_shader = None

FILL_NUDGE = 1e-3
LINE_NUDGE = 1e-2
LINE_WIDTH = 5.0
PLANE_TRIANGLES = ((0, 1, 2), (0, 2, 3))
PLANE_OUTLINE = ((0, 1), (1, 2), (2, 3), (3, 0))


def _toward_camera(nudge):
    region_data = bpy.context.region_data
    if region_data.is_perspective:
        # view space has the camera at its origin
        return Matrix.Scale(1 - nudge, 4)
    return Matrix.Translation((0, 0, nudge * region_data.view_distance))


# planes no bigger than the bounding box are hidden under a rounded surface
PLANE_MARGIN = 1.2


def plane_corners(symmetry, positions, matrix):
    half_extent = numpy.ptp(positions, axis=0) / 2
    floor = 0.1 * max(half_extent)
    half = Vector(PLANE_MARGIN * max(value, floor) for value in half_extent)
    if symmetry.axis == "X":
        u, v = Vector((0, half.y, 0)), Vector((0, 0, half.z))
    elif symmetry.axis == "Y":
        u, v = Vector((half.x, 0, 0)), Vector((0, 0, half.z))
    else:
        u, v = Vector((half.x, 0, 0)), Vector((0, half.y, 0))
    center = Vector(symmetry.center)
    corners = (center - u - v, center + u - v, center + u + v, center - u + v)
    return [matrix @ corner for corner in corners]


def plane_shapes(symmetry, positions, matrix):
    plane = plane_corners(symmetry, positions, matrix)
    color = AXIS_COLORS[symmetry.axis]
    return [
        Shape("TRIS", plane, PLANE_TRIANGLES, (*color, 0.25), 0.0, None),
        Shape("LINES", plane, PLANE_OUTLINE, (*color, 0.9), 0.0, LINE_WIDTH),
    ]


def _shaders():
    global _shader, _line_shader
    if _shader is None:
        _shader = gpu.shader.from_builtin("UNIFORM_COLOR")
        # polyline sets width in the shader, past the driver's line limit of 1
        _line_shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    return _shader, _line_shader


CHECKER_VERTEX_SOURCE = """
void main() {
    uvInterpolated = uv;
    gl_Position = modelViewProjection * vec4(pos, 1.0);
}
"""
CHECKER_FRAGMENT_SOURCE = """
void main() {
    ivec2 square = ivec2(floor(uvInterpolated * 16.0));
    bool dark = ((square.x + square.y) & 1) == 0;
    fragColor = dark ? vec4(0.0, 0.0, 0.0, 0.6) : vec4(1.0, 1.0, 1.0, 0.4);
}
"""


def _uv_checker_shader():
    global _checker_shader
    if _checker_shader is None:
        interface = gpu.types.GPUStageInterfaceInfo("uvgami_checker_interface")
        interface.smooth("VEC2", "uvInterpolated")
        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant("MAT4", "modelViewProjection")
        info.vertex_in(0, "VEC3", "pos")
        info.vertex_in(1, "VEC2", "uv")
        info.vertex_out(interface)
        info.fragment_out(0, "VEC4", "fragColor")
        info.vertex_source(CHECKER_VERTEX_SOURCE)
        info.fragment_source(CHECKER_FRAGMENT_SOURCE)
        _checker_shader = gpu.shader.create_from_info(info)
    return _checker_shader


GLOW_VERTEX_SOURCE = """
void main() {
    vec4 view = modelView * vec4(pos, 1.0);
    viewPosition = view.xyz;
    viewNormal = mat3(modelView) * normal;
    gl_Position = projection * view;
}
"""
GLOW_FRAGMENT_SOURCE = """
void main() {
    // perspective projections have a zero in their last corner, orthographic ones a one
    vec3 toCamera = projection[3][3] == 0.0 ? normalize(-viewPosition) : vec3(0.0, 0.0, 1.0);
    float facing = abs(dot(normalize(viewNormal), toCamera));
    float rim = pow(1.0 - facing, 2.0);
    fragColor = vec4(color.rgb, mix(color.a, 1.0, rim));
}
"""


def _part_glow_shader():
    global _glow_shader
    if _glow_shader is None:
        interface = gpu.types.GPUStageInterfaceInfo("uvgami_glow_interface")
        interface.smooth("VEC3", "viewPosition")
        interface.smooth("VEC3", "viewNormal")
        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant("MAT4", "modelView")
        info.push_constant("MAT4", "projection")
        info.push_constant("VEC4", "color")
        info.vertex_in(0, "VEC3", "pos")
        info.vertex_in(1, "VEC3", "normal")
        info.vertex_out(interface)
        info.fragment_out(0, "VEC4", "fragColor")
        info.vertex_source(GLOW_VERTEX_SOURCE)
        info.fragment_source(GLOW_FRAGMENT_SOURCE)
        _glow_shader = gpu.shader.create_from_info(info)
    return _glow_shader


def _shape_shader(shape):
    if shape.uvs is not None:
        return _uv_checker_shader()
    if shape.normals is not None:
        return _part_glow_shader()
    shader, line_shader = _shaders()
    return line_shader if shape.kind == "LINES" else shader


def shape_batch(shape):
    # float64 buffers go into the vertex buffer as raw float32 bytes
    attributes = {"pos": numpy.ascontiguousarray(shape.positions, dtype=numpy.float32)}
    if shape.uvs is not None:
        attributes["uv"] = numpy.ascontiguousarray(shape.uvs, dtype=numpy.float32)
    if shape.normals is not None:
        attributes["normal"] = numpy.ascontiguousarray(
            shape.normals, dtype=numpy.float32
        )
    shader = _shape_shader(shape)
    if shape.indices is None:
        return batch_for_shader(shader, shape.kind, attributes)
    return batch_for_shader(shader, shape.kind, attributes, indices=shape.indices)


def draw_batches(items):
    _, line_shader = _shaders()
    gpu.state.blend_set("ALPHA")
    line_shader.bind()
    line_shader.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
    line_shader.uniform_bool("lineSmooth", True)
    view = gpu.matrix.get_model_view_matrix()
    for shape, batch in sorted(items, key=lambda item: item[0].on_top):
        gpu.state.depth_test_set("NONE" if shape.on_top else "LESS_EQUAL")
        shader = _shape_shader(shape)
        shader.bind()
        if shape.uvs is None:
            shader.uniform_float("color", shape.color)
        if shape.kind == "LINES":
            shader.uniform_float("lineWidth", shape.line_width)
        with gpu.matrix.push_pop():
            gpu.matrix.load_matrix(_toward_camera(shape.nudge) @ view)
            if shape.uvs is not None:
                shader.uniform_float(
                    "modelViewProjection",
                    gpu.matrix.get_projection_matrix()
                    @ gpu.matrix.get_model_view_matrix(),
                )
            if shape.normals is not None:
                shader.uniform_float("modelView", gpu.matrix.get_model_view_matrix())
                shader.uniform_float("projection", gpu.matrix.get_projection_matrix())
            batch.draw(shader)
    gpu.state.depth_test_set("NONE")
    gpu.state.blend_set("NONE")


# blender's widget height at a ui scale of 1
WIDGET_UNIT = 20
CORNER_SEGMENTS = 4
FONT = 0
HUD_MIN_WIDTH_UNITS = 12

HudButton = namedtuple(
    "HudButton", "action key text icon dimmed checked", defaults=(False, None)
)
HudLayout = namedtuple(
    "HudLayout",
    "left bottom right top unit padding box_padding box_top lines_top box_bottom"
    " buttons_left buttons_right group_tops",
)


def hud_spacing(context):
    # fractional edges snap to different pixels and leave uneven gaps around the highlight
    unit = round(WIDGET_UNIT * context.preferences.system.ui_scale)
    return unit, round(unit / 2)


def hud_width(context, title, lines, button_groups):
    style = context.preferences.ui_styles[0]
    scale = context.preferences.system.ui_scale
    unit, padding = hud_spacing(context)
    blf.size(FONT, style.panel_title.points * scale)
    title_width = blf.dimensions(FONT, title)[0]
    blf.size(FONT, style.widget.points * scale)
    button_width = (
        2 * padding
        + 2 * unit
        + max(
            blf.dimensions(FONT, button.text)[0] + (button.checked is not None) * unit
            for buttons in button_groups
            for button in buttons
        )
    )
    return math.ceil(
        max(
            HUD_MIN_WIDTH_UNITS * unit,
            title_width + 2 * padding,
            *(4 * padding + blf.dimensions(FONT, line)[0] for line in lines),
            button_width + 2 * padding,
        )
    )


def hud_layout(context, left, width, lines, button_groups):
    unit, padding = hud_spacing(context)
    bottom = padding
    box_padding = round(padding / 4)
    group_tops = []
    group_bottom = bottom + padding + box_padding
    for buttons in reversed(button_groups):
        group_top = group_bottom + len(buttons) * unit
        group_tops.insert(0, group_top)
        group_bottom = group_top + 2 * box_padding + padding / 2
    box_bottom = group_bottom - box_padding
    lines_top = box_bottom + box_padding + len(lines) * unit
    box_top = lines_top + box_padding
    content_top = box_top if lines else group_tops[0] + box_padding
    return HudLayout(
        left=left,
        bottom=bottom,
        right=left + width,
        top=content_top + padding / 2 + unit,
        unit=unit,
        padding=padding,
        box_padding=box_padding,
        box_top=box_top,
        lines_top=lines_top,
        box_bottom=box_bottom,
        buttons_left=left + padding,
        buttons_right=left + width - padding,
        group_tops=group_tops,
    )


def hud_contains(layout, x, y):
    return layout.left <= x <= layout.right and layout.bottom <= y <= layout.top


def hud_button_at(layout, button_groups, x, y):
    if not layout.buttons_left <= x < layout.buttons_right:
        return None
    for buttons, group_top in zip(button_groups, layout.group_tops):
        if group_top - len(buttons) * layout.unit <= y < group_top:
            return buttons[int((group_top - y) / layout.unit)]
    return None


def draw_rounded_box(left, bottom, right, top, radii, color):
    top_right, top_left, bottom_left, bottom_right = radii
    corners = (
        (right - top_right, top - top_right, top_right),
        (left + top_left, top - top_left, top_left),
        (left + bottom_left, bottom + bottom_left, bottom_left),
        (right - bottom_right, bottom + bottom_right, bottom_right),
    )
    outline = [
        (
            x + radius * math.cos(math.pi / 2 * (corner + step / CORNER_SEGMENTS)),
            y + radius * math.sin(math.pi / 2 * (corner + step / CORNER_SEGMENTS)),
        )
        for corner, (x, y, radius) in enumerate(corners)
        for step in range(CORNER_SEGMENTS + 1)
    ]
    center = ((left + right) / 2, (bottom + top) / 2)
    fan = [(0, index, index % len(outline) + 1) for index in range(1, len(outline) + 1)]
    shader, _ = _shaders()
    batch = batch_for_shader(shader, "TRIS", {"pos": [center, *outline]}, indices=fan)
    gpu.state.blend_set("ALPHA")
    shader.bind()
    shader.uniform_float("color", color)
    batch.draw(shader)
    gpu.state.blend_set("NONE")


def _draw_text(x, y, text, color):
    blf.color(FONT, *color)
    blf.position(FONT, x, y, 0)
    blf.draw(FONT, text)


_icon_textures = {}


def _icon_texture(name):
    if name not in _icon_textures:
        preview = custom_icon(name)
        width, height = preview.image_size
        pixels = gpu.types.Buffer(
            "FLOAT", width * height * 4, preview.image_pixels_float
        )
        _icon_textures[name] = gpu.types.GPUTexture(
            (width, height), format="RGBA16F", data=pixels
        )
    return _icon_textures[name]


DIMMED_TEXT_ALPHA = 0.5
ICON_CORNERS = ((0, 0), (1, 0), (1, 1), (0, 1))
ICON_TRIANGLES = ((0, 1, 2), (2, 3, 0))


def _draw_icon(texture, left, bottom, size, alpha):
    shader = gpu.shader.from_builtin("IMAGE_COLOR")
    positions = [(left + size * x, bottom + size * y) for x, y in ICON_CORNERS]
    batch = batch_for_shader(
        shader,
        "TRIS",
        {"pos": positions, "texCoord": ICON_CORNERS},
        indices=ICON_TRIANGLES,
    )
    shader.bind()
    shader.uniform_sampler("image", texture)
    shader.uniform_float("color", (1.0, 1.0, 1.0, alpha))
    gpu.state.blend_set("ALPHA")
    batch.draw(shader)
    gpu.state.blend_set("NONE")


CHECK_MARK_POINTS = ((0.22, 0.5), (0.42, 0.3), (0.78, 0.72))


def _draw_checkbox(colors, left, bottom, size, checked, outline):
    radius = colors.roundness * size / 2
    right, top = left + size, bottom + size
    draw_rounded_box(left, bottom, right, top, (radius,) * 4, colors.outline)
    fill = colors.inner_sel if checked else colors.inner
    inner_radii = (radius - outline,) * 4
    draw_rounded_box(
        left + outline,
        bottom + outline,
        right - outline,
        top - outline,
        inner_radii,
        fill,
    )
    if not checked:
        return
    _, line_shader = _shaders()
    points = [(left + size * x, bottom + size * y, 0) for x, y in CHECK_MARK_POINTS]
    batch = batch_for_shader(line_shader, "LINE_STRIP", {"pos": points})
    gpu.state.blend_set("ALPHA")
    line_shader.bind()
    line_shader.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
    line_shader.uniform_float("lineWidth", 2 * outline)
    line_shader.uniform_float("color", colors.item)
    batch.draw(line_shader)
    gpu.state.blend_set("NONE")


def draw_hud(context, layout, title, lines, button_groups, active_actions, progress):
    preferences = context.preferences
    theme = preferences.themes[0].user_interface
    style = preferences.ui_styles[0]
    scale = preferences.system.ui_scale
    unit, padding = layout.unit, layout.padding
    left, right, top = layout.left, layout.right, layout.top
    outline = preferences.system.pixel_size
    radius = theme.panel_roundness * unit / 2
    draw_rounded_box(
        left - outline,
        layout.bottom - outline,
        right + outline,
        top + outline,
        (radius + outline,) * 4,
        theme.panel_outline,
    )
    draw_rounded_box(left, layout.bottom, right, top, (radius,) * 4, theme.panel_back)

    blf.size(FONT, style.widget.points * scale)
    text_offset = (unit - blf.dimensions(FONT, "X")[1]) / 2
    blf.size(FONT, style.panel_title.points * scale)
    title_color = (*theme.panel_title, 1.0)
    _draw_text(left + padding, top - unit + text_offset, title, title_color)
    blf.size(FONT, style.widget.points * scale)
    box_padding = layout.box_padding
    buttons_left, buttons_right = layout.buttons_left, layout.buttons_right

    def draw_box(box_bottom, box_top):
        box = theme.wcol_box
        box_radius = box.roundness * unit / 2
        draw_rounded_box(
            buttons_left,
            box_bottom,
            buttons_right,
            box_top,
            (box_radius,) * 4,
            box.outline,
        )
        for color in (theme.panel_back, box.inner):
            draw_rounded_box(
                buttons_left + outline,
                box_bottom + outline,
                buttons_right - outline,
                box_top - outline,
                (box_radius - outline,) * 4,
                color,
            )

    if lines:
        draw_box(layout.box_bottom, layout.box_top)
    dimmed_color = (*theme.panel_text, DIMMED_TEXT_ALPHA)
    for index, line in enumerate(lines):
        line_bottom = layout.lines_top - (index + 1) * unit
        _draw_text(
            buttons_left + padding, line_bottom + text_offset, line, dimmed_color
        )

    if progress is not None:
        start = buttons_left + padding
        width = buttons_right - padding - start
        middle = layout.box_bottom + box_padding + unit / 2
        draw_bar(
            (progress, 0, 1 - progress),
            left=start,
            bottom=middle - unit / 8,
            width=width,
            height=unit / 4,
        )

    list_item = theme.wcol_list_item
    highlight_radius = list_item.roundness * unit / 2
    icon_size = 0.8 * unit
    for buttons, group_top in zip(button_groups, layout.group_tops):
        draw_box(group_top - len(buttons) * unit - box_padding, group_top + box_padding)
        for index, button in enumerate(buttons):
            button_top = group_top - index * unit
            button_bottom = button_top - unit
            active = button.action in active_actions
            if active:
                draw_rounded_box(
                    buttons_left + box_padding,
                    button_bottom,
                    buttons_right - box_padding,
                    button_top,
                    (highlight_radius,) * 4,
                    list_item.inner_sel,
                )
            alpha = DIMMED_TEXT_ALPHA if button.dimmed else 1.0
            text_color = (*(list_item.text_sel if active else list_item.text), alpha)
            key_color = text_color if active else (*list_item.text, DIMMED_TEXT_ALPHA)
            _draw_text(
                buttons_left + padding,
                button_bottom + text_offset,
                button.key,
                key_color,
            )
            icon_left = buttons_left + padding + unit
            if button.icon is not None:
                _draw_icon(
                    _icon_texture(button.icon),
                    icon_left,
                    button_bottom + (unit - icon_size) / 2,
                    icon_size,
                    alpha,
                )
            _draw_text(
                icon_left + unit, button_bottom + text_offset, button.text, text_color
            )
            if button.checked is not None:
                size = round(0.7 * unit)
                _draw_checkbox(
                    theme.wcol_option,
                    buttons_right - padding - size,
                    button_bottom + (unit - size) / 2,
                    size,
                    button.checked,
                    outline,
                )
