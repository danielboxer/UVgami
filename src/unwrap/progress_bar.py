import blf
import bpy
import gpu
from gpu_extras.batch import batch_for_shader

IDLE_PROGRESS = (0.0, 0.0, 1.0)
SEGMENT_COLORS = (
    (0.0, 0.0, 0.7355, 1),
    (0.6, 1.0, 0.6, 1),
    (1.0, 0.0, 0.0, 1),
)
FONT = 0
OUTLINE_SHADOW = 6
# gpu is unavailable at import time in background mode
SHADER = None


def _get_shader():
    global SHADER
    if SHADER is None:
        SHADER = gpu.shader.from_builtin("UNIFORM_COLOR")
    return SHADER


def draw_bar(shares, *, left, bottom, width, height):
    shader = _get_shader()
    shader.bind()
    top = bottom + height
    start = left
    for share, color in zip(shares, SEGMENT_COLORS, strict=True):
        end = start + width * share
        batch = batch_for_shader(
            shader,
            "TRIS",
            {"pos": ((start, bottom), (end, bottom), (start, top), (end, top))},
            indices=((0, 1, 2), (2, 1, 3)),
        )
        shader.uniform_float("color", color)
        batch.draw(shader)
        start = end


class ProgressBar:
    def __init__(self):
        self.shares = IDLE_PROGRESS
        self.stage_label = ""
        self.clock = ""
        self._handle = None
        self._space = None
        self.is_active = False

    def draw(self):
        context = bpy.context
        space = context.space_data
        # IMAGE_EDITOR is also the space type of the image viewer and the paint modes
        if space.type == "IMAGE_EDITOR" and space.mode != "UV":
            return
        preferences = context.preferences
        scale = preferences.system.ui_scale
        margin = round(25 * scale)
        width = round(150 * scale)
        height = round(5 * scale)
        draw_bar(
            self.shares,
            left=margin,
            bottom=margin,
            width=width,
            height=height,
        )
        theme = preferences.themes[0]
        space_theme = theme.view_3d if space.type == "VIEW_3D" else theme.image_editor
        blf.size(FONT, preferences.ui_styles[0].widget.points * scale)
        blf.color(FONT, *space_theme.space.text_hi, 1.0)
        blf.enable(FONT, blf.SHADOW)
        blf.shadow(FONT, OUTLINE_SHADOW, 0.0, 0.0, 0.0, 1.0)
        text_bottom = margin + 2 * height
        blf.position(FONT, margin, text_bottom, 0)
        blf.draw(FONT, self.stage_label)
        clock_width = blf.dimensions(FONT, self.clock)[0]
        blf.position(FONT, margin + width - clock_width, text_bottom, 0)
        blf.draw(FONT, self.clock)
        blf.disable(FONT, blf.SHADOW)

    def start(self, *, uv_editor):
        # registering again leaks the old draw handlers
        if self.is_active:
            return
        self.is_active = True
        self._space = bpy.types.SpaceImageEditor if uv_editor else bpy.types.SpaceView3D
        self.shares = IDLE_PROGRESS
        self.stage_label = ""
        self.clock = ""
        self._handle = self._space.draw_handler_add(
            self.draw, (), "WINDOW", "POST_PIXEL"
        )

    def remove(self):
        if self.is_active:
            self.is_active = False
            self._space.draw_handler_remove(self._handle, "WINDOW")


progress_bar = ProgressBar()
