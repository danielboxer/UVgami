import math
from collections import namedtuple

import bpy
import numpy
from bpy_extras.view3d_utils import region_2d_to_origin_3d, region_2d_to_vector_3d
from mathutils.bvhtree import BVHTree

from ..engines import active_engine
from ..engines.optcuts import SURFACE_MODE_LABELS, SURFACE_MODES
from ..guides import SEAM_RESTRICTIONS_GROUP
from ..isolate_modifier import isolate_faces, remove_isolation
from ..no_bpy import SURFACE_MODE_CODES, EngineError
from ..no_bpy.engine_run import INTEGER, new_run_folder
from ..no_bpy.mesh import (
    bounding_box_diagonal,
    face_starts,
    faces_from_arrays,
    lowest_index_part_labels,
    transform_positions,
)
from ..no_bpy.preseed import SegmentRegions, classify_job
from ..no_bpy.segmentation import fully_marked, pair_borders
from ..no_bpy.worker import WorkerError, cached_worker, remove_folder
from ..part_overrides import (
    KEEP_ATTRIBUTE,
    OVERRIDE_ATTRIBUTES,
    SURFACE_MODE_ATTRIBUTE,
    face_values,
    surface_modes,
)
from ..proxy import (
    auto_proxy_triangle_counts,
    part_triangles,
    proxy_trigger_faces,
)
from ..segmentation import (
    NO_SEAMS_MARK_ATTRIBUTE,
    REGION_ATTRIBUTES,
    clear_regions,
    segment_work,
)
from ..symmetry import mesh_mirror_partners, mirror_segmentation, paints_seams
from ..unwrap.job import start_unwrap_symmetry
from ..unwrap.manager import SettingsCopy, manager
from ..utils.mesh import (
    applied_matrix,
    check_exists,
    face_flags,
    loop_uvs,
    mesh_arrays,
    triangle_loops_and_faces,
    validate_obj,
    write_face_flags,
)
from ..utils.paths import get_extension_dir_path
from ..utils.ui import count_label, draw_status_hints, tag_redraw
from ..utils.uvgami_tools import SUPPORTS_REGION_PREVIEW, tools_command
from .plan_drawing import (
    FILL_NUDGE,
    HudButton,
    Shape,
    draw_batches,
    draw_hud,
    hud_button_at,
    hud_contains,
    hud_layout,
    hud_spacing,
    hud_width,
    plane_shapes,
    shape_batch,
)
from .segmentation import (
    RegionEditor,
    RegionGeometry,
    start_loop_preparation,
)

# no yellow, which means selected, and no red, which means No Seams
REGION_COLORS = (
    (0.9, 0.3, 0.6, 0.5),
    (0.2, 0.8, 0.85, 0.5),
    (0.6, 0.4, 0.95, 0.5),
    (0.3, 0.8, 0.3, 0.5),
    (0.95, 0.5, 0.1, 0.5),
    (0.25, 0.45, 0.95, 0.5),
    (0.7, 0.45, 0.25, 0.5),
)
HOVERED_PART_COLOR = (1.0, 0.9, 0.1, 0.35)
ISOLATE_FADE_COLOR = (0.8, 0.8, 0.8, 0.6)
ISOLATE_GLOW_COLOR = (1.0, 0.9, 0.1, 0.08)
HARD_COLOR = (0.0, 0.0, 0.0, 0.85)
NO_SEAMS_COLOR = (1.0, 0.0, 0.0, 0.65)
ORGANIC = SURFACE_MODE_CODES["ORGANIC"]
HARD = SURFACE_MODE_CODES["HARD"]

PlanResult = namedtuple(
    "PlanResult",
    "symmetry segments global_modes proxy_modes arrays geometry part_counts bvh triangles",
)


def plan_run_inputs(obj, engine, props):
    return (
        engine,
        engine.unset_surface_mode(props),
        engine.proxy_surface_mode(props),
        props.proxy_mode,
        engine.splits_regions(props),
        props.material_seams,
        engine.uses_symmetry(props),
        SEAM_RESTRICTIONS_GROUP in obj.vertex_groups,
    )


class PlanTriangles:
    def __init__(self, obj, arrays):
        self.loops, self.faces = triangle_loops_and_faces(obj.data)
        self.positions = transform_positions(
            arrays.positions, numpy.array(obj.matrix_world)
        )
        self.corners = self.positions[arrays.corners[self.loops]]

    def fill(self, faces, color):
        corners = self.corners[faces[self.faces]].reshape(-1, 3)
        return Shape("TRIS", corners, None, color, FILL_NUDGE, None)


RegionReset = namedtuple("RegionReset", "detail attributes")


def region_snapshot(mesh, detail):
    attributes = {}
    for name in REGION_ATTRIBUTES:
        attribute = mesh.attributes.get(name)
        if attribute is not None:
            dtype = numpy.int32 if attribute.data_type == "INT" else bool
            values = numpy.empty(len(attribute.data), dtype=dtype)
            attribute.data.foreach_get("value", values)
            attributes[name] = (attribute.data_type, attribute.domain, values)
    return RegionReset(detail, attributes)


class PlanHistory:
    def __init__(self):
        self.done = []
        self.undone = []
        self.pending_reset = False

    def record(self, state):
        self.done.append(state)
        excess = len(self.done) - bpy.context.preferences.edit.undo_steps
        if excess > 0:
            del self.done[:excess]
        self.undone.clear()

    def reset(self, mesh, detail):
        if not self.pending_reset:
            self.record(region_snapshot(mesh, detail))
            clear_regions(mesh)
            self.pending_reset = True

    def step_reset(self, mesh, props, *, redo):
        source, target = self.done, self.undone
        if redo:
            source, target = target, source
        if not source or not isinstance(source[-1], RegionReset):
            return False
        target.append(region_snapshot(mesh, props.segmentation_detail))
        state = source.pop()
        props["segmentation_detail"] = state.detail
        clear_regions(mesh)
        for name, (data_type, domain, values) in state.attributes.items():
            attribute = mesh.attributes.new(name, data_type, domain)
            attribute.data.foreach_set("value", values)
        return True


class PlanRun:
    def __init__(self, obj, engine, props, *, interactive=False):
        mesh = obj.data
        self.obj = obj
        self.engine = engine
        self.props = props
        self.history = PlanHistory()
        self.isolated_part_when_ready = None
        self.worker = None
        self.global_classify = None
        self.proxy_classify = None
        self.symmetry = None
        self.loop_worker = None
        self.preview_path = None
        self.preview_shapes = None
        self.preview_batches = None
        self.triangles = None
        self.arrays = mesh_arrays(mesh)
        self.symmetry_check = start_unwrap_symmetry(
            engine, props, mesh, painted=paints_seams(obj, engine)
        )
        try:
            prepare_regions = interactive and engine.splits_regions(props)
            self.region_progress = 0.0 if prepare_regions else None
            if prepare_regions and SUPPORTS_REGION_PREVIEW and not props.material_seams:
                self.preview_path = (
                    new_run_folder(get_extension_dir_path() / "segment") / "preview.bin"
                )
            self.worker = self._start_worker(mesh, applied_matrix(obj))
            if prepare_regions:
                self.loop_worker = start_loop_preparation(self.arrays)
            self.global_classify = self._start_global_classify(mesh)
            self.part_counts = part_triangles(mesh)
            self.proxy_classify = self._start_proxy_classify(mesh)
            self.geometry = None
            self.bvh = None
        except (EngineError, OSError):
            self.close()
            raise

    def tasks(self):
        tasks = (
            self.worker,
            self.symmetry_check,
            self.global_classify,
            self.proxy_classify,
        )
        return [task for task in tasks if task is not None]

    def done(self):
        if self.geometry is None and self.engine.splits_regions(self.props):
            self.geometry = RegionGeometry(self.obj.data, self.arrays)
            return False
        if self.bvh is None:
            faces = (
                self.geometry.faces
                if self.geometry is not None
                else faces_from_arrays(self.arrays.corners, self.arrays.totals)
            )
            self.bvh = BVHTree.FromPolygons(self.arrays.positions.tolist(), faces)
        if self.symmetry_check is not None and self.symmetry_check.done():
            self.symmetry = self.symmetry_check.result()
            self.symmetry_check = None
        if all(task.done() for task in self.tasks()):
            return True
        if self.preview_path is None or self.preview_shapes is not None:
            return False
        if self.triangles is None:
            self.triangles = PlanTriangles(self.obj, self.arrays)
        if self.symmetry_check is not None or self.symmetry is not None:
            return False
        if not self.preview_path.is_file():
            return False
        labels = numpy.fromfile(self.preview_path, dtype=INTEGER)
        touching = {}
        for first, second in pair_borders(self.geometry.face_pairs, labels):
            touching.setdefault(first, set()).add(second)
            touching.setdefault(second, set()).add(first)
        self.preview_shapes = [
            self.triangles.fill(faces, color)
            for faces, color in region_fills(labels, touching)
        ]
        return False

    def result(self):
        segments = self._segments(self.symmetry)
        proxy_modes = None
        if self.proxy_classify is not None:
            proxy_modes = self.proxy_classify.result()
        return PlanResult(
            self.symmetry,
            segments,
            self._global_modes(segments),
            proxy_modes,
            self.arrays,
            self.geometry,
            self.part_counts,
            self.bvh,
            self.triangles,
        )

    def start_loop_worker(self, editor):
        editor.start_loop_worker(prepared=self.loop_worker)
        self.loop_worker = None

    def close(self):
        for task in self.tasks():
            task.close()
        if self.loop_worker is not None:
            self.loop_worker.close()
        if self.preview_path is not None:
            remove_folder(self.preview_path.parent)

    def _start_worker(self, mesh, matrix):
        unset_mode = self.engine.unset_surface_mode(self.props)
        if self.engine.splits_regions(self.props):
            return segment_work(
                mesh,
                transform_positions(self.arrays.positions, matrix),
                tools_command(),
                unset_mode,
                fine_cut=True,
                segmentation_detail=self.props.segmentation_detail,
                material_seams=self.props.material_seams,
                preview_path=self.preview_path,
            )
        if not self.engine.supports_hard_surface:
            return None
        return cached_worker(
            classify_job,
            tools_command(),
            get_extension_dir_path() / "segment",
            self.arrays,
            surface_modes(mesh, unset_mode),
        )

    def _start_global_classify(self, mesh):
        if self.engine.unset_surface_mode(self.props) != "AUTO":
            return None
        if not any(face_values(mesh, name).any() for name in OVERRIDE_ATTRIBUTES):
            return None
        return cached_worker(
            classify_job,
            tools_command(),
            get_extension_dir_path() / "segment",
            self.arrays,
            numpy.full(
                len(mesh.polygons), SURFACE_MODE_CODES["AUTO"], dtype=numpy.int64
            ),
        )

    def _start_proxy_classify(self, mesh):
        if not self.engine.classifies_for_proxy_alone(self.props):
            return None
        largest_part = int(self.part_counts.triangle_counts.max())
        if largest_part <= proxy_trigger_faces(self.props):
            return None
        return cached_worker(
            classify_job,
            tools_command(),
            get_extension_dir_path() / "segment",
            self.arrays,
            surface_modes(mesh, self.engine.proxy_surface_mode(self.props)),
        )

    def _segments(self, symmetry):
        if self.worker is None:
            return None
        result = self.worker.result()
        if self.engine.splits_regions(self.props):
            _, segments = mirror_segmentation(
                self.arrays,
                result,
                symmetry,
            )
            return segments
        no_regions = numpy.zeros(len(result), dtype=numpy.int64)
        return SegmentRegions(result, [], 0, no_regions, no_regions, hand_edited=False)

    def _global_modes(self, segments):
        unset_mode = self.engine.unset_surface_mode(self.props)
        if unset_mode != "AUTO":
            return numpy.full(
                len(self.arrays.totals),
                SURFACE_MODE_CODES[unset_mode],
                dtype=numpy.int64,
            )
        if self.global_classify is not None:
            return self.global_classify.result()
        return segments.surface_modes


SurfaceHit = namedtuple("SurfaceHit", "face point")
PlanState = namedtuple("PlanState", "regions overrides marks isolated_part")
PartOverrides = namedtuple("PartOverrides", "surface_mode global_modes keeps_uvs")
SummaryCounts = namedtuple(
    "SummaryCounts",
    "hard_surface_parts organic_parts kept_parts not_mirrored_parts"
    " no_seams_regions proxy_parts hidden_parts",
)
PART_MODE_ITEMS = [
    ("GLOBAL", "Global", "Use the Mode setting above"),
    *(
        (mode, label, description)
        for mode, label, description in SURFACE_MODES
        if mode != "AUTO"
    ),
]
PART_MODE_OF_CODE = {
    0: "GLOBAL",
    **{SURFACE_MODE_CODES[mode]: mode for mode, _, _ in PART_MODE_ITEMS[1:]},
}


def region_fills(labels, touching):
    drawn = numpy.unique(labels[labels > 0]).tolist()
    color_of_label = {}
    for label in sorted(drawn, key=lambda label: -len(touching.get(label, ()))):
        used = [
            color_of_label[other]
            for other in touching.get(label, ())
            if other in color_of_label
        ]
        taken = list(color_of_label.values())
        color_of_label[label] = min(
            range(len(REGION_COLORS)),
            key=lambda color: (used.count(color), taken.count(color)),
        )
    return [(labels == label, REGION_COLORS[color_of_label[label]]) for label in drawn]


CYCLE_HOLD_PIXELS = 4


def _near_cycle(cycled_at, event):
    if cycled_at is None:
        return False
    x, y = cycled_at
    return (event.mouse_x - x) ** 2 + (event.mouse_y - y) ** 2 <= CYCLE_HOLD_PIXELS**2


class PlanSession:
    def __init__(self, obj, engine, props, result, plan_mode):
        mesh = obj.data
        self.obj = obj
        self.engine = engine
        self.props = props
        self.plan_mode = plan_mode
        self.hover_mode = plan_mode
        self.symmetry = result.symmetry
        self.global_modes = result.global_modes
        self.proxy_modes = result.proxy_modes
        self.arrays = result.arrays
        positions, corners, totals = result.arrays
        part_counts = result.part_counts
        self.part_count = len(part_counts.part_labels)
        self.triangles_per_face = totals - 2
        face_labels = part_counts.vertex_labels[corners[face_starts(totals)]]
        self.face_loose_part = numpy.searchsorted(part_counts.part_labels, face_labels)
        self.triangles = result.triangles or PlanTriangles(obj, result.arrays)
        self.triangle_uvs = None
        if mesh.uv_layers.active is not None:
            self.triangle_uvs = loop_uvs(mesh)[self.triangles.loops]
        self.plane_shapes = []
        if self.symmetry is not None:
            self.plane_shapes = plane_shapes(self.symmetry, positions, obj.matrix_world)
        self.static_batches = None

        self.regions = None
        segments = result.segments
        if segments is not None and segments.fine_labels.any():
            partners = {}
            if self.symmetry is not None:
                partners = mesh_mirror_partners(
                    mesh, self.symmetry.center, self.symmetry.axis
                )
            self.regions = RegionEditor(
                obj, segments, partners, geometry=result.geometry
            )
            if partners:
                axis = "XYZ".index(self.symmetry.axis)
                self.regions.sides[:] = numpy.sign(
                    positions[:, axis] - self.symmetry.center[axis]
                )
                self.regions.sides[
                    self.regions.vertex_partners == numpy.arange(len(positions))
                ] = 0
        self.bvh = result.bvh
        self.ray_step = 1e-5 * bounding_box_diagonal(positions)
        self.visible_bvh = None
        self.visible_faces = None
        self.visible = numpy.ones(len(totals), dtype=bool)
        self.isolated_part = None

        self.marks = face_flags(mesh, NO_SEAMS_MARK_ATTRIBUTE)
        self.hovered_region_face = None
        self.hovered_no_seams_region = None
        self.overrides = {name: face_values(mesh, name) for name in OVERRIDE_ATTRIBUTES}
        self.hovered_loose_part = None
        self.parts_under_cursor = []
        self.part_cycled_at = None
        self.fade_fill = None
        self.glow_fills = {}
        self.triangle_normals = None
        self.history = PlanHistory()
        self._modes_changed()

    def _modes_changed(self):
        self.kept = self.overrides[KEEP_ATTRIBUTE] != 0
        overridden = self.overrides[SURFACE_MODE_ATTRIBUTE]
        self.modes = numpy.where(overridden != 0, overridden, self.global_modes)
        self._regions_changed()

    def set_plan_mode(self, plan_mode):
        if self.regions is not None:
            self.regions.anchors.clear()
            self.regions.preview = None
        self.plan_mode = plan_mode
        self.hover_mode = plan_mode
        self._regions_changed()

    def set_hover_mode(self, hover_mode, region):
        self.hover_mode = hover_mode
        self.clear_hover(region)

    def marks_no_seams(self):
        return self.regions is not None and self.engine.uses_no_seams(self.props)

    def _regions_changed(self):
        unwrapped = ~self.kept
        labels = numpy.zeros(len(self.modes), dtype=numpy.int64)
        region_count = 0
        touching = {}
        self.no_seams = numpy.zeros(len(self.modes), dtype=bool)
        if self.regions is not None:
            self.regions.hide_regions(self.kept | ~self.visible)
            labels = numpy.where(unwrapped, self.regions.joined, 0)
            region_count = self.regions.part_count
            touching = self.regions.parts_of_part
        if self.marks_no_seams():
            self.no_seams = fully_marked(labels, self.marks) & (labels > 0)
            labels[self.no_seams] = 0
        outside_regions = unwrapped & ~self.no_seams & (labels == 0)
        labels[outside_regions] = (
            region_count + 1 + self.face_loose_part[outside_regions]
        )
        if self.plan_mode == "PARTS":
            fills = [((self.modes == HARD) & unwrapped, HARD_COLOR)]
        else:
            fills = region_fills(labels, touching)
        if self.plan_mode != "PARTS":
            fills.append((self.no_seams, NO_SEAMS_COLOR))
        fills = [(faces & self.visible, color) for faces, color in fills]
        self.fill_shapes = [
            self.triangles.fill(faces, color) for faces, color in fills if faces.any()
        ]
        kept_triangles = (self.kept & self.visible)[self.triangles.faces]
        if self.triangle_uvs is not None and kept_triangles.any():
            self.fill_shapes.append(
                Shape(
                    "TRIS",
                    self.triangles.corners[kept_triangles].reshape(-1, 3),
                    None,
                    None,
                    FILL_NUDGE,
                    None,
                    uvs=self.triangle_uvs[kept_triangles].reshape(-1, 2),
                )
            )
        self.fill_batches = None
        self.region_hover_batches = {}
        self.summary_counts = self._summary_counts()
        self.lines = self._lines(self.summary_counts)

    def _summary_counts(self):
        def part_count(faces):
            return len(numpy.unique(self.face_loose_part[faces]))

        not_mirrored_parts = 0
        if self.symmetry is not None:
            not_mirrored_parts = part_count(~self.symmetry.symmetric_faces)
        no_seams_regions = 0
        if self.no_seams.any():
            no_seams_regions = len(numpy.unique(self.regions.joined[self.no_seams]))
        proxy_parts = 0
        if self.engine.uses_proxy(self.props):
            pieces = self._unwrap_pieces()
            # No Seams regions are never proxied, see parts_without_no_seams
            triangle_counts = numpy.bincount(
                pieces, weights=self.triangles_per_face * ~self.no_seams
            ).astype(numpy.int64)
            if self.props.proxy_mode == "AUTO":
                modes = self.modes if self.proxy_modes is None else self.proxy_modes
                proxy_modes = numpy.where(self.kept, ORGANIC, modes)
                triangle_counts = auto_proxy_triangle_counts(
                    triangle_counts,
                    pieces,
                    proxy_modes,
                    self.engine.auto_proxy_hard_surface_faces,
                )
            trigger = proxy_trigger_faces(self.props)
            proxy_parts = int((triangle_counts > trigger).sum())
        return SummaryCounts(
            hard_surface_parts=part_count(~self.kept & (self.modes == HARD)),
            organic_parts=part_count(~self.kept & (self.modes == ORGANIC)),
            kept_parts=part_count(self.kept),
            not_mirrored_parts=not_mirrored_parts,
            no_seams_regions=no_seams_regions,
            proxy_parts=proxy_parts,
            hidden_parts=0 if self.visible.all() else self.part_count - 1,
        )

    def _lines(self, counts):
        lines = []
        if self.engine.unset_surface_mode(self.props) == "AUTO":
            if counts.hard_surface_parts:
                lines.append(
                    count_label(counts.hard_surface_parts, "hard surface part")
                )
            if counts.organic_parts:
                lines.append(count_label(counts.organic_parts, "organic part"))
        if counts.kept_parts:
            verb = "keeps" if counts.kept_parts == 1 else "keep"
            lines.append(f"{count_label(counts.kept_parts, 'part')} {verb} UVs")

        if self.symmetry is not None:
            if self.symmetry.kind == "WHOLE":
                lines.append(f"Mostly symmetrical on {self.symmetry.axis}")
            if counts.not_mirrored_parts:
                not_mirrored = count_label(counts.not_mirrored_parts, "part")
                lines.append(f"{not_mirrored} not mirrored")
        elif self.engine.uses_symmetry(self.props):
            lines.append("Not symmetrical")

        if counts.no_seams_regions:
            lines.append(count_label(counts.no_seams_regions, "No Seams region"))
        if counts.proxy_parts:
            lines.append(count_label(counts.proxy_parts, "proxy part"))
        if counts.hidden_parts:
            lines.append(f"{count_label(counts.hidden_parts, 'part')} hidden")
        return lines

    def _unwrap_pieces(self):
        if self.regions is None:
            return self.face_loose_part
        labels = numpy.where(self.kept, 0, self.regions.joined)
        face_pairs = self.regions.face_pairs
        first, second = labels[face_pairs.first], labels[face_pairs.second]
        # split_on_borders cuts only edges between two segmented regions
        attached = (first == second) | (first == 0) | (second == 0)
        pairs = numpy.stack([face_pairs.first, face_pairs.second], axis=1)[attached]
        _, pieces = numpy.unique(
            lowest_index_part_labels(len(labels), pairs), return_inverse=True
        )
        return pieces

    def set_props(self, props):
        self.props = props
        self.summary_counts = self._summary_counts()
        self.lines = self._lines(self.summary_counts)

    def _ray_under(self, region, event):
        x, y = event.mouse_region_x, event.mouse_region_y
        if not (0 <= x < region.width and 0 <= y < region.height):
            return None
        view = region.data
        to_local = self.obj.matrix_world.inverted()
        origin = to_local @ region_2d_to_origin_3d(region, view, (x, y))
        direction = to_local.to_3x3() @ region_2d_to_vector_3d(region, view, (x, y))
        return origin, direction.normalized()

    def _ray_cast(self, origin, direction):
        if self.visible_bvh is None:
            location, _, face, _ = self.bvh.ray_cast(origin, direction)
        else:
            location, _, face, _ = self.visible_bvh.ray_cast(origin, direction)
        if face is not None and self.visible_faces is not None:
            face = int(self.visible_faces[face])
        return location, face

    def _hit_under(self, region, event):
        ray = self._ray_under(region, event)
        if ray is None:
            return None
        location, face = self._ray_cast(*ray)
        if face is None:
            return None
        return SurfaceHit(face, numpy.array(location))

    def parts_along_ray(self, origin, direction):
        parts = []
        while True:
            location, face = self._ray_cast(origin, direction)
            if face is None:
                return parts
            part = int(self.face_loose_part[face])
            if part not in parts:
                parts.append(part)
            origin = location + direction * self.ray_step

    def _hovered_region_hit(self, region, event):
        hit = self._hit_under(region, event)
        if hit is None or self.regions is None or not self.regions.edits_face(hit.face):
            self.hovered_region_face = None
            return None
        self.hovered_region_face = hit.face
        return hit

    def hover_regions(self, region, event):
        if self.regions is None:
            return False
        if _near_cycle(self.regions.cycled_at, event):
            return False
        hit = self._hovered_region_hit(region, event)
        if self.plan_mode == "DRAW":
            self.regions.hover_draw(region, hit)
            return True
        return self.regions.hover(region, hit)

    def hover_no_seams(self, region, event):
        hovered_before = self.hovered_no_seams_region
        hit = self._hovered_region_hit(region, event)
        self.hovered_no_seams_region = (
            None if hit is None else int(self.regions.joined[hit.face])
        )
        return self.hovered_no_seams_region != hovered_before

    def hover_part(self, region, event):
        if _near_cycle(self.part_cycled_at, event):
            return False
        self.part_cycled_at = None
        hovered_before = self.hovered_loose_part
        ray = self._ray_under(region, event)
        parts = [] if ray is None else self.parts_along_ray(*ray)
        self.parts_under_cursor = parts
        self.hovered_loose_part = parts[0] if parts else None
        return self.hovered_loose_part != hovered_before

    def cycle_hovered_part(self, event):
        parts = self.parts_under_cursor
        index = parts.index(self.hovered_loose_part)
        self.hovered_loose_part = parts[(index + 1) % len(parts)]
        self.part_cycled_at = event.mouse_x, event.mouse_y

    def isolate_part(self, part):
        self.history.record(self._state())
        self.set_isolated_part(part)

    def clear_hover(self, region):
        self.hovered_region_face = None
        self.hovered_no_seams_region = None
        self.hovered_loose_part = None
        self.parts_under_cursor = []
        self.part_cycled_at = None
        if self.regions is not None:
            self.regions.hover(region, None)

    def click(self):
        if self.regions is None:
            return False
        if self.plan_mode == "DRAW":
            stroke = self.regions.preview
            if stroke is None:
                return False
            if not stroke.finished:
                self.regions.anchors.append(stroke)
                self.regions.preview = None
                return True
        elif not self.regions.has_hover():
            return False
        self.history.record(self._state())
        joined_before = self.regions.joined
        no_seams_before = self.no_seams
        if self.plan_mode == "DRAW":
            self.regions.connect_borders(stroke.edges)
        else:
            self.regions.click()
        self._unmark_split_pieces(joined_before, no_seams_before)
        self._regions_changed()
        return True

    def _unmark_split_pieces(self, joined_before, no_seams_before):
        marks = self.marks.copy()
        joined = self.regions.joined
        for label in numpy.unique(joined_before[no_seams_before]).tolist():
            faces = joined_before == label
            pieces, counts = numpy.unique(joined[faces], return_counts=True)
            marks[faces & (joined != pieces[counts.argmax()])] = False
        if (marks != self.marks).any():
            self.marks = marks
            write_face_flags(self.obj.data, NO_SEAMS_MARK_ATTRIBUTE, marks)

    def toggle_no_seams(self, face):
        joined = self.regions.joined
        faces = joined == joined[face]
        partners = self.regions.face_partners[faces]
        mirrored = numpy.unique(joined[partners[partners >= 0]])
        faces |= numpy.isin(joined, mirrored[mirrored > 0])
        marking = not self.no_seams[face]
        self.history.record(self._state())
        self.marks = self.marks.copy()
        self.marks[faces] = marking
        write_face_flags(self.obj.data, NO_SEAMS_MARK_ATTRIBUTE, self.marks)
        if marking:
            self.regions.write()
        self._regions_changed()

    def isolated_part_overrides(self):
        faces = self.face_loose_part == self.isolated_part
        face = int(numpy.flatnonzero(faces)[0])
        global_codes = numpy.unique(self.global_modes[faces])
        return PartOverrides(
            PART_MODE_OF_CODE[int(self.overrides[SURFACE_MODE_ATTRIBUTE][face])],
            [PART_MODE_OF_CODE[int(code)] for code in global_codes],
            bool(self.overrides[KEEP_ATTRIBUTE][face]),
        )

    def write_isolated_part_override(self, name, value):
        self.history.record(self._state())
        values = self.overrides[name].copy()
        values[self.face_loose_part == self.isolated_part] = value
        self.overrides = {**self.overrides, name: values}
        self._write_overrides()
        self._modes_changed()

    def _write_overrides(self):
        attributes = self.obj.data.attributes
        for name, values in self.overrides.items():
            attribute = attributes.get(name)
            if attribute is None:
                if not values.any():
                    continue
                attribute = attributes.new(name, OVERRIDE_ATTRIBUTES[name], "FACE")
            attribute.data.foreach_set("value", values)

    def _write_isolated_part(self, part):
        self.isolated_part = part
        if part is None or self.part_count == 1:
            remove_isolation(self.obj)
            self.visible = numpy.ones(len(self.face_loose_part), dtype=bool)
            self.visible_faces = None
            self.visible_bvh = None
            return
        self.visible = self.face_loose_part == part
        isolate_faces(self.obj, ~self.visible)
        self.visible_faces = numpy.flatnonzero(self.visible)
        polygons = faces_from_arrays(self.arrays.corners, self.arrays.totals)
        self.visible_bvh = BVHTree.FromPolygons(
            self.arrays.positions.tolist(),
            [polygons[face] for face in self.visible_faces.tolist()],
        )

    def set_isolated_part(self, part):
        self._write_isolated_part(part)
        self._regions_changed()

    def show_all_parts(self):
        if self.isolated_part is None:
            return
        self.history.record(self._state())
        self.set_isolated_part(None)

    def _state(self):
        regions = None if self.regions is None else self.regions.state()
        return PlanState(regions, self.overrides, self.marks, self.isolated_part)

    def undo(self):
        return self._step(self.history.done, self.history.undone)

    def redo(self):
        return self._step(self.history.undone, self.history.done)

    def _step(self, source, target):
        if not source:
            return False
        target.append(self._state())
        self.restore(source.pop())
        return True

    def restore(self, state):
        if self.regions is not None:
            self.regions.restore(state.regions)
        self.overrides = state.overrides
        self._write_overrides()
        self.marks = state.marks
        write_face_flags(self.obj.data, NO_SEAMS_MARK_ATTRIBUTE, self.marks)
        if state.isolated_part != self.isolated_part:
            self._write_isolated_part(state.isolated_part)
        self._modes_changed()

    def _fade_fill(self, part):
        if self.fade_fill is None or self.fade_fill[0] != part:
            shape = self.triangles.fill(
                self.face_loose_part != part, ISOLATE_FADE_COLOR
            )
            self.fade_fill = (part, (shape, shape_batch(shape)))
        return self.fade_fill[1]

    def _glow_fill(self, part):
        if part in self.glow_fills:
            return self.glow_fills[part]
        if self.triangle_normals is None:
            mesh = self.obj.data
            normals = numpy.empty((len(mesh.loops), 3), dtype=numpy.float32)
            mesh.corner_normals.foreach_get("vector", normals.ravel())
            to_world = numpy.array(self.obj.matrix_world.to_3x3().inverted())
            self.triangle_normals = (normals @ to_world)[self.triangles.loops]
        faces = (self.face_loose_part == part)[self.triangles.faces]
        shape = Shape(
            "TRIS",
            self.triangles.corners[faces].reshape(-1, 3),
            None,
            ISOLATE_GLOW_COLOR,
            FILL_NUDGE,
            None,
            on_top=True,
            normals=self.triangle_normals[faces].reshape(-1, 3),
        )
        self.glow_fills[part] = (shape, shape_batch(shape))
        return self.glow_fills[part]

    def draw_items(self):
        if self.fill_batches is None:
            self.fill_batches = [
                (shape, shape_batch(shape)) for shape in self.fill_shapes
            ]
        items = list(self.fill_batches)
        part = self.hovered_loose_part
        if part is not None:
            if self.isolated_part is None and self.part_count > 1:
                items.append(self._fade_fill(part))
            items.append(self._glow_fill(part))
        region = self.hovered_no_seams_region
        if region is not None:
            if region not in self.region_hover_batches:
                faces = self.regions.joined == region
                shape = self.triangles.fill(faces, HOVERED_PART_COLOR)
                self.region_hover_batches[region] = (shape, shape_batch(shape))
            items.append(self.region_hover_batches[region])
        if self.regions is not None and self.hover_mode in ("REGIONS", "DRAW"):
            items.extend(self.regions.draw_items())
        elif self.regions is not None and self.hover_mode == "NO_SEAMS":
            items.extend(self.regions.on_border_items())
        if self.static_batches is None:
            self.static_batches = [
                (shape, shape_batch(shape)) for shape in self.plane_shapes
            ]
        items.extend(self.static_batches)
        return items


PLAN_MODES = (
    ("REGIONS", "Pick Regions", "regions", "R"),
    ("DRAW", "Draw Regions", "draw-regions", "D"),
    ("NO_SEAMS", "Mark No Seams", "no-seams", "N"),
    ("PARTS", "Edit Parts", "edit-parts", "E"),
)
HUD_TITLE = "Plan"

_run = None
_session = None
_mode = "REGIONS"
_draw_handler = None
_hud_handler = None
_status_workspaces = set()


def change_segmentation_detail(props, detail):
    planned = _session or _run
    if planned is not None:
        planned.history.reset(planned.obj.data, props.segmentation_detail)
    else:
        for obj in bpy.context.selected_editable_objects:
            if obj.type == "MESH" and obj.data.is_editable:
                clear_regions(obj.data)
    props["segmentation_detail"] = detail


def _draw():
    if _session is not None:
        draw_batches(_session.draw_items())
    elif _run is not None and _mode in ("REGIONS", "DRAW") and _run.preview_shapes:
        if _run.preview_batches is None:
            _run.preview_batches = [
                (shape, shape_batch(shape)) for shape in _run.preview_shapes
            ]
        draw_batches(_run.preview_batches)


def _plan_modes():
    planned = _run if _session is None else _session
    if planned.engine.uses_no_seams(planned.props):
        return PLAN_MODES
    return tuple(mode for mode in PLAN_MODES if mode[0] != "NO_SEAMS")


def _hud_buttons():
    return [
        HudButton(mode, key, label, icon) for mode, label, icon, key in _plan_modes()
    ]


def _status_hints():
    switch = (
        "Switch Mode",
        [f"EVENT_{key}" for _, _, _, key in _plan_modes()],
    )
    if _session is None:
        return [switch, ("Cancel", ["EVENT_ESC"])]
    regions = _session.regions
    if _mode == "DRAW" and regions is not None and regions.anchors:
        return [
            ("Draw Region", ["MOUSE_LMB"]),
            ("Cancel Draw", ["MOUSE_RMB", "EVENT_ESC"]),
            ("Remove Point", ["EVENT_CTRL", "EVENT_Z"]),
            switch,
            ("Reset Regions", ["EVENT_ALT", "EVENT_R"]),
        ]
    hints = []
    if _mode == "PARTS":
        hints.append(("Part Settings", ["MOUSE_LMB"]))
        hints.append(("Cycle Parts", ["EVENT_SHIFT", "MOUSE_LMB"]))
        if _session.isolated_part is not None:
            hints.append(("Show All Parts", ["EVENT_E"]))
    elif _mode == "NO_SEAMS":
        hints.append(("Mark No Seams", ["MOUSE_LMB"]))
    elif _mode == "DRAW":
        hints.append(("Draw Region", ["MOUSE_LMB"]))
        hints.append(("Cancel Draw", ["MOUSE_RMB"]))
    elif regions is not None:
        hints.append(("Pick Region", ["MOUSE_LMB"]))
        hints.append(("Cycle Borders", ["EVENT_SHIFT", "MOUSE_LMB"]))
        if _session.marks_no_seams():
            hints.append(("Mark No Seams", ["EVENT_CTRL", "MOUSE_LMB"]))
    return [
        *hints,
        switch,
        ("Undo", ["EVENT_CTRL", "EVENT_Z"]),
        ("Redo", ["EVENT_CTRL", "EVENT_SHIFT", "EVENT_Z"]),
        ("Reset Regions", ["EVENT_ALT", "EVENT_R"]),
        ("Finish", ["EVENT_ESC"]),
    ]


def _draw_status(header, context):
    draw_status_hints(header.layout, _status_hints(), context)


def _show_status(context):
    context.workspace.status_text_set(_draw_status)
    _status_workspaces.add(context.workspace)


def _hud_lines():
    if _session is not None:
        return _session.lines
    if _run.engine.splits_regions(_run.props):
        if _mode in ("REGIONS", "DRAW") and _run.preview_shapes:
            return ["Preparing region editing", ""]
        return ["Loading regions", ""]
    return ["Loading"]


def _plan_hud_layout(context, region):
    lines, button_groups = _hud_lines(), [_hud_buttons()]
    width = hud_width(context, HUD_TITLE, lines, button_groups)
    return hud_layout(context, (region.width - width) // 2, width, lines, button_groups)


PART_HUD_TITLE = "Part Settings"


def _part_hud_groups(session):
    overrides = session.isolated_part_overrides()
    button_groups = []
    if overrides.keeps_uvs or session.triangle_uvs is not None:
        keep = HudButton(
            "KEEP_UVS",
            "",
            "Keep Original UVs",
            "keep-original-uvs",
            checked=overrides.keeps_uvs,
        )
        button_groups.append([keep])
    if session.engine.supports_hard_surface:
        labels = {mode: label for mode, label, _ in PART_MODE_ITEMS}
        if len(overrides.global_modes) == 1:
            labels["GLOBAL"] += f" ({SURFACE_MODE_LABELS[overrides.global_modes[0]]})"
        modes = [
            HudButton(mode, "", labels[mode], None, dimmed=overrides.keeps_uvs)
            for mode, _, _ in PART_MODE_ITEMS
        ]
        button_groups.append(modes)
    # priority = parts.column(align=True)
    # priority.label(icon="SOLO_OFF", text="Priority")
    # priority.row(align=True).prop(overrides, "priority", expand=True)
    # row = parts.row()
    # # the scale is applied after Average Islands Scale
    # row.active = props.fix_scale
    # row.label(icon="FULLSCREEN_ENTER", text="UV Scale")
    # row.prop(overrides, "uv_scale", text="")
    return button_groups


def _part_hud_shown():
    return (
        _session is not None and _mode == "PARTS" and _session.isolated_part is not None
    )


def _part_hud_layout(context, button_groups):
    _, padding = hud_spacing(context)
    width = hud_width(context, PART_HUD_TITLE, [], button_groups)
    return hud_layout(context, padding, width, [], button_groups)


def _draw_hud():
    context = bpy.context
    if _session is not None and _session.regions is not None and _mode == "DRAW":
        _session.regions.draw_stroke_markers(context)
    progress = _run.region_progress if _run is not None else None
    layout = _plan_hud_layout(context, context.region)
    groups = [_hud_buttons()]
    draw_hud(context, layout, HUD_TITLE, _hud_lines(), groups, {_mode}, progress)
    if not _part_hud_shown():
        return
    groups = _part_hud_groups(_session)
    if not groups:
        return
    active = {_session.isolated_part_overrides().surface_mode}
    layout = _part_hud_layout(context, groups)
    draw_hud(context, layout, PART_HUD_TITLE, [], groups, active, None)


def _close_plan():
    global _run, _session
    if _run is not None:
        _run.close()
        _run = None
    if _session is not None and _session.regions is not None:
        worker = _session.regions.loop_worker
        if worker is not None:
            worker.close()
    _session = None


def stop_plan():
    global _draw_handler, _hud_handler
    if _session is not None and check_exists(_session.obj):
        remove_isolation(_session.obj)
    _close_plan()
    # blender calls the status callback until it is cleared, and it raises once plan is closed
    for workspace in _status_workspaces:
        workspace.status_text_set(None)
    _status_workspaces.clear()
    if _draw_handler is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_draw_handler, "WINDOW")
        bpy.types.SpaceView3D.draw_handler_remove(_hud_handler, "WINDOW")
        _draw_handler = None
        _hud_handler = None
    tag_redraw()


def show_all_parts():
    if _session is not None:
        _session.set_isolated_part(None)


@bpy.app.handlers.persistent
def remove_isolation_before_save(*args):
    if _session is not None:
        # files saved with the isolate modifier open with parts missing
        remove_isolation(_session.obj)


@bpy.app.handlers.persistent
def restore_isolation_after_save(*args):
    if _session is not None and not _session.visible.all():
        isolate_faces(_session.obj, ~_session.visible)


def _set_part_override(session, action):
    if action == "KEEP_UVS":
        keeps_uvs = session.isolated_part_overrides().keeps_uvs
        session.write_isolated_part_override(KEEP_ATTRIBUTE, int(not keeps_uvs))
        return
    code = 0 if action == "GLOBAL" else SURFACE_MODE_CODES[action]
    session.write_isolated_part_override(SURFACE_MODE_ATTRIBUTE, code)


TIMER_SECONDS = 0.1
# blender's viewport shows a 72 mm sensor width, so a 36 mm fit fills about half of it
FRAME_SENSOR_WIDTH = 36


class UVGAMI_OT_plan(bpy.types.Operator):
    bl_idname = "uvgami.plan"
    bl_label = "Plan"
    bl_description = (
        "Preview how the mesh will be split and change it before unwrapping"
    )
    bl_options = {"REGISTER", "UNDO"}

    dragging_setting = False
    draw_press = None
    show_all_press = None
    view_before_isolate = None

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return (
            _run is None
            and _session is None
            and not manager.is_active
            and context.mode in ("OBJECT", "EDIT_MESH")
            and obj is not None
            and obj.type == "MESH"
        )

    def invoke(self, context, event):
        obj = context.active_object
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        if not validate_obj(self, obj, report=True):
            return {"CANCELLED"}
        if context.area is None or context.area.type != "VIEW_3D":
            self.report({"ERROR"}, "Run Plan from the 3D Viewport")
            return {"CANCELLED"}
        self.obj = obj
        try:
            self._start_run(context)
        except EngineError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.timer = context.window_manager.event_timer_add(
            TIMER_SECONDS, window=context.window
        )
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def _start_run(self, context):
        global _run, _mode, _draw_handler, _hud_handler
        props = context.scene.uvgami
        engine = active_engine(props.engine)
        self.run_inputs = plan_run_inputs(self.obj, engine, props)
        _run = PlanRun(self.obj, engine, SettingsCopy(props), interactive=True)
        if _mode not in {mode for mode, _, _, _ in _plan_modes()}:
            _mode = "REGIONS"
        if _draw_handler is None:
            _draw_handler = bpy.types.SpaceView3D.draw_handler_add(
                _draw, (), "WINDOW", "POST_VIEW"
            )
            _hud_handler = bpy.types.SpaceView3D.draw_handler_add(
                _draw_hud, (), "WINDOW", "POST_PIXEL"
            )
        _show_status(context)
        tag_redraw()

    def _restart_run(self, context, *, history=None):
        if _session is not None:
            isolated_part = _session.isolated_part
            remove_isolation(self.obj)
        else:
            isolated_part = _run.isolated_part_when_ready
        _close_plan()
        try:
            self._start_run(context)
            _run.isolated_part_when_ready = isolated_part
            if history is not None:
                history.pending_reset = False
                _run.history = history
        except EngineError as error:
            self.report({"ERROR"}, str(error))
            return self._end(context, {"CANCELLED"})
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if not check_exists(self.obj) or context.mode != "OBJECT":
            return self._end(context, {"CANCELLED"})
        if _run is None and _session is None:
            return self._end(context, {"FINISHED"})
        props = context.scene.uvgami
        history = (_session or _run).history
        editor = _session.regions if _session is not None else None
        draw_press = self.draw_press
        show_all_press = self.show_all_press
        if event.type == "LEFTMOUSE":
            self.draw_press = None
            self.show_all_press = None
        if editor is not None and _mode == "DRAW" and event.value == "PRESS":
            if event.type in ("ESC", "RIGHTMOUSE") and (
                editor.anchors or event.type == "RIGHTMOUSE"
            ):
                self.draw_press = None
                editor.anchors.clear()
                editor.preview = None
                _show_status(context)
                tag_redraw()
                return {"RUNNING_MODAL"}
            if editor.anchors and event.type == "Z" and (event.ctrl or event.oskey):
                if not event.shift:
                    self.draw_press = None
                    editor.anchors.pop()
                    editor.preview = None
                    _show_status(context)
                    tag_redraw()
                return {"RUNNING_MODAL"}
        # blender's undo frees the mesh the session reads, including while regions load
        if event.type == "Z" and event.value == "PRESS" and (event.ctrl or event.oskey):
            if history.step_reset(self.obj.data, props, redo=event.shift):
                return self._restart_run(context, history=history)
            if _session is not None:
                if _session.redo() if event.shift else _session.undo():
                    tag_redraw()
            return {"RUNNING_MODAL"}
        # blender sends timers during a slider drag and a mouse move on release
        if event.type != "TIMER":
            self.dragging_setting = event.type == "LEFTMOUSE" and event.value == "PRESS"
        if history.pending_reset:
            if self.dragging_setting:
                return {"PASS_THROUGH"}
            return self._restart_run(context, history=history)
        if event.type == "TIMER":
            engine = active_engine(props.engine)
            if plan_run_inputs(self.obj, engine, props) != self.run_inputs:
                return self._restart_run(context)
            if _session is not None and _session.props.proxy_mode != props.proxy_mode:
                _session.set_props(SettingsCopy(props))
                tag_redraw()
            if not self._poll_run(context, event):
                return self._end(context, {"CANCELLED"})
            return {"PASS_THROUGH"}
        if event.type in ("ESC", "RET") and event.value == "PRESS":
            return self._end(context, {"FINISHED"})
        resets_regions = event.type == "R" and event.alt and event.value == "PRESS"
        keyed_modes = {key: mode for mode, _, _, key in _plan_modes()}
        if event.type in keyed_modes and event.value == "PRESS" and not event.alt:
            return self._switch_mode(context, event, keyed_modes[event.type])
        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            window = next(r for r in context.area.regions if r.type == "WINDOW")
            x, y = event.mouse_x - window.x, event.mouse_y - window.y
            layout = _plan_hud_layout(context, window)
            if hud_contains(layout, x, y):
                button = hud_button_at(layout, [_hud_buttons()], x, y)
                if button is None:
                    return {"RUNNING_MODAL"}
                return self._switch_mode(context, event, button.action)
            part_groups = _part_hud_groups(_session) if _part_hud_shown() else []
            if part_groups:
                layout = _part_hud_layout(context, part_groups)
            if part_groups and hud_contains(layout, x, y):
                button = hud_button_at(layout, part_groups, x, y)
                if button is not None:
                    _set_part_override(_session, button.action)
                    tag_redraw()
                return {"RUNNING_MODAL"}
        session = _session
        # blender's Alt+R clears the object's rotation
        if session is None and resets_regions:
            return {"RUNNING_MODAL"}
        if session is None:
            return {"PASS_THROUGH"}
        if resets_regions:
            history.reset(self.obj.data, props.segmentation_detail)
            return self._restart_run(context, history=history)
        # blender's viewport region spans the whole area under an overlapping sidebar
        over_side_region = any(
            region.type != "WINDOW"
            and region.x <= event.mouse_x < region.x + region.width
            and region.y <= event.mouse_y < region.y + region.height
            for region in context.area.regions
        )
        if over_side_region:
            return {"PASS_THROUGH"}
        if event.type == "MOUSEMOVE":
            self._hover(context, event, ctrl_held=event.ctrl)
            return {"PASS_THROUGH"}
        if event.type in ("LEFT_CTRL", "RIGHT_CTRL") and event.value in (
            "PRESS",
            "RELEASE",
        ):
            self._hover(context, event, ctrl_held=event.value == "PRESS")
            return {"PASS_THROUGH"}
        if event.type != "LEFTMOUSE":
            return {"PASS_THROUGH"}
        if event.value == "RELEASE" and show_all_press is not None:
            distance = math.dist(show_all_press, (event.mouse_x, event.mouse_y))
            if distance <= context.preferences.inputs.drag_threshold_mouse:
                self._show_all_parts(context)
                self._hover(context, event, ctrl_held=event.ctrl)
                _show_status(context)
                tag_redraw()
            return {"RUNNING_MODAL"}
        if event.value == "RELEASE" and draw_press is not None:
            if _mode != "DRAW" or editor is None or not editor.anchors:
                return {"PASS_THROUGH"}
            distance = math.dist(draw_press, (event.mouse_x, event.mouse_y))
            if distance <= context.preferences.inputs.drag_threshold_mouse:
                return {"RUNNING_MODAL"}
        elif event.value != "PRESS":
            return {"PASS_THROUGH"}
        if _mode == "PARTS":
            return self._click_part(context, event, session)
        if _mode == "DRAW":
            self._hover(context, event, ctrl_held=False)
        if _mode == "REGIONS" and event.shift and editor is not None:
            editor.cycle_border(context.region, event)
            tag_redraw()
            return {"RUNNING_MODAL"}
        toggles_no_seams = _mode == "NO_SEAMS" or (
            _mode == "REGIONS" and event.ctrl and session.marks_no_seams()
        )
        if toggles_no_seams:
            return self._toggle_no_seams(session)
        handled = session.click()
        if _mode == "DRAW" and event.value == "PRESS" and handled and editor.anchors:
            self.draw_press = (event.mouse_x, event.mouse_y)
        if _mode == "DRAW":
            _show_status(context)
        tag_redraw()
        return {"RUNNING_MODAL"} if handled else {"PASS_THROUGH"}

    def _click_part(self, context, event, session):
        part = session.hovered_loose_part
        if part is None and session.isolated_part is not None:
            self.show_all_press = (event.mouse_x, event.mouse_y)
            return {"RUNNING_MODAL"}
        if part is None:
            return {"PASS_THROUGH"}
        if event.shift:
            session.cycle_hovered_part(event)
            tag_redraw(("WINDOW",))
            return {"RUNNING_MODAL"}
        if session.isolated_part is None:
            session.isolate_part(part)
            self._frame_part(context, part)
            _show_status(context)
            tag_redraw()
        return {"RUNNING_MODAL"}

    def _frame_part(self, context, part):
        faces = _session.face_loose_part == part
        triangles = _session.triangles
        corners = triangles.corners[faces[triangles.faces]].reshape(-1, 3)
        low, high = corners.min(axis=0), corners.max(axis=0)
        view = context.region_data
        if self.view_before_isolate is None:
            self.view_before_isolate = (
                view.view_location.copy(),
                view.view_distance,
                view.view_perspective,
            )
        if view.view_perspective == "CAMERA":
            view.view_perspective = "PERSP"
        view.view_location = ((low + high) / 2).tolist()
        radius = numpy.linalg.norm(high - low) / 2
        view.view_distance = radius * context.space_data.lens / (FRAME_SENSOR_WIDTH / 2)

    def _toggle_no_seams(self, session):
        if session.hovered_region_face is None:
            return {"PASS_THROUGH"}
        session.toggle_no_seams(session.hovered_region_face)
        tag_redraw()
        return {"RUNNING_MODAL"}

    def _hover(self, context, event, ctrl_held):
        marks_with_ctrl = _mode == "REGIONS" and ctrl_held and _session.marks_no_seams()
        hover_mode = "NO_SEAMS" if marks_with_ctrl else _mode
        cleared = hover_mode != _session.hover_mode
        if cleared:
            _session.set_hover_mode(hover_mode, context.region)
        hover = {
            "REGIONS": _session.hover_regions,
            "DRAW": _session.hover_regions,
            "NO_SEAMS": _session.hover_no_seams,
            "PARTS": _session.hover_part,
        }[hover_mode]
        if hover(context.region, event) or cleared:
            # status_text_set redraws the status bar
            _show_status(context)
            tag_redraw(("WINDOW",))

    def _show_all_parts(self, context):
        _session.show_all_parts()
        if self.view_before_isolate is None:
            return
        view = context.region_data
        location, distance, perspective = self.view_before_isolate
        view.view_location = location
        view.view_distance = distance
        view.view_perspective = perspective
        self.view_before_isolate = None

    def _switch_mode(self, context, event, mode):
        global _mode
        shows_all_parts = (
            mode == _mode == "PARTS"
            and _session is not None
            and _session.isolated_part is not None
        )
        if shows_all_parts:
            self._show_all_parts(context)
        _mode = mode
        if _session is not None:
            _session.set_plan_mode(mode)
            _session.clear_hover(context.region)
            self._hover(context, event, ctrl_held=event.ctrl)
        _show_status(context)
        tag_redraw()
        return {"RUNNING_MODAL"}

    def _poll_run(self, context, event):
        global _run, _session
        try:
            if _session is not None:
                editor = _session.regions
                if (
                    editor is not None
                    and editor.loop_worker is not None
                    and editor.loop_worker.done()
                ):
                    editor.finish_loop_worker()
                    self._hover(context, event, ctrl_held=event.ctrl)
                    tag_redraw()
                return True
            if not _run.done():
                if _run.region_progress is not None:
                    _run.region_progress = _run.worker.progress
                    tag_redraw(("WINDOW",))
                return True
            run, _run = _run, None
            try:
                _session = PlanSession(
                    self.obj, run.engine, run.props, run.result(), _mode
                )
                _session.history = run.history
                if run.isolated_part_when_ready is not None:
                    _session.set_isolated_part(run.isolated_part_when_ready)
                if _session.regions is not None:
                    run.start_loop_worker(_session.regions)
            finally:
                run.close()
        except (EngineError, WorkerError) as error:
            self.report({"ERROR"}, f"Plan: {error}")
            return False
        _show_status(context)
        tag_redraw()
        return True

    def _end(self, context, outcome):
        context.window_manager.event_timer_remove(self.timer)
        stop_plan()
        return outcome


class UVGAMI_OT_stop_plan(bpy.types.Operator):
    bl_idname = "uvgami.stop_plan"
    bl_label = "Exit Plan"
    bl_description = "Stop planning and remove the overlay from the viewport"

    @classmethod
    def poll(cls, context):
        return _run is not None or _session is not None

    def execute(self, context):
        stop_plan()
        return {"FINISHED"}


def draw_unwrap_and_plan(layout):
    split = layout.split(factor=0.7)
    split.scale_y = 2
    unwrap = split.row()
    unwrap.enabled = not manager.is_active
    unwrap.operator("uvgami.start", icon="UV")
    if _run is not None:
        split.operator("uvgami.stop_plan", text="", icon="SORTTIME")
    elif _session is None:
        split.operator("uvgami.plan", text="Plan")
    else:
        split.operator("uvgami.stop_plan", text="Plan", depress=True)
