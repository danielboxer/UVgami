import math
from collections import namedtuple

import bpy
import numpy
from bpy_extras.view3d_utils import region_2d_to_origin_3d, region_2d_to_vector_3d
from mathutils.bvhtree import BVHTree

from ..engines import active_engine
from ..engines.optcuts import SURFACE_MODE_LABELS, SURFACE_MODES
from ..guides import SEAM_RESTRICTIONS_GROUP
from ..no_bpy import SURFACE_MODE_CODES, EngineError
from ..no_bpy.engine_run import INTEGER, new_run_folder
from ..no_bpy.mesh import (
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
    REGION_ATTRIBUTES,
    clear_regions,
    no_seams_marks,
    segment_work,
    write_no_seams_marks,
)
from ..symmetry import mesh_mirror_partners, mirror_segmentation, paints_seams
from ..unwrap.job import start_unwrap_symmetry
from ..unwrap.manager import SettingsCopy, manager
from ..utils.custom_icons import icon_keywords
from ..utils.mesh import (
    applied_matrix,
    check_exists,
    loop_uvs,
    mesh_arrays,
    triangle_loops_and_faces,
    validate_obj,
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
    plane_shapes,
    shape_batch,
)
from .segmentation import RegionEditor, RegionGeometry, start_loop_preparation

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
        world = transform_positions(arrays.positions, numpy.array(obj.matrix_world))
        self.corners = world[arrays.corners[self.loops]]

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
PlanState = namedtuple("PlanState", "regions overrides marks")
PickedOverrides = namedtuple("PickedOverrides", "surface_mode global_modes keeps_uvs")
SummaryCounts = namedtuple(
    "SummaryCounts",
    "hard_surface_parts organic_parts kept_parts not_mirrored_parts"
    " no_seams_regions proxy_parts",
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
        positions, corners, totals = result.arrays
        part_counts = result.part_counts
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

        self.marks = no_seams_marks(mesh)
        self.hovered_region_face = None
        self.hovered_no_seams_region = None
        self.overrides = {name: face_values(mesh, name) for name in OVERRIDE_ATTRIBUTES}
        self.picked = None
        self.hovered_loose_part = None
        self.hover_batches = {}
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
            self.regions.hide_regions(self.kept)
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
        self.fill_shapes = [
            self.triangles.fill(faces, color) for faces, color in fills if faces.any()
        ]
        if self.no_seams.any() and self.plan_mode != "PARTS":
            self.fill_shapes.append(self.triangles.fill(self.no_seams, NO_SEAMS_COLOR))
        kept_triangles = self.kept[self.triangles.faces]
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

    def _hit_under(self, region, event):
        x, y = event.mouse_region_x, event.mouse_region_y
        if not (0 <= x < region.width and 0 <= y < region.height):
            return None
        view = region.data
        to_local = self.obj.matrix_world.inverted()
        origin = to_local @ region_2d_to_origin_3d(region, view, (x, y))
        direction = to_local.to_3x3() @ region_2d_to_vector_3d(region, view, (x, y))
        location, _, face, _ = self.bvh.ray_cast(origin, direction)
        if face is None:
            return None
        return SurfaceHit(face, numpy.array(location))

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
        if self.regions.cycled_at is not None:
            x, y = self.regions.cycled_at
            if (event.mouse_x - x) ** 2 + (event.mouse_y - y) ** 2 <= 4**2:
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
        hovered_before = self.hovered_loose_part
        hit = self._hit_under(region, event)
        self.hovered_loose_part = (
            None if hit is None else int(self.face_loose_part[hit.face])
        )
        return self.hovered_loose_part != hovered_before

    def clear_hover(self, region):
        self.hovered_region_face = None
        self.hovered_no_seams_region = None
        self.hovered_loose_part = None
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
            write_no_seams_marks(self.obj.data, marks)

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
        write_no_seams_marks(self.obj.data, self.marks)
        if marking:
            self.regions.write()
        self._regions_changed()

    def pick(self, part):
        self.picked = part

    def _picked_faces(self):
        return self.face_loose_part == self.picked

    def picked_overrides(self):
        face = int(numpy.flatnonzero(self._picked_faces())[0])
        global_codes = numpy.unique(self.global_modes[self._picked_faces()])
        return PickedOverrides(
            PART_MODE_OF_CODE[int(self.overrides[SURFACE_MODE_ATTRIBUTE][face])],
            [PART_MODE_OF_CODE[int(code)] for code in global_codes],
            bool(self.overrides[KEEP_ATTRIBUTE][face]),
        )

    def write_picked(self, name, value):
        self.history.record(self._state())
        values = self.overrides[name].copy()
        values[self._picked_faces()] = value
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

    def _state(self):
        regions = None if self.regions is None else self.regions.state()
        return PlanState(regions, self.overrides, self.marks)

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
        write_no_seams_marks(self.obj.data, self.marks)
        self._modes_changed()

    def draw_items(self):
        if self.fill_batches is None:
            self.fill_batches = [
                (shape, shape_batch(shape)) for shape in self.fill_shapes
            ]
        items = list(self.fill_batches)
        part = self.hovered_loose_part
        if part is not None:
            if part not in self.hover_batches:
                shape = self.triangles.fill(
                    self.face_loose_part == part, HOVERED_PART_COLOR
                )
                self.hover_batches[part] = (shape, shape_batch(shape))
            items.append(self.hover_batches[part])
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
    ("REGIONS", "Pick Regions", "regions", "P"),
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
            ("Reset Regions", ["EVENT_R"]),
        ]
    hints = []
    if _mode == "PARTS":
        hints.append(("Part Settings", ["MOUSE_LMB"]))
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
        ("Reset Regions", ["EVENT_R"]),
        ("Finish", ["EVENT_ESC"]),
    ]


def _draw_status(header, context):
    draw_status_hints(header.layout, _status_hints(), context)


def _hud_lines():
    if _session is not None:
        return _session.lines
    if _run.engine.splits_regions(_run.props):
        if _mode in ("REGIONS", "DRAW") and _run.preview_shapes:
            return ["Preparing region editing", ""]
        return ["Loading regions", ""]
    return ["Loading"]


def _draw_hud():
    if _session is not None and _session.regions is not None and _mode == "DRAW":
        _session.regions.draw_stroke_markers(bpy.context)
    progress = _run.region_progress if _run is not None else None
    draw_hud(bpy.context, HUD_TITLE, _hud_lines(), _hud_buttons(), _mode, progress)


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
    _close_plan()
    if _draw_handler is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_draw_handler, "WINDOW")
        bpy.types.SpaceView3D.draw_handler_remove(_hud_handler, "WINDOW")
        _draw_handler = None
        _hud_handler = None
    tag_redraw()


TIMER_SECONDS = 0.1


class UVGAMI_OT_plan(bpy.types.Operator):
    bl_idname = "uvgami.plan"
    bl_label = "Plan"
    bl_description = (
        "Preview how the mesh will be split and change it before unwrapping"
    )
    bl_options = {"REGISTER", "UNDO"}

    dragging_setting = False
    draw_press = None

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
        context.workspace.status_text_set(_draw_status)
        tag_redraw()

    def _restart_run(self, context, *, history=None):
        _close_plan()
        try:
            self._start_run(context)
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
        if event.type == "LEFTMOUSE":
            self.draw_press = None
        if editor is not None and _mode == "DRAW" and event.value == "PRESS":
            if event.type in ("ESC", "RIGHTMOUSE") and (
                editor.anchors or event.type == "RIGHTMOUSE"
            ):
                self.draw_press = None
                editor.anchors.clear()
                editor.preview = None
                context.workspace.status_text_set(_draw_status)
                tag_redraw()
                return {"RUNNING_MODAL"}
            if editor.anchors and event.type == "Z" and (event.ctrl or event.oskey):
                if not event.shift:
                    self.draw_press = None
                    editor.anchors.pop()
                    editor.preview = None
                    context.workspace.status_text_set(_draw_status)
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
        keyed_modes = {key: mode for mode, _, _, key in _plan_modes()}
        if event.type in keyed_modes and event.value == "PRESS":
            return self._switch_mode(context, event, keyed_modes[event.type])
        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            window = next(r for r in context.area.regions if r.type == "WINDOW")
            x, y = event.mouse_x - window.x, event.mouse_y - window.y
            buttons = _hud_buttons()
            layout = hud_layout(context, window, HUD_TITLE, _hud_lines(), buttons)
            if hud_contains(layout, x, y):
                button = hud_button_at(layout, buttons, x, y)
                if button is not None:
                    return self._switch_mode(context, event, button.mode)
                return {"RUNNING_MODAL"}
        session = _session
        if session is None:
            return {"PASS_THROUGH"}
        if event.type == "R" and event.value == "PRESS":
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
        if event.value == "RELEASE" and draw_press is not None:
            if _mode != "DRAW" or editor is None or not editor.anchors:
                return {"PASS_THROUGH"}
            distance = math.dist(draw_press, (event.mouse_x, event.mouse_y))
            if distance <= context.preferences.inputs.drag_threshold_mouse:
                return {"RUNNING_MODAL"}
        elif event.value != "PRESS":
            return {"PASS_THROUGH"}
        if _mode == "PARTS":
            if session.hovered_loose_part is None:
                return {"PASS_THROUGH"}
            session.pick(session.hovered_loose_part)
            bpy.ops.wm.call_panel(name="UVGAMI_PT_plan_part", keep_open=True)
            return {"RUNNING_MODAL"}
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
            context.workspace.status_text_set(_draw_status)
        tag_redraw()
        return {"RUNNING_MODAL"} if handled else {"PASS_THROUGH"}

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
            context.workspace.status_text_set(_draw_status)
            tag_redraw(("WINDOW",))

    def _switch_mode(self, context, event, mode):
        global _mode
        _mode = mode
        if _session is not None:
            _session.set_plan_mode(mode)
            _session.clear_hover(context.region)
            self._hover(context, event, ctrl_held=event.ctrl)
        context.workspace.status_text_set(_draw_status)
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
                if _session.regions is not None:
                    run.start_loop_worker(_session.regions)
            finally:
                run.close()
        except (EngineError, WorkerError) as error:
            self.report({"ERROR"}, f"Plan: {error}")
            return False
        context.workspace.status_text_set(_draw_status)
        tag_redraw()
        return True

    def _end(self, context, outcome):
        context.window_manager.event_timer_remove(self.timer)
        context.workspace.status_text_set(None)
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


class UVGAMI_OT_set_part_mode(bpy.types.Operator):
    bl_idname = "uvgami.set_part_mode"
    bl_label = "Mode"
    bl_description = "Whether seams on the selected parts go on sharp edges"

    mode: bpy.props.EnumProperty(name="Mode", items=PART_MODE_ITEMS)

    @classmethod
    def poll(cls, context):
        return _session is not None and _session.picked is not None

    def execute(self, context):
        code = 0 if self.mode == "GLOBAL" else SURFACE_MODE_CODES[self.mode]
        _session.write_picked(SURFACE_MODE_ATTRIBUTE, code)
        tag_redraw()
        return {"FINISHED"}


class UVGAMI_OT_set_part_keep_uvs(bpy.types.Operator):
    bl_idname = "uvgami.set_part_keep_uvs"
    bl_label = "Keep Original UVs"
    bl_description = (
        "Keep the selected parts' UV maps and pack them with the other parts"
    )

    keep: bpy.props.BoolProperty(name="Keep Original UVs")

    @classmethod
    def poll(cls, context):
        return _session is not None and _session.picked is not None

    def execute(self, context):
        _session.write_picked(KEEP_ATTRIBUTE, int(self.keep))
        tag_redraw()
        return {"FINISHED"}


PART_MODE_LABELS = {mode: label for mode, label, _ in PART_MODE_ITEMS}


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


class UVGAMI_PT_plan_part(bpy.types.Panel):
    bl_label = "Part Settings"
    bl_space_type = "VIEW_3D"
    bl_region_type = "WINDOW"
    bl_ui_units_x = 14

    @classmethod
    def poll(cls, context):
        return _session is not None and _session.picked is not None

    def draw(self, context):
        parts = self.layout
        picked = _session.picked_overrides()
        parts.label(text="Part Settings", **icon_keywords("edit-parts"))
        split = parts.split(factor=0.7)
        split.enabled = picked.keeps_uvs or _session.triangle_uvs is not None
        split.label(text="Keep Original UVs", **icon_keywords("keep-original-uvs"))
        keep_icon = "CHECKBOX_HLT" if picked.keeps_uvs else "CHECKBOX_DEHLT"
        keep = split.operator(
            "uvgami.set_part_keep_uvs", text="", icon=keep_icon, emboss=False
        )
        keep.keep = not picked.keeps_uvs
        if _session.engine.supports_hard_surface:
            mode_label = PART_MODE_LABELS[picked.surface_mode]
            if picked.surface_mode == "GLOBAL" and len(picked.global_modes) == 1:
                mode_label += f" ({SURFACE_MODE_LABELS[picked.global_modes[0]]})"
            row = parts.row()
            row.active = not picked.keeps_uvs
            row.label(icon="MOD_BEVEL", text="Mode")
            row.operator_menu_enum("uvgami.set_part_mode", "mode", text=mode_label)
        # priority = parts.column(align=True)
        # priority.label(icon="SOLO_OFF", text="Priority")
        # priority.row(align=True).prop(overrides, "priority", expand=True)
        # row = parts.row()
        # # the scale is applied after Average Islands Scale
        # row.active = props.fix_scale
        # row.label(icon="FULLSCREEN_ENTER", text="UV Scale")
        # row.prop(overrides, "uv_scale", text="")
