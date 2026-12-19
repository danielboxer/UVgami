import functools
import shutil
import time
from collections import deque, namedtuple

import bmesh
import bpy
import numpy

from ..guides import painted_weight_by_vertex
from ..no_bpy import (
    EngineError,
    boxes_overlap,
    island_layout,
    islands_from_uvs,
)
from ..no_bpy.mesh import moved_island_uvs, next_corners_in_face
from ..no_bpy.preseed import classify_job
from ..no_bpy.worker import WorkerError, cached_worker
from ..part_overrides import (
    KEEP_ATTRIBUTE,
    face_values,
    piece_keeps_uvs,
    # piece_priority_override,
    read_overrides,
    surface_modes,
)
from ..proxy import (
    ProxyCopyUVs,
    ProxyUVs,
    make_proxy,
    make_proxy_with_modes,
    mirror_proxy,
    needs_proxy,
    parts_for_auto_proxy,
    proxy_trigger_faces,
)
from ..similar import find_twins, write_twin_output
from ..symmetry import (
    MirrorUVs,
    Symmetrise,
    mesh_mirror_partners,
    mirror_segmentation,
    paints_seams,
)
from ..utils.io import export_obj
from ..utils.mesh import (
    applied_matrix,
    check_exists,
    deselect_all,
    get_shading_modifiers,
    loop_starts,
    loop_uvs,
    loop_vertices_and_face_sizes,
    mark_not_unwrapped,
    mesh_arrays,
    new_bmesh,
    no_seams_faces,
    set_bmesh,
    set_loop_uvs,
    symmetric_faces,
    triangulate,
    world_positions,
    write_no_seams_faces,
    write_symmetric_faces,
)
from ..utils.paths import get_extension_dir_path, unused_input_path
from ..utils.uvgami_tools import tools_command
from .handler import handle_start_error
from .job import (
    CopyModifiers,
    HideInput,
    Join,
    Preserve,
    Result,
    TransferUVs,
    start_unwrap_symmetry,
)
from .logger import logger
from .manager import Preparing, manager
from .unwrap import ExportData, Unwrap


def has_inconsistent_winding(mesh):
    corners, totals = loop_vertices_and_face_sizes(mesh)
    next_corner = next_corners_in_face(totals)
    directed = corners * (len(mesh.vertices) + 1) + corners[next_corner]
    return len(numpy.unique(directed)) < len(directed)


def fix_inconsistent_winding(obj):
    # mixed winding is optcuts exit 115
    if not has_inconsistent_winding(obj.data):
        return
    bm = new_bmesh(obj)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    set_bmesh(bm, obj)


def normalize_uvs(mesh):
    face_count = len(mesh.polygons)
    loop_vertices, totals = loop_vertices_and_face_sizes(mesh)
    starts = loop_starts(mesh)
    coords = loop_uvs(mesh)
    groups = islands_from_uvs(loop_vertices, totals, coords)

    following = next_corners_in_face(totals)
    cross = coords[:, 0] * coords[following, 1] - coords[following, 0] * coords[:, 1]
    face_areas = 0.5 * numpy.add.reduceat(cross, starts) if face_count else []

    island_of_face = numpy.empty(face_count, dtype=numpy.int64)
    for index, group in enumerate(groups):
        island_of_face[group] = index
    loop_island = numpy.repeat(island_of_face, totals)
    order = numpy.argsort(loop_island, kind="stable")
    counts = numpy.bincount(loop_island, minlength=len(groups))
    island_loops = numpy.split(order, numpy.cumsum(counts)[:-1])

    boxes = []
    areas = []
    for group, loops in zip(groups, island_loops):
        points = coords[loops]
        boxes.append(
            (
                float(points[:, 0].min()),
                float(points[:, 1].min()),
                float(points[:, 0].max()),
                float(points[:, 1].max()),
            )
        )
        areas.append(float(face_areas[group].sum()))

    # optcuts re-cuts mirrored or stacked charts
    if all(a >= 0 for a in areas) and not boxes_overlap(boxes):
        return

    moved = moved_island_uvs(coords, groups, island_layout(boxes, areas), totals)
    set_loop_uvs(mesh, moved)
    mesh.update()


def discard_session_pieces(session_number, temp_collection, unwraps):
    # undo past the session start removes the collection datablock
    if check_exists(temp_collection):
        for piece in list(temp_collection.objects):
            bpy.data.objects.remove(piece, do_unlink=True)
        bpy.data.collections.remove(temp_collection)
    if session_number != manager.session_number:
        return
    manager.finished_adding()
    for unwrap in unwraps:
        if unwrap.result is None and not unwrap.is_exported:
            manager.record_result(unwrap, Result.INVALID)


TICK_BUDGET = 0.033


class InputExporter:
    def __init__(self, engine, pieces, start_objects, temp_collection, session_number):
        self.engine = engine
        self.session_number = session_number
        self.pieces = pieces
        self.remaining = deque(pieces)
        self.start_objects = start_objects
        self.temp_collection = temp_collection

    def tick(self):
        # exports need object mode
        if bpy.context.mode != "OBJECT":
            return 0.2

        if self.session_number != manager.session_number:
            for obj, _ in self.remaining:
                bpy.data.objects.remove(obj, do_unlink=True)
            bpy.data.collections.remove(self.temp_collection)
            return None

        try:
            props = manager.props
            start = time.monotonic()
            while self.remaining:
                self._export_object(*self.remaining.popleft(), props)
                if time.monotonic() - start >= TICK_BUDGET:
                    return 0.0

            bpy.data.collections.remove(self.temp_collection)
            manager.finished_adding()
            return None

        except Exception as error:
            handle_start_error(error, self.start_objects)
            discard_session_pieces(
                self.session_number,
                self.temp_collection,
                [unwrap for _, unwrap in self.pieces],
            )
            return None

    def _export_object(self, obj, unwrap, props):
        if unwrap.result is not None:
            bpy.data.objects.remove(obj, do_unlink=True)
            return
        if unwrap.copy_of is not None:
            self._export_twin(obj, unwrap, props)
            return

        path = unwrap.path
        fix_inconsistent_winding(obj)
        new_edges = self._triangulate_mesh(obj, unwrap, props)

        matrix = unwrap.matrix

        if unwrap.has_uvs and not unwrap.keeps_uvs:
            normalize_uvs(obj.data)
        vertex_of_uv = export_obj(
            obj,
            path,
            export_uv=unwrap.has_uvs or unwrap.keeps_uvs,
            flip_mirrored=unwrap.keeps_output,
            matrix=matrix,
        )

        symmetrize_job = unwrap.symmetrize_job
        if (
            symmetrize_job is not None
            and unwrap.symmetric
            and not unwrap.keeps_uvs
            and (unwrap.preseeded or not unwrap.has_uvs)
        ):
            symmetrize_job.write_plane_sidecar(
                path, obj.data, keep_charts=unwrap.preseeded
            )

        self._write_guide_file(obj, path, props, vertex_of_uv)
        unwrap.export = ExportData(
            origin=matrix.translation.copy(),
            added_edges=new_edges,
            **self._mesh_metadata(obj),
        )

        bpy.data.objects.remove(obj, do_unlink=True)

        if unwrap.keeps_uvs:
            shutil.copyfile(path, unwrap.output_path)
            manager.record_result(unwrap, Result.FINISHED)

    def _export_twin(self, obj, unwrap, props):
        representative = unwrap.copy_of
        if unwrap.copy_reordered:
            unwrap.export = representative.export
        else:
            new_edges = self._triangulate_mesh(obj, unwrap, props)
            unwrap.export = ExportData(
                origin=representative.export.origin,
                added_edges=new_edges,
                **self._mesh_metadata(obj),
            )

        bpy.data.objects.remove(obj, do_unlink=True)

        if representative.result is Result.FINISHED:
            write_twin_output(
                representative.output_path, unwrap.output_path, unwrap.copy_matrix
            )
            manager.record_result(unwrap, Result.FINISHED)

    def _triangulate_mesh(self, obj, unwrap, props):
        bm = new_bmesh(obj)
        if all(len(face.verts) == 3 for face in bm.faces):
            bm.free()
            return []

        keep_quads = props.keep_quads and self.engine.supports_keep_quads
        lock = keep_quads or unwrap.preseeded
        if keep_quads:
            unwrap.preserve_job = Preserve()
        if lock:
            old_edges = set(bm.edges)

        triangulate(bm, obj.data)

        new_edges = []
        if lock:
            new_edges = [
                (edge.verts[0].index, edge.verts[1].index)
                for edge in bm.edges
                if edge not in old_edges
            ]
            path = unwrap.path
            with (path.parent / f"{path.stem}_locked").open("w") as locked_file:
                locked_file.writelines(f"{a} {b}\n" for a, b in new_edges)

        set_bmesh(bm, obj)
        return new_edges

    def _write_guide_file(self, obj, path, props, vertex_of_uv):
        if not self.engine.supports_guided:
            return
        weights = painted_weight_by_vertex(obj)
        if not weights:
            return

        if vertex_of_uv is not None:
            # optcuts rebuilds a UV-carrying obj with one vertex per vt
            weights = {
                uv: weights[vertex]
                for uv, vertex in enumerate(vertex_of_uv.tolist())
                if vertex in weights
            }

        guide = ",".join(f"{index},{weight}" for index, weight in weights.items())
        guide_path = path.parent / f"{path.stem}_weights"
        with guide_path.open("w") as guide_file:
            guide_file.write(f"{guide}\n")
        # if props.reduce_stretching:
        #     importance_path = path.parent / f"{path.stem}_importance"
        #     with importance_path.open("w") as f:
        #         f.write(f"{guide}\n")

    def _mesh_metadata(self, obj):
        materials = [
            slot.material.name if slot.material else None for slot in obj.material_slots
        ]

        material_indices = numpy.empty(len(obj.data.polygons), dtype=numpy.int32)
        obj.data.polygons.foreach_get("material_index", material_indices)

        face_smooth = numpy.empty(len(obj.data.polygons), dtype=bool)
        obj.data.polygons.foreach_get("use_smooth", face_smooth)

        members = [([], []) for _ in obj.vertex_groups]
        for vertex in obj.data.vertices:
            for element in vertex.groups:
                indices, weights = members[element.group]
                indices.append(vertex.index)
                weights.append(element.weight)
        vertex_groups = {
            group.name: (numpy.array(indices, dtype=numpy.int64), numpy.array(weights))
            for group, (indices, weights) in zip(obj.vertex_groups, members)
        }

        return {
            "materials": materials,
            "material_indices": material_indices.tolist(),
            "vertex_groups": vertex_groups,
            "face_smooth": face_smooth.tolist(),
            "shading_modifiers": get_shading_modifiers(obj),
            "overrides": read_overrides(obj.data),
            "no_seams_faces": no_seams_faces(obj.data),
        }


def invalid_piece_reason(obj, *, had_uv_layer):
    if len(obj.data.polygons) == 0:
        return "No Polygons"
    if piece_keeps_uvs(obj.data) and (
        not had_uv_layer or obj.data.uv_layers.active is None
    ):
        return "No UVs To Keep"
    return None


MeshInput = namedtuple(
    "MeshInput", ["copy", "original", "name", "proxy_parts", "modifiers_cleared"]
)


def piece_is_symmetric(piece):
    flags = symmetric_faces(piece.data)
    if flags.any() and not flags.all():
        raise RuntimeError(f"{piece.name} mixes symmetric and asymmetric faces")
    return bool(flags.all())


def symmetry_job(symmetry):
    if symmetry is None or symmetry.kind == "WHOLE":
        return None
    if symmetry.kind == "MIRROR_UVS":
        return MirrorUVs(symmetry)
    return Symmetrise(
        symmetry,
        # props.sym_overlap,
    )


PendingWork = namedtuple("PendingWork", ["task", "obj", "step", "finish"])
PREPARATION_STEPS = (
    "symmetry",
    "segmentation",
    "preseed",
    "no seams flatten",
)


class SessionBuilder:
    def __init__(
        self,
        engine,
        segment_command,
        input_path,
        inputs,
        start_objects,
        temp_collection,
    ):
        self.engine = engine
        self.segment_command = segment_command
        self.input_path = input_path
        self.inputs = {entry.copy: entry for entry in inputs}
        self.remaining = deque(entry.copy for entry in inputs)
        self.start_objects = start_objects
        self.temp_collection = temp_collection
        self.pieces = []
        self.piece_unwrap = {}
        self.pending = None
        self.cancelled = set()
        self.session_number = manager.session_number
        self.preparing = {
            entry.copy: Preparing(
                entry.name, functools.partial(self.cancel_object, entry.copy)
            )
            for entry in inputs
        }
        manager.preparing.extend(self.preparing.values())

    def tick(self):
        # separation and uv writes need object mode
        if bpy.context.mode != "OBJECT":
            return 0.2
        try:
            return self._advance()
        except Exception as error:
            handle_start_error(error, self.start_objects)
            discard_session_pieces(
                self.session_number, self.temp_collection, self.piece_unwrap.values()
            )
            for obj in list(self.preparing):
                self._drop_preparing(obj)
            return None

    def _drop_preparing(self, obj):
        entry = self.preparing.pop(obj, None)
        # end_session clears the manager's list
        if entry is not None and self.session_number == manager.session_number:
            manager.drop_preparing(entry)

    def cancel_object(self, obj):
        if self.pending is not None and self.pending.obj is obj:
            self.pending.task.cancel()
            self.cancelled.add(obj)
        else:
            self.remaining = deque(
                entry for entry in self.remaining if entry is not obj
            )
            self._drop_object(obj)

    def _drop_object(self, obj):
        self._drop_preparing(obj)
        if check_exists(obj):
            bpy.data.objects.remove(obj, do_unlink=True)

    def _wait(self, task, obj, step, finish):
        self.pending = PendingWork(task, obj, step, finish)
        return 0.1

    def _advance(self):
        if self.pending is not None:
            task, obj, step, finish = self.pending
            step_index = PREPARATION_STEPS.index(step)
            slot_count = len(PREPARATION_STEPS) + 1
            if not task.done():
                self.preparing[obj].fraction = (step_index + task.progress) / slot_count
                return 0.1
            self.pending = None
            self.preparing[obj].fraction = (step_index + 1) / slot_count
            if obj in self.cancelled:
                self.cancelled.discard(obj)
                task.close()
                self._drop_object(obj)
                return 0.0
            if not check_exists(obj):
                task.close()
                raise RuntimeError(
                    "Undo isn't supported during an unwrap, start it again"
                )
            return finish(task)
        if not self.remaining:
            return self._finish()

        obj = self.remaining.popleft()
        props = manager.props
        check = start_unwrap_symmetry(
            self.engine,
            props,
            obj.data,
            painted=paints_seams(obj, self.engine),
        )
        if check is None:
            return self._start_segmenting_or_preseed(obj, None)
        return self._wait(
            check,
            obj,
            "symmetry",
            lambda task: self._start_segmenting_or_preseed(obj, task.result()),
        )

    def _start_segmenting_or_preseed(self, obj, symmetry):
        props = manager.props
        # the proxy, the region split and the separation renumber faces and carry face attributes
        if symmetry is not None:
            symmetric = numpy.asarray(symmetry.symmetric_faces, dtype=bool)
            write_symmetric_faces(obj.data, symmetric)
        from ..segmentation import segment_work, stored_regions

        nothing_to_split = (
            not self.engine.segments_automatically
            and not props.material_seams
            and stored_regions(obj.data) is None
        )
        if not self.engine.splits_regions(props) or nothing_to_split:
            if self.inputs[obj].proxy_parts is None or props.proxy_mode != "AUTO":
                return self._start_preseed(obj, symmetry)
            return self._start_classifying(obj, symmetry)
        worker = segment_work(
            obj.data,
            world_positions(obj.data, applied_matrix(obj)),
            self.segment_command,
            self.engine.unset_surface_mode(props),
            fine_cut=False,
            segmentation_detail=props.segmentation_detail,
            material_seams=props.material_seams,
        )
        return self._wait(
            worker,
            obj,
            "segmentation",
            functools.partial(self._finish_segmenting, obj=obj, symmetry=symmetry),
        )

    def _start_classifying(self, obj, symmetry, border_edges=()):
        worker = cached_worker(
            classify_job,
            tools_command(),
            get_extension_dir_path() / "segment",
            mesh_arrays(obj.data),
            surface_modes(obj.data, self.engine.proxy_surface_mode(manager.props)),
        )
        return self._wait(
            worker,
            obj,
            "segmentation",
            functools.partial(
                self._finish_classifying,
                obj=obj,
                symmetry=symmetry,
                border_edges=border_edges,
            ),
        )

    def _finish_classifying(self, task, *, obj, symmetry, border_edges):
        try:
            modes = task.result()
        except (EngineError, WorkerError) as error:
            logger.add_error(f"{self.inputs[obj].name}: classifying failed, {error}")
            return self._start_preseed(obj, symmetry, border_edges=border_edges)
        return self._start_preseed(
            obj, symmetry, surface_modes=modes, border_edges=border_edges
        )

    def _finish_segmenting(self, task, *, obj, symmetry):
        try:
            segmentation = task.result()
        except (EngineError, WorkerError) as error:
            logger.add_error(f"{self.inputs[obj].name}: segmentation failed, {error}")
            return self._start_preseed(obj, symmetry)
        symmetry, segmentation = mirror_segmentation(
            mesh_arrays(obj.data), segmentation, symmetry
        )
        border_edges = segmentation.border_edges
        if segmentation.hand_edited:
            from ..segmentation import OPEN_SEAM_ATTRIBUTE, stored_loop_edges

            seams = stored_loop_edges(obj.data, OPEN_SEAM_ATTRIBUTE)
            border_edges = sorted(set(border_edges).union(map(tuple, seams.tolist())))
        has_proxy_parts = self.inputs[obj].proxy_parts is not None
        if has_proxy_parts and self.engine.classifies_for_proxy_alone(manager.props):
            return self._start_classifying(obj, symmetry, border_edges=border_edges)
        return self._start_preseed(
            obj,
            symmetry,
            surface_modes=segmentation.surface_modes,
            border_edges=border_edges,
        )

    def _start_preseed(self, obj, symmetry, surface_modes=None, border_edges=()):
        props = manager.props
        no_seams = self._no_seams_faces(obj, border_edges)
        if no_seams.any():
            from ..no_bpy.no_seams import outline_edges

            write_no_seams_faces(obj.data, no_seams)
            if symmetry is not None:
                symmetric = symmetric_faces(obj.data) & ~no_seams
                write_symmetric_faces(obj.data, symmetric)
            outline = outline_edges(*loop_vertices_and_face_sizes(obj.data), no_seams)
            # region borders run along the No Seams outline
            border_edges = sorted(
                {tuple(sorted(edge)) for edge in border_edges}
                | set(map(tuple, outline.tolist()))
            )
        border_positions = None
        parts = None
        if border_edges:
            from ..segmentation import split_on_borders

            border_positions, parts = split_on_borders(obj, border_edges)
        entry = self.inputs[obj]
        if entry.proxy_parts is not None:
            if parts is None:
                parts = entry.proxy_parts
            if no_seams.any():
                from ..no_seams import parts_without_no_seams

                parts = parts_without_no_seams(parts, obj.data, no_seams)
            if surface_modes is not None and props.proxy_mode == "AUTO":
                parts = parts_for_auto_proxy(
                    parts,
                    obj.data,
                    surface_modes,
                    self.engine.auto_proxy_hard_surface_faces,
                )
            if needs_proxy(obj, proxy_trigger_faces(props), parts):
                surface_modes = self._make_proxy(
                    obj, props, parts, surface_modes, symmetry
                )
            else:
                self.inputs[obj] = entry._replace(proxy_parts=None)
        proxied = self.inputs[obj].proxy_parts is not None
        plane = None
        if symmetry is not None and symmetry.kind == "WHOLE":
            partners = symmetry.partners
            if proxied or border_positions is not None:
                partners = mesh_mirror_partners(
                    obj.data, symmetry.center, symmetry.axis
                )
            plane = ("XYZ".index(symmetry.axis), partners, symmetric_faces(obj.data))

        separate = functools.partial(
            self._separate,
            obj,
            symmetrize_job=symmetry_job(symmetry),
            had_uv_layer=obj.data.uv_layers.active is not None,
            border_positions=border_positions,
            border_edges=border_edges,
        )
        work = self.engine.preseed_work(obj, props, plane, surface_modes)
        if work is None:
            return separate(preseeded=False)
        worker, apply = work
        return self._wait(
            worker,
            obj,
            "preseed",
            functools.partial(
                self._finish_preseed, obj=obj, apply=apply, separate=separate
            ),
        )

    def _no_seams_faces(self, obj, border_edges):
        from ..segmentation import no_seams_marks

        mesh = obj.data
        props = manager.props
        marks = no_seams_marks(mesh)
        if not self.engine.uses_no_seams(props) or not marks.any():
            return numpy.zeros(len(marks), dtype=bool)
        from ..no_bpy.no_seams import whole_marked_regions

        kept = face_values(mesh, KEEP_ATTRIBUTE) != 0
        return whole_marked_regions(
            *loop_vertices_and_face_sizes(mesh), marks & ~kept, border_edges
        )

    def _make_proxy(self, obj, props, parts, surface_modes, symmetry):
        trigger_faces = proxy_trigger_faces(props)
        if surface_modes is None:
            make_proxy(obj, trigger_faces, parts)
        else:
            surface_modes = make_proxy_with_modes(
                obj, trigger_faces, parts, surface_modes
            )
        if symmetry is None:
            return surface_modes
        source_faces = mirror_proxy(obj, symmetry)
        if surface_modes is not None:
            surface_modes = surface_modes[source_faces]
        return surface_modes

    def _finish_preseed(self, task, *, obj, apply, separate):
        try:
            result = task.result()
        except (EngineError, WorkerError) as error:
            logger.add_error(
                f"{self.inputs[obj].name}: hard surface seams failed, {error}"
            )
            result = None
        return separate(preseeded=apply(result))

    def _add_piece(
        self, obj, input_name, piece_name, path, has_uvs, props, preseeded, jobs
    ):
        uses_uvs = (
            self.engine.piece_uses_uvs(obj, props, has_uvs)
            and obj.data.uv_layers.active is not None
        )
        keeps_uvs = piece_keeps_uvs(obj.data)
        if self.engine.uses_no_seams(props):
            from ..no_seams import piece_is_no_seams

            keeps_uvs = keeps_uvs or piece_is_no_seams(obj)
        unwrap = Unwrap(
            name=piece_name,
            input_name=input_name,
            path=path,
            preseeded=preseeded and uses_uvs and not keeps_uvs,
            symmetric=jobs["symmetrize_job"] is not None and piece_is_symmetric(obj),
            had_preparation=True,
            **jobs,
        )
        unwrap.has_uvs = uses_uvs
        unwrap.keeps_uvs = keeps_uvs
        # unwrap.priority_override = piece_priority_override(obj.data)
        self.piece_unwrap[obj] = unwrap
        manager.add(unwrap)

    def _separate(
        self,
        obj,
        *,
        preseeded,
        symmetrize_job,
        had_uv_layer,
        border_positions,
        border_edges,
    ):
        if symmetrize_job is not None:
            symmetrize_job.cut(obj)
        separate = functools.partial(
            self._separate_pieces,
            obj,
            preseeded=preseeded,
            symmetrize_job=symmetrize_job,
            had_uv_layer=had_uv_layer,
            border_positions=border_positions,
            border_edges=border_edges,
        )
        no_seams = no_seams_faces(obj.data)
        if not no_seams.any():
            return separate()
        from ..engines import ENGINES
        from ..no_seams import flatten_and_relax_work, flatten_work

        if ENGINES["OPTCUTS"].is_installed():
            work = flatten_and_relax_work(obj, no_seams, manager.props.priority)
        else:
            logger.add_error(
                f"{self.inputs[obj].name}: No Seams regions weren't relaxed,"
                " download optcuts to relax them"
            )
            work = flatten_work(obj, no_seams)
        return self._wait(
            work,
            obj,
            "no seams flatten",
            functools.partial(
                self._finish_no_seams_flatten,
                obj=obj,
                no_seams=no_seams,
                separate=separate,
            ),
        )

    def _finish_no_seams_flatten(self, task, *, obj, no_seams, separate):
        from ..no_bpy.no_seams import OVERLAPPING, REFUSALS
        from ..no_seams import apply_no_seams_uvs

        face_states, corner_uvs = task.result()
        name = self.inputs[obj].name
        for state, reason in REFUSALS.items():
            if (face_states == state).any():
                logger.add_error(f"{name}: {reason}")
        if (face_states == OVERLAPPING).any():
            logger.add_error(
                f"A No Seams region on {name} has overlapping UVs. "
                "Split it into smaller regions"
            )
        refused = numpy.isin(face_states, list(REFUSALS))
        flattened = no_seams.copy()
        flattened[no_seams] = ~refused
        if refused.any():
            write_no_seams_faces(obj.data, flattened)
        totals = loop_vertices_and_face_sizes(obj.data)[1][no_seams]
        kept_corners = ~numpy.repeat(refused, totals)
        apply_no_seams_uvs(obj.data, flattened, corner_uvs[kept_corners])
        return separate()

    def _separate_pieces(
        self,
        obj,
        *,
        preseeded,
        symmetrize_job,
        had_uv_layer,
        border_positions,
        border_edges,
    ):
        props = manager.props
        has_uvs = preseeded or self.engine.uses_import_uvs(props)
        bpy.context.scene.collection.objects.link(obj)
        self.temp_collection.objects.unlink(obj)
        bpy.context.view_layer.update()
        matrix = obj.matrix_world.copy()
        weld_job = None
        if border_positions is not None:
            from ..segmentation import SegmentWeld

            if symmetrize_job is not None:
                border_positions = symmetrize_job.with_mirrored(border_positions)
            weld_job = SegmentWeld(border_positions, matrix)
        deselect_all()
        obj.select_set(True)

        bpy.ops.mesh.separate(type="LOOSE")
        pieces = bpy.context.selected_objects
        unwrap_name = self.inputs[obj].name
        valid = []
        for piece in pieces:
            reason = invalid_piece_reason(piece, had_uv_layer=had_uv_layer)
            if reason is None:
                valid.append(piece)
            else:
                mark_not_unwrapped(piece, reason, unwrap_name)
                manager.moved_to_invalid = True

        entry = self.inputs[obj]
        mirror = None
        if entry.proxy_parts is not None and symmetrize_job is not None:
            mirror = symmetrize_job.transfer_mirror(entry.original.data)
        if entry.proxy_parts is not None and props.transfer_uvs:
            transfer_uvs_job = ProxyUVs(
                entry.original, border_edges=border_edges, mirror=mirror
            )
        elif entry.proxy_parts is not None:
            transfer_uvs_job = ProxyCopyUVs(
                entry.original,
                border_edges=border_edges,
                mirror=mirror,
                keep_quads=props.keep_quads and self.engine.supports_keep_quads,
            )
        elif props.transfer_uvs:
            transfer_uvs_job = TransferUVs(entry.original)
        else:
            transfer_uvs_job = None
        jobs = {
            "join_job": Join(len(valid)) if len(pieces) > 1 else None,
            "hide_job": HideInput(entry.original) if transfer_uvs_job is None else None,
            "symmetrize_job": symmetrize_job,
            "transfer_uvs_job": transfer_uvs_job,
            "segment_weld_job": weld_job,
            "copy_modifiers_job": CopyModifiers(entry.original)
            if entry.modifiers_cleared and transfer_uvs_job is None
            else None,
        }
        claimed = manager.claimed_paths()
        for index, piece in enumerate(valid):
            piece_name = unwrap_name
            if jobs["join_job"] is not None:
                piece_name = f"{unwrap_name}_{index + 1}"
            path = unused_input_path(self.input_path, piece_name, claimed)
            claimed.add(path)
            self._add_piece(
                piece, unwrap_name, piece_name, path, has_uvs, props, preseeded, jobs
            )
        if props.stack_similar and len(valid) > 1:
            self._stack_twins(valid)

        self._drop_preparing(obj)

        deselect_all()
        for piece in valid:
            unwrap = self.piece_unwrap[piece]
            unwrap.matrix = matrix
            self.pieces.append((piece, unwrap))
            for collection in piece.users_collection:
                collection.objects.unlink(piece)
            self.temp_collection.objects.link(piece)
        return 0.0

    def _stack_twins(self, valid):
        # matrix_world on new objects is stale until view_layer.update
        bpy.context.view_layer.update()
        engine_pieces = [
            piece for piece in valid if not self.piece_unwrap[piece].keeps_uvs
        ]
        for twin_obj, (representative_obj, twin_matrix, exact) in find_twins(
            engine_pieces
        ).items():
            twin = self.piece_unwrap[twin_obj]
            representative = self.piece_unwrap[representative_obj]
            twin.copy_of = representative
            twin.copy_matrix = twin_matrix
            twin.copy_reordered = not exact
            representative.twins.append(twin)

    def _finish(self):
        exporter = InputExporter(
            engine=self.engine,
            pieces=self.pieces,
            start_objects=self.start_objects,
            temp_collection=self.temp_collection,
            session_number=self.session_number,
        )
        bpy.app.timers.register(exporter.tick)
        return None
