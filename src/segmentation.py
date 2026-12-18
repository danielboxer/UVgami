import functools
import tempfile
from collections import namedtuple
from pathlib import Path

import bmesh
import numpy
from mathutils.kdtree import KDTree

from .no_bpy.mesh import MeshArrays, bounding_box_diagonal
from .no_bpy.segmentation import segment_job, stored_segment_job

# from .no_bpy.segmentation import split_loop_job, split_region_job
from .no_bpy.worker import (
    CACHED_RESULT_COUNT,
    CachedTask,
    WorkerProcess,
    cached_worker,
    task_key,
)
from .part_overrides import KEEP_ATTRIBUTE, face_values, surface_modes
from .proxy import part_triangles
from .utils.mesh import (
    edge_vertex_pairs,
    loop_vertices_and_face_sizes,
    material_indices,
    new_bmesh,
    set_bmesh,
    vertex_position_array,
)
from .utils.paths import get_extension_dir_path
from .utils.uvgami_tools import SUPPORTS_SEGMENTATION_TREES

# fine region numbers per face from one up, zero outside the regions, written by Edit Regions
REGION_ATTRIBUTE = "uvgami_region"
# the edges between fine regions that stay seams
BORDER_ATTRIBUTE = "uvgami_region_border"
# the edges of loops Edit Regions split a fine region along
LOOP_ATTRIBUTE = "uvgami_region_loop"
OPEN_SEAM_ATTRIBUTE = "uvgami_region_open_seam"
# faces marked in Plan, a region is No Seams only when all its faces are marked
NO_SEAMS_MARK_ATTRIBUTE = "uvgami_no_seams"

StoredRegions = namedtuple("StoredRegions", "fine_labels border_edges")


def stored_regions(mesh):
    regions = mesh.attributes.get(REGION_ATTRIBUTE)
    borders = mesh.attributes.get(BORDER_ATTRIBUTE)
    if regions is None or borders is None:
        return None
    fine_labels = numpy.zeros(len(mesh.polygons), dtype=numpy.int32)
    # object mode only, an edit mode mesh reads stale values
    regions.data.foreach_get("value", fine_labels)
    flags = numpy.zeros(len(mesh.edges), dtype=bool)
    borders.data.foreach_get("value", flags)
    return StoredRegions(
        fine_labels.astype(numpy.int64),
        numpy.sort(edge_vertex_pairs(mesh)[flags], axis=1),
    )


def stored_loop_edges(mesh, attribute=LOOP_ATTRIBUTE):
    loops = mesh.attributes.get(attribute)
    if loops is None:
        return numpy.zeros((0, 2), dtype=numpy.int64)
    flags = numpy.zeros(len(mesh.edges), dtype=bool)
    loops.data.foreach_get("value", flags)
    return numpy.sort(edge_vertex_pairs(mesh)[flags], axis=1)


def write_regions(mesh, fine_labels, border_flags, loop_flags, *, seam_flags=None):
    regions = mesh.attributes.get(REGION_ATTRIBUTE) or mesh.attributes.new(
        REGION_ATTRIBUTE, "INT", "FACE"
    )
    regions.data.foreach_set("value", fine_labels.astype(numpy.int32))
    borders = mesh.attributes.get(BORDER_ATTRIBUTE) or mesh.attributes.new(
        BORDER_ATTRIBUTE, "BOOLEAN", "EDGE"
    )
    borders.data.foreach_set("value", border_flags)
    loops = mesh.attributes.get(LOOP_ATTRIBUTE) or mesh.attributes.new(
        LOOP_ATTRIBUTE, "BOOLEAN", "EDGE"
    )
    loops.data.foreach_set("value", loop_flags)
    seams = mesh.attributes.get(OPEN_SEAM_ATTRIBUTE)
    if seam_flags is not None and seam_flags.any():
        seams = seams or mesh.attributes.new(OPEN_SEAM_ATTRIBUTE, "BOOLEAN", "EDGE")
        seams.data.foreach_set("value", seam_flags)
    elif seams is not None:
        mesh.attributes.remove(seams)


def no_seams_marks(mesh):
    marks = numpy.zeros(len(mesh.polygons), dtype=bool)
    attribute = mesh.attributes.get(NO_SEAMS_MARK_ATTRIBUTE)
    if attribute is not None:
        attribute.data.foreach_get("value", marks)
    return marks


def write_no_seams_marks(mesh, marks):
    attribute = mesh.attributes.get(NO_SEAMS_MARK_ATTRIBUTE)
    if attribute is None:
        if not marks.any():
            return
        attribute = mesh.attributes.new(NO_SEAMS_MARK_ATTRIBUTE, "BOOLEAN", "FACE")
    attribute.data.foreach_set("value", marks)


REGION_ATTRIBUTES = (
    REGION_ATTRIBUTE,
    BORDER_ATTRIBUTE,
    LOOP_ATTRIBUTE,
    OPEN_SEAM_ATTRIBUTE,
    NO_SEAMS_MARK_ATTRIBUTE,
)


def clear_regions(mesh):
    for name in REGION_ATTRIBUTES:
        attribute = mesh.attributes.get(name)
        if attribute is not None:
            mesh.attributes.remove(attribute)


@functools.lru_cache(maxsize=CACHED_RESULT_COUNT)
def _tree_folder(key):
    return tempfile.TemporaryDirectory(prefix="uvgami-trees-")


def segment_work(
    mesh,
    positions,
    segment_command,
    unset_mode,
    *,
    fine_cut,
    material_seams,
    segmentation_detail=1.0,
    preview_path=None,
):
    inputs = (
        segment_command,
        get_extension_dir_path() / "segment",
        MeshArrays(positions, *loop_vertices_and_face_sizes(mesh)),
        surface_modes(mesh, unset_mode),
    )
    stored = stored_regions(mesh)
    if stored is not None:
        return cached_worker(stored_segment_job, *inputs, *stored)
    kept = face_values(mesh, KEEP_ATTRIBUTE) != 0
    materials = material_indices(mesh) if material_seams else None

    def from_cache(regions):
        if fine_cut:
            return regions if regions.fine_labels is not None else None
        return regions._replace(fine_labels=None)

    key = task_key((segment_job.__name__, inputs, kept, materials))
    trees = _tree_folder(key) if fine_cut and SUPPORTS_SEGMENTATION_TREES else None

    def start():
        return WorkerProcess(
            segment_job,
            *inputs,
            kept,
            fine_cut=fine_cut,
            tree_folder=Path(trees.name) if trees else None,
            segmentation_detail=segmentation_detail,
            material_indices=materials,
            preview_path=preview_path,
        )

    task = CachedTask((key, segmentation_detail), start, from_cache=from_cache)
    # an active worker can outlast the cache entry on a multi-object selection
    task.tree_folder = trees
    return task


# def split_region_work(mesh, segment_command, labels, seed, piece, step):
#     return WorkerProcess(
#         split_region_job,
#         segment_command,
#         get_extension_dir_path() / "segment",
#         vertex_position_array(mesh),
#         *loop_vertices_and_face_sizes(mesh),
#         labels,
#         seed,
#         piece,
#         step,
#     )


# def split_loop_work(mesh, segment_command, labels, seed, corner):
#     return WorkerProcess(
#         split_loop_job,
#         segment_command,
#         get_extension_dir_path() / "segment",
#         vertex_position_array(mesh),
#         *loop_vertices_and_face_sizes(mesh),
#         labels,
#         seed,
#         corner,
#     )


def split_on_borders(obj, border_edges):
    bm = new_bmesh(obj)
    bm.verts.ensure_lookup_table()
    edges = [bm.edges.get((bm.verts[a], bm.verts[b])) for a, b in border_edges]
    border_vertices = {vertex for edge in edges for vertex in edge.verts}
    border_positions = numpy.array([tuple(vertex.co) for vertex in border_vertices])
    bmesh.ops.split_edges(bm, edges=edges)
    set_bmesh(bm, obj)
    return border_positions, part_triangles(obj.data)


WELD_TOLERANCE = 1e-5


class SegmentWeld:
    def __init__(self, border_positions, matrix):
        rotation_scale = numpy.array(matrix.to_3x3())
        self.border_positions = border_positions @ rotation_scale.T

    def finish(self, output):
        positions = vertex_position_array(output.data)
        tolerance = WELD_TOLERANCE * bounding_box_diagonal(positions)
        tree = KDTree(len(self.border_positions))
        for index, position in enumerate(self.border_positions.tolist()):
            tree.insert(position, index)
        tree.balance()

        bm = new_bmesh(output)
        near = [vertex for vertex in bm.verts if tree.find(vertex.co)[2] <= tolerance]
        bmesh.ops.remove_doubles(bm, verts=near, dist=tolerance)
        set_bmesh(bm, output)
