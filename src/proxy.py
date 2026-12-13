import collections

import bmesh
import bpy
import numpy
from mathutils import Matrix, Vector

# from mathutils.kdtree import KDTree
from .hard_surface import apply_seams
from .no_bpy import SURFACE_MODE_CODES, fit_uvs_keeping_area
from .no_bpy.mesh import face_starts, lowest_index_part_labels
from .no_bpy.mesh_reads import vertex_normal_array
from .no_bpy.proxy import decimate_part, dense_subset, start_proxy_transfer
from .symmetry import cut_on_axis, mirror_geometry, part_geometry
from .unwrap.job import Transfer, apply_island_uvs_and_seams, island_edges_on_mesh
from .utils.mesh import (
    activate_uv_layer,
    check_exists,
    corner_uvs,
    edge_vertex_pairs,
    face_vertices,
    loop_vertices_and_face_sizes,
    new_bmesh,
    no_seams_faces,
    set_bmesh,
    set_loop_uvs,
    symmetric_faces,
    triangulate_mesh,
    vertex_position_array,
)
from .utils.paths import get_extension_dir_path
from .utils.uvgami_tools import tools_command


def triangle_count(obj):
    return len(obj.data.loops) - 2 * len(obj.data.polygons)


PartTriangles = collections.namedtuple(
    "PartTriangles", "vertex_labels part_labels triangle_counts"
)


def part_triangles(data):
    labels = lowest_index_part_labels(len(data.vertices), edge_vertex_pairs(data))
    corners, totals = loop_vertices_and_face_sizes(data)
    part_labels, face_part = numpy.unique(
        labels[corners[face_starts(totals)]], return_inverse=True
    )
    counts = numpy.bincount(face_part, weights=totals - 2).astype(numpy.int64)
    return PartTriangles(labels, part_labels, counts)


PROXY_TARGET_FACES = 5000
PROXY_AUTO_TRIGGER_FACES = 20000


def proxy_trigger_faces(props):
    if props.proxy_mode == "AUTO":
        return PROXY_AUTO_TRIGGER_FACES
    return PROXY_TARGET_FACES


def auto_proxy_triangle_counts(
    triangle_counts, face_part, surface_modes, hard_surface_faces
):
    counts = triangle_counts.copy()
    is_hard = numpy.zeros(len(counts), dtype=bool)
    is_hard[face_part[surface_modes == SURFACE_MODE_CODES["HARD"]]] = True
    counts[is_hard & (counts <= hard_surface_faces)] = 0
    return counts


def parts_for_auto_proxy(parts, mesh, surface_modes, hard_surface_faces):
    corners, totals = loop_vertices_and_face_sizes(mesh)
    face_labels = parts.vertex_labels[corners[face_starts(totals)]]
    face_part = numpy.searchsorted(parts.part_labels, face_labels)
    counts = auto_proxy_triangle_counts(
        parts.triangle_counts, face_part, surface_modes, hard_surface_faces
    )
    return parts._replace(triangle_counts=counts)


def needs_proxy(obj, trigger_faces, parts=None):
    if triangle_count(obj) <= trigger_faces:
        return False
    if parts is None:
        parts = part_triangles(obj.data)
    return int(parts.triangle_counts.max()) > trigger_faces


def make_proxy(obj, trigger_faces, parts=None):
    if parts is None:
        parts = part_triangles(obj.data)
    if not needs_proxy(obj, trigger_faces, parts):
        return False
    labels, part_labels, counts = parts
    mesh = obj.data
    positions = vertex_position_array(mesh)
    triangles = numpy.empty((len(mesh.loop_triangles), 3), dtype=numpy.int32)
    mesh.loop_triangles.foreach_get("vertices", triangles.ravel())
    triangle_faces = numpy.empty(len(triangles), dtype=numpy.int32)
    mesh.loop_triangle_polygons.foreach_get("value", triangle_faces)
    triangle_labels = labels[triangles[:, 0]]
    bm = new_bmesh(obj)
    vertices = list(bm.verts)
    faces = list(bm.faces)
    replaced = []
    for label in part_labels[counts > trigger_faces]:
        selected = triangle_labels == label
        used, local = numpy.unique(triangles[selected], return_inverse=True)
        part = decimate_part(
            tools_command(),
            get_extension_dir_path() / "proxy",
            positions[used],
            local.reshape(-1, 3),
            PROXY_TARGET_FACES,
        )
        proxy_vertices = [
            bm.verts.new(position, vertices[source])
            for position, source in zip(part.positions.tolist(), used[part.vertices])
        ]
        source_faces = triangle_faces[selected][part.source_triangles]
        for triangle, source in zip(part.triangles.tolist(), source_faces):
            bm.faces.new([proxy_vertices[index] for index in triangle], faces[source])
        replaced.extend(vertices[index] for index in used.tolist())
    bmesh.ops.delete(bm, geom=replaced, context="VERTS")
    set_bmesh(bm, obj)
    return True


def values_carried_through(obj, attribute_name, values, operation):
    obj.data.attributes.new(attribute_name, "INT", "FACE").data.foreach_set(
        "value", values
    )
    operation()
    attribute = obj.data.attributes[attribute_name]
    carried = numpy.empty(len(obj.data.polygons), dtype=numpy.int32)
    attribute.data.foreach_get("value", carried)
    obj.data.attributes.remove(attribute)
    return carried


RESOLVED_MODE_ATTRIBUTE = "uvgami_resolved_surface_mode"


def make_proxy_with_modes(obj, trigger_faces, parts, surface_modes):
    return values_carried_through(
        obj,
        RESOLVED_MODE_ATTRIBUTE,
        surface_modes,
        lambda: make_proxy(obj, trigger_faces, parts),
    )


SOURCE_FACE_ATTRIBUTE = "uvgami_proxy_source_face"


def mirror_proxy(obj, symmetry):
    center = Vector(symmetry.center)

    def mirror():
        cut_on_axis(
            obj,
            center,
            symmetry.axis,
            symmetry.tolerance,
            symmetry.kept_side,
            symmetric_faces(obj.data),
        )
        bm = new_bmesh(obj)
        mirror_geometry(
            bm,
            part_geometry(bm, symmetric_faces(obj.data)),
            symmetry.axis,
            Matrix.Translation(-center),
            symmetry.tolerance,
        )
        set_bmesh(bm, obj)

    source_faces = numpy.arange(len(obj.data.polygons), dtype=numpy.int32)
    return values_carried_through(obj, SOURCE_FACE_ATTRIBUTE, source_faces, mirror)


# # two copies of a model line up at any placement or size
# def bounds_frame(obj):
#     corners = [Vector(corner) for corner in obj.bound_box]
#     low = Vector([min(corner[axis] for corner in corners) for axis in range(3)])
#     high = Vector([max(corner[axis] for corner in corners) for axis in range(3)])
#     return Matrix.Scale(1 / max(high - low), 4) @ Matrix.Translation(-(low + high) / 2)


# # candidates to pick a facing match from when snapping a cut vertex
# NEAREST_VERTS = 8


# def _rotation_array(matrix):
#     return numpy.array(Matrix(matrix.tolist()).to_3x3().inverted_safe().transposed())


# # on a thin wall the far side of the wall is the nearest
# def facing_matcher(
#     input_positions,
#     input_normals,
#     input_matrix,
#     output_positions,
#     output_normals,
#     output_matrix,
# ):
#     matrix = numpy.asarray(input_matrix, dtype=numpy.float64)
#     positions = numpy.asarray(input_positions).reshape(-1, 3)
#     positions = positions @ matrix[:3, :3].T + matrix[:3, 3]

#     normals = numpy.asarray(input_normals).reshape(-1, 3) @ _rotation_array(matrix).T
#     lengths = numpy.linalg.norm(normals, axis=1)
#     lengths[lengths == 0] = 1.0
#     normals /= lengths[:, None]

#     out_matrix = numpy.asarray(output_matrix, dtype=numpy.float64)
#     queries = numpy.asarray(output_positions).reshape(-1, 3)
#     queries = queries @ out_matrix[:3, :3].T + out_matrix[:3, 3]
#     # only the sign of the dot is read
#     facings = numpy.asarray(output_normals).reshape(-1, 3)
#     facings = facings @ _rotation_array(out_matrix).T

#     def nearest(input_indices, output_indices):
#         kd = KDTree(len(input_indices))
#         for i in input_indices:
#             kd.insert(positions[i], int(i))
#         kd.balance()
#         mapped = []
#         for i in output_indices:
#             found = kd.find_n(queries[i], NEAREST_VERTS)
#             best = found[0][1]
#             for _, index, _ in found:
#                 if normals[index] @ facings[i] > 0:
#                     best = index
#                     break
#             mapped.append(best)
#         return mapped

#     return nearest


# # in world space unless a frame is given for each
# def vertex_map(input_mesh, output, matrix=None, out_matrix=None):
#     if matrix is None:
#         matrix = input_mesh.matrix_world
#     if out_matrix is None:
#         out_matrix = output.matrix_world
#     nearest = facing_matcher(
#         vertex_position_array(input_mesh.data),
#         vertex_normal_array(input_mesh.data),
#         numpy.array(matrix, dtype=numpy.float64),
#         vertex_position_array(output.data),
#         vertex_normal_array(output.data),
#         numpy.array(out_matrix, dtype=numpy.float64),
#     )
#     return nearest(
#         range(len(input_mesh.data.vertices)), range(len(output.data.vertices))
#     )


# # another mesh's cut network redrawn along input_mesh's own edges
# def snap_cuts(input_mesh, mapped, cuts):
#     data = input_mesh.data
#     verts = vertex_position_array(data).tolist()
#     return proxy_transfer.snap_cuts(verts, _edge_array(data), mapped, cuts)


def transfer_inputs(input_mesh, output):
    data = input_mesh.data
    corners, totals = loop_vertices_and_face_sizes(data)
    dense = {
        "positions": vertex_position_array(data),
        "normals": vertex_normal_array(data),
        "matrix": numpy.array(input_mesh.matrix_world, dtype=numpy.float64),
        "corners": corners,
        "face_sizes": totals,
    }
    output_data = output.data
    proxy = {
        "positions": vertex_position_array(output_data),
        "matrix": numpy.array(output.matrix_world, dtype=numpy.float64),
        "faces": face_vertices(output_data),
        "corner_uvs": corner_uvs(output_data),
        "no_seams_faces": no_seams_faces(output_data),
    }
    return dense, proxy


class ProxyUVs(Transfer):
    allows_missing_pieces = False

    def __init__(self, input_mesh, *, border_edges=(), mirror=None):
        super().__init__(input_mesh)
        self.border_edges = border_edges
        self.mirror = mirror

    def _extract(self, target, output):
        return transfer_inputs(target, output)

    def _begin(self, inputs):
        self.task = start_proxy_transfer(
            tools_command(),
            get_extension_dir_path() / "proxy",
            *inputs,
            border_edges=self.border_edges,
            mirror=self.mirror,
        )

    def _apply(self, target, result):
        seams, uvs = result
        data = target.data
        apply_seams(data, seams)
        activate_uv_layer(data)
        set_loop_uvs(data, uvs)
        return 0


class ProxyCopyUVs(ProxyUVs):
    repack_input = False

    def __init__(self, input_mesh, *, border_edges, mirror, keep_quads):
        super().__init__(input_mesh, border_edges=border_edges, mirror=mirror)
        self.keep_quads = keep_quads

    def _target(self, input_mesh):
        target = input_mesh.copy()
        target.data = input_mesh.data.copy()
        if not self.keep_quads:
            triangulate_mesh(target.data)
        return target

    def _show(self):
        self.input_mesh.hide_set(True)
        self.target.name = f"{self.input_mesh.name}_unwrapped"
        self.replacement = self.target

    def _discard_start_extras(self):
        if check_exists(self.target):
            bpy.data.objects.remove(self.target, do_unlink=True)


class ProxyIslandUVs(ProxyUVs):
    repack_input = False

    def __init__(self, input_mesh, island):
        super().__init__(input_mesh)
        self.island = island
        self.original_vertices = []

    def _extract(self, target, output):
        dense, proxy = transfer_inputs(target, output)
        dense, self.original_vertices = dense_subset(dense, self.island.faces)
        return dense, proxy

    def _apply(self, target, result):
        seams, uvs = result
        data = target.data
        sizes = [data.polygons[face].loop_total for face in self.island.faces]
        polygons = [
            part.tolist() for part in numpy.split(uvs, numpy.cumsum(sizes)[:-1])
        ]
        move = fit_uvs_keeping_area(polygons, self.island.area, self.island.bbox)
        apply_island_uvs_and_seams(
            data,
            self.island.faces,
            numpy.array([move(uv) for points in polygons for uv in points]),
            island_edges_on_mesh(self.original_vertices.tolist(), seams),
        )
        return 0
