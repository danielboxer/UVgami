import ctypes
import math
from collections import namedtuple

import numpy

from . import edge_loops

NativeSlice = namedtuple("NativeSlice", "faces direction length")
index = ctypes.c_int64
pointer = ctypes.c_void_p


class SliceMesh(ctypes.Structure):
    _fields_ = [
        ("positions", pointer),
        ("offsets", pointer),
        ("vertices", pointer),
        ("edges", pointer),
        ("first", pointer),
        ("second", pointer),
        ("interior", pointer),
        ("face_count", index),
    ]


class LoopLibrary:
    def __init__(self, path):
        self.library = library = ctypes.CDLL(str(path))
        library.face_traversal.argtypes = [index, index] + [pointer] * 5
        library.face_traversal.restype = index
        library.quad_rings.argtypes = [index] * 3 + [pointer] * 7
        library.quad_rings.restype = index
        library.trace_slice.argtypes = [
            pointer,
            index,
            pointer,
            pointer,
            index,
            pointer,
            pointer,
        ]
        library.trace_slice.restype = index
        library.snap_strip.argtypes = [pointer, index, pointer, pointer, index, pointer]
        library.snap_strip.restype = index

    def face_tree(self, face_count, face_pairs):
        pairs = numpy.ascontiguousarray(face_pairs, dtype=numpy.int64)
        order = numpy.empty(face_count, dtype=numpy.int64)
        position = numpy.empty_like(order)
        end = numpy.ones_like(order)
        child_of_pair = numpy.full(len(pairs), -1, dtype=numpy.int64)
        placed = self.library.face_traversal(
            face_count,
            len(pairs),
            pairs.ctypes.data,
            order.ctypes.data,
            position.ctypes.data,
            end.ctypes.data,
            child_of_pair.ctypes.data,
        )
        if placed < 0:
            raise MemoryError
        return edge_loops.FaceTree(order, position, end, child_of_pair)

    def quad_loops(self, mesh, tails, entries, allowed):
        entries = numpy.ascontiguousarray(entries, dtype=numpy.int64)
        tails = numpy.ascontiguousarray(tails, dtype=numpy.int64)
        allowed = numpy.ascontiguousarray(allowed, dtype=numpy.uint8)
        output = numpy.empty(3 * len(mesh._edge_keys), dtype=numpy.int64)
        end = self.library.quad_rings(
            len(allowed),
            len(mesh._edge_keys),
            len(entries),
            tails.ctypes.data,
            entries.ctypes.data,
            mesh._target.buffer_info()[0],
            mesh._entry_edges.buffer_info()[0],
            mesh._opposite.buffer_info()[0],
            allowed.ctypes.data,
            output.ctypes.data,
        )
        if end < 0:
            raise MemoryError
        loops = []
        position = 0
        while position < end:
            start = position + 1
            position = start + int(output[position])
            loops.append(output[start:position].tolist())
        return loops

    def sliced_loop(self, region, tail, across, along):
        start = region.vertex_corner_starts[tail]
        corners = region.corners_by_vertex[
            start : start + region.vertex_corner_counts[tail]
        ]
        starts = numpy.ascontiguousarray(
            region.corner_faces[corners], dtype=numpy.int64
        )
        offsets, vertices, edges = region.slice_corners
        mesh = SliceMesh(
            region.positions.ctypes.data,
            offsets.buffer_info()[0],
            vertices.buffer_info()[0],
            edges.buffer_info()[0],
            region.edge_first_faces.buffer_info()[0],
            region.edge_second_faces.buffer_info()[0],
            region.local_interior.ctypes.data,
            len(region.faces),
        )
        faces = numpy.empty(len(region.faces), dtype=numpy.int64)
        lengths = numpy.empty(len(region.faces), dtype=numpy.float64)

        def trace(tilt):
            direction = edge_loops.slice_direction(across, along, tilt)
            size = self.library.trace_slice(
                ctypes.byref(mesh),
                tail,
                direction.ctypes.data,
                starts.ctypes.data,
                len(starts),
                faces.ctypes.data,
                lengths.ctypes.data,
            )
            if size < 0:
                raise ValueError("slice crossed more faces than the region contains")
            return NativeSlice(
                faces[:size].copy(),
                direction,
                lengths[:size].sum() if size else math.inf,
            )

        best = edge_loops.shortest_slice(trace)
        if not len(best.faces):
            return None
        path = numpy.empty(
            len(region.corners) + region.face_sizes[best.faces[0]], dtype=numpy.int64
        )
        size = self.library.snap_strip(
            ctypes.byref(mesh),
            tail,
            best.direction.ctypes.data,
            best.faces.ctypes.data,
            len(best.faces),
            path.ctypes.data,
        )
        if size < 0:
            raise MemoryError
        loop = path[:size][:0:-1]
        if len(loop) < 3 or len(set(loop)) != len(loop):
            return None
        return loop
