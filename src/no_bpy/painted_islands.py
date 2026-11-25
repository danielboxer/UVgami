from collections import namedtuple

import numpy

from .engine_run import (
    FLOAT,
    INTEGER,
    packed_mesh_arrays,
    packed_reader,
    poll_run,
    start_packed,
)
from .mesh import (
    MeshArrays,
    face_starts,
    lowest_index_part_labels,
    next_corners_in_face,
    undirected_edge_keys,
)
from .symmetry import face_partners, mutual_mirror_partners

PaintedFlatten = namedtuple("PaintedFlatten", "overlapping_islands corner_uvs")


def outline_edges(corners, totals, painted):
    keys = undirected_edge_keys(corners, corners[next_corners_in_face(totals)])
    corner_painted = numpy.repeat(painted, totals)
    outline_keys = numpy.intersect1d(keys[corner_painted], keys[~corner_painted])
    return numpy.stack([outline_keys >> 32, outline_keys & 0xFFFFFFFF], axis=1)


def borders_outside_paint(corners, totals, painted, border_edges):
    keys = undirected_edge_keys(corners, corners[next_corners_in_face(totals)])
    border_keys = undirected_edge_keys(*numpy.reshape(border_edges, (-1, 2)).T)
    kept = numpy.isin(border_keys, keys[~numpy.repeat(painted, totals)])
    return [edge for edge, keep in zip(border_edges, kept.tolist()) if keep]


def unpaint_closed_parts(corners, totals, painted):
    corner_painted = numpy.repeat(painted, totals)
    tails = corners[corner_painted]
    heads = corners[next_corners_in_face(totals)][corner_painted]
    keys = undirected_edge_keys(tails, heads)
    unique, counts = numpy.unique(keys, return_counts=True)
    on_outline = numpy.isin(keys, unique[counts == 1])
    labels = lowest_index_part_labels(
        int(corners.max()) + 1, numpy.stack([tails, heads], axis=1)
    )
    face_labels = labels[corners[face_starts(totals)]]
    return painted & numpy.isin(face_labels, labels[tails[on_outline]])


def painted_outline_job(command, workdir, mesh, painted, plane, cancelled=None):
    if plane is not None:
        found = mutual_mirror_partners(command, workdir, mesh.positions, *plane)
        partners = numpy.full(len(mesh.positions), -1, dtype=numpy.int64)
        partners[list(found)] = list(found.values())
        mirrors = face_partners(mesh.corners, mesh.totals, partners)
        has_mirror = mirrors >= 0
        painted = painted.copy()
        painted[has_mirror] |= painted[mirrors[has_mirror]]
    arrays = [*packed_mesh_arrays(mesh), painted.astype(INTEGER)]
    run = start_packed(
        command,
        workdir,
        "paint-outline",
        arrays,
        lambda data: numpy.frombuffer(data, INTEGER) == 1,
    )
    return poll_run(run, cancelled)


def _flatten(command, workdir, mesh, cancelled):
    def read(data):
        take = packed_reader(data)
        in_overlapping_island = take(INTEGER, len(mesh.totals)) == 1
        corner_uvs = take(FLOAT, 2 * len(mesh.corners)).reshape(-1, 2)
        return in_overlapping_island, corner_uvs

    arrays = packed_mesh_arrays(mesh)
    return poll_run(
        start_packed(command, workdir, "paint-flatten", arrays, read), cancelled
    )


def painted_flatten_job(command, workdir, mesh, painted, cancelled=None):
    painted_corners = mesh.corners[numpy.repeat(painted, mesh.totals)]
    used, local_corners = numpy.unique(painted_corners, return_inverse=True)
    painted_totals = mesh.totals[painted]
    in_overlapping_island, corner_uvs = _flatten(
        command,
        workdir,
        MeshArrays(
            numpy.asarray(mesh.positions, dtype=FLOAT)[used],
            local_corners,
            painted_totals,
        ),
        cancelled,
    )
    following = local_corners[next_corners_in_face(painted_totals)]
    labels = lowest_index_part_labels(
        len(used), numpy.stack([local_corners, following], axis=1)
    )
    face_labels = labels[local_corners[face_starts(painted_totals)]]
    overlapping_islands = len(numpy.unique(face_labels[in_overlapping_island]))
    return PaintedFlatten(overlapping_islands, corner_uvs)
