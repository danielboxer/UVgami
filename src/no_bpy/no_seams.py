import os
from collections import namedtuple

import numpy

from .engine_run import (
    FLOAT,
    INTEGER,
    new_run_folder,
    packed_mesh_arrays,
    packed_reader,
    poll_run,
    start_packed,
    start_run,
)
from .mesh import (
    MeshArrays,
    face_starts,
    lowest_index_part_labels,
    next_corners_in_face,
    undirected_edge_keys,
)
from .segmentation import edge_face_pairs, fully_marked

NoSeamsFlatten = namedtuple("NoSeamsFlatten", "face_states corner_uvs")

# uvgami-tools NoSeamsState values
FLATTENED = 0
OVERLAPPING = 1
CLOSED = 2
HANDLE = 3
REFUSALS = {
    CLOSED: (
        "No Seams doesn't support a region with no border, add a border to it first"
    ),
    HANDLE: (
        "No Seams doesn't support a region with a handle, split it with a border first"
    ),
}

RELAX_INPUT_STEM = "island"


def whole_marked_regions(corners, totals, marks, border_edges):
    pairs = edge_face_pairs(corners, totals)
    borders = numpy.reshape(numpy.asarray(border_edges, dtype=numpy.int64), (-1, 2))
    border_keys = undirected_edge_keys(borders[:, 0], borders[:, 1])
    pair_keys = undirected_edge_keys(pairs.edges[:, 0], pairs.edges[:, 1])
    joined = ~numpy.isin(pair_keys, border_keys)
    faces = numpy.stack([pairs.first, pairs.second], axis=1)[joined]
    return fully_marked(lowest_index_part_labels(len(totals), faces), marks)


def outline_edges(corners, totals, no_seams):
    keys = undirected_edge_keys(corners, corners[next_corners_in_face(totals)])
    corner_no_seams = numpy.repeat(no_seams, totals)
    outline_keys = numpy.intersect1d(keys[corner_no_seams], keys[~corner_no_seams])
    return numpy.stack([outline_keys >> 32, outline_keys & 0xFFFFFFFF], axis=1)


def flatten_job(command, workdir, mesh, cancelled=None):
    def read(data):
        take = packed_reader(data)
        face_states = take(INTEGER, len(mesh.totals))
        corner_uvs = take(FLOAT, 2 * len(mesh.corners)).reshape(-1, 2)
        return NoSeamsFlatten(face_states, corner_uvs)

    arrays = packed_mesh_arrays(mesh)
    return poll_run(
        start_packed(command, workdir, "no-seams-flatten", arrays, read), cancelled
    )


def _fan_triangles(corners, totals):
    starts = face_starts(totals)
    face_of_triangle = numpy.repeat(numpy.arange(len(totals)), totals - 2)
    step = numpy.arange(len(face_of_triangle)) - numpy.repeat(
        numpy.cumsum(totals - 2) - (totals - 2), totals - 2
    )
    first = starts[face_of_triangle]
    triangles = numpy.stack(
        [corners[first], corners[first + step + 1], corners[first + step + 2]],
        axis=1,
    )
    return triangles, face_of_triangle


def _read_relaxed(path, _):
    uvs = []
    uv_corners = []
    for line in path.read_text().splitlines():
        if line.startswith("vt "):
            uvs.append(line.split()[1:3])
        elif line.startswith("f "):
            uv_corners.append(
                [int(corner.split("/")[1]) - 1 for corner in line.split()[1:]]
            )
    return numpy.array(uvs, dtype=FLOAT), numpy.array(uv_corners, dtype=INTEGER)


def _relaxed(optcuts, workdir, positions, triangles, uvs, cancelled):
    uv_edges = uvs[triangles[:, 1:]] - uvs[triangles[:, :1]]
    against_map = (
        uv_edges[:, 0, 0] * uv_edges[:, 1, 1] - uv_edges[:, 0, 1] * uv_edges[:, 1, 0]
        < 0
    )
    # faces wound against their neighbours have flipped uvs in the relax input
    triangles = numpy.where(against_map[:, None], triangles[:, ::-1], triangles)
    folder = new_run_folder(workdir)
    obj_path = folder / f"{RELAX_INPUT_STEM}.obj"
    with obj_path.open("w") as file:
        file.write(
            ("v %r %r %r\n" * len(positions)) % tuple(positions.ravel().tolist())
        )
        file.write(("vt %r %r\n" * len(uvs)) % tuple(uvs.ravel().tolist()))
        file.write(
            ("f %d/%d %d/%d %d/%d\n" * len(triangles))
            % tuple(numpy.repeat(triangles + 1, 2, axis=1).ravel().tolist())
        )
    # optcuts _fixed files hold the pins on the first line and the mode on the second
    (folder / f"{RELAX_INPUT_STEM}_fixed").write_text("\nnocut")
    output = folder / "output"
    args = [
        *optcuts.engine_command,
        "-i",
        obj_path,
        "-o",
        f"{output}{os.sep}",
        *optcuts.engine_args,
    ]
    out_path = output / f"{RELAX_INPUT_STEM}.obj"
    run = start_run(folder, args, optcuts.env, out_path, 0, _read_relaxed)
    out_uvs, uv_corners = poll_run(run, cancelled)
    relaxed = numpy.empty_like(uvs)
    relaxed[triangles.ravel()] = out_uvs[uv_corners.ravel()]
    # optcuts moves and scales its output into the unit square
    edges = positions[triangles[:, 1:]] - positions[triangles[:, :1]]
    area = numpy.linalg.norm(numpy.cross(edges[:, 0], edges[:, 1]), axis=1).sum()
    uv_edges = relaxed[triangles[:, 1:]] - relaxed[triangles[:, :1]]
    uv_area = numpy.abs(
        uv_edges[:, 0, 0] * uv_edges[:, 1, 1] - uv_edges[:, 0, 1] * uv_edges[:, 1, 0]
    ).sum()
    return relaxed * numpy.sqrt(area / uv_area)


def no_seams_subset(mesh, no_seams):
    subset_corners = mesh.corners[numpy.repeat(no_seams, mesh.totals)]
    vertices, local_corners = numpy.unique(subset_corners, return_inverse=True)
    positions = numpy.asarray(mesh.positions, dtype=FLOAT)[vertices]
    return MeshArrays(positions, local_corners, mesh.totals[no_seams])


def flatten_and_relax_job(command, optcuts, workdir, mesh, no_seams, cancelled=None):
    subset = no_seams_subset(mesh, no_seams)
    face_states, corner_uvs = flatten_job(command, workdir, subset, cancelled)
    vertex_count = len(subset.positions)
    vertex_uvs = numpy.empty((vertex_count, 2))
    vertex_uvs[subset.corners] = corner_uvs

    following = subset.corners[next_corners_in_face(subset.totals)]
    labels = lowest_index_part_labels(
        vertex_count, numpy.stack([subset.corners, following], axis=1)
    )
    face_labels = labels[subset.corners[face_starts(subset.totals)]]
    triangles, face_of_triangle = _fan_triangles(subset.corners, subset.totals)
    # optcuts nocut refuses a folded input chart
    for label in numpy.unique(face_labels[face_states == FLATTENED]).tolist():
        vertices = numpy.flatnonzero(labels == label)
        local = numpy.full(vertex_count, -1, dtype=INTEGER)
        local[vertices] = numpy.arange(len(vertices))
        vertex_uvs[vertices] = _relaxed(
            optcuts,
            workdir,
            subset.positions[vertices],
            local[triangles[face_labels[face_of_triangle] == label]],
            vertex_uvs[vertices],
            cancelled,
        )
    return NoSeamsFlatten(face_states, vertex_uvs[subset.corners])
