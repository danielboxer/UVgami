from collections import namedtuple

import numpy

from .engine_run import (
    FLOAT,
    INTEGER,
    packed_reader,
    poll_run,
    start_packed,
)

FinishedUVs = namedtuple("FinishedUVs", "faces corners uvs")


def engine_output_arrays(mesh, corner_uvs, ranges):
    return [
        numpy.asarray(
            [len(mesh.positions), len(mesh.totals), len(ranges)], dtype=INTEGER
        ),
        numpy.asarray(mesh.positions, dtype=FLOAT),
        numpy.asarray(mesh.totals, dtype=INTEGER),
        numpy.asarray(mesh.corners, dtype=INTEGER),
        numpy.asarray(corner_uvs, dtype=FLOAT).reshape(-1),
        numpy.asarray(ranges, dtype=INTEGER).reshape(-1),
    ]


def finish_uvs(command, workdir, mesh, corner_uvs, ranges):
    def read(data):
        take = packed_reader(data)
        (count,) = take(INTEGER, 1).tolist()
        changed_faces = take(INTEGER, count)
        changed_corners = take(INTEGER, count)
        return FinishedUVs(
            changed_faces, changed_corners, take(FLOAT, 2 * count).reshape(-1, 2)
        )

    arrays = engine_output_arrays(mesh, corner_uvs, ranges)
    return poll_run(start_packed(command, workdir, "finish", arrays, read), None)
