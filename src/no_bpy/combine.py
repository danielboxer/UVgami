import numpy

from .engine_run import (
    FLOAT,
    INTEGER,
    EngineError,
    packed_mesh_arrays,
    packed_reader,
    poll_run,
    start_packed,
)

# must match combine::Status in uvgami-tools
COMBINE_FAILURES = {
    1: "The selected islands don't touch and can't be combined",
    2: "The selected islands surround a hole and can't be combined",
}


def combined_seams(command, workdir, positions, corners, totals, corner_uvs):
    def read(data):
        take = packed_reader(data)
        status, seam_count = take(INTEGER, 2)
        if status:
            raise EngineError(COMBINE_FAILURES[int(status)])
        return take(INTEGER, 2 * int(seam_count)).reshape(-1, 2)

    arrays = [
        *packed_mesh_arrays(positions, corners, totals),
        numpy.asarray(corner_uvs, dtype=FLOAT).reshape(-1),
    ]
    return poll_run(start_packed(command, workdir, "combine-seams", arrays, read), None)
