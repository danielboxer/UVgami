import numpy

from .engines.optcuts.flags import PRIORITY_VALUES
from .hard_surface import optcuts_run
from .no_bpy.mesh import face_starts
from .no_bpy.no_seams import flatten_and_relax_job, flatten_job, no_seams_subset
from .no_bpy.worker import WorkerProcess
from .utils.mesh import (
    activate_uv_layer,
    loop_uvs,
    loop_vertices_and_face_sizes,
    mesh_arrays,
    no_seams_faces,
    set_loop_uvs,
)
from .utils.paths import get_extension_dir_path
from .utils.uvgami_tools import tools_command


def flatten_work(obj, no_seams):
    return WorkerProcess(
        flatten_job,
        tools_command(),
        get_extension_dir_path() / "no-seams",
        no_seams_subset(mesh_arrays(obj.data), no_seams),
    )


def flatten_and_relax_work(obj, no_seams, priority):
    return WorkerProcess(
        flatten_and_relax_job,
        tools_command(),
        optcuts_run(["-u", PRIORITY_VALUES[priority]]),
        get_extension_dir_path() / "no-seams",
        mesh_arrays(obj.data),
        no_seams,
    )


def parts_without_no_seams(parts, mesh, no_seams):
    corners, totals = loop_vertices_and_face_sizes(mesh)
    face_labels = parts.vertex_labels[corners[face_starts(totals)]]
    counts = parts.triangle_counts.copy()
    counts[numpy.isin(parts.part_labels, face_labels[no_seams])] = 0
    return parts._replace(triangle_counts=counts)


def apply_no_seams_uvs(mesh, no_seams, corner_uvs):
    activate_uv_layer(mesh)
    uvs = loop_uvs(mesh)
    uvs[numpy.repeat(no_seams, loop_vertices_and_face_sizes(mesh)[1])] = corner_uvs
    set_loop_uvs(mesh, uvs)


def piece_is_no_seams(piece):
    no_seams = no_seams_faces(piece.data)
    if no_seams.any() and not no_seams.all():
        raise RuntimeError(f"{piece.name} mixes No Seams and other faces")
    return bool(no_seams.all())
