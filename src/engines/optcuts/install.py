import bpy

from ..binary_engine import (
    BinaryEngine,
    EngineRelease,
    InstallEngineTask,
    UVGAMI_OT_delete_engine,
)

PROXY_MODE_DEFAULT = "AUTO"
# must match the optcuts engine VERSION
OPTCUTS_VERSION = "1.27.0"
OPTCUTS_MINIMUM_VERSION = "1.27.0"
OPTCUTS_ARCHIVE_SHA256S = {
    "windows": "db7b7894e198a6179ef3bce76281c388af98affd76294cdf800ba009e9731c24",
    "linux": "2c88decba7c85e9f311f05bdfa61e9df55d2926eb1907a2af5c6d2efdcb3a4c7",
    "macos-arm64": "885dbd0284304db6ed5d1e9f6ae7b6de4a94b103da96c63e6c5cecace57fc44b",
}
OPTCUTS = EngineRelease(
    "optcuts",
    "Optcuts",
    OPTCUTS_VERSION,
    OPTCUTS_MINIMUM_VERSION,
    "3 MB",
    OPTCUTS_ARCHIVE_SHA256S,
)


class UVGAMI_OT_install_optcuts(InstallEngineTask, bpy.types.Operator):
    bl_idname = "uvgami.install_optcuts"
    bl_label = "Download Optcuts Engine"
    release = OPTCUTS


class OptcutsInstall(BinaryEngine):
    release = OPTCUTS
    supports_keep_quads = True
    supports_hard_surface = True
    supports_no_seams = True
    supports_combine_islands = True
    keeps_plane_vertices_on_u_zero = True
    supports_regions = True
    supports_symmetry = True
    supports_material_seams = True
    classes = (UVGAMI_OT_install_optcuts, UVGAMI_OT_delete_engine)
