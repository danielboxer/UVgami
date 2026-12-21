import bpy

from ..binary_engine import (
    BinaryEngine,
    EngineRelease,
    InstallEngineTask,
    UVGAMI_OT_delete_engine,
)

PROXY_MODE_DEFAULT = "AUTO"
# must match the optcuts engine VERSION
OPTCUTS_VERSION = "1.27.1"
OPTCUTS_MINIMUM_VERSION = "1.27.0"
OPTCUTS_ARCHIVE_SHA256S = {
    "windows": "c35c4d933b231ec3720f5ff48d7f17c749ee75161e8e3755155e5ba1bfa6e707",
    "linux": "8c248b8c320735bd32125d945c2a3efc7e2fe5b87946c3634c7256a87f49628a",
    "macos-arm64": "bbece8bbec9524b8176383d8742d55fd8053d08469901addc3283b7183605b5a",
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
