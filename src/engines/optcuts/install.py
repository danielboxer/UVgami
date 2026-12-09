import bpy

from ..binary_engine import (
    BinaryEngine,
    EngineRelease,
    InstallEngineTask,
    UVGAMI_OT_delete_engine,
)

PROXY_MODE_DEFAULT = "AUTO"
# must match the optcuts engine VERSION
OPTCUTS_VERSION = "1.25.3"
OPTCUTS_MINIMUM_VERSION = "1.23.0"
OPTCUTS_ARCHIVE_SHA256S = {
    "windows": "31803d1976577cd665903d69954f612de2c6132b3bd498b5c2326ee692dffadd",
    "linux": "8b538dd01c5f99077e2a46af9c0759a0e1e9184be3d7a81ead6195ba2f8b6f0e",
    "macos-arm64": "8ad27c9ec688a4231b2668ed79d6b1050eded6e052a096dbc6d2f2937bac6a84",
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
    supports_painted_islands = True
    supports_combine_islands = True
    keeps_plane_vertices_on_u_zero = True
    supports_regions = True
    supports_symmetry = True
    supports_material_seams = True
    classes = (UVGAMI_OT_install_optcuts, UVGAMI_OT_delete_engine)
