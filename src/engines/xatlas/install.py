import bpy

from ..binary_engine import (
    BinaryEngine,
    EngineRelease,
    InstallEngineTask,
    UVGAMI_OT_delete_engine,
)

# must match the xatlas engine VERSION
XATLAS_VERSION = "0.3.0"
XATLAS_MINIMUM_VERSION = "0.3.0"
XATLAS_ARCHIVE_SHA256S = {
    "windows": "85ee6d65a67b63d5e1954eca2604eed1083a0b6afd3b4bcdc615f1d3063acd80",
    "linux": "9cb3433c4adf6557306f5718834767d19195814d9f8b784dd83007730c3ea724",
    "macos-arm64": "9e7dd5d389f5b88ca1f2077b491848fdf28ca690b54227683cb3d6e12e1c99cb",
}
XATLAS = EngineRelease(
    "xatlas",
    "xatlas",
    XATLAS_VERSION,
    XATLAS_MINIMUM_VERSION,
    "300 KB",
    XATLAS_ARCHIVE_SHA256S,
)


class UVGAMI_OT_install_xatlas(InstallEngineTask, bpy.types.Operator):
    bl_idname = "uvgami.install_xatlas"
    bl_label = "Download xatlas Engine"
    release = XATLAS


class XatlasInstall(BinaryEngine):
    release = XATLAS
    supports_regions = True
    supports_no_seams = True
    supports_symmetry = True
    supports_material_seams = True
    supports_keep_quads = True
    supports_proxy = True
    classes = (UVGAMI_OT_install_xatlas, UVGAMI_OT_delete_engine)
