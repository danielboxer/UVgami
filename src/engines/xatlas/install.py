import bpy

from ..binary_engine import (
    BinaryEngine,
    EngineRelease,
    InstallEngineTask,
    UVGAMI_OT_delete_engine,
)

# must match the xatlas engine VERSION
XATLAS_VERSION = "0.3.1"
XATLAS_MINIMUM_VERSION = "0.3.0"
XATLAS_ARCHIVE_SHA256S = {
    "windows": "c5af78340b5305feecc3c22538d3fbf7e074fd21617c4ef1638015bbdbdb0d30",
    "linux": "382971bb163bbcf743991f398dc0e6e5d6adee82865b915ec85efa80257949b3",
    "macos-arm64": "11c557886ea6ecd73db7c23dd3e2d83306342b7b9d7b38b093ba5985ac5c32fc",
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
