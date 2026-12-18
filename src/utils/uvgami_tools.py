import os
import sysconfig

from ..no_bpy.engine_run import EngineError, ToolsCommand
from .engine_binaries import (
    get_dev_build_path,
    get_engine_binary_name,
    get_loop_library_path,
    get_platform_tag,
)
from .paths import get_dir_path

# must match the engine's VERSION
UVGAMI_TOOLS_VERSION = "0.14.0"

TOOLS_NAME = "uvgami-tools"
SUPPORTS_REGION_PREVIEW = True
SUPPORTS_SEGMENTATION_DETAIL = tuple(map(int, UVGAMI_TOOLS_VERSION.split("."))) >= (
    0,
    18,
    0,
)
SUPPORTS_QUADRIFY = SUPPORTS_SEGMENTATION_DETAIL
SUPPORTS_SEGMENTATION_TREES = SUPPORTS_SEGMENTATION_DETAIL


def tools_path():
    path = get_dev_build_path(TOOLS_NAME)
    if path is None:
        tag = get_platform_tag()
        if tag is None:
            raise EngineError("UVgami tools have no build for this platform")
        path = get_dir_path() / "bin" / tag / get_engine_binary_name(TOOLS_NAME)
    if not path.is_file():
        raise EngineError(f"UVgami tools binary missing at {path}, reinstall UVgami")
    return path


def loop_library_path():
    # windows arm64 can run the x64 executable, but the dll must match python.
    if os.name == "nt" and sysconfig.get_platform() != "win-amd64":
        return None
    path = get_loop_library_path(tools_path())
    if not path.is_file():
        raise EngineError(f"UVgami loop library missing at {path}, reinstall UVgami")
    return path


def tools_command():
    path = tools_path()
    # blender's zip install drops the executable bit
    if not os.access(path, os.X_OK):
        path.chmod(0o755)
    return ToolsCommand([str(path)], None)
