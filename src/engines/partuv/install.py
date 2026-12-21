import shutil

import bpy

from ...utils.engine_binaries import get_platform_tag
from ..binary_engine import EngineRelease, engine_install_root
from ..install_task import (
    DELETE_DESCRIPTION,
    DELETED_MESSAGE,
    DOWNLOADED_MESSAGE,
    InstallTask,
    offline_error,
    task_state,
)
from .paths import get_partfield_checkpoint_path, get_partuv_venv_path, get_uv_path

# must match the partuv engine VERSION and partuv-partfield's pyproject.toml
PARTUV_VERSION = "0.4.1"
PARTUV_MINIMUM_VERSION = "0.4.0"
PARTUV_ARCHIVE_SHA256S = {
    "windows": "7a055786071c0dbf2d24b89438c339d8c86db7de18300b57cdc3ce39942aac43",
    "linux": "4277233452e36de7d24887c3de831775249b3acf266b83abe12f63d7f548d913",
    "macos-arm64": "c2145c39bb783874577fa1d28e62208f7c349a69c1c5f731ebfee3ee934d2197",
}
PARTUV = EngineRelease(
    "partuv",
    "PartUV",
    PARTUV_VERSION,
    PARTUV_MINIMUM_VERSION,
    "2 MB",
    PARTUV_ARCHIVE_SHA256S,
)


def uninstall_partuv():
    task_state["phase"] = "Deleting engine"
    for folder in (
        engine_install_root(PARTUV.name),
        get_partuv_venv_path(),
        get_uv_path().parent,
    ):
        if folder.is_dir():
            shutil.rmtree(folder)
    get_partfield_checkpoint_path().unlink(missing_ok=True)


class PartuvTask(InstallTask):
    owner = "partuv"

    def precheck(self):
        if get_platform_tag() not in PARTUV_ARCHIVE_SHA256S:
            return "PartUV is only available on Windows, Linux and Apple Silicon Macs"
        return None


class UVGAMI_OT_install_partuv(PartuvTask, bpy.types.Operator):
    bl_idname = "uvgami.install_partuv"
    bl_label = "Download PartUV Engine"
    bl_description = "Download the engine with geometric and tree segmentation"
    done_message = DOWNLOADED_MESSAGE

    def precheck(self):
        return super().precheck() or offline_error()

    def invoke(self, context, event):
        action = "Update" if PARTUV.update_available() else "Download"
        return context.window_manager.invoke_confirm(
            self,
            event,
            title=f"{action} PartUV",
            message=f"{PARTUV.download_size} (UVgami Engine License)",
            confirm_text=action,
        )

    def build_task(self):
        return PARTUV.install


class UVGAMI_OT_uninstall_partuv(PartuvTask, bpy.types.Operator):
    bl_idname = "uvgami.uninstall_partuv"
    bl_label = "Delete PartUV Engine"
    bl_description = DELETE_DESCRIPTION
    done_message = DELETED_MESSAGE

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def build_task(self):
        return uninstall_partuv
