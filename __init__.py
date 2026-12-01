"""Comfyui-Core_Patch custom nodes.

Entry point for ComfyUI's V3 extension loader. Node implementations live under
the ``node`` package; each module exposes ``NODE_CLASSES`` (a list of
``io.ComfyNode`` subclasses) which is aggregated here.
"""

import importlib.util
import os
import sys

from comfy_api.latest import ComfyExtension

NODE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "node")

# module name -> file name inside ./node, loaded in this order
NODE_MODULES = [
    ("mk_minimax_h3_ref2video_v2", "minimax_h3_ref2video_v2.py"),
    ("mk_qwen_image_21_text_encode_v2", "qwen_image_21_text_encode_v2.py"),
]


def _load_node_module(module_name: str, file_name: str):
    """Load a node module by path so the package name ComfyUI assigns
    (a filesystem path) never matters for imports."""
    if module_name in sys.modules:
        return sys.modules[module_name]
    path = os.path.join(NODE_DIR, file_name)
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load node module from {}".format(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    return module


NODE_CLASSES = []
for _module_name, _file_name in NODE_MODULES:
    NODE_CLASSES.extend(_load_node_module(_module_name, _file_name).NODE_CLASSES)


class CorePatchExtension(ComfyExtension):
    async def get_node_list(self):
        return list(NODE_CLASSES)


async def comfy_entrypoint() -> CorePatchExtension:
    return CorePatchExtension()
