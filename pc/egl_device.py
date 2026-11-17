
"""Explicit Mesa EGL device selection for a sealed PC host; no power changes."""
import ctypes
from ctypes.util import find_library
import json
from pathlib import Path
import re

def egl_render_nodes():
    library = ctypes.CDLL(find_library("EGL") or "libEGL.so.1")
    library.eglGetProcAddress.argtypes = [ctypes.c_char_p]
    library.eglGetProcAddress.restype = ctypes.c_void_p
    query_ptr = library.eglGetProcAddress(b"eglQueryDevicesEXT")
    string_ptr = library.eglGetProcAddress(b"eglQueryDeviceStringEXT")
    if not query_ptr or not string_ptr:
        raise RuntimeError("EGL device enumeration unavailable")
    query = ctypes.CFUNCTYPE(ctypes.c_uint, ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int))(query_ptr)
    string = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int)(string_ptr)
    count = ctypes.c_int()
    if not query(0, None, ctypes.byref(count)) or count.value < 1:
        raise RuntimeError("EGL devices unavailable")
    devices = (ctypes.c_void_p * count.value)()
    if not query(count.value, devices, ctypes.byref(count)):
        raise RuntimeError("EGL device enumeration failed")
    nodes = []
    for device in devices[:count.value]:
        # EGL_EXT_device_drm_render_node: EGL_DRM_RENDER_NODE_FILE_EXT.
        extensions = string(device, 0x3055) or b""
        value = string(device, 0x3377) if b"EGL_EXT_device_drm_render_node" in extensions.split() else None
        nodes.append(value.decode() if value else None)
    return nodes

def device_index_for_render_node(node, *, nodes=None):
    if not isinstance(node, str) or re.fullmatch(r"/dev/dri/renderD[0-9]+", node) is None:
        raise ValueError("explicit EGL render node required")
    nodes = egl_render_nodes() if nodes is None else nodes
    matches = [i for i, value in enumerate(nodes) if value == node]
    if len(matches) != 1:
        raise RuntimeError("sealed EGL render node unavailable or ambiguous: " + node)
    return matches[0]

def sealed_render_node(context_path=None, *, drm_sysfs=Path("/sys/class/drm")):
    path = Path(context_path) if context_path is not None else Path(__file__).resolve().parents[1] / "deploy/host-context.json"
    context = json.loads(path.read_text()) if path.exists() else {}
    node = context.get("gl_render_node")
    pci = context.get("gl_render_pci_address")
    if pci is not None:
        if not isinstance(pci, str) or re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", pci) is None:
            raise ValueError("explicit renderer PCI address required")
        if not isinstance(node, str) or re.fullmatch(r"/dev/dri/renderD[0-9]+", node) is None:
            raise ValueError("explicit EGL render node required")
        device = Path(drm_sysfs) / Path(node).name / "device"
        if device.resolve(strict=True).name != pci:
            raise RuntimeError("sealed EGL render node belongs to a different PCI device")
    return node
