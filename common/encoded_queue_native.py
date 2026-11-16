"""Load the native queue engine before video starts; no installation/network.

An explicit IDCS_ENCODED_QUEUE_LIBRARY may select a sealed, prebuilt library.
Otherwise compile the shipped source once into a content-addressed user cache.
A missing compiler/runtime fails preflight. No Python streaming fallback exists.
"""
import ctypes
import hashlib
import os
from pathlib import Path
import platform
import subprocess
import tempfile
import threading
from types import SimpleNamespace

_NAMES=('admitted','overruns','delta_dropped','expired','partial_bound','malformed_packets',
        'packet_discontinuities','missing_marker','keyframes','resyncs','keyframe_requests',
        'emitted','stream_boundary','invalid_buffer')
_library=None
_lock=threading.Lock()


def load():
    global _library
    with _lock:
        if _library is not None:return _library
        explicit=os.environ.get('IDCS_ENCODED_QUEUE_LIBRARY')
        if explicit:path=Path(explicit)
        else:
            source=Path(__file__).with_name('native')/'encoded_queue.c'
            flags=['-O2','-std=c11','-D_POSIX_C_SOURCE=200809L','-Wall','-Wextra','-Werror',
                   '-fPIC','-shared','-pthread','-Wl,-z,defs']
            digest=hashlib.sha256(source.read_bytes()+repr(flags).encode()).hexdigest()[:24]
            folder=Path(os.environ.get('XDG_CACHE_HOME',Path.home()/'.cache'))/'idcs'/'encoded-queue'/f'{platform.machine()}-{digest}'
            folder.mkdir(parents=True,exist_ok=True);path=folder/'libidcs_encoded_queue.so'
            if not path.is_file():
                handle,name=tempfile.mkstemp(prefix='build-',suffix='.so',dir=folder);os.close(handle)
                temporary=Path(name)
                try:
                    subprocess.run([os.environ.get('CC','cc'),*flags,str(source),'-o',str(temporary),
                        '-l:libgstreamer-1.0.so.0'],check=True,capture_output=True,text=True,timeout=60)
                    temporary.replace(path)
                except (OSError,subprocess.SubprocessError) as exc:
                    temporary.unlink(missing_ok=True)
                    raise RuntimeError(f'native encoded queue preflight failed: {exc}; '+
                        str(getattr(exc,'stderr',''))[:2000]) from exc
        lib=ctypes.CDLL(str(path))  # CDLL releases the GIL for state/diagnostic calls.
        lib.idcs_queue_abi_version.argtypes=[];lib.idcs_queue_abi_version.restype=ctypes.c_uint
        if lib.idcs_queue_abi_version()!=2:raise RuntimeError('native encoded queue ABI version mismatch')
        lib.idcs_queue_attach.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,
            ctypes.c_uint,ctypes.c_uint,ctypes.c_int,ctypes.c_uint,
            ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int]
        lib.idcs_queue_attach.restype=ctypes.c_void_p
        lib.idcs_event_type.argtypes=[ctypes.c_void_p,ctypes.c_uint];lib.idcs_event_type.restype=ctypes.c_int
        lib.idcs_queue_unref.argtypes=[ctypes.c_void_p];lib.idcs_queue_unref.restype=None
        lib.idcs_queue_activate.argtypes=[ctypes.c_void_p,ctypes.c_int];lib.idcs_queue_activate.restype=ctypes.c_int
        lib.idcs_queue_event.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int];lib.idcs_queue_event.restype=ctypes.c_int
        lib.idcs_queue_loss.argtypes=[ctypes.c_void_p];lib.idcs_queue_loss.restype=None
        lib.idcs_queue_set_mode.argtypes=[ctypes.c_void_p,ctypes.c_int];lib.idcs_queue_set_mode.restype=ctypes.c_int
        lib.idcs_queue_snapshot.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_uint64),ctypes.c_uint]
        lib.idcs_queue_snapshot.restype=ctypes.c_uint
        lib.source_path=str(path)
        _library=lib;return lib


class NativeMailbox:
    """Sparse snapshots only. Packet callbacks never enter this Python object."""
    def __init__(self,lib,pointer):
        self.lib,self.pointer=lib,pointer
        # Compatibility with read-only diagnostic callers; native snapshots
        # take their own mutex. This Python condition never gates native work.
        self.condition=threading.Condition()

    def snapshot(self):
        values=(ctypes.c_uint64*32)()
        count=self.lib.idcs_queue_snapshot(self.pointer,values,32)
        if count!=len(_NAMES)+7:raise RuntimeError('native encoded queue ABI mismatch')
        return list(values[:count])

    @property
    def counts(self):return dict(zip(_NAMES,self.snapshot()))
    @property
    def pending(self):
        values=self.snapshot();count=values[len(_NAMES)]
        return None if not count else SimpleNamespace(buffers=range(count),size=values[len(_NAMES)+2])
    @property
    def partial(self):return range(self.snapshot()[len(_NAMES)+1])
    @property
    def waiting(self):return bool(self.snapshot()[len(_NAMES)+4])
    @property
    def sequence(self):
        value=self.snapshot()[len(_NAMES)+5]
        return None if value==2**64-1 else value
    def loss(self,reason):self.lib.idcs_queue_loss(self.pointer)
