"""Native final-consumer freshness fence after bounded raw queues.

A leaky queue cannot retract in-flight buffers held by conversion/allocation or
consumer probes. Native QoS needs downstream clock/lateness feedback (our live
consumers are unsynchronised), so it cannot express this newest-input contract.
Only this final fence is custom; queues/conversion/decode remain native Gst.
"""
import ctypes
import hashlib
from pathlib import Path
import os
import platform
import subprocess
import tempfile
import threading

_library=None
_lock=threading.Lock()

def load():
    global _library
    with _lock:
        if _library is not None:return _library
        source=Path(__file__).with_name('native')/'raw_freshness.c'
        flags=['-O2','-std=c11','-D_POSIX_C_SOURCE=200809L','-Wall','-Wextra','-Werror','-fPIC','-shared','-pthread','-Wl,-z,defs']
        digest=hashlib.sha256(source.read_bytes()+repr(flags).encode()).hexdigest()[:24]
        folder=Path(os.environ.get('XDG_CACHE_HOME',Path.home()/'.cache'))/'idcs'/'raw-freshness'/f'{platform.machine()}-{digest}'
        folder.mkdir(parents=True,exist_ok=True);path=folder/'libidcs_raw_freshness.so'
        if not path.exists():
            fd,name=tempfile.mkstemp(prefix='build-',suffix='.so',dir=folder);os.close(fd);tmp=Path(name)
            try:
                subprocess.run([os.environ.get('CC','cc'),*flags,str(source),'-o',str(tmp),'-l:libgstreamer-1.0.so.0'],check=True,capture_output=True,text=True,timeout=60)
                tmp.replace(path)
            finally:tmp.unlink(missing_ok=True)
        lib=ctypes.CDLL(str(path))
        lib.idcs_raw_guard_attach.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_uint,ctypes.c_uint64];lib.idcs_raw_guard_attach.restype=ctypes.c_void_p
        lib.idcs_raw_guard_snapshot.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_uint64)]
        lib.idcs_raw_guard_unref.argtypes=[ctypes.c_void_p]
        lib.source_path=str(path)
        _library=lib;return lib

class RawFreshness:
    def __init__(self,Gst,upstream,consumer,*,period_ns):
        if period_ns<=0:raise ValueError('positive source period required')
        offset=next(f.get_offset() for f in Gst.Buffer.__info__.get_fields() if f.get_name()=='pts')
        probe=Gst.Buffer.new();probe.pts=0x123456789
        if ctypes.c_uint64.from_address(hash(probe)+offset).value!=probe.pts:raise RuntimeError('Buffer PTS ABI validation failed')
        self.lib=load();self.pointer=self.lib.idcs_raw_guard_attach(hash(upstream),hash(consumer),offset,int(period_ns))
        if not self.pointer:raise RuntimeError('raw freshness probes could not attach')
    def snapshot(self):
        values=(ctypes.c_uint64*3)();self.lib.idcs_raw_guard_snapshot(self.pointer,values)
        return dict(zip(('observed','passed','dropped'),values))
    def __del__(self):
        if getattr(self,'pointer',None):self.lib.idcs_raw_guard_unref(self.pointer);self.pointer=None
