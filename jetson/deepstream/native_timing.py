"""SDK component elapsed time and native local health readout.

Gst latency/stats are the bounded diagnostic path. NVIDIA measures component
elapsed time. The small C adapter only reads that metadata and preserves the
on-demand local cadence and semantic rx-monotonic fields unavailable from those
APIs; it never pairs decoder frames by FIFO or substitutes SDK realtime for
source identity/age. Unavailable measurements remain unavailable.
"""
from __future__ import annotations
import ctypes
import hashlib
import math
import os
from pathlib import Path
import platform
import shlex
import subprocess
import tempfile
import threading

_lock=threading.Lock()
_library=None
STAGES=('decode','infer_input','return_input','return_output','encoded_output')

def load():
    global _library
    with _lock:
        if _library is not None:return _library
        sdk=Path('/opt/nvidia/deepstream/deepstream')
        source=Path(__file__).with_name('native')/'timing_readout.c'
        header=sdk/'sources/includes/nvds_latency_meta.h'
        flags=['-O2','-std=c11','-Wall','-Wextra','-Werror','-fPIC','-shared','-Wl,-z,defs']
        gst=shlex.split(subprocess.check_output(['pkg-config','--cflags','--libs','gstreamer-1.0'],text=True,timeout=10))
        digest=hashlib.sha256(source.read_bytes()+header.read_bytes()+repr(flags+gst).encode()).hexdigest()[:24]
        folder=Path(os.environ.get('XDG_CACHE_HOME',Path.home()/'.cache'))/'idcs'/'native-timing'/f'{platform.machine()}-{digest}'
        folder.mkdir(parents=True,exist_ok=True);path=folder/'libidcs_timing_readout.so'
        if not path.exists():
            fd,name=tempfile.mkstemp(prefix='build-',suffix='.so',dir=folder);os.close(fd);tmp=Path(name)
            try:
                subprocess.run([os.environ.get('CC','cc'),*flags,str(source),'-o',str(tmp),*gst,'-I'+str(sdk/'sources/includes'),'-L'+str(sdk/'lib'),'-Wl,-rpath,'+str(sdk/'lib'),'-lnvdsgst_meta'],capture_output=True,text=True,check=True,timeout=60)
                tmp.replace(path)
            finally:tmp.unlink(missing_ok=True)
        lib=ctypes.CDLL(str(path))
        lib.idcs_timing_initialize_sdk.argtypes=[];lib.idcs_timing_initialize_sdk.restype=ctypes.c_int
        lib.idcs_timing_new.restype=ctypes.c_void_p
        lib.idcs_timing_unref.argtypes=[ctypes.c_void_p]
        lib.idcs_timing_attach.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_uint];lib.idcs_timing_attach.restype=ctypes.c_ulong
        lib.idcs_timing_snapshot.argtypes=[ctypes.c_void_p,ctypes.c_uint,ctypes.POINTER(ctypes.c_uint64)];lib.idcs_timing_snapshot.restype=ctypes.c_uint
        lib.idcs_timing_consume.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_uint64,ctypes.POINTER(ctypes.c_double)]
        lib.idcs_timing_counts.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_uint64)]
        lib.source_path=str(path);_library=lib;return lib

def initialize_sdk_measurement():
    """Initialize public SDK metadata settings before constructing codecs.

    The SDK snapshots flags on its first GstNvDsMeta initialization. The codec
    plugin instead tests their presence during construction, including SILENT.
    A CPU-only empty buffer initializes the SDK; clearing the codec switches
    afterward avoids encoder per-frame prints without filtering process output.
    """
    flags=('NVDS_ENABLE_LATENCY_MEASUREMENT','NVDS_LATENCY_MEASUREMENT_SILENT',
           'NVDS_ENABLE_LATENCY_PRINT')
    os.environ['NVDS_ENABLE_COMPONENT_LATENCY_MEASUREMENT']='1'
    os.environ[flags[0]]=os.environ[flags[1]]='1'
    try:
        if not load().idcs_timing_initialize_sdk():
            raise RuntimeError('SDK component latency/silence initialization unavailable')
    finally:
        for flag in flags:os.environ.pop(flag,None)

class NativeStageTiming:
    native=True
    def __init__(self):
        self.lib=load();self.pointer=self.lib.idcs_timing_new();self.last_components=(None,None)
        if not self.pointer:raise RuntimeError('native timing allocation failed')
    def attach(self,pad,stage):
        index=STAGES.index(stage) if stage!='roi_input' else len(STAGES)
        if pad is None or not self.lib.idcs_timing_attach(self.pointer,hash(pad),index):
            raise RuntimeError('native timing pad unavailable: '+stage)
    def consume_buffer(self,buffer,*,pts_ns):
        out=(ctypes.c_double*3)();self.lib.idcs_timing_consume(self.pointer,hash(buffer),(1<<64)-1 if pts_ns is None else pts_ns,out)
        rx,primary,tracker=(float(v) if math.isfinite(v) else None for v in out)
        self.last_components=primary,tracker
        return None, (primary+tracker if primary is not None and tracker is not None else None), rx
    def report(self):
        v=(ctypes.c_uint64*5)();self.lib.idcs_timing_counts(self.pointer,v)
        return dict(metadata_buffers=v[0],matched_infer_inputs=v[1],unmatched_infer_inputs=v[2],dropped_metadata_readouts=v[3],dropped_roi_input_observations=v[4],
                    correlation='exact_post_mux_pts_local_monotonic; SDK current-buffer component elapsed; no decode FIFO',
                    sdk_clock='system/realtime elapsed only; not capture/source age')
    def snapshot(self):
        result={}
        for i,name in enumerate(STAGES):
            v=(ctypes.c_uint64*(6+2*256))();n=self.lib.idcs_timing_snapshot(self.pointer,i,v)
            result[name]=dict(count=v[0],invalid_pts=v[1],nonmonotonic_pts=v[2],clock_regressions=v[3],generation_changes=0,
                dropped_observations=v[5],clock='local monotonic_ns (GLib microsecond resolution)',
                scope='native local Gst pad receipts; not source identity, display time or atomic cross-stage state',
                samples=[dict(received_ns=v[6+2*j],pts_ns=v[7+2*j],generation=0) for j in range(n)])
        return result
    def __del__(self):
        if getattr(self,'pointer',None):self.lib.idcs_timing_unref(self.pointer);self.pointer=None
