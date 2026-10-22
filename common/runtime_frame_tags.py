"""Bind asynchronous encoder headers to the actual frame's immutable epoch."""
from collections import OrderedDict
import threading
from common.runtime_state import RuntimeToken


class CapturedFrameTags:
    def __init__(self,capacity=512):
        if type(capacity) is not int or capacity<1:raise ValueError('invalid frame tag capacity')
        self.capacity=capacity;self.frames=OrderedDict()
        self.last_frame=self.last_ns=-1
        self.lock=threading.Lock()

    def remember(self,frame_id,source_ns,token):
        if (type(frame_id) is not int or frame_id<0 or type(source_ns) is not int or source_ns<0
                or token is not None and not isinstance(token,RuntimeToken)):
            raise ValueError('invalid captured frame tag')
        with self.lock:
            if frame_id<=self.last_frame or source_ns<=self.last_ns:raise ValueError('captured frame identity regressed/reused')
            self.last_frame,self.last_ns=frame_id,source_ns
            self.frames[frame_id]=(source_ns,token)
            while len(self.frames)>self.capacity:self.frames.popitem(last=False)

    def tag(self,header):
        with self.lock:item=self.frames.pop(header.get('frame_id'),None)
        if (item is None or item[1] is None or header.get('source_time_ns')!=item[0]
                or header.get('source_clock_domain')!='pc_monotonic'):return None
        return dict(header,runtime_token=item[1].model_dump())
