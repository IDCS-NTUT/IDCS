"""CPU-process Camera fixture, launched before native GPU initialization.

Only private fake controller/bridge/console/recorders; no physical service/unit,
panel publisher or hardware endpoint. The external native owner stays passive.
"""
import json
from pathlib import Path
import subprocess
import sys
import time
import uuid


class CameraServicesFixture:
    def __init__(self,output,*,owner,snapshots,mode,roi,registered_return=False):
        from tools.verify_resident_startup import camera_bindings
        self.output=Path(output);self.child_output=self.output/'services'
        self.ready_file=self.output/'services-native-ready.json';self.test_session=uuid.uuid4().hex
        supplied=dict(owner=owner,snapshots=snapshots,mode=mode,roi=roi,
            ready_file=str(self.ready_file),test_session=self.test_session)
        if registered_return:supplied['registered_return']=True
        bindings=camera_bindings(supplied)
        path=self.output/'services-bindings.json'
        with path.open('x') as stream:stream.write(json.dumps(bindings,indent=2)+'\n')
        self.log=(self.output/'services.log').open('x')
        self.completed_exit=None
        try:
            self.child=subprocess.Popen([sys.executable,'-m','tools.verify_resident_startup',
                '--output',str(self.child_output),'--native-camera-bindings',str(path)],
                cwd=Path(__file__).resolve().parents[1],stdin=subprocess.DEVNULL,stdout=self.log,stderr=subprocess.STDOUT)
        except BaseException:self.log.close();raise

    def ready(self,perception_pid,decoder_ready_ns):
        with self.ready_file.open('x') as stream:
            stream.write(json.dumps(dict(test_session=self.test_session,perception_pid=perception_pid,
                decoder_ready_ns=decoder_ready_ns))+'\n')

    def result(self):
        deadline=time.monotonic()+12;path=self.child_output/'result.json'
        while time.monotonic()<deadline:
            if path.exists():
                try:result=json.loads(path.read_text())
                except json.JSONDecodeError:
                    if self.child.poll() is not None:raise
                else:
                    # The final report is written just BEFORE main returns.
                    # Do not race normal interpreter exit with close()/SIGTERM.
                    # A report is not proof of successful process teardown.
                    try:self.completed_exit=self.child.wait(3)
                    except subprocess.TimeoutExpired as exc:
                        raise RuntimeError('resident services reported result but did not exit naturally') from exc
                    if self.completed_exit!=0:raise RuntimeError('resident services fixture exit '+str(self.completed_exit))
                    return result
            if self.child.poll() is not None:raise RuntimeError('resident services fixture exited without result')
            time.sleep(.01)
        raise TimeoutError('resident services fixture result deadline')

    def close(self):
        try:
            code=self.completed_exit
            if code is None:
                if self.child.poll() is None:self.child.terminate()
                try:code=self.child.wait(15)
                except subprocess.TimeoutExpired:
                    self.child.kill();self.child.wait(5)
                    raise RuntimeError('resident services fixture needed forced termination; inspect retained child/guard evidence')
                self.completed_exit=code
            if code!=0:raise RuntimeError('resident services fixture exit '+str(code))
        finally:self.log.close()
