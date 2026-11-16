"""Console-to-coordinator-to-native-owner replay; no GPU, camera or motors."""
from collections import OrderedDict,deque
import threading
import uuid
from unittest.mock import Mock

from common.visual_roi_seed import VisualRoiMode
from jetson.deepstream.resident_ingest import ResidentIngestOwner
from jetson.deepstream.resident_roi import ResidentRoiPipeline,RoiWorker
from jetson.runtime_mode_channel import RuntimeModeServer
from common.runtime_rpc import LocalOwnerRpc
from tests.test_runtime_menu import runtime_fixture,wait_for
from tests.test_runtime_pc_transport import endpoint
from tests.test_resident_ingest_owner import setup
from tests.test_seamless_roi import adapter


def connect_native(runtime,transaction,owners,roi):
    wire=ResidentRoiPipeline.__new__(ResidentRoiPipeline)
    wire.roi=roi;wire.worker=RoiWorker(roi)
    wire.owner=Mock()  # Model the constructed native ROI queue for mode commits.
    wire.frames_lock=threading.Lock();wire.frames={};wire.display_frames=OrderedDict()
    wire.identity_frames=deque(maxlen=128);wire.identity_generation=0
    wire.desired_mode='yolo';wire.pending_mode=None
    owner,native,stats,selector=setup()
    stats.roi_pipeline=wire;stats.roi=roi
    original=transaction.call
    def call(role,command):
        if role!='perception':return original(role,command)
        result=owner.session.handle(command,now_ns=transaction.clock())
        return dict(result,tracker_session=roi.tracker_session,
            processing_revision=roi.mode_revision,processing_mode=roi.processing_mode)
    transaction.call=call
    return wire,owner,native


def test_real_loopback_console_requests_commit_all_owners_without_native_shortcut(adapter):
    roi,*_=adapter
    runtime,transaction,owners,calls=runtime_fixture()
    wire,owner,native=connect_native(runtime,transaction,owners,roi)
    server=RuntimeModeServer(runtime,endpoint())
    native.reset_count=0;native.close=Mock()
    owner_endpoint=endpoint();local_call=transaction.call
    rpc=LocalOwnerRpc(dict(perception=owner_endpoint))
    transaction.call=lambda role,command:rpc(role,command) if role=='perception' else local_call(role,command)
    entered,release=threading.Event(),threading.Event()
    try:
        owner.start(owner_endpoint);runtime.start();server.start();wire.configure_coordinator(server.endpoint)
        assert runtime.request('camera')[0]
        wait_for(lambda:runtime.status()['revision']==1 or runtime.status()['error'])
        assert runtime.status()['error'] is None,runtime.status()
        assert roi.mode_revision==1 and runtime.status()['token']['tracking_revision']==0
        owner_id=wire.worker.thread.ident
        prepare=owner.session._prepare_source
        def delayed_prepare(*args):
            entered.set();assert release.wait(1)
            return prepare(*args)
        owner.session._prepare_source=delayed_prepare
        command=VisualRoiMode(str(uuid.uuid4()),roi.tracker_session,'roi',roi.mode_revision)
        wire.receive(command.as_message())
        assert entered.wait(1)
        assert roi.processing_mode==wire.desired_mode=='yolo'
        assert runtime.status()['busy'] and runtime.processing_result(command.command_id) is None
        release.set()
        wait_for(lambda:runtime.processing_result(command.command_id) is not None)
        assert runtime.processing_result(command.command_id)['ok']
        assert runtime.status()['revision']==2 and roi.processing_mode=='roi'
        assert runtime.status()['selection']['processing']=='roi'
        assert roi.mode_result['mode_command_id']==command.command_id
        assert roi.mode_result['mode_accepted']
        assert owner.session.token==owners['controller'].session.token==owners['bridge'].bridge.token
        assert wire.desired_mode=='roi' and wire.worker.thread.ident==owner_id
        # Retrying the same request returns its receipt, not another reset.
        wire.receive(command.as_message())
        wait_for(lambda:runtime.processing_result(command.command_id) is not None)
        assert runtime.status()['revision']==2 and roi.mode_revision==2
        wait_for(wire.mode_forwarder.commands.empty)
        # A stale native revision must not be substituted with tracking_revision.
        stale=VisualRoiMode(str(uuid.uuid4()),roi.tracker_session,'yolo',1)
        wire.receive(stale.as_message())
        wait_for(lambda:runtime.processing_result(stale.command_id) is not None)
        assert not runtime.processing_result(stale.command_id)['ok']
        assert roi.processing_mode=='roi' and runtime.status()['revision']==2
        assert transaction.error is None  # Rejected input is not an owner failure.
        wait_for(wire.mode_forwarder.commands.empty)
        leave=VisualRoiMode(str(uuid.uuid4()),roi.tracker_session,'yolo',roi.mode_revision)
        wire.receive(leave.as_message())
        wait_for(lambda:runtime.processing_result(leave.command_id) is not None)
        assert runtime.processing_result(leave.command_id)['ok']
        assert roi.processing_mode=='yolo' and runtime.status()['revision']==3
    finally:
        release.set()
        if wire.mode_forwarder is not None:wire.mode_forwarder.close()
        server.close();runtime.close();owner.close();wire.worker.close()
    assert not server.thread.is_alive() and not wire.worker.thread.is_alive()


def test_resident_without_coordinator_refuses_local_mode_mutation(adapter):
    roi,*_=adapter
    runtime,transaction,owners,calls=runtime_fixture()
    wire,owner,native=connect_native(runtime,transaction,owners,roi)
    try:
        wire.configure_coordinator()
        command=VisualRoiMode(str(uuid.uuid4()),roi.tracker_session,'roi',roi.mode_revision)
        wire.receive(command.as_message())
        wait_for(lambda:roi.mode_result.get('mode_command_id')==command.command_id)
        assert not roi.mode_result['mode_accepted']
        assert roi.processing_mode==wire.desired_mode=='yolo' and roi.commands.empty()
    finally:wire.worker.close()


def test_processing_request_id_cannot_be_reused_with_different_body():
    runtime,transaction,owners,calls=runtime_fixture()
    try:
        runtime.start();assert runtime.request('camera')[0]
        wait_for(lambda:runtime.status()['revision']==1)
        source=runtime.status()['token']['source_session']
        request=VisualRoiMode(str(uuid.uuid4()),source,'roi',0)
        # This fixture has no native revision metadata, so CAS refuses safely.
        assert runtime.request_processing(request.as_message())[0]
        wait_for(lambda:runtime.processing_result(request.command_id) is not None)
        other=VisualRoiMode(request.command_id,source,'yolo',0)
        assert not runtime.request_processing(other.as_message())[0]
        assert runtime.status()['revision']==1
    finally:runtime.close()
