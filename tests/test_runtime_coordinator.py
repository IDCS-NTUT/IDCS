import uuid
import pytest
from common.runtime_state import RuntimeSelection
from jetson.runtime_coordinator import RuntimeCoordinator


def start(coordinator,selection=None,**kwargs):
    return coordinator.begin(str(uuid.uuid4()),coordinator.revision,selection or
        RuntimeSelection(source='camera',backend='simulated',execution='active'), 'a'*64,
        now_ns=10,expected_session=coordinator.session,**kwargs)


def finish(coordinator,operation,now=11):
    for owner in operation.owners:coordinator.prepared(operation.request_id,owner,operation.token,now_ns=now)
    assert coordinator.inhibited
    assert coordinator.stopped(operation.request_id,confirmed=True,now_ns=now)
    for owner in operation.owners:coordinator.applied(operation.request_id,owner,operation.token,now_ns=now)


def test_prepare_and_partial_commit_do_not_claim_applied_state():
    coordinator=RuntimeCoordinator();operation=start(coordinator)
    old=coordinator.token
    for owner in operation.owners:coordinator.prepared(operation.request_id,owner,operation.token,now_ns=11)
    assert operation.phase=='quiescing' and coordinator.token==old
    coordinator.stopped(operation.request_id,confirmed=True,now_ns=12)
    coordinator.applied(operation.request_id,'bridge',operation.token,now_ns=13)
    assert coordinator.token==old and coordinator.inhibited
    for owner in ('controller','perception'):coordinator.applied(operation.request_id,owner,operation.token,now_ns=14)
    assert coordinator.revision==1 and not coordinator.inhibited and coordinator.token==operation.token


def test_duplicate_request_is_idempotent_and_body_reuse_rejected():
    coordinator=RuntimeCoordinator();operation=start(coordinator)
    again=coordinator.begin(operation.request_id,0,operation.selection,'a'*64,now_ns=10,expected_session=coordinator.session)
    assert again is operation
    finish(coordinator,operation)
    assert coordinator.begin(operation.request_id,0,operation.selection,'a'*64,now_ns=12,expected_session=coordinator.session) is operation
    assert coordinator.revision==1
    with pytest.raises(ValueError,match='different body'):
        coordinator.begin(operation.request_id,0,RuntimeSelection(),'a'*64,now_ns=12,expected_session=coordinator.session)


def test_partition_after_partial_commit_fails_closed_and_rejects_late_ack():
    coordinator=RuntimeCoordinator();operation=start(coordinator,timeout_ns=10)
    for owner in operation.owners:coordinator.prepared(operation.request_id,owner,operation.token,now_ns=11)
    coordinator.stopped(operation.request_id,confirmed=True,now_ns=12)
    coordinator.applied(operation.request_id,'bridge',operation.token,now_ns=13)
    coordinator.poll(now_ns=20)
    assert operation.phase=='failed' and coordinator.inhibited and coordinator.revision==0
    with pytest.raises(ValueError):coordinator.applied(operation.request_id,'controller',operation.token,now_ns=21)
    next_operation=coordinator.begin(str(uuid.uuid4()),0,operation.selection,'a'*64,now_ns=22,
        expected_session=coordinator.session)
    assert next_operation.token.backend_epoch>operation.token.backend_epoch


def test_source_and_tracking_generations_are_distinct():
    coordinator=RuntimeCoordinator();first=start(coordinator);finish(coordinator,first)
    roi=coordinator.begin(str(uuid.uuid4()),1,first.selection.model_copy(update={'processing':'roi'}),'a'*64,
        now_ns=12,expected_session=coordinator.session)
    assert roi.token.source_session==first.token.source_session
    assert roi.token.tracking_revision==1 and roi.token.backend_epoch==2
    finish(coordinator,roi,13)
    sim=coordinator.begin(str(uuid.uuid4()),2,RuntimeSelection(source='sim',backend='simulated',execution='active'),
        'a'*64,now_ns=14,expected_session=coordinator.session,owners={'perception','controller','bridge','renderer'})
    assert sim.token.source_session!=roi.token.source_session and sim.token.source_generation==2
    assert coordinator.selection.source=='camera'


def test_missing_renderer_invalid_revision_real_or_unconfirmed_stop_refused():
    coordinator=RuntimeCoordinator()
    with pytest.raises(ValueError,match='participants'):
        start(coordinator,RuntimeSelection(source='sim',backend='simulated',execution='active'))
    with pytest.raises(ValueError,match='real activation'):
        start(coordinator,RuntimeSelection(source='camera',backend='real',execution='active'))
    with pytest.raises(ValueError,match='revision'):
        coordinator.begin(str(uuid.uuid4()),1,RuntimeSelection(),'a'*64,now_ns=10,expected_session=coordinator.session)
    operation=start(coordinator)
    for owner in operation.owners:coordinator.prepared(operation.request_id,owner,operation.token,now_ns=11)
    assert not coordinator.stopped(operation.request_id,confirmed=False,now_ns=12)
    assert coordinator.inhibited and operation.phase=='failed'


def test_new_coordinator_does_not_restore_old_permission():
    old=RuntimeCoordinator();operation=start(old);finish(old,operation)
    new=RuntimeCoordinator()
    assert new.inhibited and new.selection.backend=='disabled' and new.session!=old.session
    with pytest.raises(ValueError,match='session mismatch'):
        new.begin(str(uuid.uuid4()),0,operation.selection,'a'*64,now_ns=12,expected_session=old.session)


@pytest.mark.parametrize('destination,confirmed,prepared,allowed',[
    (RuntimeSelection(source='camera'),True,True,True),
    (RuntimeSelection(),True,True,True),
    (RuntimeSelection(source='camera'),False,True,False),
    (RuntimeSelection(source='camera'),True,False,False),
    (RuntimeSelection(source='camera',backend='simulated',execution='active'),True,True,False),
    (RuntimeSelection(source='sim',backend='simulated',execution='active'),True,True,False),
])
def test_optional_renderer_retirement_never_replaces_active_or_unconfirmed_owner(
        destination,confirmed,prepared,allowed):
    coordinator=RuntimeCoordinator()
    first=start(coordinator,RuntimeSelection(source='sim',backend='simulated',execution='active'),
        owners={'controller','bridge','perception','renderer'})
    finish(coordinator,first)
    operation=coordinator.begin(str(uuid.uuid4()),1,destination,'a'*64,now_ns=12,
        expected_session=coordinator.session,owners={'controller','bridge','perception','renderer'})
    if prepared:
        for owner in ('controller','bridge','perception'):
            coordinator.prepared(operation.request_id,owner,operation.token,now_ns=13)
    def retire():
        return coordinator.retire_optional_renderer(operation.request_id,operation.token,
            confirmed_software_stop=confirmed,reason='offline',now_ns=14)
    if not allowed:
        with pytest.raises(ValueError,match='not qualified'):retire()
        assert 'renderer' in operation.owners and not operation.retired
    else:
        assert retire() and operation.phase=='quiescing' and coordinator.inhibited
        assert operation.retired=={'renderer':'offline'}
        assert 'renderer' not in operation.prepared and 'renderer' not in operation.applied
