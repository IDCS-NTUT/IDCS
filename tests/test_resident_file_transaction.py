"""File-only cutover/crash faults. Never systemctl, GPIO or hardware names."""
import base64
from copy import deepcopy
import json
import os
from pathlib import Path

import pytest

from tools.resident_file_transaction import FileTransaction,record,snapshot,validate_record,digest
from tools.resident_migration import sha

posix=pytest.mark.skipif(os.name!='posix',reason='actual POSIX fsync/ownership/link contract, not Windows emulation')


def value(raw=b'new',mode=0o640):
    return dict(kind='file',data=base64.b64encode(raw).decode(),sha256=sha(raw),mode=mode,
        uid=os.getuid(),gid=os.getgid())


def fixture(tmp_path):
    root=tmp_path/'units';root.mkdir()
    (root/'a.service').write_bytes(b'old\r\n');(root/'a.service').chmod(0o644)
    (root/'old.service').write_bytes(b'retired but preserved')
    wants=root/'default.target.wants';wants.mkdir()
    (wants/'old.service').symlink_to('../old.service')
    before=snapshot(root)
    after={'a.service':value(b'new\n'),'b.service':value(),
        'default.target.wants/b.service':dict(kind='symlink',target='../b.service',uid=os.getuid(),gid=os.getgid())}
    transaction=FileTransaction.create(root,tmp_path/'transaction',before,after,scope='file-only fixture')
    return root,before,after,transaction


class Crash(BaseException):pass


@posix
def test_exact_bytes_modes_owners_and_boot_links_roundtrip_idempotently(tmp_path):
    root,before,after,transaction=fixture(tmp_path)
    assert transaction.apply()['phase']=='placed' and snapshot(root)==after
    assert FileTransaction(transaction.artifact).apply()['phase']=='placed'
    assert transaction.rollback()['phase']=='restored' and snapshot(root)==before
    assert FileTransaction(transaction.artifact).rollback()['phase']=='restored'
    assert transaction.descriptor['before']==before and transaction.descriptor['after']==after
    with pytest.raises(ValueError,match='cannot apply'):transaction.apply()


@posix
@pytest.mark.parametrize('direction',['apply','rollback'])
@pytest.mark.parametrize('recover',['finish','rollback'])
def test_crash_at_every_writeahead_stage_rename_and_receipt_boundary(tmp_path,direction,recover):
    # Independent complete baseline for every interruption, not accumulated
    # successful mutations with just one final health assertion.
    probe=tmp_path/'probe';probe.mkdir();_,_,_,sample=fixture(probe)
    count=0
    for name,change in sample.descriptor['changes'].items():
        desired=change['after' if direction=='apply' else 'before']
        stages=('intent','staged','replaced','recorded') if desired is not None else ('intent','replaced','recorded')
        for stage in stages:
            folder=tmp_path/str(count);folder.mkdir();root,before,after,transaction=fixture(folder);count+=1
            if direction=='rollback':transaction.apply()
            seen=[]
            def fail(actual,item):
                if (actual,item)==(stage,name):seen.append((actual,item));raise Crash()
            with pytest.raises(Crash):getattr(transaction,direction)(fault=fail)
            assert seen==[(stage,name)]
            # Reopen only durable files; no in-memory cursor survives.
            reopened=FileTransaction(transaction.artifact)
            method='rollback' if recover=='rollback' else direction
            getattr(reopened,method)()
            assert snapshot(root)==(after if method=='apply' else before)
            assert reopened.descriptor==transaction.descriptor
    assert count>=15


@posix
def test_external_edit_or_extra_file_refuses_without_overwrite(tmp_path):
    root,before,after,transaction=fixture(tmp_path);transaction.apply()
    (root/'a.service').write_bytes(b'operator edit')
    with pytest.raises(RuntimeError,match='drift'):transaction.rollback()
    assert (root/'a.service').read_bytes()==b'operator edit'
    (root/'a.service').write_bytes(b'new\n');(root/'a.service').chmod(0o640)
    (root/'unmanaged.conf').write_bytes(b'keep')
    with pytest.raises(RuntimeError,match='unexpected'):transaction.rollback()
    assert (root/'unmanaged.conf').read_bytes()==b'keep'


@posix
def test_changed_parent_or_descriptor_refuses_before_destination_mutation(tmp_path):
    root,before,after,transaction=fixture(tmp_path)
    outside=tmp_path/'outside';outside.mkdir()
    (root/'default.target.wants/old.service').unlink();(root/'default.target.wants').rmdir()
    (root/'default.target.wants').symlink_to(outside,target_is_directory=True)
    with pytest.raises(ValueError,match='parent'):FileTransaction(transaction.artifact)
    assert not list(outside.iterdir())
    descriptor=deepcopy(transaction.descriptor);descriptor['scope']='changed'
    (transaction.artifact/'descriptor.json').write_text(json.dumps(descriptor))
    with pytest.raises(ValueError,match='descriptor changed'):FileTransaction(transaction.artifact)


@posix
def test_inconsistent_change_table_or_linked_archive_refuses(tmp_path):
    root,before,after,transaction=fixture(tmp_path)
    descriptor=deepcopy(transaction.descriptor);descriptor['changes']={}
    descriptor['sha256']=digest({k:v for k,v in descriptor.items() if k!='sha256'})
    path=transaction.artifact/'descriptor.json';path.write_text(json.dumps(descriptor))
    with pytest.raises(ValueError,match='inconsistent'):FileTransaction(transaction.artifact)
    saved=transaction.artifact/'descriptor.saved';path.replace(saved);path.symlink_to(saved)
    with pytest.raises(ValueError,match='linked descriptor'):FileTransaction(transaction.artifact)
    assert snapshot(root)==before


@posix
def test_special_file_and_overlapping_archive_are_never_admitted(tmp_path):
    root=tmp_path/'units';root.mkdir();os.mkfifo(root/'fixture.pipe')
    with pytest.raises(ValueError,match='unsupported'):snapshot(root)
    (root/'fixture.pipe').unlink()
    with pytest.raises(ValueError,match='disjoint'):
        FileTransaction.create(root,root/'archive',{}, {},scope='bad')
    assert not (root/'archive').exists()


@posix
def test_shared_unit_directory_only_manages_explicit_idcs_namespace(tmp_path):
    root=tmp_path/'shared-units';root.mkdir()
    (root/'unrelated.service').write_bytes(b'unrelated owner')
    (root/'idcs-fixture.service').write_bytes(b'old')
    before=snapshot(root,namespace='idcs_units');after={'idcs-fixture.service':value()}
    transaction=FileTransaction.create(root,tmp_path/'transaction',before,after,
        scope='IDCS only',namespace='idcs_units')
    # Unrelated services are neither inventoried nor overwritten/retired.
    (root/'unrelated.service').write_bytes(b'independent update')
    transaction.apply();transaction.rollback()
    assert (root/'unrelated.service').read_bytes()==b'independent update'
    assert snapshot(root,namespace='idcs_units')==before
    with pytest.raises(ValueError,match='outside IDCS'):
        FileTransaction.create(root,tmp_path/'bad',before,{'unrelated.service':value()},scope='bad',namespace='idcs_units')
    (root/'idcs-unreviewed.service').write_bytes(b'unmanaged')
    with pytest.raises(RuntimeError,match='unexpected'):transaction.rollback()


@posix
def test_exact_config_paths_do_not_touch_sockets_or_other_state_and_restore_old_ready_marker(tmp_path,monkeypatch):
    import socket
    root=tmp_path/'config';root.mkdir()
    (root/'live.yaml').write_bytes(b'old: true\n')
    (root/'config-shared.json').write_bytes(b'{"ready":true,"topology":"legacy"}\n')
    monkeypatch.chdir(root)  # bind a short relative sockaddr_un, independent of pytest artifact depth
    sock=socket.socket(socket.AF_UNIX);sock.bind('agent.sock')
    try:
        names=['live.yaml','config-shared.json']
        before=snapshot(root,namespace='explicit',managed_paths=names)
        transaction=FileTransaction.create(root,tmp_path/'transaction',before,{'live.yaml':value(b'{}\n')},
            scope='explicit config migration only',namespace='explicit',managed_paths=names)
        transaction.apply()
        assert not (root/'config-shared.json').exists() and (root/'agent.sock').is_socket()
        (root/'unrelated-state.json').write_bytes(b'keep')
        transaction.rollback()
        assert snapshot(root,namespace='explicit',managed_paths=names)==before
        assert (root/'agent.sock').is_socket() and (root/'unrelated-state.json').read_bytes()==b'keep'
        with pytest.raises(ValueError,match='unreviewed explicit'):
            FileTransaction.create(root,tmp_path/'bad',before,{'unrelated-state.json':value()},
                scope='bad',namespace='explicit',managed_paths=names)
    finally:sock.close()


@posix
def test_staged_rename_cas_detects_a_concurrent_edit_and_preserves_temp_evidence(tmp_path):
    root,before,after,transaction=fixture(tmp_path)
    def edit(stage,name):
        if stage=='staged':(root/name).write_bytes(b'external')
    with pytest.raises(RuntimeError,match='during staging'):transaction.apply(fault=edit)
    assert (root/'a.service').read_bytes()==b'external'
    assert list(transaction.staging.iterdir()) and transaction.state()['inflight']=='a.service'


@posix
def test_concurrent_same_transaction_writer_is_refused_and_xattrs_not_silently_lost(tmp_path):
    root,before,after,transaction=fixture(tmp_path)
    with transaction.lock():
        with pytest.raises(BlockingIOError):FileTransaction(transaction.artifact).apply()
    try:os.setxattr(root/'a.service','user.fixture',b'preserve')
    except OSError:pytest.skip('filesystem does not support user xattrs')
    with pytest.raises(ValueError,match='extended attributes'):transaction.apply()
    assert os.getxattr(root/'a.service','user.fixture')==b'preserve'


def test_record_validation_is_strict_without_touching_files():
    with pytest.raises(ValueError):validate_record({'kind':'file'})
    with pytest.raises(ValueError):validate_record(dict(kind='file',data='!',sha256='bad',mode=0o644,uid=0,gid=0))
    with pytest.raises(ValueError):validate_record(dict(kind='symlink',target='x\0y',uid=0,gid=0))


def _crash_child(artifact,connection):
    import time
    def fault(stage,name):
        # No process-shared synchronization lock may be held by a writer that
        # the parent intentionally kills. Only this owned CPU child waits.
        if stage=='replaced':connection.send(name);time.sleep(15)
    FileTransaction(artifact).apply(fault=fault)


@posix
def test_actual_killed_cpu_writer_recovers_after_rename_without_record(tmp_path):
    import multiprocessing
    import signal
    root,before,after,transaction=fixture(tmp_path)
    context=multiprocessing.get_context('spawn');parent,child=context.Pipe(duplex=False)
    process=context.Process(target=_crash_child,args=(str(transaction.artifact),child))
    process.start();child.close()
    try:
        assert parent.poll(10) and parent.recv()=='a.service'
        process.kill();process.join(10)
        assert process.exitcode==-signal.SIGKILL
        reopened=FileTransaction(transaction.artifact)
        assert reopened.state()['inflight']=='a.service'
        assert reopened.apply()['phase']=='placed' and snapshot(root)==after
        assert reopened.rollback()['phase']=='restored' and snapshot(root)==before
    finally:
        if process.is_alive():process.terminate();process.join(10)
        parent.close()


@posix
def test_sealed_preparation_without_initial_cursor_recovers_only_an_unchanged_baseline(tmp_path):
    root,before,after,transaction=fixture(tmp_path)
    (transaction.artifact/'state.json').unlink()
    reopened=FileTransaction(transaction.artifact)
    assert reopened.apply()['phase']=='placed' and snapshot(root)==after
    (transaction.artifact/'state.json').unlink()
    with pytest.raises(RuntimeError,match='possible target mutation'):reopened.rollback()
    assert snapshot(root)==after
