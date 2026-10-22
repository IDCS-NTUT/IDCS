"""Filesystem cutover artifacts/rehearsal only; no service or device calls."""
import base64
from copy import deepcopy
import json
import os
from pathlib import Path

import pytest

from tools.resident_migration import (capture_tree,prepare_package,rehearse,file_record,check_relative,sha)
from tools.resident_topology import unit_files

ROOT=Path(__file__).resolve().parents[1]
posix=pytest.mark.skipif(os.name!='posix',reason='POSIX modes/links require Linux; not a Windows permission emulation')


def baseline(tmp_path,host='pc'):
    old=unit_files(ROOT,host,resident=False)
    units=tmp_path/'old-units';units.mkdir()
    for name,text in old.items():(units/name).write_bytes(text.encode())
    inventory=dict(role=host,units={name:dict(main_text=text,state=dict(ActiveState='inactive'))
        for name,text in old.items()})
    return units,inventory


def package(tmp_path,host='pc'):
    units,inventory=baseline(tmp_path,host)
    return prepare_package(ROOT,host,inventory,capture_tree(units),
        release_path='/home/idcs/Desktop/project/IDCS-releases/resident-review-only')


@pytest.mark.parametrize('host',['pc','jetson','rpi'])
@posix
def test_exact_inventory_can_be_rehearsed_and_restored_without_service_actions(tmp_path,host):
    value=package(tmp_path,host)
    result=rehearse(value,tmp_path/'rehearsal')
    assert result['passed'] and result['candidate_applied'] and result['baseline_restored']
    assert not result['service_actions_executed'] and not result['physical_activation']
    assert not value['activation_ready']
    assert capture_tree(tmp_path/'rehearsal/sandbox')==value['baseline_tree']
    assert json.loads((tmp_path/'rehearsal/package.json').read_text())==value


@posix
def test_failure_after_each_completed_file_action_preserves_exact_baseline(tmp_path):
    value=package(tmp_path)
    for index in range(1,len(value['changes'])+1):
        result=rehearse(value,tmp_path/f'failure-{index}',fail_after=index)
        assert result['passed'] and result['baseline_restored'] and not result['candidate_applied']


def test_boot_links_and_dropins_are_captured_not_silently_lost(tmp_path):
    if __import__('os').name=='nt':pytest.skip('real POSIX symlinks qualified on Linux, not Windows privilege-dependent')
    units,inventory=baseline(tmp_path)
    wanted=units/'default.target.wants';wanted.mkdir()
    (wanted/'idcs-sim.target').symlink_to('../idcs-sim.target')
    drop=units/'idcs-ui.service.d';drop.mkdir();(drop/'review.conf').write_bytes(b'[Service]\r\nEnvironment=KEEP=1\r\n')
    tree=capture_tree(units)
    with pytest.raises(ValueError,match='unreviewed drop-in'):
        prepare_package(ROOT,'pc',inventory,tree,release_path='/x/IDCS-releases/one')
    review={'idcs-ui.service.d/review.conf':sha(json.dumps(tree['idcs-ui.service.d/review.conf'],sort_keys=True).encode())}
    value=prepare_package(ROOT,'pc',inventory,tree,release_path='/x/IDCS-releases/one',reviewed_dropins=review)
    assert value['changes']['default.target.wants/idcs-sim.target']['after'] is None
    result=rehearse(value,tmp_path/'rehearsal')
    assert result['passed'] and file_record(tmp_path/'rehearsal/sandbox/default.target.wants/idcs-sim.target')['kind']=='symlink'
    assert (tmp_path/'rehearsal/sandbox/idcs-ui.service.d/review.conf').read_bytes()==(drop/'review.conf').read_bytes()


def test_masks_and_unknown_units_refuse_implicit_replacement(tmp_path):
    units,inventory=baseline(tmp_path);tree=capture_tree(units)
    tree['idcs-ui.service']=dict(kind='symlink',target='/dev/null')
    with pytest.raises(ValueError,match='masked/aliased'):
        prepare_package(ROOT,'pc',inventory,tree,release_path='/x/IDCS-releases/one')
    tree=capture_tree(units);tree['idcs-unmanaged.service']=dict(kind='file',data='',sha256=sha(b''),mode=0o644)
    with pytest.raises(ValueError,match='fragments differ'):
        prepare_package(ROOT,'pc',inventory,tree,release_path='/x/IDCS-releases/one')


def test_shared_marker_and_binary_unit_bytes_are_exact_retained_artifacts(tmp_path):
    units,inventory=baseline(tmp_path)
    marker=tmp_path/'config-shared.json';raw=b'{"topology":"legacy","ready":true}\r\n';marker.write_bytes(raw)
    live=tmp_path/'live.yaml';live.write_bytes(b'sim:\n  scene: single\n')
    value=prepare_package(ROOT,'pc',inventory,capture_tree(units),release_path='/x/IDCS-releases/one',shared_marker=marker,live_overlay=live)
    assert base64.b64decode(value['shared_marker_backup']['data'])==raw and marker.read_bytes()==raw
    assert base64.b64decode(value['live_overlay_backup']['data'])==live.read_bytes() and value['config_paths_explicit']
    assert value['shared_marker_migration'].startswith('backup/review retained')


@pytest.mark.parametrize('path',['../x','/x','a/../x','a//x','a/./x','a\\x',''])
def test_archive_paths_are_canonical_relative_and_never_escape(path):
    with pytest.raises(ValueError):check_relative(path)


@posix
def test_changed_package_or_unsafe_destination_is_refused_before_mutation(tmp_path):
    value=package(tmp_path);changed=deepcopy(value);changed['activation_ready']=True
    with pytest.raises(ValueError,match='package changed'):rehearse(changed,tmp_path/'not-created')
    assert not (tmp_path/'not-created').exists()
    with pytest.raises(ValueError,match='installed unit'):rehearse(value,tmp_path/'systemd/user')
    result=rehearse(value,tmp_path/'once');assert result['passed']
    with pytest.raises(FileExistsError):rehearse(value,tmp_path/'once')


def test_windows_rehearsal_refuses_before_creating_partial_permission_artifacts(tmp_path,monkeypatch):
    import tools.resident_migration as module
    value=package(tmp_path)
    monkeypatch.setattr(module.os,'name','nt')
    with pytest.raises(ValueError,match='POSIX filesystem'):rehearse(value,tmp_path/'not-created')
    assert not (tmp_path/'not-created').exists()
