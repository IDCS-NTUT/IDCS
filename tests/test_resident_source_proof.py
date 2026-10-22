"""Synthetic source/assets, fake Git responses; never stage or start services."""
import base64
from copy import deepcopy
import hashlib
import os
from pathlib import Path
import shutil

import pytest

from tools.deployment import render_unit
from tools.resident_file_transaction import digest
from tools.resident_source_proof import ImmutableSource,hash_file
from tools.resident_topology import unit_files

ROOT=Path(__file__).resolve().parents[1]
COMMIT='a'*40


def fixture(tmp_path,host='pc'):
    source=tmp_path/'IDCS-releases/candidate';source.mkdir(parents=True)
    shutil.copytree(ROOT/'deploy',source/'deploy')
    desired={}
    for name,text in unit_files(source,host,resident=True).items():
        raw=render_unit(text,source).encode()
        desired[name]=dict(kind='file',mode=0o644,sha256=hashlib.sha256(raw).hexdigest(),data=base64.b64encode(raw).decode())
    package=dict(host=host,release_path=str(source),desired_tree=desired);package['package_sha256']=digest(package)
    asset=tmp_path/'synthetic-asset';asset.write_bytes(b'controlled fake artifact, not a trained model')
    roles=['detector_engine','detector_parser','visual_lock_native','tracker_library'] if host=='jetson' else ['fixture_asset']
    assets={role:[dict(path=str(asset),**hash_file(asset))] for role in roles}
    def git(argv):return COMMIT+'\n' if 'rev-parse' in argv else ''
    return package,assets,git,asset


@pytest.mark.parametrize('host',['pc','jetson','rpi'])
def test_actual_template_bytes_and_explicit_asset_digest_are_rechecked(tmp_path,host):
    package,assets,git,asset=fixture(tmp_path,host)
    check=ImmutableSource(package,COMMIT,assets,required_assets=set(assets),git=git)
    assert check() is True
    asset.write_bytes(b'changed outside Git')
    with pytest.raises(RuntimeError,match='asset differs'):check()


@pytest.mark.parametrize('fault',['commit','dirty','unit','asset_target','missing_role'])
def test_unreviewed_source_unit_or_asset_cannot_be_promoted_by_a_clean_flag(tmp_path,fault):
    package,assets,git,asset=fixture(tmp_path,'jetson')
    if fault=='commit':git=lambda argv:'b'*40 if 'rev-parse' in argv else ''
    elif fault=='dirty':git=lambda argv:COMMIT if 'rev-parse' in argv else ' M changed.py'
    elif fault=='unit':
        row=package['desired_tree']['idcs-controller.service'];row['data']=base64.b64encode(b'unreviewed').decode()
        package['package_sha256']=digest({k:v for k,v in package.items() if k!='package_sha256'})
    elif fault=='asset_target':assets['detector_engine'][0]['resolved']=str(asset.parent/'foreign')
    else:assets.pop('tracker_library')
    if fault=='missing_role':
        with pytest.raises(ValueError,match='reviews required'):ImmutableSource(package,COMMIT,assets,required_assets=set(assets),git=git)
    else:
        check=ImmutableSource(package,COMMIT,assets,required_assets=set(assets),git=git)
        with pytest.raises(RuntimeError):check()


@pytest.mark.skipif(os.name!='posix',reason='POSIX symlink path proof on Linux')
def test_same_bytes_at_a_different_symlink_target_still_require_new_review(tmp_path):
    package,assets,git,asset=fixture(tmp_path)
    other=tmp_path/'other';other.write_bytes(asset.read_bytes())
    link=tmp_path/'asset-link';link.symlink_to(asset)
    assets['fixture_asset'][0]['path']=str(link)
    check=ImmutableSource(package,COMMIT,assets,required_assets=set(assets),git=git);assert check()
    link.unlink();link.symlink_to(other)
    with pytest.raises(RuntimeError,match='asset differs'):check()


def test_full_commit_and_exact_reviewed_roles_required_before_reads(tmp_path):
    package,assets,git,asset=fixture(tmp_path)
    with pytest.raises(ValueError,match='full reviewed commit'):ImmutableSource(package,'short',assets,required_assets=set(assets),git=git)
    with pytest.raises(ValueError,match='asset-role'):ImmutableSource(package,COMMIT,assets,required_assets=set(),git=git)
    changed=deepcopy(package);changed['host']='jetson'
    with pytest.raises(ValueError,match='package changed'):ImmutableSource(changed,COMMIT,assets,required_assets=set(assets),git=git)
