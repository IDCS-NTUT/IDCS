
import json
import pytest
from pc.egl_device import device_index_for_render_node, sealed_render_node

def test_device_selection_follows_render_node_when_enumeration_changes():
    assert device_index_for_render_node('/dev/dri/renderD128', nodes=['/dev/dri/renderD129',None,'/dev/dri/renderD128'])==2
    assert device_index_for_render_node('/dev/dri/renderD128', nodes=['/dev/dri/renderD128','/dev/dri/renderD129'])==0
    for nodes in [[],[None,'/dev/dri/renderD129'],['/dev/dri/renderD128','/dev/dri/renderD128']]:
        with pytest.raises(RuntimeError):device_index_for_render_node('/dev/dri/renderD128',nodes=nodes)
    for node in ['1','/dev/dri/card0','/dev/dri/renderD128 extra',None]:
        with pytest.raises(ValueError):device_index_for_render_node(node,nodes=[])

def test_host_requires_no_selection_by_default_and_reads_sealed_choice(tmp_path):
    path=tmp_path/'host-context.json'
    assert sealed_render_node(path) is None
    path.write_text(json.dumps(dict(gl_render_node='/dev/dri/renderD128')))
    assert sealed_render_node(path)=='/dev/dri/renderD128'


def test_sealed_renderer_checks_pci_identity_after_boot_node_renumbering(tmp_path):
    path=tmp_path/'host-context.json'
    path.write_text(json.dumps(dict(gl_render_node='/dev/dri/renderD128',gl_render_pci_address='0000:03:00.0')))
    root=tmp_path/'drm';device=root/'renderD128/device';device.parent.mkdir(parents=True)
    expected=tmp_path/'pci/0000:03:00.0';expected.mkdir(parents=True)
    device.symlink_to(expected,target_is_directory=True)
    assert sealed_render_node(path,drm_sysfs=root)=='/dev/dri/renderD128'
    device.unlink();other=tmp_path/'pci/0000:c5:00.0';other.mkdir()
    device.symlink_to(other,target_is_directory=True)
    with pytest.raises(RuntimeError,match='different PCI'):sealed_render_node(path,drm_sysfs=root)
    device.unlink()
    with pytest.raises(FileNotFoundError):sealed_render_node(path,drm_sysfs=root)
