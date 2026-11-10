import pytest

from tools.nvdcf_replay_bench import VARIANTS, write_variant


def test_every_variant_renders_its_overrides_and_keeps_comments(tmp_path):
    for name, overrides in VARIANTS.items():
        path = tmp_path / f"{name}.yml"
        write_variant(overrides, path)
        lines = path.read_text().splitlines()
        for key, value in overrides.items():
            assert any(line.strip().startswith(f"{key.split('.')[1]}: {value}") for line in lines), (name, key)
        assert any("#" in line for line in lines)


def test_unknown_tracker_key_is_refused(tmp_path):
    with pytest.raises(ValueError, match="not found"):
        write_variant({"TargetManagement.noSuchKey": 1}, tmp_path / "x.yml")
