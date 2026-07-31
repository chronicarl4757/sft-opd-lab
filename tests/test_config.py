"""配置加载与 smoke 覆盖测试。Run: uv run pytest tests/test_config.py -v"""
import pytest

from src.common import apply_smoke, load_config


def test_yaml_configs_loadable():
    cases = [
        ("configs/sft.yaml", ("seed", "student", "data", "lora", "train")),
        ("configs/opd.yaml", ("seed", "student", "teacher", "data", "lora", "gen", "distill", "train")),
        ("configs/eval.yaml", ("seed", "student", "teacher", "data", "gen", "out", "adapters")),
    ]
    for path, required in cases:
        cfg = load_config(path, required=required)
        for key in required:
            assert key in cfg


def test_missing_key_raises(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("seed: 1\n")
    with pytest.raises(KeyError):
        load_config(str(bad), required=("seed", "student"))


def test_apply_smoke_merges_one_level():
    cfg = {
        "data": {"n_train": 2000, "max_len": 512},
        "train": {"epochs": 2},
        "smoke": {"data": {"n_train": 64}, "train": {"epochs": 1}},
    }
    out = apply_smoke(cfg)
    assert out["data"] == {"n_train": 64, "max_len": 512}
    assert out["train"]["epochs"] == 1
    assert "smoke" not in out
