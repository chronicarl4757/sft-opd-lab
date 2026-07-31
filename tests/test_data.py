"""数据格式化/掩码/切分测试（需联网下 tokenizer 与数据集）。
Run: uv run pytest tests/test_data.py -v"""
import pytest

from src.common import load_tokenizer
from src.data import collate, format_example, load_splits

MODEL = "HuggingFaceTB/SmolLM2-135M"


@pytest.fixture(scope="module")
def tok():
    return load_tokenizer(MODEL)


def test_format_masks_prompt_only(tok):
    msgs = [{"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"}]
    ex = format_example(msgs, tok, 512)
    assert ex is not None
    assert len(ex["input_ids"]) == len(ex["labels"])
    n_masked = sum(1 for x in ex["labels"] if x == -100)
    assert 0 < n_masked < len(ex["labels"])
    assert ex["labels"][-1] != -100  # 末尾是回答段（含结束符）


def test_format_rejects_bad_examples(tok):
    assert format_example([{"role": "user", "content": "hi"}], tok, 512) is None
    long_msgs = [{"role": "user", "content": "word " * 5000},
                 {"role": "assistant", "content": "ok"}]
    assert format_example(long_msgs, tok, 64) is None


def test_collate_padding(tok):
    batch = [{"input_ids": [1, 2, 3], "labels": [-100, 2, 3]},
             {"input_ids": [4, 5], "labels": [-100, 5]}]
    out = collate(batch, pad_id=0)
    assert out["input_ids"].shape == (2, 3)
    assert out["labels"][1].tolist() == [-100, 5, -100]
    assert out["attention_mask"][1].tolist() == [1, 1, 0]


def test_splits_sizes_and_reproducibility(tok):
    cfg = {"name": "HuggingFaceH4/no_robots", "n_train": 8,
           "n_heldout": 4, "n_demo": 2, "max_len": 512}
    a = load_splits(tok, cfg, seed=42)
    b = load_splits(tok, cfg, seed=42)
    assert len(a["train"]) == 8 and len(a["heldout"]) == 4 and len(a["demo"]) == 2
    assert a["train"][0]["input_ids"] == b["train"][0]["input_ids"]
    c = load_splits(tok, cfg, seed=1)
    assert a["train"][0]["input_ids"] != c["train"][0]["input_ids"]
