"""no_robots 数据集：加载、chat 模板格式化、prompt 掩码、切分、collate。

token 化策略：prompt 段与回答段分别 tokenize 再拼接（避免整串 tokenize 时
BPE 跨边界合并导致 prompt 不再是 full 的前缀）。回答段末尾追加 <|im_end|>，
让模型学会收尾。

load_splits 结果按（数据集/尺寸/max_len/seed/tokenizer）哈希缓存到 data/cache/，
三个阶段（sft/opd/evaluate）共享，避免重复 tokenize。
"""
import hashlib
import json
from pathlib import Path

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader


def encode_prompt(tokenizer, messages) -> list:
    """apply_chat_template(add_generation_prompt=True) → list[int]。

    兼容 transformers v4（返回 list[int]）与 v5（返回 BatchEncoding，可能带 batch 维）。
    """
    out = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    ids = out["input_ids"] if hasattr(out, "keys") else out
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return ids


def format_example(messages, tokenizer, max_len: int):
    """对话 → {input_ids, labels}；仅最后一条 assistant 消息计 loss。不可用返回 None。"""
    if not messages or messages[-1]["role"] != "assistant":
        return None
    prompt_ids = encode_prompt(tokenizer, messages[:-1])
    answer_ids = tokenizer(messages[-1]["content"], add_special_tokens=False)["input_ids"]
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        answer_ids = answer_ids + [im_end]
    if not answer_ids:
        return None
    input_ids = prompt_ids + answer_ids
    if len(input_ids) > max_len:
        return None
    labels = [-100] * len(prompt_ids) + answer_ids
    return {"input_ids": input_ids, "labels": labels}


def _cache_path(tokenizer, data_cfg: dict, seed: int) -> Path:
    key = json.dumps({
        "name": data_cfg["name"], "max_len": data_cfg["max_len"],
        "sizes": [data_cfg["n_train"], data_cfg["n_heldout"], data_cfg["n_demo"]],
        "seed": seed, "tok": tokenizer.name_or_path,
    }, sort_keys=True)
    h = hashlib.sha1(key.encode()).hexdigest()[:12]
    return Path("data/cache") / f"splits-{h}.json"


def load_splits(tokenizer, data_cfg: dict, seed: int) -> dict:
    """返回 train / heldout / demo 三个互不重叠的切片（顺序洗牌后连续切）。带磁盘缓存。"""
    cache = _cache_path(tokenizer, data_cfg, seed)
    if cache.exists():
        return json.loads(cache.read_text())
    ds = load_dataset(data_cfg["name"], split="train").shuffle(seed=seed)
    need = data_cfg["n_train"] + data_cfg["n_heldout"] + data_cfg["n_demo"]
    examples = []
    for item in ds:
        ex = format_example(item["messages"], tokenizer, data_cfg["max_len"])
        if ex is not None:
            ex["prompt_messages"] = item["messages"][:-1]
            examples.append(ex)
        if len(examples) >= need:
            break
    if len(examples) < need:
        raise RuntimeError(f"有效样本不足: {len(examples)} < {need}")
    n_tr, n_hd = data_cfg["n_train"], data_cfg["n_heldout"]
    splits = {
        "train": examples[:n_tr],
        "heldout": examples[n_tr:n_tr + n_hd],
        "demo": examples[n_tr + n_hd:need],
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(splits))
    return splits


def collate(batch, pad_id: int) -> dict:
    maxlen = max(len(x["input_ids"]) for x in batch)
    input_ids, labels, attn = [], [], []
    for x in batch:
        n = len(x["input_ids"])
        pad = maxlen - n
        input_ids.append(x["input_ids"] + [pad_id] * pad)
        labels.append(x["labels"] + [-100] * pad)
        attn.append([1] * n + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids),
        "labels": torch.tensor(labels),
        "attention_mask": torch.tensor(attn),
    }


def make_loader(examples, batch_size: int, pad_id: int, shuffle: bool = True):
    return DataLoader(examples, batch_size=batch_size, shuffle=shuffle,
                      collate_fn=lambda b: collate(b, pad_id))
