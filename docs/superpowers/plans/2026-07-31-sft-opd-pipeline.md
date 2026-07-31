# SFT → OPD 全流程实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在本机（CPU）端到端跑通 SmolLM2-135M 的 SFT → OPD（on-policy 蒸馏）→ 评估全流程，产出简历级真实产物。

**Architecture:** 自定义训练循环（无 TRL 依赖）：data.py 产出「input_ids + 仅 assistant 段监督的 labels」；sft.py 做 LoRA 微调；opd.py 让学生自采样、教师（SmolLM2-360M-Instruct）逐 token 给广义 JSD 监督；evaluate.py 输出 NLL/教师-KL 三档对比与生成对照表。

**Tech Stack:** uv + torch(CPU) + transformers + peft + datasets + matplotlib + pytest。

**执行分工：** Task 1–4 → 子代理 A（地基+单测）；Task 5–7 → 子代理 B（训练脚本+冒烟）；Task 8 → 主会话后台执行（约 1.5–2h）；Task 9 → 子代理 C 或主会话（README 填真实数字）。

**Git 说明：** 本会话不执行任何 git commit/init（未经用户明确授权不做 git 变更），各 Task 末尾无 commit 步骤。

**规格对照：** `docs/superpowers/specs/2026-07-31-sft-opd-pipeline-design.md`

---

### Task 1: 项目骨架与依赖

**Files:**
- Create: `~/projects/sft-opd-lab/pyproject.toml`
- Create: `~/projects/sft-opd-lab/.gitignore`
- Create: `~/projects/sft-opd-lab/src/__init__.py`（空文件）

- [ ] **Step 1: 写 pyproject.toml**（torch 走 CPU 专用索引，避免下载 2.5GB CUDA 版）

```toml
[project]
name = "sft-opd-lab"
version = "0.1.0"
description = "SFT -> OPD (on-policy distillation) full pipeline on CPU"
requires-python = ">=3.11"
dependencies = [
    "torch>=2.4",
    "transformers>=4.56",
    "peft>=0.13",
    "datasets>=3.0",
    "matplotlib>=3.8",
    "pyyaml>=6.0",
    "numpy>=1.26",
]

[dependency-groups]
dev = ["pytest>=8.0"]

[tool.uv.sources]
torch = { index = "pytorch-cpu" }

[[tool.uv.index]]
name = "pytorch-cpu"
url = "https://download.pytorch.org/whl/cpu"
explicit = true

[tool.pytest.ini_options]
pythonpath = ["."]
testpaths = ["tests"]
```

- [ ] **Step 2: 写 .gitignore**

```
.venv/
__pycache__/
*.pyc
.pytest_cache/
results/ckpt/
```

- [ ] **Step 3: 安装并验证**

Run: `cd ~/projects/sft-opd-lab && uv sync && uv run python -c "import torch, transformers, peft, datasets, matplotlib, yaml; print(torch.__version__, 'cuda:', torch.cuda.is_available())"`
Expected: 打印版本号且 `cuda: False`（CPU 版 torch 正常）。若 transformers 报 `dtype` 参数弃用/改名，按其提示调整后记入手顺。

---

### Task 2: 蒸馏散度模块（TDD）

**Files:**
- Test: `~/projects/sft-opd-lab/tests/test_distill.py`
- Create: `~/projects/sft-opd-lab/src/distill.py`

- [ ] **Step 1: 写失败测试**

```python
"""广义 JSD 散度的数学性质测试。Run: uv run pytest tests/test_distill.py -v"""
import torch

from src.distill import forward_kl, generalized_jsd


def make_logits(seed=0, b=2, seq=5, v=50):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(b, seq, v, generator=g)


def test_identical_distributions_give_zero():
    x = make_logits()
    mask = torch.ones(x.shape[:2])
    assert generalized_jsd(x, x.clone(), mask=mask).item() < 1e-6
    assert forward_kl(x, x.clone(), mask=mask).item() < 1e-6


def test_jsd_nonnegative():
    s, t = make_logits(1), make_logits(2)
    mask = torch.ones(s.shape[:2])
    assert generalized_jsd(s, t, mask=mask).item() >= -1e-9


def test_jsd_symmetric_at_beta_half():
    s, t = make_logits(1), make_logits(2)
    mask = torch.ones(s.shape[:2])
    a = generalized_jsd(s, t, beta=0.5, mask=mask).item()
    b = generalized_jsd(t, s, beta=0.5, mask=mask).item()
    assert abs(a - b) < 1e-6


def test_higher_temperature_softens_raw_divergence():
    s, t = make_logits(1), make_logits(2)
    mask = torch.ones(s.shape[:2])
    raw1 = generalized_jsd(s, t, temperature=1.0, mask=mask, scale_t2=False).item()
    raw4 = generalized_jsd(s, t, temperature=4.0, mask=mask, scale_t2=False).item()
    assert raw4 < raw1


def test_mask_excludes_positions():
    s, t = make_logits(1, seq=6), make_logits(2, seq=6)
    mask = torch.ones(2, 6)
    mask[:, -1] = 0
    s2 = s.clone()
    s2[:, -1] += 100.0  # 只改被 mask 的位置，结果不应变化
    assert abs(generalized_jsd(s, t, mask=mask).item()
               - generalized_jsd(s2, t, mask=mask).item()) < 1e-5


def test_forward_kl_per_example_shape():
    s, t = make_logits(1), make_logits(2)
    mask = torch.ones(s.shape[:2])
    out = forward_kl(s, t, mask=mask, per_example=True)
    assert out.shape == (s.shape[0],)
```

- [ ] **Step 2: 确认失败**

Run: `cd ~/projects/sft-opd-lab && uv run pytest tests/test_distill.py -v`
Expected: FAIL（ModuleNotFoundError: src.distill）

- [ ] **Step 3: 实现 src/distill.py**

```python
"""蒸馏散度损失（纯函数，便于单测）。

广义 JSD：JSD_β(p_t‖p_s) = β·KL(p_t‖m) + (1-β)·KL(p_s‖m)，m = β·p_t + (1-β)·p_s。
β=0 → forward KL，β=1 → reverse KL，β=0.5 时对称。
"""
import torch
import torch.nn.functional as F


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.float()
    return (values * mask).sum() / mask.sum().clamp_min(1.0)


def generalized_jsd(student_logits, teacher_logits, beta=0.5, temperature=2.0,
                    mask=None, scale_t2=True):
    """logits 形状 (B, T, V)；mask (B, T) 为 1 的位置参与平均。

    scale_t2=True 时乘 T²（KD 标准梯度缩放约定，Hinton et al.）。
    """
    s = student_logits / temperature
    t = teacher_logits / temperature
    log_p_s = F.log_softmax(s, dim=-1)
    log_p_t = F.log_softmax(t, dim=-1)
    p_s, p_t = log_p_s.exp(), log_p_t.exp()
    m = beta * p_t + (1.0 - beta) * p_s
    log_m = m.clamp_min(1e-12).log()
    kl_t = (p_t * (log_p_t - log_m)).sum(-1)  # (B, T)
    kl_s = (p_s * (log_p_s - log_m)).sum(-1)
    jsd = beta * kl_t + (1.0 - beta) * kl_s
    jsd = _masked_mean(jsd, mask) if mask is not None else jsd.mean()
    if scale_t2:
        jsd = jsd * temperature ** 2
    return jsd


def forward_kl(student_logits, teacher_logits, temperature=1.0, mask=None,
               per_example=False):
    """诊断量：KL(p_teacher ‖ p_student)，逐 token。per_example=True 返回 (B,)。"""
    with torch.no_grad():
        log_p_s = F.log_softmax(student_logits / temperature, dim=-1)
        log_p_t = F.log_softmax(teacher_logits / temperature, dim=-1)
        kl = (log_p_t.exp() * (log_p_t - log_p_s)).sum(-1)  # (B, T)
        if mask is None:
            return kl.mean(dim=-1) if per_example else kl.mean()
        mask = mask.float()
        if per_example:
            return (kl * mask).sum(1) / mask.sum(1).clamp_min(1.0)
        return _masked_mean(kl, mask)
```

- [ ] **Step 4: 确认通过**

Run: `uv run pytest tests/test_distill.py -v`
Expected: 6 passed

---

### Task 3: 公共模块与配置（TDD）

**Files:**
- Test: `~/projects/sft-opd-lab/tests/test_config.py`
- Create: `~/projects/sft-opd-lab/src/common.py`
- Create: `~/projects/sft-opd-lab/configs/sft.yaml`
- Create: `~/projects/sft-opd-lab/configs/opd.yaml`
- Create: `~/projects/sft-opd-lab/configs/eval.yaml`

- [ ] **Step 1: 写失败测试**

```python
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
```

- [ ] **Step 2: 确认失败**

Run: `cd ~/projects/sft-opd-lab && uv run pytest tests/test_config.py -v`
Expected: FAIL（ModuleNotFoundError: src.common）

- [ ] **Step 3: 实现 src/common.py**

```python
"""共享基础设施：配置加载、模型/LoRA 装配、日志、随机种子、CPU 设置。"""
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_config(path: str, required=()) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    missing = [k for k in required if k not in cfg]
    if missing:
        raise KeyError(f"{path} 缺少必填字段: {missing}")
    return cfg


def apply_smoke(cfg: dict) -> dict:
    """把 cfg['smoke'] 按键深合并一层覆盖到 cfg 上，返回新 dict。"""
    cfg = dict(cfg)
    smoke = cfg.pop("smoke", None) or {}
    for k, v in smoke.items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k] = {**cfg[k], **v}
        else:
            cfg[k] = v
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def setup_cpu() -> None:
    torch.set_num_threads(os.cpu_count() or 1)


def mem_available_gb() -> float:
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) / 1e6
    except OSError:
        pass
    return -1.0


def load_tokenizer(name: str):
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def template_eos_ids(tok) -> list:
    """生成时应停止的 token：eos + ChatML 的 <|im_end|>。"""
    ids = {tok.eos_token_id}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        ids.add(im_end)
    return [i for i in ids if i is not None]


def load_student(name: str, lora_cfg: dict = None, adapter: str = None):
    """加载学生模型。lora_cfg 注入新 LoRA；adapter 加载已有 LoRA（可训练）。"""
    from peft import LoraConfig, PeftModel, get_peft_model

    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
    model.config.use_cache = False
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=True)
    elif lora_cfg:
        model = get_peft_model(model, LoraConfig(
            r=lora_cfg["r"], lora_alpha=lora_cfg["alpha"],
            lora_dropout=lora_cfg["dropout"], target_modules="all-linear",
            task_type="CAUSAL_LM",
        ))
    if adapter or lora_cfg:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    return model


def load_teacher(name: str):
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


class JsonlLogger:
    def __init__(self, path: str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, record: dict) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def save_adapter(model, tokenizer, out_dir: str) -> None:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
```

- [ ] **Step 4: 写三份配置**

`configs/sft.yaml`:

```yaml
seed: 42
student: HuggingFaceTB/SmolLM2-135M
data:
  name: HuggingFaceH4/no_robots
  n_train: 2000
  n_heldout: 200
  n_demo: 20
  max_len: 512
lora:
  r: 16
  alpha: 32
  dropout: 0.05
train:
  batch_size: 2
  grad_accum: 8
  lr: 1.0e-4
  warmup_steps: 10
  epochs: 2
  max_steps: null
  log_every: 10
  ckpt_every: 100
  out_dir: results/ckpt/sft
  log_file: results/logs/sft.jsonl
smoke:
  data:
    n_train: 64
  train:
    epochs: 1
    max_steps: 20
    ckpt_every: 1000
    log_every: 5
```

`configs/opd.yaml`:

```yaml
seed: 42
student: HuggingFaceTB/SmolLM2-135M
teacher: HuggingFaceTB/SmolLM2-360M-Instruct
adapter_init: results/ckpt/sft/final
data:
  name: HuggingFaceH4/no_robots
  n_train: 2000
  n_heldout: 200
  n_demo: 20
  max_len: 512
  opd_prompts: 512
lora:
  r: 16
  alpha: 32
  dropout: 0.05
gen:
  max_new_tokens: 96
  temperature: 0.9
  top_p: 0.95
distill:
  beta: 0.5
  temperature: 2.0
  onpolicy_prob: 0.5
train:
  micro_batch: 2
  grad_accum: 4
  lr: 5.0e-5
  steps: 70
  log_every: 5
  out_dir: results/ckpt/opd
  log_file: results/logs/opd.jsonl
smoke:
  data:
    n_train: 64
    opd_prompts: 32
  gen:
    max_new_tokens: 64
  train:
    steps: 8
    log_every: 2
```

`configs/eval.yaml`:

```yaml
seed: 42
student: HuggingFaceTB/SmolLM2-135M
teacher: HuggingFaceTB/SmolLM2-360M-Instruct
adapters:
  sft: results/ckpt/sft/final
  opd: results/ckpt/opd/final
data:
  name: HuggingFaceH4/no_robots
  n_train: 2000
  n_heldout: 200
  n_demo: 20
  max_len: 512
gen:
  max_new_tokens: 128
out:
  metrics: results/metrics.json
  samples: results/samples.md
smoke:
  data:
    n_train: 64
    n_heldout: 16
    n_demo: 4
  gen:
    max_new_tokens: 64
```

- [ ] **Step 5: 确认通过**

Run: `uv run pytest tests/test_config.py -v`
Expected: 3 passed

---

### Task 4: 数据模块（TDD）

**Files:**
- Test: `~/projects/sft-opd-lab/tests/test_data.py`
- Create: `~/projects/sft-opd-lab/src/data.py`

说明：测试会联网下载 SmolLM2 tokenizer（数 MB）与 no_robots 数据集（约 11MB，HF 缓存只下一次）。

- [ ] **Step 1: 写失败测试**

```python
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
```

- [ ] **Step 2: 确认失败**

Run: `uv run pytest tests/test_data.py -v`
Expected: FAIL（ModuleNotFoundError: src.data）

- [ ] **Step 3: 实现 src/data.py**

```python
"""no_robots 数据集：加载、chat 模板格式化、prompt 掩码、切分、collate。

token 化策略：prompt 段与回答段分别 tokenize 再拼接（避免整串 tokenize 时
BPE 跨边界合并导致 prompt 不再是 full 的前缀）。回答段末尾追加 <|im_end|>，
让模型学会收尾。
"""
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader


def format_example(messages, tokenizer, max_len: int):
    """对话 → {input_ids, labels}；仅最后一条 assistant 消息计 loss。不可用返回 None。"""
    if not messages or messages[-1]["role"] != "assistant":
        return None
    prompt_ids = tokenizer.apply_chat_template(
        messages[:-1], tokenize=True, add_generation_prompt=True)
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


def load_splits(tokenizer, data_cfg: dict, seed: int) -> dict:
    """返回 train / heldout / demo 三个互不重叠的切片（顺序洗牌后连续切）。"""
    ds = load_dataset(data_cfg["name"], split="train_sft").shuffle(seed=seed)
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
    return {
        "train": examples[:n_tr],
        "heldout": examples[n_tr:n_tr + n_hd],
        "demo": examples[n_tr + n_hd:need],
    }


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
```

- [ ] **Step 4: 确认通过**

Run: `uv run pytest tests/test_data.py -v`
Expected: 4 passed（首次会下载 tokenizer 与数据集）

---

### Task 5: SFT 训练脚本 + 冒烟

**Files:**
- Create: `~/projects/sft-opd-lab/src/sft.py`

- [ ] **Step 1: 实现 src/sft.py**

```python
"""SFT：仅对 assistant token 计算交叉熵的 LoRA 微调。

Run: uv run python -m src.sft --config configs/sft.yaml [--smoke]
"""
import argparse
import math
import time

import torch

from .common import (JsonlLogger, apply_smoke, load_config, load_student,
                     load_tokenizer, mem_available_gb, save_adapter, set_seed,
                     setup_cpu)
from .data import load_splits, make_loader


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config, required=("seed", "student", "data", "lora", "train"))
    if args.smoke:
        cfg = apply_smoke(cfg)
    set_seed(cfg["seed"])
    setup_cpu()
    print(f"[sft] MemAvailable: {mem_available_gb():.1f} GB", flush=True)

    tok = load_tokenizer(cfg["student"])
    splits = load_splits(tok, cfg["data"], cfg["seed"])
    tcfg = cfg["train"]
    loader = make_loader(splits["train"], tcfg["batch_size"], tok.pad_token_id)
    model = load_student(cfg["student"], cfg["lora"])
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"[sft] trainable params: {sum(p.numel() for p in trainable):,}", flush=True)
    opt = torch.optim.AdamW(trainable, lr=tcfg["lr"])

    steps_per_epoch = math.ceil(len(loader) / tcfg["grad_accum"])
    total_steps = tcfg["max_steps"] or steps_per_epoch * tcfg["epochs"]
    warmup = max(1, tcfg["warmup_steps"])

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / warmup
        p = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, p)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    logger = JsonlLogger(tcfg["log_file"])
    model.train()
    step, micro, t0, run_loss = 0, 0, time.time(), 0.0
    done = False
    for _ in range(tcfg["epochs"]):
        if done:
            break
        for batch in loader:
            loss = model(**batch).loss / tcfg["grad_accum"]
            loss.backward()
            run_loss += loss.item()
            micro += 1
            if micro % tcfg["grad_accum"] == 0:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                step += 1
                if step % tcfg["log_every"] == 0:
                    rec = {"step": step, "loss": round(run_loss / tcfg["log_every"], 4),
                           "lr": sched.get_last_lr()[0],
                           "elapsed_s": round(time.time() - t0, 1)}
                    logger.log(rec)
                    print(f"[sft] {rec}", flush=True)
                    run_loss = 0.0
                if step % tcfg["ckpt_every"] == 0:
                    save_adapter(model, tok, f"{tcfg['out_dir']}/step-{step}")
                if step >= total_steps:
                    done = True
                    break
    save_adapter(model, tok, f"{tcfg['out_dir']}/final")
    print(f"[sft] saved -> {tcfg['out_dir']}/final", flush=True)


if __name__ == "__main__":
    main()
```

注意：loss 记账——每个 micro 的 loss 已除过 grad_accum，log_every 个优化步内的 run_loss 之和再除 log_every 即为平均 micro CE。

- [ ] **Step 2: 冒烟运行**（首次下载 SmolLM2-135M 约 0.5GB）

Run: `cd ~/projects/sft-opd-lab && uv run python -m src.sft --config configs/sft.yaml --smoke`
Expected: 20 步跑完无报错，loss 整体下降趋势，最后打印 `saved -> results/ckpt/sft/final`；`results/ckpt/sft/final/adapter_model.safetensors` 存在。若单步耗时 >8s 或内存不足，先把 smoke 的 batch_size 降为 1、grad_accum 升为 16 再记录。

---

### Task 6: OPD 训练脚本 + 冒烟

**Files:**
- Create: `~/projects/sft-opd-lab/src/opd.py`

- [ ] **Step 1: 实现 src/opd.py**

```python
"""OPD（On-Policy Distillation）：学生自采样，教师逐 token 分布监督（广义 JSD）。

每个 micro-batch 以概率 onpolicy_prob 走 on-policy 蒸馏，否则走 off-policy CE（防漂移）。
Run: uv run python -m src.opd --config configs/opd.yaml [--smoke]
"""
import argparse
import random
import time

import torch

from .common import (JsonlLogger, apply_smoke, load_config, load_student,
                     load_teacher, load_tokenizer, mem_available_gb,
                     save_adapter, set_seed, setup_cpu, template_eos_ids)
from .data import collate, load_splits, make_loader
from .distill import forward_kl, generalized_jsd


def loopy(loader):
    while True:
        for b in loader:
            yield b


def sample_onpolicy(model, tok, prompt_messages_batch, gen_cfg, eos_ids):
    """逐条采样学生回答，返回 [{input_ids, labels}]（labels 中 prompt 段为 -100）。

    生成段截断到首个结束符（含），其后的 pad 不参与训练。
    """
    was_training = model.training
    model.eval()
    model.config.use_cache = True
    seqs = []
    with torch.no_grad():
        for msgs in prompt_messages_batch:
            pids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
            out = model.generate(
                torch.tensor([pids]),
                max_new_tokens=gen_cfg["max_new_tokens"],
                do_sample=True,
                temperature=gen_cfg["temperature"],
                top_p=gen_cfg["top_p"],
                pad_token_id=tok.pad_token_id,
                eos_token_id=eos_ids,
            )
            full = out[0].tolist()
            plen = len(pids)
            gen = full[plen:]
            for i, t in enumerate(gen):
                if t in eos_ids:
                    gen = gen[: i + 1]
                    break
            seqs.append({"input_ids": full[:plen] + gen,
                         "labels": [-100] * plen + list(gen)})
    model.config.use_cache = False
    if was_training:
        model.train()
    return seqs


def distill_micro(model, teacher, seqs, tok, dcfg):
    """对一个 on-policy micro-batch 计算 JSD 损失与诊断 KL。返回 (loss, fwd_kl)。"""
    batch = collate(seqs, tok.pad_token_id)
    s_logits = model(input_ids=batch["input_ids"],
                     attention_mask=batch["attention_mask"]).logits
    with torch.no_grad():
        t_logits = teacher(input_ids=batch["input_ids"],
                           attention_mask=batch["attention_mask"]).logits
    s = s_logits[:, :-1]  # 位置 i 的 logits 预测 token i+1
    t = t_logits[:, :-1]
    mask = (batch["labels"][:, 1:] != -100).float()
    loss = generalized_jsd(s, t, beta=dcfg["beta"],
                           temperature=dcfg["temperature"], mask=mask)
    kl = forward_kl(s, t, mask=mask).item()
    return loss, kl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config,
                      required=("seed", "student", "teacher", "data", "lora",
                                "gen", "distill", "train"))
    if args.smoke:
        cfg = apply_smoke(cfg)
    set_seed(cfg["seed"])
    setup_cpu()
    print(f"[opd] MemAvailable: {mem_available_gb():.1f} GB", flush=True)

    tok = load_tokenizer(cfg["student"])
    splits = load_splits(tok, cfg["data"], cfg["seed"])
    prompts = [x["prompt_messages"] for x in splits["train"]][: cfg["data"]["opd_prompts"]]
    eos_ids = template_eos_ids(tok)

    model = load_student(cfg["student"], cfg["lora"], adapter=cfg["adapter_init"])
    teacher = load_teacher(cfg["teacher"])
    tcfg, dcfg, gcfg = cfg["train"], cfg["distill"], cfg["gen"]
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=tcfg["lr"])
    rng = random.Random(cfg["seed"])
    logger = JsonlLogger(tcfg["log_file"])
    off_iter = iter(loopy(make_loader(splits["train"], tcfg["micro_batch"],
                                      tok.pad_token_id)))

    model.train()
    t0 = time.time()
    for step in range(1, tcfg["steps"] + 1):
        opt.zero_grad()
        agg = {"jsd": [], "ce": [], "fwd_kl": []}
        for _ in range(tcfg["grad_accum"]):
            if rng.random() < dcfg["onpolicy_prob"]:
                pbatch = [prompts[rng.randrange(len(prompts))]
                          for _ in range(tcfg["micro_batch"])]
                seqs = sample_onpolicy(model, tok, pbatch, gcfg, eos_ids)
                loss, kl = distill_micro(model, teacher, seqs, tok, dcfg)
                agg["jsd"].append(loss.item())
                agg["fwd_kl"].append(kl)
            else:
                loss = model(**next(off_iter)).loss
                agg["ce"].append(loss.item())
            (loss / tcfg["grad_accum"]).backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        if step % tcfg["log_every"] == 0:
            rec = {"step": step, "elapsed_s": round(time.time() - t0, 1)}
            for k, v in agg.items():
                if v:
                    rec[k] = round(sum(v) / len(v), 4)
            logger.log(rec)
            print(f"[opd] {rec}", flush=True)
    save_adapter(model, tok, f"{tcfg['out_dir']}/final")
    print(f"[opd] saved -> {tcfg['out_dir']}/final", flush=True)


if __name__ == "__main__":
    main()
```

注意：`sample_onpolicy` 内临时 `model.eval() + use_cache=True`，返回前恢复 train 态；梯度检查点只在带梯度的前向生效，与 generate 不冲突。

- [ ] **Step 2: 冒烟运行**（首次下载 SmolLM2-360M-Instruct 约 0.7GB；依赖 Task 5 的 `results/ckpt/sft/final`）

Run: `cd ~/projects/sft-opd-lab && uv run python -m src.opd --config configs/opd.yaml --smoke`
Expected: 8 步无报错，日志里同时出现 `jsd` 与 `ce` 记录，最后 `saved -> results/ckpt/opd/final`。

---

### Task 7: 评估 + 曲线 + 端到端脚本

**Files:**
- Create: `~/projects/sft-opd-lab/src/evaluate.py`
- Create: `~/projects/sft-opd-lab/src/curves.py`
- Create: `~/projects/sft-opd-lab/scripts/run_all.sh`

- [ ] **Step 1: 实现 src/evaluate.py**

```python
"""评估：留出集 NLL 三档对比 + 与教师的 forward KL + 固定 prompt 生成对照表。

Run: uv run python -m src.evaluate --config configs/eval.yaml [--smoke]
"""
import argparse
import gc
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from .common import (apply_smoke, load_config, load_student, load_teacher,
                     load_tokenizer, set_seed, setup_cpu, template_eos_ids)
from .data import load_splits, make_loader
from .distill import forward_kl


def nll_and_teacher_kl(model, teacher, examples, pad_id, batch_size=2):
    """返回 (样本平均 NLL, 样本平均 forward-KL-to-teacher)，仅统计 assistant 段。"""
    model.eval()
    nlls, kls = [], []
    loader = make_loader(examples, batch_size, pad_id, shuffle=False)
    with torch.no_grad():
        for batch in loader:
            logits = model(input_ids=batch["input_ids"],
                           attention_mask=batch["attention_mask"]).logits
            s_logits = logits[:, :-1]
            s_labels = batch["labels"][:, 1:]
            mask = (s_labels != -100).float()
            ce = F.cross_entropy(
                s_logits.reshape(-1, s_logits.size(-1)),
                s_labels.reshape(-1), reduction="none").reshape(s_labels.shape)
            per_ex_nll = (ce * mask).sum(1) / mask.sum(1).clamp_min(1.0)
            nlls.extend(per_ex_nll.tolist())
            t_logits = teacher(input_ids=batch["input_ids"],
                               attention_mask=batch["attention_mask"]).logits[:, :-1]
            kls.extend(forward_kl(s_logits, t_logits, mask=mask,
                                  per_example=True).tolist())
    return sum(nlls) / len(nlls), sum(kls) / len(kls)


def generate_answers(model, tok, demo, gen_cfg, eos_ids):
    model.eval()
    model.config.use_cache = True
    outs = []
    with torch.no_grad():
        for ex in demo:
            pids = tok.apply_chat_template(ex["prompt_messages"], tokenize=True,
                                           add_generation_prompt=True)
            out = model.generate(torch.tensor([pids]),
                                 max_new_tokens=gen_cfg["max_new_tokens"],
                                 do_sample=False,
                                 pad_token_id=tok.pad_token_id,
                                 eos_token_id=eos_ids)
            outs.append(tok.decode(out[0][len(pids):],
                                   skip_special_tokens=True).strip())
    model.config.use_cache = False
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config,
                      required=("seed", "student", "teacher", "data", "gen",
                                "out", "adapters"))
    if args.smoke:
        cfg = apply_smoke(cfg)
    set_seed(cfg["seed"])
    setup_cpu()

    tok = load_tokenizer(cfg["student"])
    splits = load_splits(tok, cfg["data"], cfg["seed"])
    teacher = load_teacher(cfg["teacher"])
    eos_ids = template_eos_ids(tok)

    variants = {"base": None, "sft": cfg["adapters"]["sft"], "opd": cfg["adapters"]["opd"]}
    metrics = {"n_heldout": len(splits["heldout"]),
               "heldout_nll": {}, "fwd_kl_to_teacher": {}}
    samples = {}
    for name, adapter in variants.items():
        print(f"[eval] === {name} ===", flush=True)
        model = load_student(cfg["student"], adapter=adapter)
        nll, kl = nll_and_teacher_kl(model, teacher, splits["heldout"],
                                     tok.pad_token_id)
        metrics["heldout_nll"][name] = round(nll, 4)
        metrics["fwd_kl_to_teacher"][name] = round(kl, 4)
        print(f"[eval] {name}: nll={nll:.4f} fwd_kl={kl:.4f}", flush=True)
        samples[name] = generate_answers(model, tok, splits["demo"],
                                         cfg["gen"], eos_ids)
        del model
        gc.collect()

    Path(cfg["out"]["metrics"]).parent.mkdir(parents=True, exist_ok=True)
    Path(cfg["out"]["metrics"]).write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False))

    lines = ["# 生成对照表（greedy decoding）\n"]
    for i, ex in enumerate(splits["demo"]):
        prompt_text = ex["prompt_messages"][-1]["content"]
        lines.append(f"## 样本 {i + 1}\n")
        lines.append(f"**Prompt**：{prompt_text}\n")
        for name in ("base", "sft", "opd"):
            lines.append(f"**{name.upper() if name != 'base' else 'BASE'}**："
                         f"{samples[name][i]}\n")
    Path(cfg["out"]["samples"]).write_text("\n".join(lines))
    print(f"[eval] wrote {cfg['out']['metrics']} and {cfg['out']['samples']}",
          flush=True)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: 实现 src/curves.py**

```python
"""训练曲线：读 results/logs/*.jsonl，输出 results/figures/*.png。

Run: uv run python -m src.curves
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_jsonl(path):
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def smooth(xs, k=5):
    return [sum(xs[max(0, i - k + 1):i + 1]) / len(xs[max(0, i - k + 1):i + 1])
            for i in range(len(xs))]


def plot(series, title, ylabel, out_path):
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 4))
    for xs, ys, label in series:
        (line,) = plt.plot(xs, ys, alpha=0.25)
        plt.plot(xs, smooth(ys), label=label, color=line.get_color())
    plt.xlabel("optimizer step")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[curves] wrote {out_path}")


def main():
    sft = read_jsonl("results/logs/sft.jsonl")
    if sft:
        plot([([r["step"] for r in sft], [r["loss"] for r in sft], "sft loss")],
             "SFT training loss", "loss", "results/figures/sft_loss.png")
    opd = read_jsonl("results/logs/opd.jsonl")
    loss_series, kl_series = [], []
    for key, label in (("jsd", "on-policy JSD (T^2 scaled)"), ("ce", "off-policy CE")):
        pts = [(r["step"], r[key]) for r in opd if r.get(key) is not None]
        if pts:
            loss_series.append(([p[0] for p in pts], [p[1] for p in pts], label))
    pts = [(r["step"], r["fwd_kl"]) for r in opd if r.get("fwd_kl") is not None]
    if pts:
        kl_series.append(([p[0] for p in pts], [p[1] for p in pts], "forward KL to teacher"))
    if loss_series:
        plot(loss_series, "OPD training", "loss", "results/figures/opd_loss.png")
    if kl_series:
        plot(kl_series, "OPD: forward KL to teacher", "KL", "results/figures/opd_kl.png")


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: 实现 scripts/run_all.sh**

```bash
#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
SMOKE=""
if [ "${1:-}" = "--smoke" ]; then SMOKE="--smoke"; fi
echo "== MemAvailable =="; grep MemAvailable /proc/meminfo
uv run python -m src.sft --config configs/sft.yaml $SMOKE
uv run python -m src.opd --config configs/opd.yaml $SMOKE
uv run python -m src.evaluate --config configs/eval.yaml $SMOKE
uv run python -m src.curves
echo "全部完成：results/ 下查看 metrics.json、samples.md、figures/"
```

`chmod +x scripts/run_all.sh`

- [ ] **Step 4: 端到端冒烟**

Run: `cd ~/projects/sft-opd-lab && bash scripts/run_all.sh --smoke`
Expected: 四阶段依次跑完无报错；`results/metrics.json` 含 base/sft/opd 三档 NLL 与 fwd_kl；`results/samples.md`、`results/figures/*.png` 生成。然后 `uv run pytest` 全绿。

---

### Task 8: 正式全流程运行（主会话后台执行）

- [ ] **Step 1: 确认内存余量**

Run: `grep MemAvailable /proc/meminfo`
Expected: ≥ 2.5GB；不足则提示用户关闭大程序后再跑。

- [ ] **Step 2: 清空冒烟产物后后台启动**

```bash
cd ~/projects/sft-opd-lab && rm -rf results && nohup bash scripts/run_all.sh > results_run.log 2>&1 &
```

（用 Bash run_in_background；预计 1.5–2h。SFT 约 250 步、OPD 70 步、评估约 20–40 min。）

- [ ] **Step 3: 监控**

每 15–20 min 看一眼 `results_run.log` 尾部与 `results/logs/*.jsonl`：loss 应整体下降；内存不足或报错时按规格第 12 节的降级旋钮调整（先降 batch）。

- [ ] **Step 4: 完成后核对产物清单**

`results/metrics.json`、`results/samples.md`、`results/figures/sft_loss.png`、`opd_loss.png`、`opd_kl.png`、`results/logs/{sft,opd}.jsonl`、`results/ckpt/{sft,opd}/final/` 全部存在。

---

### Task 9: 简历级 README + 最终验证

**Files:**
- Create: `~/projects/sft-opd-lab/README.md`

- [ ] **Step 1: 写 README.md**（数字必须来自真实 `results/metrics.json` 与日志，禁止编造）

骨架：项目一句话简介；架构 ASCII 图（data → SFT → OPD → eval）；方法两小节（SFT：assistant-only CE + LoRA；OPD：on-policy 采样 + 教师逐 token 广义 JSD + 50% off-policy CE 防漂移，对标 TRL GKDTrainer）；结果表（NLL 与 fwd_kl 三档、训练耗时、曲线图引用、samples.md 摘录 1–2 条）；复现命令（uv sync / pytest / run_all.sh [--smoke]）；资源开销（纯 CPU、峰值内存、总时长）；面试问答点（exposure bias、forward/reverse KL vs JSD、LoRA 原理、为什么 on-policy 优于纯 SFT 蒸馏）；局限与 GPU 放大指南（换配置到 Qwen2.5-7B 的思路，标注未实测）。

- [ ] **Step 2: 最终验证**（按 verification-before-completion 技能）

- `uv run pytest` 全绿
- `bash scripts/run_all.sh --smoke` 可从零复现
- README 中每个数字与 `results/metrics.json` / 日志一致
- `uv run python -c "from peft import PeftModel; ..."` 能加载 `results/ckpt/opd/final` 并生成一句话（证明 checkpoint 可用）

---

## 自查记录

- **规格覆盖**：规格 §4 目录 → Task 1–7；§5 数据 → Task 4；§6 模型/LoRA → Task 3 common.py；§7 SFT → Task 5；§8 OPD → Task 6；§9 评估 → Task 7；§10 测试 → Task 2/3/4 + run_all --smoke；§11 README → Task 9；§12 护栏 → Task 8 Step 1/3；§13 不做 → 计划中无 git/wandb/DPO 任务。覆盖完整。
- **占位符**：无 TBD/TODO，所有代码完整。
- **类型一致性**：`format_example` 返回 {input_ids, labels}；`load_splits` 附加 prompt_messages 键；`collate(seqs, pad_id)` 被 data/opd 共用；`generalized_jsd(student, teacher, beta, temperature, mask)` 与 `forward_kl(..., per_example)` 签名在测试、opd、evaluate 中一致；`load_student(name, lora_cfg=None, adapter=None)` 三处调用一致；`template_eos_ids` 在 common 定义、opd/evaluate 使用。eval.yaml 必填键与 evaluate.py 的 required 一致。
