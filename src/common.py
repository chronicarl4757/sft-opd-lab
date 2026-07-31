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
    # 默认最多 8 线程，给桌面/其他程序留余量；可用 SFT_OPD_THREADS 环境变量覆盖
    n = int(os.environ.get("SFT_OPD_THREADS", min(os.cpu_count() or 1, 8)))
    torch.set_num_threads(n)


def mem_available_gb() -> float:
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) / 1e6
    except OSError:
        pass
    return -1.0


# SmolLM2-135M 基座模型的 tokenizer 不带 chat_template（词表里有 ChatML 特殊符），
# 这里补上与 SmolLM2-135M-Instruct 完全一致的 ChatML 模板，保证 apply_chat_template 可用。
CHATML_TEMPLATE = ("{% for message in messages %}{% if loop.first and messages[0]['role'] != 'system' %}"
                   "{{ '<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n' }}"
                   "{% endif %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}"
                   "{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}")


def load_tokenizer(name: str):
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if tok.chat_template is None:
        tok.chat_template = CHATML_TEMPLATE
    return tok


def template_eos_ids(tok) -> list:
    """生成时应停止的 token：eos + ChatML 的 <|im_end|>。"""
    ids = {tok.eos_token_id}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        ids.add(im_end)
    return [i for i in ids if i is not None]


def load_student(name: str, lora_cfg: dict = None, adapter: str = None,
                 grad_ckpt: bool = False):
    """加载学生模型。lora_cfg 注入新 LoRA；adapter 加载已有 LoRA（可训练）。

    grad_ckpt：135M 级别在 CPU 上不需要梯度检查点（省 ~25% 算力），大模型再开。
    """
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
    if (adapter or lora_cfg) and grad_ckpt:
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
