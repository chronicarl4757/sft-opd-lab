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
from .data import encode_prompt, load_splits, make_loader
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
            pids = encode_prompt(tok, ex["prompt_messages"])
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
    print(f"[eval] data ready: heldout={len(splits['heldout'])} demo={len(splits['demo'])}",
          flush=True)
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
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    Path(cfg["out"]["metrics"]).parent.mkdir(parents=True, exist_ok=True)
    Path(cfg["out"]["metrics"]).write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False))

    lines = ["# 生成对照表（greedy decoding）\n"]
    for i, ex in enumerate(splits["demo"]):
        prompt_text = ex["prompt_messages"][-1]["content"]
        lines.append(f"## 样本 {i + 1}\n")
        lines.append(f"**Prompt**：{prompt_text}\n")
        for name in ("base", "sft", "opd"):
            lines.append(f"**{name.upper()}**：{samples[name][i]}\n")
    Path(cfg["out"]["samples"]).write_text("\n".join(lines))
    print(f"[eval] wrote {cfg['out']['metrics']} and {cfg['out']['samples']}",
          flush=True)


if __name__ == "__main__":
    main()
