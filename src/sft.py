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
    print(f"[sft] data ready: train={len(splits['train'])}", flush=True)
    tcfg = cfg["train"]
    loader = make_loader(splits["train"], tcfg["batch_size"], tok.pad_token_id)
    model = load_student(cfg["student"], cfg["lora"],
                         grad_ckpt=tcfg.get("grad_ckpt", False))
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
