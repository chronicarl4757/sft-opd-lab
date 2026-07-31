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
from .data import collate, encode_prompt, load_splits, make_loader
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
            pids = encode_prompt(tok, msgs)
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
    print(f"[opd] data ready: train={len(splits['train'])}", flush=True)
    prompts = [x["prompt_messages"] for x in splits["train"]][: cfg["data"]["opd_prompts"]]
    eos_ids = template_eos_ids(tok)

    model = load_student(cfg["student"], cfg["lora"], adapter=cfg["adapter_init"],
                         grad_ckpt=cfg["train"].get("grad_ckpt", False))
    teacher = load_teacher(cfg["teacher"])
    print("[opd] models loaded", flush=True)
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
