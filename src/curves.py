"""训练曲线：读 results/logs/*.jsonl，输出 results/figures/*.png。

Run: uv run python -m src.curves
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_jsonl(path: str) -> list[dict[str, float]]:
    """读取 JSONl 文件"""
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def smooth(xs: list[float]) -> list[float]:
    """平滑曲线"""
    if len(xs) == 0:
        return []
    k: int = 5
    return [sum(xs[max(0, i - k + 1):i + 1]) / len(xs[max(0, i - k + 1):i + 1])
            for i in range(len(xs))]



def plot(series: list[tuple[list[float], list[float], str]], title: str, ylabel: str, out_path: str):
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
             "SFT training loss curve", "loss", "results/figures/sft_loss.png")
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
        plot(loss_series, "OPD training loss", "loss", "results/figures/opd_loss.png")
    if kl_series:
        plot(kl_series, "OPD: forward KL to teacher", "KL", "results/figures/opd_kl.png")


if __name__ == "__main__":
    main()
