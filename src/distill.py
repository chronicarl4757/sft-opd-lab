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
