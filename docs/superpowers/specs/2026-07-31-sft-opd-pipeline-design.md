# SFT → OPD 全流程项目设计文档

日期：2026-07-31
状态：已确认（自动模式）
项目目录：`~/projects/sft-opd-lab`

修订记录（2026-07-31 实施期）：
- 本机实测 CPU 训练吞吐 ~73 tokens/s，为控制总时长 ≤2h：max_len 512→256、SFT 数据 2000→1500 条/1 epoch（188 步）、OPD 70→36 步、gen 96→64 tokens；关闭 135M 的梯度检查点（省 ~25% 算力）。
- 为保护本机交互体验：训练线程 cap 8（SFT_OPD_THREADS 可覆盖），全流程 nice 19。
- transformers 实际解析为 v5.14：apply_chat_template 返回 BatchEncoding，统一经 data.encode_prompt 适配；base tokenizer 无 chat_template，common.load_tokenizer 注入与 Instruct 版一致的 ChatML 模板。
- 网络实测：torch wheel 走阿里云镜像直链（官方 CDN 经代理仅 59KB/s）；HF 模型/数据集走代理（6.8MB/s）。
- load_splits 增加磁盘缓存（data/cache/），三阶段共享 tokenize 结果。

## 1. 背景与目标

为用户打造一个可写进简历的 LLM 后训练项目：在本机完整跑通 **SFT（监督微调）→ OPD（On-Policy Distillation，在线策略蒸馏）→ 评估** 全流程，产出真实、可复现、可展示的训练产物。

术语约定：OPD = On-Policy Distillation（在线策略蒸馏）：学生模型在自己采样生成的轨迹上，接受教师模型逐 token 的分布监督（散度损失），缓解离线 SFT 的 exposure bias。工业界对应实现：TRL `GKDTrainer` / `DistillationTrainer`。

成功标准：

1. `scripts/run_all.sh` 一条命令端到端跑通 数据 → SFT → OPD → 评估。
2. `results/` 下有真实产物：训练 loss 曲线 PNG、留出集 NLL 三档对比（base / +SFT / +OPD）、20 条固定 prompt 的三模型生成对照表。
3. 中文 README 达到简历项目水平：架构、方法、结果表、复现命令、面试问答点。
4. pytest 单测通过；训练脚本支持 `--smoke` 快速自检。

## 2. 环境约束（已勘察）

- GPU：NVIDIA MX550 2GB（Turing，无 tensor core），不适合训练 → **全程 CPU**。
- 内存：15GB 总量，可用约 3GB → 训练进程峰值须控制在 ~2.5GB 内。
- CPU：12 核，最高 4.7GHz。
- 磁盘：根分区余 21GB。
- 网络：huggingface.co 直连可达。
- 远程：SSH 配置里有 autodl 主机，但实例当前未开机（connection refused）→ 本期不用。
- 工具链：uv 0.10.10、Python 3.12、git 可用。

## 3. 方案选型

采用「小模型 × 真流程」：

- 学生：`HuggingFaceTB/SmolLM2-135M`（base），LoRA 微调。
- 教师：`HuggingFaceTB/SmolLM2-360M-Instruct`（冻结，仅前向）。
- 数据：`HuggingFaceH4/no_robots`（约 9500 条人工撰写指令数据，含 messages 格式与类别标签）。

放弃 GPU 大模型版（当前无可用 GPU；autodl 实例未开机且涉及费用决策）。
代码按可放大设计：换 yaml 配置即可切到 Qwen2.5-7B + 全量数据（README 给出放大指南，本期不实现不测试）。

## 4. 架构与目录

```
sft-opd-lab/
├── pyproject.toml              # uv 项目与依赖
├── README.md                   # 中文简历向文档
├── configs/
│   ├── sft.yaml                # SFT 阶段配置
│   ├── opd.yaml                # OPD 阶段配置
│   └── eval.yaml               # 评估配置
├── src/
│   ├── common.py               # 配置加载、模型/LoRA 装配、日志器、随机种子
│   ├── data.py                 # no_robots 加载、chat 模板格式化、掩码构造、切分
│   ├── sft.py                  # SFT 训练循环（assistant-only CE）
│   ├── opd.py                  # OPD 训练循环（on-policy 采样 + JSD 散度）
│   ├── distill.py              # 广义 JSD / KL 散度损失（纯函数，便于单测）
│   ├── evaluate.py             # 留出集 NLL 对比 + 固定 prompt 生成对照表
│   └── curves.py               # 从 logs/*.jsonl 画 loss 曲线
├── scripts/run_all.sh          # 端到端入口（--smoke 走快速自检）
├── tests/
│   ├── test_data.py            # 格式化与掩码正确性
│   ├── test_distill.py         # JSD 数学性质（非负、对称、相同分布为 0）
│   └── test_config.py          # 配置加载与字段校验
├── results/                    # 运行产物（logs/、figures/、samples.md、metrics.json）
└── docs/superpowers/specs/     # 本设计文档
```

模块边界：data.py 只产出「input_ids + labels(prompt 处 -100)」的标准样本；distill.py 只做纯张量散度计算；sft.py/opd.py 各自拥有训练循环，共享 common.py 的装配与日志。evaluate.py 只读 checkpoint 与数据，不改模型。

## 5. 数据设计

- 加载 `HuggingFaceH4/no_robots` 的 `train_sft` 划分（约 9500 条）。
- 统一转 SmolLM2 chat template（`tokenizer.apply_chat_template`）。token 化采用
  「prompt 段与回答段分别 tokenize 再拼接」：prompt_ids 由 `apply_chat_template(..., add_generation_prompt=True)`
  得到，answer_ids 由回答文本单独 tokenize 后追加 `<|im_end|>` id。
  （避免整串 tokenize 时 BPE 跨边界合并导致的 prefix 不一致问题。）
  labels 中 prompt 部分置 -100，仅 assistant 回答段（含结束符）计 loss。
- 过滤：token 化后总长 > 512 的样本丢弃（控制 CPU 训练成本）。
- 切分（seed=42 固定）：
  - 2000 条 → SFT 训练集
  - 200 条 → 留出评估集（NLL 对比用，训练不可见）
  - 20 条 prompt → 固定演示集（生成对照表用）：先从全量中剔除上述 2200 条，再从剩余池取前 20 条（同样 seed=42 洗牌后取），保证演示集既不属训练也不属评估
  - OPD 阶段 prompt 来源：SFT 训练集中再抽 512 条 prompt（只取 prompt，不用其参考回答做 CE 目标之外的用途）
- 类别分布不做分层抽样，保持自然分布（简单优先）。

## 6. 模型与 LoRA

- 学生：`SmolLM2-135M`，fp32，加载后注入 LoRA：
  - r=16, alpha=32, dropout=0.05，target 所有 attention/MLP 线性层（peft 默认 all-linear 风格）
  - 冻结 base 权重，只训 LoRA（约 1.7M 可训参数）
- 教师：`SmolLM2-360M-Instruct`，fp32，`eval()` + `torch.no_grad()`，仅前向。
- 两模型同族同 tokenizer，词表一致，可直接做逐 token 分布对齐。
- 梯度检查点开启；`torch.set_num_threads(12)`；`TOKENIZERS_PARALLELISM=false`。

内存估算：学生 0.54GB + LoRA 优化器 <0.1GB + 教师 1.4GB + 激活 <0.5GB ≈ 2.5GB 峰值。

## 7. SFT 阶段

配置（`configs/sft.yaml`）：

- max_len=512；per-device batch=2；grad_accum=8（等效 16）；lr=1e-4（cosine，warmup 10 步）；epochs=2（约 250 步）；AdamW。
- loss：标准 next-token CE，labels 掩码仅 assistant 段。
- 每 10 步写 `results/logs/sft.jsonl`（step, loss, lr, elapsed）；每 100 步存 checkpoint 到 `results/ckpt/sft/`。
- 结束保存 LoRA adapter：`results/ckpt/sft/final/`。

## 8. OPD 阶段

配置（`configs/opd.yaml`）：

- 起点：SFT final adapter。
- 每个优化步（等效 batch=8 条 prompt：micro_batch=2 × grad_accum=4）：
  1. **on-policy 子步**（概率 0.5）：学生 `generate`（do_sample, temperature=0.9, top_p=0.95, max_new_tokens=96）采样回答 → 教师与学生分别对「prompt+学生回答」前向取 logits → 广义 JSD(β=0.5) 逐 token 散度（温度 T=2.0，softmax 后计算，仅在学生回答段平均）。
     - micro_batch=2 的原因：词表 V≈49k，JSD 的 (B,T,V) 中间张量约每个 90MB（B=2,T≈224），计算图保留约 6–8 个 ≈ 0.6GB；B=4 会翻倍逼近内存红线。
  2. **off-policy 子步**（否则）：取 SFT 训练集一个 batch 做标准 assistant-only CE（防漂移、保底）。
- lr=5e-5；约 60–80 步；日志写 `results/logs/opd.jsonl`（step, jsd/ce, kl_forward 诊断量, elapsed）。
- 结束保存：`results/ckpt/opd/final/`。

广义 JSD 定义（β=0.5 时对称）：`JSD_β(p_teacher‖p_student) = β·KL(p_t‖m) + (1-β)·KL(p_s‖m)`，`m = β·p_t + (1-β)·p_s`。蒸馏温度 T 用于软化两个分布（logits/T）。

## 9. 评估设计（`configs/eval.yaml`）

- **NLL 三档对比**：base(135M) / +SFT / +OPD 在 200 条留出集上的平均 token NLL（仅 assistant 段，按样本求均值）。输出 `results/metrics.json`。
- **教师一致性指标**：三档模型在留出集上与教师分布的 forward KL（学生越接近教师越低）。这是 OPD 的直接优化目标，即使 NLL 变化不明显也能量化「学生向教师靠拢」。
- **生成对照表**：20 条固定 prompt，三个模型各自 generate（greedy，max_new_tokens=128），输出 `results/samples.md`（prompt / base / SFT / OPD 四栏）。
- **曲线**：`results/figures/sft_loss.png`、`opd_loss.png`（matplotlib，读 jsonl 日志）。

## 10. 测试设计

- `test_distill.py`：相同分布 JSD=0；JSD 非负；β=0.5 时交换参数对称；温度升高散度单调不增（软化性质抽查）。
- `test_data.py`：掩码边界正确（assistant 段之外全 -100）；超长样本被过滤；切分 sizes 与 seed 复现性。
- `test_config.py`：三份 yaml 可被加载且必填字段齐全；缺失字段报错。
- 冒烟：`scripts/run_all.sh --smoke`（数据 64 条、SFT 20 步、OPD 8 步、eval 8 条）验证端到端无错。

## 11. README 与简历产出

中文 README 包含：项目一句话简介、架构图（ASCII）、两阶段方法说明（SFT/OPD 原理各一段）、结果表（NLL 对比 + 定性样例摘录）、训练曲线图、复现命令（含 --smoke）、资源开销说明（CPU 全流程）、面试问答点（exposure bias、reverse KL vs forward KL vs JSD、LoRA 原理、为什么 on-policy）、GPU 放大指南。

## 12. 风险与护栏

- **内存 OOM**：峰值按 ~2.5GB 设计；若实际超限，降级旋钮依次：关梯度检查点→减小 batch→max_new_tokens 128→64。所有尺寸走 yaml，不改代码。
- **速度慢于预期**：先 smoke 测出单步耗时再定正式步数；若 SFT 单步 >8s，训练集 2000→1000。
- **TRL API 漂移**：不依赖 TRL，训练循环手写；peft/transformers 在 uv.lock 钉版本。
- **HF 下载失败**：README 注明 `HF_ENDPOINT=https://hf-mirror.com` 备用。
- **swap 已用满**：训练前打印可用内存，<2.5GB 时警告并提示关闭其他程序。

## 13. 明确不做（YAGNI）

- 不实现 DPO/ORPO/PPO（README 文字说明与本流程的关系即可）。
- 不做 GPU 代码路径的实测；不提供 wandb 等在线日志（本地 jsonl + matplotlib）。
- 不做多轮对话特殊优化、不做中文数据集（SmolLM2 英文向；方法叙述为中文）。
- 不发布模型到 Hub；不创建 git commit（留给用户决定）。

## 14. 复现命令（目标形态）

```bash
cd ~/projects/sft-opd-lab
uv sync
uv run pytest                          # 单测
bash scripts/run_all.sh --smoke        # 5 分钟端到端自检
bash scripts/run_all.sh                # 正式全流程（约 1.5–2h，CPU）
```
