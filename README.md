# Grounded Physical Reasoning for Multimodal LLMs

> Research engineering for grounded multimodal reasoning with Qwen3-VL,
> parameter-efficient SFT, verifier diagnostics, and reproducible GRPO.

**Status:** Research in progress

**Current evidence level:** Engineering validation and internal evaluation

**Formal multi-seed PVR / paper claim:** Not yet available

**面向多模态大模型的证据接地与物理推理**——以结构损伤诊断为物理约束测试场,研究如何通过后训练让视觉-语言模型产出"有视觉证据支撑、物理上自洽、低幻觉"的诊断推理,而非泛泛的图像描述。

> **核心研究问题:** 多模态基础模型如何通过后训练,使其推理结论做到视觉可验证、物理一致、少幻觉?

## 动机

多模态大模型擅长流畅的图像描述,但诊断类任务要求比通用 captioning 更强的保证:

- 每条结论都应有**可见证据**支撑;
- 损伤类型、位置、范围、严重程度应**内部自洽**;
- 图像信息不足时,**不应编造**因果或物理解释;
- 评估应**分维度拆解**报告质量,而非依赖 BLEU/ROUGE 这类表面文本重合度。

结构损伤诊断是一个合适的物理约束测试场:证据视觉可验证、存在硬物理约束、幻觉失败案例有实际意义,且报告质量维度可以自然转化为强化学习的奖励信号。

## 项目进度

| 阶段 | 内容 | 状态 |
| --- | --- | --- |
| **M0 — 基座迁移 + 单图 SFT 基线** | 将 SDIGLM 式(VisualGLM/SAT)管线迁移到 Qwen3-VL-8B;转换多模态 SFT 数据;LoRA 微调 | ✅ **已完成**(全量数据转换 0 丢样;4 卡服务器训练;类别准确率 **99.05%**) |
| **M1 — Visual-CoT 双图版(分割先验)** | 原图 + U-Net 分割先验图共同输入 | ✅ **已完成**(类别准确率 **97.62%**,未优于 M0) |
| **类别准确率评估** | 210 张未参与训练的测试图(7 类 × 30),贪心解码 | ✅ **已完成**(详见[初步结果](#初步结果)) |
| **SDRQ 报告质量评估协议** | 将报告质量拆解为检测 / 完整性 / 正确性 / 忠实性 / 推理五个维度 | 🚧 **设计草案** —— 协议与槽位 schema 迭代中;severity 判据、裁判模型选型、专家标注尚未落地 |
| **M2-A — 生产奖励信号就绪** | 修订输出契约,验证真实组内奖励方差与 optimizer update | ✅ **工程验证完成** |
| **M2-B — 32-step standard-GRPO pilot** | Qwen3-VL-4B + EasyR1/Ray,双 GPU,单种子 | ✅ **Engineering GO**(非正式效果结论) |
| **M2-C — 多种子 256-step baseline** | 512/64/64 root-disjoint Super-CLEVR schedule | ⛔ **Blocked / 未执行训练** |

## 初步结果

**类别准确率**(测试集 210 张未参与训练的图,7 类各 30 张:混凝土裂缝 / 钢构件裂缝 / 孔洞 / 坑洞 / 锈蚀 / 剥落露筋 / 无缺陷;贪心解码 `do_sample=False`,三个模型评估参数完全一致):

| 模型 | 类别准确率 |
| --- | --- |
| 原版 SDIGLM(VisualGLM/ChatGLM2-6B) | 95.24% |
| **M0:Qwen3-VL-8B + LoRA SFT(单图)** | **99.05%**(208/210) |
| **M1:+ Visual-CoT 分割先验(双图)** | **97.62%**(205/210) |

分项数字与评估协议见 [docs/results.md](docs/results.md)。当前观察:

1. M0 在该 210 张内部留出集上的数值高于原版(95.24% → 99.05%);
2. M1 比 M0 少正确 3 张,不能声称分割先验提升了类别准确率;
3. 仅相差 3 张不足以证明分割先验有效或无效,且类别准确率不测量报告质量或物理推理。

因此本项目的主战场转向**描述质量与推理质量**——原 SDIGLM 工作未对此做定量评估。这正是 SDRQ 协议与 M2 奖励设计要解决的问题。

## M2 工程验证

### 生产奖励信号就绪

原始输出契约下,64 个 generation 的 format/static/overall 接受数为
`26/0/0`;`fewshot_v1` 后为 `62/8/2`。选定的真实 `n=8` prompt group
出现 2/8 overall accepts、4 个不同响应和真实组内奖励方差。完成 zero-step
control 与一次真实 optimizer update。

这证明工程训练信号可用,不证明方法优于基线。

### 单种子 32-step standard-GRPO pilot

在 Super-CLEVR 上基于 Qwen3-VL-4B + EasyR1/Ray 完成:

- 32 个 registered optimizer steps,其中 12/32 actionable;
- checkpoint `0/1/4/8/16/32`;
- step 16 全状态恢复,下一步准确从 step 17 开始;
- 1,328/1,328 条在线 generation 离线精确回放;
- step 32 format 155/160(0.96875)。

改善集中在 `probe_validation`。冻结的 `model_selection` 未改善:

| Frozen slice / metric | Start | End |
| --- | ---: | ---: |
| `probe_validation` overall accepts | 3 | 13 |
| `probe_validation` static accepts | 8 | 25 |
| `model_selection` overall accepts | 0 | 0 |
| `model_selection` accuracy | 72/80 | 69/80 |
| `model_selection` format | 79/80 | 75/80 |
| `model_selection` static | 1/80 | 0/80 |

因此该 pilot 只登记为 **engineering GO**,不能写成“GRPO 提升了泛化或
推理能力”。

### 多种子 baseline(阻塞/未执行)

已完成 640 个 Super-CLEVR root 的哈希验证与物化,并冻结
`512 policy_train / 64 probe_validation / 64 model_selection` 的
root-disjoint schedule。seeds 43/44/45、每 seed 256 steps 与正式 PVR
对照仍是预注册计划,当前训练因资源策略门禁处于 blocked 状态。

## 仓库结构

```text
.
|-- docs/
|   |-- project_overview.md           # M0 / M1 / M2 方法阶段
|   |-- sdrq_protocol.md              # SDRQ 协议(设计草案)
|   |-- results.md                    # 当前进度与实验证据(loss 曲线、分项准确率、失败案例)
|   `-- assets/loss_curves.png        # M0/M1 真实训练 loss 曲线
|-- examples/
|   |-- example_qwen_record.json      # 多模态指令数据格式
|   `-- example_eval_records.json     # SDRQ 评估输入格式(草案)
|-- scripts/
|   |-- convert_sdiglm_to_qwen.py     # SDIGLM/VisualGLM 数据 -> Qwen messages 格式(M0/M1 实际使用)
|   |-- train_qwen3vl_sft.py          # M0/M1 实际训练脚本(脱敏:路径改为环境变量)
|   |-- run_sft.sh                    # 4 卡 DDP 启动脚本
|   `-- run_sdrq_eval.py              # SDRQ 草案打分的演示脚本
|-- src/sdrq/                         # 草案打分辅助代码(纯标准库)
|-- tests/                            # 转换脚本与草案指标的单元测试
`-- pyproject.toml
```

## 快速开始

```bash
pip install -e .

# 将 VisualGLM 式微调数据转换为 Qwen messages 格式(M0 管线步骤;--prior-dir 生成 M1 双图数据)
python scripts/convert_sdiglm_to_qwen.py --input data/train.jsonl --output data/train_qwen.json

# 4 卡 LoRA SFT(需自备数据与 GPU;路径经 MODEL_PATH / DATA_PATH / OUTPUT_DIR 环境变量配置)
bash scripts/run_sft.sh

# 在自带示例上演示 SDRQ 草案打分
python scripts/run_sdrq_eval.py examples/example_eval_records.json

# 运行测试
pytest
```

`src/sdrq` 包刻意只依赖 Python 标准库,无需模型运行时和私有数据即可阅读、验证评估设计。它是协议的**草案参考实现**,不是定稿的 benchmark。

## 本仓库不包含的内容

私有数据集与图像、模型权重与 checkpoint、原始服务器日志与操作控制器、
服务器地址和授权记录、未发表的合作方材料。

GRPO 数据为经过核验的聚合工程证据;在研究协议完成前,操作性训练材料保持私有。

## 结论边界

本仓库当前展示的是研究工程进展。测试、smoke run、checkpoint 恢复和精确
回放本身不能建立科学有效性。当前明确**不声称**:

- GRPO 或 PVR 优于既有 baseline;
- 多种子稳健性;
- 跨数据集或结构损伤泛化;
- 正式 PVR 有效性;
- 论文级统计显著性。

```text
LOCAL_ENGINEERING_VALIDATION_ONLY
NO_GO_FOR_FORMAL_PVR_OR_PAPER_CLAIMS
```

## 作者

**Zizheng Rui** · Harbin Institute of Technology · [@richray666](https://github.com/richray666)

## 许可证

[MIT](LICENSE)
