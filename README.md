# Grounded Physical Reasoning for Multimodal LLMs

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
| **M1 — Visual-CoT 双图版(分割先验)** | 原图 + U-Net 分割先验图共同输入,聚焦损伤区域 | ✅ **已完成**(双图重训收敛更快;类别准确率 **97.62%**) |
| **类别准确率评估** | 210 张未参与训练的测试图(7 类 × 30),贪心解码 | ✅ **已完成**(详见[初步结果](#初步结果)) |
| **SDRQ 报告质量评估协议** | 将报告质量拆解为检测 / 完整性 / 正确性 / 忠实性 / 推理五个维度 | 🚧 **设计草案** —— 协议与槽位 schema 迭代中;severity 判据、裁判模型选型、专家标注尚未落地 |
| **M2 — 奖励引导的后训练(verl)** | 将 SDRQ 维度映射为奖励信号,基于 verl 搭建 RL 训练环境(GRPO 风格) | 📋 **计划中** —— 奖励形式仅有工作草图,**未确定**;verl 环境尚未搭建 |

## 初步结果

**类别准确率**(测试集 210 张未参与训练的图,7 类各 30 张:混凝土裂缝 / 钢构件裂缝 / 孔洞 / 坑洞 / 锈蚀 / 剥落露筋 / 无缺陷;贪心解码 `do_sample=False`,三个模型评估参数完全一致):

| 模型 | 类别准确率 |
| --- | --- |
| 原版 SDIGLM(VisualGLM/ChatGLM2-6B) | 95.24% |
| **M0:Qwen3-VL-8B + LoRA SFT(单图)** | **99.05%**(208/210) |
| **M1:+ Visual-CoT 分割先验(双图)** | **97.62%**(205/210) |

分项数字与评估协议见 [docs/results.md](docs/results.md)。两个关键发现:

1. **基座迁移本身已显著超越原版**(95.24% → 99.05%);
2. **类别准确率已接近天花板**:M0 与 M1 仅差 3 张图,属噪声量级,无法在该指标上区分 visual CoT 乃至后续 RL 的价值。

因此本项目的主战场转向**描述质量与推理质量**——原 SDIGLM 工作未对此做定量评估。这正是 SDRQ 协议与 M2 奖励设计要解决的问题。

## M2 奖励设计草图(未定稿)

目前考虑的奖励形式(权重与具体形式均待 M2 阶段消融确定):

```text
R = R_acc
  + I_acc * (beta * R_ground + gamma * R_phys + delta * R_causal)
  - lambda * R_hallucination
  - mu * R_overlong
```

门控项 `I_acc` 的设计意图:只有核心损伤判断正确时,才释放接地 / 物理 / 因果推理奖励,防止策略靠"流畅地解释一个错误诊断"骗取推理分。该门控是否经得起消融,是 M2 阶段的开放问题。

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

私有数据集与图像、模型权重与 checkpoint、服务器相关启动脚本、未发表的合作方材料。

## 作者

**Zizheng Rui** — 2023212969@stu.hit.edu.cn · Harbin Institute of Technology

## 许可证

[MIT](LICENSE)
