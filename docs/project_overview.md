# 项目总览

## 研究问题

当前多模态大模型擅长流畅的视觉描述,但诊断类应用要求更严格的推理形式。一个可用的模型应能回答:

- 哪些可见证据支撑了该诊断?
- 哪些损伤属性存在、哪些不存在?
- 哪些结论不确定、不应被过度断言?
- 物理或因果解释是否合理?

本项目以结构损伤图像作为受控测试场来研究这些问题。该领域具备:视觉可验证的证据、硬物理约束、有实际意义的幻觉失败案例,以及可自然转化为奖励信号的报告质量维度。

## 方法阶段

### M0:单图 VLM 基线(已完成)

基线模型接收原始损伤图像,输出结构化的自然语言诊断报告。实现:在 Qwen3-VL-8B-Instruct 上做 LoRA SFT(训练脚本 [scripts/train_qwen3vl_sft.py](../scripts/train_qwen3vl_sft.py),4 卡 DDP 启动见 [scripts/run_sft.sh](../scripts/run_sft.sh)),训练数据由 [scripts/convert_sdiglm_to_qwen.py](../scripts/convert_sdiglm_to_qwen.py) 从 SDIGLM 式 VisualGLM 格式转换而来。

作用:确立损伤类型分类性能、识别常见幻觉模式、为报告质量评估提供基线。结果:在同一 210 张内部留出集上类别准确率为 99.05%,数值高于原版 SDIGLM 的 95.24%,详见 [results.md](results.md)。该结果不代表报告质量或跨数据集泛化。

### M1:Visual-CoT 分割先验双图版(已完成)

Visual-CoT 设定下,模型同时接收原图与 U-Net 分割先验图(转换脚本的 `--prior-dir` 生成双图数据)。分割先验作为视觉提示,引导注意力聚焦于可能的损伤区域。依据原 SDIGLM 论文,分割图与原图共同送入视觉编码器,而非仅做展示;Qwen3-VL 原生多图输入使该设定无需修改视觉架构。

结果:训练 loss 全程略低于单图基线(终值 0.133 vs 0.147,曲线见 [results.md](results.md));类别准确率 97.62%,比 M0 少正确 3 张。训练 loss 与该单一类别指标都不足以证明分割先验有效或无效,Visual-CoT 的价值仍需冻结的描述质量与推理质量评测。

### M2-A:生产奖励信号就绪(已完成,工程证据)

修订输出契约后,真实 `n=8` prompt group 出现组内奖励方差。完成 zero-step
control 与一次真实 optimizer update,证明训练链能够接收非零工程信号。

这项结果不构成方法优势、正式实验或论文结果。

### M2-B:单种子 32-step standard-GRPO(已完成,engineering GO)

在 Super-CLEVR 上基于 Qwen3-VL-4B + EasyR1/Ray 完成:

- 32 个 registered optimizer steps;
- checkpoint `0/1/4/8/16/32`;
- step 16 全状态恢复,下一步准确从 step 17 开始;
- 1,328/1,328 条在线 generation 离线精确回放;
- 12/32 steps 保留 actionable signal。

结果改善集中在 `probe_validation`;冻结的 `model_selection` overall 保持
`0 -> 0`,accuracy、format 和 static 还出现回落。因此此阶段只登记为
**engineering GO**,不能表述为“GRPO 提升推理能力或泛化”。

### M2-C:多种子 256-step baseline(数据已物化,训练阻塞)

已完成官方 Super-CLEVR source 的哈希验证和 640 个 root 的物化,并冻结
`512 policy_train / 64 probe_validation / 64 model_selection` 的
root-disjoint schedule。

seeds 43/44/45、每 seed 256 steps、step 128 -> 129 恢复和正式 PVR 对照
仍是预注册设计。当前训练因资源策略门禁处于 blocked 状态,尚未执行。

## 为什么这是一个机器学习研究项目

主要贡献不是一个结构巡检产品,而是面向多模态基础模型"证据接地的物理推理"的后训练与评估框架 —— 结构损伤领域是物理约束测试场,不是最终目的。

## 公开结论边界

```text
LOCAL_ENGINEERING_VALIDATION_ONLY
NO_GO_FOR_FORMAL_PVR_OR_PAPER_CLAIMS
```

在多种子长程训练、冻结对照与统计检验完成前,本项目不声称正式 PVR 增益、
泛化提升或论文级科学结论。
