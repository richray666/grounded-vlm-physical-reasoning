# 当前进度与实验证据

> 实验在私有 4 卡 GPU 服务器上完成;原始数据、权重与日志不随仓库分发,
> 本页只记录可公开的结果摘要。计划中的内容明确标注为计划,不写成结果。

## 已完成:M0 数据管线与单图 SFT 基线

- 将 SDIGLM 式(VisualGLM/SAT)管线迁移到 Qwen3-VL-8B 基座。
- 用 `scripts/convert_sdiglm_to_qwen.py` 将全量微调数据(4272 条)转换为
  Qwen messages 格式,转换通过校验,**0 条丢样**。
- LoRA SFT 在 4 卡服务器完成(训练脚本脱敏版:
  [scripts/train_qwen3vl_sft.py](../scripts/train_qwen3vl_sft.py),
  启动脚本 [scripts/run_sft.sh](../scripts/run_sft.sh));仅训练约 0.5%
  参数,LoRA 挂载语言塔全部层的注意力 + MLP 投影
  (q/k/v/o/gate/up/down),视觉塔冻结,仅对 assistant 回复计算损失。

## 已完成:M1 Visual-CoT 双图版(分割先验)

依据原 SDIGLM 论文(arXiv 2504.11477),U-Net 分割图不只用于展示,而是与
原图一起送入视觉编码器作为 visual CoT(聚焦损伤区、抑制背景)。Qwen3-VL
原生支持单条消息多图,无需修改视觉架构,直接以双图输入复现该设定
(转换脚本 `--prior-dir` 生成 images=[原图, 分割先验] 的双图数据)。

## 训练 loss 曲线

两次训练均为 3 epoch / 201 步(数据来自 `trainer_state.json` 的真实日志):

![M0/M1 训练 loss 曲线](assets/loss_curves.png)

- M0(单图):loss 4.08 → 0.147;
- M1(双图):loss 4.05 → 0.133。
- 两条曲线几乎重合,M1 全程略低于 M0 —— 分割先验带来轻微的拟合优势,
  但差距很小,**不能仅凭训练 loss 断言 visual CoT 有效**,需要靠下游
  评估(尤其是描述质量维度)检验。

## 已完成:类别准确率评估

**评估协议**:测试集 210 张未参与训练的图(7 类 × 30 张);两阶段提问的
第一阶段("判断图中结构是否存在损伤"),回答经关键词规则归类;贪心解码
`do_sample=False`(确定性、可复现);各模型评估参数完全一致。

| 模型 | 总体准确率 |
| --- | --- |
| 原版 SDIGLM(VisualGLM/ChatGLM2-6B) | 95.24% |
| **M0:Qwen3-VL-8B + LoRA SFT(单图)** | **99.05%**(208/210) |
| **M1:+ Visual-CoT 分割先验(双图)** | **97.62%**(205/210) |

分项准确率(每类 30 张):

| 类别 | M0 单图 | M1 双图 |
| --- | --- | --- |
| 混凝土裂缝 | 100.0% (30/30) | 100.0% (30/30) |
| 钢构件裂缝 | 100.0% (30/30) | 100.0% (30/30) |
| 孔洞 | 100.0% (30/30) | 96.7% (29/30) |
| 坑洞 | 100.0% (30/30) | 100.0% (30/30) |
| 锈蚀 | 96.7% (29/30) | 96.7% (29/30) |
| 剥落露筋 | 96.7% (29/30) | 90.0% (27/30) |
| 无缺陷 | 100.0% (30/30) | 100.0% (30/30) |

**观察与边界:**

1. M0 在该 210 张内部留出集上的数值高于原版(95.24% → 99.05%),
   但这不等同于跨数据集泛化。
2. M1 比 M0 少正确 3 张,不能声称分割先验提升了类别准确率。
3. 仅相差 3 张不足以证明分割先验有效或无效;类别准确率也不测量
   描述质量、证据忠实性或物理推理。

## 真实输出样例与失败案例

两轮对话真实输出(第一轮判类型、第二轮描述特征,贪心解码,与训练格式一致)。

**成功样例**(crack_0145.jpg,真值:混凝土裂缝,M0 与 M1 输出一致):

```text
[第一轮] 根据图片，判断图中结构是否存在损伤？
[回答]   是的，图中混凝土表面存在裂缝。                         ✓ 判对
[第二轮] 请根据图片描述损伤特征？
[回答]   混凝土表面有一条从左向右延伸的裂缝，其形状不规则，呈曲线状。
```

**失败样例**(lou_0034.jpg,真值:剥落露筋,M0 与 M1 均误判为孔洞):

```text
[第一轮] 根据图片，判断图中结构是否存在损伤？
[M0]     是的，图中混凝土存在孔洞。                             ✗ 误判
[第二轮] 请根据图片描述损伤特征？
[M0]     混凝土表面呈现出众多微小的孔洞，并在一些区域显现出较大的
         孔洞或剥落痕迹，这可能会对其结构的稳定性产生负面影响。
[M1]     混凝土表面呈现出众多微小的孔隙，并在部分区域显现出较大的
         孔洞或脱落现象，这可能会对结构的坚固性造成影响。
```

这个失败样例非常典型:模型的描述**流畅且部分捕捉到了真实证据**
("剥落痕迹"/"脱落现象"正是真值类别),但核心诊断仍落在错误类别上,
并在此基础上给出了风险推断。逐词重合类指标(BLEU/ROUGE)难以惩罚
这种"流畅但核心判断错误"的输出 —— 这正是 SDRQ 分维度评估
(D1 检测 vs D5 推理分离)与 M2 门控奖励(核心诊断错误时不发放
推理奖励)的设计动机。

全部失败案例(两个模型共 7 例,无一隐藏):

| 图 | 真值 | M0 判为 | M1 判为 |
| --- | --- | --- | --- |
| xiu_027 | 锈蚀 | 钢构件裂缝 ✗ | 钢构件裂缝 ✗ |
| lou_0034 | 剥落露筋 | 孔洞 ✗ | 孔洞 ✗ |
| lou_0004 | 剥落露筋 | ✓ | 锈蚀 ✗ |
| lou_0023 | 剥落露筋 | ✓ | 锈蚀 ✗ |
| kong_0036 | 孔洞 | ✓ | 无缺陷 ✗ |

观察:错误集中在**视觉上相互伴生的类别**(剥落露筋常伴随锈蚀、锈蚀构件
表面纹理近似裂缝)。

## 进行中:SDRQ 报告质量评估协议(设计草案)

- 协议草案:[sdrq_protocol.md](sdrq_protocol.md) —— 维度、槽位 schema、
  推理评分细则仍在迭代;severity 分档判据、多模态裁判模型选型、
  专家 gold 标注均未落地。
- 草案打分代码在 `src/sdrq/`,便于阅读与自查;**尚无任何 benchmark
  数字**,因为协议与评测集均未定稿。

## 已完成:生产奖励信号就绪(工程验证)

原始输出契约下,64 个 generation 的统计为:

| Contract | Format | Static | Overall |
| --- | ---: | ---: | ---: |
| Original | 26/64 | 0/64 | 0/64 |
| `fewshot_v1` | 62/64 | 8/64 | 2/64 |

在选定的真实 `n=8` prompt group 中,出现 2/8 overall accepts、4 个不同响应
和真实组内奖励方差。完成 zero-step control 与一次真实 optimizer update,
记录的梯度范数为 2.75787。

这证明生产格式链能够产生工程训练信号,不证明方法优于基线。

## 已完成:单种子 32-step standard-GRPO pilot

### Engineering evidence

- Qwen3-VL-4B + EasyR1/Ray,双 GPU;
- 32 registered optimizer steps;
- checkpoint `0/1/4/8/16/32`;
- step 16 全状态停止/恢复,下一步准确从 step 17 开始;
- 1,328/1,328 generation records 离线精确回放;
- 12/32 steps actionable,最后 8 steps 均保留信号;
- step 32 format:155/160(0.96875)。

### Frozen-slice results

| Slice / metric | Start | End | Result |
| --- | ---: | ---: | --- |
| `probe_validation` overall accepts | 3 | 13 | Increased |
| `probe_validation` static accepts | 8 | 25 | Increased |
| `model_selection` overall accepts | 0 | 0 | No change |
| `model_selection` accuracy | 72/80 (0.9000) | 69/80 (0.8625) | Decreased |
| `model_selection` format | 79/80 (0.9875) | 75/80 (0.9375) | Decreased |
| `model_selection` static | 1/80 (0.0125) | 0/80 (0.0000) | Decreased |

### Decision

该 pilot 登记为 **engineering GO**:训练链、信号、恢复和回放均通过工程验证。
但改善集中于 probe,冻结的 model-selection 未改善且部分指标回落。因此不能写:

- GRPO 提升了泛化;
- 推理能力获得稳定增益;
- 已完成正式 PVR 对照;
- 已形成论文级结果。

## 多种子 256-step baseline(数据已物化,训练阻塞)

### 已完成的数据物化

- 官方 Super-CLEVR questions/images 已完成哈希验证;
- 640 roots / 640 questions / 640 images 已物化;
- 冻结 `512 policy_train / 64 probe_validation / 64 model_selection`;
- 三个 split root-disjoint;
- 数据物化阶段没有启动 GPU 或训练。

### 未完成

- seeds 43/44/45;
- 每 seed 256 registered steps;
- step 128 -> 129 恢复;
- 多种子统计、正式 PVR 对照和论文结论。

当前训练为 **blocked / not executed**,等待资源策略门禁解决。上面的 seed、step
与 generation 规模是预注册计划,不是已完成结果。

## 公开证据边界

```text
LOCAL_ENGINEERING_VALIDATION_ONLY
NO_GO_FOR_FORMAL_PVR_OR_PAPER_CLAIMS
```

本仓库的公开结果用于展示可复核的研究工程进展,不替代完成的多种子实验、
冻结对照、统计检验或论文审稿证据。
