# SDRQ:结构损伤报告质量评估协议

> **状态:设计草案。** 以下维度、槽位 schema 与评分细则仍在迭代,尚未冻结为
> benchmark。severity 分档判据、多模态裁判模型选型、专家 gold 标注均未落地。
> 草案打分代码在 `src/sdrq/`,便于阅读与自查。

SDRQ(Structural Damage Report Quality)是为多模态大模型的结构损伤诊断**报告**设计的质量评估协议 —— 评估对象是诊断报告,不是通用图像描述。

## 核心原则

不依赖 BLEU、ROUGE 或文本精确重合,而是把生成的报告拆解为可逐项核验的维度:

- 损伤检测与类型准确性;
- 槽位完整性;
- 槽位正确性;
- 幻觉 / 无证据支撑的断言;
- 物理与因果推理质量。

各维度分项报告,并可复用为后训练的奖励信号(eval = reward 闭环)。

## 评估维度

| 维度 | 评估对象 | 指标 |
| --- | --- | --- |
| D1 检测准确性 | 损伤有无与类型 | accuracy、macro-F1 |
| D2 完整性 | 必要属性是否被提及 | 槽位 Recall |
| D3 正确性 | 被提及的属性是否正确 | 槽位 Precision |
| D4 忠实性 | 断言是否有视觉证据支撑 | 1 − 幻觉率 |
| D5 物理推理 | 因果 / 风险推理是否合理 | rubric 评分 0/1/2 |

草案实现:[src/sdrq/metrics.py](../src/sdrq/metrics.py)。批量打分演示:[scripts/run_sdrq_eval.py](../scripts/run_sdrq_eval.py)。

## 槽位 Schema

每份报告在打分前拆解为 `key:value` 槽位(归一化见 [src/sdrq/slots.py](../src/sdrq/slots.py)):

- `damage_present`(损伤有无)
- `damage_type`(损伤类型)
- `component_material`(构件/材料)
- `location`(位置)
- `geometry`(几何形态)
- `extent`(范围)
- `severity`(严重程度)
- `cause_risk`(成因/风险)

证据缺失或不确定时应显式表述,而不是猜测。

## D5 推理评分细则

| 分值 | 判据 |
| --- | --- |
| 0 | 推理缺失、循环论证或物理上不合理 |
| 1 | 合理但泛化,未结合图中具体可见证据 |
| 2 | 物理上合理,且显式建立在可见证据之上 |

## 奖励映射(M2 草图,未定稿)

| SDRQ 维度 | 奖励项 |
| --- | --- |
| D1 类型正确性 | `R_acc` |
| D3 槽位正确性 | `R_ground` |
| D4 忠实性 | `R_hallucination`(惩罚项) |
| D5 物理推理 | `R_phys`、`R_causal` |
| 冗长 / 低信息文本 | `R_overlong`(惩罚项) |

奖励草图将高层推理奖励门控在核心诊断正确之上:

```text
R = R_acc
  + I_acc * (beta * R_ground + gamma * R_phys + delta * R_causal)
  - lambda * R_hallucination
  - mu * R_overlong
```

设计意图:防止模型在基础损伤判断错误时仍获得高推理奖励。奖励的具体形式、权重与门控是否保留,均为 M2 阶段(计划基于 verl 的 RL 环境)的开放问题;可读的草图实现见 [src/sdrq/reward.py](../src/sdrq/reward.py)。
