# 从数据到智能 · GSM8K 数据质量与小模型数学推理

## 1. 数据获取与理解

训练池 6,973 题，验证集 500 题，主测试集 1,319 题。实际评估集和条数为 val 500, test 1,319, platinum 1,209, gsm_plus 2,100, svamp 1,000。原始题目、人工解答和标准数值答案使用稳定题目 ID 关联。 GSM-Plus testmini 原版 2,400 条，包含 300 条无有限数值参考答案的题目。按统一的数值规则，其余 2,100 条可计分；原题和 ID 仍保存在数据导出。数据版本、许可证和缺失处理见 [数据说明](../data/README.md)。

## 2. 数据质量分析

按小写和合并空白后的题干统计，训练来源内部、测试内部、训练来源与测试交叉的完全重复题对依次为 0、0、0。词级 5-gram 与 MinHash 的近似重复题对依次为 1、0、0。词级 13-gram 重叠标记了 3 道主测试题，主结果保留全部题目。
人工计算标记中检测到 0 个可求值但不一致的表达式，涉及 0 条解答。Platinum 对齐后的删除题数为 110，数值标签有变化的题数为 10。[quality_summary](../outputs/tables/quality_summary.csv)、[quality_contamination](../outputs/tables/quality_contamination.csv)。

![data_length_steps_dist](../outputs/figures/data_length_steps_dist.png)

## 3. 数据处理与样本构造

验证集与训练池的题目 ID 互斥。人工解答删除计算器标注，模型样本过滤截断和格式失败，再按题去重。答案验证是条件筛选，会改变进入 D2 的题目组成。D4 与 D2 等量，题目组成仍可能不同。D3 自然错误率为 6.96%。[dataset_stats](../outputs/tables/dataset_stats.csv)。
错误比例曲线将题目集与正确部分绑定在 D2。错误解答只能从同时出现正确与错误样本的题目抽取，错误集中在相对难题，构成混杂。可行上限由 17.20% 变为 24.08%，最终保留比例见 [构造记录](../outputs/tables/noise_design.json)。

![data_funnel](../outputs/figures/data_funnel.png)

## 4. 数据分析

教师在训练池的贪心准确率为 93.13%，pass@8 为 98.19%。按参考解答中计算器标记数分组可观察生成质量与任务复杂度的关系。零标记题保留在总体评估和步数分布，五个指定难度桶只统计至少一个标记的题。末值相同的生成解答仍可能包含过程错误。[quality_teacher_difficulty](../outputs/tables/quality_teacher_difficulty.csv)、[quality_teacher_status](../outputs/tables/quality_teacher_status.csv)。

![teacher_pass_by_difficulty](../outputs/figures/teacher_pass_by_difficulty.png)

## 5. 基线方法

两个基座候选用同一批八个训练池示例在验证集比较。候选成绩为 0.5B 46.00%、1.5B 75.40%，按预设阈值冻结 0.5B。D0 在主测试集的准确率为 34.72%。教师参考在主测试集为 89.69%，它的提示格式和模型规模不同。[student_selection](../outputs/tables/student_selection.csv)。

## 6. 模型设计与训练

学习率按两次完整训练的验证准确率冻结为 `2e-05`。最终微调设置为全参数 BF16、有效批量 64，梯度检查点，最大序列 768，训练三轮。提示部分屏蔽损失。每轮的验证损失用于监控，评估使用训练结束的模型。训练采用 4 张 NVIDIA A800-SXM4-80GB，每卡一个任务。不同数据量导致不同优化步数。[learning_rate_selection](../outputs/tables/learning_rate_selection.csv)、[training_runs](../outputs/tables/training_runs.csv)。

| 配置 | 每种子训练条数 | 各次实际步数（相同值合并） | 逐种子截断条数 |
| --- | --- | --- | --- |
| D1 | 6973 | 327 | 0 / 0 / 0 |
| D2 | 6847 | 321 | 0 / 0 / 0 |
| D3 | 6973 | 327 | 0 / 0 / 0 |
| D4 | 6847 | 321 | 0 / 0 / 0 |
| D5_10 | 685 | 33 | 0 / 0 / 0 |
| D5_25 | 1712 | 81 | 0 / 0 / 0 |
| D5_50 | 3424 | 162 | 0 / 0 / 0 |
| D6 | 26885 | 1263 | 0 / 0 / 0 |
| N_0.1 | 6847 | 321 | 0 / 0 / 0 |
| N_0.2 | 6847 | 321 | 0 / 0 / 0 |

![train_loss_curves](../outputs/figures/train_loss_curves.png)

## 7. 结果与评价

以数值误差小于 1e-4 为判对标准。无可解析数字计错。SFT 指标按种子均值和样本标准差报告，D0 与教师只有一次固定解码。去掉 13-gram 重叠题单列用于稳健性检查。

| 配置 | 主测试准确率 | 格式失败率 | 平均输出 token | 去掉重叠题 |
| --- | --- | --- | --- | --- |
| D0 | 34.72% | 0.30% | 134.8 | 34.57% |
| TEACHER | 89.69% | 0.08% | 127.5 | 89.67% |
| D1 | 33.28% ± 0.67% | 0.00% | 91.1 | 33.21% |
| D2 | 48.47% ± 0.16% | 0.00% | 135.7 | 48.35% |
| D3 | 47.99% ± 0.69% | 0.00% | 134.6 | 48.00% |
| D4 | 47.36% ± 0.46% | 0.00% | 136.1 | 47.29% |
| D5_10 | 43.14% ± 0.45% | 0.00% | 130.7 | 43.09% |
| D5_25 | 44.53% ± 0.46% | 0.00% | 133.5 | 44.48% |
| D5_50 | 46.58% ± 0.34% | 0.00% | 133.7 | 46.48% |
| D6 | 51.68% ± 0.64% | 0.00% | 138.6 | 51.60% |
| N_0.1 | 48.75% ± 0.55% | 0.00% | 134.3 | 48.71% |
| N_0.2 | 47.16% ± 0.84% | 0.00% | 135.0 | 47.06% |

![main_results_bar](../outputs/figures/main_results_bar.png)

![accuracy_by_difficulty](../outputs/figures/accuracy_by_difficulty.png)

## 8. 对比实验

三个主要比较按题配对重抽样，先对同一题的各训练种子取均值。置信区间包含 0 时，没有观察到可靠差异。学习曲线、D3/D6 和辅助数据集对比为探索性结果。

- **D2 vs D4**。差值 +1.11 个百分点，95% 区间 [-0.61 个百分点, +2.88 个百分点]。没有观察到可靠差异。
- **N 曲线斜率**。每增加 10 个百分点错误率，准确率的线性变化为 -0.66 个百分点，95% 区间 [-1.40 个百分点, +0.09 个百分点]。没有观察到可靠差异。
- **D2 vs D1**。差值 +15.19 个百分点，95% 区间 [+13.07 个百分点, +17.34 个百分点]。正向。

等量验证过滤以 D2 对 D4 的区间为依据，等量抽样并不消除题目选择差异。其他探索对比中，D2 相对 D3 为 +0.48 个百分点，D6 相对 D2 为 +3.21 个百分点。D6 同时增加解法数、训练行数和训练步数，无法单独归因于解法多样性。[primary_comparisons](../outputs/tables/primary_comparisons.csv)。

错误比例曲线的横轴为实际错误率。斜率依赖固定题目集上可实现的扰动范围。

| 配置 | 实际错误率 | 主测试准确率 |
| --- | --- | --- |
| D2 | 0.00% | 48.47% |
| N_0.1 | 10.00% | 48.75% |
| N_0.2 | 19.99% | 47.16% |

![error_ratio_curve](../outputs/figures/error_ratio_curve.png)

学习曲线按嵌套的已验证合成数据子集展示。从 10% 到全量，主测试准确率变化 +5.33 个百分点，各点单调不降。各点固定训练三轮，数据量变化伴随优化步数变化。

| 配置 | 训练行数 | 主测试准确率 |
| --- | --- | --- |
| D5_10 | 685 | 43.14% |
| D5_25 | 1712 | 44.53% |
| D5_50 | 3424 | 46.58% |
| D2 | 6847 | 48.47% |

![learning_curve](../outputs/figures/learning_curve.png)

分布外泛化按数据集单列。gsm_plus 上 D2 相对 D1 的变化为 +11.65 个百分点；svamp 上 D2 相对 D1 的变化为 +20.30 个百分点。这些是探索性差值。GSM-Plus 的题目经 GSM8K 变换，Platinum 是原测试来源的修订辅助集。

| 评估集 | D0 | D1 | D2 | D6 |
| --- | --- | --- | --- | --- |
| platinum | 36.06% | 35.35% | 49.90% | 53.63% |
| gsm_plus | 23.95% | 20.49% | 32.14% | 32.84% |
| svamp | 45.10% | 38.40% | 58.70% | 56.90% |

## 9. 错误案例分析

先按格式失败、截断、显式算术错误、其余推理错误依次分类。推理细分由教师自动标注，待人工核验。按主测试集全部题目作分母比较 N_0 与可行的最大错误比例点。细分结果不能用来推断模型内部的失误机制。

| 配置 | 自动错误类型 | 题数 |
| --- | --- | --- |
| D0 | format_fail | 4 |
| D0 | truncated | 63 |
| D0 | arithmetic_error | 244 |
| D0 | reasoning_error | 550 |
| D1 | format_fail | 0 |
| D1 | truncated | 6 |
| D1 | arithmetic_error | 289 |
| D1 | reasoning_error | 578 |
| D2 | format_fail | 0 |
| D2 | truncated | 24 |
| D2 | arithmetic_error | 202 |
| D2 | reasoning_error | 453 |
| N_0.2 | format_fail | 0 |
| N_0.2 | truncated | 10 |
| N_0.2 | arithmetic_error | 186 |
| N_0.2 | reasoning_error | 491 |

按全部主测试题计算，最高错误比例点相对 N_0 的各类变化为 arithmetic_error -1.21 个百分点、format_fail +0.00 个百分点、reasoning_error +2.88 个百分点、truncated -1.06 个百分点。这是描述性比较。[noise_error_type_change](../outputs/tables/noise_error_type_change.csv)。

在 seed 1 的转移中，D1 错而 D2 对 292 题、D1 对而 D2 错 98 题、D1 和 D2 都错 581 题。例子与逐类统计见 [错例](../outputs/tables/error_examples.md) 、[error_breakdown](../outputs/tables/error_breakdown.csv)和[manual_check](../outputs/tables/manual_check.csv)。

![error_type_breakdown](../outputs/figures/error_type_breakdown.png)

## 10. 从数据到智能过程分析

| 阶段 | GSM8K test 准确率 | 相对上一阶段的变化 | 说明 |
| --- | --- | --- | --- |
| D0 | 34.72% | — | 基座 8-shot |
| D1 | 33.28% | -1.44 个百分点 | 人工数据微调 |
| D2 | 48.47% | +15.19 个百分点 | 验证后合成单解 |
| D6 | 51.68% | +3.21 个百分点 | 验证后合成多解 |
| TEACHER | 89.69% | +38.01 个百分点 | 上限参考 |

原始数据、生成与验证流程优先提供可追溯的样本筛选与公平比较。关于验证过滤、错误比例和人工与合成来源的结论，以第 8 节三项主要比较为准。绝对分数受提示、标签质量、任务分布和预训练暴露共同影响。

局限包括三种训练随机种子、单一冻结学生模型、错误样本集中于更难题目的混杂、教师可能见过 GSM8K 类数据，以及教师裁判分类未经人工核验。

## 参考文献

- [Cobbe et al. (2021). Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168)
- [Wei et al. (2022). Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903)
- [Zelikman et al. (2022). STaR](https://arxiv.org/abs/2203.14465)
- [Yuan et al. (2023). Scaling Relationship on Learning Mathematical Reasoning with Large Language Models](https://arxiv.org/abs/2308.01825)
- [Zhou et al. (2023). LIMA](https://arxiv.org/abs/2305.11206)
- [Chen et al. (2023). AlpaGasus](https://arxiv.org/abs/2307.08701)
- [GSM8K-Platinum](https://github.com/MadryLab/platinum-benchmarks)
- [Li et al. (2024). GSM-Plus](https://aclanthology.org/2024.acl-long.163/)
- [Patel et al. (2021). SVAMP](https://aclanthology.org/2021.naacl-main.168/)
- [Qwen Team. Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115)

## AI 工具使用声明

（由用户补充。）
