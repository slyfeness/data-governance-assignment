# 数据治理作业

本项目用 GSM8K 实验比较人工与合成数据、答案验证、错误比例和训练数据量对小模型数学推理的影响。

- [实验报告](gsm8k_data2intel/report/REPORT.md)
- [五分钟 PPT 大纲](gsm8k_data2intel/report/ppt_outline.md)
- [主结果](gsm8k_data2intel/outputs/tables/main_results.csv)与[三个主要比较](gsm8k_data2intel/outputs/tables/primary_comparisons.csv)
- [数据来源、固定版本与许可](gsm8k_data2intel/data/README.md)
- [图表索引](gsm8k_data2intel/outputs/figures/FIGURE_INDEX.md)
- [完整作业目录快照](https://github.com/slyfeness/data-governance-assignment/releases/tag/gsm8k-full-20261208)

完整快照保留源代码、数据、所有预测和日志、模型、运行缓存与冒烟产物。请下载 Release 中全部编号分卷，按 Release 说明校验与解包。模型权重和数据遵循各自的上游许可，见数据来源说明和模型目录中的许可文件。

脚本和虚拟环境链接保留原服务器路径。在其他机器复现实验时，需要按目标机器调整路径并按 `requirements.txt` 准备依赖。