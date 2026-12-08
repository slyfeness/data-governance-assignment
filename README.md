# 数据治理作业

本项目用 GSM8K 比较训练数据的来源、答案验证、错误比例和数据量对小模型数学推理的影响。

- [实验代码](gsm8k_data2intel/code)
- [对应实验数据下载](https://github.com/slyfeness/data-governance-assignment/releases/tag/gsm8k-code-data-20261208)
- [实验报告](gsm8k_data2intel/report/REPORT.md)和[PPT 大纲](gsm8k_data2intel/report/ppt_outline.md)
- [主结果](gsm8k_data2intel/outputs/tables/main_results.csv)与[三个主要比较](gsm8k_data2intel/outputs/tables/primary_comparisons.csv)
- [数据来源、固定版本及许可](gsm8k_data2intel/data/README.md)
- [图表索引](gsm8k_data2intel/outputs/figures/FIGURE_INDEX.md)

数据包含原始数据、训练和验证切分、教师生成、处理后的训练集、逐题预测、统计与图表。实验代码和报告也一并放入数据包。运行依赖记录在 `requirements.txt`，所用模型和配置见报告，复现时需按本机环境调整脚本路径。