# GSM8K 数据来源与处理

| 数据集 | 固定版本 | 许可 | 实际纳入条数 |
| --- | --- | --- | --- |
| [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) | [740312add88f781978c0658806c59bc2815b9866](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866) | MIT | 训练池 6973、验证 500、测试 1319 |
| [madrylab/gsm8k-platinum](https://huggingface.co/datasets/madrylab/gsm8k-platinum) | [e762492455a1cf7967de89f05b6bef72fc713b66](https://huggingface.co/datasets/madrylab/gsm8k-platinum/tree/e762492455a1cf7967de89f05b6bef72fc713b66) | MIT source; CC BY-SA 4.0 annotations | 1209 |
| [qintongli/GSM-Plus](https://huggingface.co/datasets/qintongli/GSM-Plus) | [3b708db57b96a16e8e3368ed2956990c0809440e](https://huggingface.co/datasets/qintongli/GSM-Plus/tree/3b708db57b96a16e8e3368ed2956990c0809440e) | CC BY-SA 4.0 | 2100 |
| [ChilleD/SVAMP](https://huggingface.co/datasets/ChilleD/SVAMP) | [5e0bf1e5e7c0e9c4bc39180d224f41f3f801b7ef](https://huggingface.co/datasets/ChilleD/SVAMP/tree/5e0bf1e5e7c0e9c4bc39180d224f41f3f801b7ef) | MIT | 1000 |

GSM8K 使用 main 配置。编号为源文件零起始行号。用 Python Random(seed=0) 无放回抽取验证题，输出保留源文件顺序。
GSM-Plus 优先用 testmini。官方答案无法转成有限数值的题保留在全量原始文件中，评分切分仅含可按统一浮点协议评分的题。数值分数通过原分子与分母转成浮点数。排除与转换的原 ID 与答案见 data/splits/gsm_plus_unscorable.json。SVAMP 合并官方 train 和 test，使用 question_concat 或拼接 Body 与 Question。

data/raw 保存数据导出，data/splits 保存题目与固定 ID，data/teacher_samples 保存教师生成，data/processed 保存训练集。
验证集不参与教师生成、样本构造及训练。原测试集完整保留，污染标记只用于稳健性复核。

## 下载凭据
- gsm8k/train 取得 2306545 字节，SHA-256 为 ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d，下载端点为 https://hf-mirror.com。
- gsm8k/test 取得 419088 字节，SHA-256 为 ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59，下载端点为 https://hf-mirror.com。
- platinum/test 取得 380973 字节，SHA-256 为 0c466762794c61ef364b7f72c3cb7e8bf9e5d8feca2c62e1bfce81eae7c7a1ea，下载端点为 https://hf-mirror.com。
- gsm_plus/testmini 取得 3128556 字节，SHA-256 为 6653b4b941956da12ba0af2eae660800db13a901123553b163b77be2d20eb7d5，下载端点为 https://hf-mirror.com。
- svamp/train 取得 111457 字节，SHA-256 为 c910f362fb2e863642414e9957d7712c82261f266ebe8d5681f5519a4a28248a，下载端点为 https://hf-mirror.com。
- svamp/test 取得 54769 字节，SHA-256 为 9e77ea83fd48aa4a7840fd5f15efaf1cb6eacffda414dd87d5a952012b5ac1fe，下载端点为 https://hf-mirror.com。
