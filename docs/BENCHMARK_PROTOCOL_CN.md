# 中文评测协议

| 任务 | 数据划分 | 本地指标 |
|---|---|---|
| [C-Eval](https://github.com/hkust-nlp/ceval) | 独立的 val 和带标签的 test，Few-shot 从同科目的 dev 取样 | 逐题 Accuracy、科目 Accuracy、总体微平均 |
| [CMMLU](https://github.com/haonan-li/CMMLU) | test，共 67 门，示例来自 dev | 逐题 Accuracy、科目及上游分类的微平均 Accuracy |
| [MGSM](https://huggingface.co/datasets/yuntian-deng/mgsm) | 中文 test，250 题 | 最终行数值 Exact Match / Accuracy，接受千分位和等值小数 |
| [LCSTS](https://aclanthology.org/D15-1229/) | 725 条带参考答案的 test 镜像 | Google rouge-score，去空白后逐字符切分，ROUGE-1/2/L F1 宏平均，摘要长度及人工事实复核 |
| [CLUENER2020](https://github.com/CLUEbenchmark/CLUENER2020) | 带标签的 dev | 按类型、原文、首尾索引精确匹配的微平均 Precision/Recall/F1，样本级 Exact Match |
| [DuIE 2.0](https://aistudio.baidu.com/datasetdetail/143146) | 官方 dev 与关系模式 | 结构化 SPO 严格匹配的微平均 Precision/Recall/F1，样本级 Exact Match。上游别名匹配榜单须另用对应协议 |
| IFEval-zh | 未验证的中文版本 | 翻译来源、数据版本及 Checker 未确认，Strict / Loose 暂缺 |

本地协议用 llama.cpp completion API。多选输出限制为 ABCD，按原始标签验证，Few-shot 使用固定 dev 顺序。论文或模型卡可能使用不同的 loglikelihood、提示词或聊天模板。每个运行保存数据版本、文件 SHA256、生成设置和引擎版本，模型使用各自 GGUF 自带的 tokenizer。

C-Eval 的 val 共 1,346 条，test 共 12,342 条。冒烟按文件顺序取前 N 条，通常集中于少量学科。完整验证集适用于开发比较，正式 test 应留到确定模型和超参数之后。

抽取结果以合法 JSON 数组提交。无法解析时记一次错误预测和全部参考项漏检。DuIE 的对象角色与类型纳入本地精确匹配。LCSTS 空参考摘要会被拒绝。下载来源和版本见 [config/datasets.yaml](../config/datasets.yaml)。

Token/s 默认以输出 token 数除以真实请求耗时，包括提示词处理和回环 API。单 token 多选使用整次请求耗时，避免近零解码时长带来的虚高值。可取到有效解码计时时，报告另存解码吞吐。峰值内存实测是每 50 ms 采样的推理进程 RSS，统一内存的系统级和驱动分配需另行测量。
