# 蒸馏、LoRA、QAT 与 GGUF 量化边界

## 本仓库实际实现的部分

- 本地教师 endpoint 批量生成训练候选。
- 候选标记为 `UNREVIEWED`，不允许未经审核直接用于训练。
- JSONL 转 MLX-LM prompt/completion 格式。
- MLX-LM LoRA 训练由用户配置启动。
- llama.cpp HF→GGUF、imatrix 校准量化。

## 尚未实现/不可冒称的部分

- MNN-Pocket 的 4.1T-token 预训练无法在 M4 32GB 上复现。
- MNN-Pocket 的词表裁剪、架构联合搜索、multi-teacher on-policy distillation 与 self-OPD 需要其训练代码/数据和算力，不能只靠 LoRA 脚本复现。
- imatrix 是 post-training quantization 的重要性校准，不是 quantization-aware training。
- 仅把模型权重 cast 到 int4 或训练中加普通 fake quant，不代表已实现与 llama.cpp Q2_K/Q4_K_M 完全一致的 QAT。

## 推荐实验顺序

1. 固定一个学生基座，先评估 BF16/FP16。
2. 对同一基座做多任务 SFT，保留独立验证集。
3. 加入经审核的教师候选答案；若要做 on-policy，必须让学生生成轨迹并由教师评价/修订，记录轨迹与判定。
4. 先跑 Q4/Q5/Q6 imatrix 建立压缩曲线。
5. 若需真正 QAT，先选定目标推理引擎和量化器，训练时模拟同一量化算子/分组/scale 规则，再验证导出后误差；否则将结果称为 imatrix PTQ。
6. 所有模型都用同一官方 benchmark 重测。
