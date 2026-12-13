# 初始候选模型（非硬编码）

以下只是建议先纳入测试池的候选，不代表已在本机复现成绩。下载文件名/量化文件应先在仓库页面核对，之后由用户决定放入 `models/`。

| 模型 | 角色 | 可关注的证据 | 说明 |
|---|---|---|---|
| MNN-Pocket-0.3B | 端侧 QAT baseline | 官方技术报告含 BF16 与 QAT INT4 的多项 benchmark；官方 GGUF Q4_1 文件 192MB | 特别适合作为压缩方法基线 |
| MiniCPM4-0.5B | 中文知识能力对照 | 官方模型/技术报告含 C-Eval、CMMLU 等 | 公开成绩与第三方 GGUF 量化成绩要分开标注 |
| Qwen3-0.6B | 通用学生基线 | 官方模型；可用统一 harness 重测 | 不假设 Q2 文件仍保留原始成绩 |
| LFM2.5-1.2B-Instruct | 教师/强小模型对照 | 官方模型卡公开多项通用 benchmark | 不符合 350MB 目标，适合作为教师或质量上限参照 |
| Qwen3-1.7B / 4B | 教师候选 | 官方模型卡、可本地量化推理 | M4 32GB 可做本地教师推理，但训练数据生成需控制吞吐和温度 |

## 下载示例

MNN-Pocket：

```bash
hf download taobao-mnn/MNN-Pocket-0.3B-GGUF \
  MNN-Pocket-0.3B-Instruct-Q4_1.gguf --local-dir models/MNN-Pocket
```

MiniCPM4 或其他模型：先查看文件清单：

```bash
python scripts/download_hf.py --repo-id YOUR_ORG/YOUR_GGUF_REPO --list
```

然后选择具体文件下载。不要把 README 中的近似体积当成实际文件大小；以 `scan_models.py` 读取的 bytes 为准。
