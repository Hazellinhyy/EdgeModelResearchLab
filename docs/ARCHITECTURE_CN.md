# 架构与设备验证

```mermaid
flowchart LR
    A[Streamlit 或 CLI] --> B[实验服务]
    B --> C[模型注册与 GGUF 校验]
    B --> D[中文数据适配和评分]
    B --> E[本地推理进程]
    B --> F[(SQLite 实验记录)]
    E --> G[引擎日志与图片产物]
    F --> H[报告和同协议比较]
```

- `lab/models.py` 读取 GGUF 真值和 SHA256。注册表以本机路径索引，重扫按文件大小和时间复用哈希，评测前重新校验。未知参数量与量化信息显示 N/A。
- `lab/inference.py` 管理 llama.cpp 加载、请求、采样和退出。工作区锁串行化计算任务。
- `lab/benchmarks.py` 读取固定版本数据、构造 Prompt 并评分。`lab/experiments.py` 编排运行，按协议哈希比较并提供导出。
- `lab/storage.py` 用 SQLite WAL 保存模型、实验、样本和人工复核。新运行生成独立 ID，意外结束可从已提交样本恢复到新记录。日志和二进制产物随实验 ID 保存。
- `lab/optimization.py` 和 `lab/multimodal.py` 分别写入训练或多模态配置、组件散列、日志及实物。前端负责输入、展示和调用服务。

## Mac 验证

```bash
sysctl -n machdep.cpu.brand_string hw.memsize
llama-server --version
python -c 'import torch; print(torch.backends.mps.is_built(), torch.backends.mps.is_available())'
python -m scripts.run_lab benchmark ceval val models/model-a/a.gguf --limit 5 --offline
```

从实验目录的 llama.log 查看实际 Metal 设备、GPU 层数和退出日志。MPS 检查记录 PyTorch 后端可用性。实际 GGUF 走 llama.cpp Metal。本机分别验证了 sandbox-exec 拒绝外网 TCP 连接，以及在该限制下允许回环 API 完成真实推理。早期 zh-gguf-v1 冒烟采用较宽规则，离线证据以 macos-loopback-v2 及独立出站探针为准。此次实际设备为 Apple M4 Pro，内存 48 GiB，32 GB 配置需复测。

## iPhone / iPad 后续验收

1. 从中文评测达标的 GGUF 产物中选择候选，使用 iOS 的 llama.cpp 构建接入本地权重并复用同一中文协议。
2. Core ML 路径需从支持该架构的 HF/MLX 源模型转换。实测安装后的模型、tokenizer、视觉组件的合计包体及输出差异。
3. 关闭 Wi-Fi 和蜂窝网络，在真机记录 iOS 版本、冷启动、首 token、持续吞吐、峰值内存和热状态。图像能力分别记录投影器或扩散权重及可复核结果。

当前没有 Core ML 转换产物或 iOS 真机记录。

## 交付文件

| 状态 | 文件 |
|---|---|
| 新增核心 | `lab/__init__.py`、`lab/models.py`、`lab/inference.py`、`lab/benchmarks.py`、`lab/storage.py`、`lab/experiments.py`、`lab/optimization.py`、`lab/multimodal.py` |
| 新增 CLI 和数据配置 | `scripts/run_lab.py`、`scripts/fetch_benchmarks.py`、`config/datasets.yaml`、`config/cmmlu_categories.json` |
| 新增文档、运行配置、依赖、测试 | `docs/ARCHITECTURE_CN.md`、`.streamlit/config.toml`、`requirements-benchmarks.txt`、`requirements-training.txt`、`requirements-dev.txt`、`pytest.ini`、`tests/test_lab.py` |
| 修改应用与说明 | `app.py`、`README_CN.md`、`docs/BENCHMARK_PROTOCOL_CN.md`、`.gitignore`、`requirements.txt` |
| 修改下载与训练入口 | `scripts/download_hf.py`、`training/split_data.py`、`config/lora_example.yaml` |
| 修改旧入口的 Ruff 检查项 | `scripts/eval_official.py`、`scripts/quantize_gguf.py`、`scripts/scan_models.py`、`scripts/serve.py`、`tests/test_inventory.py`、`training/prepare_mlx_data.py`、`training/teacher_generate.py` |

SQLite、引擎日志、下载数据、蒸馏候选、设备探针和各实验导出保留在工作区。模型文件和运行产物按忽略规则处理。该目录在开发前没有 Git 元数据。
