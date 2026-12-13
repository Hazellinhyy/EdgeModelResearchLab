# EdgeModelResearchLab

在 Apple Silicon 上管理本地 GGUF，执行中文评测并比较模型质量和资源消耗。网页默认只监听回环地址。

## 安装与启动

```bash
./install.sh --group benchmark
./doctor.sh
./run.sh
```

安装器使用 uv 重建 Python 3.11 的独立环境。打开 [本机页面](http://127.0.0.1:8501) 后，在「模型管理」添加本地权重。模型、数据、结果目录和可选组的配置见 [安装与发布说明](docs/RELEASE_CN.md)。下面的 CLI 示例可在 `source .venv-uv/bin/activate` 后运行。

## 数据与模型下载

```bash
python -m scripts.fetch_benchmarks ceval cmmlu mgsm lcsts cluener duie
python scripts/download_hf.py --repo-id OWNER/REPO --list
python scripts/download_hf.py --repo-id OWNER/REPO --revision COMMIT \
  --filename MODEL.gguf --output-dir models/local-model
```

模型权重由用户自行选择并下载。数据保存于 `data/raw/`，固定来源、数据版本和分割见 [中文评测协议](docs/BENCHMARK_PROTOCOL_CN.md)。

一个已知文件的下载示例。

```bash
python scripts/download_hf.py --repo-id taobao-mnn/MNN-Pocket-0.3B-GGUF \
  --revision 791b7e92fa790a5ca5bbd7604feb1ce1d2429d14 \
  --filename MNN-Pocket-0.3B-Instruct-Q4_1.gguf --output-dir models/MNN-Pocket
```

## 中文评测、比较与恢复

在网页上选择数据集、划分、Few-shot 和一个或多个模型。CLI 支持相同业务流程。

```bash
python -m scripts.run_lab benchmark ceval val models/model-a/a.gguf models/model-b/b.gguf --offline
python -m scripts.run_lab benchmark ceval test models/model-a/a.gguf --fewshot 5 --limit 5 --offline
python -m scripts.run_lab benchmark cmmlu test models/model-a/a.gguf --offline
```

带 `--limit` 的运行属于冒烟，默认从排行榜中过滤。C-Eval 验证集与带标签的测试集分别排名。C-Eval 和 CMMLU 使用 ABCD 约束生成和上游标签的 Accuracy 定义，生成协议成绩可在本平台的同协议实验间比较。原有 `scripts/eval_official.py` 可单独使用 lm-evaluation-harness，结果保存到 `results/official/`。

实验逐条保存至 SQLite。传入相同命令与 `--resume RUN_ID`，核对模型及协议后创建新实验并复用已提交样本。恢复报告中的延迟跨多次运行，RSS 来自恢复时的进程。网页导出 CSV 摘要或包含原始输出的 JSON、HTML。

## 训练与量化

先准备自有且经过审核的中文训练数据。同一输入的多份答案按组切分。训练流程拒绝参评目录及跨分割重复输入，外部语料及副本仍须核验来源。

```bash
python training/split_data.py --input data/approved/sft.jsonl --output-dir data/processed/sft
python -m scripts.run_lab distill data/processed/sft dataset-v1 models/teacher-a/a.gguf models/teacher-b/b.gguf
./install.sh --group training
python -m scripts.run_lab train lora config/lora_example.yaml dataset-v1
python -m scripts.run_lab fuse models/base-mlx results/TRAIN_ID/adapters
python -m scripts.run_lab convert results/FUSE_ID/fused /path/to/llama.cpp
python -m scripts.run_lab quantize results/CONVERT_ID/model-f16.gguf Q4_K_M
python -m scripts.run_lab quantize results/CONVERT_ID/model-f16.gguf IQ2_XXS \
  --calibration data/approved/calibration.txt --revision train-v1
```

蒸馏读取训练分割的 `prompt` 并轮流运行教师模型，输出带来源和哈希的候选。审核后将选中的输入与回答转换成 MLX-LM 数据格式再训练。LoRA 使用本地未量化的 MLX 权重，`train qlora` 使用本地已量化权重。转换到 FP16 依赖 llama.cpp checkout 和转换器依赖。IQ2 对 imatrix 和架构的要求由 llama.cpp 决定。

各步骤记录配置、数据版本、日志和输出产物。将优化后的 GGUF 注册并标注来源，用同一评测协议复测，选择同家族基线导出质量和资源差值。350 MB 指 350,000,000 字节。imatrix 为事后量化校准。QAT 与 on-policy 蒸馏执行器待实现。

## 统一工作区

侧栏包含工作台、模型管理、中文 Benchmark、图片理解、图片生成和实验记录。注册表先扫描 GGUF / Safetensors 资产，再按组件清单和引擎实测组织可运行组合。文件名仅用于显示和搜索。工作台及各类选择框只将当前引擎二进制指纹验证过的完整组合计为可运行。作为生图编码器登记的权重仅参与相应组合。

新增文本权重可在模型管理的资产详情中验证，也可以运行 `python -m scripts.run_lab verify-text models/model-a/a.gguf`。图像组合从模型管理登记并验证，历史成功运行的组件清单会自动导入。人工填写 Unknown 类型只更新分类标签，仍需结构或组件验证。重新扫描会刷新文件指纹。

## 本地图像实验

- **图片理解**需要主 GGUF 和匹配的 mmproj。在页面上传 PNG/JPEG 并输入中文提示词。示例仓库同时提供主模型和视觉投影器，可按上方命令选择同一版本的匹配文件。[ggml-org/Qwen3.5-0.8B-GGUF](https://huggingface.co/ggml-org/Qwen3.5-0.8B-GGUF/tree/1c0b5292de5ccd62235595d1557c0d70d46c3d9d)
- **图片生成**可用 `./install_macos.sh --install-sd-cli` 检查并安装生图引擎，也可将已有兼容的 sd-cli 加入 PATH。使用一体权重或按架构提供扩散模型、VAE、文本编码器等组件。Z-Image Turbo 的手册列有匹配的 diffusion、vae 和 llm 权重，可按上方下载命令分别下载。[stable-diffusion.cpp Z-Image 说明](https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/models/z_image.md)
- 成功运行后，页面记录原始输出或 PNG、组件 SHA256、总大小、峰值进程 RSS 和耗时。人工盲评页隐藏模型身份，以随机顺序展示实际结果。中文图片理解与中文文生图已通过本机 Metal 推理和进程级外网隔离验收。两次实验的输出、完整权重、耗时、峰值 RSS 和隔离证据见 [多模态验收报告](docs/MULTIMODAL_ACCEPTANCE_CN.md)。

## 测试与设备

```bash
pytest -q
ruff check .
python -m compileall -q .
EDGE_REAL_GGUF=models/model-a/a.gguf pytest -q
```

最后一条启用真实 llama.cpp 加载、请求及卸载集成测试。Mac 实测条件、资源口径及 iPhone/iPad 后续验收见 [架构与部署验证](docs/ARCHITECTURE_CN.md)。
