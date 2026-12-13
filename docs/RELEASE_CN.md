# 安装与发布

## macOS 安装

需要 macOS 13 或更新版本。安装 [uv](https://docs.astral.sh/uv/getting-started/installation/)。机器没有可用的 llama-server 时，安装器需要 [Homebrew](https://brew.sh/)。解压后在项目目录运行：

```bash
./install.sh
./doctor.sh
./run.sh --server.port 8501
```

安装器检查架构和系统版本，寻找或安装 Python 3.11，在 `.venv-uv` 中按锁文件安装核心依赖，并优先复用已安装且可运行的 llama-server。找不到可用引擎时执行 `brew install llama.cpp`，然后检查版本和 GPU 设备。缺少 Metal 时可显式选择 `./install_macos.sh --build-metal`，需要 Xcode Command Line Tools、Git 和 CMake。仅安装 UI 可用 `--skip-engine`。重复安装按同一锁文件同步，已安装的其他组会保留。

```bash
./install.sh --group benchmark
./install.sh --group vision
./install.sh --install-sd-cli
./install.sh --group training
./install.sh --group dev
```

文本 Benchmark 组添加评分器。看图共用 llama-server，生图使用 stable-diffusion.cpp 的 sd-cli。训练组的 MLX 仅在 Apple Silicon 上安装。开发组包含测试和 Lint。诊断报告默认位于结果目录的 `environment-report.json`，会区分未安装的可选组件和已验证的组件。

### 安装生图引擎

```bash
./install_macos.sh --install-sd-cli
```

该选项同时启用 `image-generation` 依赖组。安装器会检查当前可用的 sd-cli 的版本命令及扩散模型、文本编码器、VAE 和 CFG 参数。已有兼容版本时直接复用；否则在 Apple Silicon、macOS 26 或更新版本上下载固定的 [stable-diffusion.cpp 发行版](https://github.com/leejet/stable-diffusion.cpp/releases/tag/master-1226-8dfbec8)，核验 SHA256 后安装到项目环境。Intel 或较旧 macOS 用户可先自行安装兼容的 sd-cli，加入 PATH 后再运行本命令。

也可以预先下载同一个官方发行 ZIP，安装时仍会核验固定 SHA256。

```bash
./install_macos.sh --sd-cli-archive /path/to/official-sd-cli.zip
```

启动后，在「模型管理 → 模型组合」登记本地语言模型与投影器，或扩散模型、文本编码器和 VAE，验证组合后进入对应工作区。模型文件由用户单独准备。浏览器可在外网隔离下运行，看图结果支持原始 JSON 下载，生图结果支持原尺寸 PNG 下载，二者都可跳转到实验记录。


## 用户工作区

默认模型、评测数据和结果分别在解压目录的 `models/`、`data/raw/`、`results/`。用环境变量指定独立工作区：

```bash
export EDGE_LAB_HOME="$HOME/EdgeModelResearchLab-data"
# 可选，三个目录可独立覆盖。相对路径基于 EDGE_LAB_HOME。
# export EDGE_LAB_MODELS_DIR=/path/to/weights
# export EDGE_LAB_DATASETS_DIR=/path/to/datasets
# export EDGE_LAB_RESULTS_DIR=/path/to/experiments
./install.sh --group benchmark
.venv-uv/bin/python -m scripts.fetch_benchmarks ceval cmmlu mgsm
./run.sh
```

模型下载入口支持选择仓库、固定版本、单文件和输出目录。外部用户可在模型管理中添加 GGUF 文件并验证文本适配器。模型、数据、SQLite 和实验日志独立于源码；公开参考成绩在单独区域标明来源。

## 发布包

```bash
.venv-uv/bin/python -m scripts.runtime_tools release
shasum -a 256 -c dist/EdgeModelResearchLab-Source.zip.sha256
```

源码包按名单收录源码、文档、锁文件和资产清单。用户模型、数据、缓存、虚拟环境、个人配置和运行结果不随包分发。两个清单记录相对路径、大小、SHA256、来源和许可证。来源或许可证未确认的文件标为 `Unverified`。

可选的模型包和完整实验包由发布者通过显式授权文件生成：

```bash
.venv-uv/bin/python -m scripts.runtime_tools release --mode models --selection approved-assets.json
.venv-uv/bin/python -m scripts.runtime_tools release --mode release --selection approved-assets.json
```

授权 JSON 的顶层字段为 `models` 与 `datasets`，各为数组。每项写明 `path`、与清单一致的 `license`、`redistribution_confirmed: true`、`permission_basis` 和 `notice`。由发布者核对权利人与具体用途，并将所需许可全文、署名及版权通知放进 `notice`。工具对照清单、阻止未确认条目、核验每个文件的大小和 SHA256，并将通知写入压缩包。授权文件由发布者自行保管。

源码版默认是唯一构建的发布产物。评测数据或权重需要额外授权时，由接收者从原始来源获取。

### 解压版多模态验收

在独立的 Python 3.11 环境从官方 ZIP 安装了 `sd-cli`（提交 `8dfbec8`）；重复执行 `--install-sd-cli` 时复用该引擎。模型权重另行放入独立用户工作区，浏览器先验证组件组合，再分别执行 Qwen3.5-0.8B 中文看图和 Z-Image-Turbo 512 × 512 文生图。两次均记录到进程级外网隔离证据、推理耗时、峰值进程内存和进程退出状态。浏览器验证了原始 JSON、PNG、实验记录直达和 JSON 报告下载。

### sd-cli 自动下载验收

在 Apple Silicon（macOS 26.6.2）上将源码 ZIP 解压到全新目录，确认项目环境与命令搜索路径中都没有 sd-cli。直接执行 `./install_macos.sh --install-sd-cli`，安装器从 GitHub 下载固定发行版，SHA256 校验通过后将引擎安装到 `.venv-uv`。`sd-cli --version` 返回提交 `8dfbec8`。第二次运行同一命令直接复用项目内的引擎，启动链接及二进制校验值保持一致。两次运行的 `results/environment-report.json` 均记录 sd-cli 检查结果。
