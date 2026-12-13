# EdgeModelResearchLab

在 Mac 上用一个中文 Streamlit 应用运行本地模型、执行中文评测和记录实验。

**v0.1.0** · [发布说明](https://github.com/Hazellinhyy/EdgeModelResearchLab/releases/tag/v0.1.0) · [下载源码 ZIP](https://github.com/Hazellinhyy/EdgeModelResearchLab/releases/download/v0.1.0/EdgeModelResearchLab-Source.zip) · [下载 SHA256 校验文件](https://github.com/Hazellinhyy/EdgeModelResearchLab/releases/download/v0.1.0/EdgeModelResearchLab-Source.zip.sha256)

## 三个工作区

| 工作区 | 功能 |
| --- | --- |
| 中文 Benchmark | 批量评测已验证的文本模型，保留原始回答和评分。公开参考成绩与本地成绩分别展示。 |
| 图片理解 | 上传本地图片，用中文提问，查看原始回答、耗时和峰值内存。支持离线运行。 |
| 图片生成 | 输入中文提示词，设置分辨率和生成参数，查看并下载 PNG。支持离线运行。 |

三个工作区共享模型管理和实验记录。模型管理识别独立权重和可运行的组件组合，实验记录支持查看结果和下载报告。

## macOS 快速安装

需要 macOS 13+ 和 [uv](https://docs.astral.sh/uv/getting-started/installation/)。如果电脑还没有可用的 llama-server，请先安装 [Homebrew](https://brew.sh/)，安装器会用它安装 llama.cpp。

将源码 ZIP 和校验文件放在同一目录。校验成功后解压、安装并启动。

```bash
shasum -a 256 -c EdgeModelResearchLab-Source.zip.sha256 &&
unzip EdgeModelResearchLab-Source.zip &&
cd EdgeModelResearchLab &&
./install.sh &&
./doctor.sh &&
./run.sh --server.port 8501
```

打开 [本机工作台](http://127.0.0.1:8501)。按需安装模块。

```bash
./install.sh --group benchmark
./install.sh --group vision
./install_macos.sh --install-sd-cli
```

在 Apple Silicon 和 macOS 26+ 上，生图安装器可下载固定版本的 sd-cli，核验 SHA256 后安装，之后重复运行会复用兼容版本。模型权重需要单独准备。

## 换电脑使用

将旧电脑的 `models/` 复制到新电脑解压后的项目目录，保留相对路径。已有 Benchmark 数据也可单独复制 `data/raw/`。在新电脑运行安装脚本，打开「模型管理」重新扫描权重，再登记并验证需要的模型组合。自定义存放位置和引擎安装条件见安装文档。

[模型权重清单](models_manifest.json)记录来源、许可证状态、大小和 SHA256。公开分发权重前需逐个确认再分发权限及许可通知。

## 文档

- [安装、工作区路径与发布说明](docs/RELEASE_CN.md)
- [模型下载与 CLI 用法](README_CN.md)
- [中文 Benchmark 数据来源与评分协议](docs/BENCHMARK_PROTOCOL_CN.md)
- [离线看图与生图验收报告](docs/MULTIMODAL_ACCEPTANCE_CN.md)
