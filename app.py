"""Streamlit entry point. Runtime and persistence live in lab/."""
import random
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from lab.benchmarks import BenchmarkProvider
from lab.experiments import ORIGINS, SCORE_FIELDS, ExperimentService, ReportService
from lab.models import ASSET_TYPES, Model, ModelPackage, ModelProvider
from lab.multimodal import COMPONENT_FLAGS, REVIEW_DIMENSIONS, MultimodalService
from lab.paths import ROOT, models_dir
from lab.storage import Store

NOTES = ("Hugging Face 仓库", "模型来源", "训练方式", "中文支持", "教师模型", "优化版本", "备注")


def label(model: Model) -> str:
    name = f"{model.name} · {Path(model.path).stem}" if model.name != Path(model.path).stem else model.name
    return f"{name} · {model.size_mb:.1f} MB"


def show_result(run: dict) -> None:
    if run["state"] == "running":
        st.info(f"运行中 · {run['id']}")
    elif run["state"] == "complete":
        st.success(f"实验完成 · {run['id']}")
    else:
        st.error(f"实验 {run['state']} · {run['id']} · {run['error']}")


PACKAGE_LABELS = {"text": "文本评测", "vision": "图片理解", "image": "图片生成"}
CAPABILITY_LABELS = {
    "text_generation": "文本", "text_understanding": "文本理解",
    "image_understanding": "看图", "image_generation": "生图",
    "image_understanding_component": "视觉组件", "image_generation_component": "生图组件",
}
NAVIGATION = (
    "工作台", "模型管理", "中文 Benchmark", "图片理解", "图片生成",
    "实验记录",
)


def workspace_heading(title: str, subtitle: str) -> None:
    st.html(f'<header class="lab-workspace-head"><h1>{escape(title)}</h1><p>{escape(subtitle)}</p></header>')


def workflow_step(number: int, title: str) -> None:
    st.html(f'<h2 class="lab-step"><span>{number:02}</span>{escape(title)}</h2>')


def package_status(package: ModelPackage) -> str:
    if package.missing:
        return "缺少 " + "、".join(package.missing)
    return "可运行" if package.ready else "待适配器验证"


def model_page(provider: ModelProvider, models: list[Model], packages: list[ModelPackage]) -> None:
    workspace_heading("模型管理", "管理本地权重、运行组合和待识别资产。")
    asset_tab, package_tab, unknown_tab = st.tabs(("权重资产", "模型组合", "待识别"))
    capabilities = provider.capabilities(models, packages)
    with asset_tab:
        with st.container(key="asset-toolbar"):
            title, action = st.columns([3, 1], vertical_alignment="center")
            title.markdown("### 筛选资产")
            if action.button("重新扫描", key="scan-assets"):
                st.session_state["scan_result"] = provider.scan(models_dir())
                st.rerun()
            search, type_filter, capability_filter, order = st.columns([2, 1, 1.4, 1])
            query = search.text_input("搜索", placeholder="名称、架构或路径").strip().casefold()
            kind = type_filter.selectbox("类型", ["全部", *ASSET_TYPES],
                                         format_func=lambda key: ASSET_TYPES.get(key, key))
            available = sorted({key for row in capabilities.values() for key, value in row.items() if value == "支持"})
            capability = capability_filter.selectbox("能力", ["全部", *available],
                                                    format_func=lambda key: CAPABILITY_LABELS.get(key, key))
            sort = order.selectbox("排序", ("大小从大到小", "大小从小到大"))
        if "scan_result" in st.session_state:
            count, errors = st.session_state.pop("scan_result")
            st.caption(f"已扫描登记 {count} 个文件")
            for error in errors:
                st.warning(error)
        scoped = [
            model for model in models
            if query in f"{model.name} {model.architecture} {model.path}".casefold()
            and (kind == "全部" or model.display_type == kind)
            and (capability == "全部" or capabilities[model.path].get(capability) == "支持")
        ]
        scoped.sort(key=lambda item: item.size_bytes, reverse=sort == "大小从大到小")
        list_panel, detail_panel = st.columns([2.9, 1.25], gap="small")
        with list_panel, st.container(key="asset-list"):
            st.markdown("### 资产列表")
            st.caption(f"{len(scoped)} / {len(models)} 个文件")
            asset = st.selectbox("打开资产详情", scoped, format_func=label, index=None,
                                 placeholder="选择当前列表中的资产", key="asset-list-selection")
            if scoped:
                st.dataframe([{
                    "模型名称": m.name, "类型": ASSET_TYPES[m.display_type],
                    "参数量": f"{m.parameter_count:,}" if m.parameter_count is not None else "未知",
                    "量化": m.quantization or "—", "文件大小 (MB)": round(m.size_mb, 2),
                    "能力": " · ".join(CAPABILITY_LABELS[k] for k, v in capabilities[m.path].items()
                                       if v == "支持" and k != "text_understanding") or "未知",
                    "状态": "缺少文件" if not Path(m.path).is_file() else (
                        "待识别" if m.display_type == "unknown" else "已登记"),
                } for m in scoped], width="stretch", hide_index=True, column_config={
                    "模型名称": st.column_config.TextColumn(width=155),
                    "类型": st.column_config.TextColumn(width=100),
                    "参数量": st.column_config.TextColumn(width=62),
                    "量化": st.column_config.TextColumn(width=67),
                    "文件大小 (MB)": st.column_config.NumberColumn(width=99, format="%.2f"),
                    "能力": st.column_config.TextColumn(width=103),
                    "状态": st.column_config.TextColumn(width=60),
                })
            else:
                st.info("没有符合当前筛选条件的资产。")
            with st.expander("添加权重文件或目录"), st.form("register"):
                path = st.text_input("本地权重路径")
                if st.form_submit_button("添加") and path.strip():
                    st.session_state["scan_result"] = provider.scan(Path(path).expanduser(), explicit=True)
                    st.rerun()
        with detail_panel, st.container(key="asset-inspector"):
            st.markdown("### 资产详情")
            if asset:
                asset_details(provider, asset)
            else:
                st.caption("从资产列表选择文件，查看架构、SHA256 和备注。")
    with package_tab:
        if packages:
            st.dataframe([{"模型组合": p.name, "工作区": PACKAGE_LABELS[p.kind],
                           "组件": " · ".join(p.manifest), "已登记权重 (MB)": round(p.size_bytes / 1e6, 2),
                           "状态": package_status(p)} for p in packages], width="stretch", hide_index=True)
            selected = st.selectbox("组合详情", packages, index=None, format_func=lambda p: (
                f"{p.name} · {PACKAGE_LABELS[p.kind]} · {p.id[:8]}"
            ))
            if selected:
                st.dataframe([{"组件角色": role, "资产": selected.components[role].name
                               if role in selected.components else "缺失", "SHA256": digest}
                              for role, digest in selected.manifest.items()], hide_index=True)
                if selected.verification_id:
                    st.caption(f"适配器验证记录 {selected.verification_id}")
        package_setup(provider, models, packages)
    with unknown_tab:
        unknown = [m for m in models if m.asset_type == "unknown"]
        if not unknown:
            st.success("当前没有待识别资产。")
        else:
            st.caption("人工类型用于资产标注。运行资格由结构检查和适配器实测决定。")
            model = st.selectbox("选择待识别资产", unknown, format_func=label, index=None)
            if model:
                asset_details(provider, model, unknown_only=True)


def asset_details(provider: ModelProvider, model: Model, *, unknown_only: bool = False) -> None:
    st.markdown(f"<strong>{escape(model.name)}</strong>", unsafe_allow_html=True)
    st.caption(f"架构 · {model.architecture or '未知'}")
    st.caption(model.path)
    st.caption("SHA256 · 使用代码块右上方的复制按钮")
    st.code(model.sha256)
    if model.text_supported and Path(model.path).is_file() and st.button("验证文本适配器", key=f"verify-{model.path}"):
        with st.spinner("正在验证自由文本与 ABCD 响应"):
            run = ExperimentService(provider.store).verify_text(model)
        show_result(run)
        show_log(provider.store, run)
    with st.expander("编辑备注与来源", expanded=unknown_only), st.form(f"metadata-{unknown_only}-{model.path}"):
        notes = model.notes.copy()
        if model.asset_type == "unknown":
            types = list(ASSET_TYPES)
            notes["confirmed_type"] = st.selectbox("人工确认类型", types,
                                                   index=types.index(model.display_type),
                                                   format_func=ASSET_TYPES.get)
        for key in NOTES:
            notes[key] = st.text_input(key, str(model.notes.get(key, "")))
        origin = model.notes.get("成绩来源", ORIGINS[0])
        notes["成绩来源"] = st.selectbox("成绩来源", ORIGINS,
                                        index=ORIGINS.index(origin) if origin in ORIGINS else 0)
        if st.form_submit_button("保存资产信息"):
            provider.annotate(model.path, notes)
            st.rerun()
    if st.button("移出注册表", key=f"remove-{unknown_only}-{model.path}"):
        provider.remove(model.path)
        st.rerun()


def package_setup(provider: ModelProvider, assets: list[Model], packages: list[ModelPackage]) -> None:
    with st.expander("登记并验证新组合"):
        kind = st.radio("组合用途", ("vision", "image"), format_func=PACKAGE_LABELS.get, horizontal=True)
        roles = ("model", "projector") if kind == "vision" else tuple(COMPONENT_FLAGS)
        with st.form(f"setup-{kind}"):
            selected = {}
            for role in roles:
                options = provider.component_options(kind, role, assets)
                selected[role] = st.selectbox(role, options, format_func=label, index=None)
            if st.form_submit_button("登记组合"):
                provider.save_package(kind, {role: asset for role, asset in selected.items() if asset})
                st.rerun()
        candidates = [p for p in packages if p.kind == kind and not p.ready]
        candidate = st.selectbox("待验证组合", candidates, index=0 if len(candidates) == 1 else None,
                                 key=f"verify-package-{kind}", format_func=lambda p: (
            f"{p.name} · {package_status(p)} · {p.id[:8]}"
        ))
        if candidate is None:
            return
        if candidate.missing:
            st.warning("缺少必要组件：" + "、".join(candidate.missing))
            return
        upload = st.file_uploader("验证用图片", type=["png", "jpg", "jpeg"]) if kind == "vision" else None
        if st.button("验证组合", disabled=kind == "vision" and upload is None):
            with st.spinner("在外网隔离下验证组件"):
                run = MultimodalService(provider.store).run_package(
                    candidate, "请用中文描述图片。" if upload else "浅色背景，一朵红花。",
                    image=upload.getvalue() if upload else None, mime=upload.type if upload else None,
                    generation={"width": 256, "height": 256, "steps": 4}, verify=True,
                )
            show_result(run)
            show_log(provider.store, run)
            if run["state"] == "complete":
                st.caption("组合验证成功，可在对应工作区选择。")


def benchmark_page(service: ExperimentService, packages: list[ModelPackage]) -> None:
    workspace_heading("中文 Benchmark", "用统一的数据版本和生成参数评测本地语言模型。")
    catalog = service.benchmarks.catalog
    model_column, data_column = st.columns([1, 1.3], gap="small")
    with model_column, st.container(key="bench-models"):
        workflow_step(1, "选择模型")
        chosen = st.multiselect("选择 GGUF 模型", [p.components["model"] for p in packages
                                                  if p.kind == "text" and p.ready],
                                 format_func=lambda m: Path(m.path).stem if m.name == "Source" else m.name,
                                 placeholder="选择一个或多个模型")
        st.caption(f"已选 {len(chosen)} 个模型 · 当前适配器已验证")
    with data_column, st.container(key="bench-datasets"):
        workflow_step(2, "选择数据集")
        selected = st.multiselect("评测项目", [key for key, spec in catalog.items() if spec["splits"]],
                                  format_func=lambda key: catalog[key]["name"],
                                  placeholder="选择一个或多个数据集")
        ready, tasks = benchmark_datasets(service, selected)

    with model_column, st.container(key="bench-parameters"):
        workflow_step(3, "设置参数")
        sample, isolation = st.columns([1.4, 1], vertical_alignment="bottom")
        limit = sample.number_input("样本上限（0 为完整评测）", min_value=0, value=5)
        offline = isolation.checkbox("隔离外网", value=True)
        with st.expander("生成参数与恢复"):
            t_col, p_col = st.columns(2)
            budget_col, seed_col = st.columns(2)
            resume = st.text_input("恢复来源实验 ID", disabled=len(chosen) != 1 or len(tasks) != 1,
                                   placeholder="单模型、单数据集时可用")
            temperature = t_col.slider("Temperature", 0.0, 2.0, 0.0, step=0.05)
            top_p = p_col.slider("Top-p", 0.05, 1.0, 1.0, step=0.05)
            max_tokens = budget_col.number_input("自由生成预算", min_value=1, max_value=2048, value=512)
            seed = seed_col.number_input("随机种子", min_value=0, max_value=2**32 - 1, value=42)
            st.caption("评分协议使用原始 /completion。ABCD 多选固定为一个输出 token。")

    with st.container(key="bench-run"):
        workflow_step(4, "运行与进度")
        total = len(chosen) * len(tasks)
        st.caption(f"{len(chosen)} 个模型 × {len(tasks)} 个数据集 · {total} 项任务"
                   + (f" · 每项最多 {limit} 题" if limit else " · 完整评测"))
        start = st.button("一键批量评测", type="primary", disabled=not (total and ready))
        if start:
            recovery_id = resume.strip() if total == 1 else None
            run_benchmark_batch(service, chosen, tasks, limit, offline, recovery_id or None, {
                "temperature": temperature, "top_p": top_p, "max_tokens": max_tokens, "seed": seed,
            })
        entries = st.session_state.get("latest-benchmark-batch")
        if entries:
            completed = sum(bool(run and run["state"] == "complete") for _, run, _ in entries)
            st.markdown(f"**上次批量运行 · {completed} / {len(entries)} 项成功**")
            for name, run, error in entries:
                with st.container(border=True):
                    st.markdown(f"**{escape(name)}**")
                    if run:
                        show_result(run)
                        show_log(service.store, run)
                        if run["result"]:
                            with st.expander("评测结果详情"):
                                st.json(run["result"])
                    else:
                        st.error(error)


def benchmark_datasets(service: ExperimentService, selected: list[str]) -> tuple[bool, list[tuple[str, str, int]]]:
    catalog = service.benchmarks.catalog
    ready, tasks = True, []
    for task in selected:
        spec = catalog[task]
        st.markdown(f"**[{spec['name']}]({spec['source']})**")
        split_column, shot_column = st.columns(2)
        split = split_column.selectbox(f"{spec['name']} 数据划分", spec["splits"], key=f"split-{task}")
        fewshot = shot_column.slider(f"{spec['name']} Few-shot", 0, 5, key=f"shots-{task}") if task in (
            "ceval", "cmmlu"
        ) else 0
        if task not in ("ceval", "cmmlu"):
            shot_column.caption("支持 Zero-shot")
        available, status = service.benchmarks.availability(task, split, fewshot)
        ready = ready and available
        if available:
            st.caption(status)
        else:
            st.warning(f"{spec['name']} · {status}")
        tasks.append((task, split, fewshot))
    with st.expander("数据集、版本与评分器"):
        for key, spec in catalog.items():
            if not spec["splits"]:
                st.markdown(f"**{spec['name']} · 暂未接入**")
                st.caption("项目尚未接入可复现的中文题集和对应评分器。")
                st.markdown(f"[参考：Google 原版英文 IFEval]({spec['source']})")
                continue
            states = [f"{split} · {service.benchmarks.availability(key, split)[1]}" for split in spec["splits"]]
            st.markdown(f"**[{spec['name']}]({spec['source']})**")
            st.caption(f"版本 {spec.get('revision', '待验证')} · {spec['scorer']} · "
                       f"{' / '.join(states) or '不可运行'}")
    return ready, tasks


def run_benchmark_batch(service: ExperimentService, chosen: list[Model], tasks: list[tuple[str, str, int]],
                        limit: int, offline: bool, resume: str | None, generation: dict) -> None:
    total = len(chosen) * len(tasks)
    overall = st.progress(0.0, text=f"批量任务 0/{total}")
    samples = st.progress(0.0, text="正在加载模型和数据集")
    entries = []
    st.session_state["latest-benchmark-batch"] = entries

    def update(name: str, current: int, count: int) -> None:
        samples.progress(current / max(count, 1), text=f"{name} · {current}/{count} 题")

    batch = service.batch(chosen, tasks, limit, offline, resume, update, generation=generation)
    for index, entry in enumerate(batch, 1):
        entries.append(entry)
        overall.progress(index / total, text=f"批量任务 {index}/{total}")


def score_grid(service: ExperimentService, runs: dict, limited: bool) -> None:
    st.subheader("跨任务成绩")
    protocol_groups = {}
    for key, run in runs.items():
        protocol_groups.setdefault(run["config"]["task"], []).append(key)
    columns = {}
    metrics = {"ceval": "accuracy", "cmmlu": "accuracy", "ifeval-zh": "strict_accuracy",
               "mgsm": "exact_match", "lcsts": "rougeL", "cluener": "f1", "duie": "f1"}
    for task, metric in metrics.items():
        choices = protocol_groups.get(task, [])
        name = service.benchmarks.catalog[task]["name"]
        chosen = st.selectbox(f"{name} 协议", choices, format_func=lambda key: (
            f"{runs[key]['config']['split']} · {runs[key]['config']['fewshot']}-shot · "
            f"{runs[key]['result']['count']} 题 · {key[:8]}"
        ), disabled=not choices)
        result = service.comparison(chosen, include_limited=limited) if chosen else []
        columns[f"{name} · {metric}"] = {
            (row["SHA256"], row["来源"]): row.get(metric)
            for row in result
        }
    rows = []
    for model in ModelProvider(service.store).models():
        origin = model.notes.get("成绩来源", ORIGINS[0])
        rows.append({"模型": model.name, "大小 MB": model.size_mb,
                     **{name: scores.get((model.sha256, origin)) for name, scores in columns.items()}})
    st.dataframe(pd.DataFrame(rows))


def compare_page(service: ExperimentService, quantization: bool) -> None:
    st.header("量化损失" if quantization else "成绩比较")
    limited = st.checkbox("显示冒烟实验")
    runs = {}
    for run in service.store.runs():
        if run["kind"] == "benchmark" and run["state"] == "complete" and (
            limited or not run["config"]["limit"]
        ):
            runs.setdefault(run["protocol"], run)
    if not runs:
        st.info("此筛选条件下暂无完整的本地成绩。")
    else:
        protocol = st.selectbox("可比评测协议", list(runs), format_func=lambda key: (
            f"{runs[key]['config']['task']} / {runs[key]['config']['split']} · "
            f"{runs[key]['config']['fewshot']}-shot · "
            f"{runs[key]['result']['count']} 题 · {key[:12]}"
        ))
        rows = service.comparison(protocol, include_limited=limited)
        if quantization:
            base = st.selectbox("基线模型（同一模型家族）", rows, format_func=lambda row: row["模型"])
            variants = st.multiselect("量化或训练版本", [row for row in rows if row != base],
                                      format_func=lambda row: row["模型"])
            report = service.quantization(base, variants)
            if report:
                table = pd.DataFrame(report)
                st.dataframe(table)
                st.download_button("下载量化损失 CSV", table.to_csv(index=False), "quantization.csv")
        else:
            metric = next((field for field in SCORE_FIELDS if field in rows[0]), "Token/s")
            st.dataframe(pd.DataFrame(rows).sort_values(metric, ascending=False))
    if not quantization:
        with st.expander("跨任务成绩表"):
            score_grid(service, runs, limited)
        ref = ROOT / "benchmarks/published_reference_scores.csv"
        if ref.exists():
            with st.expander("模型卡和论文的公开参考成绩"):
                published = pd.read_csv(ref)
                chinese = published["benchmark"].isin(("C-Eval", "CMMLU", "MGSM 中文", "IFEval-zh",
                                                       "LCSTS", "CLUENER2020", "DuIE 2.0"))
                st.dataframe(published[chinese])


RUN_KINDS = {"benchmark": "文本评测", "vision": "图片理解", "image": "图片生成",
             "text_validation": "适配器验证", "distillation-candidates": "蒸馏候选"}
RUN_STATES = {"complete": "完成", "failed": "失败", "running": "运行中"}


def run_model_name(run: dict) -> str:
    model = run["model"]
    components = model.get("components", {})
    primary = components.get("model") or components.get("diffusion_model") or {}
    return model.get("name") or Path(primary.get("path") or model.get("path", "")).stem or "模型实验"


def report_page(store: Store) -> None:
    runs = {item["id"]: item for item in store.runs()}
    left, right = st.columns([1, 1.75], gap="small")
    with left, st.container(key="run-browser"):
        st.markdown("### 最近实验")
        filters = st.columns(2, gap="small")
        kind = filters[0].selectbox("任务类型", ["全部", *sorted({r["kind"] for r in runs.values()})],
                                    format_func=lambda value: RUN_KINDS.get(value, value), key="history-kind")
        state = filters[1].selectbox("状态", ["全部", *RUN_STATES],
                                     format_func=lambda value: RUN_STATES.get(value, value), key="history-state")
        items = [r for r in runs.values() if (kind == "全部" or r["kind"] == kind)
                 and (state == "全部" or r["state"] == state)]
        st.caption(f"{len(items)} 条记录 · 最新优先")
        if not items:
            st.info("没有符合条件的实验。")
            return
        count = st.selectbox("显示范围", (10, 25, 50, len(items) + 50),
                             format_func=lambda n: f"最近 {n} 条" if n <= 50 else "全部记录")
        visible = [r["id"] for r in items[:count]]
        current = st.session_state.get("history-experiment")
        if current in {r["id"] for r in items} and current not in visible:
            visible.append(current)
        if current is not None and current not in visible:
            st.session_state["history-experiment"] = None
        selected = st.radio("实验", visible, index=None, key="history-experiment", label_visibility="collapsed",
                            format_func=lambda key: (
                                f"{run_model_name(runs[key])}  ·  {RUN_KINDS.get(runs[key]['kind'], runs[key]['kind'])}"
                                f"  ·  {RUN_STATES.get(runs[key]['state'], runs[key]['state'])}  ·  {key[:8]}"
                            ))
    with right, st.container(key="history-result"):
        if selected is None:
            st.markdown("### 实验结果")
            st.caption("选择左侧记录后查看产物、性能和报告。")
            return
        run = runs[selected]
        st.markdown(f"### {escape(run_model_name(run))}")
        show_result(run)
        if run["kind"] in ("vision", "image") and run["result"]:
            render_media_result(store, run, run["kind"] == "vision", history=True)
        else:
            render_history_scores(run)
        show_log(store, run)
        with st.expander("完整实验记录"):
            st.json(run)
        reports = ReportService(store)
        if st.button("准备报告下载"):
            st.session_state["prepared_report_id"] = run["id"]
        if st.session_state.get("prepared_report_id") == run["id"]:
            for column, fmt in zip(st.columns(3), ("csv", "json", "html"), strict=True):
                column.download_button(fmt.upper(), reports.export(run["id"], fmt),
                                       f"{run['id']}.{fmt}", mime=f"text/{fmt}" if fmt != "json" else "application/json",
                                       on_click="ignore")
        if run["config"].get("task") == "lcsts" and run["state"] == "complete":
            index = st.number_input("样本序号（从 0 开始）", min_value=0,
                                    max_value=run["result"]["count"] - 1)
            sample = store.sample(run["id"], index)
            st.write("原文及提示词", sample["prompt"])
            st.write("参考摘要", sample["expected"])
            st.write("模型摘要", sample["text"])
            with st.form(f"factual-review-{run['id']}-{index}"):
                notes = st.text_area("事实一致性复核")
                if st.form_submit_button("保存人工复核") and notes.strip():
                    store.review(run["id"], {"sample_index": index, "factual_consistency": notes})
                    st.success("已保存")
        for item in store.reviews(run["id"]):
            if not item["payload"].get("verification"):
                st.json(item)


def render_history_scores(run: dict) -> None:
    result = run["result"] or {}
    if run["kind"] == "benchmark" and result:
        config = run["config"]
        st.caption(f"{config['task']} · {config['split']} · {result['count']} 题 · "
                   + ("冒烟样本" if config.get("limit") else "完整评测"))
        st.markdown("### 评测成绩")
        metrics = result.get("metrics", {})
        prominent = next((key for key in SCORE_FIELDS if key in metrics), None)
        if prominent:
            st.html(f'<div class="lab-media-answer"><strong>{metrics[prominent]:.1%}</strong>'
                    f' · {SCORE_LABELS.get(prominent, prominent)}</div>')
        with st.expander("完整评分指标"):
            st.json(metrics)
    rss = result.get("peak_rss_bytes")
    elapsed = run.get("elapsed")
    if elapsed is not None:
        left, right = st.columns(2)
        left.metric("实验耗时", f"{elapsed:.3f} 秒")
        right.metric("峰值进程内存", f"{rss / 1024**3:.2f} GiB" if rss is not None else "—")
    with st.expander("断网证据"):
        if run["config"].get("offline_sandbox"):
            st.caption("本次配置启用了外网隔离；该记录无独立出站探针结果。")
        else:
            st.caption("本次记录无外网隔离证据。")


def show_log(store: Store, run: dict) -> None:
    filename = "sd.log" if run["kind"] == "image" else "llama.log"
    path = store.root / run["id"] / filename
    if path.is_file():
        with st.expander("运行日志"):
            with path.open("rb") as log:
                log.seek(max(0, path.stat().st_size - 12_000))
                st.code(log.read().decode(errors="replace"))
            if path.stat().st_size <= 2_000_000:
                st.download_button("下载日志", path.read_bytes(), filename, key=f"log-{run['id']}", on_click="ignore")


def multimodal_details(store: Store, run: dict) -> None:
    result, model = run["result"] or {}, run["model"]
    st.write("中文提示词", run["config"].get("prompt"))
    for key, title in (("input", "输入图片"), ("output", "生成图片")):
        if result.get(key) and Path(result[key]).is_file():
            st.image(result[key], caption=title)
            st.download_button(f"下载{title}", Path(result[key]).read_bytes(), Path(result[key]).name,
                               key=f"artifact-{run['id']}-{key}", on_click="ignore")
    if "text" in result:
        st.subheader("原始回答")
        st.text(result["text"])
        raw = store.root / run["id"] / "reply.json"
        if raw.is_file():
            st.download_button("下载原始引擎响应", raw.read_bytes(), raw.name, mime="application/json",
                               key=f"raw-{run['id']}", on_click="ignore")
    st.write(f"完整权重体积 · {model.get('size_bytes', 0):,} 字节")
    if model.get("components"):
        st.dataframe([{"组件": role, "大小（字节）": part["size_bytes"], "SHA256": part["sha256"]}
                      for role, part in model["components"].items()])
    if result.get("seconds") is not None:
        st.write(f"推理耗时 · {result['seconds']:.3f} 秒")
    if run.get("elapsed") is not None:
        st.write(f"实验总耗时 · {run['elapsed']:.3f} 秒")
    if result.get("peak_rss_bytes") is not None:
        st.write(f"峰值进程 RSS · {result['peak_rss_bytes']:,} 字节")
    st.subheader("断网证据")
    evidence = [row["payload"] for row in store.reviews(run["id"])
                if row["payload"].get("outbound_blocked_eperm")]
    if evidence:
        st.success("外网连接探针返回 EPERM。")
        st.json(evidence[-1])
    else:
        st.info("此实验记录了沙箱配置，缺少独立的外网探针证据。")


def multimodal_page(store: Store, packages: list[ModelPackage], kind: str) -> None:
    vision = kind == "vision"
    workspace_heading(PACKAGE_LABELS[kind], "上传图片，用中文提问。" if vision else "用中文提示词生成并下载原始 PNG。")
    options = [p for p in packages if p.kind == kind and p.ready]
    pending = [p for p in packages if p.kind == kind and not p.ready]
    if pending:
        with st.expander("尚不可用的组合", expanded=not options):
            for package in pending:
                st.write(f"{package.name} · {package_status(package)}")
    if not options:
        st.info("暂无可运行组合。请到「模型管理 → 模型组合」登记并验证。")
        return
    left, right = st.columns([1, 1.45], gap="small")
    with left, st.container(key=f"media-controls-{kind}"), st.form(f"multimodal-{kind}", border=False):
        workflow_step(1, "选择模型")
        package = st.selectbox("已验证的组件配置", options, key=f"bundle-{kind}",
                               format_func=lambda p: f"{p.name} · {p.id[:8]}")
        uploaded = None
        workflow_step(2, "图片和问题" if vision else "中文提示词")
        if vision:
            uploaded = st.file_uploader("上传图片", type=["png", "jpg", "jpeg"])
        prompt = st.text_area("中文提示词", height=100,
                              placeholder="例如：图中有哪些物体？" if vision else "描述画面主体、构图和光线")
        settings = None
        if not vision:
            workflow_step(3, "生成参数")
            c1, c2 = st.columns(2)
            settings = {
                "width": c1.number_input("宽", value=512, min_value=128, max_value=2048, step=64),
                "height": c2.number_input("高", value=512, min_value=128, max_value=2048, step=64),
                "steps": c1.number_input("步数", value=8, min_value=1, max_value=100),
                "seed": c2.number_input("随机种子", value=42, min_value=0, max_value=2**32 - 1),
                "cfg_scale": st.number_input("CFG scale", value=1.0, min_value=1.0, max_value=20.0),
            }
        st.caption("推理进程启用外网隔离")
        start = st.form_submit_button("在外网隔离下运行", type="primary")

    with right, st.container(key="media-result"):
        st.html(f'<h2 class="lab-home-section">{"原始回答" if vision else "生成图片"}</h2>')
        if start:
            if vision and not uploaded:
                st.error("请先上传图片。")
            elif not prompt.strip():
                st.error("请输入中文提示词。")
            else:
                with st.spinner("正在本地推理"):
                    run = MultimodalService(store).run_package(
                        package, prompt, image=uploaded.getvalue() if uploaded else None,
                        mime=uploaded.type if uploaded else None, generation=settings,
                    )
                st.session_state[f"latest-{kind}"] = run["id"]
        latest = st.session_state.get(f"latest-{kind}")
        if latest:
            run, = store.runs(latest)
            render_media_result(store, run, vision)
        else:
            st.caption("运行完成后，结果、耗时和峰值内存会显示在这里。")


def render_media_result(store: Store, run: dict, vision: bool, *, history: bool = False) -> None:
    if not history:
        show_result(run)
    result = run["result"] or {}
    if result:
        elapsed = result.get("seconds")
        rss = result.get("peak_rss_bytes")
        metrics = (
            ("推理耗时" if vision else "生成总耗时", f"{elapsed:.3f} 秒" if elapsed is not None else "—"),
            ("峰值进程内存", f"{rss / 1024**3:.2f} GiB" if rss is not None else "—"),
        )
        st.html('<dl class="lab-media-stats">' + "".join(
            f"<div><dt>{name}</dt><dd>{value}</dd></div>" for name, value in metrics
        ) + "</dl>")
        if vision:
            st.html(f'<div class="lab-media-answer">{escape(result["text"])}</div>')
            artifact = store.root / run["id"] / "reply.json"
            button, mime = "下载原始引擎响应", "application/json"
        else:
            artifact = Path(result["output"])
            button, mime = "下载生成图片", "image/png"
            if artifact.is_file():
                st.image(str(artifact), caption=f'{run["config"]["width"]} × {run["config"]["height"]}', width=480)
        actions = st.columns(2, gap="small")
        if artifact.is_file():
            actions[0].download_button(button, artifact.read_bytes(), artifact.name, mime=mime,
                                       on_click="ignore", key=f"media-download-{run['id']}")
        if not history:
            actions[1].button("查看实验记录", on_click=open_workspace, args=("实验记录", run["id"]),
                              key=f"media-history-{run['id']}")
        with st.expander("输入、权重清单与断网证据"):
            multimodal_details(store, run)
    if not history:
        show_log(store, run)


def review_page(store: Store) -> None:
    kind = st.radio("盲评任务", ("vision", "image"), format_func={"vision": "图片理解", "image": "图片生成"}.get)
    runs = {run["id"]: run for run in store.runs() if run["kind"] == kind and run["state"] == "complete"}
    if not runs:
        st.info("暂无实测结果供盲评。")
        return
    key = f"blind-{kind}"
    if set(st.session_state.get(key, [])) != set(runs):
        st.session_state[key] = random.sample(list(runs), len(runs))
    ordered = st.session_state[key]
    index = st.selectbox("匿名样本", range(len(ordered)), format_func=lambda i: f"样本 {i+1}")
    run = runs[ordered[index]]
    st.write(run["config"]["prompt"])
    result = run["result"]
    if kind == "vision":
        st.image(result["input"])
        st.write(result["text"])
    else:
        st.image(result["output"])
    with st.form(f"review-{kind}-{index}"):
        scores = {name: st.selectbox(name, ["N/A", 1, 2, 3, 4, 5]) for name in REVIEW_DIMENSIONS[kind]}
        notes = st.text_area("评语")
        if st.form_submit_button("保存盲评"):
            if all(value == "N/A" for value in scores.values()) and not notes.strip():
                st.warning("请给至少一个维度评分或填写评语。")
            else:
                store.review(run["id"], {"scores": scores, "notes": notes})
                st.success("已保存")


SCORE_LABELS = {
    "accuracy": "准确率", "exact_match": "精确匹配率", "f1": "F1",
    "rouge1": "ROUGE-1", "rouge2": "ROUGE-2", "rougeL": "ROUGE-L",
}


def open_workspace(page: str, experiment_id: str | None = None) -> None:
    st.session_state["lab-page"] = page
    if experiment_id:
        st.session_state["history-kind"] = "全部"
        st.session_state["history-state"] = "全部"
        st.session_state["history-experiment"] = experiment_id


def dashboard(models: list[Model], packages: list[ModelPackage], store: Store) -> None:
    runs = store.runs()
    counts = {kind: sum(p.kind == kind and p.ready for p in packages) for kind in PACKAGE_LABELS}
    st.html("""<header class="lab-home-head">
        <h1>工作台</h1>
        <span class="lab-local"><i aria-hidden="true"></i>本地工作区</span>
    </header>""")
    stats = (
        ("权重资产", len(models)), ("可评测模型", counts["text"]), ("看图组合", counts["vision"]),
        ("生图组合", counts["image"]), ("已完成实验", sum(r["state"] == "complete" for r in runs)),
    )
    st.html('<dl class="lab-stat-strip" aria-label="工作区概览">' + "".join(
        f"<div><dt>{name}</dt><dd>{value:,}</dd></div>" for name, value in stats
    ) + "</dl>")

    st.html('<h2 class="lab-home-section">开始实验</h2>')
    shortcuts = (
        ("中文 Benchmark", "选择模型与数据集，批量跑分。", "开始评测", "analytics"),
        ("图片理解", "上传图片，用中文提问。", "上传图片", "add_photo_alternate"),
        ("图片生成", "输入中文提示词，保存原始 PNG。", "生成图片", "auto_awesome"),
    )
    for column, (page, description, button, icon) in zip(st.columns(3, gap="small"), shortcuts, strict=True):
        with column, st.container(key=f"home-action-{icon}"):
            st.html(f'<div class="lab-action-copy"><h3>{page}</h3><p>{description}</p></div>')
            st.button(button, icon=f":material/{icon}:", key=f"open-{icon}",
                      type="primary" if icon == "analytics" else "secondary",
                      on_click=open_workspace, args=(page,))

    results, activity = st.columns([1, 1.19], gap="small")
    with results, st.container(key="home-latest"):
        render_latest_benchmark(runs)
    with activity, st.container(key="home-activity"):
        render_recent_activity(runs)


def render_latest_benchmark(runs: list[dict]) -> None:
    st.html('<h2 class="lab-home-section">最新评测</h2>')
    recent = next((r for r in runs if r["kind"] == "benchmark" and r["state"] == "complete"), None)
    if not recent:
        st.info("暂无已完成的评测。")
        return
    config, result = recent["config"], recent["result"]
    metrics = result.get("metrics", {})
    metric = next((key for key in SCORE_FIELDS if key in metrics), None)
    display = f"{metrics[metric]:.1%}" if metric else "—"
    label = SCORE_LABELS.get(metric, "主指标")
    task = {"ceval": "C-Eval", "cmmlu": "CMMLU", "mgsm": "MGSM 中文"}.get(config["task"], config["task"])
    scope = "冒烟样本" if config.get("limit") else "完整评测"
    st.html(f"""<article class="lab-score">
        <div class="lab-score-top"><span>{escape(task)} · {escape(config["split"])}</span><span>{scope}</span></div>
        <h3>{escape(recent["model"]["name"])}</h3>
        <div class="lab-score-value"><strong>{display}</strong><span>{label}</span></div>
        <div class="lab-score-meta">{result["count"]:,} 题 <span>·</span> {config.get("fewshot", 0)}-shot</div>
    </article>""")
    st.button("查看这次评测", icon=":material/arrow_outward:", key="open-home-benchmark",
              on_click=open_workspace, args=("实验记录", recent["id"]))


def render_recent_activity(runs: list[dict]) -> None:
    st.html('<h2 class="lab-home-section">最近运行</h2>')
    if not runs:
        st.info("暂无运行记录。")
        return
    tasks = {"benchmark": "文本评测", "text_validation": "适配器验证", **PACKAGE_LABELS}
    states = {"complete": "完成", "failed": "失败", "running": "运行中"}
    rows = []
    for run in runs[:5]:
        model = run["model"]
        components = model.get("components", {})
        primary = components.get("model") or components.get("diffusion_model") or {}
        name = model.get("name") or Path(primary.get("path") or model.get("path", "")).stem or "模型实验"
        task = tasks.get(run["kind"], run["kind"])
        state = states.get(run["state"], "未知")
        rows.append(f"""<li>
            <span class="lab-state-dot {escape(run["state"])}" aria-hidden="true"></span>
            <span class="lab-activity-name">{escape(name)}</span>
            <span class="lab-activity-task">{escape(task)}</span>
            <span class="lab-activity-state">{state}</span>
        </li>""")
    st.html('<ul class="lab-activity" aria-label="最近五次运行">' + "".join(rows) + "</ul>")
    st.button("查看全部记录", icon=":material/arrow_outward:", key="open-home-history",
              on_click=open_workspace, args=("实验记录",))


def main() -> None:
    st.set_page_config(page_title="EdgeModelResearchLab", layout="wide")
    st.markdown(f"<style>{(ROOT / '.streamlit/lab.css').read_text()}</style>", unsafe_allow_html=True)
    store = Store()
    provider = ModelProvider(store)
    if "model_assets_scan_v2" not in st.session_state:
        st.session_state["scan_result"] = provider.scan(models_dir())
        st.session_state["model_assets_scan_v2"] = True
    models = provider.models()
    packages = provider.packages(models)
    experiments = ExperimentService(store, BenchmarkProvider())
    st.sidebar.markdown('<div class="lab-brand"><strong>EdgeModelResearchLab</strong>'
                        '<small>端侧模型研究平台</small></div>', unsafe_allow_html=True)
    page = st.sidebar.radio("页面", NAVIGATION, label_visibility="collapsed", key="lab-page")
    try:
        if page == "工作台":
            dashboard(models, packages, store)
        elif page == "模型管理":
            model_page(provider, models, packages)
        elif page == "中文 Benchmark":
            runs, results = st.tabs(("批量评测", "成绩比较"))
            with runs:
                benchmark_page(experiments, packages)
            with results:
                compare_page(experiments, False)
        elif page == "实验记录":
            st.title("实验记录")
            history, reviews = st.tabs(("实验历史", "人工盲评"))
            with history:
                report_page(store)
            with reviews:
                review_page(store)
        else:
            multimodal_page(store, packages, "vision" if page == "图片理解" else "image")
    except (OSError, RuntimeError, ValueError) as exc:
        st.error(str(exc))


if __name__ == "__main__":
    main()
