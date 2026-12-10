from __future__ import annotations

from contextlib import closing
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from agents.react_agents import create_agent_pair
from benchmark.dataset import ensure_sample_assets, load_benchmark
from benchmark.evaluator import (
    calculate_tool_efficiency,
    compute_aggregate_metrics,
    judge_answer,
)
from benchmark.runner import load_evaluated_items, run_benchmark
from schemas import AgentResult, BenchmarkItem, EvaluatedItem
from tools import TOOL_MAP, get_tools

st.set_page_config(
    page_title="Mini-PaperArena Hub",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_cached_tools(db_path_str: str):
    ensure_sample_assets()
    return get_tools(db_path=db_path_str)


@st.cache_data(ttl=60)
def load_cached_benchmark(benchmark_path_str: str) -> List[Dict[str, Any]]:
    p = Path(benchmark_path_str)
    if not p.is_file():
        return []
    return [item.model_dump() for item in load_benchmark(p)]


@st.cache_data(ttl=30)
def load_cached_results(
    baseline_path_str: str,
    adaptive_path_str: str,
) -> Dict[str, List[Dict[str, Any]]]:
    baseline = load_evaluated_items(baseline_path_str)
    adaptive = load_evaluated_items(adaptive_path_str)
    return {
        "baseline": [e.model_dump() for e in baseline],
        "adaptive": [e.model_dump() for e in adaptive],
    }


def _get_db_status(db_path: Path) -> tuple[bool, int]:
    if not db_path.is_file():
        return False, 0
    try:
        with closing(sqlite3.connect(str(db_path))) as conn:
            cur = conn.cursor()
            cur.execute("SELECT COUNT(*) FROM papers")
            return True, int(cur.fetchone()[0])
    except Exception:
        return False, 0


def _render_tool_badges(tool_names: List[str], highlighted: bool = False) -> str:
    color = "green" if highlighted else "blue"
    return " ".join(f":{color}-badge[{name}]" for name in tool_names)


def _render_trace_expander(result: AgentResult, label: str) -> None:
    with st.expander(f"{label} ({len(result.tool_calls)} steps)", expanded=False):
        if not result.tool_calls:
            st.caption("No tool calls recorded.")
            return
        for tc in result.tool_calls:
            status_txt = "OK" if tc.success else "Error"
            st.markdown(f"**{tc.step_index}. `{tc.tool_name}`** — {status_txt}")
            st.caption(f"Args: `{tc.arguments}`")
            if tc.error_message:
                st.error(tc.error_message)
            st.code(tc.output_preview, language="text")


def render_sidebar() -> tuple[str, str, str, Dict[str, Path], List[BenchmarkItem]]:
    with st.sidebar:
        st.title("Mini-PaperArena Hub")

        detected_ollama = config.list_ollama_models()
        model_options = list(dict.fromkeys([*config.MODEL_OPTIONS, *detected_ollama]))
        selected_model = st.selectbox(
            "LLM Model",
            options=model_options,
            index=0,
        )
        key_ok, key_msg = config.get_api_key_status(selected_model)
        if key_ok:
            st.caption(key_msg)
        else:
            st.warning(key_msg)

        judge_options = ["Same as Agent", *model_options]
        selected_judge_choice = st.selectbox(
            "Judge Model",
            options=judge_options,
            index=0,
        )
        selected_judge = (
            selected_model
            if selected_judge_choice == "Same as Agent"
            else selected_judge_choice
        )

        dataset_options = [("mini", "Mini-PaperArena (20)")]
        if config.OFFICIAL_BENCHMARK_PATH.is_file():
            dataset_options.append(("official", "PaperArena Official (40)"))
        if config.OFFICIAL_HARD_BENCHMARK_PATH.is_file():
            dataset_options.append(("official_hard", "PaperArena Hard (40)"))
        if config.OFFICIAL_ULTRA_HARD_BENCHMARK_PATH.is_file():
            dataset_options.append(("official_ultra_hard", "PaperArena Ultra-Hard (10)"))
        dataset_keys = [k for k, _ in dataset_options]
        dataset_labels = dict(dataset_options)
        selected_dataset = st.selectbox(
            "Dataset",
            options=dataset_keys,
            format_func=lambda k: dataset_labels[k],
            index=0,
        )
        ds_paths = config.get_dataset_paths(selected_dataset, model_id=selected_model)
        benchmark_items = [
            BenchmarkItem.model_validate(d)
            for d in load_cached_benchmark(str(ds_paths["benchmark_path"]))
        ]

        st.divider()
        st.markdown("**Active Tools (5)**")
        active_names = [t for t in config.TOOL_NAMES if t in TOOL_MAP]
        st.markdown(_render_tool_badges(active_names))

        st.divider()
        db_ok, db_count = _get_db_status(ds_paths["db_path"])
        pdf_count = (
            len(list(ds_paths["papers_dir"].glob("*.pdf")))
            if ds_paths["papers_dir"].is_dir()
            else 0
        )
        db_text = f"DB: {db_count:,} papers" if db_ok else "DB: not initialized"
        st.caption(f"{len(benchmark_items)} questions · {db_text} · {pdf_count} PDFs")

    return selected_model, selected_judge, selected_dataset, ds_paths, benchmark_items


def render_live_arena(
    selected_model: str,
    selected_judge: str,
    benchmark_items: List[BenchmarkItem],
    tools: list,
    ds_paths: Dict[str, Path],
) -> None:
    if not benchmark_items:
        st.warning(f"No questions found in `{ds_paths['benchmark_path']}`.")
        return

    labels = [
        f"[{it.id} | {config.CATEGORY_LABELS.get(it.category, it.category)} | "
        f"{config.DIFFICULTY_LABELS.get(it.difficulty, it.difficulty)}] {it.question[:100]}"
        + ("..." if len(it.question) > 100 else "")
        for it in benchmark_items
    ]
    choice_idx = st.selectbox(
        "Select a benchmark question",
        options=range(len(benchmark_items)),
        format_func=lambda idx: labels[idx],
    )
    selected_item = benchmark_items[choice_idx]
    question_text = selected_item.question
    resolved_pdf_path = str(
        config.resolve_pdf_path(selected_item.pdf_file, papers_dir=ds_paths["papers_dir"])
    )

    with st.expander("Ground Truth & Minimal Tool Chain", expanded=False):
        st.markdown(f"**Question:** {selected_item.question}")
        st.markdown(f"**Ground Truth:** {selected_item.ground_truth}")
        st.markdown(f"**PDF:** `{selected_item.pdf_file}`")
        st.markdown(
            "**Minimal Tool Chain:** "
            + _render_tool_badges(selected_item.minimal_tool_chain, highlighted=True)
        )

    run_clicked = st.button(
        "Run Comparison (Baseline vs. Adaptive)",
        type="primary",
        width="stretch",
    )

    if run_clicked:
        baseline_agent, adaptive_agent = create_agent_pair(selected_model)
        with st.spinner(f"Running comparison ({selected_model})..."):
            res_base = baseline_agent.solve(
                question=question_text.strip(),
                pdf_path=resolved_pdf_path,
                available_tools=tools,
            )
            res_adap = adaptive_agent.solve(
                question=question_text.strip(),
                pdf_path=resolved_pdf_path,
                available_tools=tools,
            )

        use_mock_judge = selected_judge == config.MOCK_MODEL_LABEL
        effective_judge_model = (
            config.DEFAULT_JUDGE_MODEL if use_mock_judge else selected_judge
        )
        b_ok, b_rat = judge_answer(
            selected_item.question,
            selected_item.ground_truth,
            res_base.answer,
            model_id=effective_judge_model,
            mock=use_mock_judge,
        )
        a_ok, a_rat = judge_answer(
            selected_item.question,
            selected_item.ground_truth,
            res_adap.answer,
            model_id=effective_judge_model,
            mock=use_mock_judge,
        )
        eval_info = {
            "baseline_correct": b_ok,
            "baseline_rationale": b_rat,
            "baseline_eff": calculate_tool_efficiency(
                [t.tool_name for t in res_base.tool_calls],
                selected_item.minimal_tool_chain,
            ),
            "adaptive_correct": a_ok,
            "adaptive_rationale": a_rat,
            "adaptive_eff": calculate_tool_efficiency(
                [t.tool_name for t in res_adap.tool_calls],
                selected_item.minimal_tool_chain,
            ),
        }

        st.session_state["live_comparison"] = {
            "model": selected_model,
            "question": question_text.strip(),
            "pdf_name": Path(resolved_pdf_path).name if resolved_pdf_path else "",
            "baseline": res_base.model_dump(),
            "adaptive": res_adap.model_dump(),
            "eval_info": eval_info,
        }

    live_data = st.session_state.get("live_comparison")
    if not live_data:
        return

    res_base = AgentResult.model_validate(live_data["baseline"])
    res_adap = AgentResult.model_validate(live_data["adaptive"])
    eval_info = live_data.get("eval_info") or {}

    st.divider()
    st.caption(
        f"Model: {live_data.get('model', 'N/A')} · PDF: {live_data.get('pdf_name', 'N/A')} · "
        f"{live_data.get('question', '')}"
    )
    col_left, col_right = st.columns(2, gap="large")

    with col_left:
        st.subheader("Baseline (ReAct)")
        st.markdown(_render_tool_badges(config.TOOL_NAMES))
        if res_base.error:
            st.error(res_base.error)

        st.info(res_base.answer)

        if "baseline_correct" in eval_info:
            verdict = "Correct" if eval_info["baseline_correct"] else "Incorrect"
            st.caption(
                f"Judge: {verdict} · Tool Efficiency: {eval_info['baseline_eff']*100:.0f}%"
            )

        m1, m2, m3 = st.columns(3)
        m1.metric("Latency", f"{res_base.latency_sec:.2f} s")
        m2.metric("Tokens", f"{res_base.total_tokens:,}", f"${res_base.cost_usd:.5f}", delta_color="off")
        m3.metric("Steps", f"{res_base.steps_count}")

        _render_trace_expander(res_base, "Baseline Trace")

    with col_right:
        st.subheader("Adaptive Agent")
        rd = res_adap.router_decision
        if rd is not None:
            fb_badge = ":orange-badge[Fallback: Yes]" if rd.fallback_triggered else ":gray-badge[Fallback: No]"
            with st.container(border=True):
                st.markdown(
                    f"**Router:** `{rd.complexity.upper()}` · "
                    f"`{len(rd.selected_tools)}/5` tools · "
                    f"`max_steps={rd.max_steps_allocated}` · {fb_badge}"
                )
                st.markdown(_render_tool_badges(rd.selected_tools, highlighted=True))
                if rd.rationale:
                    st.caption(rd.rationale)

        if res_adap.error:
            st.error(res_adap.error)

        st.success(res_adap.answer)

        if "adaptive_correct" in eval_info:
            verdict = "Correct" if eval_info["adaptive_correct"] else "Incorrect"
            st.caption(
                f"Judge: {verdict} · Tool Efficiency: {eval_info['adaptive_eff']*100:.0f}%"
            )

        lat_delta = res_adap.latency_sec - res_base.latency_sec
        tok_delta = res_adap.total_tokens - res_base.total_tokens
        cost_pct = (
            ((res_adap.cost_usd - res_base.cost_usd) / res_base.cost_usd) * 100.0
            if res_base.cost_usd > 0
            else 0.0
        )
        step_delta = res_adap.steps_count - res_base.steps_count

        a1, a2, a3 = st.columns(3)
        a1.metric("Latency", f"{res_adap.latency_sec:.2f} s", delta=f"{lat_delta:+.2f} s", delta_color="inverse")
        a2.metric("Tokens", f"{res_adap.total_tokens:,}", delta=f"{tok_delta:+,} ({cost_pct:+.0f}%)", delta_color="inverse")
        a3.metric("Steps", f"{res_adap.steps_count}", delta=f"{step_delta:+d}", delta_color="inverse")
        st.caption(f"Cost: \\${res_adap.cost_usd:.5f} vs \\${res_base.cost_usd:.5f}")

        _render_trace_expander(res_adap, "Adaptive Trace")


def _build_tool_imbalance_chart(m_base: Dict[str, Any], m_adap: Dict[str, Any]) -> go.Figure:
    tool_labels = [config.TOOL_METADATA[t]["label"] for t in config.TOOL_NAMES]
    min_counts = [m_base["minimal_tool_counts"].get(t, 0) for t in config.TOOL_NAMES]
    base_counts = [m_base["tool_usage_counts"].get(t, 0) for t in config.TOOL_NAMES]
    adap_counts = [m_adap["tool_usage_counts"].get(t, 0) for t in config.TOOL_NAMES]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Minimal Viable",
            y=tool_labels,
            x=min_counts,
            orientation="h",
            text=min_counts,
            textposition="outside",
            marker_color="#94a3b8",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Baseline",
            y=tool_labels,
            x=base_counts,
            orientation="h",
            text=base_counts,
            textposition="outside",
            marker_color="#ef4444",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Adaptive",
            y=tool_labels,
            x=adap_counts,
            orientation="h",
            text=adap_counts,
            textposition="outside",
            marker_color="#10b981",
        )
    )
    fig.update_layout(
        title="Tool Call Frequency (Fig. 5)",
        barmode="group",
        xaxis_title="Calls",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=55, b=30, l=120, r=25),
        height=340,
    )
    return fig


def _build_category_accuracy_chart(m_base: Dict[str, Any], m_adap: Dict[str, Any]) -> go.Figure:
    cats = [config.CATEGORY_LABELS[c] for c in config.CATEGORIES]
    base_acc = [m_base["by_category"][c]["accuracy_pct"] for c in config.CATEGORIES]
    adap_acc = [m_adap["by_category"][c]["accuracy_pct"] for c in config.CATEGORIES]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Baseline",
            x=cats,
            y=base_acc,
            text=[f"{v:.0f}%" for v in base_acc],
            textposition="outside",
            marker_color="#6366f1",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Adaptive",
            x=cats,
            y=adap_acc,
            text=[f"{v:.0f}%" for v in adap_acc],
            textposition="outside",
            marker_color="#10b981",
        )
    )
    fig.update_layout(
        title="Accuracy by Category",
        barmode="group",
        yaxis=dict(title="%", range=[0, 115]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=55, b=30, l=40, r=15),
        height=340,
    )
    return fig


def render_benchmark_dashboard(
    selected_model: str,
    selected_judge: str,
    benchmark_items: List[BenchmarkItem],
    ds_paths: Dict[str, Path],
) -> None:
    with st.expander("Run Batch Benchmark", expanded=False):
        max_q = max(1, len(benchmark_items))
        b_c1, b_c2, b_c3 = st.columns([2, 2, 2])
        num_items = b_c1.slider(
            "Questions",
            min_value=1,
            max_value=max_q,
            value=min(max_q, 20),
        )
        is_mock_judge_default = selected_judge == config.MOCK_MODEL_LABEL
        if st.session_state.get("_last_batch_judge") != selected_judge:
            st.session_state["_last_batch_judge"] = selected_judge
            st.session_state["batch_mock_judge"] = is_mock_judge_default
        use_mock_judge = b_c2.checkbox(
            "Mock Judge (offline)",
            key="batch_mock_judge",
        )
        effective_judge_model = (
            config.DEFAULT_JUDGE_MODEL if is_mock_judge_default else selected_judge
        )

        if b_c3.button("Run Batch", type="primary"):
            subset = benchmark_items[:num_items]
            baseline_agent, adaptive_agent = create_agent_pair(
                selected_model, mock_delay_sec=0.15
            )
            prog = st.progress(0.0, text="Running evaluation...")
            total_steps = len(subset) * 2

            def _cb_base(idx: int, total: int, ev: EvaluatedItem) -> None:
                prog.progress(idx / total_steps, text=f"Baseline {idx}/{total} ({ev.item.id})")

            def _cb_adap(idx: int, total: int, ev: EvaluatedItem) -> None:
                prog.progress((len(subset) + idx) / total_steps, text=f"Adaptive {idx}/{total} ({ev.item.id})")

            run_benchmark(
                agent=baseline_agent,
                items=subset,
                output_path=ds_paths["baseline_results_path"],
                use_mock_judge=use_mock_judge,
                judge_model_id=effective_judge_model,
                progress_callback=_cb_base,
                papers_dir=ds_paths["papers_dir"],
                db_path=ds_paths["db_path"],
            )
            run_benchmark(
                agent=adaptive_agent,
                items=subset,
                output_path=ds_paths["adaptive_results_path"],
                use_mock_judge=use_mock_judge,
                judge_model_id=effective_judge_model,
                progress_callback=_cb_adap,
                papers_dir=ds_paths["papers_dir"],
                db_path=ds_paths["db_path"],
            )
            prog.progress(1.0, text="Done")
            load_cached_results.clear()
            st.rerun()

    cached = load_cached_results(
        str(ds_paths["baseline_results_path"]),
        str(ds_paths["adaptive_results_path"]),
    )
    baseline_items_raw = [EvaluatedItem.model_validate(d) for d in cached["baseline"]]
    adaptive_items_raw = [EvaluatedItem.model_validate(d) for d in cached["adaptive"]]

    if not baseline_items_raw or not adaptive_items_raw:
        st.info(
            f"No saved results yet for **{selected_model}** on this dataset "
            f"(`{ds_paths['baseline_results_path'].name}` / `{ds_paths['adaptive_results_path'].name}`). "
            f"Open **Run Batch Benchmark** above to generate them."
        )
        return

    st.caption(
        f"Showing `{ds_paths['baseline_results_path'].name}` & `{ds_paths['adaptive_results_path'].name}`"
    )

    base_by_id = {e.item.id: e for e in baseline_items_raw}
    adap_by_id = {e.item.id: e for e in adaptive_items_raw}
    common_ids = [qid for qid in base_by_id if qid in adap_by_id]

    if set(base_by_id.keys()) != set(adap_by_id.keys()):
        st.warning(
            f"Mismatched result subsets (Baseline: {len(base_by_id)}, Adaptive: {len(adap_by_id)}). "
            f"Metrics are computed on the {len(common_ids)} shared questions."
        )
    if not common_ids:
        st.error("No shared question IDs between `baseline_results.json` and `adaptive_results.json`.")
        return

    baseline_items = [base_by_id[qid] for qid in common_ids]
    adaptive_items = [adap_by_id[qid] for qid in common_ids]

    m_base = compute_aggregate_metrics(baseline_items)
    m_adap = compute_aggregate_metrics(adaptive_items)

    acc_delta = m_adap["accuracy_pct"] - m_base["accuracy_pct"]
    steps_delta = m_adap["avg_steps"] - m_base["avg_steps"]
    eff_delta = m_adap["avg_efficiency_pct"] - m_base["avg_efficiency_pct"]
    lat_delta = m_adap["avg_latency_sec"] - m_base["avg_latency_sec"]
    cost_pct = (
        ((m_adap["total_cost_usd"] - m_base["total_cost_usd"]) / m_base["total_cost_usd"])
        * 100.0
        if m_base["total_cost_usd"] > 0
        else 0.0
    )

    st.caption("Baseline (ReAct)")
    b1, b2, b3, b4, b5 = st.columns(5)
    b1.metric("Accuracy", f"{m_base['accuracy_pct']:.1f}%")
    b2.metric("Avg Steps", f"{m_base['avg_steps']:.2f}")
    b3.metric("Tool Efficiency", f"{m_base['avg_efficiency_pct']:.1f}%")
    b4.metric("Avg Latency", f"{m_base['avg_latency_sec']:.2f} s")
    b5.metric("Total Cost", f"${m_base['total_cost_usd']:.4f}")

    st.caption("Adaptive Agent (vs. Baseline)")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Accuracy", f"{m_adap['accuracy_pct']:.1f}%", delta=f"{acc_delta:+.1f} pp")
    k2.metric("Avg Steps", f"{m_adap['avg_steps']:.2f}", delta=f"{steps_delta:+.2f}", delta_color="inverse")
    k3.metric("Tool Efficiency", f"{m_adap['avg_efficiency_pct']:.1f}%", delta=f"{eff_delta:+.1f} pp")
    k4.metric("Avg Latency", f"{m_adap['avg_latency_sec']:.2f} s", delta=f"{lat_delta:+.2f} s", delta_color="inverse")
    k5.metric("Total Cost", f"${m_adap['total_cost_usd']:.4f}", delta=f"{cost_pct:+.0f}%", delta_color="inverse")

    r2_c1, r2_c2 = st.columns(2)
    with r2_c1:
        st.plotly_chart(_build_tool_imbalance_chart(m_base, m_adap), width="stretch")
    with r2_c2:
        st.plotly_chart(_build_category_accuracy_chart(m_base, m_adap), width="stretch")

    st.divider()

    st.subheader("Error Analysis")
    all_ids = list(dict.fromkeys(list(base_by_id.keys()) + list(adap_by_id.keys())))

    rows: List[Dict[str, Any]] = []
    for qid in all_ids:
        eb = base_by_id.get(qid)
        ea = adap_by_id.get(qid)
        ref = ea or eb
        if ref is None:
            continue
        b_ok = eb.is_correct if eb else None
        a_ok = ea.is_correct if ea else None
        rows.append(
            {
                "ID": qid,
                "Category": config.CATEGORY_LABELS.get(ref.item.category, ref.item.category),
                "Difficulty": config.DIFFICULTY_LABELS.get(ref.item.difficulty, ref.item.difficulty),
                "Question": ref.item.question,
                "Baseline": "Correct" if b_ok else ("Incorrect" if b_ok is False else "—"),
                "Adaptive": "Correct" if a_ok else ("Incorrect" if a_ok is False else "—"),
                "Diff": (b_ok is not None and a_ok is not None and b_ok != a_ok),
                "Steps (B→A)": f"{eb.result.steps_count if eb else '-'}→{ea.result.steps_count if ea else '-'}",
                "Efficiency (B→A)": (
                    f"{eb.tool_efficiency*100:.0f}%→{ea.tool_efficiency*100:.0f}%"
                    if (eb and ea)
                    else "—"
                ),
                "Fallback": (
                    "Yes"
                    if (ea and ea.result.router_decision and ea.result.router_decision.fallback_triggered)
                    else "No"
                ),
                "Ground Truth": ref.item.ground_truth,
                "Baseline Answer": eb.result.answer if eb else "",
                "Adaptive Answer": ea.result.answer if ea else "",
                "Judge Rationale (Baseline)": eb.judge_rationale if eb else "",
                "Judge Rationale (Adaptive)": ea.judge_rationale if ea else "",
            }
        )

    df = pd.DataFrame(rows)
    f1, f2, f3 = st.columns([2, 2, 2])
    cat_options = sorted(df["Category"].unique().tolist()) if not df.empty else []
    diff_options = (
        [d for d in ["Easy", "Medium", "Hard"] if d in df["Difficulty"].values]
        if not df.empty
        else []
    )

    sel_cats = f1.multiselect("Category", options=cat_options, default=cat_options)
    sel_diffs = f2.multiselect("Difficulty", options=diff_options, default=diff_options)
    only_diffs = f3.checkbox("Only differences (one correct, one incorrect)", value=False)

    filtered = df[df["Category"].isin(sel_cats) & df["Difficulty"].isin(sel_diffs)]
    if only_diffs:
        filtered = filtered[filtered["Diff"]]

    display_cols = [c for c in filtered.columns if c != "Diff"]
    st.caption(f"{len(filtered)} / {len(df)} questions")
    st.dataframe(filtered[display_cols], width="stretch", hide_index=True)


def main() -> None:
    selected_model, selected_judge, _selected_dataset, ds_paths, benchmark_items = render_sidebar()
    tools = get_cached_tools(str(ds_paths["db_path"]))

    tab_live, tab_dash = st.tabs(["Live Arena", "Benchmark Dashboard"])
    with tab_live:
        render_live_arena(selected_model, selected_judge, benchmark_items, tools, ds_paths)
    with tab_dash:
        render_benchmark_dashboard(selected_model, selected_judge, benchmark_items, ds_paths)


if __name__ == "__main__":
    main()
