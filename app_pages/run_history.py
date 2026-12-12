"""Run analytics and historical audit log page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

st.title("Run analytics", icon=":material/analytics:")
st.caption("Inspect execution latency, trap detection rates, and reviewer votes across runs in this session.")

history: list[dict] = st.session_state.get("run_history", [])

if not history:
    st.info(
        "No multi-agent runs recorded in this session yet. Launch a hunt on the Remote job hunter page to see latency and quality telemetry here.",
        title="No runs yet",
        icon=":material/info:",
    )
else:
    summary_rows = []
    for idx, run in enumerate(history, start=1):
        evals = run.get("fit_report", {}).get("evaluations", [])
        traps = sum(1 for e in evals if e.get("remote_verdict") in ("Hybrid Trap", "Geo-Locked"))
        top_score = max((e.get("fit_score", 0) for e in evals), default=0)
        total_time = round(sum(step.get("duration_s", 0.0) for step in run.get("trace", [])), 2)
        summary_rows.append(
            {
                "run_num": idx,
                "timestamp": run.get("timestamp", ""),
                "target_role": run.get("target_role", ""),
                "portals": ", ".join(run.get("selected_portals", [])),
                "roles_evaluated": len(evals),
                "traps_caught": traps,
                "top_fit_score": top_score,
                "verdict": run.get("review_verdict") or "Audit only",
                "total_duration_s": total_time,
            }
        )

    summary_df = pd.DataFrame(summary_rows)

    kpi_cols = st.columns(4)
    kpi_cols[0].metric("Runs completed", len(summary_df), border=True, height="stretch")
    kpi_cols[1].metric(
        "Total traps caught",
        int(summary_df["traps_caught"].sum()),
        border=True,
        height="stretch",
    )
    kpi_cols[2].metric(
        "Best fit score",
        f"{int(summary_df['top_fit_score'].max())}/100",
        border=True,
        height="stretch",
    )
    kpi_cols[3].metric(
        "Avg total latency",
        f"{summary_df['total_duration_s'].mean():.1f}s",
        border=True,
        height="stretch",
    )

    st.subheader("Session runs", icon=":material/history:")
    st.dataframe(
        summary_df,
        hide_index=True,
        column_config={
            "run_num": st.column_config.NumberColumn("Run #", format="%d"),
            "timestamp": st.column_config.TextColumn("Time"),
            "target_role": st.column_config.TextColumn("Target role"),
            "portals": st.column_config.TextColumn("Portals"),
            "roles_evaluated": st.column_config.NumberColumn("Evaluated", format="%d"),
            "traps_caught": st.column_config.NumberColumn("Traps caught", format="%d"),
            "top_fit_score": st.column_config.ProgressColumn(
                "Top fit", min_value=0, max_value=100, format="%d%%"
            ),
            "verdict": st.column_config.TextColumn("Pack verdict"),
            "total_duration_s": st.column_config.NumberColumn("Total time (s)", format="%.2fs"),
        },
        alt="Summary table of multi-agent job hunt runs in the current session",
    )

    # Latest run per-agent latency breakdown with ECharts
    selected_idx = st.selectbox(
        "Inspect agent latency breakdown for run",
        options=list(range(len(history))),
        index=len(history) - 1,
        format_func=lambda i: f"Run #{i + 1} — {history[i].get('target_role', '')} ({history[i].get('timestamp', '')})",
        key="analytics_run_selector",
    )
    chosen_run = history[selected_idx]
    trace_df = pd.DataFrame(chosen_run.get("trace", []))
    if not trace_df.empty:
        st.subheader("Per-agent execution latency", icon=":material/speed:")
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "dataset": {"source": trace_df[["agent", "duration_s", "pattern"]]},
                "xAxis": {"type": "value", "name": "Seconds"},
                "yAxis": {"type": "category", "inverse": True},
                "grid": {"containLabel": True, "left": 16, "right": 24, "top": 16, "bottom": 32},
                "series": [
                    {
                        "type": "bar",
                        "encode": {
                            "x": "duration_s",
                            "y": "agent",
                            "tooltip": ["pattern", "duration_s"],
                        },
                    }
                ],
            },
            height=max(240, 48 + 32 * len(trace_df)),
            alt="Horizontal bar chart of execution time in seconds for each agent node in the selected run",
        )
