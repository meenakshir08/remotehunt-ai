"""Remote job hunter — main multi-agent command center page."""

from __future__ import annotations

from datetime import datetime
import time
from typing import Any

import pandas as pd
import streamlit as st

from agent_system.config import GROQ_MODEL, which_provider
from agent_system.graph import build_remote_hunt_graph, run_application_pack_for_job
from agent_system.portal_data import SAMPLE_PROFILES

PORTAL_OPTIONS = {
    "naukri": "Naukri (India remote)",
    "linkedin": "LinkedIn (remote & geo)",
    "global_remote": "Global remote (Wellfound / RemoteOK / Remotive)",
}

MODE_OPTIONS = [
    "Full campaign (scout + fit + tailored pack)",
    "Audit only (scout + fit ranking)",
]


def _apply_persona_preset() -> None:
    """Update form-backed session state fields when the user switches preset persona."""
    persona = st.session_state.selected_persona
    profile = SAMPLE_PROFILES[persona]
    st.session_state.target_role = profile["target_role"]
    st.session_state.location_tz = profile["location_tz"]
    st.session_state.notice_period = profile["notice_period"]
    st.session_state.comp_expectation = profile["comp_expectation"]
    st.session_state.candidate_resume = profile["resume"]


def _format_pack_markdown(result: dict[str, Any]) -> str:
    """Render the complete ranked report and verified application pack as downloadable Markdown."""
    fit = result.get("fit_report", {})
    pack = result.get("application_pack", {})
    lines = [
        "# RemoteHunt AI — Multi-Agent Campaign Report",
        f"Generated: {result.get('timestamp', '')}",
        f"Target Role: {result.get('target_role', '')}",
        f"Portals Scouted: {', '.join(result.get('selected_portals', []))}",
        "",
        "## Cross-Portal Strategy Summary",
        fit.get("strategy_summary", ""),
        "",
        "## Ranked Remote Job Evaluations",
    ]
    for item in fit.get("evaluations", []):
        lines.append(
            f"- **{item['job_id']} · {item['title']}** ({item['company']} — {item['portal']}): "
            f"Fit **{item['fit_score']}/100** | Verdict: `{item['remote_verdict']}` | Comp: {item['compensation']}\n"
            f"  - Matched: {', '.join(item.get('matched_skills', []))}\n"
            f"  - Missing: {', '.join(item.get('missing_skills', [])) or 'None'}\n"
            f"  - Red Flags: {item.get('red_flags', 'None')}\n"
            f"  - Rationale: {item.get('rationale', '')}"
        )

    if pack:
        lines.extend(
            [
                "",
                f"## Verified Application Pack ({pack.get('target_role_summary', '')})",
                f"Reviewer Gate Verdict: **{result.get('review_verdict', '')}**",
                "",
                "### Tailored ATS Resume Bullets",
            ]
        )
        for bullet in pack.get("tailored_resume_bullets", []):
            lines.append(f"- {bullet}")
        lines.extend(
            [
                "",
                "### Honest ATS Keywords to Highlight",
                ", ".join(pack.get("ats_keywords_to_add", [])),
                "",
                "### Portal Cover Note / Naukri Summary",
                pack.get("portal_cover_note", ""),
                "",
                "### LinkedIn Hiring Manager Cold DM",
                pack.get("linkedin_hm_dm", ""),
                "",
                "### Remote Async & Timezone Pitch",
                pack.get("async_timezone_pitch", ""),
            ]
        )
    return "\n".join(lines)


st.title("Remote job hunter", icon=":material/travel_explore:")
st.caption(
    "Supervisor + Orchestrator `Send()` + Tool-Isolated Portal Scouts + Maker-Checker 3-Reviewer Vote "
    f"running on Groq `{GROQ_MODEL}`."
)

# ---------------------------------------------------------------------------
# Candidate profile & campaign controls
# ---------------------------------------------------------------------------
with st.container(border=True):
    top_row = st.columns([2, 1], vertical_alignment="bottom")
    with top_row[0]:
        st.selectbox(
            "Load sample candidate persona",
            options=list(SAMPLE_PROFILES.keys()),
            key="selected_persona",
            on_change=_apply_persona_preset,
            help="Selecting a preset populates the fields below; you can edit any field freely.",
        )
    with top_row[1]:
        use_live_api = st.toggle(
            "Live Remotive API feed",
            value=False,
            key="use_live_api_toggle",
            help="When enabled, the Global Remote specialist queries Remotive's live public API alongside curated Wellfound/RemoteOK listings.",
        )

    with st.form("hunt_config_form", border=False):
        row_1 = st.columns(2)
        target_role = row_1[0].text_input(
            "Target remote role",
            key="target_role",
        )
        location_tz = row_1[1].text_input(
            "Location and timezone",
            key="location_tz",
        )

        row_2 = st.columns(2)
        notice_period = row_2[0].text_input(
            "Notice period / availability",
            key="notice_period",
        )
        comp_expectation = row_2[1].text_input(
            "Compensation expectation",
            key="comp_expectation",
        )

        candidate_resume = st.text_area(
            "Candidate resume / experience ground truth",
            height=155,
            key="candidate_resume",
            help="The Maker-Checker grounding reviewer rejects any claim not supported by this text.",
        )

        ctrl_row = st.columns([2, 2], vertical_alignment="bottom")
        selected_portal_labels = ctrl_row[0].pills(
            "Target job portals",
            options=list(PORTAL_OPTIONS.values()),
            default=list(PORTAL_OPTIONS.values()),
            selection_mode="multi",
            key="portal_pills",
        )
        run_mode_label = ctrl_row[1].segmented_control(
            "Workflow scope",
            options=MODE_OPTIONS,
            default=MODE_OPTIONS[0],
            key="run_mode_control",
        )

        submit_clicked = st.form_submit_button(
            "Launch multi-agent hunt",
            type="primary",
            icon=":material/rocket_launch:",
            width="stretch",
        )

# ---------------------------------------------------------------------------
# Multi-agent execution
# ---------------------------------------------------------------------------
if submit_clicked:
    provider = which_provider(st.session_state.groq_api_key_override)
    if provider == "none":
        st.error(
            "No Groq or DeepSeek API key found. Add `GROQ_API_KEY` to `.streamlit/secrets.toml` or `.env`, "
            "or enter a key in the sidebar override.",
            title="Missing API key",
            icon=":material/key_off:",
        )
    elif not selected_portal_labels:
        st.warning("Select at least one job portal before launching.", icon=":material/warning:")
    elif not candidate_resume.strip() or not target_role.strip():
        st.warning("Provide both a target role and candidate resume.", icon=":material/warning:")
    else:
        label_to_portal = {v: k for k, v in PORTAL_OPTIONS.items()}
        selected_portals = [label_to_portal[lbl] for lbl in selected_portal_labels]
        run_mode = "full" if run_mode_label == MODE_OPTIONS[0] else "audit_only"

        initial_state = {
            "target_role": target_role.strip(),
            "selected_portals": selected_portals,
            "candidate_resume": candidate_resume.strip(),
            "location_tz": location_tz.strip(),
            "notice_period": notice_period.strip(),
            "comp_expectation": comp_expectation.strip(),
            "use_live_api": use_live_api,
            "run_mode": run_mode,
            "selected_job_id": "",
            "portal_plan": [],
            "portal_findings": [],
            "fit_report": {},
            "application_pack": {},
            "review_verdict": "",
            "review_votes": [],
            "rewrite_count": 0,
            "next_worker": "",
            "rounds": 0,
            "trace": [],
        }

        accumulated: dict[str, Any] = dict(initial_state)
        accumulated["trace"] = []
        accumulated["portal_findings"] = []

        live_container = st.container(border=True)
        with live_container:
            st.subheader("Live agent execution", icon=":material/timeline:")
            phase_notice = st.empty()
            phase_notice.info(
                "Supervisor and parallel portal scouts are querying Groq (`openai/gpt-oss-120b`). "
                "A full campaign typically takes 45–120 seconds.",
                icon=":material/hourglass_top:",
            )
            try:
                t_start = time.perf_counter()
                with st.spinner("Executing multi-agent workflow..."):
                    graph = build_remote_hunt_graph(
                        groq_override=st.session_state.groq_api_key_override
                    )

                    for update in graph.stream(initial_state, stream_mode="updates"):
                        for node_name, delta in update.items():
                            for k, v in delta.items():
                                if k in ("trace", "portal_findings") and isinstance(v, list):
                                    accumulated[k] = accumulated.get(k, []) + v
                                else:
                                    accumulated[k] = v

                            node_traces = delta.get("trace", [])
                            if node_traces:
                                for entry in node_traces:
                                    label = (
                                        f"{entry['agent']} · {entry['pattern']} "
                                        f"({entry['duration_s']}s)"
                                    )
                                    with st.status(label, type="step", state="complete"):
                                        st.write(entry["detail"])
                            else:
                                with st.status(f"Completed {node_name}", type="step", state="complete"):
                                    st.write(f"Node `{node_name}` finished.")

                phase_notice.empty()
                total_elapsed = round(time.perf_counter() - t_start, 2)
                st.status(
                    f"Campaign finished in {total_elapsed}s",
                    type="step",
                    state="complete",
                )

                accumulated["timestamp"] = datetime.now().strftime("%H:%M:%S")
                st.session_state.last_result = accumulated
                st.session_state.run_history.append(accumulated)
            except Exception as exc:
                err_msg = str(exc)
                if "429" in err_msg or "rate_limit" in err_msg.lower():
                    st.error(
                        "Groq rate limit (HTTP 429) reached. Wait ~30-60 seconds and run again, or switch to 'Audit only' mode to use fewer tokens.",
                        title="Groq rate limit reached",
                        icon=":material/hourglass_top:",
                    )
                else:
                    st.error(
                        f"Multi-agent pipeline stopped with an error: {err_msg}",
                        title="Agent execution failed",
                        icon=":material/error:",
                    )

# ---------------------------------------------------------------------------
# Results workspace
# ---------------------------------------------------------------------------
result = st.session_state.get("last_result")
if result:
    fit_report = result.get("fit_report", {})
    evaluations = fit_report.get("evaluations", [])
    app_pack = result.get("application_pack", {})
    findings = result.get("portal_findings", [])
    trace_entries = result.get("trace", [])

    # Handle row-level ButtonColumn click to tailor a pack for any chosen role
    def _handle_tailor_click() -> None:
        click = st.session_state.get("jobs_table_action")
        if not click:
            return
        row_idx = click["row"]
        if 0 <= row_idx < len(evaluations):
            st.session_state["_pending_tailor_eval"] = evaluations[row_idx]

    if pending_eval := st.session_state.pop("_pending_tailor_eval", None):
        with st.spinner(
            f"Running Maker-Checker team for {pending_eval['job_id']} ({pending_eval['company']})..."
        ):
            try:
                sub_res = run_application_pack_for_job(
                    candidate_resume=result["candidate_resume"],
                    location_tz=result["location_tz"],
                    notice_period=result["notice_period"],
                    comp_expectation=result["comp_expectation"],
                    target_eval=pending_eval,
                    groq_override=st.session_state.groq_api_key_override,
                )
                result["application_pack"] = sub_res.get("pack", {})
                result["review_verdict"] = sub_res.get("verdict", "PASS")
                result["review_votes"] = sub_res.get("votes", [])
                result["rewrite_count"] = sub_res.get("rewrites", 0)
                result["trace"] = result.get("trace", []) + sub_res.get("sub_trace", [])
                st.session_state.last_result = result
                app_pack = result["application_pack"]
                trace_entries = result["trace"]
                st.toast(
                    f"Application pack tailored for {pending_eval['job_id']}",
                    icon=":material/check_circle:",
                )
            except Exception as exc:
                st.error(
                    f"Could not tailor pack for {pending_eval['job_id']}: {exc}",
                    title="Tailoring failed",
                    icon=":material/error:",
                )

    st.subheader("Campaign results", icon=":material/fact_check:")
    tab_matches, tab_pack, tab_scouts, tab_trace = st.tabs(
        [
            "Ranked matches & traps",
            "Verified application pack",
            "Portal scout reports",
            "Execution trace",
        ],
        on_change="rerun",
    )

    if tab_matches.open:
        with tab_matches:
            true_remote_count = sum(
                1 for e in evaluations if e.get("remote_verdict") == "True Remote"
            )
            traps_count = sum(
                1
                for e in evaluations
                if e.get("remote_verdict") in ("Hybrid Trap", "Geo-Locked")
            )
            top_score = max((e.get("fit_score", 0) for e in evaluations), default=0)

            kpi_cols = st.columns(4)
            kpi_cols[0].metric("Roles evaluated", len(evaluations), border=True, height="stretch")
            kpi_cols[1].metric(
                "True remote eligible",
                true_remote_count,
                border=True,
                height="stretch",
            )
            kpi_cols[2].metric(
                "Hybrid / geo traps caught",
                traps_count,
                border=True,
                height="stretch",
            )
            kpi_cols[3].metric(
                "Top fit score",
                f"{top_score}/100",
                border=True,
                height="stretch",
            )

            if fit_report.get("strategy_summary"):
                st.info(
                    fit_report["strategy_summary"],
                    title=f"Recommended target: {fit_report.get('recommended_job_id', '')}",
                    icon=":material/recommend:",
                )

            if evaluations:
                eval_df = pd.DataFrame(evaluations)
                eval_df["tailor_action"] = ":material/edit_note: Tailor pack"

                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "dataset": {
                            "source": eval_df[
                                ["job_id", "fit_score", "company", "remote_verdict"]
                            ]
                        },
                        "xAxis": {"type": "category"},
                        "yAxis": {"type": "value", "max": 100, "name": "Fit score"},
                        "series": [
                            {
                                "type": "bar",
                                "encode": {
                                    "x": "job_id",
                                    "y": "fit_score",
                                    "tooltip": ["company", "remote_verdict", "fit_score"],
                                },
                            }
                        ],
                    },
                    height=260,
                    alt="Bar chart comparing fit scores from 0 to 100 across evaluated remote jobs",
                )

                st.dataframe(
                    eval_df[
                        [
                            "job_id",
                            "title",
                            "company",
                            "portal",
                            "fit_score",
                            "remote_verdict",
                            "compensation",
                            "matched_skills",
                            "red_flags",
                            "tailor_action",
                        ]
                    ],
                    hide_index=True,
                    column_config={
                        "job_id": st.column_config.TextColumn("Job ID", pinned=True),
                        "title": st.column_config.TextColumn("Role"),
                        "company": st.column_config.TextColumn("Company"),
                        "portal": st.column_config.TextColumn("Portal"),
                        "fit_score": st.column_config.ProgressColumn(
                            "Fit", min_value=0, max_value=100, format="%d%%"
                        ),
                        "remote_verdict": st.column_config.TextColumn("Remote verdict"),
                        "compensation": st.column_config.TextColumn("Compensation"),
                        "matched_skills": st.column_config.ListColumn("Matched skills"),
                        "red_flags": st.column_config.TextColumn("Red flags"),
                        "tailor_action": st.column_config.ButtonColumn(
                            "Tailor",
                            type="secondary",
                            on_click=_handle_tailor_click,
                            key="jobs_table_action",
                        ),
                    },
                    alt="Ranked evaluation table of discovered remote jobs with fit scores, remote verdicts, and red flags",
                )
                st.caption("Click 'Tailor pack' on any row to run the 3-reviewer Maker-Checker team for that role.")

    if tab_pack.open:
        with tab_pack:
            if not app_pack:
                st.info(
                    "No application pack generated yet. Click 'Tailor pack' on any row in Ranked matches & traps, or run in Full campaign mode.",
                    title="Application pack not generated",
                    icon=":material/edit_note:",
                )
            else:
                verdict = result.get("review_verdict", "PASS")
                rewrites = result.get("rewrite_count", 0)
                badge_color = "green" if verdict == "PASS" else "orange"
                with st.container(horizontal=True, vertical_alignment="center"):
                    st.markdown(f"### {app_pack.get('target_role_summary', '')}")
                    st.badge(
                        f"3-Reviewer Gate: {verdict} (rewrites: {rewrites})",
                        icon=":material/verified:" if verdict == "PASS" else ":material/warning:",
                        color=badge_color,
                    )

                votes = result.get("review_votes", [])[-3:]
                if votes:
                    vote_cols = st.columns(len(votes))
                    for col, vote in zip(vote_cols, votes):
                        with col.container(border=True, height="stretch"):
                            v_status = "PASS" if vote.get("passed") else "FAIL"
                            v_color = "green" if vote.get("passed") else "red"
                            st.badge(
                                f"{vote.get('reviewer', 'Reviewer')}: {v_status}",
                                color=v_color,
                            )
                            st.caption(vote.get("issues", "none"))

                pack_cols = st.columns(2)
                with pack_cols[0].container(border=True, height="stretch"):
                    st.markdown("#### Tailored ATS resume bullets")
                    for bullet in app_pack.get("tailored_resume_bullets", []):
                        st.markdown(f"- {bullet}")
                    st.markdown("**Honest ATS keywords to include**")
                    st.write(", ".join(app_pack.get("ats_keywords_to_add", [])))

                with pack_cols[1].container(border=True, height="stretch"):
                    st.markdown("#### Portal cover note / recruiter summary")
                    st.write(app_pack.get("portal_cover_note", ""))
                    st.markdown("#### LinkedIn hiring manager cold DM")
                    st.code(app_pack.get("linkedin_hm_dm", ""), language="text")
                    st.markdown("#### Timezone, async & notice pitch")
                    st.write(app_pack.get("async_timezone_pitch", ""))

                st.download_button(
                    "Download full campaign pack (.md)",
                    data=_format_pack_markdown(result),
                    file_name=f"remotehunt_{app_pack.get('target_job_id', 'pack')}.md",
                    mime="text/markdown",
                    icon=":material/download:",
                    width="stretch",
                )

    if tab_scouts.open:
        with tab_scouts:
            if not findings:
                st.caption("No portal scout reports recorded.")
            else:
                for item in findings:
                    with st.container(border=True):
                        st.markdown(f"#### {item.get('portal_label', item.get('portal', ''))}")
                        st.caption(
                            f"Query: `{item.get('search_query', '')}` · Focus: {item.get('focus_angle', '')}"
                        )
                        st.markdown(item.get("report", ""))

    if tab_trace.open:
        with tab_trace:
            if trace_entries:
                trace_df = pd.DataFrame(trace_entries)
                st.dataframe(
                    trace_df,
                    hide_index=True,
                    column_config={
                        "agent": st.column_config.TextColumn("Agent / Node"),
                        "pattern": st.column_config.TextColumn("Pattern"),
                        "detail": st.column_config.TextColumn("Action & Outcome"),
                        "duration_s": st.column_config.NumberColumn("Latency (s)", format="%.2fs"),
                    },
                    alt="Execution trace table showing each agent step, multi-agent pattern, outcome, and latency",
                )
