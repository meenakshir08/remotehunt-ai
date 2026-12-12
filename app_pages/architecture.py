"""Multi-agent architecture & design rationale page."""

from __future__ import annotations

import streamlit as st

from agent_system.graph import ARCHITECTURE_MERMAID

st.title("Multi-agent architecture", icon=":material/hub:")
st.caption(
    "Why remote job searching across Naukri, LinkedIn, and global remote boards needs a "
    "coordinated multi-agent team instead of a single prompt."
)

with st.container(border=True):
    st.subheader("The complex problem solved", icon=":material/psychology:")
    st.markdown(
        """
Remote job hunting across **Naukri**, **LinkedIn**, and **global remote boards (Wellfound, RemoteOK, Remotive)**
is notoriously fragmented and deceptive for a single LLM call:

1. **Portal-specific hidden traps**: Naukri listings labeled *Remote* frequently hide a 2-day Bengaluru/Hyderabad office commute or a strict 15-day notice cutoff; LinkedIn *Remote* roles frequently hide US/EU W2 geo-locks; global remote boards expect Deel/EOR readiness and async-first proof.
2. **Incompatible outreach & ATS rules**: A single generic cover letter fails everywhere — Naukri screens on dense ATS keyword alignment and notice-period buyout clarity, LinkedIn requires a sub-75-word metric-backed DM to beat 300+ Easy Apply applicants, and global boards want concrete UTC overlap and written RFC culture fit.
3. **Resume hallucination risk**: Asking one model to "tailor my resume and write outreach" often invents unverified frameworks, inflated metrics, or fake job titles.
"""
    )

st.subheader("Hierarchical team topology", icon=":material/account_tree:")
st.caption("Level 1 Supervisor coordinates an Orchestrator-Worker fan-out, a Fit Analyst, and a Teams-of-Teams Maker-Checker subgraph.")
st.mermaid_chart(
    ARCHITECTURE_MERMAID,
    alt="Flowchart showing Level 1 Supervisor routing between Portal Orchestrator parallel scouts, Fit Analyst, and Application Maker-Checker with 3 parallel reviewers",
)

st.subheader("Multi-agent patterns & concrete benefits", icon=":material/verified:")

benefit_cols = st.columns(2)
with benefit_cols[0].container(border=True, height="stretch"):
    st.markdown("**1. Parallel speed via Orchestrator + `Send`**")
    st.write(
        "The Portal Orchestrator decomposes the search and fans out Naukri, LinkedIn, and "
        "Global Remote scouts concurrently via LangGraph `Send()`, cutting multi-portal discovery latency."
    )
with benefit_cols[1].container(border=True, height="stretch"):
    st.markdown("**2. Tool & prompt isolation per portal**")
    st.write(
        "Each specialist agent (`create_agent`) sees only its own portal's search tool and screening rules, "
        "preventing cross-portal confusion between INR LPA / notice rules and USD EOR / geo-lock checks."
    )

benefit_cols_2 = st.columns(2)
with benefit_cols_2[0].container(border=True, height="stretch"):
    st.markdown("**3. Adaptive Supervisor with safety rails**")
    st.write(
        "A structured-output Supervisor inspects live state flags after every worker completes, deciding "
        "whether to scout, analyze fit, trigger the application team, or terminate within `MAX_SUPERVISOR_ROUNDS = 5`."
    )
with benefit_cols_2[1].container(border=True, height="stretch"):
    st.markdown("**4. Maker-Checker + 3-Reviewer vote**")
    st.write(
        "Inside a compiled Teams-of-Teams subgraph, three parallel reviewers (Grounding, ATS/Portal, Tone) "
        "vote on every tailored pack. If fewer than 2/3 approve, the Maker revises with their exact critique."
    )

st.subheader("Pattern mapping from Mission 7", icon=":material/schema:")
st.table(
    {
        "Pattern": [
            "Supervisor-Worker Loop",
            "Orchestrator-Worker (`Send`)",
            "Tool-Isolated Specialists",
            "Teams-of-Teams Subgraph",
            "Maker-Checker + 3-Reviewer Vote",
        ],
        "Component in RemoteHunt AI": [
            "`supervisor` node in `agent_system/graph.py`",
            "`portal_orchestrator` subgraph (`planner` -> parallel `portal_scout`)",
            "`naukri_scout`, `linkedin_scout`, `global_remote_scout`",
            "`portal_orchestrator` and `application_team` compiled subgraphs",
            "`tailor_maker` -> `[grounding, ats, tone]` -> `vote_tally`",
        ],
        "Primary Benefit": [
            "Dynamic state-driven routing + bounded execution guard",
            "Concurrent cross-portal discovery with isolated packets",
            "Clean context windows and zero tool leakage across portals",
            "Encapsulated private state (`votes`, `rewrites`) out of parent graph",
            "Eliminates fabricated resume claims and generic AI outreach",
        ],
    },
    alt="Mapping of five multi-agent patterns to RemoteHunt AI components and benefits",
)
