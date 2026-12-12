"""RemoteHunt AI — Multi-agent remote job intelligence & application studio."""

from __future__ import annotations

import streamlit as st

from agent_system.config import GROQ_MODEL, which_provider
from agent_system.portal_data import SAMPLE_PROFILES

st.set_page_config(
    page_icon=":material/travel_explore:",
    layout="wide",
)

# Initialize shared session state in one place.
default_persona = next(iter(SAMPLE_PROFILES.keys()))
default_profile = SAMPLE_PROFILES[default_persona]

st.session_state.setdefault("selected_persona", default_persona)
st.session_state.setdefault("target_role", default_profile["target_role"])
st.session_state.setdefault("location_tz", default_profile["location_tz"])
st.session_state.setdefault("notice_period", default_profile["notice_period"])
st.session_state.setdefault("comp_expectation", default_profile["comp_expectation"])
st.session_state.setdefault("candidate_resume", default_profile["resume"])
st.session_state.setdefault("groq_api_key_override", "")
st.session_state.setdefault("last_result", None)
st.session_state.setdefault("run_history", [])

with st.sidebar:
    st.markdown("### RemoteHunt AI")
    st.caption("Multi-agent remote job intelligence across Naukri, LinkedIn, and global remote boards.")

    provider = which_provider(st.session_state.groq_api_key_override)
    if provider == "Groq":
        st.badge(f"Groq · {GROQ_MODEL}", icon=":material/bolt:", color="green")
    elif provider == "DeepSeek":
        st.badge("DeepSeek fallback active", icon=":material/memory:", color="blue")
    else:
        st.badge("API key required", icon=":material/key_off:", color="red")

    key_box = st.expander(
        "API key override",
        icon=":material/key:",
        key="api_key_expander",
        on_change="rerun",
    )
    if key_box.open:
        with key_box:
            st.text_input(
                "Groq API key",
                type="password",
                key="groq_api_key_override",
                placeholder="gsk_...",
                help="Optional override. By default keys load from .streamlit/secrets.toml or .env.",
            )

    st.caption("Built with LangGraph & Groq")

page = st.navigation(
    [
        st.Page(
            "app_pages/job_hunt.py",
            title="Remote job hunter",
            icon=":material/travel_explore:",
            default=True,
        ),
        st.Page(
            "app_pages/architecture.py",
            title="Multi-agent architecture",
            icon=":material/hub:",
        ),
        st.Page(
            "app_pages/run_history.py",
            title="Run analytics",
            icon=":material/analytics:",
        ),
    ]
)

page.run()
