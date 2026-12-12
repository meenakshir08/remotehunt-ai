"""Tests for RemoteHunt AI multi-agent logic and Streamlit UI."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_system.config import GROQ_MODEL, get_secret, which_provider
from agent_system.portal_data import (
    SAMPLE_PROFILES,
    build_global_remote_tools,
    build_linkedin_tools,
    build_naukri_tools,
)


def test_portal_tools_isolated():
    naukri_tools = {t.name: t for t in build_naukri_tools()}
    linkedin_tools = {t.name: t for t in build_linkedin_tools()}
    global_tools = {t.name: t for t in build_global_remote_tools(use_live_api=False)}

    assert set(naukri_tools.keys()) == {"search_naukri_remote_jobs", "get_naukri_portal_rules"}
    assert set(linkedin_tools.keys()) == {"search_linkedin_remote_jobs", "get_linkedin_outreach_rules"}
    assert set(global_tools.keys()) == {"search_global_remote_boards", "get_global_async_criteria"}

    naukri_res = json.loads(naukri_tools["search_naukri_remote_jobs"].invoke({"role_keywords": "Python LangGraph"}))
    assert len(naukri_res) >= 3
    assert naukri_res[0]["job_id"] == "NK-101"

    global_res = json.loads(global_tools["search_global_remote_boards"].invoke({"role_keywords": "LangGraph Groq"}))
    assert "listings" in global_res
    assert len(global_res["listings"]) >= 1


def test_config_reads_secrets_and_model_constant():
    assert GROQ_MODEL == "openai/gpt-oss-120b"
    assert which_provider("gsk_test_override") == "Groq"
    assert get_secret("GROQ_API_KEY", override="gsk_custom") == "gsk_custom"


def test_streamlit_multipage_navigation_and_persona_switch():
    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=10).run()
    assert not at.exception

    # Verify default persona populates role
    default_persona = next(iter(SAMPLE_PROFILES.keys()))
    assert at.text_input(key="target_role").value == SAMPLE_PROFILES[default_persona]["target_role"]

    # Switch persona and verify fields update
    second_persona = list(SAMPLE_PROFILES.keys())[1]
    at.selectbox(key="selected_persona").select(second_persona).run()
    assert not at.exception
    assert at.text_input(key="target_role").value == SAMPLE_PROFILES[second_persona]["target_role"]

    # Switch to Architecture page
    at.switch_page("app_pages/architecture.py").run()
    assert not at.exception

    # Switch to Run Analytics page
    at.switch_page("app_pages/run_history.py").run()
    assert not at.exception


def test_mocked_results_render_cleanly():
    sample_result = {
        "timestamp": "12:30:00",
        "target_role": "Senior Python / AI / LangGraph Engineer",
        "selected_portals": ["naukri", "linkedin"],
        "candidate_resume": SAMPLE_PROFILES["Senior Python & GenAI Engineer (India Remote)"]["resume"],
        "location_tz": "Bengaluru, India",
        "notice_period": "30 days",
        "comp_expectation": "38-48 LPA",
        "fit_report": {
            "recommended_job_id": "NK-101",
            "strategy_summary": "Target NK-101 and LI-201; skip hybrid trap NK-102.",
            "evaluations": [
                {
                    "job_id": "NK-101",
                    "title": "Senior GenAI & LangGraph Backend Engineer",
                    "company": "Kinetix AI Labs",
                    "portal": "Naukri",
                    "fit_score": 92,
                    "remote_verdict": "True Remote",
                    "compensation": "36-46 LPA INR",
                    "matched_skills": ["Python", "FastAPI", "LangGraph"],
                    "missing_skills": [],
                    "red_flags": "None",
                    "rationale": "Strong match across LangGraph and FastAPI.",
                },
                {
                    "job_id": "NK-102",
                    "title": "Lead Python AI Engineer - Remote",
                    "company": "VerveFin Solutions",
                    "portal": "Naukri",
                    "fit_score": 25,
                    "remote_verdict": "Hybrid Trap",
                    "compensation": "32-40 LPA INR",
                    "matched_skills": ["Python"],
                    "missing_skills": ["15-day notice"],
                    "red_flags": "2 days/week office in Bengaluru",
                    "rationale": "Disqualified due to hybrid mandate.",
                },
            ],
        },
        "application_pack": {
            "target_job_id": "NK-101",
            "target_role_summary": "Senior GenAI & LangGraph Backend Engineer @ Kinetix AI Labs (Naukri)",
            "tailored_resume_bullets": ["Built multi-agent workflows in LangGraph and FastAPI."],
            "ats_keywords_to_add": ["LangGraph", "FastAPI", "pgvector"],
            "portal_cover_note": "Relevant experience building LangGraph pipelines.",
            "linkedin_hm_dm": "Hi Meera — built LangGraph workflows cutting review time 62%.",
            "async_timezone_pitch": "Based in Bengaluru (IST), 30-day notice negotiable to 15 days.",
        },
        "review_verdict": "PASS",
        "review_votes": [
            {"reviewer": "Grounding & Truth Reviewer", "passed": True, "issues": "none"},
            {"reviewer": "Portal & ATS Reviewer", "passed": True, "issues": "none"},
            {"reviewer": "Clarity & Outreach Tone Reviewer", "passed": True, "issues": "none"},
        ],
        "rewrite_count": 0,
        "portal_findings": [
            {
                "portal": "naukri",
                "portal_label": "Naukri (India Remote)",
                "search_query": "Python LangGraph",
                "focus_angle": "Check notice period and hybrid traps",
                "report": "Found NK-101 (True Remote) and NK-102 (Hybrid Trap).",
            }
        ],
        "trace": [
            {
                "agent": "Supervisor (Round 1)",
                "pattern": "Supervisor Loop",
                "detail": "Next -> portal_orchestrator",
                "duration_s": 0.4,
            }
        ],
    }

    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=10)
    at.session_state["last_result"] = sample_result
    at.session_state["run_history"] = [sample_result]
    at.run()
    assert not at.exception
    assert len(at.metric) >= 4
    assert len(at.dataframe) >= 1

    at.switch_page("app_pages/run_history.py").run()
    assert not at.exception
    assert len(at.metric) >= 4


if __name__ == "__main__":
    test_portal_tools_isolated()
    print("[OK] test_portal_tools_isolated")
    test_config_reads_secrets_and_model_constant()
    print("[OK] test_config_reads_secrets_and_model_constant")
    test_streamlit_multipage_navigation_and_persona_switch()
    print("[OK] test_streamlit_multipage_navigation_and_persona_switch")
    test_mocked_results_render_cleanly()
    print("[OK] test_mocked_results_render_cleanly")
    print("ALL TESTS PASSED")

