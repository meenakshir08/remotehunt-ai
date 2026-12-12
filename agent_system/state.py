"""Pydantic schemas and LangGraph state definitions for RemoteHunt AI."""

from __future__ import annotations

import operator
from typing import Annotated, Literal
from typing_extensions import TypedDict

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Structured Output Schemas (used with model.with_structured_output)
# ---------------------------------------------------------------------------


class PortalSubtask(BaseModel):
    portal: Literal["naukri", "linkedin", "global_remote"] = Field(
        description="Target portal specialist to run"
    )
    search_query: str = Field(
        description="Short 3-6 keyword search query tailored to this portal"
    )
    focus_angle: str = Field(
        description="One sentence explaining what portal-specific traps or criteria to inspect"
    )


class PortalPlan(BaseModel):
    subtasks: list[PortalSubtask] = Field(
        description="One subtask per selected portal"
    )


class JobEvaluationItem(BaseModel):
    job_id: str = Field(description="Exact job_id from the discovered listings")
    title: str = Field(description="Job title")
    company: str = Field(description="Company name")
    portal: str = Field(description="Source portal name")
    fit_score: int = Field(description="Overall fit score from 0 to 100", ge=0, le=100)
    remote_verdict: Literal["True Remote", "Hybrid Trap", "Geo-Locked", "Verify Geo"] = Field(
        description="Remote eligibility verdict for this candidate"
    )
    compensation: str = Field(description="Compensation band from listing")
    matched_skills: list[str] = Field(description="Skills present in both resume and job")
    missing_skills: list[str] = Field(description="Important job skills missing from resume")
    red_flags: str = Field(description="Concise red flag summary or 'None'")
    rationale: str = Field(description="One to two sentences explaining the score and verdict")


class FitAnalysisReport(BaseModel):
    recommended_job_id: str = Field(description="job_id of the single best eligible True Remote match")
    evaluations: list[JobEvaluationItem] = Field(
        description="Ranked list of evaluated jobs, highest fit_score first"
    )
    strategy_summary: str = Field(
        description="Two sentence cross-portal strategy recommendation for the candidate"
    )


class SupervisorDecision(BaseModel):
    reason: str = Field(
        description="One concise sentence explaining why this next step is needed based on status"
    )
    next_worker: Literal[
        "portal_orchestrator",
        "fit_analyst",
        "application_team",
        "FINISH",
    ] = Field(description="Next specialist or team to invoke, or FINISH when done")


class ApplicationPack(BaseModel):
    target_job_id: str = Field(description="job_id of the role this pack targets")
    target_role_summary: str = Field(description="Job title, company, and portal")
    tailored_resume_bullets: list[str] = Field(
        description="4-5 ATS-optimized resume bullets strictly grounded in the candidate's real experience"
    )
    ats_keywords_to_add: list[str] = Field(
        description="Honest keywords from the job description that match the candidate's true background"
    )
    portal_cover_note: str = Field(
        description="Portal-tailored cover note or Naukri recruiter summary (100-150 words)"
    )
    linkedin_hm_dm: str = Field(
        description="Concise LinkedIn cold DM to the hiring manager (under 75 words)"
    )
    async_timezone_pitch: str = Field(
        description="2-3 sentence pitch addressing remote async work, timezone overlap, and notice period"
    )


class ReviewerVote(BaseModel):
    passed: bool = Field(
        description="True only if the application pack satisfies this reviewer's strict criteria"
    )
    issues: str = Field(
        description="Specific factual, ATS, or tone issues to fix, or 'none' if passed"
    )


# ---------------------------------------------------------------------------
# LangGraph States
# ---------------------------------------------------------------------------


class ScoutPacket(TypedDict):
    """Isolated packet sent via Send() to a single Portal Specialist node."""

    portal: str
    search_query: str
    focus_angle: str
    candidate_profile: str
    use_live_api: bool


class ApplicationSubgraphState(TypedDict):
    """Private state for the Teams-of-Teams Application Maker-Checker subgraph."""

    candidate_resume: str
    target_job_json: str
    pack: dict
    votes: Annotated[list[dict], operator.add]
    review_notes: Annotated[list[str], operator.add]
    rewrites: int
    verdict: str
    sub_trace: Annotated[list[str], operator.add]


class HuntState(TypedDict):
    """Top-level Supervisor graph state."""

    target_role: str
    selected_portals: list[str]
    candidate_resume: str
    location_tz: str
    notice_period: str
    comp_expectation: str
    use_live_api: bool
    run_mode: str  # "full" | "audit_only"
    selected_job_id: str  # optional override to tailor for a specific job

    # Orchestrator outputs
    portal_plan: list[dict]
    portal_findings: Annotated[list[dict], operator.add]

    # Fit Analyst outputs
    fit_report: dict

    # Application Team (Subgraph) outputs
    application_pack: dict
    review_verdict: str
    review_votes: list[dict]
    rewrite_count: int

    # Supervisor loop tracking
    next_worker: str
    rounds: Annotated[int, operator.add]
    trace: Annotated[list[dict], operator.add]
