"""Hierarchical Multi-Agent LangGraph for RemoteHunt AI.

Combines four Mission 7 patterns:
1. Supervisor-Worker Loop (Level 1 adaptive coordinator with round safety rail)
2. Orchestrator-Worker with Send() parallel fan-out across job portals
3. Tool-Isolated Portal Specialists (Naukri, LinkedIn, Global Remote)
4. Teams-of-Teams Application Maker-Checker Subgraph with 3 Parallel Reviewers & Majority Vote
"""

from __future__ import annotations

import json
import operator
import time
from typing import Annotated, Any
from typing_extensions import TypedDict

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from agent_system.config import get_model
from agent_system.portal_data import (
    build_global_remote_tools,
    build_linkedin_tools,
    build_naukri_tools,
    get_all_known_listings,
)
from agent_system.state import (
    ApplicationPack,
    ApplicationSubgraphState,
    FitAnalysisReport,
    HuntState,
    PortalPlan,
    ReviewerVote,
    ScoutPacket,
    SupervisorDecision,
)

MAX_SUPERVISOR_ROUNDS = 5
MAX_APPLICATION_REWRITES = 2

PORTAL_LABELS = {
    "naukri": "Naukri (India Remote)",
    "linkedin": "LinkedIn (Remote & Geo)",
    "global_remote": "Global Remote (Wellfound / RemoteOK / Remotive)",
}


def _invoke_structured(model: Any, schema: type[Any], prompt: str) -> Any:
    """Invoke a Pydantic structured-output call with a single resilient retry."""
    structured = model.with_structured_output(schema)
    try:
        return structured.invoke(prompt)
    except Exception:
        # Retry once with an explicit reminder if the first structured parse hiccups.
        return structured.invoke(
            prompt + "\n\nReturn strictly valid structured fields matching the schema."
        )


# ---------------------------------------------------------------------------
# Subgraph A: Portal Orchestrator (Planner -> Send -> Portal Specialists)
# ---------------------------------------------------------------------------


class PortalOrchestratorState(TypedDict):
    target_role: str
    selected_portals: list[str]
    candidate_profile: str
    use_live_api: bool
    plan: list[dict]
    portal_findings: Annotated[list[dict], operator.add]
    sub_trace: Annotated[list[dict], operator.add]


def build_portal_orchestrator(groq_override: str | None = None):
    """Compile the Orchestrator-Worker subgraph that scouts portals in parallel."""
    planner_llm = get_model(temperature=0.0, max_tokens=400, groq_override=groq_override)
    scout_llm = get_model(temperature=0.0, max_tokens=900, groq_override=groq_override)

    def planner(state: PortalOrchestratorState) -> dict[str, Any]:
        t0 = time.perf_counter()
        portals = state["selected_portals"] or ["naukri", "linkedin", "global_remote"]
        portal_str = ", ".join(portals)
        plan = _invoke_structured(
            planner_llm,
            PortalPlan,
            (
                "You are a Remote Job Search Orchestrator. Create exactly one subtask for each "
                f"selected portal ({portal_str}) for this candidate.\n\n"
                f"Target role: {state['target_role']}\n"
                f"Candidate summary:\n{state['candidate_profile'][:600]}"
            ),
        )
        # Ensure selected portals are honored even if the model omits or duplicates one.
        by_portal = {item.portal: item.model_dump() for item in plan.subtasks}
        normalized_plan: list[dict] = []
        for p in portals:
            if p in by_portal:
                normalized_plan.append(by_portal[p])
            else:
                normalized_plan.append(
                    {
                        "portal": p,
                        "search_query": state["target_role"],
                        "focus_angle": f"Check remote eligibility, compensation, and hidden traps on {p}.",
                    }
                )
        elapsed = round(time.perf_counter() - t0, 2)
        return {
            "plan": normalized_plan,
            "sub_trace": [
                {
                    "agent": "Portal Orchestrator (Planner)",
                    "pattern": "Orchestrator-Worker",
                    "detail": f"Planned parallel scout tasks for {', '.join(portals)}",
                    "duration_s": elapsed,
                }
            ],
        }

    def fan_out(state: PortalOrchestratorState) -> list[Send]:
        return [
            Send(
                "portal_scout",
                {
                    "portal": item["portal"],
                    "search_query": item["search_query"],
                    "focus_angle": item["focus_angle"],
                    "candidate_profile": state["candidate_profile"],
                    "use_live_api": state["use_live_api"],
                },
            )
            for item in state["plan"]
        ]

    def portal_scout(packet: ScoutPacket) -> dict[str, Any]:
        """Tool-isolated Portal Specialist invoked via Send()."""
        t0 = time.perf_counter()
        portal = packet["portal"]

        if portal == "naukri":
            tools = build_naukri_tools()
            sys_prompt = (
                "You are the Naukri Remote Specialist Agent. Call BOTH your search tool and rules tool. "
                "Return the top 3 most relevant listings from Naukri, preserving exact job_id, title, company, "
                "work_mode, compensation, notice_period_req, skills, and red_flag_hint. Highlight any hybrid or "
                "15-day notice traps you discover."
            )
        elif portal == "linkedin":
            tools = build_linkedin_tools()
            sys_prompt = (
                "You are the LinkedIn Remote Specialist Agent. Call BOTH your search tool and rules tool. "
                "Return the top 3 most relevant listings from LinkedIn, preserving exact job_id, title, company, "
                "work_mode, compensation, applicant_competition, hiring_manager, skills, and red_flag_hint. "
                "Flag any US/EU geo-locked roles."
            )
        else:
            tools = build_global_remote_tools(use_live_api=packet["use_live_api"])
            sys_prompt = (
                "You are the Global Remote Boards Specialist Agent (Wellfound, RemoteOK, Remotive). "
                "Call BOTH your search tool and rules tool. Return the top 3 most relevant listings, preserving "
                "exact job_id, title, company, work_mode, compensation, skills, and red_flag_hint. Note EOR/async fit."
            )

        agent = create_agent(model=scout_llm, tools=tools, system_prompt=sys_prompt)
        result = agent.invoke(
            {
                "messages": [
                    HumanMessage(
                        content=(
                            f"Search query: {packet['search_query']}\n"
                            f"Focus angle: {packet['focus_angle']}\n"
                            f"Candidate profile snippet:\n{packet['candidate_profile'][:500]}"
                        )
                    )
                ]
            }
        )
        summary = result["messages"][-1].content.strip()
        elapsed = round(time.perf_counter() - t0, 2)
        label = PORTAL_LABELS.get(portal, portal)
        return {
            "portal_findings": [
                {
                    "portal": portal,
                    "portal_label": label,
                    "search_query": packet["search_query"],
                    "focus_angle": packet["focus_angle"],
                    "report": summary,
                }
            ],
            "sub_trace": [
                {
                    "agent": f"{label} Scout",
                    "pattern": "Router Specialist + Parallel Send",
                    "detail": f"Scouted with query '{packet['search_query']}'",
                    "duration_s": elapsed,
                }
            ],
        }

    builder = StateGraph(PortalOrchestratorState)
    builder.add_node("planner", planner)
    builder.add_node("portal_scout", portal_scout)
    builder.add_edge(START, "planner")
    builder.add_conditional_edges("planner", fan_out, ["portal_scout"])
    builder.add_edge("portal_scout", END)
    return builder.compile()


# ---------------------------------------------------------------------------
# Subgraph B: Application Pack Maker-Checker (Maker -> 3 Reviewers -> Tally)
# ---------------------------------------------------------------------------


def build_application_team(groq_override: str | None = None):
    """Compile the Teams-of-Teams Maker-Checker subgraph with 3 parallel reviewers."""
    maker_llm = get_model(temperature=0.2, max_tokens=1200, groq_override=groq_override)
    reviewer_llm = get_model(temperature=0.0, max_tokens=300, groq_override=groq_override)

    def tailor_maker(state: ApplicationSubgraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        rewrites = state.get("rewrites", 0)
        if rewrites == 0:
            instruction = (
                "Create a tailored remote job application pack for the target job using ONLY facts, "
                "metrics, percentages, employers, and skills explicitly written in the candidate's resume. "
                "NEVER invent new percentages, cost savings, test coverage numbers, or unverified tools."
            )
            revision_context = ""
        else:
            last_notes = state.get("review_notes", [])[-3:]
            instruction = (
                "Revise the previous application pack to fix every issue flagged by the reviewers. "
                "Remove any ungrounded claims and strictly obey portal word limits."
            )
            revision_context = (
                f"\n\nPrevious draft:\n{json.dumps(state.get('pack', {}), indent=2)}\n\n"
                f"Reviewer feedback to fix:\n- " + "\n- ".join(last_notes)
            )

        pack = _invoke_structured(
            maker_llm,
            ApplicationPack,
            (
                f"{instruction}\n\n"
                f"Target Job:\n{state['target_job_json']}\n\n"
                f"Candidate Resume:\n{state['candidate_resume']}"
                f"{revision_context}"
            ),
        )
        elapsed = round(time.perf_counter() - t0, 2)
        return {
            "pack": pack.model_dump(),
            "sub_trace": [
                {
                    "agent": f"Application Tailor Maker (v{rewrites + 1})",
                    "pattern": "Maker-Checker Subgraph",
                    "detail": f"Drafted tailored bullets, cover note, and HM DM for {pack.target_job_id}",
                    "duration_s": elapsed,
                }
            ],
        }

    def _make_reviewer(name: str, rubric: str):
        def reviewer_node(state: ApplicationSubgraphState) -> dict[str, Any]:
            t0 = time.perf_counter()
            vote = _invoke_structured(
                reviewer_llm,
                ReviewerVote,
                (
                    f"You are {name}. Check the application pack strictly against this rubric:\n{rubric}\n\n"
                    f"Candidate Resume (Ground Truth):\n{state['candidate_resume']}\n\n"
                    f"Target Job:\n{state['target_job_json']}\n\n"
                    f"Application Pack Draft:\n{json.dumps(state['pack'], indent=2)}"
                ),
            )
            elapsed = round(time.perf_counter() - t0, 2)
            mark = "PASS" if vote.passed else "FAIL"
            notes = [] if vote.passed else [f"{name}: {vote.issues}"]
            return {
                "votes": [{"reviewer": name, "passed": vote.passed, "issues": vote.issues}],
                "review_notes": notes,
                "sub_trace": [
                    {
                        "agent": name,
                        "pattern": "Parallel Reviewer Vote",
                        "detail": f"{mark} — {vote.issues}",
                        "duration_s": elapsed,
                    }
                ],
            }

        return reviewer_node

    grounding_reviewer = _make_reviewer(
        "Grounding & Truth Reviewer",
        "PASS only if every skill, job title, company, year, and metric in tailored_resume_bullets, "
        "portal_cover_note, and linkedin_hm_dm is genuinely supported by the Candidate Resume. Fail immediately if anything is fabricated.",
    )
    ats_reviewer = _make_reviewer(
        "Portal & ATS Reviewer",
        "PASS only if ats_keywords_to_add accurately reflect the Target Job, notice period/timezone fit is clearly "
        "addressed in async_timezone_pitch, and linkedin_hm_dm is concise (<= 85 words).",
    )
    tone_reviewer = _make_reviewer(
        "Clarity & Outreach Tone Reviewer",
        "PASS only if the cover note and LinkedIn DM sound human, specific, and metric-driven without generic AI fluff "
        "('I am thrilled to apply', 'synergy', 'passionate rockstar').",
    )

    def vote_tally(state: ApplicationSubgraphState) -> dict[str, Any]:
        recent_votes = state["votes"][-3:]
        passes = sum(1 for v in recent_votes if v["passed"])
        grounding_passed = any(
            v.get("reviewer") == "Grounding & Truth Reviewer" and v.get("passed")
            for v in recent_votes
        )
        rewrites = state.get("rewrites", 0)
        if passes >= 2 and grounding_passed:
            return {
                "verdict": "PASS",
                "sub_trace": [
                    {
                        "agent": "Reviewer Vote Tally",
                        "pattern": "Majority Vote + Grounding Veto",
                        "detail": f"Approved ({passes}/3 passed, grounding verified)",
                        "duration_s": 0.0,
                    }
                ],
            }
        reason = (
            "grounding veto failed"
            if not grounding_passed
            else f"only {passes}/3 passed"
        )
        next_rewrites = rewrites + 1
        return {
            "verdict": "FAIL",
            "rewrites": next_rewrites,
            "sub_trace": [
                {
                    "agent": "Reviewer Vote Tally",
                    "pattern": "Majority Vote + Grounding Veto",
                    "detail": f"Revision needed ({reason}, rewrite {next_rewrites}/{MAX_APPLICATION_REWRITES})",
                    "duration_s": 0.0,
                }
            ],
        }

    def route_after_tally(state: ApplicationSubgraphState) -> str:
        if state["verdict"] == "PASS":
            return "approved"
        if state.get("rewrites", 0) >= MAX_APPLICATION_REWRITES:
            return "approved"
        return "revise"

    sub = StateGraph(ApplicationSubgraphState)
    sub.add_node("tailor_maker", tailor_maker)
    sub.add_node("grounding_reviewer", grounding_reviewer)
    sub.add_node("ats_reviewer", ats_reviewer)
    sub.add_node("tone_reviewer", tone_reviewer)
    sub.add_node("vote_tally", vote_tally)

    sub.add_edge(START, "tailor_maker")
    sub.add_edge("tailor_maker", "grounding_reviewer")
    sub.add_edge("tailor_maker", "ats_reviewer")
    sub.add_edge("tailor_maker", "tone_reviewer")
    sub.add_edge(["grounding_reviewer", "ats_reviewer", "tone_reviewer"], "vote_tally")
    sub.add_conditional_edges(
        "vote_tally",
        route_after_tally,
        {"revise": "tailor_maker", "approved": END},
    )
    return sub.compile()


# ---------------------------------------------------------------------------
# Parent Graph: Supervisor Loop
# ---------------------------------------------------------------------------


def build_remote_hunt_graph(groq_override: str | None = None):
    """Build and compile the full hierarchical RemoteHunt AI multi-agent graph."""
    supervisor_llm = get_model(temperature=0.0, max_tokens=260, groq_override=groq_override)
    analyst_llm = get_model(temperature=0.0, max_tokens=1500, groq_override=groq_override)

    portal_orchestrator_subgraph = build_portal_orchestrator(groq_override=groq_override)
    application_team_subgraph = build_application_team(groq_override=groq_override)

    def supervisor(state: HuntState) -> dict[str, Any]:
        t0 = time.perf_counter()
        have_scouting = "yes" if len(state.get("portal_findings", [])) > 0 else "no"
        have_fit = "yes" if bool(state.get("fit_report")) else "no"
        have_pack = "yes" if bool(state.get("application_pack")) else "no"
        run_mode = state.get("run_mode", "full")

        decision = _invoke_structured(
            supervisor_llm,
            SupervisorDecision,
            (
                "You are the Remote Job Hunt Supervisor coordinating three specialist units:\n"
                "1. portal_orchestrator — fans out parallel scouts across Naukri, LinkedIn, and Global Remote boards.\n"
                "2. fit_analyst — scores listings, catches hybrid/geo-locked traps, and ranks top roles.\n"
                "3. application_team — Maker-Checker team that tailors & verifies an application pack.\n\n"
                "Strict routing rules:\n"
                "- If scouting_done == no -> pick portal_orchestrator.\n"
                "- Else if fit_analyzed == no -> pick fit_analyst.\n"
                "- Else if run_mode == 'full' and application_pack_done == no -> pick application_team.\n"
                "- Else -> FINISH.\n\n"
                f"Status: scouting_done={have_scouting}, fit_analyzed={have_fit}, "
                f"application_pack_done={have_pack}, run_mode={run_mode}\n"
                f"Round: {state.get('rounds', 0) + 1} of {MAX_SUPERVISOR_ROUNDS}"
            ),
        )
        elapsed = round(time.perf_counter() - t0, 2)
        return {
            "next_worker": decision.next_worker,
            "rounds": 1,
            "trace": [
                {
                    "agent": f"Supervisor (Round {state.get('rounds', 0) + 1})",
                    "pattern": "Supervisor Loop",
                    "detail": f"Next -> {decision.next_worker} ({decision.reason})",
                    "duration_s": elapsed,
                }
            ],
        }

    def run_portal_orchestrator(state: HuntState) -> dict[str, Any]:
        profile_summary = (
            f"Target Role: {state['target_role']}\n"
            f"Location/TZ: {state['location_tz']}\n"
            f"Notice Period: {state['notice_period']}\n"
            f"Comp Expectation: {state['comp_expectation']}\n"
            f"Resume:\n{state['candidate_resume']}"
        )
        sub_result = portal_orchestrator_subgraph.invoke(
            {
                "target_role": state["target_role"],
                "selected_portals": state["selected_portals"],
                "candidate_profile": profile_summary,
                "use_live_api": state.get("use_live_api", False),
                "plan": [],
                "portal_findings": [],
                "sub_trace": [],
            }
        )
        return {
            "portal_plan": sub_result.get("plan", []),
            "portal_findings": sub_result.get("portal_findings", []),
            "trace": sub_result.get("sub_trace", []),
        }

    def fit_analyst(state: HuntState) -> dict[str, Any]:
        t0 = time.perf_counter()
        findings_text = "\n\n".join(
            f"### {item['portal_label']} (Query: {item['search_query']})\n{item['report']}"
            for item in state.get("portal_findings", [])
        )
        report = _invoke_structured(
            analyst_llm,
            FitAnalysisReport,
            (
                "You are the Remote Fit & Red-Flag Analyst. Evaluate the discovered jobs against the candidate.\n"
                "Rules:\n"
                "- Classify remote_verdict accurately: mark office-commute requirements as 'Hybrid Trap', "
                "country/W2 restrictions incompatible with candidate location as 'Geo-Locked', and genuine remote as 'True Remote'.\n"
                "- Penalize Hybrid Traps and Geo-Locked roles heavily in fit_score (<= 35) even if tech skills match.\n"
                "- Recommend the highest-scoring eligible 'True Remote' role as recommended_job_id.\n\n"
                f"Candidate Profile:\nLocation/TZ: {state['location_tz']}\nNotice: {state['notice_period']}\n"
                f"Comp Expectation: {state['comp_expectation']}\nResume:\n{state['candidate_resume']}\n\n"
                f"Portal Scout Findings:\n{findings_text}"
            ),
        )
        elapsed = round(time.perf_counter() - t0, 2)
        report_dict = report.model_dump()
        report_dict["evaluations"] = sorted(
            report_dict["evaluations"], key=lambda x: x["fit_score"], reverse=True
        )
        return {
            "fit_report": report_dict,
            "trace": [
                {
                    "agent": "Fit & Red-Flag Analyst",
                    "pattern": "Specialized Reasoning Agent",
                    "detail": (
                        f"Evaluated {len(report_dict['evaluations'])} roles; "
                        f"recommended {report_dict['recommended_job_id']}"
                    ),
                    "duration_s": elapsed,
                }
            ],
        }

    def run_application_team(state: HuntState) -> dict[str, Any]:
        fit_report = state.get("fit_report", {})
        evaluations = fit_report.get("evaluations", [])
        chosen_id = state.get("selected_job_id") or fit_report.get("recommended_job_id", "")

        known_lookup = get_all_known_listings()
        target_eval = next((e for e in evaluations if e["job_id"] == chosen_id), None)
        if target_eval is None and evaluations:
            target_eval = evaluations[0]
            chosen_id = target_eval["job_id"]

        target_payload = {
            "evaluation": target_eval or {"job_id": chosen_id},
            "full_listing": known_lookup.get(chosen_id, {}),
        }

        sub_result = application_team_subgraph.invoke(
            {
                "candidate_resume": (
                    f"Location/TZ: {state['location_tz']}\nNotice: {state['notice_period']}\n"
                    f"Comp Expectation: {state['comp_expectation']}\n\n{state['candidate_resume']}"
                ),
                "target_job_json": json.dumps(target_payload, indent=2),
                "pack": {},
                "votes": [],
                "review_notes": [],
                "rewrites": 0,
                "verdict": "",
                "sub_trace": [],
            }
        )
        return {
            "application_pack": sub_result.get("pack", {}),
            "review_verdict": sub_result.get("verdict", "PASS"),
            "review_votes": sub_result.get("votes", []),
            "rewrite_count": sub_result.get("rewrites", 0),
            "trace": sub_result.get("sub_trace", []),
        }

    def route_supervisor(state: HuntState) -> str:
        if state.get("rounds", 0) >= MAX_SUPERVISOR_ROUNDS:
            return "done"
        if state.get("next_worker") == "FINISH":
            return "done"
        return state["next_worker"]

    parent = StateGraph(HuntState)
    parent.add_node("supervisor", supervisor)
    parent.add_node("portal_orchestrator", run_portal_orchestrator)
    parent.add_node("fit_analyst", fit_analyst)
    parent.add_node("application_team", run_application_team)

    parent.add_edge(START, "supervisor")
    parent.add_conditional_edges(
        "supervisor",
        route_supervisor,
        {
            "portal_orchestrator": "portal_orchestrator",
            "fit_analyst": "fit_analyst",
            "application_team": "application_team",
            "done": END,
        },
    )
    parent.add_edge("portal_orchestrator", "supervisor")
    parent.add_edge("fit_analyst", "supervisor")
    parent.add_edge("application_team", "supervisor")

    return parent.compile()


def run_application_pack_for_job(
    candidate_resume: str,
    location_tz: str,
    notice_period: str,
    comp_expectation: str,
    target_eval: dict[str, Any],
    groq_override: str | None = None,
) -> dict[str, Any]:
    """Run only the Teams-of-Teams Application Maker-Checker subgraph for a specific job."""
    app_team = build_application_team(groq_override=groq_override)
    job_id = target_eval.get("job_id", "")
    known_lookup = get_all_known_listings()
    target_payload = {
        "evaluation": target_eval,
        "full_listing": known_lookup.get(job_id, {}),
    }
    return app_team.invoke(
        {
            "candidate_resume": (
                f"Location/TZ: {location_tz}\nNotice: {notice_period}\n"
                f"Comp Expectation: {comp_expectation}\n\n{candidate_resume}"
            ),
            "target_job_json": json.dumps(target_payload, indent=2),
            "pack": {},
            "votes": [],
            "review_notes": [],
            "rewrites": 0,
            "verdict": "",
            "sub_trace": [],
        }
    )


ARCHITECTURE_MERMAID = """flowchart TD
    START([Candidate Profile & Portals]) --> SUP[Level 1: Supervisor Coordinator]
    SUP -->|scouting_done = no| ORCH[Subgraph A: Portal Orchestrator Planner]
    ORCH -->|Send parallel| NK[Naukri Specialist + Tools]
    ORCH -->|Send parallel| LI[LinkedIn Specialist + Tools]
    ORCH -->|Send parallel| GR[Global Remote Specialist + Tools]
    NK --> SUP
    LI --> SUP
    GR --> SUP
    SUP -->|fit_analyzed = no| FIT[Fit & Red-Flag Analyst]
    FIT -->|Catches Hybrid & Geo Traps| SUP
    SUP -->|application_pack_done = no| MAKER[Subgraph B: Tailor Maker]
    MAKER --> R1[Grounding & Truth Reviewer]
    MAKER --> R2[Portal & ATS Reviewer]
    MAKER --> R3[Clarity & Tone Reviewer]
    R1 --> TALLY[Majority Vote Tally >= 2/3]
    R2 --> TALLY
    R3 --> TALLY
    TALLY -->|FAIL: revise| MAKER
    TALLY -->|PASS| SUP
    SUP -->|FINISH| DONE([Ranked Jobs + Verified Pack])
"""

