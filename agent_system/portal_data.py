"""Portal datasets, live Remotive API client, and portal-isolated agent tools."""

from __future__ import annotations

import json
from typing import Any

import requests
from langchain_core.tools import tool

SAMPLE_PROFILES: dict[str, dict[str, str]] = {
    "Senior Python & GenAI Engineer (India Remote)": {
        "target_role": "Senior Python / AI / LangGraph Engineer",
        "location_tz": "Bengaluru, India (IST / UTC+5:30) — open to async global or India remote",
        "notice_period": "30 days (negotiable to 15 days)",
        "comp_expectation": "38-48 LPA INR or $75k-$100k USD",
        "resume": (
            "Aarav Sharma — Senior Backend & GenAI Engineer (5 years experience)\n"
            "Location: Bengaluru, India (IST, UTC+5:30) | Notice Period: 30 days\n"
            "Core Skills: Python, FastAPI, LangGraph, LangChain, OpenAI/Groq APIs, RAG, pgvector, "
            "PostgreSQL, Redis, Docker, AWS (ECS, Lambda, S3), Pytest, CI/CD.\n"
            "Experience:\n"
            "- Lead Backend & AI Engineer at FinPulse Tech (2023-Present): Built multi-agent document "
            "verification workflows in LangGraph and FastAPI cutting manual underwriting review time by 62%. "
            "Reduced LLM inference latency by 41% via semantic caching and structured outputs.\n"
            "- Software Engineer II at CloudScale Systems (2021-2023): Designed high-throughput Python "
            "microservices handling 18M events/day on AWS ECS and PostgreSQL.\n"
            "Education: B.Tech in Computer Science."
        ),
    },
    "Full-Stack TypeScript & React Engineer": {
        "target_role": "Senior Full-Stack Engineer (React, Next.js, Node.js)",
        "location_tz": "Pune, India (IST / UTC+5:30) — seeking 100% remote",
        "notice_period": "Immediate joiner",
        "comp_expectation": "28-38 LPA INR or $65k-$90k USD",
        "resume": (
            "Priya Nair — Full-Stack Product Engineer (4 years experience)\n"
            "Location: Pune, India (IST, UTC+5:30) | Availability: Immediate\n"
            "Core Skills: TypeScript, React 19, Next.js, Node.js, Express, GraphQL, PostgreSQL, "
            "Prisma, Tailwind CSS, Playwright, Docker, AWS.\n"
            "Experience:\n"
            "- Senior Frontend / Full-Stack Engineer at CartFlow SaaS (2023-Present): Led migration to "
            "Next.js App Router and TypeScript strict mode, improving Core Web Vitals LCP by 38%. "
            "Shipped self-serve billing & analytics dashboards used by 4,200+ SMB merchants.\n"
            "- Full-Stack Developer at PixelBridge (2022-2023): Built real-time collaboration APIs "
            "with Node.js WebSockets and PostgreSQL.\n"
            "Education: B.E. in Information Technology."
        ),
    },
    "Data & Analytics Engineer (dbt / Snowflake / Python)": {
        "target_role": "Remote Analytics / Data Engineer",
        "location_tz": "Hyderabad, India (IST / UTC+5:30) — India or EU/UK overlap",
        "notice_period": "60 days (buyout possible to 30 days)",
        "comp_expectation": "24-32 LPA INR or $55k-$75k USD",
        "resume": (
            "Rohan Kulkarni — Analytics & Data Engineer (3.5 years experience)\n"
            "Location: Hyderabad, India (IST, UTC+5:30) | Notice Period: 60 days (30 days buyout)\n"
            "Core Skills: Python, SQL, dbt Core/Cloud, Snowflake, Apache Airflow, Spark, Terraform, "
            "Looker, Streamlit, GitHub Actions.\n"
            "Experience:\n"
            "- Data Engineer at MetricStack Analytics (2023-Present): Architected modular dbt pipelines "
            "on Snowflake serving 140+ executive dashboards; cut warehouse compute spend by 29%.\n"
            "- BI & Data Analyst at RetailGrid (2022-2023): Automated daily ETL ingestion in Python "
            "and Airflow replacing 12 manual spreadsheet workflows.\n"
            "Education: B.Tech in Electronics & Communication."
        ),
    },
}

NAUKRI_LISTINGS: list[dict[str, Any]] = [
    {
        "job_id": "NK-101",
        "portal": "Naukri",
        "title": "Senior GenAI & LangGraph Backend Engineer (Permanent Remote)",
        "company": "Kinetix AI Labs",
        "location": "Remote (India — Permanent WFH)",
        "work_mode": "True Remote (India)",
        "compensation": "36-46 LPA INR",
        "notice_period_req": "Immediate to 30 days",
        "experience_req": "4-7 years",
        "skills": ["Python", "FastAPI", "LangGraph", "RAG", "AWS", "PostgreSQL", "Docker"],
        "ats_keywords": ["LangGraph", "multi-agent", "FastAPI", "pgvector", "structured outputs", "CI/CD"],
        "recruiter_note": "Recruiter: Meera Joshi (Talent Lead) — prefers crisp bulleted ATS summary and explicit notice period.",
        "description": (
            "Build production multi-agent orchestration pipelines using LangGraph, FastAPI, and Groq/OpenAI models. "
            "Permanent work-from-home across India with quarterly optional offsites. Must handle RAG evaluation, "
            "semantic caching, and AWS ECS deployments."
        ),
        "red_flag_hint": "None — verified permanent remote across India, 30-day notice accepted.",
    },
    {
        "job_id": "NK-102",
        "portal": "Naukri",
        "title": "Lead Python AI Engineer - Remote",
        "company": "VerveFin Solutions",
        "location": "Remote / Bengaluru (2 days/week in Bellandur office)",
        "work_mode": "Hybrid Trap (Labeled Remote)",
        "compensation": "32-40 LPA INR",
        "notice_period_req": "Immediate to 15 days only",
        "experience_req": "5-8 years",
        "skills": ["Python", "Django", "FastAPI", "LangChain", "AWS", "Kubernetes"],
        "ats_keywords": ["Python", "LangChain", "fintech", "microservices", "15 days notice"],
        "recruiter_note": "Recruiter: Vikram Rao — screens strictly on 15-day notice period.",
        "description": (
            "Posted as Remote on Naukri, but fine print states candidates must commute to Bellandur, Bengaluru "
            "every Tuesday and Thursday for sprint syncs. Strict 15-day max notice period."
        ),
        "red_flag_hint": "TRAP: Requires 2 days/week in Bengaluru office + strict 15-day notice limit.",
    },
    {
        "job_id": "NK-103",
        "portal": "Naukri",
        "title": "Full-Stack TypeScript Engineer (React / Node) — 100% Remote",
        "company": "StackMint Cloud",
        "location": "Remote (Anywhere in India)",
        "work_mode": "True Remote (India)",
        "compensation": "28-36 LPA INR + ESOPs",
        "notice_period_req": "Immediate to 30 days",
        "experience_req": "3-6 years",
        "skills": ["TypeScript", "React", "Next.js", "Node.js", "PostgreSQL", "Tailwind CSS"],
        "ats_keywords": ["Next.js App Router", "TypeScript", "Core Web Vitals", "PostgreSQL", "SaaS"],
        "recruiter_note": "Recruiter: Ananya Sen — values measurable UI performance metrics.",
        "description": (
            "Own end-to-end product features for our B2B SaaS billing dashboard in Next.js, TypeScript, and Node.js. "
            "Async-friendly engineering org across 14 Indian cities."
        ),
        "red_flag_hint": "None — genuine India-wide remote with flexible IST hours.",
    },
    {
        "job_id": "NK-104",
        "portal": "Naukri",
        "title": "Analytics & dbt Data Engineer (Remote India)",
        "company": "PulseCommerce India",
        "location": "Remote (India, IST)",
        "work_mode": "True Remote (India)",
        "compensation": "24-31 LPA INR",
        "notice_period_req": "Up to 45 days",
        "experience_req": "3-5 years",
        "skills": ["Python", "SQL", "dbt", "Snowflake", "Airflow", "Looker"],
        "ats_keywords": ["dbt Core", "Snowflake", "cost optimization", "Airflow", "data modeling"],
        "recruiter_note": "Recruiter: Karthik Nair — asks for warehouse cost optimization examples.",
        "description": (
            "Design modular dbt models on Snowflake, optimize warehouse credit consumption, and orchestrate "
            "Python/Airflow pipelines. 100% remote with laptop shipped anywhere in India."
        ),
        "red_flag_hint": "Notice period cap is 45 days; 60-day candidates must state buyout readiness.",
    },
]

LINKEDIN_LISTINGS: list[dict[str, Any]] = [
    {
        "job_id": "LI-201",
        "portal": "LinkedIn",
        "title": "Staff / Senior AI Systems Engineer (Remote — Global / IST Friendly)",
        "company": "SignalForge AI",
        "location": "Remote (India / APAC / EU overlap)",
        "work_mode": "True Remote (Global APAC/EU)",
        "compensation": "$80,000 - $105,000 USD / yr",
        "notice_period_req": "2-4 weeks flexible",
        "experience_req": "4+ years",
        "skills": ["Python", "LangGraph", "FastAPI", "LLM Evals", "Redis", "AWS"],
        "hiring_manager": "Elena Vance (VP of AI Engineering) — active on LinkedIn, values concise architecture DMs.",
        "applicant_competition": "Low-Medium (Posted 14 hours ago, 28 applicants)",
        "description": (
            "Design stateful multi-agent systems with LangGraph, tool isolation, and deterministic eval harnesses. "
            "Async engineering team with 3 hours daily overlap with London (1:30-4:30 PM IST)."
        ),
        "red_flag_hint": "None — explicit India/IST timezone compatibility and USD contractor/EOR support.",
    },
    {
        "job_id": "LI-202",
        "portal": "LinkedIn",
        "title": "Senior Backend AI Engineer (Remote)",
        "company": "NorthStar HealthTech",
        "location": "Remote (United States only — W2)",
        "work_mode": "Geo-Locked Trap (US Only)",
        "compensation": "$140,000 - $165,000 USD",
        "notice_period_req": "2 weeks",
        "experience_req": "5+ years",
        "skills": ["Python", "FastAPI", "RAG", "AWS", "HIPAA"],
        "hiring_manager": "Marcus Chen (Eng Manager)",
        "applicant_competition": "High (400+ Easy Apply clicks)",
        "description": (
            "Appears under global 'Remote' searches, but bottom paragraph requires active US work authorization "
            "and physical residence in US EST/CST states due to HIPAA data residency."
        ),
        "red_flag_hint": "GEO-LOCKED: US W2 / US physical residence required; ineligible from India.",
    },
    {
        "job_id": "LI-203",
        "portal": "LinkedIn",
        "title": "Senior Product Engineer — React, TypeScript & Node (Remote)",
        "company": "LatticeGrid Studio",
        "location": "Remote (UK / EU / India overlap)",
        "work_mode": "True Remote (Async + UK Overlap)",
        "compensation": "$70,000 - $92,000 USD",
        "notice_period_req": "Immediate to 30 days",
        "experience_req": "3-6 years",
        "skills": ["TypeScript", "React", "Next.js", "Node.js", "PostgreSQL", "Playwright"],
        "hiring_manager": "Liam O'Connor (Head of Product Engineering)",
        "applicant_competition": "Medium (64 applicants)",
        "description": (
            "Build high-craft SaaS workflows in Next.js, TypeScript, and PostgreSQL. Written RFC culture, "
            "async standups, and EOR employment available in India."
        ),
        "red_flag_hint": "None — supports India EOR and async-first workflow.",
    },
    {
        "job_id": "LI-204",
        "portal": "LinkedIn",
        "title": "Senior Analytics Engineer (Remote - EMEA/IST)",
        "company": "Nimbus Metrics",
        "location": "Remote (EMEA / India)",
        "work_mode": "True Remote (EMEA/IST)",
        "compensation": "$62,000 - $78,000 USD",
        "notice_period_req": "30-45 days",
        "experience_req": "3+ years",
        "skills": ["dbt", "Snowflake", "Python", "SQL", "Airflow", "Terraform"],
        "hiring_manager": "Sofia Lindqvist (Director of Data)",
        "applicant_competition": "Low (19 applicants)",
        "description": (
            "Own Snowflake cost governance, dbt modeling standards, and self-serve BI metrics. "
            "Requires 4 hours overlap with CET (roughly 1:30-5:30 PM IST)."
        ),
        "red_flag_hint": "None — clean CET/IST overlap.",
    },
]

CURATED_GLOBAL_REMOTE_LISTINGS: list[dict[str, Any]] = [
    {
        "job_id": "GR-301",
        "portal": "Global Remote (Wellfound)",
        "title": "Founding AI Agent Engineer (Remote Worldwide)",
        "company": "OrchestraFlow",
        "location": "Remote (Worldwide — Async First)",
        "work_mode": "True Remote (Worldwide)",
        "compensation": "$85,000 - $115,000 USD + 0.25% equity",
        "notice_period_req": "2-4 weeks",
        "experience_req": "3-6 years",
        "skills": ["Python", "LangGraph", "FastAPI", "Groq", "OpenAI", "PostgreSQL", "Docker"],
        "async_culture": "Notion RFCs, Loom demos, zero mandatory daily meetings; 2h overlap with US/EU optional.",
        "description": (
            "Early-stage AI workflow startup hiring worldwide via Deel EOR. Build multi-agent orchestration, "
            "tool sandboxing, and fast inference routing across open-weight and frontier models."
        ),
        "red_flag_hint": "None — worldwide async remote via Deel.",
    },
    {
        "job_id": "GR-302",
        "portal": "Global Remote (RemoteOK)",
        "title": "Full-Stack TypeScript Engineer (Worldwide Remote)",
        "company": "ShipFast DevTools",
        "location": "Remote (Worldwide)",
        "work_mode": "True Remote (Worldwide)",
        "compensation": "$72,000 - $95,000 USD",
        "notice_period_req": "Immediate to 2 weeks",
        "experience_req": "3+ years",
        "skills": ["TypeScript", "React", "Next.js", "Node.js", "PostgreSQL", "Tailwind CSS"],
        "async_culture": "GitHub Issues + PR reviews, 4-day deep work blocks.",
        "description": (
            "Developer observability platform built with Next.js, TypeScript, and Node.js. "
            "Looking for strong product intuition and measurable frontend performance wins."
        ),
        "red_flag_hint": "None — verified worldwide async role.",
    },
    {
        "job_id": "GR-303",
        "portal": "Global Remote (WeWorkRemotely)",
        "title": "Remote Data Platform Engineer (dbt / Snowflake)",
        "company": "ClearLedger Global",
        "location": "Remote (US/EU/India Contractor)",
        "work_mode": "True Remote (Contractor)",
        "compensation": "$60,000 - $80,000 USD",
        "notice_period_req": "30 days",
        "experience_req": "3+ years",
        "skills": ["Snowflake", "dbt", "Python", "Airflow", "SQL", "GitHub Actions"],
        "async_culture": "Written weekly updates, async SQL reviews.",
        "description": (
            "Maintain core Snowflake & dbt data mart architecture for fintech reporting. "
            "Async-first data team distributed across 9 countries."
        ),
        "red_flag_hint": "Contractor agreement (no local statutory benefits; good USD take-home).",
    },
]


def fetch_remotive_live_jobs(query: str, limit: int = 5) -> tuple[list[dict[str, Any]], str]:
    """Fetch live remote jobs from Remotive's public API with graceful fallback."""
    url = "https://remotive.com/api/remote-jobs"
    try:
        resp = requests.get(
            url,
            params={"search": query, "limit": limit},
            timeout=5,
        )
        resp.raise_for_status()
        payload = resp.json()
        raw_jobs = payload.get("jobs", [])[:limit]
        normalized: list[dict[str, Any]] = []
        for idx, job in enumerate(raw_jobs, start=1):
            desc_text = str(job.get("description", ""))
            # Strip basic angle tags cheaply without adding BeautifulSoup dependency
            clean_desc = " ".join(desc_text.replace("<", " <").split())[:500]
            normalized.append(
                {
                    "job_id": f"REM-{job.get('id', idx)}",
                    "portal": "Global Remote (Remotive Live)",
                    "title": job.get("title", "Remote Engineer"),
                    "company": job.get("company_name", "Unknown"),
                    "location": job.get("candidate_required_location", "Worldwide"),
                    "work_mode": "Live Remotive Listing",
                    "compensation": job.get("salary") or "Not disclosed",
                    "notice_period_req": "Not specified",
                    "experience_req": "See description",
                    "skills": job.get("tags", [])[:8],
                    "url": job.get("url", ""),
                    "description": clean_desc,
                    "red_flag_hint": f"Verify geo restriction: {job.get('candidate_required_location', 'Worldwide')}",
                }
            )
        return normalized, f"Fetched {len(normalized)} live listings from Remotive API."
    except Exception as exc:
        return [], f"Live Remotive API unavailable ({exc}); using curated global remote feed."


def _score_relevance(listing: dict[str, Any], keywords: list[str]) -> int:
    haystack = " ".join(
        [
            str(listing.get("title", "")),
            str(listing.get("description", "")),
            " ".join(listing.get("skills", [])),
        ]
    ).lower()
    return sum(1 for kw in keywords if kw and kw.lower() in haystack)


def build_naukri_tools():
    """Return tools scoped exclusively to the Naukri Specialist Agent."""

    @tool
    def search_naukri_remote_jobs(role_keywords: str) -> str:
        """Search Naukri remote listings for India-based WFH roles, INR LPA bands, and notice period rules."""
        kws = [k.strip() for k in role_keywords.replace(",", " ").split() if len(k.strip()) > 1]
        ranked = sorted(NAUKRI_LISTINGS, key=lambda j: _score_relevance(j, kws), reverse=True)
        return json.dumps(ranked, indent=2)

    @tool
    def get_naukri_portal_rules() -> str:
        """Return Naukri-specific screening heuristics (notice period traps, hybrid disguises, ATS keywords)."""
        return (
            "Naukri Portal Rules:\n"
            "1. Always verify 'Permanent WFH' vs 'Remote / Hybrid' — many listings hide 2-3 office days in the body.\n"
            "2. Notice period (Immediate / 15 days / 30 days) is a primary recruiter filter; state buyout option clearly.\n"
            "3. Naukri ATS ranks heavily on exact skill-tag repetition in the headline and top 3 resume bullets.\n"
            "4. Compensation is evaluated in INR LPA (fixed vs variable + ESOPs)."
        )

    return [search_naukri_remote_jobs, get_naukri_portal_rules]


def build_linkedin_tools():
    """Return tools scoped exclusively to the LinkedIn Specialist Agent."""

    @tool
    def search_linkedin_remote_jobs(role_keywords: str) -> str:
        """Search LinkedIn remote listings with geo-eligibility, applicant competition, and hiring manager info."""
        kws = [k.strip() for k in role_keywords.replace(",", " ").split() if len(k.strip()) > 1]
        ranked = sorted(LINKEDIN_LISTINGS, key=lambda j: _score_relevance(j, kws), reverse=True)
        return json.dumps(ranked, indent=2)

    @tool
    def get_linkedin_outreach_rules() -> str:
        """Return LinkedIn remote screening heuristics (geo-locked traps, Easy Apply noise, hiring manager DMs)."""
        return (
            "LinkedIn Portal Rules:\n"
            "1. Distinguish 'Remote (Global / IST overlap)' from 'Remote (US/EU W2 only)' — geo-locked roles reject India applicants.\n"
            "2. Easy Apply roles with 200+ applicants require a direct <75-word DM to the hiring manager referencing a specific metric.\n"
            "3. Highlight timezone overlap explicitly (e.g., 3-4h overlap with UK/EU or async US handoff)."
        )

    return [search_linkedin_remote_jobs, get_linkedin_outreach_rules]


def build_global_remote_tools(use_live_api: bool = False):
    """Return tools scoped exclusively to the Global Remote Boards Specialist Agent."""

    @tool
    def search_global_remote_boards(role_keywords: str) -> str:
        """Search global remote job boards (Wellfound, RemoteOK, WeWorkRemotely, and optionally live Remotive API)."""
        kws = [k.strip() for k in role_keywords.replace(",", " ").split() if len(k.strip()) > 1]
        results = list(CURATED_GLOBAL_REMOTE_LISTINGS)
        status_note = "Curated Wellfound/RemoteOK/WeWorkRemotely feed."
        if use_live_api:
            live_jobs, note = fetch_remotive_live_jobs(role_keywords, limit=4)
            status_note = note
            if live_jobs:
                results = live_jobs + results
        ranked = sorted(results, key=lambda j: _score_relevance(j, kws), reverse=True)
        return json.dumps({"feed_status": status_note, "listings": ranked[:6]}, indent=2)

    @tool
    def get_global_async_criteria() -> str:
        """Return global remote hiring criteria (EOR/Deel compliance, async proof, USD salary bands)."""
        return (
            "Global Remote Board Rules:\n"
            "1. Verify worldwide/EOR (Deel/Remote.com) or contractor support vs country-restricted remote.\n"
            "2. Async-first teams value written RFCs, concise Loom/PR communication, and autonomous ownership.\n"
            "3. State timezone (IST / UTC+5:30) and concrete overlap hours proactively."
        )

    return [search_global_remote_boards, get_global_async_criteria]


def get_all_known_listings() -> dict[str, dict[str, Any]]:
    """Lookup map by job_id for curated listings across portals."""
    all_items = NAUKRI_LISTINGS + LINKEDIN_LISTINGS + CURATED_GLOBAL_REMOTE_LISTINGS
    return {item["job_id"]: item for item in all_items}
