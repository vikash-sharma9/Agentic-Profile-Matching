"""LangGraph-based agent for matching candidate resumes against a job description.

Part A: Agent Architecture
--------------------------
- **AgentState**: tracks conversation history, job requirements understanding,
  and the candidate shortlist + reasoning across the workflow.
- **Workflow**: START -> Parse JD -> Extract Requirements -> Search Resumes ->
  Rank Candidates -> Generate Report -> Human Feedback Loop -> END (with a
  refine path that loops back into the pipeline).
- **Tools**: the Milestone 1 file-system tools, the Milestone 2 RAG search
  tool, and three new tools -- extract_requirements, compare_candidates,
  generate_interview_questions.

Part B: Interactive Features
-----------------------------
- **Conversational interface**: the Human Feedback Loop now classifies every
  free-text message into an intent -- approve / refine / compare / explain /
  interview_questions / chat -- and routes to a dedicated node, so the user
  can ask things like "compare the top 3" or "why did John rank higher than
  Jane?" in addition to approving or refining.
- **Iterative refinement**: refine requests still fold into the job
  description and re-run the pipeline (genuinely re-ranking, not just
  re-displaying -- see Part A's regression test), and now the regenerated
  report leads with an explicit explanation of what changed and why.

Usage:
    python matching_agent.py job_descriptions/senior_python_backend_developer.txt
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Annotated, Optional, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt

import job_matcher as jm
import resume_rag as rag
from fs_tools import list_files, read_file, search_in_file, write_file

load_dotenv()

MODEL = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
RESUMES_DIR = "resumes"
SHORTLIST_SIZE = 5
INITIAL_SEARCH_TOP_K = 10
MAX_REFINE_ITERATIONS = 3
REPORT_EXCERPT_CHARS = 1500

_MUST_HAVE_SECTION_PATTERN = re.compile(
    r"(?:must-have requirements|must-haves?|requirements):?(.*?)"
    r"(?:\n\s*\n|nice to have|responsibilities|$)",
    re.IGNORECASE | re.DOTALL,
)
_NICE_TO_HAVE_SECTION_PATTERN = re.compile(
    r"nice to have:?(.*?)(?:\n\s*\n|$)", re.IGNORECASE | re.DOTALL
)


# ---------------------------------------------------------------------------
# Agent State
# ---------------------------------------------------------------------------

class Requirements(TypedDict, total=False):
    must_have: list
    nice_to_have: list
    min_years_experience: Optional[int]
    critical_skills: list


class CandidateMatch(TypedDict, total=False):
    candidate_name: str
    resume_path: str
    match_score: int
    matched_skills: list
    relevant_excerpts: list
    reasoning: str


class AgentState(TypedDict):
    """Tracks conversation history, job-requirements understanding, and the
    candidate shortlist + reasoning as the agent moves through the workflow.
    """

    messages: Annotated[list, add_messages]
    job_description: str
    requirements: Requirements
    candidates: list  # all ranked candidates from the last search (list[CandidateMatch])
    shortlist: list  # top-N candidates carried into the report (list[CandidateMatch])
    previous_shortlist: list  # shortlist before the most recent refine (for change explanations)
    report: str
    current_step: str
    human_feedback: Optional[str]
    intent: Optional[str]  # last classified conversational intent
    intent_params: dict  # parameters extracted alongside the intent (candidate_names, new_requirement, count)
    last_response: str  # agent's latest conversational reply (compare/explain/interview_questions/chat)
    screening_result: dict  # full structured Round 1/2/3 output from the last 'screen' request (Part C)
    iteration: int


# ---------------------------------------------------------------------------
# LLM (lazy singleton; every LLM-touching function degrades gracefully to a
# rule-based fallback when GROQ_API_KEY isn't set or a call fails)
# ---------------------------------------------------------------------------

_llm = None


def get_llm() -> Optional[ChatGroq]:
    global _llm
    if _llm is None and os.environ.get("GROQ_API_KEY"):
        _llm = ChatGroq(model=MODEL, temperature=0.3)
    return _llm


def _extract_json(text: str):
    """Best-effort extraction of a JSON object/array from LLM text output
    (models sometimes wrap JSON in prose or markdown code fences)."""
    match = re.search(r"(\{.*\}|\[.*\])", text, re.DOTALL)
    return json.loads(match.group(0)) if match else json.loads(text)


_known_skills_cache: Optional[set] = None


def _get_known_skills() -> set:
    """The set of every distinct skill seen across the indexed resumes,
    cached process-wide (queried repeatedly during multi-round screening)."""
    global _known_skills_cache
    if _known_skills_cache is None:
        client = rag.get_chroma_client()
        collection = rag.get_collection(client)
        _known_skills_cache = jm.get_skill_vocabulary(collection)
    return _known_skills_cache


# ---------------------------------------------------------------------------
# Tool: extract_requirements
# ---------------------------------------------------------------------------

def _bullet_lines(text: str) -> list:
    lines = []
    for line in text.split("\n"):
        line = line.strip().lstrip("-*•").strip()
        if line:
            lines.append(line)
    return lines


def extract_requirements(jd: str) -> dict:
    """Parse a job description into must-have vs nice-to-have requirements.

    Tries structured section parsing first (fast, deterministic, matches the
    "Must-have requirements:" / "Nice to have:" headings used across our JDs
    and reuses job_matcher's years/skill parsing for scoring compatibility).
    Falls back to an LLM parse for freeform JDs with no recognizable
    section headers.
    """
    must_match = _MUST_HAVE_SECTION_PATTERN.search(jd)
    nice_match = _NICE_TO_HAVE_SECTION_PATTERN.search(jd)
    must_have = _bullet_lines(must_match.group(1)) if must_match else []
    nice_to_have = _bullet_lines(nice_match.group(1)) if nice_match else []

    if not must_have and not nice_to_have:
        return _extract_requirements_with_llm(jd)

    known_skills = _get_known_skills()
    year_reqs = jm.extract_must_have_requirements(jd, known_skills)
    min_years = max((r["min_years"] for r in year_reqs), default=None)
    critical_skills = jm.extract_critical_skills(jd, known_skills)

    return {
        "must_have": must_have,
        "nice_to_have": nice_to_have,
        "min_years_experience": min_years,
        "critical_skills": critical_skills,
    }


def _extract_requirements_with_llm(jd: str) -> dict:
    llm = get_llm()
    empty = {"must_have": [], "nice_to_have": [], "min_years_experience": None, "critical_skills": []}
    if llm is None:
        return empty
    prompt = (
        "Extract the requirements from this job description. Respond with ONLY "
        "a JSON object with keys 'must_have' and 'nice_to_have', each a list of "
        "short requirement strings (no commentary, no markdown).\n\n"
        f"Job description:\n{jd}"
    )
    try:
        data = _extract_json(llm.invoke(prompt).content)
        return {
            "must_have": data.get("must_have", []),
            "nice_to_have": data.get("nice_to_have", []),
            "min_years_experience": None,
            "critical_skills": [],
        }
    except Exception:
        return empty


@tool
def extract_requirements_tool(jd: str) -> dict:
    """Parse a job description into must-have vs nice-to-have requirements."""
    return extract_requirements(jd)


# ---------------------------------------------------------------------------
# Tool: compare_candidates
# ---------------------------------------------------------------------------

def _resolve_resume_path(candidate_id: str) -> str:
    return candidate_id if "/" in candidate_id else f"{RESUMES_DIR}/{candidate_id}"


def _load_candidate_profile(candidate_id: str) -> dict:
    path = _resolve_resume_path(candidate_id)
    read_result = read_file(path)
    if not read_result["success"]:
        return {"candidate_id": candidate_id, "resume_path": path, "error": read_result["error"]}

    metadata = rag.extract_metadata(read_result["content"], read_result["filename"])
    return {
        "candidate_id": candidate_id,
        "resume_path": path,
        "name": metadata["name"],
        "skills": metadata["skills"],
        "experience_years": metadata["experience_years"],
        "education": metadata["education"],
    }


def compare_candidates(candidate_ids: list, job_description: str = "") -> dict:
    """Head-to-head comparison of 2+ candidates by resume filename (or path)."""
    profiles = [_load_candidate_profile(cid) for cid in candidate_ids]
    comparison = _llm_compare_candidates(profiles, job_description) if job_description else None
    return {"candidates": profiles, "comparison": comparison}


def _llm_compare_candidates(profiles: list, job_description: str) -> Optional[str]:
    llm = get_llm()
    if llm is None:
        return None
    valid = [p for p in profiles if "error" not in p]
    if len(valid) < 2:
        return None
    profile_text = "\n\n".join(
        f"{p['name']}: {p['experience_years']} years, skills: {', '.join(p['skills'])}, "
        f"education: {p['education']}"
        for p in valid
    )
    prompt = (
        f"Job description:\n{job_description}\n\nCandidates:\n{profile_text}\n\n"
        "Write a concise head-to-head comparison (3-5 sentences) of these candidates "
        "for this role: who is stronger and why, and any notable trade-offs."
    )
    try:
        return llm.invoke(prompt).content.strip()
    except Exception:
        return None


@tool
def compare_candidates_tool(candidate_ids: list, job_description: str = "") -> dict:
    """Head-to-head comparison of 2 or more candidates by resume filename."""
    return compare_candidates(candidate_ids, job_description)


# ---------------------------------------------------------------------------
# Tool: generate_interview_questions
# ---------------------------------------------------------------------------

def _fallback_interview_questions(metadata: dict, num_questions: int) -> list:
    top_skills = metadata["skills"][:3] or ["your core technical area"]
    questions = [f"Can you walk me through a project where you used {skill}?" for skill in top_skills]
    questions.append(
        f"You have {metadata['experience_years'] or 'several'} years of experience -- "
        "what's the most complex system you've built or maintained?"
    )
    questions.append("Tell me about a time you had to debug a difficult production issue. What was your process?")
    return questions[:num_questions]


def generate_interview_questions(candidate_id: str, job_description: str = "", num_questions: int = 5) -> list:
    """Generate targeted screening interview questions for one candidate."""
    path = _resolve_resume_path(candidate_id)
    read_result = read_file(path)
    if not read_result["success"]:
        return [f"Could not read resume '{candidate_id}': {read_result['error']}"]

    metadata = rag.extract_metadata(read_result["content"], read_result["filename"])
    llm = get_llm()
    if llm is None:
        return _fallback_interview_questions(metadata, num_questions)

    prompt = (
        f"Generate {num_questions} targeted technical screening interview questions for this "
        "candidate. Base them on their actual skills and experience. Respond with ONLY a JSON "
        "array of question strings (no commentary, no markdown).\n\n"
        f"Candidate skills: {', '.join(metadata['skills'])}\n"
        f"Candidate experience: {metadata['experience_years']} years\n"
        f"Resume excerpt:\n{read_result['content'][:REPORT_EXCERPT_CHARS]}\n\n"
        + (f"Job description:\n{job_description}\n" if job_description else "")
    )
    try:
        questions = _extract_json(llm.invoke(prompt).content)
        if isinstance(questions, list) and questions:
            return questions[:num_questions]
    except Exception:
        pass
    return _fallback_interview_questions(metadata, num_questions)


@tool
def generate_interview_questions_tool(candidate_id: str, job_description: str = "", num_questions: int = 5) -> list:
    """Generate targeted screening interview questions for one candidate."""
    return generate_interview_questions(candidate_id, job_description, num_questions)


# ---------------------------------------------------------------------------
# Multi-Round Screening + Explainability (Part C)
#
# Round 1 (initial screen): the existing semantic+hybrid search over the
#   full resume pool, top-K advance (reuses job_matcher.match_resumes).
# Round 2 (deep analysis): each advancing candidate's FULL resume text is
#   assessed requirement-by-requirement (met/partial/no + evidence), which
#   doubles as the "detailed match report" + strengths/gaps the brief's
#   Explainability section asks for.
# Round 3 (final recommendation): a deterministic hire-tier decision
#   (Strong Hire / Hire / Borderline / No Hire) grounded in round 2's
#   findings, with improvement suggestions generated for Borderline
#   candidates specifically.
# ---------------------------------------------------------------------------

RECOMMENDATION_TIERS = ["Strong Hire", "Hire", "Borderline", "No Hire"]


def round1_initial_screen(job_description: str, top_k: int = INITIAL_SEARCH_TOP_K) -> dict:
    """Round 1: broad semantic + hybrid search over the full resume pool.
    Returns {pool_size, advanced, candidates} -- e.g. "top 10 from 100
    resumes" from the brief, using whatever pool size is actually indexed.
    """
    pool_size = len(list_files(RESUMES_DIR))
    result = jm.match_resumes(job_description, top_k=top_k, use_llm_reasoning=False)
    return {"pool_size": pool_size, "advanced": len(result["top_matches"]), "candidates": result["top_matches"]}


def _requirement_assessment_heuristic(requirement: str, full_text: str, candidate_years) -> dict:
    """Deterministic met/partial/no assessment of one requirement against a
    candidate's full resume text -- no LLM needed."""
    known_skills = _get_known_skills()
    years_match = re.search(r"(\d+)\+?\s*years?", requirement, re.IGNORECASE)
    mentioned_skills = [s for s in known_skills if re.search(rf"\b{re.escape(s)}\b", requirement, re.IGNORECASE)]
    matched_skills = [s for s in mentioned_skills if re.search(rf"\b{re.escape(s)}\b", full_text, re.IGNORECASE)]

    years_ok = True
    if years_match:
        required_years = int(years_match.group(1))
        years_ok = candidate_years is not None and candidate_years >= required_years

    if mentioned_skills:
        # Assessment is skill-driven: base it on which mentioned skills were
        # actually found, not on years_ok (that's only relevant when the
        # requirement is a bare years threshold with no skill attached).
        if len(matched_skills) == len(mentioned_skills) and years_ok:
            met = "yes"
        elif matched_skills:
            met = "partial"
        else:
            met = "no"
    else:
        met = "yes" if years_ok else ("partial" if candidate_years else "no")

    evidence = f"Matched: {', '.join(matched_skills)}." if matched_skills else "No direct evidence found in resume."
    if years_match:
        evidence += f" ({candidate_years if candidate_years is not None else 'unknown'} years experience vs {years_match.group(1)}+ required.)"

    return {"requirement": requirement, "met": met, "evidence": evidence}


def _build_detailed_report_text(candidate: dict, assessments: list, strengths: list, gaps: list) -> str:
    icons = {"yes": "✅", "partial": "⚠️", "no": "❌"}
    lines = [f"### Detailed Match Report: {candidate['candidate_name']}", ""]
    lines.append(f"**Overall match score:** {candidate.get('match_score', 'n/a')}/100")
    lines.append("")
    lines.append("**Requirement-by-requirement assessment:**")
    for a in assessments:
        lines.append(f"- {icons.get(a['met'], '•')} {a['requirement']} — {a['evidence']}")
    lines.append("")
    lines.append(f"**Strengths:** {', '.join(strengths) or 'none identified'}")
    lines.append(f"**Gaps:** {', '.join(gaps) or 'none identified'}")
    return "\n".join(lines)


def _rule_based_deep_analysis(candidate: dict, full_text: str, requirements: dict) -> dict:
    all_requirements = requirements.get("must_have", []) + requirements.get("nice_to_have", [])
    assessments = [
        _requirement_assessment_heuristic(req, full_text, candidate.get("experience_years"))
        for req in all_requirements
    ]
    strengths = [a["requirement"] for a in assessments if a["met"] == "yes"]
    gaps = [a["requirement"] for a in assessments if a["met"] in ("partial", "no")]
    return {
        "candidate_name": candidate["candidate_name"],
        "resume_path": candidate["resume_path"],
        "match_score": candidate.get("match_score"),
        "requirement_assessments": assessments,
        "strengths": strengths,
        "gaps": gaps,
        "detailed_report": _build_detailed_report_text(candidate, assessments, strengths, gaps),
    }


def _llm_deep_analysis(candidate: dict, full_text: str, requirements: dict, job_description: str) -> Optional[dict]:
    llm = get_llm()
    all_requirements = requirements.get("must_have", []) + requirements.get("nice_to_have", [])
    if llm is None or not all_requirements:
        return None
    prompt = (
        f"Job description:\n{job_description}\n\n"
        f"Candidate: {candidate['candidate_name']}\n"
        f"Full resume:\n{full_text[:REPORT_EXCERPT_CHARS * 2]}\n\n"
        f"Requirements to assess: {json.dumps(all_requirements)}\n\n"
        "For EACH requirement, assess whether the candidate meets it -- 'yes', 'partial', or 'no' -- "
        "with a one-sentence evidence note grounded ONLY in the resume text above. Then list overall "
        "strengths and gaps. Respond with ONLY a JSON object (no commentary, no markdown):\n"
        '{"assessments": [{"requirement": "...", "met": "yes|partial|no", "evidence": "..."}], '
        '"strengths": ["..."], "gaps": ["..."]}'
    )
    try:
        data = _extract_json(llm.invoke(prompt).content)
        assessments = data.get("assessments", [])
        strengths = data.get("strengths", [])
        gaps = data.get("gaps", [])
        if not assessments:
            return None
        return {
            "candidate_name": candidate["candidate_name"],
            "resume_path": candidate["resume_path"],
            "match_score": candidate.get("match_score"),
            "requirement_assessments": assessments,
            "strengths": strengths,
            "gaps": gaps,
            "detailed_report": _build_detailed_report_text(candidate, assessments, strengths, gaps),
        }
    except Exception:
        return None


def deep_analyze_candidate(candidate: dict, requirements: dict, job_description: str) -> dict:
    """Round 2: thorough per-requirement analysis of ONE candidate using
    their full resume text (not just the retrieval chunks). This is both
    the "second round" of screening and the "detailed match report" /
    strengths-and-gaps breakdown the brief's Explainability section asks
    for -- one analysis, two purposes.
    """
    read_result = read_file(candidate["resume_path"])
    full_text = read_result["content"] if read_result["success"] else ""

    # job_matcher's CandidateMatch dict doesn't carry experience_years -- pull
    # it from the full resume text (same extraction used everywhere else) so
    # years-based requirement checks aren't stuck reading "unknown".
    metadata = rag.extract_metadata(full_text, candidate.get("candidate_name", ""))
    candidate = {**candidate, "experience_years": metadata["experience_years"]}

    analysis = _llm_deep_analysis(candidate, full_text, requirements, job_description)
    if analysis is None:
        analysis = _rule_based_deep_analysis(candidate, full_text, requirements)
    return _tag_must_have_coverage(analysis, requirements)


def _tag_must_have_coverage(analysis: dict, requirements: dict) -> dict:
    """Record how many of the JD's must-have requirements this candidate
    fully meets. A missing must-have weighs far more heavily in the round-3
    tier decision than a missing nice-to-have -- see _recommendation_tier."""
    must_have_set = set(requirements.get("must_have", []))
    assessments = analysis.get("requirement_assessments", [])
    must_have_assessments = [a for a in assessments if a.get("requirement") in must_have_set]
    if len(must_have_assessments) != len(must_have_set):
        # LLM paraphrased a requirement instead of echoing it verbatim -- fall
        # back to treating every assessed requirement as must-have-weighted
        # so an untagged gap still counts against the tier, not for it.
        must_have_assessments = assessments
    analysis["must_have_total"] = len(must_have_assessments)
    analysis["must_have_met"] = sum(1 for a in must_have_assessments if a.get("met") == "yes")
    return analysis


def round2_deep_analysis(candidates: list, requirements: dict, job_description: str) -> list:
    """Round 2: deep-analyze every candidate who advanced from round 1."""
    return [deep_analyze_candidate(c, requirements, job_description) for c in candidates]


def _recommendation_tier(match_score: int, must_have_met: int, must_have_total: int, gap_count: int) -> str:
    """Missing a must-have requirement weighs far more than missing a
    nice-to-have: a candidate who meets every must-have is at minimum
    'Hire' (given a reasonable score); meeting only some caps them at
    'Borderline' at best; meeting fewer than half is 'No Hire' regardless
    of overall score. Only a candidate with zero gaps at all -- including
    nice-to-haves -- reaches 'Strong Hire'.
    """
    must_have_ratio = (must_have_met / must_have_total) if must_have_total else 1.0

    if must_have_ratio < 0.5:
        return "No Hire"
    if must_have_ratio < 1.0:
        return "Borderline" if match_score >= 40 else "No Hire"
    # All must-haves met from here on.
    if match_score >= 80 and gap_count == 0:
        return "Strong Hire"
    if match_score >= 65:
        return "Hire"
    return "Borderline"


def _rule_based_justification(analysis: dict, tier: str) -> str:
    parts = [f"{analysis['candidate_name']}: {tier} (score {analysis.get('match_score', 'n/a')}/100)."]
    if analysis.get("strengths"):
        parts.append(f"Strengths: {', '.join(analysis['strengths'])}.")
    if analysis.get("gaps"):
        parts.append(f"Gaps: {', '.join(analysis['gaps'])}.")
    return " ".join(parts)


def _fallback_improvement_suggestions(analysis: dict) -> list:
    gaps = analysis.get("gaps", [])
    if not gaps:
        return ["No specific gaps identified -- a follow-up interview to probe depth would help confirm fit."]
    return [f"Would strengthen candidacy with demonstrated experience in: {gap}" for gap in gaps]


def _llm_improvement_suggestions(analysis: dict, job_description: str) -> Optional[list]:
    llm = get_llm()
    if llm is None:
        return None
    prompt = (
        f"Job description:\n{job_description}\n\n"
        f"Borderline candidate: {analysis['candidate_name']}\n"
        f"Gaps identified: {', '.join(analysis.get('gaps', [])) or 'none specific'}\n\n"
        "Suggest 2-4 concrete, actionable improvement suggestions (skills to develop, experience to "
        "gain) that would strengthen this candidate for this specific role. Respond with ONLY a JSON "
        "array of short strings (no commentary, no markdown)."
    )
    try:
        data = _extract_json(llm.invoke(prompt).content)
        return data if isinstance(data, list) and data else None
    except Exception:
        return None


def generate_final_recommendation(analysis: dict, job_description: str) -> dict:
    """Round 3: a deterministic hire-tier decision grounded in round 2's
    requirement assessments, with improvement suggestions generated for
    Borderline candidates specifically (Explainability requirement)."""
    match_score = analysis.get("match_score") or 0
    tier = _recommendation_tier(
        match_score,
        analysis.get("must_have_met", 0),
        analysis.get("must_have_total", 0),
        len(analysis.get("gaps", [])),
    )
    justification = _rule_based_justification(analysis, tier)

    improvement_suggestions = []
    if tier == "Borderline":
        improvement_suggestions = _llm_improvement_suggestions(analysis, job_description) or _fallback_improvement_suggestions(analysis)

    return {
        "candidate_name": analysis["candidate_name"],
        "resume_path": analysis["resume_path"],
        "match_score": match_score,
        "recommendation": tier,
        "justification": justification,
        "improvement_suggestions": improvement_suggestions,
    }


def round3_final_recommendations(analyses: list, job_description: str) -> list:
    """Round 3: hire/no-hire recommendation for every deep-analyzed candidate."""
    return [generate_final_recommendation(a, job_description) for a in analyses]


def run_multi_round_screening(
    job_description: str,
    requirements: Optional[dict] = None,
    candidates: Optional[list] = None,
    top_k: int = INITIAL_SEARCH_TOP_K,
) -> dict:
    """Run the full Part C pipeline: Round 1 (initial screen) -> Round 2
    (deep analysis) -> Round 3 (hire/no-hire recommendations).

    Pass `candidates` to reuse an already-computed ranked list (e.g. from
    an ongoing conversation) instead of re-querying the vector index.
    """
    if requirements is None:
        requirements = extract_requirements(job_description)

    if candidates is not None:
        pool_size = len(list_files(RESUMES_DIR))
        round1_candidates = candidates[:top_k]
    else:
        round1 = round1_initial_screen(job_description, top_k=top_k)
        pool_size, round1_candidates = round1["pool_size"], round1["candidates"]

    round2 = round2_deep_analysis(round1_candidates, requirements, job_description)
    round3 = round3_final_recommendations(round2, job_description)

    return {
        "job_description": job_description,
        "requirements": requirements,
        "round1_initial_screen": {"pool_size": pool_size, "advanced_to_round2": len(round1_candidates)},
        "round2_deep_analysis": round2,
        "round3_recommendations": round3,
    }


def _format_screening_summary(result: dict) -> str:
    r1 = result["round1_initial_screen"]
    lines = [
        f"**Multi-Round Screening Complete** — {r1['pool_size']} resumes screened, "
        f"{r1['advanced_to_round2']} advanced to deep analysis.",
        "",
    ]
    for rec in result["round3_recommendations"]:
        lines.append(f"### {rec['candidate_name']} — {rec['recommendation']} ({rec['match_score']}/100)")
        lines.append(rec["justification"])
        if rec["improvement_suggestions"]:
            lines.append("Improvement suggestions:")
            for suggestion in rec["improvement_suggestions"]:
                lines.append(f"- {suggestion}")
        lines.append("")
    return "\n".join(lines)


@tool
def run_multi_round_screening_tool(job_description: str, top_k: int = INITIAL_SEARCH_TOP_K) -> dict:
    """Run the full initial-screen -> deep-analysis -> hire/no-hire-recommendation pipeline."""
    return run_multi_round_screening(job_description, top_k=top_k)


# ---------------------------------------------------------------------------
# Milestone 1 (file system) + Milestone 2 (RAG search) tools, agent-callable
# ---------------------------------------------------------------------------

@tool
def read_file_tool(filepath: str) -> dict:
    """Read a resume file (.pdf, .txt, or .docx) and return its text content and metadata."""
    return read_file(filepath)


@tool
def list_files_tool(directory: str, extension: Optional[str] = None) -> list:
    """List files in a directory, optionally filtered by extension (e.g. '.pdf')."""
    return list_files(directory, extension)


@tool
def write_file_tool(filepath: str, content: str) -> dict:
    """Write text content to a file, creating parent directories if needed."""
    return write_file(filepath, content)


@tool
def search_in_file_tool(filepath: str, keyword: str) -> dict:
    """Search for a keyword in a file's content (case-insensitive) and return matches with context."""
    return search_in_file(filepath, keyword)


@tool
def rag_search_resumes_tool(job_description: str, top_k: int = 10) -> dict:
    """Semantic + hybrid search over the resume vector index. Returns ranked
    candidate matches for a job description (see job_matcher.match_resumes)."""
    return jm.match_resumes(job_description, top_k=top_k, use_llm_reasoning=False)


ALL_TOOLS = [
    read_file_tool,
    list_files_tool,
    write_file_tool,
    search_in_file_tool,
    rag_search_resumes_tool,
    extract_requirements_tool,
    compare_candidates_tool,
    generate_interview_questions_tool,
    run_multi_round_screening_tool,
]


# ---------------------------------------------------------------------------
# Conversational intent classification (Part B)
# ---------------------------------------------------------------------------

_APPROVAL_WORDS = {"", "approve", "approved", "looks good", "good", "done", "no", "n", "none", "ok", "okay"}
_INTENTS = {"approve", "refine", "compare", "explain", "interview_questions", "screen", "chat"}
_TOP_N_PATTERN = re.compile(r"top\s+(\d+)", re.IGNORECASE)


def classify_intent(message: str, state: dict) -> dict:
    """Classify a free-text user message into one conversational intent and
    extract any relevant parameters (candidate names mentioned, the new/
    changed requirement, a requested top-N count).

    Uses the LLM when available; otherwise falls back to keyword heuristics
    plus a deterministic scan for known candidate names, so the agent still
    handles all three example queries from the brief without an API key:
    "Find me candidates with React and 3+ years experience" (-> refine),
    "Compare the top 3 matches side by side" (-> compare, count=3), and
    "Why did John rank higher than Jane?" (-> explain, names resolved by
    scanning the message for known first/full names). Also recognizes
    requests for a full multi-round screening (-> screen, Part C).
    """
    normalized = message.strip().lower()
    known_names = [c["candidate_name"] for c in state.get("candidates", [])]

    if normalized in _APPROVAL_WORDS:
        return {"intent": "approve", "candidate_names": [], "new_requirement": None, "count": None}

    llm = get_llm()
    if llm is not None:
        result = _classify_intent_with_llm(message, known_names)
        if result is not None:
            return result
    return _classify_intent_heuristic(message, known_names)


def _classify_intent_with_llm(message: str, known_names: list) -> Optional[dict]:
    llm = get_llm()
    prompt = (
        "Classify the recruiter's message into exactly one intent:\n"
        "- 'approve': satisfied, done reviewing\n"
        "- 'refine': wants to change/add a requirement and re-rank candidates\n"
        "- 'compare': wants a head-to-head comparison of specific or top candidates\n"
        "- 'explain': wants to know why one candidate ranked above/below another\n"
        "- 'interview_questions': wants screening questions for a candidate\n"
        "- 'screen': wants a full multi-round deep screening with a hire/no-hire "
        "recommendation for each candidate (e.g. 'run a deep screen', 'give me hire "
        "recommendations', 'do a full screening of these candidates')\n"
        "- 'chat': anything else / a general question\n\n"
        f"Known candidate names: {', '.join(known_names) or 'none'}\n"
        f"Message: {message}\n\n"
        "Respond with ONLY a JSON object (no commentary, no markdown):\n"
        '{"intent": "...", "candidate_names": [...], "new_requirement": "..." or null, "count": <int or null>}\n'
        "candidate_names: any of the known candidate names mentioned or clearly implied.\n"
        "count: if the user asks for a specific number (e.g. 'top 3'), that number; else null."
    )
    try:
        data = _extract_json(llm.invoke(prompt).content)
        intent = data.get("intent")
        if intent not in _INTENTS:
            intent = "chat"
        return {
            "intent": intent,
            "candidate_names": data.get("candidate_names") or [],
            "new_requirement": data.get("new_requirement"),
            "count": data.get("count"),
        }
    except Exception:
        return None


_REFINE_SIGNAL_WORDS = (
    "require", "must have", "must-have", "need", "should have", "add", "prefer",
    "at least", "years", "instead", "only", "filter",
)


_SCREEN_PHRASES = (
    "deep screen", "full screen", "hire recommendation", "hire or no",
    "hire/no-hire", "multi-round", "multi round", "screen all", "screen them",
    "deep dive on all", "deep analysis of",
)


def _classify_intent_heuristic(message: str, known_names: list) -> dict:
    lowered = message.lower()
    if any(phrase in lowered for phrase in _SCREEN_PHRASES):
        intent = "screen"
    elif "interview" in lowered and "question" in lowered:
        intent = "interview_questions"
    elif any(phrase in lowered for phrase in ("compare", "side by side", "side-by-side", "head to head", "head-to-head")):
        intent = "compare"
    elif lowered.startswith("why") or ("rank" in lowered and any(w in lowered for w in ("higher", "lower", "than", "above", "below"))):
        intent = "explain"
    elif any(word in lowered for word in _REFINE_SIGNAL_WORDS):
        # Contains a requirement-like signal (a skill/years/priority word) --
        # treat as a refinement rather than general chat.
        intent = "refine"
    else:
        intent = "chat"

    mentioned = [name for name in known_names if name.split()[0].lower() in lowered or name.lower() in lowered]
    count_match = _TOP_N_PATTERN.search(lowered)
    count = int(count_match.group(1)) if count_match else None
    return {"intent": intent, "candidate_names": mentioned, "new_requirement": message, "count": count}


def _match_candidates_by_name(names: list, candidates: list) -> list:
    """Resolve user-mentioned candidate names (case-insensitive, partial) to
    CandidateMatch dicts, preserving mention order and skipping duplicates."""
    resolved = []
    for name in names:
        name_lower = name.lower()
        match = next((c for c in candidates if c not in resolved and name_lower in c["candidate_name"].lower()), None)
        if match:
            resolved.append(match)
    return resolved


def _candidates_for_comparison(names: list, count: Optional[int], candidates: list) -> list:
    """For 'compare': use explicitly named candidates if any resolved, else
    fall back to the top-N (default 3) by score."""
    resolved = _match_candidates_by_name(names, candidates)
    return resolved if resolved else candidates[: (count or 3)]


def _candidate_resume_id(candidate: dict) -> str:
    return Path(candidate["resume_path"]).name


# ---------------------------------------------------------------------------
# Graph nodes
# ---------------------------------------------------------------------------

def parse_jd_node(state: AgentState) -> dict:
    """Normalize the job description text, pulling it from the latest human
    message if it wasn't supplied directly in the initial state."""
    jd = state.get("job_description") or ""
    if not jd:
        for msg in reversed(state.get("messages", [])):
            if isinstance(msg, HumanMessage):
                jd = msg.content
                break
    return {"job_description": jd, "current_step": "parsed_jd"}


def extract_requirements_node(state: AgentState) -> dict:
    requirements = extract_requirements(state["job_description"])
    return {"requirements": requirements, "current_step": "extracted_requirements"}


def search_resumes_node(state: AgentState) -> dict:
    result = jm.match_resumes(state["job_description"], top_k=INITIAL_SEARCH_TOP_K, use_llm_reasoning=False)
    return {"candidates": result["top_matches"], "current_step": "searched_resumes"}


def rank_candidates_node(state: AgentState) -> dict:
    # job_matcher already returns candidates sorted by match_score; take the shortlist.
    shortlist = state.get("candidates", [])[:SHORTLIST_SIZE]
    return {"shortlist": shortlist, "current_step": "ranked_candidates"}


def _build_report_text(job_description: str, requirements: dict, shortlist: list) -> str:
    lines = ["# Candidate Shortlist Report", ""]
    lines.append(f"**Must-have requirements:** {', '.join(requirements.get('must_have', [])) or 'none parsed'}")
    lines.append(f"**Nice-to-have:** {', '.join(requirements.get('nice_to_have', [])) or 'none parsed'}")
    min_years = requirements.get("min_years_experience")
    if min_years:
        lines.append(f"**Minimum years of experience:** {min_years}+")
    lines.append("")
    if not shortlist:
        lines.append("No candidates met the criteria.")
    for i, candidate in enumerate(shortlist, start=1):
        lines.append(f"## {i}. {candidate['candidate_name']} — score {candidate['match_score']}/100")
        lines.append(f"- Resume: `{candidate['resume_path']}`")
        lines.append(f"- Matched skills: {', '.join(candidate['matched_skills']) or 'none'}")
        lines.append(f"- Reasoning: {candidate.get('reasoning', 'n/a')}")
        lines.append("")
    return "\n".join(lines)


def _llm_report_summary(job_description: str, shortlist: list) -> Optional[str]:
    llm = get_llm()
    if llm is None or not shortlist:
        return None
    names = ", ".join(c["candidate_name"] for c in shortlist)
    prompt = (
        f"Job description:\n{job_description}\n\nShortlisted candidates: {names}\n\n"
        "Write a 2-3 sentence executive summary of this shortlist for a hiring manager: "
        "overall quality of the pool and anything they should know before reviewing individually."
    )
    try:
        return llm.invoke(prompt).content.strip()
    except Exception:
        return None


def _diff_shortlist_explanation(previous: list, new: list) -> str:
    """Explain what changed between two shortlists: who entered/left, and
    score deltas for candidates present in both. Always available (no LLM
    needed) since match_score/matched_skills are already computed."""
    prev_names = [c["candidate_name"] for c in previous]
    new_names = [c["candidate_name"] for c in new]
    entered = [n for n in new_names if n not in prev_names]
    left = [n for n in prev_names if n not in new_names]
    prev_scores = {c["candidate_name"]: c["match_score"] for c in previous}

    lines = ["**What changed with this refinement:**"]
    if entered:
        lines.append(f"- Newly shortlisted: {', '.join(entered)}")
    if left:
        lines.append(f"- Dropped from shortlist: {', '.join(left)}")
    for c in new:
        prev_score = prev_scores.get(c["candidate_name"])
        if prev_score is not None and prev_score != c["match_score"]:
            delta = c["match_score"] - prev_score
            direction = "up" if delta > 0 else "down"
            lines.append(f"- {c['candidate_name']}: {direction} {abs(delta)} points (now {c['match_score']}/100)")
    if len(lines) == 1:
        lines.append("- Rankings and shortlist composition are unchanged.")
    return "\n".join(lines)


def generate_report_node(state: AgentState) -> dict:
    base_report = _build_report_text(state["job_description"], state.get("requirements", {}), state.get("shortlist", []))
    summary = _llm_report_summary(state["job_description"], state.get("shortlist", []))
    change_explanation = None
    if state.get("previous_shortlist"):
        change_explanation = _diff_shortlist_explanation(state["previous_shortlist"], state.get("shortlist", []))

    report = "\n\n".join(part for part in (summary, change_explanation, base_report) if part)
    return {
        "report": report,
        "previous_shortlist": [],  # consumed -- clear so it doesn't leak into an unrelated future report
        "current_step": "generated_report",
        "messages": [AIMessage(content=report)],
    }


def human_feedback_node(state: AgentState) -> dict:
    """Pause the graph and surface the report (or the latest conversational
    reply, on follow-up turns) for human review. Resumed via
    graph.invoke(Command(resume=<message>), config=...)."""
    feedback = interrupt(
        {
            "report": state.get("report", ""),
            "last_response": state.get("last_response", ""),
            "shortlist": [c["candidate_name"] for c in state.get("shortlist", [])],
            "prompt": (
                "Ask me anything -- e.g. \"compare the top 3\", \"why did X rank higher "
                "than Y?\", \"generate interview questions for X\", \"require React as a "
                "must-have skill\" -- or reply 'approve' to finish."
            ),
        }
    )
    return {"human_feedback": feedback, "current_step": "awaiting_feedback"}


def classify_intent_node(state: AgentState) -> dict:
    feedback = state.get("human_feedback") or ""
    classification = classify_intent(feedback, state)
    update = {"intent": classification["intent"], "intent_params": classification, "last_response": ""}
    if feedback:
        update["messages"] = [HumanMessage(content=feedback)]
    return update


def route_by_intent(state: AgentState) -> str:
    intent = state.get("intent")
    if intent not in _INTENTS:
        intent = "chat"
    if intent == "refine" and state.get("iteration", 0) >= MAX_REFINE_ITERATIONS:
        return "approve"  # force the conversation to a close once the refine budget is spent
    return intent


def apply_feedback_node(state: AgentState) -> dict:
    """Fold the reviewer's new/changed requirement into the job description
    and loop back into the pipeline for re-extraction / re-search /
    re-ranking, snapshotting the current shortlist first so
    generate_report_node can explain what changed."""
    requirement = state.get("intent_params", {}).get("new_requirement") or state.get("human_feedback", "")
    updated_jd = f"{state['job_description']}\n\nAdditional requirement from reviewer: {requirement}"
    return {
        "job_description": updated_jd,
        "previous_shortlist": state.get("shortlist", []),
        "iteration": state.get("iteration", 0) + 1,
        "messages": [HumanMessage(content=f"Refine with: {requirement}")],
    }


def compare_node(state: AgentState) -> dict:
    """Handle a 'compare' intent: named candidates if resolved, else the
    top-N (default 3) from the current ranked list."""
    params = state.get("intent_params", {})
    candidates = _candidates_for_comparison(params.get("candidate_names", []), params.get("count"), state.get("candidates", []))
    if len(candidates) < 2:
        response = "I need at least two candidates in the current results to compare. Try running a search first."
    else:
        ids = [_candidate_resume_id(c) for c in candidates]
        result = compare_candidates(ids, state.get("job_description", ""))
        response = result["comparison"] or _rule_based_comparison(candidates)
    return {"last_response": response, "messages": [AIMessage(content=response)], "current_step": "compared_candidates"}


def _rule_based_comparison(candidates: list) -> str:
    lines = ["Comparison:"]
    for c in candidates:
        lines.append(f"- {c['candidate_name']}: score {c['match_score']}/100, matched skills: {', '.join(c['matched_skills']) or 'none'}")
    return "\n".join(lines)


def explain_node(state: AgentState) -> dict:
    """Handle an 'explain' intent: why did candidate A rank above candidate B."""
    params = state.get("intent_params", {})
    candidates_list = state.get("candidates", [])
    resolved = _match_candidates_by_name(params.get("candidate_names", []), candidates_list)
    if len(resolved) == 1:
        other = next((c for c in candidates_list if c["candidate_name"] != resolved[0]["candidate_name"]), None)
        if other:
            resolved.append(other)
    elif not resolved and len(candidates_list) >= 2:
        resolved = candidates_list[:2]

    if len(resolved) < 2:
        response = "I need two candidates to compare rankings for, e.g. \"Why did Rahul rank higher than Priyanka?\""
    else:
        response = _explain_ranking(resolved[0], resolved[1], state.get("job_description", ""))
    return {"last_response": response, "messages": [AIMessage(content=response)], "current_step": "explained_ranking"}


def _explain_ranking(a: dict, b: dict, job_description: str) -> str:
    higher, lower = (a, b) if a["match_score"] >= b["match_score"] else (b, a)
    llm = get_llm()
    if llm is not None:
        prompt = (
            f"Job description:\n{job_description}\n\n"
            f"{higher['candidate_name']}: score {higher['match_score']}/100, "
            f"matched skills: {', '.join(higher['matched_skills'])}, reasoning: {higher.get('reasoning', '')}\n"
            f"{lower['candidate_name']}: score {lower['match_score']}/100, "
            f"matched skills: {', '.join(lower['matched_skills'])}, reasoning: {lower.get('reasoning', '')}\n\n"
            f"In 2-3 sentences, explain why {higher['candidate_name']} ranked higher than "
            f"{lower['candidate_name']} for this role, grounded only in the facts above."
        )
        try:
            return llm.invoke(prompt).content.strip()
        except Exception:
            pass

    extra_skills = sorted(set(higher["matched_skills"]) - set(lower["matched_skills"]))
    explanation = (
        f"{higher['candidate_name']} scored {higher['match_score']}/100 vs {lower['candidate_name']}'s "
        f"{lower['match_score']}/100 ({higher['match_score'] - lower['match_score']}-point difference)."
    )
    if extra_skills:
        explanation += f" {higher['candidate_name']} additionally matched: {', '.join(extra_skills)}."
    explanation += f" {higher.get('reasoning', '')}"
    return explanation


def interview_node(state: AgentState) -> dict:
    """Handle an 'interview_questions' intent for one named (or top-ranked) candidate."""
    params = state.get("intent_params", {})
    candidates_list = state.get("candidates", [])
    resolved = _match_candidates_by_name(params.get("candidate_names", []), candidates_list)
    candidate = resolved[0] if resolved else (candidates_list[0] if candidates_list else None)

    if candidate is None:
        response = "I don't have any candidates to generate questions for yet -- run a search first."
    else:
        questions = generate_interview_questions(_candidate_resume_id(candidate), state.get("job_description", ""))
        numbered = "\n".join(f"{i}. {q}" for i, q in enumerate(questions, start=1))
        response = f"Screening questions for {candidate['candidate_name']}:\n{numbered}"
    return {"last_response": response, "messages": [AIMessage(content=response)], "current_step": "generated_interview_questions"}


def chat_node(state: AgentState) -> dict:
    """General conversational fallback for anything not matched to a more
    specific intent -- still grounded in the current shortlist, with a
    graceful non-LLM fallback."""
    message = state.get("human_feedback", "") or ""
    llm = get_llm()
    fallback = "I'm not sure how to help with that. Try asking me to compare candidates, explain a ranking, or refine the requirements."
    if llm is None:
        response = fallback
    else:
        shortlist_context = "\n".join(
            f"- {c['candidate_name']} (score {c['match_score']}/100)" for c in state.get("shortlist", [])
        ) or "(no shortlist yet)"
        recent = state.get("messages", [])[-6:]
        history = "\n".join(f"{m.type}: {m.content}" for m in recent)
        prompt = (
            f"You are a recruiting assistant. Current shortlist:\n{shortlist_context}\n\n"
            f"Recent conversation:\n{history}\n\nRespond helpfully and concisely to the latest message."
        )
        try:
            response = llm.invoke(prompt).content.strip()
        except Exception:
            response = fallback
    return {"last_response": response, "messages": [AIMessage(content=response)], "current_step": "chatted"}


def screen_node(state: AgentState) -> dict:
    """Handle a 'screen' intent (Part C): run the full Round 1 -> Round 2 ->
    Round 3 multi-round screening against the current job description,
    reusing the already-ranked candidate pool if one exists."""
    result = run_multi_round_screening(
        state["job_description"],
        requirements=state.get("requirements") or None,
        candidates=state.get("candidates") or None,
    )
    response = _format_screening_summary(result)
    return {
        "last_response": response,
        "screening_result": result,
        "messages": [AIMessage(content=response)],
        "current_step": "completed_multi_round_screening",
    }


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def build_graph():
    """Build and compile the matching agent's LangGraph workflow:

    START -> parse_jd -> extract_requirements -> search_resumes ->
    rank_candidates -> generate_report -> human_feedback -> classify_intent
      -> (approve)             END
      -> (refine)              apply_feedback -> extract_requirements  [loop]
      -> (compare)             compare -> human_feedback               [loop]
      -> (explain)             explain -> human_feedback               [loop]
      -> (interview_questions) interview_questions -> human_feedback   [loop]
      -> (screen)              screen -> human_feedback                [loop]
      -> (chat)                chat -> human_feedback                  [loop]
    """
    builder = StateGraph(AgentState)

    builder.add_node("parse_jd", parse_jd_node)
    builder.add_node("extract_requirements", extract_requirements_node)
    builder.add_node("search_resumes", search_resumes_node)
    builder.add_node("rank_candidates", rank_candidates_node)
    builder.add_node("generate_report", generate_report_node)
    builder.add_node("human_feedback", human_feedback_node)
    builder.add_node("classify_intent", classify_intent_node)
    builder.add_node("apply_feedback", apply_feedback_node)
    builder.add_node("compare", compare_node)
    builder.add_node("explain", explain_node)
    builder.add_node("interview_questions", interview_node)
    builder.add_node("screen", screen_node)
    builder.add_node("chat", chat_node)

    builder.add_edge(START, "parse_jd")
    builder.add_edge("parse_jd", "extract_requirements")
    builder.add_edge("extract_requirements", "search_resumes")
    builder.add_edge("search_resumes", "rank_candidates")
    builder.add_edge("rank_candidates", "generate_report")
    builder.add_edge("generate_report", "human_feedback")
    builder.add_edge("human_feedback", "classify_intent")
    builder.add_conditional_edges(
        "classify_intent",
        route_by_intent,
        {
            "approve": END,
            "refine": "apply_feedback",
            "compare": "compare",
            "explain": "explain",
            "interview_questions": "interview_questions",
            "screen": "screen",
            "chat": "chat",
        },
    )
    builder.add_edge("apply_feedback", "extract_requirements")
    builder.add_edge("compare", "human_feedback")
    builder.add_edge("explain", "human_feedback")
    builder.add_edge("interview_questions", "human_feedback")
    builder.add_edge("screen", "human_feedback")
    builder.add_edge("chat", "human_feedback")

    return builder.compile(checkpointer=InMemorySaver())


def initial_state(job_description: str) -> AgentState:
    return {
        "messages": [HumanMessage(content=job_description)],
        "job_description": job_description,
        "requirements": {},
        "candidates": [],
        "shortlist": [],
        "previous_shortlist": [],
        "report": "",
        "current_step": "start",
        "human_feedback": None,
        "intent": None,
        "intent_params": {},
        "last_response": "",
        "screening_result": {},
        "iteration": 0,
    }


def _interrupt_payload(result: dict):
    """Normalize the '__interrupt__' entry across LangGraph versions -- it's
    typically a tuple/list of Interrupt objects exposing `.value`, but handle
    a bare value defensively too."""
    interrupts = result.get("__interrupt__")
    if not interrupts:
        return None
    first = interrupts[0] if isinstance(interrupts, (list, tuple)) else interrupts
    return getattr(first, "value", first)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Run the matching agent on a job description")
    parser.add_argument("jd_path", help="Path to a job description text file")
    parser.add_argument("--thread-id", default="cli-session", help="Conversation thread id (for the checkpointer)")
    parser.add_argument("--auto-approve", action="store_true", help="Skip interactive input; approve immediately")
    parser.add_argument(
        "--deep-screen",
        action="store_true",
        help="Skip the conversation; run the full Part C multi-round screening "
        "(initial screen -> deep analysis -> hire/no-hire recommendations) and print the JSON report",
    )
    parser.add_argument("--top-k", type=int, default=INITIAL_SEARCH_TOP_K, help="Candidates to advance from round 1")
    args = parser.parse_args()

    read_result = read_file(args.jd_path)
    if not read_result["success"]:
        print(f"Error: {read_result['error']}", file=sys.stderr)
        sys.exit(1)

    if args.deep_screen:
        result = run_multi_round_screening(read_result["content"], top_k=args.top_k)
        print(json.dumps(result, indent=2))
        return

    graph = build_graph()
    config = {"configurable": {"thread_id": args.thread_id}}

    result = graph.invoke(initial_state(read_result["content"]), config=config)

    while True:
        payload = _interrupt_payload(result)
        if payload is None:
            break
        # On the first turn there's no conversational reply yet -- show the
        # full report. On follow-up turns, show whatever the last question
        # produced (a comparison, an explanation, a refreshed report, etc.).
        print(payload["last_response"] or payload["report"])
        print(f"\n{payload['prompt']}")
        if args.auto_approve:
            feedback = "approve"
        else:
            feedback = input("> ").strip()
        result = graph.invoke(Command(resume=feedback), config=config)

    print("\n--- Workflow complete ---")


if __name__ == "__main__":
    main()
