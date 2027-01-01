"""Job-matching engine: semantic + hybrid search over the resume vector index.

Given a job description, retrieves the top-K most relevant resumes from the
ChromaDB index built by resume_rag.py, scores them on a 0-100 scale using a
hybrid of semantic similarity and critical-skill keyword matching, filters
out candidates who don't meet "must-have" requirements (e.g. "5+ years
Python"), and produces a natural-language match reasoning for each result.

Usage:
    python job_matcher.py job_descriptions/senior_python_backend_developer.txt
    python job_matcher.py job_descriptions/senior_python_backend_developer.txt --output output/result.json
    python job_matcher.py job_descriptions/senior_python_backend_developer.txt --no-llm --top-k 5
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Optional

import groq
from dotenv import load_dotenv
from groq import Groq

import resume_rag as rag
from fs_tools import read_file, write_file

load_dotenv()

TOP_K = 10
CHUNKS_PER_CANDIDATE_ESTIMATE = 6  # rough chunks/resume, used to size the initial chunk fetch
EXCERPTS_PER_CANDIDATE = 3
SEMANTIC_WEIGHT = 0.65
KEYWORD_WEIGHT = 0.35

MODEL = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
LLM_MAX_TOKENS = 200

_MUST_HAVE_SECTION_PATTERN = re.compile(
    r"must-have requirements:?(.*?)(?:\n\s*\n|responsibilities|nice to have|$)",
    re.IGNORECASE | re.DOTALL,
)
_YEARS_PATTERN = re.compile(r"(\d+)\+\s*years?", re.IGNORECASE)


# ---------------------------------------------------------------------------
# JD parsing: skill vocabulary, mentioned skills, must-have requirements
# ---------------------------------------------------------------------------

def get_skill_vocabulary(collection) -> set:
    """Collect the set of every distinct skill seen across all indexed resumes."""
    all_rows = collection.get(include=["metadatas"])
    vocab = set()
    for meta in all_rows["metadatas"]:
        for skill in meta.get("skills", "").split(","):
            skill = skill.strip()
            if skill:
                vocab.add(skill)
    return vocab


def extract_mentioned_skills(jd_text: str, known_skills: set) -> list:
    """Every known skill mentioned anywhere in the JD text (order-preserving, deduped)."""
    found = [s for s in known_skills if re.search(rf"\b{re.escape(s)}\b", jd_text, re.IGNORECASE)]
    return sorted(found)


def extract_must_have_requirements(jd_text: str, known_skills: set) -> list:
    """Parse '<N>+ years ...' requirements from the JD's "Must-have
    requirements" section, one per bullet line that states a years
    threshold. Returns a list of {"skill": str | None, "min_years": int}.

    Only min_years is used as a hard filter (see _meets_must_haves) --
    skill terminology varies too much across resumes/JDs to safely
    hard-exclude on an exact keyword match (e.g. a JD asking for "NLP"
    experience shouldn't auto-reject a candidate who wrote "LangChain" and
    "vector databases" instead). The resolved skill is kept for reasoning
    text and feeds the keyword half of the hybrid match score instead.
    """
    section_match = _MUST_HAVE_SECTION_PATTERN.search(jd_text)
    search_text = section_match.group(1) if section_match else jd_text

    requirements = []
    seen = set()
    for line in search_text.split("\n"):
        years_match = _YEARS_PATTERN.search(line)
        if not years_match:
            continue
        min_years = int(years_match.group(1))
        matched_skills = [s for s in known_skills if re.search(rf"\b{re.escape(s)}\b", line, re.IGNORECASE)]
        skill = matched_skills[0] if matched_skills else None
        key = (skill, min_years)
        if key not in seen:
            seen.add(key)
            requirements.append({"skill": skill, "min_years": min_years})
    return requirements


def extract_critical_skills(jd_text: str, known_skills: set) -> list:
    """Known skills mentioned specifically in the 'Must-have requirements' section."""
    section_match = _MUST_HAVE_SECTION_PATTERN.search(jd_text)
    search_text = section_match.group(1) if section_match else jd_text
    return extract_mentioned_skills(search_text, known_skills)


# ---------------------------------------------------------------------------
# Retrieval: aggregate chunk-level hits into per-resume candidates
# ---------------------------------------------------------------------------

def _aggregate_by_resume(query_result: dict) -> dict:
    """Turn a Chroma query result (one query) into {resume_path: candidate_dict}."""
    candidates: dict = {}
    docs = query_result["documents"][0]
    metas = query_result["metadatas"][0]
    dists = query_result["distances"][0]

    for doc, meta, dist in zip(docs, metas, dists):
        similarity = max(0.0, min(1.0, 1 - dist))
        path = meta["resume_path"]
        if path not in candidates:
            candidates[path] = {
                "resume_path": path,
                "candidate_name": meta["candidate_name"],
                "skills": [s.strip() for s in meta.get("skills", "").split(",") if s.strip()],
                "experience_years": meta.get("experience_years", -1),
                "education": meta.get("education", ""),
                "best_similarity": 0.0,
                "matched_sections": set(),
                "chunk_hits": [],
            }
        entry = candidates[path]
        entry["best_similarity"] = max(entry["best_similarity"], similarity)
        entry["matched_sections"].add(meta["section"])
        entry["chunk_hits"].append({"section": meta["section"], "text": doc, "similarity": similarity})

    for entry in candidates.values():
        entry["chunk_hits"].sort(key=lambda h: h["similarity"], reverse=True)
        entry["relevant_excerpts"] = [h["text"] for h in entry["chunk_hits"][:EXCERPTS_PER_CANDIDATE]]
        entry["matched_sections"] = sorted(entry["matched_sections"])

    return candidates


def _meets_must_haves(candidate: dict, requirements: list) -> bool:
    """A candidate must have at least as many years of experience as every
    numeric must-have requirement. (Skill relevance is scored, not hard-
    filtered -- see extract_must_have_requirements.)
    """
    years = candidate["experience_years"]
    for req in requirements:
        if years is None or years < 0 or years < req["min_years"]:
            return False
    return True


def _matched_skills(candidate_skills: list, jd_skills: list) -> list:
    candidate_lower = {s.lower() for s in candidate_skills}
    return [s for s in jd_skills if s.lower() in candidate_lower]


# ---------------------------------------------------------------------------
# Reasoning generation
# ---------------------------------------------------------------------------

def _rule_based_reasoning(candidate: dict, matched_skills: list, requirements: list) -> str:
    parts = []
    if matched_skills:
        parts.append(f"shares {len(matched_skills)} matching skill(s) ({', '.join(matched_skills)})")
    if candidate["matched_sections"]:
        parts.append(f"matched in the {', '.join(candidate['matched_sections'])} section(s)")
    years = candidate["experience_years"]
    if years is not None and years >= 0:
        req_years = max((r["min_years"] for r in requirements), default=None)
        if req_years is not None:
            parts.append(f"has {years} years of experience (meets the {req_years}+ years requirement)")
        else:
            parts.append(f"has {years} years of experience")
    if not parts:
        return f"{candidate['candidate_name']} was retrieved as a semantically similar resume."
    return f"{candidate['candidate_name']} " + "; ".join(parts) + "."


def _get_groq_client() -> Optional[Groq]:
    api_key = os.environ.get("GROQ_API_KEY")
    return Groq(api_key=api_key) if api_key else None


def _llm_reasoning(client: Groq, job_description: str, candidate: dict, matched_skills: list) -> Optional[str]:
    excerpts_text = "\n".join(f"- {e}" for e in candidate["relevant_excerpts"])
    prompt = (
        f"Job description:\n{job_description}\n\n"
        f"Candidate: {candidate['candidate_name']}\n"
        f"Matched skills: {', '.join(matched_skills) if matched_skills else 'none'}\n"
        f"Matched resume sections: {', '.join(candidate['matched_sections'])}\n"
        f"Relevant resume excerpts:\n{excerpts_text}\n\n"
        "In 1-2 concise sentences, explain why this candidate is a strong (or "
        "partial) match for this job. Be specific about which skills or "
        "experience matched. Do not invent details not present above."
    )
    try:
        completion = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=LLM_MAX_TOKENS,
            temperature=0.3,
        )
        text = completion.choices[0].message.content
        return text.strip() if text else None
    except (groq.APIError, groq.APIConnectionError):
        return None


# ---------------------------------------------------------------------------
# Main matching pipeline
# ---------------------------------------------------------------------------

def match_resumes(job_description: str, top_k: int = TOP_K, use_llm_reasoning: bool = True) -> dict:
    """Run the full job-matching pipeline and return the brief's output schema:
    {"job_description": ..., "top_matches": [{candidate_name, resume_path,
    match_score, matched_skills, relevant_excerpts, reasoning}, ...]}
    """
    client = rag.get_chroma_client()
    collection = rag.get_collection(client)
    known_skills = get_skill_vocabulary(collection)

    query_embedding = rag.embed_texts([job_description])[0]
    n_chunks = min(collection.count(), max(top_k * CHUNKS_PER_CANDIDATE_ESTIMATE, 40))
    raw = collection.query(query_embeddings=[query_embedding], n_results=n_chunks)
    candidates = _aggregate_by_resume(raw)

    jd_skills = extract_mentioned_skills(job_description, known_skills)
    critical_skills = extract_critical_skills(job_description, known_skills)
    requirements = extract_must_have_requirements(job_description, known_skills)

    scored = []
    for candidate in candidates.values():
        if not _meets_must_haves(candidate, requirements):
            continue

        matched_skills = _matched_skills(candidate["skills"], jd_skills)
        semantic_score = candidate["best_similarity"] * 100

        if critical_skills:
            critical_matched = _matched_skills(candidate["skills"], critical_skills)
            keyword_score = len(critical_matched) / len(critical_skills) * 100
            match_score = SEMANTIC_WEIGHT * semantic_score + KEYWORD_WEIGHT * keyword_score
        else:
            match_score = semantic_score

        candidate["match_score"] = max(0, min(100, round(match_score)))
        candidate["matched_skills"] = matched_skills
        scored.append(candidate)

    scored.sort(key=lambda c: c["match_score"], reverse=True)
    top_matches_raw = scored[:top_k]

    groq_client = _get_groq_client() if use_llm_reasoning else None

    top_matches = []
    for candidate in top_matches_raw:
        reasoning = None
        if groq_client:
            reasoning = _llm_reasoning(groq_client, job_description, candidate, candidate["matched_skills"])
        if not reasoning:
            reasoning = _rule_based_reasoning(candidate, candidate["matched_skills"], requirements)

        top_matches.append(
            {
                "candidate_name": candidate["candidate_name"],
                "resume_path": candidate["resume_path"],
                "match_score": candidate["match_score"],
                "matched_skills": candidate["matched_skills"],
                "relevant_excerpts": candidate["relevant_excerpts"],
                "reasoning": reasoning,
            }
        )

    return {"job_description": job_description, "top_matches": top_matches}


def main() -> None:
    parser = argparse.ArgumentParser(description="Match resumes against a job description")
    parser.add_argument("jd_path", help="Path to a job description text file")
    parser.add_argument("--top-k", type=int, default=TOP_K, help=f"Number of matches to return (default {TOP_K})")
    parser.add_argument("--no-llm", action="store_true", help="Skip LLM reasoning, use rule-based reasoning only")
    parser.add_argument("--output", help="Optional path to save the JSON result")
    args = parser.parse_args()

    read_result = read_file(args.jd_path)
    if not read_result["success"]:
        print(f"Error: {read_result['error']}", file=sys.stderr)
        sys.exit(1)

    result = match_resumes(read_result["content"], top_k=args.top_k, use_llm_reasoning=not args.no_llm)
    output_json = json.dumps(result, indent=2)
    print(output_json)

    if args.output:
        write_result = write_file(args.output, output_json)
        if not write_result["success"]:
            print(f"Warning: failed to save output: {write_result['error']}", file=sys.stderr)


if __name__ == "__main__":
    main()
