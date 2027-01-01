"""Unit + integration tests for matching_agent.py (Part A: agent architecture,
Part B: conversational interface + iterative refinement, Part C: multi-round
screening + explainability).

Usage:
    pytest -v
"""

from langgraph.types import Command

import matching_agent as agent

SAMPLE_JD = """Senior Python Backend Developer

Must-have requirements:
- 5+ years of Python experience
- Strong experience with Django or FastAPI
- Experience with PostgreSQL and REST API design

Responsibilities:
- Design and build scalable backend services in Python

Nice to have:
- Experience with Kubernetes and microservices architecture
- Familiarity with Redis caching
"""

NO_SECTIONS_JD = "We need someone great at Python and cloud infrastructure, roughly 5 years in."


# ---------------------------------------------------------------------------
# extract_requirements
# ---------------------------------------------------------------------------

def test_extract_requirements_parses_must_have_and_nice_to_have():
    result = agent.extract_requirements(SAMPLE_JD)
    assert any("5+ years of Python" in r for r in result["must_have"])
    assert any("Kubernetes" in r for r in result["nice_to_have"])


def test_extract_requirements_parses_min_years():
    result = agent.extract_requirements(SAMPLE_JD)
    assert result["min_years_experience"] == 5


def test_extract_requirements_parses_critical_skills():
    result = agent.extract_requirements(SAMPLE_JD)
    assert "Python" in result["critical_skills"]


def test_extract_requirements_no_sections_falls_back_gracefully():
    """Without a Groq key, the LLM fallback returns empty lists rather than raising."""
    result = agent.extract_requirements(NO_SECTIONS_JD)
    assert result == {"must_have": [], "nice_to_have": [], "min_years_experience": None, "critical_skills": []}


# ---------------------------------------------------------------------------
# compare_candidates
# ---------------------------------------------------------------------------

def test_compare_candidates_loads_valid_profiles():
    result = agent.compare_candidates(["resume_rahul_verma.txt", "resume_priyanka_reddy.pdf"])
    names = {c["name"] for c in result["candidates"] if "error" not in c}
    assert names == {"Rahul Verma", "Priyanka Reddy"}


def test_compare_candidates_reports_missing_file():
    result = agent.compare_candidates(["resume_does_not_exist.txt"])
    assert "error" in result["candidates"][0]


def test_compare_candidates_no_jd_skips_llm_comparison():
    result = agent.compare_candidates(["resume_rahul_verma.txt", "resume_priyanka_reddy.pdf"])
    assert result["comparison"] is None


# ---------------------------------------------------------------------------
# generate_interview_questions
# ---------------------------------------------------------------------------

def test_generate_interview_questions_fallback_mentions_skills():
    questions = agent.generate_interview_questions("resume_rahul_verma.txt", num_questions=5)
    assert len(questions) <= 5
    assert any("Python" in q or "Django" in q for q in questions)


def test_generate_interview_questions_missing_resume():
    questions = agent.generate_interview_questions("resume_does_not_exist.txt")
    assert "Could not read resume" in questions[0]


# ---------------------------------------------------------------------------
# Report building
# ---------------------------------------------------------------------------

def test_build_report_text_includes_candidates_and_requirements():
    shortlist = [
        {
            "candidate_name": "Rahul Verma",
            "resume_path": "resumes/resume_rahul_verma.txt",
            "match_score": 84,
            "matched_skills": ["Python", "Django"],
            "reasoning": "Strong match.",
        }
    ]
    requirements = {"must_have": ["5+ years of Python"], "nice_to_have": ["Kubernetes"], "min_years_experience": 5}
    report = agent._build_report_text(SAMPLE_JD, requirements, shortlist)
    assert "Rahul Verma" in report
    assert "84/100" in report
    assert "5+ years of Python" in report


def test_build_report_text_handles_empty_shortlist():
    report = agent._build_report_text(SAMPLE_JD, {}, [])
    assert "No candidates met the criteria." in report


# ---------------------------------------------------------------------------
# Intent classification (Part B) -- heuristic path (no GROQ_API_KEY in tests)
# ---------------------------------------------------------------------------

KNOWN_CANDIDATES = [
    {"candidate_name": "Rahul Verma", "match_score": 84, "matched_skills": ["Python", "Django"],
     "resume_path": "resumes/resume_rahul_verma.txt", "reasoning": "Strong Python/Django match."},
    {"candidate_name": "Amit Kulkarni", "match_score": 72, "matched_skills": ["Python"],
     "resume_path": "resumes/resume_amit_kulkarni.docx", "reasoning": "Solid Python background."},
]


def test_classify_intent_approval_words():
    for word in ("approve", "Approved", "  done ", "", "ok"):
        result = agent.classify_intent(word, {"candidates": KNOWN_CANDIDATES})
        assert result["intent"] == "approve"


def test_classify_intent_refine_from_requirement_signal():
    result = agent.classify_intent("Find me candidates with React and 3+ years experience", {"candidates": KNOWN_CANDIDATES})
    assert result["intent"] == "refine"


def test_classify_intent_compare_with_count():
    result = agent.classify_intent("Compare the top 3 matches side by side", {"candidates": KNOWN_CANDIDATES})
    assert result["intent"] == "compare"
    assert result["count"] == 3


def test_classify_intent_explain_resolves_known_names():
    result = agent.classify_intent("Why did Rahul rank higher than Amit?", {"candidates": KNOWN_CANDIDATES})
    assert result["intent"] == "explain"
    assert set(result["candidate_names"]) == {"Rahul Verma", "Amit Kulkarni"}


def test_classify_intent_interview_questions():
    result = agent.classify_intent("Can you generate interview questions for Rahul Verma?", {"candidates": KNOWN_CANDIDATES})
    assert result["intent"] == "interview_questions"


def test_classify_intent_ambiguous_message_falls_back_to_chat():
    result = agent.classify_intent("Not sure, tell me more about the shortlist", {"candidates": KNOWN_CANDIDATES})
    assert result["intent"] == "chat"


# ---------------------------------------------------------------------------
# Candidate resolution helpers
# ---------------------------------------------------------------------------

def test_match_candidates_by_name_partial_match():
    resolved = agent._match_candidates_by_name(["Rahul"], KNOWN_CANDIDATES)
    assert [c["candidate_name"] for c in resolved] == ["Rahul Verma"]


def test_match_candidates_by_name_no_match_returns_empty():
    assert agent._match_candidates_by_name(["Nobody"], KNOWN_CANDIDATES) == []


def test_candidates_for_comparison_falls_back_to_top_n():
    result = agent._candidates_for_comparison([], 1, KNOWN_CANDIDATES)
    assert [c["candidate_name"] for c in result] == ["Rahul Verma"]


def test_candidates_for_comparison_prefers_named_candidates():
    result = agent._candidates_for_comparison(["Amit"], None, KNOWN_CANDIDATES)
    assert [c["candidate_name"] for c in result] == ["Amit Kulkarni"]


# ---------------------------------------------------------------------------
# Ranking-change explanation (Part B)
# ---------------------------------------------------------------------------

def test_diff_shortlist_explanation_reports_new_and_dropped():
    previous = [{"candidate_name": "A", "match_score": 50}, {"candidate_name": "B", "match_score": 40}]
    new = [{"candidate_name": "A", "match_score": 60}, {"candidate_name": "C", "match_score": 55}]
    explanation = agent._diff_shortlist_explanation(previous, new)
    assert "Newly shortlisted: C" in explanation
    assert "Dropped from shortlist: B" in explanation
    assert "A: up 10 points (now 60/100)" in explanation


def test_diff_shortlist_explanation_no_change():
    same = [{"candidate_name": "A", "match_score": 50}]
    explanation = agent._diff_shortlist_explanation(same, same)
    assert "unchanged" in explanation


# ---------------------------------------------------------------------------
# Conversational nodes
# ---------------------------------------------------------------------------

def test_compare_node_uses_top_n_when_no_names_given():
    state = {"intent_params": {"candidate_names": [], "count": 2}, "candidates": KNOWN_CANDIDATES, "job_description": ""}
    update = agent.compare_node(state)
    assert "Rahul Verma" in update["last_response"]
    assert "Amit Kulkarni" in update["last_response"]
    assert update["current_step"] == "compared_candidates"


def test_compare_node_needs_at_least_two_candidates():
    state = {"intent_params": {"candidate_names": [], "count": None}, "candidates": KNOWN_CANDIDATES[:1], "job_description": ""}
    update = agent.compare_node(state)
    assert "at least two" in update["last_response"]


def test_explain_node_with_two_named_candidates():
    state = {"intent_params": {"candidate_names": ["Rahul Verma", "Amit Kulkarni"]}, "candidates": KNOWN_CANDIDATES, "job_description": ""}
    update = agent.explain_node(state)
    assert "Rahul Verma" in update["last_response"]
    assert "84" in update["last_response"] and "72" in update["last_response"]


def test_explain_node_single_name_pairs_with_top_candidate():
    state = {"intent_params": {"candidate_names": ["Amit Kulkarni"]}, "candidates": KNOWN_CANDIDATES, "job_description": ""}
    update = agent.explain_node(state)
    assert "Rahul Verma" in update["last_response"] or "Amit Kulkarni" in update["last_response"]


def test_interview_node_defaults_to_top_candidate_when_no_name_given():
    state = {"intent_params": {"candidate_names": []}, "candidates": KNOWN_CANDIDATES, "job_description": ""}
    update = agent.interview_node(state)
    assert "Rahul Verma" in update["last_response"]


def test_chat_node_without_llm_key_uses_fallback_message():
    state = {"human_feedback": "What's your favorite color?", "messages": [], "shortlist": KNOWN_CANDIDATES}
    update = agent.chat_node(state)
    assert "not sure how to help" in update["last_response"].lower()


# ---------------------------------------------------------------------------
# Routing logic
# ---------------------------------------------------------------------------

def test_route_by_intent_approve_ends_the_graph():
    assert agent.route_by_intent({"intent": "approve", "iteration": 0}) == "approve"


def test_route_by_intent_refine_routes_to_apply_feedback():
    assert agent.route_by_intent({"intent": "refine", "iteration": 0}) == "refine"


def test_route_by_intent_refine_stops_at_max_iterations():
    assert agent.route_by_intent({"intent": "refine", "iteration": agent.MAX_REFINE_ITERATIONS}) == "approve"


def test_route_by_intent_compare_not_capped_by_iteration_limit():
    """Only 'refine' should be iteration-capped -- a user should still be
    able to ask follow-up questions after using up their refine budget."""
    assert agent.route_by_intent({"intent": "compare", "iteration": agent.MAX_REFINE_ITERATIONS}) == "compare"


def test_route_by_intent_unknown_intent_falls_back_to_chat():
    assert agent.route_by_intent({"intent": "something_unexpected", "iteration": 0}) == "chat"


def test_apply_feedback_node_appends_feedback_and_increments_iteration():
    state = {
        "job_description": "Base JD text", "human_feedback": "need Go experience",
        "intent_params": {"new_requirement": "need Go experience"}, "iteration": 1, "shortlist": [],
    }
    update = agent.apply_feedback_node(state)
    assert "need Go experience" in update["job_description"]
    assert update["iteration"] == 2
    assert update["previous_shortlist"] == []


# ---------------------------------------------------------------------------
# Graph structure
# ---------------------------------------------------------------------------

def test_build_graph_has_expected_nodes():
    graph = agent.build_graph()
    nodes = set(graph.get_graph().nodes.keys())
    expected = {
        "__start__", "parse_jd", "extract_requirements", "search_resumes",
        "rank_candidates", "generate_report", "human_feedback", "classify_intent",
        "apply_feedback", "compare", "explain", "interview_questions", "screen", "chat", "__end__",
    }
    assert nodes == expected


def test_interrupt_payload_handles_list_of_objects_with_value():
    class FakeInterrupt:
        def __init__(self, value):
            self.value = value

    result = {"__interrupt__": [FakeInterrupt({"report": "x"})]}
    assert agent._interrupt_payload(result) == {"report": "x"}


def test_interrupt_payload_handles_missing_interrupt():
    assert agent._interrupt_payload({}) is None


# ---------------------------------------------------------------------------
# End-to-end graph execution
# ---------------------------------------------------------------------------

def test_graph_runs_end_to_end_and_pauses_for_feedback():
    graph = agent.build_graph()
    config = {"configurable": {"thread_id": "test-e2e-pause"}}
    result = graph.invoke(agent.initial_state(SAMPLE_JD), config=config)

    payload = agent._interrupt_payload(result)
    assert payload is not None
    assert "report" in payload
    assert len(payload["shortlist"]) > 0
    assert "Rahul Verma" in payload["shortlist"]  # 6 years, matches all must-haves


def test_graph_completes_on_approval():
    graph = agent.build_graph()
    config = {"configurable": {"thread_id": "test-e2e-approve"}}
    result = graph.invoke(agent.initial_state(SAMPLE_JD), config=config)
    result = graph.invoke(Command(resume="approve"), config=config)
    assert agent._interrupt_payload(result) is None


def test_graph_refines_shortlist_on_feedback():
    """Requiring 'Kubernetes' should pull a Kubernetes-skilled candidate into
    the shortlist on the next round (regression test for the refine loop)."""
    graph = agent.build_graph()
    config = {"configurable": {"thread_id": "test-e2e-refine"}}
    result = graph.invoke(agent.initial_state(SAMPLE_JD), config=config)
    before = set(agent._interrupt_payload(result)["shortlist"])

    result = graph.invoke(Command(resume="require Kubernetes as a must-have skill"), config=config)
    after_payload = agent._interrupt_payload(result)
    assert after_payload is not None  # second round should pause again, not finish
    after = set(after_payload["shortlist"])

    assert before != after  # shortlist composition should shift with the new requirement


# ---------------------------------------------------------------------------
# Part B: end-to-end conversational flows (the brief's example queries)
# ---------------------------------------------------------------------------

def _start_conversation(thread_id: str):
    graph = agent.build_graph()
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke(agent.initial_state(SAMPLE_JD), config=config)
    return graph, config, result


def test_conversation_find_candidates_with_new_criteria():
    """'Find me candidates with React and 3+ years experience' -- example 1."""
    graph, config, result = _start_conversation("conv-find-candidates")
    result = graph.invoke(Command(resume="Find me candidates with React and 3+ years experience"), config=config)
    assert result["intent"] == "refine"
    payload = agent._interrupt_payload(result)
    # Refine re-runs generate_report -- the diff explanation lives in the
    # refreshed `report`, not `last_response` (which compare/explain/etc. use).
    assert "What changed with this refinement" in payload["report"]


def test_conversation_compare_top_3_side_by_side():
    """'Compare the top 3 matches side by side' -- example 2."""
    graph, config, result = _start_conversation("conv-compare-top3")
    result = graph.invoke(Command(resume="Compare the top 3 matches side by side"), config=config)
    assert result["intent"] == "compare"
    payload = agent._interrupt_payload(result)
    shortlist = payload["shortlist"]
    assert all(name in payload["last_response"] for name in shortlist[:3])


def test_conversation_why_did_x_rank_higher_than_y():
    """'Why did John rank higher than Jane?' -- example 3 (using dataset names)."""
    graph, config, result = _start_conversation("conv-explain-ranking")
    result = graph.invoke(Command(resume="Why did Rahul Verma rank higher than Amit Kulkarni?"), config=config)
    assert result["intent"] == "explain"
    payload = agent._interrupt_payload(result)
    assert "Rahul Verma" in payload["last_response"]
    assert "Amit Kulkarni" in payload["last_response"]


def test_conversation_multi_turn_stays_open_after_non_refine_questions():
    """A user should be able to ask several compare/explain/interview
    questions in a row without the conversation ending or the refine
    budget being consumed."""
    graph, config, result = _start_conversation("conv-multi-turn")

    result = graph.invoke(Command(resume="Compare the top 3 matches side by side"), config=config)
    assert agent._interrupt_payload(result) is not None
    assert result["iteration"] == 0

    result = graph.invoke(Command(resume="Why did Rahul Verma rank higher than Amit Kulkarni?"), config=config)
    assert agent._interrupt_payload(result) is not None
    assert result["iteration"] == 0

    result = graph.invoke(Command(resume="Generate interview questions for Rahul Verma"), config=config)
    payload = agent._interrupt_payload(result)
    assert payload is not None
    assert "Rahul Verma" in payload["last_response"]
    assert result["iteration"] == 0

    result = graph.invoke(Command(resume="approve"), config=config)
    assert agent._interrupt_payload(result) is None


def test_conversation_refine_report_explains_ranking_changes():
    """Iterative refinement (Part B requirement): after adjusting
    requirements mid-conversation, the agent explains what changed."""
    graph, config, result = _start_conversation("conv-refine-explains")
    result = graph.invoke(Command(resume="require Kubernetes as a must-have skill"), config=config)
    payload = agent._interrupt_payload(result)
    response = payload["report"]
    assert "What changed with this refinement" in response
    assert ("Newly shortlisted" in response or "Dropped from shortlist" in response or "points" in response)


# ---------------------------------------------------------------------------
# Part C: Round 1 -- initial screen
# ---------------------------------------------------------------------------

def test_round1_initial_screen_reports_pool_size_and_top_k():
    result = agent.round1_initial_screen(SAMPLE_JD, top_k=5)
    assert result["pool_size"] == 34  # full resumes/ dataset
    assert result["advanced"] == 5
    assert len(result["candidates"]) == 5


# ---------------------------------------------------------------------------
# Part C: Round 2 -- deep analysis / requirement assessment
# ---------------------------------------------------------------------------

def test_requirement_assessment_heuristic_yes_when_skill_and_years_match():
    assessment = agent._requirement_assessment_heuristic(
        "5+ years of Python experience", "Backend engineer skilled in Python and Django.", candidate_years=6
    )
    assert assessment["met"] == "yes"
    assert "6 years" in assessment["evidence"]


def test_requirement_assessment_heuristic_no_when_skill_missing():
    assessment = agent._requirement_assessment_heuristic(
        "Strong experience with Django or FastAPI", "Backend engineer skilled in Java and Spring.", candidate_years=6
    )
    assert assessment["met"] == "no"


def test_requirement_assessment_heuristic_partial_when_years_insufficient():
    assessment = agent._requirement_assessment_heuristic(
        "5+ years of Python experience", "Backend engineer skilled in Python.", candidate_years=2
    )
    assert assessment["met"] == "partial"


def test_deep_analyze_candidate_fills_in_experience_years():
    """Regression test: job_matcher's CandidateMatch dict doesn't carry
    experience_years -- deep_analyze_candidate must pull it from the full
    resume text, or years-based requirements wrongly read as 'unknown'."""
    round1 = agent.round1_initial_screen(SAMPLE_JD, top_k=1)
    candidate = round1["candidates"][0]  # Rahul Verma, 6 years, meets all must-haves
    requirements = agent.extract_requirements(SAMPLE_JD)
    analysis = agent.deep_analyze_candidate(candidate, requirements, SAMPLE_JD)

    years_assessment = next(a for a in analysis["requirement_assessments"] if "years" in a["requirement"].lower())
    assert years_assessment["met"] == "yes"
    assert "unknown" not in years_assessment["evidence"].lower()


def test_deep_analyze_candidate_produces_detailed_report_with_strengths_and_gaps():
    round1 = agent.round1_initial_screen(SAMPLE_JD, top_k=1)
    analysis = agent.deep_analyze_candidate(round1["candidates"][0], agent.extract_requirements(SAMPLE_JD), SAMPLE_JD)
    assert analysis["strengths"]
    assert "Detailed Match Report" in analysis["detailed_report"]
    assert analysis["candidate_name"] == "Rahul Verma"


def test_tag_must_have_coverage_computes_ratio():
    requirements = {"must_have": ["Requirement A", "Requirement B"], "nice_to_have": ["Requirement C"]}
    analysis = {
        "requirement_assessments": [
            {"requirement": "Requirement A", "met": "yes"},
            {"requirement": "Requirement B", "met": "no"},
            {"requirement": "Requirement C", "met": "no"},
        ]
    }
    tagged = agent._tag_must_have_coverage(analysis, requirements)
    assert tagged["must_have_total"] == 2
    assert tagged["must_have_met"] == 1


def test_tag_must_have_coverage_falls_back_when_requirement_text_mismatches():
    """If assessment strings don't verbatim-match the must_have list (e.g. an
    LLM paraphrased them), fall back to counting every assessment rather
    than silently treating must_have_total as 0 (which would read as 100%
    coverage and wrongly earn top-tier eligibility)."""
    requirements = {"must_have": ["Exact wording the JD used"], "nice_to_have": []}
    analysis = {"requirement_assessments": [{"requirement": "A paraphrased version", "met": "no"}]}
    tagged = agent._tag_must_have_coverage(analysis, requirements)
    assert tagged["must_have_total"] == 1
    assert tagged["must_have_met"] == 0


# ---------------------------------------------------------------------------
# Part C: Round 3 -- hire/no-hire recommendation tiers
# ---------------------------------------------------------------------------

def test_recommendation_tier_strong_hire_needs_zero_gaps():
    assert agent._recommendation_tier(match_score=85, must_have_met=3, must_have_total=3, gap_count=0) == "Strong Hire"


def test_recommendation_tier_hire_when_all_must_haves_met_with_minor_gaps():
    """All must-haves met but a couple of nice-to-have gaps -- still a
    'Hire', not penalized down to 'Borderline' (regression test for the
    original tier design that weighted all gaps equally)."""
    assert agent._recommendation_tier(match_score=84, must_have_met=3, must_have_total=3, gap_count=2) == "Hire"


def test_recommendation_tier_borderline_when_some_must_haves_missing():
    assert agent._recommendation_tier(match_score=72, must_have_met=2, must_have_total=3, gap_count=2) == "Borderline"


def test_recommendation_tier_no_hire_when_most_must_haves_missing():
    assert agent._recommendation_tier(match_score=41, must_have_met=1, must_have_total=4, gap_count=4) == "No Hire"


def test_recommendation_tier_no_must_have_requirements_falls_back_to_score():
    assert agent._recommendation_tier(match_score=90, must_have_met=0, must_have_total=0, gap_count=0) == "Strong Hire"


def test_generate_final_recommendation_borderline_gets_improvement_suggestions():
    analysis = {
        "candidate_name": "Amit Kulkarni", "resume_path": "resumes/resume_amit_kulkarni.docx",
        "match_score": 72, "strengths": ["Python"], "gaps": ["Django or FastAPI"],
        "must_have_met": 2, "must_have_total": 3,
    }
    rec = agent.generate_final_recommendation(analysis, SAMPLE_JD)
    assert rec["recommendation"] == "Borderline"
    assert len(rec["improvement_suggestions"]) > 0


def test_generate_final_recommendation_hire_has_no_improvement_suggestions():
    analysis = {
        "candidate_name": "Rahul Verma", "resume_path": "resumes/resume_rahul_verma.txt",
        "match_score": 84, "strengths": ["Python", "Django"], "gaps": ["Kubernetes"],
        "must_have_met": 3, "must_have_total": 3,
    }
    rec = agent.generate_final_recommendation(analysis, SAMPLE_JD)
    assert rec["recommendation"] == "Hire"
    assert rec["improvement_suggestions"] == []


# ---------------------------------------------------------------------------
# Part C: full multi-round screening pipeline
# ---------------------------------------------------------------------------

def test_run_multi_round_screening_end_to_end():
    result = agent.run_multi_round_screening(SAMPLE_JD, top_k=5)
    assert result["round1_initial_screen"]["pool_size"] == 34
    assert result["round1_initial_screen"]["advanced_to_round2"] == 5
    assert len(result["round2_deep_analysis"]) == 5
    assert len(result["round3_recommendations"]) == 5

    by_name = {r["candidate_name"]: r for r in result["round3_recommendations"]}
    assert by_name["Rahul Verma"]["recommendation"] in ("Strong Hire", "Hire")


def test_run_multi_round_screening_reuses_provided_candidates():
    """Passing `candidates` should skip a fresh round-1 search and screen
    exactly that pool instead."""
    round1 = agent.round1_initial_screen(SAMPLE_JD, top_k=3)
    result = agent.run_multi_round_screening(SAMPLE_JD, candidates=round1["candidates"], top_k=10)
    assert result["round1_initial_screen"]["advanced_to_round2"] == 3  # capped by the provided list, not top_k


def test_format_screening_summary_mentions_pool_and_tiers():
    result = agent.run_multi_round_screening(SAMPLE_JD, top_k=3)
    summary = agent._format_screening_summary(result)
    assert "Multi-Round Screening Complete" in summary
    assert "34 resumes screened" in summary


# ---------------------------------------------------------------------------
# Part C: conversational 'screen' intent
# ---------------------------------------------------------------------------

def test_classify_intent_screen():
    result = agent.classify_intent("Run a deep screen and give me hire recommendations", {"candidates": []})
    assert result["intent"] == "screen"


def test_screen_node_populates_screening_result():
    round1 = agent.round1_initial_screen(SAMPLE_JD, top_k=3)
    state = {
        "job_description": SAMPLE_JD, "requirements": agent.extract_requirements(SAMPLE_JD),
        "candidates": round1["candidates"],
    }
    update = agent.screen_node(state)
    assert "Multi-Round Screening Complete" in update["last_response"]
    assert update["screening_result"]["round1_initial_screen"]["advanced_to_round2"] == 3
    assert update["current_step"] == "completed_multi_round_screening"


def test_conversation_screen_intent_end_to_end():
    """'Run a deep screen and give me hire recommendations' -- Part C,
    reachable directly from the conversational interface built in Part B."""
    graph, config, result = _start_conversation("conv-screen")
    result = graph.invoke(Command(resume="Run a deep screen and give me hire recommendations"), config=config)
    assert result["intent"] == "screen"
    payload = agent._interrupt_payload(result)
    assert payload is not None  # loops back to human_feedback, doesn't end the conversation
    assert "Multi-Round Screening Complete" in payload["last_response"]
    assert any(tier in payload["last_response"] for tier in agent.RECOMMENDATION_TIERS)
