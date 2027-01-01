# Agentic Profile Matching

A LangGraph-based agent that screens candidate resumes against a job
description end-to-end: parses the JD, extracts requirements, searches a
resume vector index, ranks candidates, generates a shortlist report, and
pauses for human review before finishing (or looping back to refine).

- **Part A** (`matching_agent.py`) — agent architecture: state, graph, tools. ✅ Done.
- **Part B** (`matching_agent.py`) — conversational interface + iterative refinement. ✅ Done.
- **Part C** (`matching_agent.py`) — multi-round screening + explainability. ✅ Done.

## Project Structure

```
.
├── matching_agent.py             # Part A: AgentState, tools, LangGraph workflow, CLI
├── fs_tools.py                   # File-system tools (reused from Milestone 1)
├── resume_rag.py                 # Chunking, embeddings, ChromaDB index (reused from Milestone 2)
├── job_matcher.py                # Semantic+hybrid search, scoring (reused from Milestone 2)
├── requirements.txt
├── .env.example                  # copy to .env and add your free Groq API key
├── resumes/                      # 34 sample resumes (.txt/.pdf/.docx)
├── job_descriptions/             # 7 sample job descriptions (.txt)
├── chroma_db/                    # persisted vector index (generated, gitignored)
├── docs/
│   ├── state_graph.mmd           # Mermaid source for the state machine diagram
│   └── state_graph.png           # Rendered diagram
├── scripts/
│   ├── generate_dataset.py       # generates the 34 resumes + 7 job descriptions
│   └── generate_diagram.py       # renders the state machine diagram
└── tests/
    └── test_matching_agent.py
```

## Setup

1. Create and activate a virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate      # Windows: .venv\Scripts\activate
   ```
2. Install dependencies (includes `sentence-transformers` + `langgraph`/`langchain` — this can take a few minutes):
   ```bash
   pip install -r requirements.txt
   ```
3. Environment variables:
   ```bash
   cp .env.example .env
   ```
   Add a free `GROQ_API_KEY` from https://console.groq.com/keys. Every
   LLM-touching function (freeform requirement parsing, candidate
   comparison, interview questions, the report's executive summary)
   **degrades gracefully to a rule-based fallback** if this isn't set —
   the agent still runs end-to-end without it, just with less natural-
   language polish.
4. Generate the dataset and build the vector index (both are already
   generated in this repo, but to regenerate from scratch):
   ```bash
   python scripts/generate_dataset.py
   python resume_rag.py
   ```

## Part A: Agent Architecture

### 1. Agent State Design (`AgentState`)

```python
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]  # conversation history
    job_description: str                     # current JD text (mutates on refine)
    requirements: Requirements                # must_have / nice_to_have / min_years / critical_skills
    candidates: list[CandidateMatch]          # all ranked candidates from the last search
    shortlist: list[CandidateMatch]           # top-N carried into the report
    previous_shortlist: list[CandidateMatch]  # shortlist before the most recent refine (for change explanations)
    report: str                               # generated Markdown report
    current_step: str                         # last node that ran (for debugging/observability)
    human_feedback: Optional[str]             # latest reviewer/user message
    intent: Optional[str]                     # last classified conversational intent (Part B)
    intent_params: dict                       # extracted params: candidate_names, new_requirement, count
    last_response: str                        # agent's latest conversational reply (compare/explain/etc.)
    iteration: int                            # refine-loop counter (capped at MAX_REFINE_ITERATIONS)
```

- **Conversation history** — `messages` uses LangGraph's `add_messages` reducer, so every `HumanMessage`/`AIMessage` (the JD, each feedback round, the generated report) accumulates across turns instead of being overwritten.
- **Job requirements understanding** — `requirements`, produced by the `extract_requirements` tool and re-derived after every refine round.
- **Candidate shortlist and reasoning** — `candidates` (full ranked list) and `shortlist` (top 5), each carrying `match_score`, `matched_skills`, `relevant_excerpts`, and a `reasoning` string per candidate (from Milestone 2's `job_matcher.py`).

### 2. Workflow (Graph Structure)

```
START → parse_jd → extract_requirements → search_resumes →
rank_candidates → generate_report → human_feedback → classify_intent
                                                          ├─ (approve)             → END
                                                          ├─ (refine)              → apply_feedback → extract_requirements  [loop]
                                                          ├─ (compare)             → compare             → human_feedback  [loop]
                                                          ├─ (explain)             → explain             → human_feedback  [loop]
                                                          ├─ (interview_questions) → interview_questions → human_feedback  [loop]
                                                          ├─ (screen)              → screen              → human_feedback  [loop]
                                                          └─ (chat)                → chat                → human_feedback  [loop]
```

![State machine diagram](docs/state_graph.png)

(Mermaid source also available at `docs/state_graph.mmd` — paste into https://mermaid.live if you want to edit it.)

Built with LangGraph's `StateGraph`, compiled with an `InMemorySaver`
checkpointer. The **Human Feedback Loop** uses LangGraph's `interrupt()` /
`Command(resume=...)` primitive: `human_feedback_node` pauses the graph and
surfaces the report (or the latest reply, on follow-up turns); the caller
resumes with a free-text message. `classify_intent_node` (Part B) then
routes that message to the right node — see below.

A `MAX_REFINE_ITERATIONS` guard (default 3) caps only the **refine** path,
forcing it to a close if the reviewer never explicitly approves; asking
follow-up questions (compare/explain/interview_questions/chat) is
unlimited and doesn't consume that budget.

### 3. Tools Available to the Agent

All tools are plain, independently callable/testable Python functions, each
also exposed as a `@tool`-decorated LangChain tool (`matching_agent.ALL_TOOLS`).

| Tool | Source | Purpose |
|---|---|---|
| `read_file` / `list_files` / `write_file` / `search_in_file` | Milestone 1 (`fs_tools.py`) | Load and inspect resume files |
| `rag_search_resumes` | Milestone 2 (`job_matcher.match_resumes`) | Semantic + hybrid search over the resume vector index |
| `extract_requirements(jd)` | New | Parses must-have vs nice-to-have (structured section parsing, with an LLM fallback for freeform JDs) |
| `compare_candidates(candidate_ids)` | New | Head-to-head comparison of 2+ candidates (profiles always; LLM narrative comparison if a JD is given and `GROQ_API_KEY` is set) |
| `generate_interview_questions(candidate_id)` | New | LLM-generated targeted screening questions, with a skills-based rule fallback |
| `run_multi_round_screening(jd)` | New (Part C) | Initial screen → deep analysis → hire/no-hire recommendations (see below) |

## Part B: Interactive Features

### 1. Conversational Interface

Every message sent to `human_feedback` is classified by `classify_intent()`
into one of six intents, then routed to a dedicated node. Classification
uses the LLM when `GROQ_API_KEY` is set; otherwise a keyword-heuristic
fallback still resolves all three of the brief's example queries (verified
in `tests/test_matching_agent.py`, `Test*conversation*` tests):

| Example query (from the brief) | Intent | Node |
|---|---|---|
| *"Find me candidates with React and 3+ years experience"* | `refine` | `apply_feedback` → re-runs the pipeline |
| *"Compare the top 3 matches side by side"* | `compare` | `compare` — named candidates if mentioned, else top-N by score |
| *"Why did John rank higher than Jane?"* | `explain` | `explain` — resolves both names, diffs their scores/skills/reasoning |
| *"Generate interview questions for Rahul"* | `interview_questions` | `interview_questions` |
| anything else | `chat` | `chat` — general, LLM-answered, grounded in the current shortlist |
| *"approve" / "looks good" / "done"* | `approve` | → `END` |

Candidate names are resolved against the **current ranked list** (case-
insensitive, partial match on first or full name) — no hardcoded IDs.

### 2. Iterative Refinement

- **Adjust requirements mid-conversation** — a `refine` message (e.g.
  `"require Kubernetes as a must-have skill"`) is folded into the running
  job-description text by `apply_feedback_node`, which loops back through
  `extract_requirements → search_resumes → rank_candidates → generate_report`
  — a genuine re-run against the Milestone 2 vector index, not a cosmetic
  re-sort.
- **Agent re-ranks based on new criteria** — verified with a regression
  test (`test_graph_refines_shortlist_on_feedback`): requiring "Kubernetes"
  measurably changes shortlist composition and scores.
- **Explains changes in rankings** — before looping back, the current
  shortlist is snapshotted to `previous_shortlist`; the freshly generated
  report leads with `_diff_shortlist_explanation()`, listing who entered/
  left the shortlist and each candidate's score delta. This needs no LLM
  (`match_score`/`matched_skills` are already computed by `job_matcher.py`),
  so it's always available.

## Part C: Advanced Capabilities

### 1. Multi-Round Screening

`run_multi_round_screening()` implements the brief's three explicit rounds
as separate, independently testable functions:

| Round | Function | What it does |
|---|---|---|
| **Round 1 — initial screen** | `round1_initial_screen()` | The existing semantic + hybrid search (`job_matcher.match_resumes`) over the *entire* resume pool (`resumes/` — 34 in this dataset; the brief's "100" is a pool-size example, the pipeline scales to whatever's indexed). Reports `{pool_size, advanced}` alongside the top-K, e.g. "top 10 from 34 resumes". |
| **Round 2 — deep analysis** | `round2_deep_analysis()` / `deep_analyze_candidate()` | Each round-1 candidate's **full resume text** (not retrieval chunks) is assessed requirement-by-requirement — met `yes` / `partial` / `no`, each with an evidence note. This is also the "detailed match report" the Explainability section asks for (see §2). |
| **Round 3 — final recommendation** | `round3_final_recommendations()` / `generate_final_recommendation()` | A deterministic hire-tier decision — `Strong Hire` / `Hire` / `Borderline` / `No Hire` — grounded in round 2's findings (see the tier logic below), with improvement suggestions for `Borderline` candidates. |

Reachable three ways:
- **Conversationally**: ask the agent, e.g. `"Run a deep screen and give me hire recommendations"` (classified as the `screen` intent — see Part B) — reuses the conversation's *already-ranked* candidates rather than re-querying, so it screens exactly the pool the discussion has converged on.
- **Directly**: `python matching_agent.py <jd> --deep-screen` prints the full structured JSON report and exits (no conversation).
- **Programmatically**: `run_multi_round_screening(job_description)` from Python (e.g. a notebook).

**Tier logic** (`_recommendation_tier`) deliberately weighs must-have gaps far more than nice-to-have gaps — an earlier version scored all gaps equally and wrongly rated a candidate meeting *every* must-have as "Borderline" over two minor nice-to-have gaps (regression-tested in `test_recommendation_tier_hire_when_all_must_haves_met_with_minor_gaps`):

```
must_have_ratio = must_have_met / must_have_total
< 50% of must-haves met            -> No Hire
50-99% of must-haves met           -> Borderline (if score >= 40, else No Hire)
100% of must-haves met, score >=80, zero gaps at all -> Strong Hire
100% of must-haves met, score >=65 -> Hire
100% of must-haves met, otherwise  -> Borderline
```

### 2. Explainability

- **Detailed match reports** — `deep_analyze_candidate()`'s `detailed_report` (Round 2): a per-requirement ✅/⚠️/❌ breakdown with evidence, plus a strengths/gaps summary. Available for every candidate that reaches round 2, LLM-enhanced when `GROQ_API_KEY` is set, otherwise a fully deterministic regex/skill-vocabulary assessment (`_requirement_assessment_heuristic`) — same reliability guarantee as the rest of this project.
- **Strengths and gaps per candidate** — explicit `strengths` / `gaps` lists on every Round 2 analysis (requirements assessed `yes` vs `partial`/`no`), independent of the LLM.
- **Improvement suggestions for borderline candidates** — Round 3 generates 2-4 concrete, actionable suggestions *specifically* for the `Borderline` tier (LLM-written when available, else derived directly from the gap list) — `Strong Hire`/`Hire`/`No Hire` candidates don't get this (matching the brief's exact wording).

Example (`--deep-screen`, no `GROQ_API_KEY`, rule-based throughout):

```json
{
  "candidate_name": "Amit Kulkarni",
  "match_score": 72,
  "recommendation": "Borderline",
  "justification": "Amit Kulkarni: Borderline (score 72/100). Strengths: 5+ years of Python experience, Experience with PostgreSQL and REST API design, Experience with Kubernetes and microservices architecture. Gaps: Strong experience with Django or FastAPI, Familiarity with Redis caching and Kafka event streaming.",
  "improvement_suggestions": [
    "Would strengthen candidacy with demonstrated experience in: Strong experience with Django or FastAPI",
    "Would strengthen candidacy with demonstrated experience in: Familiarity with Redis caching and Kafka event streaming"
  ]
}
```

## Running the Agent

```bash
python matching_agent.py job_descriptions/senior_python_backend_developer.txt
```

This runs the graph up to `human_feedback`, prints the shortlist report,
then prompts for a message in the terminal. Example session:

```
> Compare the top 3 matches side by side
Comparison:
- Rahul Verma: score 84/100, matched skills: AWS, Django, Docker, FastAPI, PostgreSQL, Python, Redis
- Amit Kulkarni: score 72/100, matched skills: Django, Kafka, Kubernetes, Microservices, PostgreSQL, Python
- Nikhil Chandra: score 47/100, matched skills: Kafka, Python

> Why did Rahul rank higher than Amit?
Rahul Verma scored 84/100 vs Amit Kulkarni's 72/100 (12-point difference). Rahul Verma
additionally matched: AWS, Docker, FastAPI, Redis. ...

> require Kubernetes as a must-have skill
**What changed with this refinement:**
- Newly shortlisted: Harish Nambiar
- Dropped from shortlist: Manish Agarwal
...

> approve
--- Workflow complete ---
```

```bash
python matching_agent.py job_descriptions/blockchain_web3_developer.txt --auto-approve
```

`--auto-approve` skips the interactive prompt (approves immediately) —
useful for scripted/CI runs.

```bash
python matching_agent.py job_descriptions/senior_python_backend_developer.txt --deep-screen --top-k 10
```

`--deep-screen` bypasses the conversation entirely and prints the full
Part C multi-round screening report (Round 1/2/3) as JSON — the most
direct way to see/demo/grade that deliverable in isolation. `--top-k`
controls how many candidates advance from Round 1 (default 10, per the
brief).

## State Machine Diagram

Regenerate after any graph changes:

```bash
python scripts/generate_diagram.py
```

Writes `docs/state_graph.mmd` (always) and `docs/state_graph.png`
(best-effort — needs internet access to the mermaid.ink rendering service;
the `.mmd` file works offline regardless).

## Running Tests

```bash
pytest -v
```

67 tests covering: requirement extraction (structured + LLM-fallback path),
candidate comparison (valid/missing files), interview-question generation
(LLM-fallback path), report building, intent classification (all seven
intents, heuristic fallback, known-name resolution), candidate-resolution
helpers, the ranking-change diff explanation, each conversational node
(compare/explain/interview_questions/screen/chat), routing logic
(including that only `refine` is iteration-capped), graph structure, the
`__interrupt__` payload helper, end-to-end graph runs — including a
regression test proving the refine loop actually changes the shortlist,
dedicated end-to-end tests for all three example conversation flows from
the brief plus a 4-question multi-turn conversation — and Part C: the
per-requirement heuristic assessor (yes/partial/no), a regression test for
a bug where `experience_years` silently read as "unknown" during Round 2,
must-have-coverage tagging, all four recommendation tiers (including a
regression test for a bug where minor nice-to-have gaps wrongly capped an
all-must-haves-met candidate at "Borderline"), improvement suggestions
scoped to `Borderline` only, the full Round 1→2→3 pipeline end-to-end
against the real 34-resume dataset, and the conversational `screen` intent.
