"""Specialist agent nodes and Supervisor router for the LangGraph Swarm."""

from __future__ import annotations

import os
import re
from typing import Any, Dict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from src.state import SwarmState
from src.tools import KNOWLEDGE_BASE, execute_and_verify_python, search_mlops_knowledge_base

# Heterogeneous local models (Slide 10: Specialist Swarm pattern)
GENERAL_MODEL = os.getenv("SWARM_GENERAL_MODEL", "gemma3:4b")
CODER_MODEL = os.getenv("SWARM_CODER_MODEL", "qwen2.5-coder:1.5b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")

MAX_CODE_ATTEMPTS = 3
MAX_REVISIONS = 2


def get_general_llm(temperature: float = 0.2) -> ChatOllama:
    """Return the reasoning, research, writing, and editorial critique LLM."""
    return ChatOllama(
        model=GENERAL_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=temperature,
    )


def get_coder_llm(temperature: float = 0.1) -> ChatOllama:
    """Return the specialized code-generation LLM."""
    return ChatOllama(
        model=CODER_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=temperature,
    )


def extract_python_code(text: str) -> str:
    """Extract Python source code from Markdown fenced blocks."""
    pattern = r"```python\s*(.*?)\s*```|```\s*(.*?)\s*```"
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return (match.group(1) or match.group(2) or "").strip()
    return text.strip()


def supervisor_node(state: SwarmState) -> Dict[str, Any]:
    """Central Supervisor/Router node coordinating all specialist agents.

    Inspects current SwarmState, determines the optimal next specialist (or FINISH),
    and uses the Supervisor LLM to articulate a brief project-management rationale.
    """
    messages = state.get("messages", [])
    last_msg = messages[-1] if messages else None
    last_sender = getattr(last_msg, "name", None)

    updates: Dict[str, Any] = {}

    # Detect new user turn vs. ongoing swarm execution
    if isinstance(last_msg, HumanMessage):
        user_text = str(last_msg.content).strip()
        already_completed = (
            bool(state.get("draft")) and state.get("review_status") == "approved"
        )
        is_new_topic = user_text.upper().startswith("NEW_TOPIC:")

        if already_completed and not is_new_topic:
            # Multi-turn follow-up leveraging Checkpointer memory!
            target = "Writer"
            updates["mode"] = "followup"
            reason_hint = (
                "Existing approved report found in Checkpointer memory; routing follow-up "
                "question directly to Writer using persisted state."
            )
        else:
            clean_topic = (
                user_text.split(":", 1)[1].strip() if is_new_topic else user_text
            )
            target = "Researcher"
            updates.update(
                {
                    "topic": clean_topic,
                    "mode": "report",
                    "research_notes": "",
                    "kb_sources": [],
                    "code_snippet": "",
                    "code_output": "",
                    "code_verified": False,
                    "code_attempts": 0,
                    "draft": "",
                    "revision_count": 0,
                    "review_status": "pending",
                    "review_feedback": "",
                }
            )
            reason_hint = "New technical topic received; dispatching Researcher to gather domain facts."

    elif state.get("mode") == "followup" and last_sender == "Writer":
        target = "FINISH"
        reason_hint = "Follow-up response synthesized from persisted Checkpointer memory; finishing turn."

    elif not state.get("research_notes"):
        target = "Researcher"
        reason_hint = "Research notes missing; routing to Researcher."

    elif not state.get("code_verified") and state.get("code_attempts", 0) < MAX_CODE_ATTEMPTS:
        target = "Code_Specialist"
        attempt = state.get("code_attempts", 0) + 1
        if attempt == 1:
            reason_hint = "Research complete; dispatching Code_Specialist (qwen2.5-coder:1.5b) to build and verify a Python benchmark."
        else:
            reason_hint = f"Previous code attempt failed verification; looping back to Code_Specialist (attempt {attempt}/{MAX_CODE_ATTEMPTS})."

    elif not state.get("draft"):
        target = "Writer"
        reason_hint = "Research and verified Python benchmark ready; routing to Writer for Draft v1."

    elif last_sender == "Writer":
        target = "Editor_Reviewer"
        reason_hint = f"Writer completed Draft v{state.get('revision_count', 1)}; routing to Editor_Reviewer for quality gate inspection."

    elif state.get("review_status") == "revision_needed":
        if state.get("revision_count", 0) <= MAX_REVISIONS:
            target = "Writer"
            reason_hint = (
                f"Editor_Reviewer requested revisions (Draft v{state.get('revision_count', 1)}); "
                "looping back to Writer with editorial feedback."
            )
        else:
            target = "FINISH"
            reason_hint = "Maximum revision budget reached; finalizing report."

    else:
        target = "FINISH"
        reason_hint = "Editor_Reviewer approved the technical report; workflow complete."

    # Ask Supervisor LLM for a concise 1-sentence project-manager log note
    llm = get_general_llm(temperature=0.0)
    sup_prompt = (
        "You are the Supervisor Agent orchestrating a Specialist Swarm "
        "(Researcher, Code_Specialist, Writer, Editor_Reviewer).\n"
        f"Current Topic: {updates.get('topic') or state.get('topic', 'N/A')}\n"
        f"Selected Next Step: {target}\n"
        f"Context: {reason_hint}\n"
        "Write ONE concise sentence (max 28 words) announcing your routing decision as Supervisor."
    )
    try:
        sup_resp = llm.invoke([SystemMessage(content=sup_prompt)])
        rationale = str(sup_resp.content).strip().replace("\n", " ")
    except Exception:
        rationale = reason_hint

    updates["next_step"] = target
    updates["supervisor_rationale"] = rationale
    updates["messages"] = [
        AIMessage(
            content=f"[Route -> {target}] {rationale}",
            name="Supervisor",
        )
    ]
    return updates


def researcher_node(state: SwarmState) -> Dict[str, Any]:
    """Researcher specialist: queries local MLOps KB tool and synthesizes key findings."""
    topic = state.get("topic", "Multi-Agent Systems in LangGraph")

    # 1. Invoke domain tool to retrieve grounded reference facts
    kb_raw = search_mlops_knowledge_base.invoke({"query": topic})
    matched_titles = [
        str(entry["title"])
        for entry in KNOWLEDGE_BASE
        if f"[{entry['id']}]" in kb_raw
    ]

    # 2. Synthesize structured research brief with gemma3:4b
    llm = get_general_llm(temperature=0.2)
    prompt = f"""You are the Senior MLOps Researcher in a Specialist Swarm.
Topic: "{topic}"

Retrieved Knowledge-Base Evidence:
{kb_raw}

Synthesize concise, high-signal research notes in 4 bullet points covering:
1. Core architectural motivation (why specialist swarms outperform monolithic agents).
2. Role of Supervisor routing & cyclic conditional edges in LangGraph.
3. Persistence & fault tolerance via Checkpointers (MemorySaver / SqliteSaver).
4. Quantitative & operational MLOps guardrails (latency savings, bounded retries, execution verification).
Keep total length under 220 words. Output bullet points only."""

    response = llm.invoke([SystemMessage(content=prompt)])
    notes = str(response.content).strip()

    return {
        "research_notes": notes,
        "kb_sources": matched_titles,
        "messages": [
            AIMessage(
                content=(
                    f"Retrieved {len(matched_titles)} KB sources ({', '.join(matched_titles)}) "
                    f"and synthesized research notes:\n{notes}"
                ),
                name="Researcher",
            )
        ],
    }


def code_specialist_node(state: SwarmState) -> Dict[str, Any]:
    """Code_Specialist agent (qwen2.5-coder:1.5b): writes & verifies a Python simulation."""
    topic = state.get("topic", "Multi-Agent Specialist Swarms")
    attempts = state.get("code_attempts", 0) + 1
    prev_output = state.get("code_output", "")
    prev_code = state.get("code_snippet", "")

    llm_coder = get_coder_llm(temperature=0.1)

    if attempts > 1 and "EXECUTION_ERROR" in prev_output:
        prompt = f"""You are a Python Code Specialist fixing a script that failed verification.
Topic: {topic}

Previous Python code:
```python
{prev_code}
```

Verification error:
{prev_output}

Fix the bug and output ONLY valid Python 3 code inside ```python ... ``` backticks.
Rules:
- Use ONLY Python standard library modules (e.g., dataclasses, statistics, math). Do NOT import langgraph or third-party packages.
- Do NOT use input(), network calls, or subprocess.
- Include an `if __name__ == "__main__":` block that prints clear numeric comparison metrics."""
    else:
        prompt = f"""You are a Python Code Specialist supporting an engineering report on: "{topic}".
Write a clean, self-contained Python 3 simulation comparing:
1. A Monolithic Single-Agent pipeline (one large 70B model handling research, coding, and review sequentially, e.g., higher latency/cost per token).
2. A Heterogeneous Specialist Swarm (Supervisor + 4B Researcher/Writer + 1.5B Coder specialist with targeted token budgets and 1 revision loop).

Rules:
- Use ONLY Python standard library modules (e.g., dataclasses). Do NOT import external packages.
- Do NOT use input(), file I/O, os.system, or subprocess.
- Compute and print total latency (seconds), estimated relative token cost, and quality verification score for both architectures inside `if __name__ == "__main__":`.
- Keep the script concise (25-45 lines).
- Output ONLY the Python code inside ```python ... ``` backticks."""

    response = llm_coder.invoke([SystemMessage(content=prompt)])
    code = extract_python_code(str(response.content))

    # Verify generated Python code using our sandboxed subprocess execution tool
    exec_result = execute_and_verify_python.invoke({"code": code})
    verified = exec_result.startswith("EXECUTION_SUCCESS:")

    status_tag = "VERIFIED" if verified else f"FAILED (Attempt {attempts})"
    return {
        "code_snippet": code,
        "code_output": exec_result,
        "code_verified": verified,
        "code_attempts": attempts,
        "messages": [
            AIMessage(
                content=(
                    f"[Code_Specialist ({CODER_MODEL}) - {status_tag}]\n"
                    f"```python\n{code}\n```\n"
                    f"Tool Verification Result:\n{exec_result}"
                ),
                name="Code_Specialist",
            )
        ],
    }


def writer_node(state: SwarmState) -> Dict[str, Any]:
    """Technical Writer agent: drafts/revises report or answers follow-up from memory."""
    llm = get_general_llm(temperature=0.25)

    # Multi-turn Checkpointer Memory mode: answer follow-up using persisted state!
    if state.get("mode") == "followup":
        latest_user_question = ""
        for msg in reversed(state.get("messages", [])):
            if isinstance(msg, HumanMessage):
                latest_user_question = str(msg.content)
                break

        prompt = f"""You are the Technical Writer answering a follow-up question using the swarm's persisted Checkpointer memory.

Persisted Topic: {state.get('topic')}
Persisted KB Sources: {', '.join(state.get('kb_sources', []))}
Persisted Code Execution Output:
{state.get('code_output')}

Approved Technical Report in Memory:
{state.get('draft')}

User Follow-Up Question:
"{latest_user_question}"

Answer concisely and accurately, explicitly referencing the metrics and architectural points already stored in memory."""
        response = llm.invoke([SystemMessage(content=prompt)])
        answer = str(response.content).strip()
        return {
            "messages": [
                AIMessage(
                    content=f"[Memory-Grounded Follow-Up Answer]\n{answer}",
                    name="Writer",
                )
            ]
        }

    # Standard report drafting / revision flow
    topic = state.get("topic", "Multi-Agent Specialist Swarms")
    notes = state.get("research_notes", "")
    code = state.get("code_snippet", "")
    code_out = state.get("code_output", "").replace("EXECUTION_SUCCESS:\n", "").strip()
    feedback = state.get("review_feedback", "")
    next_rev = state.get("revision_count", 0) + 1

    if next_rev == 1 or not feedback:
        prompt = f"""You are the Lead Technical Writer in a Specialist Swarm.
Write Draft v1 of a concise technical engineering briefing on: "{topic}".

Researcher Findings:
{notes}

Verified Python Simulation (by Code_Specialist):
```python
{code}
```

Verified Execution Output:
{code_out}

Structure Draft v1 with these sections:
# {topic}
## Executive Summary
## Key Architectural Insights
## Verified Benchmark Simulation
(Embed the exact ```python code block and summarize the execution output.)

Keep prose sharp, technical, and grounded in the research notes and execution output."""
    else:
        prev_draft = state.get("draft", "")
        prompt = f"""You are the Lead Technical Writer revising Draft v{next_rev - 1} into Draft v{next_rev}.

Topic: "{topic}"
Previous Draft:
{prev_draft}

Editor_Reviewer Critique & Required Additions:
{feedback}

Verified Python Code (MUST remain included verbatim in a ```python fenced block):
```python
{code}
```

Verified Execution Output (MUST be cited):
{code_out}

Produce the complete revised Markdown report (Draft v{next_rev}) incorporating ALL Editor feedback, including:
1. Executive Summary & Architectural Insights
2. A Markdown Comparison Table (`| Dimension | Monolithic Single Agent | LangGraph Specialist Swarm |`)
3. Verified Benchmark Simulation (with the ```python code block and execution output block)
4. `## Production MLOps Deployment Checklist` (with `- [x]` / `- [ ]` actionable engineering items covering Checkpointers, bounded conditional loops, and tool sandboxing).
Start directly with the `# ` Markdown title without conversational preamble."""

    response = llm.invoke([SystemMessage(content=prompt)])
    draft_text = str(response.content).strip()
    if "\n# " in draft_text and not draft_text.startswith("# "):
        draft_text = draft_text[draft_text.index("\n# ") + 1 :].strip()

    # Safeguard: ensure verified code block is never accidentally omitted during LLM rewrite
    if code and "```python" not in draft_text:
        draft_text += (
            f"\n\n## Verified Benchmark Simulation\n```python\n{code}\n```\n\n"
            f"**Execution Output:**\n```text\n{code_out}\n```"
        )

    return {
        "draft": draft_text,
        "revision_count": next_rev,
        "messages": [
            AIMessage(
                content=f"[Writer - Draft v{next_rev} ({len(draft_text)} chars)]\n{draft_text}",
                name="Writer",
            )
        ],
    }


def reviewer_node(state: SwarmState) -> Dict[str, Any]:
    """Editor_Reviewer specialist: enforces publication rubric + LLM quality review."""
    draft = state.get("draft", "")
    rev_num = state.get("revision_count", 1)
    code_verified = state.get("code_verified", False)

    # 1. Deterministic publication rubric checks
    missing_items = []
    if "```python" not in draft:
        missing_items.append("Embed the verified Python benchmark inside a ```python code block.")
    if not code_verified:
        missing_items.append("Ensure the embedded Python code passes execution verification.")

    has_markdown_table = bool(re.search(r"\|.*\|.*\|\s*\n\s*\|[-:\s|]+\|", draft))
    if not has_markdown_table:
        missing_items.append(
            "Add a structured Markdown comparison table contrasting a Monolithic Single Agent against a LangGraph Specialist Swarm."
        )

    has_checklist = (
        "checklist" in draft.lower()
        or "- [ ]" in draft
        or "- [x]" in draft.lower()
    )
    if not has_checklist:
        missing_items.append(
            "Add a 'Production MLOps Deployment Checklist' section covering Checkpointer persistence, bounded conditional loops, and execution sandboxing."
        )

    # 2. Semantic critique via gemma3:4b
    llm = get_general_llm(temperature=0.0)
    if missing_items:
        critique_prompt = f"""You are the Principal Technical Editor reviewing Draft v{rev_num}.
The draft is missing these required publication standards:
- {chr(10).join(missing_items)}

Draft:
{draft}

Write 2-3 concise sentences of constructive editorial feedback telling the Writer how to integrate these missing elements cleanly. Output ONLY the feedback paragraph (do not ask conversational questions)."""
        resp = llm.invoke([SystemMessage(content=critique_prompt)])
        llm_notes = str(resp.content).strip()
        feedback = (
            "Required Editorial Revisions:\n"
            + "\n".join(f"- {item}" for item in missing_items)
            + f"\n\nEditor Guidance: {llm_notes}"
        )
        status = "revision_needed"
    else:
        approval_prompt = f"""You are the Principal Technical Editor conducting final sign-off on Draft v{rev_num}.
All required sections (Executive Summary, Verified Python Simulation, Markdown Comparison Table, and Production MLOps Deployment Checklist) are present.
Verify technical clarity and reply starting with 'APPROVED:' followed by a 2-sentence editorial endorsement summarizing why Draft v{rev_num} is ready for publication.

Full Draft v{rev_num}:
{draft}"""
        resp = llm.invoke([SystemMessage(content=approval_prompt)])
        verdict = str(resp.content).strip()
        if verdict.upper().startswith("REVISE:") and rev_num <= MAX_REVISIONS:
            status = "revision_needed"
            feedback = verdict
        else:
            status = "approved"
            clean_verdict = re.sub(r"^(APPROVED|REVISE)\s*:\s*", "", verdict, flags=re.IGNORECASE).strip()
            feedback = f"APPROVED: {clean_verdict}"

    return {
        "review_status": status,
        "review_feedback": feedback,
        "messages": [
            AIMessage(
                content=f"[Editor_Reviewer - {status.upper()} on Draft v{rev_num}]\n{feedback}",
                name="Editor_Reviewer",
            )
        ],
    }
