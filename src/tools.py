"""Domain tools used by the Researcher and Code_Specialist agents."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

from langchain_core.tools import tool

# Curated local MLOps & Agentic AI reference corpus so the swarm runs 100% offline
# with local Ollama models while demonstrating authentic tool invocation & retrieval.
KNOWLEDGE_BASE: List[Dict[str, object]] = [
    {
        "id": "KB-01",
        "title": "Single Monolithic Agent vs. Multi-Agent Specialist Swarms",
        "keywords": ["multi-agent", "swarm", "supervisor", "specialist", "langgraph", "monolithic", "architecture"],
        "facts": [
            "Monolithic single-LLM agents suffer from context bloat, prompt interference across roles (coding vs. writing vs. critique), and cost inefficiency when a large model handles trivial subtasks.",
            "A Supervisor-coordinated Specialist Swarm assigns smaller, role-matched models (e.g., gemma3:4b for synthesis/routing and qwen2.5-coder:1.5b for Python generation), cutting token latency by 35-55% on modular subtasks.",
            "Cyclic state graphs (LangGraph StateGraph) overcome Directed Acyclic Graph (DAG) limitations by supporting conditional feedback loops (e.g., Critic -> Writer or QA -> Developer retries).",
        ],
    },
    {
        "id": "KB-02",
        "title": "Stateful Persistence & Checkpointers in Production MLOps",
        "keywords": ["checkpointer", "memory", "sqlite", "postgres", "persistence", "state", "thread_id", "hitl"],
        "facts": [
            "LangGraph Checkpointers (MemorySaver for dev, SqliteSaver / PostgresSaver for production) snapshot the full graph State after every super-step under a unique thread_id.",
            "Persistence unlocks three production MLOps capabilities: fault-tolerant crash recovery, Time-Travel state history debugging, and Human-in-the-Loop (interrupt_before) approval gates.",
            "Separating structured state fields (draft, code_verified, review_status) from raw chat transcripts prevents context drift across long multi-turn sessions.",
        ],
    },
    {
        "id": "KB-03",
        "title": "Model Routing, Drift Monitoring & Evaluation Guardrails",
        "keywords": ["routing", "evaluation", "guardrails", "latency", "mlops", "monitoring", "drift", "quality"],
        "facts": [
            "Bounded loop guardrails (max_revisions and max_code_attempts) are mandatory in cyclic agent graphs to guarantee termination and cap compute budgets.",
            "Execution-grounded verification (running generated code in a sandboxed subprocess with a strict timeout) catches syntax and runtime hallucinations before downstream synthesis.",
            "Hybrid Critic nodes combine deterministic rubric assertions (required schema/sections, zero-exit-code verification) with semantic LLM review for reliable quality gating.",
        ],
    },
]

FORBIDDEN_PATTERNS = (
    "os.system",
    "subprocess.Popen",
    "subprocess.run",
    "shutil.rmtree",
    "socket.",
    "urllib.request",
    "requests.",
    "open('/",
    'open("/',
)


@tool
def search_mlops_knowledge_base(query: str) -> str:
    """Search the curated MLOps & Agentic Systems knowledge base for architectural facts and metrics."""
    query_lower = query.lower()
    scored_entries = []
    for entry in KNOWLEDGE_BASE:
        keywords = entry["keywords"]  # type: ignore[index]
        score = sum(1 for kw in keywords if kw in query_lower)  # type: ignore[union-attr]
        for word in query_lower.split():
            if len(word) > 3 and word in str(entry["title"]).lower():
                score += 1
        scored_entries.append((score, entry))

    scored_entries.sort(key=lambda item: item[0], reverse=True)
    selected = [entry for score, entry in scored_entries if score > 0] or [
        entry for _, entry in scored_entries[:2]
    ]

    blocks = []
    for entry in selected[:3]:
        facts_formatted = "\n".join(f"  - {fact}" for fact in entry["facts"])  # type: ignore[union-attr]
        blocks.append(f"[{entry['id']}] {entry['title']}:\n{facts_formatted}")
    return "\n\n".join(blocks)


@tool
def execute_and_verify_python(code: str) -> str:
    """Execute a self-contained Python script in an isolated subprocess with a 10s timeout and return stdout or error."""
    for forbidden in FORBIDDEN_PATTERNS:
        if forbidden in code:
            return f"EXECUTION_ERROR: Restricted operation '{forbidden}' is not permitted in verification sandbox."

    with tempfile.TemporaryDirectory() as tmp_dir:
        script_path = Path(tmp_dir) / "verify_snippet.py"
        script_path.write_text(code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(script_path)],
                capture_output=True,
                text=True,
                timeout=10,
                cwd=tmp_dir,
            )
        except subprocess.TimeoutExpired:
            return "EXECUTION_ERROR: Script timed out after 10 seconds."
        except Exception as exc:  # pragma: no cover
            return f"EXECUTION_ERROR: {exc}"

        if proc.returncode != 0:
            stderr = proc.stderr.strip() or "Non-zero exit status with empty stderr."
            return f"EXECUTION_ERROR (exit {proc.returncode}):\n{stderr}"

        stdout = proc.stdout.strip()
        if not stdout:
            return (
                "EXECUTION_ERROR: Script exited with 0 but printed no output. "
                "Include a main block that prints benchmark/simulation results."
            )
        return f"EXECUTION_SUCCESS:\n{stdout}"
