# MLOps Lab 08 — Multi-Agent Specialist Swarm with LangGraph & Ollama

A production-style **Multi-Agent Specialist Swarm** built with **LangGraph** and **local heterogeneous Ollama models** (`gemma3:4b` + `qwen2.5-coder:1.5b`), implementing centralized **Supervisor conditional routing**, **execution-verified code generation**, **iterative editorial feedback loops**, and **persistent stateful memory** via `SqliteSaver` Checkpointers.

---

## Assignment Requirements Coverage

| # | Lab 08 Requirement | Implementation in This Repository |
|---|---|---|
| **1** | **Team**: At least two specialized agents | **4 Specialized Agents** (`Researcher`, `Code_Specialist`, `Writer`, `Editor_Reviewer`) powered by **heterogeneous local LLMs** (`gemma3:4b` for research/writing/critique and `qwen2.5-coder:1.5b` for Python code generation) plus domain `@tool` functions (`search_mlops_knowledge_base`, `execute_and_verify_python`). |
| **2** | **Coordination**: Managed by a Supervisor/Router node | [`supervisor_node`](src/nodes.py) acts as the central project manager: inspects `SwarmState`, logs LLM-backed routing rationales, and dispatches tasks without performing specialist work itself. |
| **3** | **State**: Memory using a Checkpointer for persistence | [`SwarmState`](src/state.py) persists structured memory (`research_notes`, `kb_sources`, `code_snippet`, `code_output`, `draft`, `review_status`, `messages`) across super-steps and multi-turn conversations using LangGraph's [`SqliteSaver`](src/graph.py) (with `MemorySaver` fallback), tracked via `thread_id`. |
| **4** | **Logic**: Conditional Edge creating a loop or decision point | [`workflow.add_conditional_edges("Supervisor", route_from_supervisor, ...)`](src/graph.py) implements dynamic multi-way routing with **two bounded feedback loops**: (a) a self-healing code verification retry loop (`Code_Specialist -> Supervisor -> Code_Specialist`) and (b) an editorial revision loop (`Editor_Reviewer -> Supervisor -> Writer -> Supervisor -> Editor_Reviewer`). |

---

## Deliverables Index

1. **Source Code**:
   - [`src/state.py`](src/state.py) — Typed `SwarmState` schema with `add_messages` reducer.
   - [`src/tools.py`](src/tools.py) — Curated MLOps knowledge-base retrieval tool & isolated subprocess Python verification tool.
   - [`src/nodes.py`](src/nodes.py) — `Supervisor`, `Researcher`, `Code_Specialist`, `Writer`, and `Editor_Reviewer` node implementations.
   - [`src/graph.py`](src/graph.py) — `StateGraph` wiring, conditional edges, `SqliteSaver` checkpointer, and optional Human-in-the-Loop (`interrupt_before=["Editor_Reviewer"]`).
   - [`main.py`](main.py) — Automated 2-turn collaboration & memory persistence runner + interactive CLI mode.
   - [`tests/test_swarm.py`](tests/test_swarm.py) — Unit tests verifying tools, conditional revision loops, and multi-turn checkpointer persistence.
2. **Agent Architecture Diagrams**:
   - Detailed System Architecture SVG: [`assets/architecture_diagram.svg`](assets/architecture_diagram.svg)
   - Native LangGraph Compiled Graph PNG: [`assets/langgraph_mermaid.png`](assets/langgraph_mermaid.png)
   - Mermaid Graph Definition: [`assets/swarm_graph.mmd`](assets/swarm_graph.mmd)
3. **Successful Multi-Agent Collaboration Run Log & Output**:
   - Complete Execution Log (Turn 1 Collaboration Loop + Turn 2 Checkpointer Memory Recall): [`logs/successful_run.log`](logs/successful_run.log)
   - Final Approved Technical Report Produced by the Swarm: [`outputs/final_report.md`](outputs/final_report.md)

---

## Agent Architecture Diagram

### 1. Detailed Specialist Swarm & Checkpointer Architecture

![Specialist Swarm System Architecture](assets/architecture_diagram.svg)

### 2. Compiled LangGraph Topology (`graph.get_graph().draw_mermaid_png()`)

![LangGraph Compiled StateGraph](assets/langgraph_mermaid.png)

### 3. Mermaid Workflow Specification

```mermaid
flowchart TD
    START(["__start__ (User Request)"]) --> Supervisor["Supervisor / Router (gemma3:4b)"]

    Supervisor -. "next_step == 'Researcher'" .-> Researcher["Researcher (gemma3:4b)\nTool: search_mlops_knowledge_base"]
    Researcher --> Supervisor

    Supervisor -. "next_step == 'Code_Specialist'\n(Self-healing loop if code fails)" .-> Code_Specialist["Code_Specialist (qwen2.5-coder:1.5b)\nTool: execute_and_verify_python"]
    Code_Specialist --> Supervisor

    Supervisor -. "next_step == 'Writer'\n(Draft v1, Revision v2+, or Memory Follow-up)" .-> Writer["Writer (gemma3:4b)\nDrafts & Revises Technical Briefing"]
    Writer --> Supervisor

    Supervisor -. "next_step == 'Editor_Reviewer'" .-> Editor_Reviewer["Editor_Reviewer (gemma3:4b)\nPublication Rubric + LLM Quality Gate"]
    Editor_Reviewer -- "review_status: 'revision_needed' | 'approved'" --> Supervisor

    Supervisor -. "next_step == 'FINISH'\n[review_status == 'approved']" .-> END(["__end__"])

    Checkpointer[("SqliteSaver / MemorySaver\nSnapshots SwarmState per step\nTracked by thread_id")] <--> Supervisor
```

---

## Specialist Roles & Heterogeneous Model Selection

| Node | Local Ollama Model | Responsibilities & Tools |
|---|---|---|
| `Supervisor` | `gemma3:4b` | Inspects `SwarmState`, determines routing across initial pipeline, revision loops, and multi-turn memory follow-ups, and logs concise routing rationales. |
| `Researcher` | `gemma3:4b` | Calls `search_mlops_knowledge_base` to retrieve architectural facts and synthesizes structured `research_notes`. |
| `Code_Specialist` | `qwen2.5-coder:1.5b` | Dedicated coding model that writes a Python benchmark comparing monolithic vs. swarm execution and verifies it in a sandboxed subprocess via `execute_and_verify_python`. |
| `Writer` | `gemma3:4b` | Composes Draft v1 from research + verified Python output, revises into Draft v2 using `Editor_Reviewer` critique, and answers follow-up user queries directly from Checkpointer memory. |
| `Editor_Reviewer` | `gemma3:4b` | Enforces publication quality (verified code block, Markdown comparison table, Production MLOps Deployment Checklist, and semantic LLM review), triggering the conditional revision loop when improvements are needed. |

---

## Setup & Reproduction

### Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com/) running locally (`http://127.0.0.1:11434`) with the specialist models pulled:
  ```bash
  ollama pull gemma3:4b
  ollama pull qwen2.5-coder:1.5b
  ```

### Installation
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run the Automated 2-Turn Swarm Collaboration Showcase
Executes **Turn 1** (full multi-agent research, Python code verification, drafting, editorial critique, revision loop, and final approval) followed by **Turn 2** on the **same `thread_id`** (proving `SqliteSaver` Checkpointer persistence), writing the full trace to `logs/successful_run.log` and the approved report to `outputs/final_report.md`:
```bash
python main.py
```

### Interactive CLI & Human-in-the-Loop Mode
```bash
# Standard multi-turn interactive session
python main.py --interactive

# With Human-in-the-Loop pause before Editor_Reviewer (interrupt_before=["Editor_Reviewer"])
python main.py --interactive --hitl
```

### Run Offline Unit Tests & Export Diagrams
```bash
python -m unittest discover -s tests -v
python main.py --export-diagrams
```

---

## Verified Collaboration Run Summary ([`logs/successful_run.log`](logs/successful_run.log))

Below is the step-by-step execution trace captured from a live run against local Ollama (`gemma3:4b` + `qwen2.5-coder:1.5b`) with `SqliteSaver` persistence (`thread_id="lab08_swarm_showcase_thread_01"`):

| Step | Turn | Active Node | Model / Tool | Collaboration Outcome |
|---|---|---|---|---|
| **01** | Turn 1 | `Supervisor` | `gemma3:4b` | Receives user topic; dispatches `Researcher` via conditional edge. |
| **02** | Turn 1 | `Researcher` | `gemma3:4b` + `search_mlops_knowledge_base` | Retrieves 2 MLOps KB entries (`KB-01`, `KB-02`) and synthesizes `research_notes`. |
| **03** | Turn 1 | `Supervisor` | `gemma3:4b` | Inspects research notes; routes to `Code_Specialist`. |
| **04** | Turn 1 | `Code_Specialist` | `qwen2.5-coder:1.5b` + `execute_and_verify_python` | Generates Python benchmark script and verifies clean subprocess execution (`code_verified=True`). |
| **05** | Turn 1 | `Supervisor` | `gemma3:4b` | Routes verified benchmark + research notes to `Writer`. |
| **06** | Turn 1 | `Writer` | `gemma3:4b` | Produces **Draft v1** combining architectural synthesis and verified Python output. |
| **07** | Turn 1 | `Supervisor` | `gemma3:4b` | Dispatches `Editor_Reviewer` to inspect Draft v1. |
| **08** | Turn 1 | `Editor_Reviewer` | `gemma3:4b` | Sets `review_status='revision_needed'` and requests a Markdown comparison table & Production MLOps Deployment Checklist. |
| **09** | Turn 1 | `Supervisor` | `gemma3:4b` | **Conditional Revision Loop**: routes back to `Writer` with editorial feedback. |
| **10** | Turn 1 | `Writer` | `gemma3:4b` | Produces expanded **Draft v2** (6,805 chars) incorporating comparison table and MLOps checklist. |
| **11** | Turn 1 | `Supervisor` | `gemma3:4b` | Routes revised Draft v2 back to `Editor_Reviewer`. |
| **12** | Turn 1 | `Editor_Reviewer` | `gemma3:4b` | Signs off **`APPROVED`** (`review_status='approved'`). |
| **13** | Turn 1 | `Supervisor` | `gemma3:4b` | Routes to `FINISH` (`END`); writes [`outputs/final_report.md`](outputs/final_report.md). |
| **14** | Turn 2 | `Supervisor` | `gemma3:4b` + `SqliteSaver` | Detects approved report in Checkpointer memory on same `thread_id`; routes follow-up directly to `Writer`. |
| **15** | Turn 2 | `Writer` | `gemma3:4b` + `SqliteSaver` | Answers follow-up query using persisted metrics (35s vs. 45s latency, 0.90 vs. 0.85 quality score) without re-running specialists. |
| **16** | Turn 2 | `Supervisor` | `gemma3:4b` + `SqliteSaver` | Completes Turn 2 (`20` SQLite state snapshots persisted across `18` messages). |

