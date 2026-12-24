"""Main CLI & automated demonstration runner for the MLOps Lab 08 Specialist Swarm."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import TextIO

from langchain_core.messages import HumanMessage

from src.diagram import export_diagrams
from src.graph import build_swarm_graph, create_checkpointer
from src.nodes import CODER_MODEL, GENERAL_MODEL

PROJECT_ROOT = Path(__file__).resolve().parent

DEFAULT_TOPIC = (
    "Architecting Production Multi-Agent Specialist Swarms in LangGraph with "
    "Stateful Checkpointers and Execution-Verified Code Generation"
)

FOLLOWUP_QUESTION = (
    "Based on our approved report and verified benchmark in memory, summarize in 3 bullet "
    "points why the heterogeneous swarm outperformed the monolithic agent and how our "
    "Checkpointer protects long-running workflows."
)


class TeeLogger:
    """Simultaneously print formatted output to terminal and write clean logs to disk."""

    def __init__(self, log_file: Path):
        log_file.parent.mkdir(parents=True, exist_ok=True)
        self._fp: TextIO = log_file.open("w", encoding="utf-8")

    def log(self, text: str = "") -> None:
        print(text, flush=True)
        self._fp.write(text + "\n")
        self._fp.flush()

    def close(self) -> None:
        self._fp.close()


def run_demo(log_path: Path, report_path: Path, sqlite_path: Path) -> None:
    """Execute a complete 2-turn multi-agent collaboration run and record the full log."""
    logger = TeeLogger(log_path)
    try:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        logger.log("=" * 88)
        logger.log("MLOps Lab 08 — LangGraph Specialist Swarm Execution Log")
        logger.log(f"Timestamp         : {ts}")
        logger.log(f"General LLM       : {GENERAL_MODEL} (Supervisor, Researcher, Writer, Editor_Reviewer)")
        logger.log(f"Coder LLM         : {CODER_MODEL} (Code_Specialist)")
        logger.log(f"Checkpointer      : SqliteSaver ({sqlite_path.name})")
        logger.log("=" * 88)

        # Fresh SQLite file for deterministic showcase log
        if sqlite_path.exists():
            sqlite_path.unlink()

        checkpointer = create_checkpointer(str(sqlite_path))
        graph = build_swarm_graph(checkpointer=checkpointer, interrupt_before_review=False)

        thread_id = "lab08_swarm_showcase_thread_01"
        config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 30}

        # ------------------------------------------------------------------
        # TURN 1: Full Multi-Agent Collaboration + Editorial Revision Loop
        # ------------------------------------------------------------------
        logger.log(f"\n>>> [TURN 1 | thread_id='{thread_id}'] USER REQUEST:")
        logger.log(f"    \"{DEFAULT_TOPIC}\"\n")

        step_num = 0
        final_state = None

        for update in graph.stream(
            {"messages": [HumanMessage(content=DEFAULT_TOPIC)]},
            config=config,
            stream_mode="updates",
        ):
            for node_name, node_payload in update.items():
                step_num += 1
                logger.log("-" * 88)
                logger.log(f"[Step {step_num:02d}] Active Node: {node_name}")
                logger.log("-" * 88)

                msgs = node_payload.get("messages", [])
                if msgs:
                    content = str(msgs[-1].content).strip()
                    logger.log(content)

                if node_name == "Supervisor":
                    logger.log(f"   -> Conditional Edge Target: {node_payload.get('next_step')}")
                elif node_name == "Code_Specialist":
                    logger.log(
                        f"   -> State Update: code_verified={node_payload.get('code_verified')}, "
                        f"code_attempts={node_payload.get('code_attempts')}"
                    )
                elif node_name == "Writer":
                    logger.log(
                        f"   -> State Update: revision_count={node_payload.get('revision_count')}, "
                        f"draft_length={len(node_payload.get('draft', ''))} chars"
                    )
                elif node_name == "Editor_Reviewer":
                    logger.log(
                        f"   -> State Update: review_status='{node_payload.get('review_status')}'"
                    )
                logger.log("")

        snapshot_turn1 = graph.get_state(config)
        final_state = snapshot_turn1.values

        # Save final approved Markdown report
        if final_state and final_state.get("draft"):
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(str(final_state["draft"]), encoding="utf-8")
            logger.log("=" * 88)
            logger.log(
                f"[TURN 1 COMPLETE] Review Status: {final_state.get('review_status', '').upper()} "
                f"| Total Draft Revisions: {final_state.get('revision_count')} "
                f"| Saved Report -> {report_path.relative_to(PROJECT_ROOT)}"
            )
            logger.log("=" * 88)

        # ------------------------------------------------------------------
        # TURN 2: Multi-Turn Persistence Proof using Checkpointer Memory
        # ------------------------------------------------------------------
        logger.log(f"\n>>> [TURN 2 | SAME thread_id='{thread_id}'] FOLLOW-UP MEMORY TEST:")
        logger.log(f"    \"{FOLLOWUP_QUESTION}\"\n")

        for update in graph.stream(
            {"messages": [HumanMessage(content=FOLLOWUP_QUESTION)]},
            config=config,
            stream_mode="updates",
        ):
            for node_name, node_payload in update.items():
                step_num += 1
                logger.log("-" * 88)
                logger.log(f"[Step {step_num:02d}] Active Node: {node_name}")
                logger.log("-" * 88)
                msgs = node_payload.get("messages", [])
                if msgs:
                    logger.log(str(msgs[-1].content).strip())
                logger.log("")

        # Inspect Checkpointer History ("Time Travel" capability from Slide 7)
        history = list(graph.get_state_history(config))
        final_snapshot = graph.get_state(config)
        logger.log("=" * 88)
        logger.log("CHECKPOINTER PERSISTENCE SUMMARY")
        logger.log("=" * 88)
        logger.log(f"Thread ID                  : {thread_id}")
        logger.log(f"Persisted State Snapshots  : {len(history)} checkpoints recorded in SQLite")
        logger.log(f"Total Messages in Memory   : {len(final_snapshot.values.get('messages', []))}")
        logger.log(f"Persisted KB Sources       : {final_snapshot.values.get('kb_sources')}")
        logger.log(f"Persisted Code Verified    : {final_snapshot.values.get('code_verified')}")
        logger.log(f"Final Editorial Verdict    : {final_snapshot.values.get('review_status')}")
        logger.log("=" * 88)
    finally:
        logger.close()


def run_interactive(hitl: bool = False) -> None:
    """Interactive CLI loop with optional Human-in-the-Loop interrupt before review."""
    sqlite_path = PROJECT_ROOT / "checkpoints" / "interactive_swarm.sqlite"
    checkpointer = create_checkpointer(str(sqlite_path))
    graph = build_swarm_graph(checkpointer=checkpointer, interrupt_before_review=hitl)
    config = {"configurable": {"thread_id": "interactive_session_1"}, "recursion_limit": 30}

    print("=== LangGraph Specialist Swarm (Interactive Mode) ===")
    print("Tip: Enter a technical topic to run the swarm, ask a follow-up question afterwards,")
    print("     prefix with 'NEW_TOPIC: ...' to start a new report, or type 'quit' to exit.\n")

    while True:
        user_input = input("\nUser > ").strip()
        if user_input.lower() in {"quit", "exit"}:
            break
        if not user_input:
            continue

        current_input: dict | None = {"messages": [HumanMessage(content=user_input)]}
        while True:
            for update in graph.stream(current_input, config=config, stream_mode="updates"):
                for node_name, payload in update.items():
                    print(f"\n--- [{node_name}] ---")
                    msgs = payload.get("messages", [])
                    if msgs:
                        print(msgs[-1].content)

            snapshot = graph.get_state(config)
            if snapshot.next:
                print(f"\n[Human-in-the-Loop Pause] Next scheduled node: {snapshot.next}")
                approval = input("Approve proceeding to Editor_Reviewer? (yes/no): ").strip().lower()
                if approval in {"y", "yes"}:
                    current_input = None
                else:
                    print("Execution paused by user.")
                    break
            else:
                break


def main() -> int:
    parser = argparse.ArgumentParser(
        description="MLOps Lab 08 — Multi-Agent Specialist Swarm (LangGraph + Ollama)"
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Run in interactive multi-turn CLI mode.",
    )
    parser.add_argument(
        "--hitl",
        action="store_true",
        help="Enable Human-in-the-Loop interrupt_before=['Editor_Reviewer'] in interactive mode.",
    )
    parser.add_argument(
        "--export-diagrams",
        action="store_true",
        help="Export architecture diagrams to assets/ and exit.",
    )
    args = parser.parse_args()

    if args.export_diagrams:
        exported = export_diagrams(PROJECT_ROOT / "assets", try_online_png=True)
        for kind, path in exported.items():
            print(f"Exported {kind}: {path}")
        return 0

    if args.interactive:
        run_interactive(hitl=args.hitl)
        return 0

    run_demo(
        log_path=PROJECT_ROOT / "logs" / "successful_run.log",
        report_path=PROJECT_ROOT / "outputs" / "final_report.md",
        sqlite_path=PROJECT_ROOT / "checkpoints" / "demo_checkpoints.sqlite",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
