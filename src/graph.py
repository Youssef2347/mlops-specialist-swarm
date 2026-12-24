"""LangGraph workflow assembly, conditional routing, and Checkpointer setup."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Optional

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from src.nodes import (
    code_specialist_node,
    researcher_node,
    reviewer_node,
    supervisor_node,
    writer_node,
)
from src.state import SwarmState

try:
    from langgraph.checkpoint.sqlite import SqliteSaver
except ImportError:  # pragma: no cover
    SqliteSaver = None  # type: ignore[assignment,misc]


def route_from_supervisor(state: SwarmState) -> str:
    """Conditional edge router reading `next_step` chosen by the Supervisor node."""
    return state.get("next_step", "FINISH")


def create_checkpointer(sqlite_path: Optional[str] = None) -> Any:
    """Create a persistent SqliteSaver checkpointer (or MemorySaver if path omitted)."""
    if sqlite_path and SqliteSaver is not None:
        db_file = Path(sqlite_path)
        db_file.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_file), check_same_thread=False)
        return SqliteSaver(conn)
    return MemorySaver()


def build_swarm_graph(
    checkpointer: Optional[Any] = None,
    interrupt_before_review: bool = False,
):
    """Construct and compile the Specialist Swarm LangGraph StateGraph.

    Architecture:
        START -> Supervisor
        Supervisor --(conditional edge)--> Researcher | Code_Specialist | Writer | Editor_Reviewer | END
        Researcher -> Supervisor
        Code_Specialist -> Supervisor
        Writer -> Supervisor
        Editor_Reviewer -> Supervisor
    """
    workflow = StateGraph(SwarmState)

    # 1. Register Supervisor & Specialist Agent Nodes
    workflow.add_node("Supervisor", supervisor_node)
    workflow.add_node("Researcher", researcher_node)
    workflow.add_node("Code_Specialist", code_specialist_node)
    workflow.add_node("Writer", writer_node)
    workflow.add_node("Editor_Reviewer", reviewer_node)

    # 2. Entry Edge -> Supervisor
    workflow.add_edge(START, "Supervisor")

    # 3. Every Specialist returns control to Supervisor for dynamic re-evaluation
    workflow.add_edge("Researcher", "Supervisor")
    workflow.add_edge("Code_Specialist", "Supervisor")
    workflow.add_edge("Writer", "Supervisor")
    workflow.add_edge("Editor_Reviewer", "Supervisor")

    # 4. Conditional Edge from Supervisor creating loops & decision points
    workflow.add_conditional_edges(
        "Supervisor",
        route_from_supervisor,
        {
            "Researcher": "Researcher",
            "Code_Specialist": "Code_Specialist",
            "Writer": "Writer",
            "Editor_Reviewer": "Editor_Reviewer",
            "FINISH": END,
        },
    )

    # 5. Compile with Checkpointer Memory & optional Human-in-the-Loop interrupt
    active_checkpointer = checkpointer if checkpointer is not None else MemorySaver()
    interrupt_nodes = ["Editor_Reviewer"] if interrupt_before_review else []

    return workflow.compile(
        checkpointer=active_checkpointer,
        interrupt_before=interrupt_nodes,
    )
