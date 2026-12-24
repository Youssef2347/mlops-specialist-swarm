"""Shared State definition for the Specialist Swarm."""

from typing import Annotated, List, TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class SwarmState(TypedDict, total=False):
    """Central state ('backpack') persisted across every node via LangGraph Checkpointer.

    Attributes:
        messages: Conversation & agent collaboration history merged via `add_messages`.
        topic: Primary technical topic or task requested by the user.
        mode: Execution mode ('report' for full swarm pipeline, 'followup' for memory Q&A).
        research_notes: Structured domain findings gathered by the Researcher agent.
        kb_sources: Titles of knowledge-base entries retrieved during research.
        code_snippet: Runnable Python example produced by the Code_Specialist agent.
        code_output: Standard output / traceback from executing `code_snippet`.
        code_verified: Whether `code_snippet` executed cleanly with exit code 0.
        code_attempts: Number of attempts made by Code_Specialist.
        draft: Markdown technical report written/revised by the Writer agent.
        revision_count: Number of Writer drafts produced so far.
        review_status: Editorial decision ('pending', 'revision_needed', or 'approved').
        review_feedback: Actionable critique from Editor_Reviewer for the next revision.
        next_step: Target node selected by the Supervisor router.
        supervisor_rationale: Explanation logged by the Supervisor for its routing choice.
    """

    messages: Annotated[List[BaseMessage], add_messages]
    topic: str
    mode: str
    research_notes: str
    kb_sources: List[str]
    code_snippet: str
    code_output: str
    code_verified: bool
    code_attempts: int
    draft: str
    revision_count: int
    review_status: str
    review_feedback: str
    next_step: str
    supervisor_rationale: str
