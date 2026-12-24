"""Offline unit tests verifying graph structure, tools, conditional routing, and checkpointer."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage, HumanMessage

from src.graph import build_swarm_graph, create_checkpointer
from src.tools import execute_and_verify_python, search_mlops_knowledge_base


class SpecialistSwarmTests(unittest.TestCase):
    def test_knowledge_base_tool_retrieves_entries(self) -> None:
        result = search_mlops_knowledge_base.invoke({"query": "checkpointer sqlite supervisor swarm"})
        self.assertIn("[KB-01]", result)
        self.assertIn("[KB-02]", result)

    def test_python_execution_tool_verifies_valid_and_invalid_scripts(self) -> None:
        ok = execute_and_verify_python.invoke(
            {"code": 'if __name__ == "__main__":\n    print("latency=1.25s")'}
        )
        self.assertTrue(ok.startswith("EXECUTION_SUCCESS:"))
        self.assertIn("latency=1.25s", ok)

        bad = execute_and_verify_python.invoke({"code": "raise ValueError('boom')"})
        self.assertIn("EXECUTION_ERROR", bad)

        blocked = execute_and_verify_python.invoke({"code": "import os\nos.system('ls')"})
        self.assertIn("Restricted operation", blocked)

    @patch("src.nodes.get_coder_llm")
    @patch("src.nodes.get_general_llm")
    def test_full_graph_revision_loop_and_checkpointer_memory(
        self, mock_general_llm_fn: MagicMock, mock_coder_llm_fn: MagicMock
    ) -> None:
        """Verify Supervisor -> Researcher -> Code_Specialist -> Writer -> Editor (reject) -> Writer -> Editor (approve) -> FINISH."""
        general_llm = MagicMock()
        coder_llm = MagicMock()
        mock_general_llm_fn.return_value = general_llm
        mock_coder_llm_fn.return_value = coder_llm

        coder_llm.invoke.return_value = AIMessage(
            content='```python\nif __name__ == "__main__":\n    print("Swarm latency: 2.1s vs Monolith: 4.8s")\n```'
        )

        # Responses for:
        # 1. Supervisor (-> Researcher)
        # 2. Researcher (notes)
        # 3. Supervisor (-> Code_Specialist)
        # 4. Supervisor (-> Writer Draft v1)
        # 5. Writer Draft v1 (no table/checklist yet -> triggers revision loop!)
        # 6. Supervisor (-> Editor_Reviewer)
        # 7. Editor_Reviewer critique on Draft v1
        # 8. Supervisor (-> Writer Draft v2 loop!)
        # 9. Writer Draft v2 (with comparison table + checklist + python block)
        # 10. Supervisor (-> Editor_Reviewer)
        # 11. Editor_Reviewer final sign-off (APPROVED)
        # 12. Supervisor (-> FINISH)
        # 13. Turn 2 Supervisor (-> Writer followup)
        # 14. Turn 2 Writer followup answer
        # 15. Turn 2 Supervisor (-> FINISH)
        general_llm.invoke.side_effect = [
            AIMessage(content="Dispatching Researcher to gather MLOps architectural facts."),
            AIMessage(content="- Swarms cut latency.\n- Checkpointers persist state."),
            AIMessage(content="Dispatching Code_Specialist to verify Python simulation."),
            AIMessage(content="Routing to Writer for Draft v1."),
            AIMessage(
                content="# Swarm Report\n## Summary\nInitial draft.\n```python\nprint('ok')\n```"
            ),
            AIMessage(content="Routing Draft v1 to Editor_Reviewer."),
            AIMessage(content="Please add a Markdown comparison table and MLOps checklist."),
            AIMessage(content="Looping back to Writer for Draft v2 revision."),
            AIMessage(
                content=(
                    "# Swarm Report v2\n\n"
                    "| Dimension | Monolithic | Swarm |\n|---|---|---|\n| Latency | 4.8s | 2.1s |\n\n"
                    "```python\nif __name__ == '__main__':\n    print('Swarm latency: 2.1s')\n```\n\n"
                    "## Production MLOps Deployment Checklist\n- [x] SqliteSaver checkpointer enabled"
                )
            ),
            AIMessage(content="Routing Draft v2 to Editor_Reviewer."),
            AIMessage(content="APPROVED: Comprehensive report meeting all MLOps standards."),
            AIMessage(content="Report approved; finishing workflow."),
            AIMessage(content="Routing follow-up question to Writer using persisted memory."),
            AIMessage(content="From memory, Swarm latency was 2.1s vs 4.8s for Monolith."),
            AIMessage(content="Follow-up complete; finishing turn."),
        ]

        checkpointer = create_checkpointer(None)
        graph = build_swarm_graph(checkpointer=checkpointer)
        cfg = {"configurable": {"thread_id": "unit_test_thread"}}

        visited_nodes = []
        for update in graph.stream(
            {"messages": [HumanMessage(content="Test Swarm Topic")]},
            config=cfg,
            stream_mode="updates",
        ):
            visited_nodes.extend(update.keys())

        # Assert revision loop occurred: Writer and Editor_Reviewer each ran twice!
        self.assertEqual(visited_nodes.count("Researcher"), 1)
        self.assertEqual(visited_nodes.count("Code_Specialist"), 1)
        self.assertEqual(visited_nodes.count("Writer"), 2)
        self.assertEqual(visited_nodes.count("Editor_Reviewer"), 2)

        state_after_turn1 = graph.get_state(cfg).values
        self.assertEqual(state_after_turn1["review_status"], "approved")
        self.assertEqual(state_after_turn1["revision_count"], 2)

        # Turn 2 follow-up on same thread_id should NOT re-run Researcher or Code_Specialist
        turn2_nodes = []
        for update in graph.stream(
            {"messages": [HumanMessage(content="Summarize the latency numbers.")]},
            config=cfg,
            stream_mode="updates",
        ):
            turn2_nodes.extend(update.keys())

        self.assertEqual(turn2_nodes, ["Supervisor", "Writer", "Supervisor"])


if __name__ == "__main__":
    unittest.main()
