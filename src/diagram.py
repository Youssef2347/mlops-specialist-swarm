"""Architecture diagram generator (exports Mermaid, LangGraph PNG, and high-res SVG)."""

from __future__ import annotations

from pathlib import Path
from src.graph import build_swarm_graph

ARCHITECTURAL_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 720" width="1120" height="720" font-family="Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif">
  <defs>
    <linearGradient id="bgGrad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#f8fafc"/>
      <stop offset="100%" stop-color="#eef2ff"/>
    </linearGradient>
    <linearGradient id="supGrad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#1e293b"/>
      <stop offset="100%" stop-color="#334155"/>
    </linearGradient>
    <filter id="shadow" x="-8%" y="-8%" width="116%" height="120%">
      <feDropShadow dx="0" dy="4" stdDeviation="6" flood-color="#0f172a" flood-opacity="0.10"/>
    </filter>
    <marker id="arrowDark" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
    </marker>
    <marker id="arrowBlue" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#2563eb"/>
    </marker>
    <marker id="arrowAmber" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#d97706"/>
    </marker>
    <marker id="arrowGreen" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#059669"/>
    </marker>
  </defs>

  <!-- Background -->
  <rect width="1120" height="720" rx="16" fill="url(#bgGrad)"/>
  <rect x="16" y="16" width="1088" height="688" rx="12" fill="none" stroke="#cbd5e1" stroke-width="1.5"/>

  <!-- Title Header -->
  <text x="560" y="54" text-anchor="middle" font-size="24" font-weight="700" fill="#0f172a">LangGraph Specialist Swarm Architecture (MLOps Lab 08)</text>
  <text x="560" y="80" text-anchor="middle" font-size="14" fill="#475569">Heterogeneous Local Ollama Models  •  Supervisor Conditional Routing  •  Checkpointer Persistence (SQLite / MemorySaver)</text>

  <!-- START Node -->
  <rect x="470" y="108" width="180" height="46" rx="23" fill="#dbeafe" stroke="#2563eb" stroke-width="2" filter="url(#shadow)"/>
  <text x="560" y="136" text-anchor="middle" font-size="14" font-weight="700" fill="#1d4ed8">START (User Prompt)</text>

  <!-- Arrow START -> Supervisor -->
  <line x1="560" y1="154" x2="560" y2="198" stroke="#2563eb" stroke-width="2.5" marker-end="url(#arrowBlue)"/>

  <!-- Supervisor Node -->
  <rect x="370" y="202" width="380" height="104" rx="14" fill="url(#supGrad)" stroke="#0f172a" stroke-width="2" filter="url(#shadow)"/>
  <text x="560" y="234" text-anchor="middle" font-size="18" font-weight="700" fill="#ffffff">Supervisor / Router Node</text>
  <text x="560" y="258" text-anchor="middle" font-size="13" fill="#cbd5e1">Model: gemma3:4b  |  Conditional Edge Controller</text>
  <text x="560" y="280" text-anchor="middle" font-size="12" fill="#93c5fd">Evaluates SwarmState &amp; routes next_step / loops</text>

  <!-- Checkpointer Box (Right Side of Supervisor) -->
  <rect x="820" y="196" width="250" height="116" rx="12" fill="#fefce8" stroke="#ca8a04" stroke-width="2" stroke-dasharray="6,4" filter="url(#shadow)"/>
  <text x="945" y="224" text-anchor="middle" font-size="15" font-weight="700" fill="#854d0e">Checkpointer Memory</text>
  <text x="945" y="246" text-anchor="middle" font-size="12" fill="#713f12">SqliteSaver / MemorySaver</text>
  <text x="945" y="268" text-anchor="middle" font-size="11.5" fill="#78350f">• Snapshots SwarmState per step</text>
  <text x="945" y="286" text-anchor="middle" font-size="11.5" fill="#78350f">• Multi-turn thread_id recall</text>
  <line x1="750" y1="254" x2="816" y2="254" stroke="#ca8a04" stroke-width="2" stroke-dasharray="5,4" marker-end="url(#arrowAmber)" marker-start="url(#arrowAmber)"/>

  <!-- Specialist 1: Researcher -->
  <rect x="48" y="420" width="230" height="132" rx="12" fill="#ffffff" stroke="#0284c7" stroke-width="2" filter="url(#shadow)"/>
  <rect x="48" y="420" width="230" height="34" rx="10" fill="#e0f2fe"/>
  <text x="163" y="442" text-anchor="middle" font-size="15" font-weight="700" fill="#0369a1">1. Researcher</text>
  <text x="163" y="472" text-anchor="middle" font-size="12.5" font-weight="600" fill="#334155">Model: gemma3:4b</text>
  <text x="163" y="494" text-anchor="middle" font-size="11.5" fill="#475569">Tool: search_mlops_kb()</text>
  <text x="163" y="514" text-anchor="middle" font-size="11.5" fill="#64748b">Writes: research_notes,</text>
  <text x="163" y="532" text-anchor="middle" font-size="11.5" fill="#64748b">kb_sources</text>

  <!-- Specialist 2: Code_Specialist -->
  <rect x="306" y="420" width="236" height="132" rx="12" fill="#ffffff" stroke="#7c3aed" stroke-width="2" filter="url(#shadow)"/>
  <rect x="306" y="420" width="236" height="34" rx="10" fill="#ede9fe"/>
  <text x="424" y="442" text-anchor="middle" font-size="15" font-weight="700" fill="#6d28d9">2. Code_Specialist</text>
  <text x="424" y="472" text-anchor="middle" font-size="12.5" font-weight="600" fill="#334155">Model: qwen2.5-coder:1.5b</text>
  <text x="424" y="494" text-anchor="middle" font-size="11.5" fill="#475569">Tool: execute_and_verify_python()</text>
  <text x="424" y="514" text-anchor="middle" font-size="11.5" fill="#64748b">Self-healing retry loop on</text>
  <text x="424" y="532" text-anchor="middle" font-size="11.5" fill="#64748b">runtime error (max 3x)</text>

  <!-- Specialist 3: Writer -->
  <rect x="570" y="420" width="230" height="132" rx="12" fill="#ffffff" stroke="#0d9488" stroke-width="2" filter="url(#shadow)"/>
  <rect x="570" y="420" width="230" height="34" rx="10" fill="#ccfbf1"/>
  <text x="685" y="442" text-anchor="middle" font-size="15" font-weight="700" fill="#0f766e">3. Writer</text>
  <text x="685" y="472" text-anchor="middle" font-size="12.5" font-weight="600" fill="#334155">Model: gemma3:4b</text>
  <text x="685" y="494" text-anchor="middle" font-size="11.5" fill="#475569">Drafts v1 &amp; revises v2+</text>
  <text x="685" y="514" text-anchor="middle" font-size="11.5" fill="#64748b">Incorporates Editor feedback</text>
  <text x="685" y="532" text-anchor="middle" font-size="11.5" fill="#64748b">&amp; answers memory follow-ups</text>

  <!-- Specialist 4: Editor_Reviewer -->
  <rect x="828" y="420" width="244" height="132" rx="12" fill="#ffffff" stroke="#d97706" stroke-width="2" filter="url(#shadow)"/>
  <rect x="828" y="420" width="244" height="34" rx="10" fill="#fef3c7"/>
  <text x="950" y="442" text-anchor="middle" font-size="15" font-weight="700" fill="#b45309">4. Editor_Reviewer</text>
  <text x="950" y="472" text-anchor="middle" font-size="12.5" font-weight="600" fill="#334155">Model: gemma3:4b</text>
  <text x="950" y="494" text-anchor="middle" font-size="11.5" fill="#475569">Rubric + LLM Quality Gate</text>
  <text x="950" y="514" text-anchor="middle" font-size="11.5" fill="#64748b">Status: revision_needed</text>
  <text x="950" y="532" text-anchor="middle" font-size="11.5" fill="#64748b">or approved (+ optional HITL)</text>

  <!-- Conditional Edges from Supervisor (Dashed Blue) & Return Edges (Solid Slate) -->
  <!-- Researcher -->
  <path d="M 410 306 C 300 345, 195 365, 150 416" fill="none" stroke="#2563eb" stroke-width="2.2" stroke-dasharray="6,4" marker-end="url(#arrowBlue)"/>
  <path d="M 182 418 C 230 372, 330 352, 435 308" fill="none" stroke="#64748b" stroke-width="1.8" marker-end="url(#arrowDark)"/>

  <!-- Code Specialist -->
  <path d="M 485 306 C 455 350, 432 378, 415 416" fill="none" stroke="#2563eb" stroke-width="2.2" stroke-dasharray="6,4" marker-end="url(#arrowBlue)"/>
  <path d="M 442 418 C 458 380, 480 352, 510 308" fill="none" stroke="#64748b" stroke-width="1.8" marker-end="url(#arrowDark)"/>

  <!-- Writer -->
  <path d="M 615 306 C 642 350, 665 378, 676 416" fill="none" stroke="#2563eb" stroke-width="2.2" stroke-dasharray="6,4" marker-end="url(#arrowBlue)"/>
  <path d="M 702 418 C 690 378, 668 350, 640 308" fill="none" stroke="#64748b" stroke-width="1.8" marker-end="url(#arrowDark)"/>

  <!-- Editor_Reviewer -->
  <path d="M 695 306 C 790 348, 885 370, 936 416" fill="none" stroke="#2563eb" stroke-width="2.2" stroke-dasharray="6,4" marker-end="url(#arrowBlue)"/>
  <path d="M 966 418 C 915 365, 815 340, 722 308" fill="none" stroke="#d97706" stroke-width="2.2" marker-end="url(#arrowAmber)"/>

  <!-- Explicit Revision Loop Callout Banner below Writer & Editor -->
  <path d="M 950 554 C 950 598, 685 598, 685 556" fill="none" stroke="#d97706" stroke-width="2.2" stroke-dasharray="5,4" marker-end="url(#arrowAmber)"/>
  <rect x="692" y="574" width="250" height="28" rx="6" fill="#fffbeb" stroke="#f59e0b" stroke-width="1.2"/>
  <text x="817" y="592" text-anchor="middle" font-size="11.5" font-weight="600" fill="#b45309">Revision Loop (via Supervisor Router)</text>

  <!-- FINISH / END Node -->
  <rect x="92" y="618" width="220" height="50" rx="25" fill="#d1fae5" stroke="#059669" stroke-width="2.2" filter="url(#shadow)"/>
  <text x="202" y="648" text-anchor="middle" font-size="14" font-weight="700" fill="#065f46">FINISH / END (Approved)</text>
  <path d="M 370 272 C 60 290, 18 575, 88 638" fill="none" stroke="#059669" stroke-width="2.5" stroke-dasharray="7,4" marker-end="url(#arrowGreen)"/>
  <rect x="28" y="346" width="168" height="26" rx="6" fill="#ecfdf5" stroke="#10b981" stroke-width="1"/>
  <text x="112" y="363" text-anchor="middle" font-size="11.5" font-weight="600" fill="#047857">[review_status == approved]</text>

  <!-- Legend -->
  <rect x="370" y="622" width="702" height="46" rx="8" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>
  <line x1="390" y1="645" x2="430" y2="645" stroke="#2563eb" stroke-width="2.2" stroke-dasharray="6,4" marker-end="url(#arrowBlue)"/>
  <text x="438" y="649" font-size="12" fill="#334155">Conditional Edge (Supervisor Dispatch)</text>
  <line x1="668" y1="645" x2="708" y2="645" stroke="#64748b" stroke-width="1.8" marker-end="url(#arrowDark)"/>
  <text x="716" y="649" font-size="12" fill="#334155">Return Edge to Supervisor</text>
  <line x1="885" y1="645" x2="925" y2="645" stroke="#d97706" stroke-width="2.2" stroke-dasharray="5,4" marker-end="url(#arrowAmber)"/>
  <text x="933" y="649" font-size="12" fill="#334155">Feedback / Checkpointer</text>
</svg>
"""


def export_diagrams(assets_dir: Path, try_online_png: bool = True) -> dict[str, Path]:
    """Export LangGraph Mermaid definition, SVG diagram, and optional Mermaid PNG."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    graph = build_swarm_graph(interrupt_before_review=False)
    drawable = graph.get_graph()

    outputs: dict[str, Path] = {}

    # 1. Native LangGraph Mermaid source
    mermaid_code = drawable.draw_mermaid()
    mermaid_path = assets_dir / "swarm_graph.mmd"
    mermaid_path.write_text(mermaid_code, encoding="utf-8")
    outputs["mermaid"] = mermaid_path

    # 2. ASCII Topology representation (via grandalf)
    try:
        ascii_diagram = drawable.draw_ascii()
        ascii_path = assets_dir / "swarm_graph_ascii.txt"
        ascii_path.write_text(ascii_diagram, encoding="utf-8")
        outputs["ascii"] = ascii_path
    except Exception:
        pass

    # 3. High-resolution standalone SVG architecture diagram (works 100% offline & on GitHub)
    svg_path = assets_dir / "architecture_diagram.svg"
    svg_path.write_text(ARCHITECTURAL_SVG, encoding="utf-8")
    outputs["svg"] = svg_path

    # 4. Native LangGraph Mermaid PNG (uses mermaid.ink when network is reachable)
    if try_online_png:
        try:
            png_bytes = drawable.draw_mermaid_png()
            png_path = assets_dir / "langgraph_mermaid.png"
            png_path.write_bytes(png_bytes)
            outputs["png"] = png_path
        except Exception:
            pass

    return outputs


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    exported = export_diagrams(root / "assets", try_online_png=True)
    for kind, path in exported.items():
        print(f"Exported {kind}: {path}")
