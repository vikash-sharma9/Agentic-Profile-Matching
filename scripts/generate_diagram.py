"""Generate a visual state-machine diagram of the matching agent's LangGraph
workflow (a required deliverable). Saves both the raw Mermaid source (always
works, no network needed) and a rendered PNG (best-effort, needs internet
access to the mermaid.ink rendering service).

Usage:
    python scripts/generate_diagram.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matching_agent as agent  # noqa: E402

DOCS_DIR = ROOT / "docs"


def main() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    graph = agent.build_graph()
    drawable = graph.get_graph()

    mermaid_source = drawable.draw_mermaid()
    mermaid_path = DOCS_DIR / "state_graph.mmd"
    mermaid_path.write_text(mermaid_source, encoding="utf-8")
    print(f"Wrote Mermaid source to {mermaid_path.relative_to(ROOT)}")

    try:
        png_bytes = drawable.draw_mermaid_png()
        png_path = DOCS_DIR / "state_graph.png"
        png_path.write_bytes(png_bytes)
        print(f"Wrote PNG diagram to {png_path.relative_to(ROOT)}")
    except Exception as exc:
        print(f"Skipped PNG render (needs internet access to mermaid.ink): {exc}")
        print("The .mmd file above can still be pasted into https://mermaid.live to view/export it.")


if __name__ == "__main__":
    main()
