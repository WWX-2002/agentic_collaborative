if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.collaborative_loop import run_agentic_grounding
from inference.runner import Task, main
from parse_query.parse_nr3d import parse_queries


def format_result(row, **_):
    return {"easy": row.get("easy"), "view_dep": row.get("view_dep")}


TASK = Task("nr3d", parse_queries, run_agentic_grounding, format_result)


if __name__ == "__main__":
    main(TASK)
