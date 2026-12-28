if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.collaborative_loop import run_qa
from inference.runner import Task, main
from parse_query.parse_scanqa import parse_queries


def format_result(row, *, room, answer):
    return {"scan_id": room, "pred_answer": answer}


TASK = Task("scanqa", parse_queries, run_qa, format_result)


if __name__ == "__main__":
    main(TASK)
