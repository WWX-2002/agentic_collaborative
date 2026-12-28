if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.collaborative_loop import run_agentic_grounding
from eval.utils import calc_iou
from inference.runner import Task, main
from parse_query.parse_scanrefer import parse_queries


def format_result(row, *, gt_bbox, pred_bbox):
    return {"unique": row.get("unique"), "iou": calc_iou(gt_bbox, pred_bbox)}


TASK = Task("scanrefer", parse_queries, run_agentic_grounding, format_result)


if __name__ == "__main__":
    main(TASK)
