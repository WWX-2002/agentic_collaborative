import argparse
import json
from collections import Counter
from math import isfinite, prod
from pathlib import Path


def _box(values):
    try:
        if values is None or len(values) != 6:
            return None
        box = tuple(float(x) for x in values)
    except (TypeError, ValueError, OverflowError):
        return None
    if all(map(isfinite, box)) and min(box[3:]) > 0:
        return box
    return None


def calc_iou(box_a, box_b):
    a, b = _box(box_a), _box(box_b)
    if a is None or b is None:
        return 0.0
    overlap = 1.0
    for axis in range(3):
        ra, rb = a[axis + 3] / 2, b[axis + 3] / 2
        low = max(a[axis] - ra, b[axis] - rb)
        high = min(a[axis] + ra, b[axis] + rb)
        if high <= low:
            return 0.0
        overlap *= high - low
    union = prod(a[3:]) + prod(b[3:]) - overlap
    return min(1.0, overlap / union) if union > 0 else 0.0


def predictions(pred_dir):
    paths = sorted(Path(pred_dir).glob("*.json"))
    if not paths:
        raise ValueError(f"No prediction JSON files found in {pred_dir}")
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            rows = json.load(stream)
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            raise ValueError(f"Expected a JSON array of predictions in {path}")
        yield from rows


def evaluate(pred_dir, dataset):
    counts, correct = Counter(), Counter()
    metrics = ["Acc@25", "Acc@50"]
    if dataset == "scanrefer":
        metrics += ["Unique@25", "Multiple@25", "Unique@50", "Multiple@50"]
    else:
        metrics += ["ID accuracy", "Easy", "Hard", "Dep", "Indep"]

    def record(label, hit):
        counts[label] += 1
        correct[label] += int(hit)

    total = 0
    for row in predictions(pred_dir):
        total += 1
        if dataset == "nr3d":
            gt = row.get("gt_id", row.get("gt"))
            if gt is not None:
                pred = row.get("predicted_id")
                hit = pred is not None and str(pred) == str(gt)
                record("ID accuracy", hit)
                if row.get("easy") is not None:
                    record("Easy" if row["easy"] else "Hard", hit)
                if row.get("view_dep") is not None:
                    record("Dep" if row["view_dep"] else "Indep", hit)
            if row.get("gt_bbox") is None and gt is not None:
                continue

        if _box(row.get("gt_bbox")) is None:
            raise ValueError(f"Missing or invalid gt_bbox in prediction {total}")
        iou = calc_iou(row["gt_bbox"], row.get("pred_bbox"))
        for level in (25, 50):
            hit = iou >= level / 100
            record(f"Acc@{level}", hit)
            if dataset == "scanrefer" and row.get("unique") is not None:
                group = "Unique" if row["unique"] else "Multiple"
                record(f"{group}@{level}", hit)

    if not total:
        raise ValueError(f"No predictions in {pred_dir}")
    print(f"Queries: {total}")
    for metric in metrics:
        n, k = counts[metric], correct[metric]
        score = f"{k / n:.2%}" if n else "N/A"
        print(f"{metric:<15} {score:>7}   {k} / {n}")


def run_cli(dataset):
    parser = argparse.ArgumentParser(description=f"Evaluate {dataset} predictions.")
    parser.add_argument("--pred_dir", default=f"outputs/{dataset}/pred",
                        help="Directory of per-scene prediction JSON files")
    args = parser.parse_args()
    try:
        evaluate(args.pred_dir, dataset)
    except (OSError, ValueError) as error:
        parser.error(str(error))
