import csv
from collections import Counter

from utils.data_utils import load_json
from .subset import IDENTIFIERS


def parse_queries(source, selected=None):
    grouped = {}
    for row in load_json(source):
        room = row["scene_id"]
        if selected is not None and room not in selected:
            continue
        item = {key: row[key] for key in IDENTIFIERS if key in row}
        item.update(scan_id=room, target_id=int(row["object_id"]), caption=row["description"])
        grouped.setdefault(room, []).append(item)
    return grouped


def load_class_ids(label_map_file):
    with label_map_file.open(encoding="utf-8") as stream:
        return {r["raw_category"]: int(r["nyu40id"]) for r in csv.DictReader(stream, delimiter="\t")}


def mark_unique(rows, boxes, labels):
    classes = {i: labels.get(box["target"], 0) for i, box in boxes.items()}
    counts = Counter(classes.values())
    for row in rows:
        row["unique"] = counts[classes[row["target_id"]]] == 1
