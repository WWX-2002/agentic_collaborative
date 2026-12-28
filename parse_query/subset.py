import csv
import re
from pathlib import Path


LABELS = {
    "scanrefer": {"unique": "is_unique_scanrefer"},
    "nr3d": {"easy": "is_easy_referit3d", "view_dep": "is_vd_referit3d"},
}
IDENTIFIERS = ("ann_id", "item_id", "stimulus_id", "assignmentid", "query_id")


def load_subset(csv_path, dataset):
    if dataset not in LABELS:
        raise ValueError(f"Unsupported dataset: {dataset}")
    labels = LABELS[dataset]
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames or []
        missing = {"scan_id", "target_id", "utterance", *labels.values()} - set(columns)
        if missing or len(columns) != len(set(columns)):
            raise ValueError(f"{csv_path}: duplicate columns or missing fields {sorted(missing)}")
        rows = list(reader)
    if len(rows) != 250:
        raise ValueError(f"{csv_path}: expected 250 queries, found {len(rows)}")

    all_labels = {column for names in LABELS.values() for column in names.values()}
    inferred = "nr3d" if "stimulus_id" in columns else "scanrefer"
    grouped, seen = {}, set()
    for i, row in enumerate(rows):
        where = f"{csv_path}, row {i + 2}"
        if None in row or None in row.values():
            raise ValueError(f"{where}: wrong number of fields")
        source = row.get("dataset", "").strip().lower()
        if not source and all_labels.issubset(columns):
            source = inferred
        if source and source != dataset:
            raise ValueError(f"{where}: wrong dataset, expected {dataset}, found {source}")
        scene, target = row["scan_id"].strip(), row["target_id"].strip()
        text = row["utterance"].strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]+", scene) or not re.fullmatch(r"[0-9]+", target):
            raise ValueError(f"{where}: invalid scan_id or target_id")
        key = (scene, int(target), text)
        if not text or key in seen:
            raise ValueError(f"{where}: empty or duplicate query")
        seen.add(key)
        item = {name: row[name] for name in IDENTIFIERS if row.get(name)}
        item.update(scan_id=scene, target_id=int(target), caption=text, subset_index=i)
        for name, column in labels.items():
            value = row[column].strip().lower()
            if value not in {"true", "false", "0", "1"}:
                raise ValueError(f"{where}: invalid {column}")
            item[name] = value in {"true", "1"}
        grouped.setdefault(scene, []).append(item)
    return grouped
