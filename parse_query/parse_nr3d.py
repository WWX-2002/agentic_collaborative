import json
from pathlib import Path

from .subset import IDENTIFIERS


VIEW_WORDS = {"front", "behind", "back", "right", "left", "facing", "leftmost",
              "rightmost", "looking", "across"}


def parse_queries(source, selected=None):
    grouped = {}
    with Path(source).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            room = row["scan_id"]
            if selected is not None and room not in selected:
                continue
            item = {key: row[key] for key in IDENTIFIERS if key in row}
            item.update(scan_id=room, target_id=int(row["target_id"]), caption=row["utterance"],
                        easy=int(row["stimulus_id"].split("-", 3)[2]) <= 2,
                        view_dep=not VIEW_WORDS.isdisjoint(row["tokens"]))
            grouped.setdefault(room, []).append(item)
    return grouped
