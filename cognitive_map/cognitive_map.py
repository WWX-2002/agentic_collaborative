import math
import re


DIMENSIONS = ("Color", "Material", "Shape")
UNKNOWN = {"", "n a", "unknown", "unsure", "uncertain", "none", "null", "unspecified"}


def clean(value):
    return " ".join(re.findall(r"[^\W_]+", str(value or "").casefold()))


def instance_id(value):
    if isinstance(value, (int, str)) and re.fullmatch(r"[0-9]+", str(value).strip()):
        return int(value)
    return None


def _copy_scene_map(objects):
    table = {}
    for row in objects:
        i = int(row["bbox_id"])
        box = list(map(float, row["bbox_3d"]))
        if i in table or len(box) != 6 or not all(map(math.isfinite, box)) or min(box[3:]) < 0:
            raise ValueError(f"Invalid or duplicate scene instance {i}")
        table[i] = {"id": i, "category": str(row["target"]), "bbox_3d": box, "attributes": {}}
    return table


def _format_map(scene_map, candidate_ids):
    lines = []
    for object_id, item in scene_map.items():
        box = item["bbox_3d"]
        attrs = item["attributes"]
        attr_text = ", ".join(
            f"{name}={value.get('value', 'unknown')} (confidence {value.get('confidence', 0):.2f})"
            for name, value in sorted(attrs.items())
        ) or "not yet observed"
        marker = "CANDIDATE" if object_id in candidate_ids else "scene"
        lines.append(
            f"ID {object_id} [{marker}], category={item['category']}, attributes={attr_text}, "
            f"center=({box[0]:.2f},{box[1]:.2f},{box[2]:.2f}), "
            f"size=({box[3]:.2f},{box[4]:.2f},{box[5]:.2f})"
        )
    return "\n".join(lines)
