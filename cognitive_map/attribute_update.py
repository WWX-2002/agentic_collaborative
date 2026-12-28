from .cognitive_map import DIMENSIONS, UNKNOWN, clean, instance_id


def _update_attributes(scene_map, perception, observed_ids=None):
    updates = perception.get("Attributes", perception.get("attributes", []))
    if not isinstance(updates, list):
        return
    for update in updates:
        if not isinstance(update, dict):
            continue
        i = instance_id(update.get("ID", update.get("id")))
        if i not in scene_map or (observed_ids is not None and i not in observed_ids):
            continue
        attrs = scene_map[i]["attributes"]
        for name in DIMENSIONS:
            value = update.get(name, update.get(name.lower()))
            confidence = update.get(name + "_conf", update.get(name.lower()+"_conf",
                                    update.get(name.lower()+"_confidence")))
            if not isinstance(value, str) or clean(value) in UNKNOWN or isinstance(confidence, bool):
                continue
            try:
                score = float(confidence)
            except (TypeError, ValueError, OverflowError):
                continue
            if not 0 <= score <= 1:
                continue
            if name not in attrs or score > attrs[name]["confidence"]:
                attrs[name] = {"value": value.strip(), "confidence": score}


def merge_feedback(reply, active):
    raw = reply.get("Feedback", reply.get("feedback", []))
    errors, keep, guidance = set(), set(), []
    for record in raw if isinstance(raw, list) else [raw]:
        if not isinstance(record, dict):
            continue
        for field, alt, dest in (("Error_ID", "error_ids", errors), ("Keep_ID", "Candidate_IDs", keep)):
            values = record.get(field, record.get(alt, []))
            for value in values if isinstance(values, list) else [values]:
                i = instance_id(value)
                if i in active:
                    dest.add(i)
        text = record.get("Guidance", record.get("guidance"))
        if isinstance(text, str) and text.strip() and text.strip() not in guidance:
            guidance.append(text.strip())
    return {"Error_ID": sorted(errors), "Keep_ID": sorted(keep), "Guidance": " ".join(guidance)}
