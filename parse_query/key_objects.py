from cognitive_map.candidate_filtering import _candidate_ids
from cognitive_map.cognitive_map import DIMENSIONS, UNKNOWN, clean
from prompts.grounding import RETRY, key_object_prompt
from prompts.perception import SUBJECT_SYSTEM, subject_prompt
from utils.vlm_utils import _chat, extract_json


def _key_objects(client, model, query, parsed_query=None, categories=()):
    system, prompt = key_object_prompt(query, categories)
    for attempt in range(2):
        parsed = extract_json(_chat(client, model, system, prompt))
        if isinstance(parsed, dict):
            parsed = parsed.get("Objects", parsed.get("objects"))
        if isinstance(parsed, list) and parsed:
            items = []
            for obj in parsed:
                if not isinstance(obj, dict):
                    break
                category = obj.get("Category", obj.get("category"))
                if not isinstance(category, str) or clean(category) in UNKNOWN:
                    break
                attr = obj.get("Attribute", obj.get("attribute", ""))
                item = {"category": category.strip(), "attribute": attr if isinstance(attr, str) else ""}
                for name in DIMENSIONS:
                    value = obj.get(name, obj.get(name.lower()))
                    if isinstance(value, str) and clean(value) not in UNKNOWN:
                        item[name] = value
                items.append(item)
            if len(items) == len(parsed):
                return items
        prompt += RETRY
    if isinstance(parsed_query, dict) and parsed_query.get("Target"):
        items = []
        for role in ("Target", "Anchor"):
            raw = parsed_query.get(role)
            for text in raw if isinstance(raw, list) else [raw]:
                if isinstance(text, str) and clean(text) not in UNKNOWN:
                    items.append({"category": text.strip(), "attribute": ""})
            if role == "Target" and not items:
                break
        return items
    return []


def _subjects(query, table, client, model, object_names):
    if isinstance(object_names, (tuple, list)):
        names = [name.strip() for name in object_names if isinstance(name, str) and clean(name) not in UNKNOWN]
        if names:
            keys = [{"category": name} for name in names]
            return keys, _candidate_ids(table, keys) or set(table)
    vocabulary = sorted({item["category"] for item in table.values()})
    prompt = subject_prompt(query, vocabulary)
    data = extract_json(_chat(client, model, SUBJECT_SYSTEM, prompt))
    if not isinstance(data, dict) or not isinstance(data.get("Categories"), list):
        return [], set(table)
    keys = [{"category": name} for name in data["Categories"] if isinstance(name, str) and clean(name)]
    requested = {clean(k["category"]) for k in keys}
    if data.get("Scene") is not False or not requested or not requested <= {clean(v) for v in vocabulary}:
        return keys, set(table)
    return keys, _candidate_ids(table, keys)
