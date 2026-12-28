from .cognitive_map import DIMENSIONS, UNKNOWN, clean


SPELLING = {"wooden": "wood", "metallic": "metal", "circular": "round",
            "rectangle": "rectangular", "grey": "gray"}
TERMS = {
    "Color": set("red orange yellow green blue purple pink brown black white gray beige gold silver tan teal "
                 "navy maroon cyan magenta cream violet bronze olive turquoise burgundy multicolored".split()),
    "Material": set("wood metal plastic glass leather fabric stone marble ceramic rubber steel cotton "
                    "aluminum concrete cardboard chrome paper wicker brick cloth foam velvet".split()),
    "Shape": set("round square rectangular oval curved cylindrical triangular flat cube spherical".split()),
}


def _category_match(first, second):
    return bool(clean(first)) and clean(first) == clean(second)


def _canonical(value):
    return " ".join(SPELLING.get(word, word) for word in clean(value).split())


def _requested(key):
    requested = {d: _canonical(key[d]) for d in DIMENSIONS if clean(key.get(d)) not in UNKNOWN}
    text = _canonical(key.get("attribute"))
    if not text or {"or", "not", "no", "without"} & set(text.split()):
        return requested
    words = text.split()
    for dimension, terms in TERMS.items():
        if dimension in requested:
            continue
        values = []
        for i, word in enumerate(words):
            if word in terms:
                if dimension == "Color" and i and words[i - 1] in {"light", "dark", "bright", "pale"}:
                    values.append(words[i - 1])
                values.append(word)
        if values:
            requested[dimension] = " ".join(values)
    return requested


def _attribute_conflict(query_attribute, observed_attributes, confidence_threshold=0.0):
    key = query_attribute if isinstance(query_attribute, dict) else {"attribute": query_attribute}
    for dimension, wanted in _requested(key).items():
        entry = observed_attributes.get(dimension)
        if not entry or clean(entry["value"]) in UNKNOWN or entry["confidence"] < confidence_threshold:
            continue
        if _canonical(entry["value"]) != wanted:
            return True
    return False


def _matches(row, key):
    return (_category_match(row["category"], key["category"])
            and not _attribute_conflict(key, row["attributes"]))


def _candidate_ids(scene_map, key_objects):
    return {i for i, row in scene_map.items() if any(_matches(row, key) for key in key_objects)}


def refine_candidates(active, targets, feedback):
    active = active.difference(feedback["Error_ID"])
    targets = targets & active
    if feedback["Keep_ID"]:
        targets.intersection_update(feedback["Keep_ID"])
    return active, targets
