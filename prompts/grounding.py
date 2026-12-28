import json

from cognitive_map.cognitive_map import _format_map


RETRY = "\nThe previous output was malformed. Supply a nonempty array with the target FIRST."


def key_object_prompt(query, categories):
    system = ("Identify every explicit and implicit key object in a referring expression. "
              "Put the single referred object first, then spatial references. Return a JSON array only.")
    prompt = (
        'Use {"Category":"short noun phrase","Attribute":"only explicitly stated properties",'
        '"Color":"","Material":"","Shape":""} for each object. Do not invent attributes. '
        'Use the exact scene category when semantically equivalent, otherwise preserve the noun. '
        'Do not turn spatial relations into appearance attributes. Include architectural references such as walls. '
        'Example: "the red wooden chair by the wall" -> '
        '[{"Category":"chair","Attribute":"red and wooden","Color":"red","Material":"wood","Shape":""},'
        '{"Category":"wall","Attribute":"","Color":"","Material":"","Shape":""}].\n'
        f'Scene vocabulary: {json.dumps(sorted(set(categories)))}\nQuery: {query}'
    )
    return system, prompt


PERCEPTION_SYSTEM = (
    "You are the Perception Agent for zero-shot 3D grounding. Use stable instance IDs. "
    "Read actual image annotations, not the planner's predictions. Return only a JSON object."
)


def grounding_prompt(query, scene_map, candidates, targets, keys, feedback, round_number, max_rounds):
    return (
        "Prioritize real RGB images for color, material and shape, and rendered views for spatial "
        "relations. Use XYZ coordinates in metres, Z up. Report only attributes directly seen on "
        "annotated instances in these views, each with its own confidence in [0,1]. Omit uncertain or unknown properties and request a closer view instead. "
        "Verify all three criteria independently for one target: (1) the stated attributes match, "
        "(2) each requested spatial relationship to the reference objects holds, and "
        "(3) the observations distinguish it from alternatives. A criterion with no constraint is true. "
        "If any check fails, identify proven mismatches only in Error_ID and request specific new "
        "observations in Guidance. Missing evidence alone is not a mismatch. Do not reject anchors "
        "just because they are not targets. ID may be null. On the last round include a best-supported "
        "provisional ID if possible, without changing a failed check to true.\n"
        'Response schema: {"ID":null,"Attribute_conformity":false,"Spatial_consistency":false,'
        '"Observation_sufficiency":false,"Sufficient":false,"Attributes":['
        '{"ID":1,"Color":"red","Color_conf":0.9,"Material":"wood","Material_conf":0.8,'
        '"Shape":"round","Shape_conf":0.7}],"Feedback":[{"Error_ID":[],"Guidance":""}],'
        '"Explanation":"brief evidence"}. Replace all example values. Only use an eligible target ID.\n'
        f"Round {round_number} of {max_rounds}. Query: {query}\n"
        f"Key objects (target first): {json.dumps(keys)}\nEligible target IDs: {sorted(targets)}\n"
        f"Previous feedback: {json.dumps(feedback)}\n"
        f"Candidate map:\n{_format_map({i: scene_map[i] for i in sorted(candidates)}, candidates)}"
    )


def budget_prompt(query, table, active, supported, feedback):
    return (
        "The observation budget is exhausted. Select the best-supported eligible ID using the "
        "last annotated views and the accumulated attributes. This is a provisional decision. "
        'Return {"ID":integer,"Explanation":"brief supporting evidence"}.\n'
        f"Query: {query}\nEligible IDs: {sorted(supported)}\nLast feedback: {json.dumps(feedback)}\n"
        f"{_format_map({i: table[i] for i in sorted(active)}, active)}"
    )


def followup_prompt(missing, targets):
    return f"Resolve {missing} for eligible targets {sorted(targets)}. Seek new views."
