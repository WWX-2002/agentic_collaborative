import json

from cognitive_map.cognitive_map import _format_map
from . import assisted_dialog, scanqa, task_decomposition


TASKS = {
    "scanqa": scanqa,
    "dialog": assisted_dialog,
    "task_decomposition": task_decomposition,
}
SUBJECT_SYSTEM = "Identify relevant objects in a 3D scene."
FOLLOWUP = "Seek new views to support a complete textual answer."


def task_request(task, query):
    return f"{TASKS[task].INSTRUCTION}\nRequest: {query}"


def subject_prompt(query, vocabulary):
    return (
        "Select the scene categories needed to answer the request, including reference objects. "
        "Set Scene to true for room-wide questions or if the answer may involve other categories. "
        'Return {"Categories":["category"],"Scene":false} as JSON.\n'
        f"Categories: {json.dumps(vocabulary)}\n{query}"
    )


def answer_prompt(request, table, active, feedback, index, limit):
    return (
        f"Round {index + 1} of {limit}. {request}\n"
        "Use real views for appearance and rendered views for spatial relations. Use stable IDs "
        "to distinguish instances across views, and count each instance only once. "
        "Write a textual Answer without internal IDs. Verify that the relevant attributes and "
        "spatial constraints hold and that the views provide enough evidence. Treat an inapplicable "
        "constraint as satisfied. If needed, request specific new views in Guidance and list only "
        "proven mismatches in Error_ID. Report only attributes seen on annotated instances, "
        "each with its own confidence from 0 to 1. On the final round supply the best supported "
        "answer if possible, keeping any failed checks false. Return JSON with this schema:\n"
        '{"Answer":null,"Attribute_conformity":false,"Spatial_consistency":false,'
        '"Observation_sufficiency":false,"Explanation":"brief evidence",'
        '"Attributes":[],"Feedback":[{"Error_ID":[],"Guidance":""}]}. '
        "Each Attributes entry contains ID and the observed Color, Material or Shape, "
        "with corresponding Color_conf, Material_conf or Shape_conf values.\n"
        f"Previous feedback: {json.dumps(feedback, ensure_ascii=False)}\n"
        f"Scene map in metres, Z up:\n{_format_map({i: table[i] for i in sorted(active)}, active)}"
    )
