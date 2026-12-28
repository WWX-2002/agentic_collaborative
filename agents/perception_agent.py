import re

from cognitive_map.cognitive_map import instance_id
from prompts.grounding import PERCEPTION_SYSTEM, budget_prompt, grounding_prompt
from prompts.perception import TASKS, answer_prompt
from utils.vlm_utils import _chat, extract_json


PERCEPTION_MODEL = "gpt-4o-2024-08-06"


def perceive_grounding(client, model, query, scene_map, candidates, targets, keys, images,
                       feedback, round_number, max_rounds):
    prompt = grounding_prompt(query, scene_map, candidates, targets, keys, feedback, round_number, max_rounds)
    text = _chat(client, model, PERCEPTION_SYSTEM, prompt, images)
    data = extract_json(text)
    return data if isinstance(data, dict) else {"invalid_response": text}


def _checks(reply, proposed, eligible):
    valid = proposed in eligible
    id_only = set(reply) in ({"ID"}, {"id"})
    checks = {}
    for name in ("Attribute_conformity", "Spatial_consistency", "Observation_sufficiency"):
        decision = reply.get(name, reply.get(name.lower()))
        checks[name.lower()] = valid and (id_only or decision is True)
    return checks, "id_only" if id_only else "structured"


def _budget_answer(client, model, query, table, active, remaining, images, feedback, counts, proposals,
                   focus_ids):
    supported = {i for i in remaining if counts[i]}
    if not supported:
        return None, "No remaining target has visual support.", "no_evidence"
    fallback = {i for i in supported if i in focus_ids or proposals[i]}
    if len(supported) == 1 and fallback:
        return next(iter(supported)), "Only one visually supported target remains when observations end.", "single"
    prompt = budget_prompt(query, table, active, supported, feedback)
    reply = extract_json(_chat(client, model, PERCEPTION_SYSTEM, prompt, images))
    if isinstance(reply, dict):
        choice = instance_id(reply.get("ID"))
        if choice in supported:
            return choice, str(reply.get("Explanation", "")), "model"
    if not fallback:
        return None, "Only context objects were observed and no valid answer was supplied.", "no_evidence"
    choice = max(sorted(fallback), key=lambda i: (proposals[i], counts[i]))
    return choice, "Final model output invalid. Ranked by prior proposals and visible views.", "ranked"


def _parse_reply(text, task):
    data = extract_json(text)
    if isinstance(data, dict):
        return data
    prefix = {"scanqa": "answer", "dialog": "Response", "task_decomposition": "Next Action"}[task]
    answer = re.search(rf"^[ \t'\"*]*{prefix}[ \t]*:[ \t]*([^\r\n]+)", text, re.I | re.M)
    if not answer or not answer[1].strip():
        return {}
    reason = re.search(r"^[ \t]*(?:explanation|reasoning)\s*:\s*(.+)", text, re.I | re.M)
    return {"Answer": answer[1].strip(), "Explanation": reason[1].strip() if reason else "",
            "Attribute_conformity": True, "Spatial_consistency": True, "Observation_sufficiency": True}


def perceive_answer(client, model, task, request, table, active, feedback, images, index, limit):
    prompt = answer_prompt(request, table, active, feedback, index, limit)
    return _parse_reply(_chat(client, model, TASKS[task].SYSTEM, prompt, images), task)


def _answer(reply, task):
    value = reply.get("Answer", reply.get("answer"))
    if task == "scanqa" and type(value) is int:
        return str(value)
    if task == "task_decomposition" and isinstance(value, list) and all(
            isinstance(step, str) and step.strip() for step in value):
        value = "\n".join(f"{i}. {step.strip()}" for i, step in enumerate(value, 1))
    return value.strip() if isinstance(value, str) and value.strip() else None
