import json

from cognitive_map.cognitive_map import _format_map


PLANNER_SYSTEM = (
    "You are the Planning Agent. Read the labeled bird's-eye view (BEV) and "
    "candidate map. Plan new, diverse observations that resolve the query. "
    "Follow the Perception Agent's feedback. Return only a JSON object."
)


def _short_history(views):
    return [{"Position": view.get("grid_position") or view["position"],
             "Look_at": view.get("grid_look_at") or view["look_at"],
             "Observed_ids": view.get("observed_ids", view.get("visible_ids", []))}
            for view in views]


def planning_prompt(round_index, query, key_objects, feedback, targets, anchors, objects,
                    scene_map, candidate_ids, context):
    if context:
        grid_size = context.get("grid_size", 16)
        system = (f"Grid coordinates from 0 to {grid_size}, X right, Y down. "
                  "Use a walkable, nonempty floor cell for Position.")
    else:
        system = "Use world XY coordinates in metres."
    if context.get("valid_grid_positions"):
        system += " Supported floor samples (XY): " + json.dumps(context["valid_grid_positions"])
    return (
        f"Round {round_index + 1}. Query: {query}\nKey objects: {json.dumps(key_objects)}\n"
        f"Perception feedback: {json.dumps(feedback, ensure_ascii=False)}\n"
        f"Target candidates: {sorted(targets)}. References: {sorted(anchors)}.\n"
        f"Candidate IDs and coordinates: {json.dumps(objects)}\n{system} "
        "Set Look_at to one listed candidate location. Include the focus in Visible_ids. "
        "Select close positions for uncertain appearance and co-visible views for relations. "
        "Cover different candidates and bearings. Avoid previous poses, walls and furniture. "
        'Return {"Cameras":[{"Position":[x,y],"Look_at":[x,y],"Visible_ids":[id1,id2],'
        '"Reasoning":"brief purpose of the view"}]}.\n'
        f"Current scene map:\n{_format_map(scene_map, candidate_ids)}"
    )


def camera_request(remaining, known, rejected):
    extra = (f"\nProvide exactly {remaining} additional cameras. "
             f"Previous or accepted cameras: {json.dumps(_short_history(known))}")
    if rejected:
        extra += "\nCorrect these issues: " + "; ".join(sorted(set(rejected)))
    return extra
