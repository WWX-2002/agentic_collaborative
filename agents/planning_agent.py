import math
import warnings

import numpy as np

from cognitive_map.candidate_filtering import _category_match
from cognitive_map.cognitive_map import instance_id
from prompts.planning import PLANNER_SYSTEM, camera_request, planning_prompt
from utils.camera_utils import _camera_height, _pose, _scene_extent
from utils.vlm_utils import _chat, extract_json


PLANNING_MODEL = "Qwen2.5-VL-72B-Instruct"


def _xy(point):
    if not isinstance(point, (list, tuple, np.ndarray)) or len(point) != 2:
        raise ValueError("Expected an XY pair")
    result = list(map(float, point))
    if not all(map(math.isfinite, result)):
        raise ValueError("Non-finite coordinates")
    return result


def _ids(values):
    ids = {instance_id(v) for v in values} if isinstance(values, list) else set()
    if not ids or None in ids:
        raise ValueError("Expected a nonempty list of integer Visible_ids")
    return sorted(ids)


def _similar(first, second):
    return (math.dist(first["position"][:2], second["position"][:2]) < 0.15 and
            math.dist(first["look_at"][:2], second["look_at"][:2]) < 0.15 and
            (second.get("look_at_z") is None or
             abs(first["look_at_z"] - second["look_at_z"]) < 0.15))


def _in_frame(view, center, ids, xyz):
    eye, rotation = _pose(view, center)
    x, y, z = ((xyz - eye) @ rotation).T
    keep = (z > 0) & (np.abs(x) < z) & (np.abs(y) < z)
    return [instance for instance, valid in zip(ids, keep) if valid]


def _plan_viewpoints(client, model, query, scene_map, candidate_ids, key_objects,
                     feedback, bev_path, round_index, count, bev_context=None,
                     previous_views=(), eligible_targets=None, scene_center=None, camera_z_offset=1.5):
    ids = sorted(candidate_ids)
    if not ids or count < 1:
        return []
    context = bev_context or {}
    center = scene_center if scene_center is not None else context.get("scene_center")
    if center is None:
        center, _ = _scene_extent(scene_map)
    eye_z = _camera_height(center, camera_z_offset)
    scene_map = {i: scene_map[i] for i in ids}
    xyz = np.array([scene_map[i]["bbox_3d"][:3] for i in ids], dtype=float)
    grid_size = context.get("grid_size", 16)
    if bev_context:
        objects = [entry for entry in context["id_result"] if int(entry["Object_ID"]) in candidate_ids]
    else:
        objects = [{"Object_ID": i, "xy": scene_map[i]["bbox_3d"][:2]} for i in ids]
    locations = {int(entry["Object_ID"]): entry["xy"] for entry in objects}
    accepted = []
    rejected = []
    known = list(previous_views)
    cache = {}

    def get_world(point):
        if not bev_context:
            return point
        if not all(0 <= x <= grid_size for x in point):
            raise ValueError("Position outside BEV")
        key = tuple(point)
        if key not in cache:
            cache[key] = context["map_grid_position"](point)
        return _xy(cache[key])

    def make_view(position, focus, source, reasoning, expected=None):
        world = get_world(position)
        box = scene_map[focus]["bbox_3d"]
        if math.dist(world, box[:2]) < 0.1:
            raise ValueError("Position coincides with Look_at")
        view = {"look_at_id": focus, "look_at": box[:2], "look_at_z": box[2], "eye_z": eye_z,
                "position": world, "plan_source": source, "reasoning": reasoning}
        if bev_context:
            view.update(grid_position=position, grid_look_at=locations[focus])
        if any(_similar(view, other) for other in known):
            raise ValueError("Repeated pose")
        possible = _in_frame(view, center, ids, xyz)
        if expected is not None and (focus not in expected or not set(expected).issubset(possible)):
            raise ValueError("Visible_ids must contain the focus and lie in the camera frustum")
        view["visible_ids"] = expected if expected is not None else possible
        return view

    targets = set(ids)
    if eligible_targets is not None:
        targets.intersection_update(eligible_targets)
    focus_ids = {i for i in targets if key_objects
                 and _category_match(scene_map[i]["category"], key_objects[0]["category"])}
    anchors = {i for i in ids if any(_category_match(scene_map[i]["category"], key["category"])
                                    for key in key_objects[1:])}

    def joint(visible):
        return any(i != j for i in focus_ids.intersection(visible) for j in anchors.intersection(visible))

    prompt = planning_prompt(round_index, query, key_objects, feedback, targets, anchors,
                             objects, scene_map, candidate_ids, context)
    needs_relation = count > 1 and joint(ids)
    for attempt in range(2 if bev_context else 1):
        extra = camera_request(count - len(accepted), known, rejected)
        parsed = extract_json(_chat(client, model, PLANNER_SYSTEM, prompt + extra, [bev_path]))
        raw_views = parsed.get("Cameras", parsed.get("cameras")) if isinstance(parsed, dict) else None
        if not isinstance(raw_views, list) or not raw_views:
            rejected.append("Empty or malformed Cameras list")
            continue
        for raw in raw_views:
            if not isinstance(raw, dict):
                rejected.append("Expected a camera object")
                continue
            try:
                position = _xy(raw.get("Position", raw.get("position")))
                look = _xy(raw.get("Look_at", raw.get("look_at")))
                if bev_context and not all(0 <= x <= grid_size for x in look):
                    raise ValueError("Look_at outside BEV")
                claimed = raw.get("Visible_ids", raw.get("visible_ids"))
                if claimed is not None or "valid_grid_positions" in context:
                    claimed = _ids(claimed)
                    if not set(claimed).issubset(candidate_ids):
                        raise ValueError("Unknown candidate in Visible_ids")
                eligible = [i for i in locations if claimed is None or i in claimed]
                focus = min(eligible, key=lambda i: math.dist(look, locations[i]), default=None)
                if focus is None or math.dist(look, locations[focus]) > 0.75:
                    raise ValueError("Look_at must match a labeled candidate")
                view = make_view(position, focus, "replan" if attempt else "planner",
                                 str(raw.get("Reasoning", raw.get("reasoning", ""))), claimed)
            except (ValueError, TypeError, OverflowError) as exc:
                rejected.append(str(exc))
                continue
            if (needs_relation and len(accepted) == count - 1 and
                    not any(joint(v["visible_ids"]) for v in accepted + [view])):
                rejected.append("Include a co-visible camera for multiple candidates")
                continue
            accepted.append(view)
            known.append(view)
            if len(accepted) == count:
                break
        if len(accepted) == count:
            break
        rejected.append("Too few valid cameras")

    if len(accepted) < count:
        if bev_context:
            cells = context.get("valid_grid_positions")
            if cells is None:
                cells = [[x + .5, y + .5] for x in range(grid_size) for y in range(grid_size)]
        else:
            boxes = np.asarray([o["bbox_3d"] for o in scene_map.values()], dtype=float)
            xy, half = boxes[:, :2], boxes[:, 3:5] / 2
            xx, yy = np.linspace((xy-half).min(0), (xy+half).max(0), 8).T
            cells = [[float(x), float(y)] for x in xx for y in yy]
        _fill_from_geometry(accepted, known, count, locations, cells, make_view, get_world, scene_map,
                            focus_ids or targets, joint, needs_relation)

    if needs_relation and not any(joint(v["visible_ids"]) for v in accepted):
        rejected.append("No supported co-visible pose")
    if len(accepted) < count:
        rejected.append(f"Only {len(accepted)}/{count} supported distinct poses")
        warnings.warn(rejected[-1], RuntimeWarning, stacklevel=2)
    for view in accepted:
        view["plan_note"] = "; ".join(sorted(set(rejected)))
    return accepted


def _fill_from_geometry(accepted, known, count, locations, cells, make_view, get_world, scene_map,
                        targets, joint, needs_relation):
    valid = []
    for cell in cells:
        try:
            position = _xy(cell)
            world = get_world(position)
        except (ValueError, TypeError):
            continue
        valid.append((position, world))
    if not valid:
        return

    pool = []
    for focus in locations:
        box = scene_map[focus]["bbox_3d"]
        bins = {}
        for cell, world in valid:
            dx, dy = world[0] - box[0], world[1] - box[1]
            distance = math.hypot(dx, dy)
            if distance < 0.1:
                continue
            angle = math.floor(math.atan2(dy, dx) * 4 / math.pi)
            bins.setdefault(angle, []).append((distance, cell))
        for sector in bins.values():
            sector.sort(key=lambda item: item[0])
            per_sector = max(2, math.ceil(count / len(locations)))
            accepted_in_sector = 0
            for distance, cell in [sector[-1], *sector[:-1]]:
                try:
                    view = make_view(cell, focus, "geometry", "Candidate coverage from valid cells")
                except ValueError:
                    continue
                pool.append((distance, view))
                accepted_in_sector += 1
                if accepted_in_sector >= per_sector:
                    break

    while len(accepted) < count and pool:
        covered = {v["look_at_id"] for v in accepted}
        missing_relation = needs_relation and not any(joint(v["visible_ids"]) for v in accepted)
        relation = len(locations) > 1 and (len(accepted) % 2 == 1 or
                                          (missing_relation and len(accepted) == count - 1))

        def score(entry):
            distance, view = entry
            coverage = len(view["visible_ids"]) if relation else 0
            focus = view["look_at_id"]
            novelty = min((math.dist(view["position"], v["position"]) / distance
                           for v in known if v.get("look_at_id") == focus), default=1.0)
            return (relation and joint(view["visible_ids"]), focus not in covered,
                    focus in targets, coverage, min(novelty, 1.0), -distance)

        _, choice = max(pool, key=score)
        choice["reasoning"] = ("Co-visible relation view" if relation and len(choice["visible_ids"]) > 1
                               else "Near view of a candidate")
        accepted.append(choice)
        known.append(choice)
        pool = [(d, v) for d, v in pool if not _similar(v, choice)]
