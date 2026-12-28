import os
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from cognitive_map.attribute_update import _update_attributes, merge_feedback
from cognitive_map.candidate_filtering import _candidate_ids, refine_candidates
from cognitive_map.cognitive_map import _copy_scene_map, instance_id
from parse_query.key_objects import _key_objects, _subjects
from prompts.grounding import followup_prompt
from prompts.perception import FOLLOWUP, TASKS, task_request
from rendering.observations import observe
from rendering.projection_BEV import _build_bev
from utils.camera_utils import _scene_extent
from .perception_agent import (
    PERCEPTION_MODEL, _answer, _budget_answer, _checks, perceive_answer, perceive_grounding,
)
from .planning_agent import _plan_viewpoints


@dataclass
class _ViewSession:
    objects: list
    table: dict
    center: np.ndarray
    cloud: Optional[np.ndarray]
    frames: list
    renderer: Optional[Callable]
    bev_callback: Optional[Callable]
    image_size: int
    views_per_round: int
    pose_threshold: float
    pose_theta: Optional[float]
    pose_d: Optional[float]
    camera_z_offset: float
    history: list = field(default_factory=list, init=False)

    def collect(self, client, model, query, keys, active, feedback, index, directory, targets=None):
        os.makedirs(directory, exist_ok=True)
        context = None
        if self.bev_callback and self.cloud is not None:
            rows = [row for row in self.objects if int(row["bbox_id"]) in active]
            context = self.bev_callback(self.objects, rows, self.center, self.cloud, directory, self.image_size)
        if context:
            bev = context["image_path"]
        else:
            path = os.path.join(directory, "cognitive_map_bev.png")
            bev = _build_bev(self.table, active, Path(path) if isinstance(directory, Path) else path)
        views = _plan_viewpoints(
            client, model, query, self.table, active, keys, feedback, bev, index,
            self.views_per_round, context, previous_views=self.history, eligible_targets=targets,
            scene_center=self.center, camera_z_offset=self.camera_z_offset,
        )
        images, records, scales = observe(
            views, self.objects, self.table, active, self.center, self.frames, self.cloud, directory,
            self.renderer, self.image_size, self.pose_threshold, self.pose_theta, self.pose_d,
        )
        self.history.extend(records)
        return views, images, records, scales


def run_agentic_grounding(query, objects, client, model, output_dir, render_callback=None,
                          bev_callback=None, scan_pc=None, center=None, use_images=True,
                          parsed_query=None, real_frames=None, max_rounds=6, viewpoints_per_round=8,
                          pose_threshold=0.8, image_size=512, perception_model=PERCEPTION_MODEL,
                          perception_client=None, pose_theta=None, pose_d=None, camera_z_offset=1.5):
    if max_rounds < 1 or viewpoints_per_round < 1:
        raise ValueError("Expected at least one round and one viewpoint")
    objects = list(objects)
    table = _copy_scene_map(objects)
    viewer = perception_client or client
    viewer_model = perception_model or model
    center = np.asarray(center if center is not None else _scene_extent(table)[0], dtype=float)
    frames = list(real_frames or [])
    keys = _key_objects(client, model, query, parsed_query, [row["category"] for row in table.values()])
    active = _candidate_ids(table, keys)
    targets = active.copy()
    focus_ids = _candidate_ids(table, keys[:1])
    references = _candidate_ids(table, keys[1:])
    session = _ViewSession(
        objects, table, center, scan_pc, frames, render_callback if use_images else None,
        bev_callback, image_size, viewpoints_per_round, pose_threshold, pose_theta, pose_d, camera_z_offset,
    )
    feedback, trajectory = {}, []
    counts, proposals = Counter(), Counter()
    first_image = answer = None
    last_images = []
    counted = set()
    status = "no_candidates" if keys else "parse_error"
    explanation = "No matching key-object category." if keys else "Key-object parsing failed."

    for t in range(max_rounds):
        if not targets:
            break
        directory = os.path.join(output_dir, f"round_{t:02d}")
        views, images, records, scales = session.collect(
            client, model, query, keys, active, feedback, t, directory, targets,
        )
        if images and not first_image:
            first_image = images[0][1]
        observed = set()
        for record in records:
            image_key = record.get("frame", record["image_path"])
            if image_key and image_key not in counted:
                counts.update(record["observed_ids"])
                counted.add(image_key)
            observed.update(record["observed_ids"])
        step = {"round": t, "candidates": sorted(active), "targets": sorted(targets),
                "views": records, "pose_normalization": scales, "sufficient": False}
        trajectory.append(step)
        if not views:
            if last_images:
                answer, explanation, source = _budget_answer(
                    viewer, viewer_model, query, table, active, targets, last_images, feedback, counts, proposals,
                    focus_ids,
                )
                step["final_readout"] = source
            else:
                explanation = "No valid camera position remains."
            status = "no_views"
            break
        if images and observed:
            last_images = images

        reply = perceive_grounding(
            viewer, viewer_model, query, table, active, targets, keys, images, feedback, t+1, max_rounds,
        )
        _update_attributes(table, reply, observed)
        proposed = instance_id(reply.get("ID", reply.get("id")))
        feedback = merge_feedback(reply, active)
        new_active, new_targets = refine_candidates(active, targets, feedback)
        if proposed in new_targets:
            proposals[proposed] += 1
        checks, protocol = _checks(reply, proposed, new_targets)
        sufficient = all(checks.values()) and bool(images)
        step.update(perception=reply, checks=checks, decision_format=protocol,
                    feedback=feedback, sufficient=sufficient,
                    remaining_targets=sorted(new_targets))
        active, targets = new_active, new_targets
        if not targets:
            status, explanation = "no_candidates", "No eligible candidate remains after feedback."
            break
        if sufficient:
            answer, status = proposed, "completed"
            explanation = str(reply.get("Explanation", reply.get("explanation", "")))
            break
        if not images and proposed in targets and (all(checks.values()) or reply.get("Sufficient") is True):
            answer, status, explanation = proposed, "diagnostic", "Map-only diagnostic, no visual confirmation."
            break
        if t + 1 == max_rounds:
            answer, explanation, source = _budget_answer(
                viewer, viewer_model, query, table, active, targets, last_images, feedback, counts, proposals,
                focus_ids,
            )
            status = "round_limit" if answer is not None else "no_evidence"
            step["final_readout"] = source
            break
        if not feedback["Guidance"]:
            missing = ", ".join(name for name, passed in checks.items() if not passed)
            feedback["Guidance"] = followup_prompt(missing, targets)
        feedback["Unseen_target_ID"] = sorted(targets - set(counts))
        feedback["Unseen_reference_ID"] = sorted((references & active) - set(counts))
        feedback["Missing_from_planned_views"] = sorted({
            i for v in records for i in v["visible_ids"] if i in active and i not in v["observed_ids"]
        })

    return {"predicted_id": answer, "explanation": explanation, "status": status,
            "sufficient": status == "completed", "key_objects": keys,
            "candidate_ids": sorted(active), "target_ids": sorted(targets), "scene_map": table,
            "trajectory": trajectory, "image_path": first_image}


def run_qa(query, objects, client, model, output_dir, *, task, render_callback, bev_callback,
           scan_pc, center, use_images, real_frames, max_rounds, viewpoints_per_round,
           pose_threshold, image_size, pose_theta, pose_d, camera_z_offset,
           perception_model, perception_client, object_names=None):
    if task not in TASKS or min(max_rounds, viewpoints_per_round) < 1:
        raise ValueError("Expected a supported task and positive round and view counts")
    objects = list(objects)
    table = _copy_scene_map(objects)
    request = task_request(task, query)
    keys, active = _subjects(request, table, client, model, object_names) if table else ([], set())
    center = center if center is not None else _scene_extent(table)[0]
    session = _ViewSession(
        objects, table, center, scan_pc, real_frames or [], render_callback if use_images else None,
        bev_callback, image_size, viewpoints_per_round, pose_threshold, pose_theta, pose_d, camera_z_offset,
    )
    feedback, trajectory, seen = {}, [], set()
    answer = first_image = None
    status, explanation = "no_candidates", "No candidate objects."
    for t in range(max_rounds):
        if not active:
            break
        directory = Path(output_dir) / f"round_{t:02d}"
        views, images, records, scales = session.collect(
            client, model, request, keys, active, feedback, t, directory,
        )
        step = {"round": t, "candidates": sorted(active), "views": records,
                "pose_normalization": scales, "sufficient": False}
        trajectory.append(step)
        if not views:
            status, explanation = "no_views", "No valid camera position remains."
            break
        if images and first_image is None:
            first_image = images[0][1]
        observed = {i for record in records for i in record["observed_ids"]}
        seen.update(observed)
        reply = perceive_answer(
            perception_client or client, perception_model or model, task, request, table,
            active, feedback, images, t, max_rounds,
        )
        _update_attributes(table, reply, observed)
        feedback = merge_feedback(reply, active)
        active.difference_update(feedback["Error_ID"])
        checks = {name.lower(): reply.get(name, reply.get(name.lower())) is True
                  for name in ("Attribute_conformity", "Spatial_consistency", "Observation_sufficiency")}
        answer = _answer(reply, task)
        explanation = str(reply.get("Explanation", ""))
        sufficient = bool(images and answer and all(checks.values()))
        step.update(perception=reply, feedback=feedback, checks=checks, sufficient=sufficient)
        if sufficient:
            status = "completed"
            break
        if not images:
            status = "diagnostic"
            break
        if not active:
            status, answer = "no_candidates", None
            break
        status = "round_limit" if answer else "no_evidence"
        if not feedback["Guidance"]:
            feedback["Guidance"] = FOLLOWUP
        feedback["Unseen_ID"] = sorted(active - seen)

    return {"answer": answer, "status": status, "sufficient": status == "completed",
            "trajectory": trajectory, "scene_map": table, "key_objects": keys,
            "explanation": explanation, "image_path": first_image}
