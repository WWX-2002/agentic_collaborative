import json
from contextlib import nullcontext
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable

from parse_query.queries import PARSERS, QA_SOURCES, load_queries
from rendering.projection_BEV import make_renderers
from utils.camera_utils import load_frames
from utils.data_utils import load_bboxes, load_json, load_qa_objects, load_scene_pcd
from utils.vlm_utils import model_clients
from .arguments import arguments


@dataclass(frozen=True)
class Task:
    dataset: str
    parse_queries: Callable
    infer: Callable
    format_result: Callable


def _load_task(dataset):
    if dataset not in PARSERS:
        raise ValueError(f"Unknown dataset: {dataset}")
    return import_module(f"inference.inference_{dataset}").TASK


def grounding_fields(row, prediction, gt, boxes):
    target = int(row["target_id"])
    predicted = prediction["predicted_id"]
    result = {k: row[k] for k in ("ann_id", "item_id", "stimulus_id", "assignmentid",
                                  "query_id", "subset_index") if k in row}
    result.update(query=row["caption"], gt_id=target, predicted_id=predicted,
                  gt_bbox=gt[target]["bbox_3d"], pred_bbox=boxes.get(predicted, {}).get("bbox_3d"))
    return result


def process_room(args, room, client, perception_client=None, *, queries=None, task=None):
    if queries is None:
        path = Path(room)
        room = path.stem
        queries = [row for row in load_json(path) if row["scan_id"] == room]
    out = args.output_dir / "pred" / f"{room}.json"
    if out.is_file() and not args.overwrite:
        print(f"Skipping {room} (prediction file exists)")
        return
    if not queries:
        return
    task = task or _load_task(args.dataset)
    is_qa = args.dataset in QA_SOURCES
    if is_qa:
        boxes = load_qa_objects(args, room)
    else:
        gt = load_bboxes(room, args.gt_bbox_dir)
        boxes = gt if args.gt_bbox_dir == args.pred_bbox_dir else load_bboxes(room, args.pred_bbox_dir)
        queries = sorted(queries, key=lambda q: int(q["target_id"]))
    frames = load_frames(args, room)
    cloud, center = load_scene_pcd(room, args.pcd_dir, args.top_crop) if args.use_image else (None, None)
    results = []
    debug_dir = args.output_dir / "agentic_views" / room
    with (nullcontext(debug_dir) if args.save_trace else TemporaryDirectory()) as tmp:
        bev, view = make_renderers(args.render_device, Path(tmp), grid_size=args.grid_size)
        options = dict(
            render_callback=view, bev_callback=bev, scan_pc=cloud, center=center,
            use_images=args.use_image, real_frames=frames, max_rounds=args.max_rounds,
            viewpoints_per_round=args.viewpoints_per_round, pose_threshold=args.pose_threshold,
            image_size=args.image_size, pose_theta=args.pose_theta, pose_d=args.pose_d,
            camera_z_offset=args.camera_z_offset, perception_model=args.perception_model,
            perception_client=perception_client,
        )
        for i, row in enumerate(queries):
            with (nullcontext(debug_dir / str(i)) if args.save_trace else
                  TemporaryDirectory(dir=tmp)) as directory:
                inputs = (row["caption"], boxes.values(), client, args.model_name, str(directory))
                if is_qa:
                    prediction = task.infer(*inputs, task=row["task"], object_names=row.get("object_names"), **options)
                else:
                    prediction = task.infer(*inputs, parsed_query=row.get("parsed_query"), **options)
            result = {"status": prediction["status"], "sufficient": prediction["sufficient"],
                      "explanation": prediction["explanation"], "loop": len(prediction["trajectory"])}
            if is_qa:
                result.update(question_id=row["question_id"], question=row["caption"], task=row["task"])
                result.update(task.format_result(row, room=room, answer=prediction["answer"]))
            else:
                result.update(grounding_fields(row, prediction, gt, boxes))
                result.update(task.format_result(row, gt_bbox=result["gt_bbox"], pred_bbox=result["pred_bbox"]))
            if args.save_trace:
                result.update(image_path=prediction["image_path"], key_objects=prediction["key_objects"],
                              parsed_query=row.get("parsed_query"), cognitive_map=prediction["scene_map"],
                              agentic_trajectory=prediction["trajectory"])
            results.append(result)
            summary = row["task"] if is_qa else f"predicted ID {result['predicted_id']}"
            print(f"{room} {i+1}/{len(queries)}  {summary}  {prediction['status']}", flush=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    pending = out.with_suffix(".json.tmp")
    pending.write_text(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(out)


def check_inputs(args, rooms):
    for room in rooms:
        if args.use_image and not any((args.pcd_dir / f"{room}{ext}").is_file() for ext in (".pth", ".npz")):
            raise FileNotFoundError(f"{room}: missing point cloud in {args.pcd_dir}. Set --pcd_dir.")
        if args.dataset in QA_SOURCES:
            load_qa_objects(args, room)
        elif not load_bboxes(room, args.pred_bbox_dir):
            raise ValueError(f"{room}: empty object table in {args.pred_bbox_dir}")
        load_frames(args, room)


def main(dataset, argv=None):
    task = _load_task(dataset) if isinstance(dataset, str) else dataset
    dataset = task.dataset
    args = arguments(dataset, argv)
    try:
        rooms = load_queries(args, task.parse_queries)
        if args.check_inputs:
            check_inputs(args, rooms)
    except (OSError, ValueError, KeyError, IndexError, ImportError) as exc:
        raise SystemExit(f"Cannot read {dataset} inputs: {exc}") from exc
    print(f"{dataset}: {sum(map(len, rooms.values()))} queries in {len(rooms)} rooms")
    if args.render_only:
        print("Using rendered views only. No RGB frames will be used.")
    if args.check_inputs:
        print("Input check passed. No model calls made.")
        return
    with model_clients(args) as (client, perception_client):
        for room in sorted(rooms):
            try:
                process_room(args, room, client, perception_client, queries=rooms[room], task=task)
            except (OSError, ValueError, KeyError, ImportError) as exc:
                raise SystemExit(f"{dataset} {room}: {exc}") from exc
