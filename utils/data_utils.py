import json
from pathlib import Path

import numpy as np


def load_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def load_bboxes(room, directory):
    rows = load_json(Path(directory) / f"{room}.json")
    boxes = {int(row["bbox_id"]): row for row in rows}
    if len(boxes) != len(rows):
        raise ValueError(f"{room}: duplicate instance IDs in {directory}")
    return boxes


def load_scene_pcd(room, scan_dir, top_crop=0.3):
    if not np.isfinite(top_crop) or top_crop < 0:
        raise ValueError("top_crop must be a finite non-negative distance in metres")
    pth = Path(scan_dir) / f"{room}.pth"
    archive = pth.with_suffix(".npz")
    if not pth.is_file() and archive.is_file():
        with np.load(archive, allow_pickle=False) as data:
            xyz, rgb = data["coords"], data["colors"]
    else:
        if not pth.is_file() and not archive.is_file():
            raise FileNotFoundError(f"{room}: missing point cloud in {scan_dir}. Set --pcd_dir.")
        import torch

        data = torch.load(pth, map_location="cpu", weights_only=False)
        xyz, rgb = (data["coords"], data["colors"]) if isinstance(data, dict) else data[:2]
    xyz, rgb = np.asarray(xyz, dtype=np.float32), np.asarray(rgb)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or xyz.shape != rgb.shape:
        raise ValueError(f"{room}: expected matching N × 3 coordinates and RGB")
    valid = np.isfinite(xyz).all(axis=1) & np.isfinite(rgb).all(axis=1)
    if not valid.any():
        raise ValueError(f"{room}: empty point cloud")
    if top_crop:
        valid &= xyz[:, 2] < xyz[valid, 2].max() - top_crop
        if not valid.any():
            raise ValueError(f"{room}: top_crop={top_crop} removed every point")
    xyz, rgb = xyz[valid], rgb[valid]
    scale = 255 if rgb.dtype == np.uint8 or rgb.max() > 1 else 1
    cloud = np.concatenate((xyz, rgb.astype(np.float32) / scale), axis=1)
    return cloud, xyz.mean(axis=0)


def _scan_instances(pcd_dir, room):
    names_path = pcd_dir.parent / "instance_id_to_name" / f"{room}.json"
    cloud = pcd_dir / f"{room}.pth"
    if not names_path.is_file() or not cloud.is_file():
        raise FileNotFoundError(
            f"{room}: ScanQA needs a ScanNet table in --pred_bbox_dir or both "
            f"{cloud} and {names_path} from Vil3DRef."
        )
    import torch

    names = load_json(names_path)
    data = torch.load(cloud, map_location="cpu", weights_only=False)
    if isinstance(data, dict):
        xyz, labels = data["coords"], data["instance_labels"]
    else:
        xyz, _, _, labels = data
    xyz = np.asarray(xyz, dtype=float)
    labels = np.asarray(labels).reshape(-1)
    if xyz.shape != (len(labels), 3) or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(f"{cloud}: expected one integer instance label per 3D point")
    keep = (labels >= 0) & np.isfinite(xyz).all(axis=1)
    ids, indices = np.unique(labels[keep], return_inverse=True)
    lo = np.full((len(ids), 3), np.inf)
    hi = np.full((len(ids), 3), -np.inf)
    np.minimum.at(lo, indices, xyz[keep])
    np.maximum.at(hi, indices, xyz[keep])
    boxes = {}
    for i, instance in enumerate(ids.tolist()):
        try:
            name = names[str(instance)] if isinstance(names, dict) else names[instance]
        except (KeyError, IndexError) as exc:
            raise ValueError(f"{names_path}: missing label for instance {instance}") from exc
        boxes[instance] = {
            "bbox_id": instance, "target": name,
            "bbox_3d": ((lo[i] + hi[i]) / 2).tolist() + (hi[i] - lo[i]).tolist(),
        }
    return boxes


def load_qa_objects(args, room):
    if not room or Path(room).name != room or room in {".", ".."}:
        raise ValueError(f"Invalid scene ID: {room!r}")
    if args.pred_bbox_dir and (Path(args.pred_bbox_dir) / f"{room}.json").is_file():
        boxes = load_bboxes(room, args.pred_bbox_dir)
    elif args.dataset == "scanqa":
        boxes = _scan_instances(Path(args.pcd_dir), room)
    else:
        raise FileNotFoundError(
            f"{room}: supply an aligned Mask3D table named {room}.json in --pred_bbox_dir "
            "for the same scene as the point cloud in --pcd_dir."
        )
    if not boxes:
        raise ValueError(f"{room}: no object instances found")
    return boxes
