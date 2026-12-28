import math
from pathlib import Path

import numpy as np

from .data_utils import load_json


def _camera_rotation(eye, target):
    forward = np.subtract(target, eye, dtype=float)
    norm = np.linalg.norm(forward)
    if not np.isfinite(norm) or norm < 1e-9:
        raise ValueError("Degenerate camera direction")
    forward /= norm
    up = [0, 0, 1] if np.linalg.norm(forward[:2]) > 1e-8 else [0, 1, 0]
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    return np.column_stack((right, np.cross(forward, right), forward))


def _scene_extent(scene_map):
    xyz = np.array([item["bbox_3d"][:3] for item in scene_map.values()], dtype=float)
    if not len(xyz):
        return np.zeros(3), 1.0
    return xyz.mean(axis=0), max(float(np.linalg.norm(np.ptp(xyz, axis=0))), 1.0)


def _camera_height(center, offset):
    z = float(center[2]) + offset
    if not math.isfinite(z):
        raise ValueError("Planned camera height must be finite")
    return z


def _pose(view, scene_center):
    eye = np.array([*view["position"][:2], view.get("eye_z", scene_center[2] + 1.5)])
    target = [*view["look_at"][:2], view.get("look_at_z", scene_center[2])]
    return eye, _camera_rotation(eye, target)


def _valid_pose(position, rotation):
    return (np.isfinite(position).all() and np.isfinite(rotation).all()
            and np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3)
            and np.isclose(np.linalg.det(rotation), 1.0, atol=1e-3))


def _calibration(values):
    intrinsics = {key: float(values[key]) for key in ("fx", "fy", "cx", "cy")}
    if (not np.isfinite(list(intrinsics.values())).all()
            or min(intrinsics["fx"], intrinsics["fy"]) <= 0):
        raise ValueError("Camera intrinsics require finite values and positive focal lengths")
    return intrinsics


def load_real_view_manifest(manifest_path):
    if not manifest_path or not Path(manifest_path).is_file():
        return []
    data = load_json(manifest_path)
    frames = data.get("frames", []) if isinstance(data, dict) else data
    output = []
    for frame in frames:
        if not isinstance(frame, dict):
            continue
        try:
            image_path = frame.get("image_path", frame.get("image"))
            if image_path:
                image_path = str(Path(manifest_path).parent / image_path)
            position = np.asarray(frame["position"], dtype=float).reshape(3)
            rotation = np.asarray(frame.get("rotation_c2w", frame.get("rotation")), dtype=float).reshape(3, 3)
            intrinsics = _calibration(frame["intrinsics"])
            if not image_path or not Path(image_path).is_file():
                continue
            if not _valid_pose(position, rotation):
                continue
            output.append({"image_path": image_path, "position": position, "rotation": rotation,
                           "intrinsics": intrinsics})
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
    return output


def _scan_alignment(source, room):
    source = Path(source)
    if source.suffix.lower() == ".json":
        matrix = load_json(source)[room]
    else:
        meta = source / room / f"{room}.txt"
        with meta.open(encoding="utf-8") as stream:
            matrix = next((line.split()[-16:] for line in stream
                           if line.strip().startswith("axisAlignment")), None)
        if matrix is None:
            raise ValueError(f"No axisAlignment in {meta}")
    alignment = np.asarray(matrix, dtype=float).reshape(4, 4)
    if (not _valid_pose(alignment[:3, 3], alignment[:3, :3])
            or not np.allclose(alignment[3], [0, 0, 0, 1])):
        raise ValueError(f"{room}: invalid axis alignment")
    return alignment


def _aligned_pose(row):
    rot = np.asarray(row["R"], dtype=float).reshape(3, 3)
    translation = np.asarray(row["T"], dtype=float).reshape(3)
    if not np.isfinite(rot).all() or not np.isfinite(translation).all():
        raise ValueError("Non-finite aligned camera pose")
    signs = [1, 1, -1] if np.linalg.det(rot) < 0 else [-1, -1, 1]
    return -rot @ translation, rot * signs


def load_scannet_real_views(frame_root, pose_root, intrinsic_root, alignment_root,
                            room, max_frames=None, stride=1, rt_dir=None):
    if stride < 1 or (max_frames is not None and max_frames < 0):
        raise ValueError("Expected stride >= 1 and max_frames >= 0 (0 means unlimited)")
    colors = Path(frame_root) / room / "color"
    intrinsic = np.loadtxt(Path(intrinsic_root) / room / "intrinsic_color.txt")
    if intrinsic.shape not in {(3, 3), (4, 4)} or not np.isfinite(intrinsic).all():
        raise ValueError(f"{room}: invalid intrinsic_color.txt")
    calibration = _calibration(dict(fx=intrinsic[0, 0], fy=intrinsic[1, 1],
                                    cx=intrinsic[0, 2], cy=intrinsic[1, 2]))
    if rt_dir:
        rows = load_json(Path(rt_dir) / f"{room}.json")
        entries = rows.items() if isinstance(rows, dict) else enumerate(rows)
        poses = {}
        for index, row in entries:
            if not isinstance(row, dict):
                continue
            frame_id = row.get("frame_id", row.get("frame", index))
            try:
                poses[int(Path(str(frame_id)).stem)] = row
            except ValueError:
                continue
    else:
        alignment = _scan_alignment(alignment_root, room)
        poses = {int(p.stem): p for p in (Path(pose_root) / room).glob("*.txt") if p.stem.isdigit()}

    paths = sorted((p for p in colors.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
                    and p.stem.isdigit() and int(p.stem) in poses), key=lambda p: int(p.stem))
    frames = []
    for path in paths:
        record = poses[int(path.stem)]
        try:
            if rt_dir:
                position, rotation = _aligned_pose(record)
            else:
                pose = np.loadtxt(record).reshape(4, 4)
                if not np.isfinite(pose).all() or not np.allclose(pose[3], [0, 0, 0, 1]):
                    continue
                pose = alignment @ pose
                position, rotation = pose[:3, 3], pose[:3, :3]
        except (OSError, KeyError, ValueError, TypeError, OverflowError):
            continue
        if _valid_pose(position, rotation):
            frames.append({"image_path": str(path), "position": position,
                           "rotation": rotation, "intrinsics": calibration})
    frames = frames[::stride]
    if max_frames and len(frames) > max_frames:
        frames = [frames[i] for i in np.linspace(0, len(frames) - 1, max_frames, dtype=int)]
    return frames


def load_frames(args, room):
    if args.render_only:
        return []
    if args.real_view_manifest_dir:
        path = args.real_view_manifest_dir / f"{room}.json"
        frames = load_real_view_manifest(path)
    elif args.real_frame_root:
        frames = load_scannet_real_views(
            args.real_frame_root, args.real_pose_root, args.intrinsic_root,
            args.alignment_root, room, args.max_real_frames, args.real_view_stride,
            rt_dir=args.RT_file,
        )
    elif not args.use_image:
        return []
    else:
        raise ValueError("Supply real RGB/pose paths or a manifest. Use --render_only for the ablation.")
    if not frames:
        raise ValueError(f"{room}: no usable real frames. Check poses, intrinsics and RGB file names.")
    return frames
