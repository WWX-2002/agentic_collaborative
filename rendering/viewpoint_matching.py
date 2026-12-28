import math

import numpy as np

from utils.camera_utils import _pose


def match_views(views, scene_center, real_frames, threshold, theta=None, d=None):
    for scale in (theta, d):
        if scale is not None and not (math.isfinite(scale) and scale > 0):
            raise ValueError("Pose normalizers must be finite and positive")
    info = {"frame_count": len(real_frames), "theta": theta, "d": d}
    if not views or not real_frames:
        return [(None, math.inf)] * len(views), info

    eyes, rotations = map(np.stack, zip(*(_pose(view, scene_center) for view in views)))
    frame_rotations = np.stack([frame["rotation"] for frame in real_frames]).astype(float)
    frame_eyes = np.stack([frame["position"] for frame in real_frames]).astype(float)
    trace = np.einsum("kij,mij->km", rotations, frame_rotations)
    angles = np.arccos(np.clip((trace - 1) / 2, -1, 1))
    angles[angles < 1e-7] = 0.0
    shifts = np.linalg.norm(eyes[:, None, :] - frame_eyes[None, :, :], axis=2)
    theta = float(angles.max() if theta is None else theta)
    d = float(shifts.max() if d is None else d)
    info.update(theta=theta, d=d)
    distances = angles / (theta or 1.0) + shifts / (d or 1.0)
    matches = []
    for row, idx in zip(distances, distances.argmin(axis=1)):
        distance = float(row[idx])
        matches.append((real_frames[idx] if distance < threshold else None, distance))
    return matches, info


def _match_real_frame(view, scene_center, real_frames, scene_extent, threshold):
    matches, _ = match_views([view], scene_center, real_frames, threshold)
    return matches[0]
