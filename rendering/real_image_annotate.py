import os

import numpy as np
from PIL import Image

from .projection import draw_instance_ids, label_font, visible_instance_pixels


def _visible_pixels(frame, image, candidates, cloud):
    k = frame["intrinsics"]
    if cloud is None:
        xyz = np.array([obj["bbox_3d"][:3] for obj in candidates])
    else:
        xyz = cloud[:, :3]
    if not len(xyz):
        return {}
    camera = (xyz - frame["position"]) @ frame["rotation"]
    front = np.flatnonzero(camera[:, 2] > 1e-4)
    x, y, z = camera[front].T
    u = np.rint(k["fx"] * x / z + k["cx"])
    v = np.rint(k["fy"] * y / z + k["cy"])
    valid = (u >= 0) & (v >= 0) & (u < image.width) & (v < image.height)
    u, v = u[valid].astype(int), v[valid].astype(int)
    idx = front[valid]
    if cloud is None:
        return {candidates[i]["bbox_id"]: (int(x), int(y)) for i, x, y in zip(idx, u, v)}
    depth = np.full((image.height, image.width), np.inf)
    np.minimum.at(depth, (v, u), z[valid])
    nearest = z[valid] == depth[v, u]
    point_index = np.full(depth.shape, -1, dtype=np.int64)
    point_index[v[nearest], u[nearest]] = idx[nearest]
    return visible_instance_pixels(cloud, candidates, point_index, depth)


def _annotate_real_view(frame, candidate_ids, scene_map, output_path, cloud=None, return_ids=False):
    with Image.open(frame["image_path"]) as raw:
        image = raw.convert("RGB")
    candidates = [{"bbox_id": i, "bbox_3d": scene_map[i]["bbox_3d"]} for i in sorted(candidate_ids)]
    pixels = _visible_pixels(frame, image, candidates, cloud)
    ids = draw_instance_ids(image, pixels, max(14, image.width // 45))
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    image.save(output_path)
    return (output_path, ids) if return_ids else output_path
