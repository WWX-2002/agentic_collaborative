import math
import os

import numpy as np

from .real_image_annotate import _annotate_real_view
from .viewpoint_matching import match_views


def observe(views, objects, scene_map, candidates, center, frames, cloud, directory,
            renderer, image_size, threshold, theta, d):
    matches, normalizers = match_views(views, center, frames, threshold, theta, d)
    rows = [row for row in objects if int(row["bbox_id"]) in candidates]
    real_cache = {}
    images, records = [], []
    for index, (view, (frame, distance)) in enumerate(zip(views, matches)):
        source, path, drawn = "unavailable", None, []
        record = dict(view)
        if frame is not None:
            source = "real"
            key = str(frame["image_path"])
            if key not in real_cache:
                filename = os.path.join(directory, f"view_{index:02d}_real.png")
                real_cache[key] = _annotate_real_view(
                    frame, candidates, scene_map, filename, cloud, return_ids=True
                )
            path, drawn = real_cache[key]
            record.update(frame=key, camera_center=np.asarray(frame["position"]).tolist(),
                          rotation_c2w=np.asarray(frame["rotation"]).tolist())
        elif renderer is not None and cloud is not None:
            source = "rendered"
            eye = [*view["position"][:2], view["eye_z"]] if "eye_z" in view else view["position"]
            path, drawn = renderer(
                objects, rows, center, cloud, os.path.join(directory, f"view_{index:02d}_render"),
                image_size, eye, [*view["look_at"], view["look_at_z"]],
            )
        marked = sorted(set(map(int, drawn)) & candidates)
        if path:
            label = (f"View {index+1}, source={source}, annotated IDs={marked}, "
                     f"focus ID={view['look_at_id']}, planned XY={view['position']}, "
                     f"look_at={view['look_at']}. {view.get('reasoning', '')}")
            images.append((label, str(path)))
        record.update(source=source, observed_ids=marked, image_path=str(path) if path else None,
                      pose_distance=distance if math.isfinite(distance) else None)
        records.append(record)
    return images, records, normalizers
