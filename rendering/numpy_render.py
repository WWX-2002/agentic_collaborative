from typing import NamedTuple

import numpy as np
from PIL import Image


class Fragments(NamedTuple):
    idx: np.ndarray
    zbuf: np.ndarray


class PinholeCamera:

    def __init__(self, eye, at, up, size):
        self.eye = np.asarray(eye, dtype=float)
        self.size = size
        forward = np.asarray(at, dtype=float) - self.eye
        left = np.cross(up, forward)
        if np.linalg.norm(left) < 1e-10:
            raise ValueError("Camera direction must be nonzero and distinct from its up axis")
        forward /= np.linalg.norm(forward)
        left /= np.linalg.norm(left)
        self.axes = np.column_stack((left, np.cross(forward, left), forward))

    def project(self, points):
        local = (np.asarray(points) - self.eye) @ self.axes
        depth = local[:, 2]
        screen = np.full_like(local[:, :2], np.nan)
        front = depth > 0
        screen[front] = (1 - local[front, :2] / depth[front, None]) * (self.size / 2)
        return np.column_stack((screen, depth))

    def unproject_points(self, xy_depth, world_coordinates=True):
        local = np.array(xy_depth, dtype=float, copy=True)
        local[:, :2] *= local[:, 2:]
        return local @ self.axes.T + self.eye if world_coordinates else local


def rasterize_numpy(scan_pc, eye, at, up, image_size):
    camera = PinholeCamera(eye, at, up, image_size)
    x, y, z = camera.project(scan_pc[:, :3]).T
    valid = (z > 0) & (x >= 0) & (y >= 0) & (x < image_size) & (y < image_size)
    order = np.flatnonzero(valid)
    order = order[np.argsort(z[order], kind="stable")]
    ranks = np.arange(len(order))
    x, y = x[order], y[order]
    px, py = x.astype(int), y.astype(int)
    radius = max(np.sqrt(0.5), image_size * 0.005)
    reach = int(np.ceil(radius))
    nearest = np.full((image_size, image_size), len(order), dtype=np.int64)
    for dy in range(-reach, reach + 1):
        v = py + dy
        dy2 = (v + 0.5 - y) ** 2
        for dx in range(-reach, reach + 1):
            u = px + dx
            mask = (u + 0.5 - x) ** 2 + dy2 <= radius**2
            mask &= (u >= 0) & (v >= 0) & (u < image_size) & (v < image_size)
            np.minimum.at(nearest, (v[mask], u[mask]), ranks[mask])

    covered = nearest < len(order)
    idx = np.full(nearest.shape, -1, dtype=np.int64)
    idx[covered] = order[nearest[covered]]
    depth = np.full(nearest.shape, -1, dtype=np.float32)
    depth[covered] = z[idx[covered]]
    rgb = np.full((*nearest.shape, 3), 255, dtype=np.uint8)
    rgb[covered] = np.rint(np.clip(scan_pc[idx[covered], 3:6], 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(rgb), Fragments(idx[None, ..., None], depth[None, ..., None]), camera
