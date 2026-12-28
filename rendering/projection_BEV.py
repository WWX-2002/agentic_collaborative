import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .projection import (
    label_font, label_instances, rasterize_scene,
    render_point_cloud_with_pytorch3d_with_objects, save_image,
)


def draw_grid(img_path, grid_rows=16, grid_cols=16, *, save_path):
    margin = 30
    with Image.open(img_path) as image:
        width, height = image.size
        canvas = Image.new("RGB", (width + margin * 2, height + margin * 2), "black")
        canvas.paste(image, (margin, margin))
    draw = ImageDraw.Draw(canvas, "RGBA")
    font = label_font(15)
    for i in range(grid_cols + 1):
        x = margin + min(width - 1, round(i * width / grid_cols))
        draw.line((x, margin, x, margin + height - 1), fill=(0, 230, 0, 145))
        draw.text((x, margin // 2), str(i), font=font, fill="white", anchor="mm")
    for j in range(grid_rows + 1):
        y = margin + min(height - 1, round(j * height / grid_rows))
        draw.line((margin, y, margin + width - 1, y), fill=(0, 230, 0, 145))
        draw.text((margin // 2, y), str(j), font=font, fill="white", anchor="mm")
    draw.text((margin + width + 15, margin), "X", font=font, fill="white", anchor="mm")
    draw.text((margin, margin + height + 15), "Y", font=font, fill="white", anchor="mm")
    return save_image(canvas, Path(save_path).parent, Path(save_path).name)


def pixel_to_3d_xy(pixel_x, pixel_y, zbuf, cameras, image_size):
    if not (0 <= pixel_x < image_size and 0 <= pixel_y < image_size):
        return None
    sample = zbuf[0, pixel_y, pixel_x, 0]
    depth = sample.item()
    if depth <= 0 or not np.isfinite(depth):
        return None
    x = 1 - (2 * pixel_x + 1) / image_size
    y = 1 - (2 * pixel_y + 1) / image_size
    values = [[x, y, depth]]
    xy_depth = np.asarray(values) if isinstance(sample, np.generic) else sample.new_tensor(values)
    xyz = cameras.unproject_points(xy_depth, world_coordinates=True)
    return tuple(xyz[0, :2].tolist())


def BEV_render_point_cloud_with_pytorch3d_with_objects(
    objects, targets, anchors, center, scan_pc, temp=None, save_dir=None,
    image_size=680, draw_id=True, draw_img=True, device="cuda", BEV=True, grid_size=16,
):
    xyz = scan_pc[:, :3]
    eye_z = center[2] + 1.5
    if BEV:
        radius = np.max(np.abs(xyz[:, :2] - center[:2]), axis=1)
        eye_z = float(np.max(xyz[:, 2] + radius * 1.08)) + 0.1
        for row in [*anchors, *targets]:
            x, y, z, _, _, h = row["bbox_3d"]
            offset = max(abs(x - center[0]), abs(y - center[1]))
            eye_z = max(eye_z, z + h / 2 + offset * 1.08 + 0.1)
    eye = [center[0], center[1], eye_z]
    image, fragments, cameras = rasterize_scene(
        scan_pc, eye, center, (0, 1, 0), image_size, device, 30
    )
    if not draw_img:
        image = Image.new("RGB", image.size, "black")
    labels = []
    if draw_id:
        labels = label_instances(image, cameras, [*anchors, *targets], max(13, image_size // 25), grid_size)
    filename = "rendered.png" if temp is None else f"rendered_{temp}.png"
    return save_image(image, save_dir, filename), fragments, cameras, labels


def _build_bev(scene_map, candidate_ids, output_path, size=900):
    image = Image.new("RGB", (size, size), "white")
    draw = ImageDraw.Draw(image)
    font = label_font(15)
    boxes = [obj["bbox_3d"] for obj in scene_map.values()]
    if not boxes:
        image.save(output_path)
        return output_path
    xs, ys = [b[0] for b in boxes], [b[1] for b in boxes]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span = max(max_x - min_x, max_y - min_y, 1.0)
    pad = 55
    scale = (size - 2 * pad) / span
    def xy(x, y):
        return (pad + (x - min_x) * scale, size - pad - (y - min_y) * scale)
    draw.rectangle((pad, pad, size-pad, size-pad), outline=(100, 100, 100), width=2)
    for object_id, item in scene_map.items():
        x, y = xy(item["bbox_3d"][0], item["bbox_3d"][1])
        r = max(5, min(18, max(item["bbox_3d"][3:5]) * scale / 2))
        color = (210, 48, 48) if object_id in candidate_ids else (70, 100, 145)
        draw.ellipse((x-r, y-r, x+r, y+r), fill=color, outline="black", width=1)
        draw.text((x+r+2, y-8), str(object_id), fill="black", font=font)
    draw.text((18, 18), "BEV cognitive map | red = current candidates", fill="black", font=font)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    image.save(output_path)
    return output_path


def make_renderers(device, scene_dir, grid_size=16):
    if grid_size < 1:
        raise ValueError("BEV grid size must be positive")
    context = None

    def render_bev(objects, candidates, center, cloud, round_dir, size):
        nonlocal context
        if context is not None:
            return context
        path, fragments, cameras, labels = BEV_render_point_cloud_with_pytorch3d_with_objects(
            objects, [], objects, center, cloud, save_dir=scene_dir / "bev",
            image_size=size, device=device, grid_size=grid_size,
        )
        grid = draw_grid(path, grid_size, grid_size, save_path=scene_dir / "bev" / "grid.png")
        raw = fragments.zbuf[..., :1]
        if isinstance(raw, np.ndarray):
            depth = np.ascontiguousarray(raw)
            pixels, indices = depth[0, :, :, 0], fragments.idx[0, :, :, 0]
        else:
            depth = raw.contiguous()
            pixels = depth[0, :, :, 0].cpu().numpy()
            indices = fragments.idx[0, :, :, 0].cpu().numpy()
        floor_z = np.quantile(cloud[:, 2], 0.02)
        supported = (pixels > 0) & np.isfinite(pixels) & (indices >= 0)
        supported[supported] &= cloud[indices[supported], 2] <= floor_z + .18
        radius = max(1, round(size * 7 / 512))

        def nearest(xy):
            px, py = (min(size - 1, round(value * size / grid_size)) for value in xy)
            x0, y0 = max(0, px - radius), max(0, py - radius)
            ys, xs = np.nonzero(supported[y0:py+radius+1, x0:px+radius+1])
            if not len(xs):
                return None
            best = np.argmin((xs + x0 - px)**2 + (ys + y0 - py)**2)
            return int(x0 + xs[best]), int(y0 + ys[best])

        def to_world(xy):
            point = nearest(xy)
            return pixel_to_3d_xy(*point, depth, cameras, size) if point else None

        cells = [[x+.5, y+.5] for y in range(grid_size) for x in range(grid_size)
                 if nearest((x+.5, y+.5)) is not None]
        context = {
            "scene_center": center, "valid_grid_positions": cells,
            "image_path": grid, "map_grid_position": to_world, "grid_size": grid_size,
            "id_result": [{"Object_ID": item["Object_ID"], "Type": item["Type"],
                           "xy": [round(v, 2) for v in item["xy"]]} for item in labels],
        }
        return context

    def render_view(objects, candidates, center, cloud, directory, size, position, look_at):
        return render_point_cloud_with_pytorch3d_with_objects(
            objects, [], candidates, center, cloud, save_dir=directory, image_size=size,
            device=device, view_position=position, look_at=look_at, return_ids=True,
        )

    return render_bev, render_view
